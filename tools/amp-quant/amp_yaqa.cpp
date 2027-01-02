#include "amp_yaqa.h"
#include "amp_dead_neuron.h"
#include "amp_polish_elem_cuda.h"
#include "amp_global_alloc.h"
#include "amp_cal_engine.h"
#include "amp_default_calib.h"
#include "amp_floor_meter.h"
#include "amp_graph_inspect.h"
#include "amp_portability.h"
#include "amp_tmask.h"
#include "kld-topk.h"

#ifdef AMP_HAVE_TAPE_LIVE
#include "amp_tape_liveness.h"
#endif
#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>
#ifdef AMP_HAVE_TAPE_OPS
#include "amp_tape_ops.h"
#endif
#ifdef AMP_HAVE_TAPE_HC
#include "amp_tape_hc.h"
#endif
#ifdef AMP_HAVE_TAPE_MISC
#include "amp_tape_misc.h"
#endif
#endif

#include "ai4_v3_encode.h"
#include "common.h"
#include "ggml-ai4-decode.h"
#include "ggml-aitvl.h"
#include "ggml-s4g64-impl.h"
#include "ggml-backend.h"
#include "ggml-fa-kqpos.h"
#include "ggml-impl.h"
#include "ggml-pos-mask.h"
#include "ggml-s4g64.h"
#include "ggml-tree1seq.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace amp {

// =================================================================================================
// 1. Pure YAQA Kronecker Fisher ALS Math (Exact Match to W-ENC-YAQA kron_math.py)
// =================================================================================================

static void matmul_cpu_nn(const float * A, int64_t M, int64_t K, const float * B, int64_t N, float * C, bool accumulate, int n_threads) {
    if (!accumulate) std::memset(C, 0, (size_t) M * (size_t) N * sizeof(float));
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    int nt = (n_threads > 0) ? std::min(n_threads, hw) : std::min(8, hw);
    if (nt <= 1 || M < 16) nt = 1;
    auto worker = [&](int tid) {
        for (int64_t i = tid; i < M; i += nt) {
            const float * ai = A + (size_t) i * (size_t) K;
            float *       ci = C + (size_t) i * (size_t) N;
            for (int64_t k = 0; k < K; ++k) {
                const float aik = ai[k];
                if (aik == 0.0f) continue;
                const float * bk = B + (size_t) k * (size_t) N;
                for (int64_t j = 0; j < N; ++j) ci[j] += aik * bk[j];
            }
        }
    };
    if (nt <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t) nt);
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto & th : pool) th.join();
    }
}

bool amp_kron_accumulate_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        const double * A_prev,
        const double * B_prev,
        AmpYaqaLevel level,
        double * A_acc_f64,
        double * B_acc_f64) {
    if (!G || !X || !A_prev || !B_prev || !A_acc_f64 || !B_acc_f64) return false;
    if (T <= 0 || M <= 0 || K <= 0) return false;

    if (level == AMP_YAQA_TOKEN) {
        // w_t = x_t^T B x_t, v_t = g_t^T A g_t
        std::vector<double> w((size_t) T, 0.0);
        std::vector<double> v((size_t) T, 0.0);
        for (int64_t t = 0; t < T; ++t) {
            const float * xt = X + (size_t) t * (size_t) K;
            double wt = 0.0;
            for (int64_t i = 0; i < K; ++i) {
                const double xi = (double) xt[i];
                if (xi == 0.0) continue;
                const double * bi = B_prev + (size_t) i * (size_t) K;
                double s = 0.0;
                for (int64_t j = 0; j < K; ++j) s += bi[j] * (double) xt[j];
                wt += xi * s;
            }
            w[(size_t) t] = std::max(0.0, wt);

            const float * gt = G + (size_t) t * (size_t) M;
            double vt = 0.0;
            for (int64_t i = 0; i < M; ++i) {
                const double gi = (double) gt[i];
                if (gi == 0.0) continue;
                const double * ai = A_prev + (size_t) i * (size_t) M;
                double s = 0.0;
                for (int64_t j = 0; j < M; ++j) s += ai[j] * (double) gt[j];
                vt += gi * s;
            }
            v[(size_t) t] = std::max(0.0, vt);
        }
        // A_acc += sum_t w_t g_t g_t^T; B_acc += sum_t v_t x_t x_t^T
        for (int64_t t = 0; t < T; ++t) {
            const double wt = w[(size_t) t];
            if (wt > 0.0) {
                const float * gt = G + (size_t) t * (size_t) M;
                for (int64_t i = 0; i < M; ++i) {
                    const double wg = wt * (double) gt[i];
                    if (wg == 0.0) continue;
                    double * dst = A_acc_f64 + (size_t) i * (size_t) M;
                    for (int64_t j = i; j < M; ++j) {
                        const double prod = wg * (double) gt[j];
                        dst[j] += prod;
                        if (i != j) A_acc_f64[(size_t) j * (size_t) M + (size_t) i] += prod;
                    }
                }
            }
            const double vt = v[(size_t) t];
            if (vt > 0.0) {
                const float * xt = X + (size_t) t * (size_t) K;
                for (int64_t i = 0; i < K; ++i) {
                    const double vx = vt * (double) xt[i];
                    if (vx == 0.0) continue;
                    double * dst = B_acc_f64 + (size_t) i * (size_t) K;
                    for (int64_t j = i; j < K; ++j) {
                        const double prod = vx * (double) xt[j];
                        dst[j] += prod;
                        if (i != j) B_acc_f64[(size_t) j * (size_t) K + (size_t) i] += prod;
                    }
                }
            }
        }
        return true;
    }

    // AMP_YAQA_SEQ: Gam = G^T X [M, K], A_acc += (Gam B) Gam^T, B_acc += Gam^T (A Gam)
    std::vector<double> Gam((size_t) M * (size_t) K, 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const float * gt = G + (size_t) t * (size_t) M;
        const float * xt = X + (size_t) t * (size_t) K;
        for (int64_t i = 0; i < M; ++i) {
            const double gi = (double) gt[i];
            if (gi == 0.0) continue;
            double * gr = Gam.data() + (size_t) i * (size_t) K;
            for (int64_t j = 0; j < K; ++j) gr[j] += gi * (double) xt[j];
        }
    }

    // GamB = Gam @ B_prev [M, K] -> A_acc += GamB @ Gam^T
    std::vector<double> GamB((size_t) M * (size_t) K, 0.0);
    for (int64_t i = 0; i < M; ++i) {
        const double * gr = Gam.data() + (size_t) i * (size_t) K;
        double *       dr = GamB.data() + (size_t) i * (size_t) K;
        for (int64_t k = 0; k < K; ++k) {
            const double gv = gr[k];
            if (gv == 0.0) continue;
            const double * bk = B_prev + (size_t) k * (size_t) K;
            for (int64_t j = 0; j < K; ++j) dr[j] += gv * bk[j];
        }
    }
    for (int64_t i = 0; i < M; ++i) {
        const double * gbi = GamB.data() + (size_t) i * (size_t) K;
        for (int64_t j = i; j < M; ++j) {
            const double * gj = Gam.data() + (size_t) j * (size_t) K;
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += gbi[k] * gj[k];
            A_acc_f64[(size_t) i * (size_t) M + (size_t) j] += s;
            if (i != j) A_acc_f64[(size_t) j * (size_t) M + (size_t) i] += s;
        }
    }

    // AGam = A_prev @ Gam [M, K] -> B_acc += Gam^T @ AGam
    std::vector<double> AGam((size_t) M * (size_t) K, 0.0);
    for (int64_t i = 0; i < M; ++i) {
        const double * ai = A_prev + (size_t) i * (size_t) M;
        double *       dr = AGam.data() + (size_t) i * (size_t) K;
        for (int64_t m = 0; m < M; ++m) {
            const double aim = ai[m];
            if (aim == 0.0) continue;
            const double * gm = Gam.data() + (size_t) m * (size_t) K;
            for (int64_t j = 0; j < K; ++j) dr[j] += aim * gm[j];
        }
    }
    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = i; j < K; ++j) {
            double s = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                s += Gam[(size_t) m * (size_t) K + (size_t) i] * AGam[(size_t) m * (size_t) K + (size_t) j];
            }
            B_acc_f64[(size_t) i * (size_t) K + (size_t) j] += s;
            if (i != j) B_acc_f64[(size_t) j * (size_t) K + (size_t) i] += s;
        }
    }
    return true;
}

bool amp_kron_seq_pass0_full_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        double * A_acc_f64,
        double * emp_trace_acc_out) {
    if (!G || !X || !A_acc_f64 || T <= 0 || M <= 0 || K <= 0) return false;
    std::vector<double> Gam((size_t) M * (size_t) K, 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const float * gt = G + (size_t) t * (size_t) M;
        const float * xt = X + (size_t) t * (size_t) K;
        for (int64_t i = 0; i < M; ++i) {
            const double gi = (double) gt[i];
            if (gi == 0.0) continue;
            double * gr = Gam.data() + (size_t) i * (size_t) K;
            for (int64_t j = 0; j < K; ++j) gr[j] += gi * (double) xt[j];
        }
    }
    double gnorm2 = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        const double * gi = Gam.data() + (size_t) i * (size_t) K;
        for (int64_t k = 0; k < K; ++k) gnorm2 += gi[k] * gi[k];
        for (int64_t j = i; j < M; ++j) {
            const double * gj = Gam.data() + (size_t) j * (size_t) K;
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += gi[k] * gj[k];
            A_acc_f64[(size_t) i * (size_t) M + (size_t) j] += s;
            if (i != j) A_acc_f64[(size_t) j * (size_t) M + (size_t) i] += s;
        }
    }
    if (emp_trace_acc_out) *emp_trace_acc_out += gnorm2;
    return true;
}

bool amp_kron_accumulate_diag_cpu(
        const float * G, int64_t T, int64_t M,
        const float * X, int64_t K,
        const double * A_prev,
        const double * B_prev,
        const float * B_diag_prev,
        bool b_diag_scale_inv_k,
        AmpYaqaLevel level,
        double * A_acc_f64,
        double * B_acc_f64,
        double * emp_trace_acc_out,
        int n_threads) {
    if (!G || !X || !A_acc_f64 || T <= 0 || M <= 0 || K <= 0) return false;
    (void) n_threads;

    const double inv_k = 1.0 / (double) std::max<int64_t>(1, K);
    const double bd_scale = b_diag_scale_inv_k ? inv_k : 1.0;

    if (level == AMP_YAQA_TOKEN) {
        double tr_sum = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            const float * gt = G + (size_t) t * (size_t) M;
            const float * xt = X + (size_t) t * (size_t) K;
            double wt = 0.0;
            if (B_prev) {
                for (int64_t i = 0; i < K; ++i) {
                    const double xi = (double) xt[i];
                    if (xi == 0.0) continue;
                    const double * bi = B_prev + (size_t) i * (size_t) K;
                    double s = 0.0;
                    for (int64_t j = 0; j < K; ++j) s += bi[j] * (double) xt[j];
                    wt += xi * s;
                }
            } else if (B_diag_prev) {
                for (int64_t c = 0; c < K; ++c) wt += (double) B_diag_prev[c] * (double) xt[c] * (double) xt[c];
                wt *= bd_scale;
            } else {
                for (int64_t c = 0; c < K; ++c) wt += (double) xt[c] * (double) xt[c];
                wt *= bd_scale;
            }
            wt = std::max(0.0, wt);

            double g2 = 0.0, vt = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                const double gr2 = (double) gt[r] * (double) gt[r];
                g2 += gr2;
                A_acc_f64[(size_t) r] += wt * gr2;
                if (A_prev) vt += A_prev[(size_t) r] * gr2;
            }
            if (emp_trace_acc_out) {
                double x2 = 0.0;
                for (int64_t c = 0; c < K; ++c) x2 += (double) xt[c] * (double) xt[c];
                tr_sum += g2 * x2;
            }
            vt = std::max(0.0, vt);
            if (B_acc_f64 && vt > 0.0) {
                for (int64_t i = 0; i < K; ++i) {
                    const double vx = vt * (double) xt[i];
                    if (vx == 0.0) continue;
                    double * dst = B_acc_f64 + (size_t) i * (size_t) K;
                    for (int64_t j = i; j < K; ++j) {
                        const double prod = vx * (double) xt[j];
                        dst[j] += prod;
                        if (i != j) B_acc_f64[(size_t) j * (size_t) K + (size_t) i] += prod;
                    }
                }
            }
        }
        if (emp_trace_acc_out) *emp_trace_acc_out += tr_sum;
        return true;
    }

    // AMP_YAQA_SEQ: tile over rows [r0..r1) so Gam_blk [tile_M, K] never balloons host RAM even for huge M.
    constexpr int64_t kTileM = 128;
    std::vector<double> gam_blk((size_t) kTileM * (size_t) K);
    std::vector<double> gam_b_row((size_t) K);
    double tr_sum = 0.0;
    for (int64_t r0 = 0; r0 < M; r0 += kTileM) {
        const int64_t mr = std::min<int64_t>(kTileM, M - r0);
        std::fill_n(gam_blk.data(), (size_t) mr * (size_t) K, 0.0);
        for (int64_t t = 0; t < T; ++t) {
            const float * gt = G + (size_t) t * (size_t) M + (size_t) r0;
            const float * xt = X + (size_t) t * (size_t) K;
            for (int64_t dr = 0; dr < mr; ++dr) {
                const double gi = (double) gt[dr];
                if (gi == 0.0) continue;
                double * gr = gam_blk.data() + (size_t) dr * (size_t) K;
                for (int64_t c = 0; c < K; ++c) gr[c] += gi * (double) xt[c];
            }
        }
        for (int64_t dr = 0; dr < mr; ++dr) {
            const double * gr = gam_blk.data() + (size_t) dr * (size_t) K;
            if (emp_trace_acc_out) {
                double rn2 = 0.0;
                for (int64_t c = 0; c < K; ++c) rn2 += gr[c] * gr[c];
                tr_sum += rn2;
            }
            double a_inc = 0.0;
            if (B_prev) {
                for (int64_t i = 0; i < K; ++i) {
                    const double gv = gr[i];
                    if (gv == 0.0) { gam_b_row[(size_t) i] = 0.0; continue; }
                    double s = 0.0;
                    const double * bi = B_prev + (size_t) i * (size_t) K;
                    for (int64_t j = 0; j < K; ++j) s += bi[j] * gr[j];
                    gam_b_row[(size_t) i] = s;
                }
                for (int64_t c = 0; c < K; ++c) a_inc += gr[c] * gam_b_row[(size_t) c];
            } else if (B_diag_prev) {
                for (int64_t c = 0; c < K; ++c) a_inc += (double) B_diag_prev[c] * gr[c] * gr[c];
                a_inc *= bd_scale;
            } else {
                for (int64_t c = 0; c < K; ++c) a_inc += gr[c] * gr[c];
                a_inc *= bd_scale;
            }
            A_acc_f64[(size_t) (r0 + dr)] += std::max(0.0, a_inc);

            if (B_acc_f64 && A_prev) {
                const double ar = std::max(0.0, A_prev[(size_t) (r0 + dr)]);
                if (ar > 0.0) {
                    for (int64_t i = 0; i < K; ++i) {
                        const double vx = ar * gr[i];
                        if (vx == 0.0) continue;
                        double * dst = B_acc_f64 + (size_t) i * (size_t) K;
                        for (int64_t j = i; j < K; ++j) {
                            const double prod = vx * gr[j];
                            dst[j] += prod;
                            if (i != j) B_acc_f64[(size_t) j * (size_t) K + (size_t) i] += prod;
                        }
                    }
                }
            }
        }
    }
    if (emp_trace_acc_out) *emp_trace_acc_out += tr_sum;
    return true;
}

bool amp_kron_finalize_cpu(
        const double * A_acc_f64,
        const double * B_acc_f64,
        int64_t M, int64_t K,
        double n_samples,
        const double * A_prev,
        const double * B_prev,
        std::vector<double> & A_new_out,
        std::vector<double> & B_new_out) {
    if (!A_acc_f64 || !B_acc_f64 || !A_prev || !B_prev || M <= 0 || K <= 0 || !(n_samples > 0.0)) return false;
    double na = 0.0, nb = 0.0;
    for (size_t i = 0; i < (size_t) M * (size_t) M; ++i) na += A_prev[i] * A_prev[i];
    for (size_t i = 0; i < (size_t) K * (size_t) K; ++i) nb += B_prev[i] * B_prev[i];
    if (!(na > 0.0) || !(nb > 0.0) || !std::isfinite(na) || !std::isfinite(nb)) return false;

    const double inv_a = 1.0 / (n_samples * nb);
    const double inv_b = 1.0 / (n_samples * na);

    A_new_out.resize((size_t) M * (size_t) M);
    B_new_out.resize((size_t) K * (size_t) K);

    double tr_a_prev = 0.0;
    for (int64_t i = 0; i < M; ++i) tr_a_prev += A_prev[(size_t) i * (size_t) M + (size_t) i];
    const double s_prev = tr_a_prev / (double) M;
    if (!(s_prev > 0.0) || !std::isfinite(s_prev)) return false;

    double tr_a = 0.0;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = i; j < M; ++j) {
            const double v = 0.5 * (A_acc_f64[(size_t) i * (size_t) M + (size_t) j] +
                                    A_acc_f64[(size_t) j * (size_t) M + (size_t) i]) * inv_a;
            if (!std::isfinite(v)) return false;
            A_new_out[(size_t) i * (size_t) M + (size_t) j] = v;
            A_new_out[(size_t) j * (size_t) M + (size_t) i] = v;
        }
        tr_a += A_new_out[(size_t) i * (size_t) M + (size_t) i];
    }
    const double s_raw = tr_a / (double) M;
    if (!(s_raw > 0.0) || !std::isfinite(s_raw)) return false;
    const double inv_s = 1.0 / s_raw;

    for (double & v : A_new_out) v *= inv_s;

    // Normalize B_new by s_prev = tr(A_prev)/M (NOT s_raw!) so simultaneous ALS
    // preserves exact F = A ⊗ B scale without 1/(c_a * c_b) scale oscillation!
    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = i; j < K; ++j) {
            const double v = 0.5 * (B_acc_f64[(size_t) i * (size_t) K + (size_t) j] +
                                    B_acc_f64[(size_t) j * (size_t) K + (size_t) i]) * inv_b * s_prev;
            if (!std::isfinite(v)) return false;
            B_new_out[(size_t) i * (size_t) K + (size_t) j] = v;
            B_new_out[(size_t) j * (size_t) K + (size_t) i] = v;
        }
    }
    return true;
}

double amp_kron_rel_change(const double * A_new, const double * A_old, size_t n) {
    if (!A_new || !A_old || n == 0) return 0.0;
    double n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        n1 += A_new[i] * A_new[i];
        n2 += A_old[i] * A_old[i];
    }
    if (!(n1 > 0.0) || !(n2 > 0.0)) return 0.0;
    const double inv1 = 1.0 / std::sqrt(n1);
    const double inv2 = 1.0 / std::sqrt(n2);
    double d2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = A_new[i] * inv1 - A_old[i] * inv2;
        d2 += d * d;
    }
    return std::sqrt(d2);
}

bool amp_ssm_conv_bwd_cpu(
        const float * g_out,
        const float * conv_kernel,
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        float * g_src0_out,
        int n_threads) {
    if (!g_out || !conv_kernel || !g_src0_out) return false;
    if (nc <= 0 || nr <= 0 || n_t <= 0 || n_s <= 0 || ncs != nc - 1 + n_t) return false;

    const size_t total_out = (size_t) ncs * (size_t) nr * (size_t) n_s;
    std::memset(g_src0_out, 0, total_out * sizeof(float));

    const int use_t = (n_threads > 1 && nr >= 64) ? std::min<int>(n_threads, (int) (nr / 32)) : 1;
    auto run_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            for (int64_t i1 = r0; i1 < r1; ++i1) {
                const float * c_row = conv_kernel + (size_t) i1 * (size_t) nc;
                float *       dst_r = g_src0_out + (size_t) (i3 * nr + i1) * (size_t) ncs;
                for (int64_t i2 = 0; i2 < n_t; ++i2) {
                    const float go = g_out[(size_t) ((i3 * n_t + i2) * nr + i1)];
                    if (go == 0.0f) continue;
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        dst_r[(size_t) (i2 + i0)] += go * c_row[(size_t) i0];
                    }
                }
            }
        }
    };

    if (use_t <= 1) {
        run_rows(0, nr);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t r0 = (nr * tid) / use_t;
            const int64_t r1 = (nr * (tid + 1)) / use_t;
            workers.emplace_back(run_rows, r0, r1);
        }
        for (auto & th : workers) th.join();
    }
    return true;
}

bool amp_gdn_bwd_cpu(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * state_init,
        const float * g_attn_out,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        float * gq_out,
        float * gk_out,
        float * gv_out,
        float * gg_out,
        float * gbeta_out,
        float * gstate_out,
        int n_threads) {
    if (!q || !k || !v || !g || !beta || !g_attn_out || !gq_out || !gk_out || !gv_out || !gg_out || !gbeta_out) {
        return false;
    }
    if (S_v <= 0 || S_v > 256 || H <= 0 || H_q <= 0 || H_k <= 0 || T <= 0 || T > 2048 ||
        B <= 0 || B_q <= 0 || B_k <= 0 || (G_d != 1 && G_d != S_v)) {
        return false;
    }
    if ((H % H_q) != 0 || (H % H_k) != 0 || (B % B_q) != 0 || (B % B_k) != 0) {
        return false;
    }

    const size_t q_nel = (size_t) S_v * (size_t) H_q * (size_t) T * (size_t) B_q;
    const size_t k_nel = (size_t) S_v * (size_t) H_k * (size_t) T * (size_t) B_k;
    const size_t v_nel = (size_t) S_v * (size_t) H   * (size_t) T * (size_t) B;
    const size_t g_nel = (size_t) G_d * (size_t) H   * (size_t) T * (size_t) B;
    const size_t b_nel = (size_t) H   * (size_t) T   * (size_t) B;
    std::memset(gq_out,    0, q_nel * sizeof(float));
    std::memset(gk_out,    0, k_nel * sizeof(float));
    std::memset(gv_out,    0, v_nel * sizeof(float));
    std::memset(gg_out,    0, g_nel * sizeof(float));
    std::memset(gbeta_out, 0, b_nel * sizeof(float));
    if (gstate_out) {
        std::memset(gstate_out, 0, (size_t) S_v * (size_t) S_v * (size_t) H * (size_t) B * sizeof(float));
    }

    const bool    kda     = (G_d == S_v);
    const float   scale   = 1.0f / std::sqrt((float) S_v);
    const int64_t rq3     = B / B_q;
    const int64_t rk3     = B / B_k;
    const int64_t n_tasks = B * H;
    const size_t  ss      = (size_t) S_v * (size_t) S_v;
    const int     use_t   = (n_threads > 1 && n_tasks > 1) ? std::min<int>(n_threads, (int) n_tasks) : 1;
    const bool    share_qk = (use_t > 1) && (H_q < H || H_k < H || B_q < B || B_k < B);

    auto run_range = [&](int64_t ir0, int64_t ir1, float * dq_dst, float * dk_dst) {
        std::vector<float> M_hist((size_t) (T + 1) * ss);
        std::vector<float> diff_hist((size_t) T * (size_t) S_v);
        std::vector<float> delta_hist((size_t) T * (size_t) S_v);
        std::vector<float> dM(ss);
        std::vector<float> d_pred((size_t) S_v), decay((size_t) S_v);

        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t h   = ir % H;
            const int64_t b   = ir / H;
            const int64_t iq1 = h % H_q;
            const int64_t ik1 = h % H_k;
            const int64_t iq3 = b / rq3;
            const int64_t ik3 = b / rk3;

            if (state_init) {
                std::memcpy(M_hist.data(), state_init + (size_t) (b * H + h) * ss, ss * sizeof(float));
            } else {
                std::memset(M_hist.data(), 0, ss * sizeof(float));
            }

            // 1. Exact forward replay for (b, h) storing state trajectory M_hist[0..T]
            for (int64_t t = 0; t < T; ++t) {
                const float * k_t    = k + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
                const float * v_t    = v + (size_t) (((b   * T + t) * H   + h  ) * S_v);
                const float * g_t    = g + (size_t) (((b   * T + t) * H   + h  ) * G_d);
                const float   beta_t = beta[(size_t) ((b * T + t) * H + h)];
                const float * M_prev = M_hist.data() + (size_t) t * ss;
                float *       M_cur  = M_hist.data() + (size_t) (t + 1) * ss;
                float *       df_t   = diff_hist.data()  + (size_t) t * (size_t) S_v;
                float *       dl_t   = delta_hist.data() + (size_t) t * (size_t) S_v;

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) decay[(size_t) i] = std::exp(std::clamp(g_t[i], -60.0f, 20.0f));
                    for (int64_t j = 0; j < S_v; ++j) {
                        const float * mp = M_prev + (size_t) j * (size_t) S_v;
                        float *       mc = M_cur  + (size_t) j * (size_t) S_v;
                        float pred = 0.0f;
                        for (int64_t i = 0; i < S_v; ++i) {
                            const float mt = mp[i] * decay[(size_t) i];
                            mc[i] = mt;
                            pred += mt * k_t[i];
                        }
                        const float diff = v_t[j] - pred;
                        const float del  = diff * beta_t;
                        df_t[j] = diff;
                        dl_t[j] = del;
                        for (int64_t i = 0; i < S_v; ++i) mc[i] += del * k_t[i];
                    }
                } else {
                    const float a = std::exp(std::clamp(g_t[0], -60.0f, 20.0f));
                    for (int64_t j = 0; j < S_v; ++j) {
                        const float * mp = M_prev + (size_t) j * (size_t) S_v;
                        float *       mc = M_cur  + (size_t) j * (size_t) S_v;
                        float pred = 0.0f;
                        for (int64_t i = 0; i < S_v; ++i) {
                            const float mt = mp[i] * a;
                            mc[i] = mt;
                            pred += mt * k_t[i];
                        }
                        const float diff = v_t[j] - pred;
                        const float del  = diff * beta_t;
                        df_t[j] = diff;
                        dl_t[j] = del;
                        for (int64_t i = 0; i < S_v; ++i) mc[i] += del * k_t[i];
                    }
                }
            }

            // 2. Exact reverse-mode BPTT from t = T - 1 down to 0
            std::memset(dM.data(), 0, ss * sizeof(float));
            for (int64_t t = T - 1; t >= 0; --t) {
                const float * q_t    = q          + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
                const float * k_t    = k          + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
                const float * g_t    = g          + (size_t) (((b   * T + t) * H   + h  ) * G_d);
                const float   beta_t = beta[(size_t) ((b * T + t) * H + h)];
                const float * dy_t   = g_attn_out + (size_t) (((b   * T + t) * H   + h  ) * S_v);
                const float * M_prev = M_hist.data() + (size_t) t * ss;
                const float * M_cur  = M_hist.data() + (size_t) (t + 1) * ss;
                const float * df_t   = diff_hist.data()  + (size_t) t * (size_t) S_v;
                const float * dl_t   = delta_hist.data() + (size_t) t * (size_t) S_v;

                float * dq_t = dq_dst + (size_t) (((iq3 * T + t) * H_q + iq1) * S_v);
                float * dk_t = dk_dst + (size_t) (((ik3 * T + t) * H_k + ik1) * S_v);
                float * dv_t = gv_out + (size_t) (((b   * T + t) * H   + h  ) * S_v);
                float * dg_t = gg_out + (size_t) (((b   * T + t) * H   + h  ) * G_d);

                for (int64_t j = 0; j < S_v; ++j) {
                    const float   dys = scale * dy_t[j];
                    const float * mc  = M_cur + (size_t) j * (size_t) S_v;
                    float *       dm  = dM.data() + (size_t) j * (size_t) S_v;
                    for (int64_t i = 0; i < S_v; ++i) {
                        dq_t[i] += dys * mc[i];
                        dm[i]   += dys * q_t[i];
                    }
                }

                float dbeta = 0.0f;
                for (int64_t j = 0; j < S_v; ++j) {
                    const float * dm  = dM.data() + (size_t) j * (size_t) S_v;
                    const float   del = dl_t[j];
                    float dd = 0.0f;
                    for (int64_t i = 0; i < S_v; ++i) {
                        dd      += dm[i] * k_t[i];
                        dk_t[i] += dm[i] * del;
                    }
                    dbeta += dd * df_t[j];
                    const float ddiff = beta_t * dd;
                    dv_t[j] = ddiff;
                    d_pred[(size_t) j] = -ddiff;
                }
                gbeta_out[(size_t) ((b * T + t) * H + h)] = dbeta;

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) decay[(size_t) i] = std::exp(std::clamp(g_t[i], -60.0f, 20.0f));
                    for (int64_t j = 0; j < S_v; ++j) {
                        const float   dp = d_pred[(size_t) j];
                        const float * mp = M_prev + (size_t) j * (size_t) S_v;
                        float *       dm = dM.data() + (size_t) j * (size_t) S_v;
                        for (int64_t i = 0; i < S_v; ++i) {
                            const float a   = decay[(size_t) i];
                            const float mt  = mp[i] * a;
                            dk_t[i]        += dp * mt;
                            const float dmt = dm[i] + dp * k_t[i];
                            dg_t[i]        += dmt * mt;
                            dm[i]           = dmt * a;
                        }
                    }
                } else {
                    const float a = std::exp(std::clamp(g_t[0], -60.0f, 20.0f));
                    double dg_sum = 0.0;
                    for (int64_t j = 0; j < S_v; ++j) {
                        const float   dp = d_pred[(size_t) j];
                        const float * mp = M_prev + (size_t) j * (size_t) S_v;
                        float *       dm = dM.data() + (size_t) j * (size_t) S_v;
                        for (int64_t i = 0; i < S_v; ++i) {
                            const float mt  = mp[i] * a;
                            dk_t[i]        += dp * mt;
                            const float dmt = dm[i] + dp * k_t[i];
                            dg_sum         += (double) dmt * (double) mt;
                            dm[i]           = dmt * a;
                        }
                    }
                    dg_t[0] = (float) dg_sum;
                }
            }

            if (gstate_out) {
                std::memcpy(gstate_out + (size_t) (b * H + h) * ss, dM.data(), ss * sizeof(float));
            }
        }
    };

    if (use_t <= 1) {
        run_range(0, n_tasks, gq_out, gk_out);
    } else if (!share_qk) {
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t ir0 = (n_tasks * tid) / use_t;
            const int64_t ir1 = (n_tasks * (tid + 1)) / use_t;
            workers.emplace_back(run_range, ir0, ir1, gq_out, gk_out);
        }
        for (auto & th : workers) th.join();
    } else {
        std::vector<std::vector<float>> dq_parts((size_t) use_t, std::vector<float>(q_nel, 0.0f));
        std::vector<std::vector<float>> dk_parts((size_t) use_t, std::vector<float>(k_nel, 0.0f));
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t ir0 = (n_tasks * tid) / use_t;
            const int64_t ir1 = (n_tasks * (tid + 1)) / use_t;
            workers.emplace_back(run_range, ir0, ir1, dq_parts[(size_t) tid].data(), dk_parts[(size_t) tid].data());
        }
        for (auto & th : workers) th.join();
        for (int tid = 0; tid < use_t; ++tid) {
            const float * qp = dq_parts[(size_t) tid].data();
            const float * kp = dk_parts[(size_t) tid].data();
            for (size_t i = 0; i < q_nel; ++i) gq_out[i] += qp[i];
            for (size_t i = 0; i < k_nel; ++i) gk_out[i] += kp[i];
        }
    }
    return true;
}

// =================================================================================================
// 2. Shared Native C++/CUDA Reverse-Mode Tape (Supports BF16/F16/F32/Q8_0/NVFP4/MXFP4/AmpInt+!)
// =================================================================================================

namespace {

static inline ggml_backend_buffer_t tensor_backing_buffer(const ggml_tensor * t) {
    while (t && t->view_src) t = t->view_src;
    return t ? t->buffer : nullptr;
}

static bool dequantize_weight_rows_f32(
        const ggml_tensor * w,
        int64_t row_start,
        int64_t n_rows,
        int64_t expert_idx,
        std::vector<float> & out_f32,
        int n_threads = 1) {
    ggml_backend_buffer_t buf = tensor_backing_buffer(w);
    if (!w || !buf || !w->data || n_rows <= 0) return false;
    const int64_t K = w->ne[0];
    const int64_t M = std::max<int64_t>(1, w->ne[1]);
    const int64_t E = std::max<int64_t>(1, w->ne[2]);
    if (K <= 0 || row_start < 0 || row_start + n_rows > M || expert_idx < 0 || expert_idx >= E) return false;

    out_f32.resize((size_t) n_rows * (size_t) K);
    const int nt = std::max(1, n_threads);

    if (ai4_v3_is_slab16_decode_type(w->type) || w->type == GGML_TYPE_S4G64 || ggml_is_aitvl(w->type)) {
        const bool s4 = w->type == GGML_TYPE_S4G64;
        const bool vl = ggml_is_aitvl(w->type);
        const size_t slab_b = s4 ? ggml_s4g64_slab_nbytes(K)
                            : vl ? ggml_aitvl_slab_nbytes(w->type, K)
                                 : ggml_ai4_slab_nbytes(w->type, K);
        if (slab_b == 0 || (M % 16) != 0) return false;
        const size_t slice_b = (size_t) (M / 16) * slab_b;
        const size_t exp_stride = (E > 1 && w->nb[2] >= slice_b) ? w->nb[2] : slice_b;
        const int64_t g0 = row_start / 16;
        const int64_t g1 = (row_start + n_rows + 15) / 16;
        const int64_t n_slabs = g1 - g0;
        const size_t read_b = (size_t) n_slabs * slab_b;
        const size_t byte_off = (size_t) expert_idx * exp_stride + (size_t) g0 * slab_b;

        std::vector<uint8_t> raw(read_b);
        ggml_backend_tensor_get(w, raw.data(), byte_off, read_b);
        auto decode = [&](int64_t g, float * dst) {
            return s4 ? ggml_s4g64_dequantize_slab(raw.data(), K, g - g0, dst)
                 : vl ? ggml_aitvl_dequantize_slab(w->type, raw.data(), K, g - g0, dst)
                      : ggml_ai4_dequantize_slab(w->type, raw.data(), K, g - g0, dst);
        };

        const int use_t = (nt > 1 && n_slabs >= 16) ? std::min<int>(nt, (int) n_slabs) : 1;
        if (use_t == 1) {
            std::vector<float> slab_f32((size_t) 16 * (size_t) K);
            for (int64_t g = g0; g < g1; ++g) {
                if (!decode(g, slab_f32.data())) return false;
                for (int r = 0; r < 16; ++r) {
                    const int64_t gr = g * 16 + r;
                    if (gr < row_start || gr >= row_start + n_rows) continue;
                    std::memcpy(out_f32.data() + (size_t) (gr - row_start) * (size_t) K,
                                slab_f32.data() + (size_t) r * (size_t) K,
                                (size_t) K * sizeof(float));
                }
            }
            return true;
        }
        std::vector<uint8_t> ok_flags((size_t) use_t, 1u);
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t s0 = g0 + (n_slabs * tid) / use_t;
            const int64_t s1 = g0 + (n_slabs * (tid + 1)) / use_t;
            workers.emplace_back([&, tid, s0, s1]() {
                std::vector<float> slab_f32((size_t) 16 * (size_t) K);
                for (int64_t g = s0; g < s1; ++g) {
                    if (!decode(g, slab_f32.data())) {
                        ok_flags[(size_t) tid] = 0u;
                        return;
                    }
                    for (int r = 0; r < 16; ++r) {
                        const int64_t gr = g * 16 + r;
                        if (gr < row_start || gr >= row_start + n_rows) continue;
                        std::memcpy(out_f32.data() + (size_t) (gr - row_start) * (size_t) K,
                                    slab_f32.data() + (size_t) r * (size_t) K,
                                    (size_t) K * sizeof(float));
                    }
                }
            });
        }
        for (auto & th : workers) th.join();
        for (uint8_t f : ok_flags) if (!f) return false;
        return true;
    }

    const size_t row_bytes = ggml_row_size(w->type, K);
    const size_t row_stride = (M > 1 && w->nb[1] >= row_bytes) ? w->nb[1] : row_bytes;
    const size_t tight_slice = (size_t) M * row_stride;
    const size_t slice_stride = (E > 1 && w->nb[2] >= tight_slice) ? w->nb[2] : tight_slice;
    const size_t byte_off = (size_t) expert_idx * slice_stride + (size_t) row_start * row_stride;
    const size_t read_bytes = (size_t) (n_rows - 1) * row_stride + row_bytes;

    std::vector<uint8_t> raw(read_bytes);
    ggml_backend_tensor_get(w, raw.data(), byte_off, read_bytes);

    if (w->type == GGML_TYPE_F32) {
        if (row_stride == row_bytes) {
            std::memcpy(out_f32.data(), raw.data(), read_bytes);
        } else {
            for (int64_t r = 0; r < n_rows; ++r) {
                std::memcpy(out_f32.data() + (size_t) r * (size_t) K, raw.data() + (size_t) r * row_stride, row_bytes);
            }
        }
        return true;
    }
    const auto * tr = ggml_get_type_traits(w->type);
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && (!tr || !tr->to_float)) return false;

    auto deq_range = [&](int64_t r0, int64_t r1) {
        if (w->type == GGML_TYPE_F16) {
            for (int64_t r = r0; r < r1; ++r) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data() + (size_t) r * row_stride),
                                       out_f32.data() + (size_t) r * (size_t) K, K);
            }
        } else if (w->type == GGML_TYPE_BF16) {
            for (int64_t r = r0; r < r1; ++r) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data() + (size_t) r * row_stride),
                                       out_f32.data() + (size_t) r * (size_t) K, K);
            }
        } else {
            for (int64_t r = r0; r < r1; ++r) {
                tr->to_float(raw.data() + (size_t) r * row_stride, out_f32.data() + (size_t) r * (size_t) K, K);
            }
        }
    };

    const int use_t = (nt > 1 && n_rows >= 256) ? std::min<int>(nt, (int) (n_rows / 64)) : 1;
    if (use_t <= 1) {
        deq_range(0, n_rows);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int tid = 0; tid < use_t; ++tid) {
            const int64_t r0 = (n_rows * tid) / use_t;
            const int64_t r1 = (n_rows * (tid + 1)) / use_t;
            workers.emplace_back(deq_range, r0, r1);
        }
        for (auto & th : workers) th.join();
    }
    return true;
}

// [HILO] activation VJP of one expert slice of a row-split weight: G_in [T, K] += G_out [T, m_logical] @ W [m_logical, K],
// where packed row p of .hi then .lo holds logical row perm[p] (-1: padding). The tiers are frozen weights: no weight gradient.
static bool hilo_mul_mat_bwd_f32(
        const ggml_tensor * w_hi, const ggml_tensor * w_lo, const int32_t * perm, int64_t m_logical, int64_t expert_idx,
        const float * g_out, int64_t T, float * g_in, bool use_cuda, int n_threads) {
    constexpr int64_t kRowBlk = 8192;
    const int64_t K = w_hi->ne[0];
    std::vector<float> w_blk, g_blk;
    int64_t p_base = 0;
    for (const ggml_tensor * w : { w_hi, w_lo }) {
        const int64_t m = w->ne[1];
        for (int64_t r0 = 0; r0 < m; r0 += kRowBlk) {
            const int64_t mr = std::min<int64_t>(kRowBlk, m - r0);
            if (!dequantize_weight_rows_f32(w, r0, mr, expert_idx, w_blk, n_threads)) return false;
            g_blk.assign((size_t) T * (size_t) mr, 0.0f);
            const int32_t * pp = perm + p_base + r0;
            for (int64_t t = 0; t < T; ++t) {
                const float * gt = g_out + (size_t) t * (size_t) m_logical;
                float * dst = g_blk.data() + (size_t) t * (size_t) mr;
                for (int64_t j = 0; j < mr; ++j) {
                    if (pp[j] >= 0 && pp[j] < m_logical) dst[j] = gt[pp[j]];
                }
            }
            bool gpu_ok = false;
#ifdef GGML_USE_CUDA
            if (use_cuda && T * mr * K >= 65536LL) {
                gpu_ok = amp_yaqa_cuda_gemm_nn(g_blk.data(), T, mr, w_blk.data(), K, g_in, /*accumulate=*/true);
            }
#else
            (void) use_cuda;
#endif
            if (!gpu_ok) {
                matmul_cpu_nn(g_blk.data(), T, mr, w_blk.data(), K, g_in, /*accumulate=*/true, n_threads);
            }
        }
        p_base += m;
    }
    return true;
}

static bool capture_tensor_f32(const ggml_tensor * t, std::vector<float> & out, int64_t max_nel = 16777216LL) {
    ggml_backend_buffer_t buf = tensor_backing_buffer(t);
    if (!t || !buf || !t->data) return false;
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t nel = ne0 * ne1 * ne2 * ne3;
    if (nel <= 0 || nel > max_nel) return false;

    const size_t nb = ggml_nbytes(t);
    const bool is_host = ggml_backend_buffer_is_host(buf);
    // Zero-double-copy fast path for contiguous F32 (99% of captured forward activations!)
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->nb[0] == sizeof(float)) {
        out.resize((size_t) nel);
        if (is_host) {
            std::memcpy(out.data(), t->data, (size_t) nel * sizeof(float));
        } else if (!amp_polish_cuda_pinned_d2h(t->data, out.data(), (size_t) nel * sizeof(float))) {
            ggml_backend_tensor_get(t, out.data(), 0, (size_t) nel * sizeof(float));
        }
        return true;
    }

    std::vector<char> raw(nb);
    if (is_host) {
        std::memcpy(raw.data(), t->data, nb);
    } else {
        ggml_backend_tensor_get(t, raw.data(), 0, nb);
    }

    if (t->type == GGML_TYPE_F32) {
        return amp_cal_gather_strided_f32(
            raw.data(), nb, ne0, ne1, ne2, ne3,
            t->nb[0], t->nb[1], t->nb[2], t->nb[3], out);
    }
    if (t->type == GGML_TYPE_F16) {
        out.resize((size_t) nel);
        if (ggml_is_contiguous(t) && t->nb[0] == sizeof(ggml_fp16_t)) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), out.data(), nel);
            return true;
        }
        size_t pos = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3)
            for (int64_t i2 = 0; i2 < ne2; ++i2)
                for (int64_t i1 = 0; i1 < ne1; ++i1)
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const size_t boff = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                            (size_t) i1 * t->nb[1] + (size_t) i0 * t->nb[0];
                        if (boff + sizeof(ggml_fp16_t) > nb) return false;
                        ggml_fp16_t h;
                        std::memcpy(&h, raw.data() + boff, sizeof(h));
                        out[pos++] = ggml_fp16_to_fp32(h);
                    }
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        out.resize((size_t) nel);
        if (ggml_is_contiguous(t) && t->nb[0] == sizeof(ggml_bf16_t)) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), out.data(), nel);
            return true;
        }
        size_t pos = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3)
            for (int64_t i2 = 0; i2 < ne2; ++i2)
                for (int64_t i1 = 0; i1 < ne1; ++i1)
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const size_t boff = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                            (size_t) i1 * t->nb[1] + (size_t) i0 * t->nb[0];
                        if (boff + sizeof(ggml_bf16_t) > nb) return false;
                        ggml_bf16_t b;
                        std::memcpy(&b, raw.data() + boff, sizeof(b));
                        out[pos++] = ggml_bf16_to_fp32(b);
                    }
        return true;
    }
    return false;
}

static bool capture_tensor_i64(const ggml_tensor * t, std::vector<int64_t> & out) {
    ggml_backend_buffer_t buf = tensor_backing_buffer(t);
    if (!t || !buf || !t->data) return false;
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t nel = ne0 * ne1 * ne2 * ne3;
    if (nel <= 0 || nel > 1048576LL) return false;
    const bool is_host = ggml_backend_buffer_is_host(buf);
    if (t->type == GGML_TYPE_I64) {
        out.resize((size_t) nel);
        if (ggml_is_contiguous(t) && t->nb[0] == sizeof(int64_t)) {
            if (is_host) std::memcpy(out.data(), t->data, (size_t) nel * sizeof(int64_t));
            else         ggml_backend_tensor_get(t, out.data(), 0, (size_t) nel * sizeof(int64_t));
            return true;
        }
        const size_t nb = ggml_nbytes(t);
        if (nb < sizeof(int64_t)) return false;
        std::vector<char> raw(nb);
        if (is_host) std::memcpy(raw.data(), t->data, nb);
        else         ggml_backend_tensor_get(t, raw.data(), 0, nb);
        size_t pos = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3)
            for (int64_t i2 = 0; i2 < ne2; ++i2)
                for (int64_t i1 = 0; i1 < ne1; ++i1)
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const size_t boff = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                            (size_t) i1 * t->nb[1] + (size_t) i0 * t->nb[0];
                        if (boff + sizeof(int64_t) > nb) return false;
                        int64_t v = 0;
                        std::memcpy(&v, raw.data() + boff, sizeof(v));
                        out[pos++] = v;
                    }
        return true;
    }
    if (t->type == GGML_TYPE_I32) {
        out.resize((size_t) nel);
        if (ggml_is_contiguous(t) && t->nb[0] == sizeof(int32_t)) {
            std::vector<int32_t> tmp((size_t) nel);
            if (is_host) std::memcpy(tmp.data(), t->data, (size_t) nel * sizeof(int32_t));
            else         ggml_backend_tensor_get(t, tmp.data(), 0, (size_t) nel * sizeof(int32_t));
            for (int64_t i = 0; i < nel; ++i) out[(size_t) i] = (int64_t) tmp[(size_t) i];
            return true;
        }
        const size_t nb = ggml_nbytes(t);
        if (nb < sizeof(int32_t)) return false;
        std::vector<char> raw(nb);
        if (is_host) std::memcpy(raw.data(), t->data, nb);
        else         ggml_backend_tensor_get(t, raw.data(), 0, nb);
        size_t pos = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3)
            for (int64_t i2 = 0; i2 < ne2; ++i2)
                for (int64_t i1 = 0; i1 < ne1; ++i1)
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const size_t boff = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                            (size_t) i1 * t->nb[1] + (size_t) i0 * t->nb[0];
                        if (boff + sizeof(int32_t) > nb) return false;
                        int32_t v = 0;
                        std::memcpy(&v, raw.data() + boff, sizeof(v));
                        out[pos++] = (int64_t) v;
                    }
        return true;
    }
    return false;
}

static bool capture_tensor_i32(const ggml_tensor * t, std::vector<int32_t> & out) {
    ggml_backend_buffer_t buf = tensor_backing_buffer(t);
    if (!t || !buf || !t->data || t->type != GGML_TYPE_I32) return false;
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t nel = ne0 * ne1 * ne2 * ne3;
    if (nel <= 0 || nel > 1048576LL) return false;
    const bool is_host = ggml_backend_buffer_is_host(buf);
    if (ggml_is_contiguous(t) && t->nb[0] == sizeof(int32_t)) {
        out.resize((size_t) nel);
        if (is_host) {
            std::memcpy(out.data(), t->data, (size_t) nel * sizeof(int32_t));
        } else {
            ggml_backend_tensor_get(t, out.data(), 0, (size_t) nel * sizeof(int32_t));
        }
        return true;
    }
    const size_t nb = ggml_nbytes(t);
    if (nb < sizeof(int32_t)) return false;
    std::vector<char> raw(nb);
    if (is_host) {
        std::memcpy(raw.data(), t->data, nb);
    } else {
        ggml_backend_tensor_get(t, raw.data(), 0, nb);
    }
    out.resize((size_t) nel);
    size_t pos = 0;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    const size_t boff = (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                        (size_t) i1 * t->nb[1] + (size_t) i0 * t->nb[0];
                    if (boff + sizeof(int32_t) > nb) return false;
                    int32_t v = 0;
                    std::memcpy(&v, raw.data() + boff, sizeof(v));
                    out[pos++] = v;
                }
            }
        }
    }
    return true;
}

static inline float rope_yarn_ramp_f(float low, float high, int64_t i0) {
    const float y = ((float) (i0 / 2) - low) / std::max(0.001f, high - low);
    return 1.0f - std::clamp(y, 0.0f, 1.0f);
}

static inline void rope_yarn_cs(
        float theta_extrap, float freq_scale, const float corr_dims[2], int64_t i0,
        float ext_factor, float mscale, float & c_out, float & s_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = rope_yarn_ramp_f(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * std::log(1.0f / std::max(freq_scale, 1e-6f));
    }
    c_out = std::cos(theta) * mscale;
    s_out = std::sin(theta) * mscale;
}

static const ggml_tensor * unwrap_weight_tensor(const ggml_tensor * t) {
    while (t && (t->view_src != nullptr || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CONT)) {
        t = t->view_src ? t->view_src : t->src[0];
    }
    return t;
}

static bool is_whole_row_scale_format(ggml_type wt) {
    // Per-segment scale formats (AIT25V has n_sp = n_seg > 1 per row) remain on the legacy path.
    return wt != GGML_TYPE_AIT25V;
}

static constexpr int kMaxTapeSrc = GGML_MAX_SRC;

struct TapeNode {
    const ggml_tensor * ptr        = nullptr;
    ggml_op             op         = GGML_OP_NONE;
    int32_t             op_params[16] = {};
    int64_t             ne[4]      = { 1, 1, 1, 1 };
    size_t              nb[4]      = { 0, 0, 0, 0 };
    ggml_type           type       = GGML_TYPE_F32;
    const ggml_tensor * src[kMaxTapeSrc] = {};
    const ggml_tensor * view_src   = nullptr;
    size_t              view_offs  = 0;
    std::string         name;
    bool                has_val           = false;
    bool                has_gpu_val       = false;
    bool                has_spill_val     = false;
    bool                aux_gpu_mask_ok   = false;
    bool                aux_gpu_mask_fail_after_write = false;
    void *              gpu_native_ptr    = nullptr; // owned by Impl::gpu_act_pool (reset per sequence)
    ggml_type           gpu_native_type   = GGML_TYPE_F32;
    void *              spill_native_ptr  = nullptr; // owned by Impl::pinned_spill_pool (reset per sequence)
    ggml_type           spill_native_type = GGML_TYPE_F32;
    float *             gpu_val           = nullptr; // alias to gpu_native_ptr when gpu_native_type == F32
    int64_t             gpu_nel           = 0;
    float *             aux_gpu_mask      = nullptr; // GPU-unpacked 1-bit attention mask [rows * kv]
    int64_t             aux_gpu_mask_nel  = 0;
    std::vector<float>  val_f32;
    std::vector<int32_t> val_i32;
    std::vector<int64_t> val_i64;
    std::vector<float>   aux_f32;   // Optional leaf tensor (e.g. ROPE freq_factors, DSV4_HC_COMB scale)
    std::vector<float>   aux_f32_2; // Optional 2nd leaf tensor (e.g. DSV4_HC_COMB base)
    std::vector<int32_t> aux_i32;   // Optional leaf tensor (e.g. ROPE pos, MUL_MAT_ID ids, GET_ROWS ids)
    std::vector<int64_t> aux_i64;   // Optional leaf tensor (e.g. SET_ROWS row indices)
};

// One actionable message for every strict-tape failure: which op, why, and what the user can do.
static std::string amp_tape_strict_drop_msg(const std::string & op, const char * reason, size_t n_nodes = 1) {
    return "reverse tape cannot differentiate op " + op + (reason ? std::string(" (") + reason + ")" : std::string()) +
           " and would drop a non-zero gradient (" + std::to_string(n_nodes) + " node(s)); --yaqa does not support this "
           "architecture yet. Encode without --yaqa, or pass --allow-partial-tape to accept partial (biased) factors";
}

template <typename Fn>
static inline void parallel_for_range(int n_threads, int64_t n_items, int64_t min_par, Fn && fn) {
    if (n_items <= 0) return;
    if (n_threads <= 1 || n_items < min_par) {
        fn(0, n_items);
        return;
    }
    const int use_t = std::min<int>(n_threads, (int) std::max<int64_t>(1, n_items / std::max<int64_t>(1, min_par / 2)));
    if (use_t <= 1) {
        fn(0, n_items);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t) use_t);
    for (int tid = 0; tid < use_t; ++tid) {
        const int64_t i0 = (n_items * tid) / use_t;
        const int64_t i1 = (n_items * (tid + 1)) / use_t;
        workers.emplace_back([&, i0, i1]() { fn(i0, i1); });
    }
    for (auto & th : workers) th.join();
}

static inline void accum_broadcast(
        std::unordered_map<const ggml_tensor *, std::vector<float>> & grads,
        const ggml_tensor * dst_ptr,
        const int64_t dst_ne[4],
        const float * src_g,
        const int64_t src_ne[4],
        float sign = 1.0f,
        int n_threads = 1) {
    if (!dst_ptr || !src_g) return;
    const int64_t dst_nel = dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3];
    const int64_t src_nel = src_ne[0] * src_ne[1] * src_ne[2] * src_ne[3];
    if (dst_nel <= 0 || src_nel <= 0) return;

    auto & dg = grads[dst_ptr];
    const bool fresh = ((int64_t) dg.size() != dst_nel);
    if (dst_nel == src_nel) {
        if (fresh) {
            dg.resize((size_t) dst_nel);
            if (sign == 1.0f) {
                std::memcpy(dg.data(), src_g, (size_t) dst_nel * sizeof(float));
            } else {
                parallel_for_range(n_threads, dst_nel, 262144LL, [&](int64_t i0, int64_t i1) {
                    float * d = dg.data();
                    for (int64_t i = i0; i < i1; ++i) d[i] = sign * src_g[i];
                });
            }
            return;
        }
        if (sign == 1.0f) {
            parallel_for_range(n_threads, dst_nel, 262144LL, [&](int64_t i0, int64_t i1) {
                float * d = dg.data();
                for (int64_t i = i0; i < i1; ++i) d[i] += src_g[i];
            });
        } else {
            parallel_for_range(n_threads, dst_nel, 262144LL, [&](int64_t i0, int64_t i1) {
                float * d = dg.data();
                for (int64_t i = i0; i < i1; ++i) d[i] += sign * src_g[i];
            });
        }
        return;
    }
    if (fresh) dg.assign((size_t) dst_nel, 0.0f);

    // General 4D broadcast reduction (covers 1D norms, biases, channel scales, etc.)
    const int64_t d0 = dst_ne[0], d1 = dst_ne[1], d2 = dst_ne[2], d3 = dst_ne[3];
    const int64_t s0 = src_ne[0], s1 = src_ne[1], s2 = src_ne[2], s3 = src_ne[3];
    for (int64_t i3 = 0; i3 < s3; ++i3) {
        const int64_t j3 = (d3 == 1) ? 0 : (i3 % d3);
        for (int64_t i2 = 0; i2 < s2; ++i2) {
            const int64_t j2 = (d2 == 1) ? 0 : (i2 % d2);
            for (int64_t i1 = 0; i1 < s1; ++i1) {
                const int64_t j1 = (d1 == 1) ? 0 : (i1 % d1);
                const size_t soff = (size_t) (((i3 * s2 + i2) * s1 + i1) * s0);
                const size_t doff = (size_t) (((j3 * d2 + j2) * d1 + j1) * d0);
                if (d0 == s0) {
                    for (int64_t i0 = 0; i0 < s0; ++i0) dg[doff + (size_t) i0] += sign * src_g[soff + (size_t) i0];
                } else if (d0 == 1) {
                    float acc = 0.0f;
                    for (int64_t i0 = 0; i0 < s0; ++i0) acc += src_g[soff + (size_t) i0];
                    dg[doff] += sign * acc;
                } else {
                    for (int64_t i0 = 0; i0 < s0; ++i0) dg[doff + (size_t) (i0 % d0)] += sign * src_g[soff + (size_t) i0];
                }
            }
        }
    }
}

static inline void accum_move_or_add(
        std::unordered_map<const ggml_tensor *, std::vector<float>> & grads,
        const ggml_tensor * dst_ptr,
        const int64_t dst_ne[4],
        std::vector<float> && src_vec,
        int n_threads) {
    if (!dst_ptr || src_vec.empty()) return;
    const int64_t dst_nel = dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3];
    if ((int64_t) src_vec.size() != dst_nel) {
        accum_broadcast(grads, dst_ptr, dst_ne, src_vec.data(), dst_ne, 1.0f, n_threads);
        return;
    }
    auto & dg = grads[dst_ptr];
    if ((int64_t) dg.size() != dst_nel) {
        dg = std::move(src_vec);
        return;
    }
    parallel_for_range(n_threads, dst_nel, 262144LL, [&](int64_t i0, int64_t i1) {
        float * d = dg.data();
        const float * s = src_vec.data();
        for (int64_t i = i0; i < i1; ++i) d[i] += s[i];
    });
}

static inline float eval_broadcast_val(const std::vector<float> & v, const int64_t vne[4], int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const int64_t j0 = (vne[0] == 1) ? 0 : (i0 % vne[0]);
    const int64_t j1 = (vne[1] == 1) ? 0 : (i1 % vne[1]);
    const int64_t j2 = (vne[2] == 1) ? 0 : (i2 % vne[2]);
    const int64_t j3 = (vne[3] == 1) ? 0 : (i3 % vne[3]);
    return v[(size_t) (((j3 * vne[2] + j2) * vne[1] + j1) * vne[0] + j0)];
}

static inline float silu_f(float x) {
    const float s = 1.0f / (1.0f + std::exp(-std::clamp(x, -40.0f, 40.0f)));
    return x * s;
}

static inline float silu_deriv_f(float x) {
    const float s = 1.0f / (1.0f + std::exp(-std::clamp(x, -40.0f, 40.0f)));
    return s * (1.0f + x * (1.0f - s));
}

static inline float gelu_f(float x) {
    constexpr float c0 = 0.7978845608f; // sqrt(2/pi)
    const float t = std::tanh(c0 * (x + 0.044715f * x * x * x));
    return 0.5f * x * (1.0f + t);
}

static inline float gelu_deriv_f(float x) {
    constexpr float c0 = 0.7978845608f;
    const float inner = c0 * (x + 0.044715f * x * x * x);
    const float t = std::tanh(inner);
    const float dt = c0 * (1.0f + 3.0f * 0.044715f * x * x) * (1.0f - t * t);
    return 0.5f * (1.0f + t) + 0.5f * x * dt;
}

} // namespace

struct AmpReverseTape::Impl {
    bool                            recording           = false;
    bool                            polish_mode         = false;
    bool                            use_cuda            = false;
    bool                            enable_gdn_grad     = true;
    bool                            strict_unhandled    = false;
    bool                            skip_lm_head_capture = true;
    size_t                          n_dropped_ops       = 0;
    int                             n_threads           = 4;
    int32_t                         n_vocab             = 0;
    int32_t                         n_tok_cur           = 0;
    int32_t                         pos_offset          = 0;
    int32_t                         continue_from       = -1; // EXTREV-LONGCAL one-shot (see set_continue_from)
    int64_t                         base_val_cap        = 16777216LL; // EXTREV-LONGCAL set_capture_limits
    uint64_t                        large_cap_budget    = 0;
    uint64_t                        large_cap_used      = 0;
    bool                            large_cap_warned    = false;
    bool                            parallel_logit_grad = false;
    bool                            profile_first_seq   = false;
    int32_t                         seq_call_count      = 0;
    std::unordered_set<int>         warned_dropped_ops;
    std::string                     first_dropped_op;    // op name + reason of the first dropped non-zero gradient
    struct CaptureProfile {
        std::vector<ggml_op> ops;
        std::vector<int64_t> nels;
        std::vector<uint8_t> mask; // bit 0 = need val, bit 1 = need aux
    };
    static constexpr uint8_t CAP_NEED_VAL = 1u;
    static constexpr uint8_t CAP_NEED_AUX = 2u;

    // Bound the decoded mask, including padded query rows and head planes.
    int64_t                         max_mask_elems      = [] {
        const char * e = std::getenv("AMP_YAQA_MAX_MASK_ELEMS");
        const long long v = e ? std::atoll(e) : 0;
        return v > 0 ? (int64_t) v : (int64_t) 8388608;
    }();
    // AMP_YAQA_REQUIRE_MASK=1 (set by llama-amp-quantize when the model has sparse-attention indexer tensors): a supplied attention mask that was NOT captured
    // (too many elements) is an error in strict mode instead of a silent dense-attention gradient. Off by default because for plain
    // causal attention the null-mask path is exact (causality comes from pos_offset).
    bool                            require_mask        = [] { const char * e = std::getenv("AMP_YAQA_REQUIRE_MASK"); return e && e[0] == '1'; }();
    // YAQA can opt into LayerNorm and left padding. Polish always uses both handlers.
    bool                            m5_ops              = [] { const char * e = std::getenv("AMP_YAQA_M5_OPS"); return e && e[0] == '1'; }();
    double                          cb_d2h_ms           = 0.0;
    int32_t                         cap_nodes_taken     = 0;
    int8_t                          model_has_post_chain = -1; // -1 unknown, 0 no, 1 yes
    const CaptureProfile *          active_cap_prof     = nullptr;
    std::unordered_map<int64_t, CaptureProfile> cap_profiles;
#ifdef AMP_HAVE_TAPE_LIVE
    struct LivePlanEntry {
        std::vector<ggml_op>            ops;
        std::vector<int64_t>            nels;
        uint32_t                        active_hooks = 0u;
        amp_tape_live::GraphCapturePlan plan;
    };
    std::unordered_map<int64_t, LivePlanEntry> live_plans;
    const LivePlanEntry *           active_live_plan    = nullptr;
    amp_tape_live::LivenessTracker  live_tracker;
    bool                            live_miss_retry     = false;
    bool                            live_miss_hard_fail = false;
    uint32_t                        cur_active_hooks    = 0u;
#endif
    // S12: copy-free tape state (pre-allocation GGML_TENSOR_FLAG_OUTPUT flagging).
    bool                            copy_free_opt_in    = true; // further gated by AMP_POLISH_COPY_FREE_TAPE!=0 & gpu_tape_active()
    bool                            cf_attached         = false;
    bool                            cf_eval_cleared     = false;
    bool                            cf_active_for_next  = false;
    bool                            cf_last_safe        = false;
    bool                            cf_last_gf_flagged  = false;
    bool                            cf_used_this_seq    = false;
    int32_t                         n_seqs_cur          = 1;
    int                             tape_cuda_dev       = -1;
    int64_t                         eff_max_mask_elems() const {
        if (std::getenv("AMP_YAQA_MAX_MASK_ELEMS")) return max_mask_elems;
        return std::min<int64_t>(67108864LL, max_mask_elems * std::max<int64_t>(1, (int64_t) n_seqs_cur));
    }
    int32_t                         cf_nodes_flagged    = 0;
    uint64_t                        cf_flagged_bytes    = 0;
    int64_t                         cf_last_cap_key     = -1;
    int64_t                         cf_pending_cap_key  = -1;
    uint32_t                        cf_pending_hooks    = 0u;
    llama_context *                 cf_lctx             = nullptr;
    struct ggml_cgraph *            cf_last_gf_ptr      = nullptr;
    std::vector<ggml_tensor *>      cf_last_gf_nodes;
    std::vector<std::array<const ggml_tensor *, kMaxTapeSrc>> cf_last_gf_orig_src;
    std::vector<const ggml_tensor *> cf_last_gf_orig_view_src;
    std::unordered_set<int64_t>     cf_disabled_keys;
    bool                            any_hook_fired_this_seq = false;
    std::vector<uint8_t>            used_mask;
    AmpReverseTape::AmpRowMulFn           row_mul_fn;
    AmpReverseTape::AmpBuildCudaTargetsFn cuda_targets_fn;
    AmpReverseTape::AmpNeedLinearYFn      need_linear_y_fn;
    std::unordered_set<std::string> allowed_weights;
    std::unordered_set<std::string> target_weights;
    std::vector<TapeNode>           nodes;
    std::unordered_map<const ggml_tensor *, size_t> ptr_to_idx;
    std::unordered_map<std::string, size_t>         name_to_idx; // bridges ggml_backend_sched "<backend>#<orig>#<copy>" split copies
    int                                             sched_copies_bridged = 0;
    std::unordered_map<const ggml_tensor *, std::vector<float>> small_weight_cache;
    std::unordered_map<const ggml_tensor *, std::pair<float *, int64_t>> small_weight_gpu_cache;
    std::unordered_map<const ggml_tensor *, std::pair<float *, int64_t>> sweep_widen_cache;
    AmpGpuActSlabPool *             gpu_act_pool        = nullptr;
    AmpGpuGradPool *                gpu_grad_pool       = nullptr;
    AmpPinnedSpillPool *            pinned_spill_pool   = nullptr;
    std::mutex                      mu;

    // Timing/telemetry accumulated across sweep calls within a sequence run
    double ms_mulmat_deq      = 0.0;
    double ms_mulmat_gemm     = 0.0;
    double ms_hooks           = 0.0;
    double ms_flash           = 0.0;
    double ms_bwd_mm_ctrl     = 0.0;
    double ms_bwd_norm        = 0.0;
    double ms_bwd_ewise       = 0.0;
    double ms_bwd_shape       = 0.0;
    double ms_bwd_rope        = 0.0;
    double ms_bwd_ssm         = 0.0;
    double ms_bwd_gdn         = 0.0;
    double ms_bwd_ssm_conv    = 0.0;
    double ms_bwd_hc          = 0.0;
    double ms_bwd_set_rows_cpy = 0.0;
    double ms_bwd_d2h         = 0.0;
    double ms_bwd_h2d         = 0.0;
    double ms_bwd_alloc       = 0.0;
    double ms_bwd_sync        = 0.0;
    double ms_bwd_other       = 0.0;
    uint64_t cnt_gdn          = 0;
    uint64_t cnt_ssm_conv     = 0;
    uint64_t cnt_hc           = 0;
    uint64_t cnt_set_rows_cpy = 0;
    uint64_t cnt_d2h          = 0;
    uint64_t cnt_h2d          = 0;
    uint64_t cnt_alloc        = 0;
    uint64_t cnt_other        = 0;
    uint64_t bytes_d2h        = 0;
    uint64_t bytes_h2d        = 0;
    uint64_t bytes_alloc      = 0;
    uint64_t bytes_cap_vram   = 0;
    uint64_t bytes_cap_spill  = 0;
    bool   prof_this_seq      = false;
    bool   sync_timers        = false;
    int gpu_wcache_hits       = 0;
    int gpu_direct_hits       = 0;
    int gpu_flash_hits        = 0;
    std::atomic<uint64_t> cpu_mm_deq_fallbacks{0};
    std::atomic<uint64_t> cpu_mm_gemm_fallbacks{0};
    std::atomic<uint64_t> cpu_mmid_deq_fallbacks{0};
    std::atomic<uint64_t> cpu_mmid_gemm_fallbacks{0};
    int act_gpu_hits          = 0;
    int act_spill_hits        = 0;
    int act_host_hits         = 0;
    int gpu_bwd_ops           = 0;
    int cpu_bwd_ops           = 0;
    int gpu_d2h_syncs         = 0;
    int gpu_h2d_syncs         = 0;

    void sync_if_timer() {
#ifdef GGML_USE_CUDA
        if (prof_this_seq && sync_timers && gpu_tape_active()) {
            (void) amp_polish_gpu_sync();
        }
#endif
    }

    bool gpu_tape_active() const {
#ifdef GGML_USE_CUDA
        return use_cuda && amp_polish_gpu_tape_enabled();
#else
        return false;
#endif
    }

    bool copy_free_active() const {
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_LIVE)
        return copy_free_opt_in && gpu_tape_active() && AmpReverseTape::copy_free_tape_env_enabled();
#else
        return false;
#endif
    }

    void ensure_gpu_pools() {
#ifdef GGML_USE_CUDA
        if (!gpu_tape_active()) return;
        if (!gpu_act_pool)      gpu_act_pool      = amp_gpu_act_pool_create(0);
        if (!gpu_grad_pool)     gpu_grad_pool     = amp_gpu_grad_pool_create(0);
        if (!pinned_spill_pool) pinned_spill_pool = amp_pinned_spill_create(0);
#endif
    }

    void destroy_gpu_pools() {
#ifdef GGML_USE_CUDA
        if (gpu_grad_pool)     { amp_gpu_grad_pool_destroy(gpu_grad_pool);         gpu_grad_pool     = nullptr; }
        if (gpu_act_pool)      { amp_gpu_act_pool_destroy(gpu_act_pool);           gpu_act_pool      = nullptr; }
        if (pinned_spill_pool) { amp_pinned_spill_destroy(pinned_spill_pool);      pinned_spill_pool = nullptr; }
#endif
    }

    bool is_model_weight(const ggml_tensor * t) const {
        ggml_backend_buffer_t buf = tensor_backing_buffer(t);
        if (!t || !buf) return false;
        if (ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
        const std::string nm = GraphInspector::canonical_tensor_name(t->name);
        if (nm.empty()) return false;
        if (!allowed_weights.empty() && !allowed_weights.count(nm)) return false;
        return true;
    }

    bool skip_projection(const TapeNode & nd) const {
        if (!skip_lm_head_capture || (nd.op != GGML_OP_MUL_MAT && nd.op != GGML_OP_MUL_MAT_HILO) || nd.ne[0] < n_vocab) return false;
        const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
        if (!w) return false;
        const auto name = GraphInspector::canonical_tensor_name(w->name);
        return name == "output.weight" || name == "token_embd.weight" ||
               name == "output.weight.hi" || name == "token_embd.weight.hi";
    }

    void reset_nodes() {
#ifdef GGML_USE_CUDA
        if (gpu_grad_pool) {
            for (auto & kv : sweep_widen_cache) {
                if (kv.second.first && kv.second.second > 0) {
                    amp_gpu_grad_pool_release(gpu_grad_pool, kv.second.first, (size_t) kv.second.second);
                }
            }
        }
#endif
        sweep_widen_cache.clear();
        nodes.clear();
        ptr_to_idx.clear();
        name_to_idx.clear();
        small_weight_gpu_cache.clear();
        if (gpu_act_pool) amp_gpu_act_pool_reset(gpu_act_pool);
        if (pinned_spill_pool) amp_pinned_spill_reset(pinned_spill_pool);
        sched_copies_bridged = 0;
    }

    void record_live_miss_if_pruned(size_t idx, const TapeNode & nd, int operand) {
#ifdef AMP_HAVE_TAPE_LIVE
        if (active_live_plan && !active_live_plan->plan.full_capture_used &&
            idx < active_live_plan->plan.need_val.size() &&
            !active_live_plan->plan.need_val[idx] &&
            operand == -1) {
            if (any_hook_fired_this_seq) {
                // Never retry after hooks have already accumulated (+=) into caller state.
                live_miss_hard_fail = true;
                fprintf(stderr, "[amp-tape-live] MISS node=%zu op=%d name=%s after hook already fired - "
                                "aborting (rerun with AMP_TAPE_LIVENESS=0 to avoid double-counting gradients)\n",
                        idx, (int) nd.op, nd.name.c_str());
                return;
            }
            const auto act = live_tracker.report_miss(idx, nd.op, operand, nd.name.c_str(), stderr);
            if (act == amp_tape_live::MissAction::RetryFullCapture) {
                live_miss_retry = true;
            } else {
                live_miss_hard_fail = true;
            }
        }
#else
        (void) idx; (void) nd; (void) operand;
#endif
    }

    const float * get_gpu_val(const ggml_tensor * p, int64_t ne_out[4]) {
        if (!p || !gpu_tape_active()) return nullptr;
        ensure_gpu_pools();
        if (!gpu_act_pool) return nullptr;
        auto it = ptr_to_idx.find(p);
        if (it != ptr_to_idx.end()) {
            if (it->second < used_mask.size()) used_mask[it->second] |= CAP_NEED_VAL;
            auto & nd = nodes[it->second];
            if (nd.has_gpu_val && nd.gpu_native_ptr && nd.gpu_nel > 0) {
                if (nd.gpu_native_type == GGML_TYPE_F32) {
                    for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                    return static_cast<const float *>(nd.gpu_native_ptr);
                }
                if (nd.gpu_native_type == GGML_TYPE_F16 || nd.gpu_native_type == GGML_TYPE_BF16) {
                    auto wit = sweep_widen_cache.find(p);
                    if (wit != sweep_widen_cache.end() && wit->second.first) {
                        for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                        return wit->second.first;
                    }
                    const auto at0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    float * d_wide = gpu_grad_pool ? amp_gpu_grad_pool_acquire(gpu_grad_pool, (size_t) nd.gpu_nel) : nullptr;
                    if (prof_this_seq) {
                        ms_bwd_alloc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at0).count();
                        ++cnt_alloc;
                        bytes_alloc += (uint64_t) nd.gpu_nel * sizeof(float);
                    }
                    if (d_wide && amp_polish_gpu_widen_to_f32_async(nd.gpu_native_ptr, (int) nd.gpu_native_type, nd.gpu_nel, d_wide)) {
                        sweep_widen_cache.emplace(p, std::make_pair(d_wide, nd.gpu_nel));
                        for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                        return d_wide;
                    }
                    if (d_wide && gpu_grad_pool) amp_gpu_grad_pool_release(gpu_grad_pool, d_wide, (size_t) nd.gpu_nel);
                }
            }
            if (nd.has_spill_val && nd.spill_native_ptr && nd.gpu_nel > 0 &&
                (nd.spill_native_type == GGML_TYPE_F32 || nd.spill_native_type == GGML_TYPE_F16 || nd.spill_native_type == GGML_TYPE_BF16)) {
                auto wit = sweep_widen_cache.find(p);
                if (wit != sweep_widen_cache.end() && wit->second.first) {
                    for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                    return wit->second.first;
                }
                const auto at0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                float * d_wide = gpu_grad_pool ? amp_gpu_grad_pool_acquire(gpu_grad_pool, (size_t) nd.gpu_nel) : nullptr;
                if (prof_this_seq) {
                    ms_bwd_alloc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at0).count();
                    ++cnt_alloc;
                    bytes_alloc += (uint64_t) nd.gpu_nel * sizeof(float);
                }
                const auto ht0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const int eb = amp_polish_native_elem_bytes((int) nd.spill_native_type);
                const bool up_ok = d_wide && amp_polish_gpu_upload_native_to_f32(
                    nd.spill_native_ptr, (int) nd.spill_native_type, nd.gpu_nel, d_wide, nullptr);
                if (prof_this_seq) {
                    sync_if_timer();
                    ms_bwd_h2d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                    ++cnt_h2d;
                    bytes_h2d += (uint64_t) nd.gpu_nel * (uint64_t) std::max(0, eb);
                }
                if (up_ok) {
                    sweep_widen_cache.emplace(p, std::make_pair(d_wide, nd.gpu_nel));
                    ++gpu_h2d_syncs;
                    for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                    return d_wide;
                }
                if (d_wide && gpu_grad_pool) amp_gpu_grad_pool_release(gpu_grad_pool, d_wide, (size_t) nd.gpu_nel);
            }
            if (nd.has_val && !nd.val_f32.empty()) {
                const auto ht0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                float * d_slot = amp_gpu_act_pool_alloc(gpu_act_pool, nd.val_f32.size());
                if (d_slot && amp_polish_gpu_copy_h2d(nd.val_f32.data(), d_slot, (int64_t) nd.val_f32.size())) {
                    nd.has_gpu_val = true;
                    nd.gpu_native_ptr = d_slot;
                    nd.gpu_native_type = GGML_TYPE_F32;
                    nd.gpu_val = d_slot;
                    nd.gpu_nel = (int64_t) nd.val_f32.size();
                    ++gpu_h2d_syncs;
                    if (prof_this_seq) {
                        ms_bwd_h2d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                        ++cnt_h2d;
                        bytes_h2d += (uint64_t) nd.val_f32.size() * sizeof(float);
                    }
                    for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                    return d_slot;
                }
            }
            if (!nd.has_gpu_val && !nd.has_spill_val && !nd.has_val) {
                record_live_miss_if_pruned(it->second, nd, /*operand=*/-1);
            }
        }
        // Small weight or input leaf: cache directly in GPU activation slab pool for the sequence.
        ggml_backend_buffer_t pbuf = tensor_backing_buffer(p);
        const int64_t pnel = p->ne[0] * p->ne[1] * p->ne[2] * p->ne[3];
        if (pbuf && p->data && pnel > 0 && pnel <= 16777216LL &&
            (p->op == GGML_OP_NONE || ggml_backend_buffer_get_usage(pbuf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            auto git = small_weight_gpu_cache.find(p);
            if (git != small_weight_gpu_cache.end()) {
                for (int d = 0; d < 4; ++d) ne_out[d] = p->ne[d];
                return git->second.first;
            }
            const bool is_host = ggml_backend_buffer_is_host(pbuf);
            if (!is_host && ggml_is_contiguous(p) &&
                (p->type == GGML_TYPE_F32 || p->type == GGML_TYPE_F16 || p->type == GGML_TYPE_BF16) &&
                p->nb[0] == ggml_type_size(p->type)) {
                float * d_slot = amp_gpu_act_pool_alloc(gpu_act_pool, (size_t) pnel);
                if (d_slot && amp_polish_gpu_capture_to_f32(p->data, (int) p->type, pnel, d_slot)) {
                    small_weight_gpu_cache.emplace(p, std::make_pair(d_slot, pnel));
                    for (int d = 0; d < 4; ++d) ne_out[d] = p->ne[d];
                    return d_slot;
                }
            }
            const auto * hv = get_val(p, ne_out);
            if (hv && (int64_t) hv->size() == pnel) {
                const auto ht0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                float * d_slot = amp_gpu_act_pool_alloc(gpu_act_pool, (size_t) pnel);
                if (d_slot && amp_polish_gpu_copy_h2d(hv->data(), d_slot, pnel)) {
                    small_weight_gpu_cache.emplace(p, std::make_pair(d_slot, pnel));
                    ++gpu_h2d_syncs;
                    if (prof_this_seq) {
                        ms_bwd_h2d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                        ++cnt_h2d;
                        bytes_h2d += (uint64_t) pnel * sizeof(float);
                    }
                    return d_slot;
                }
            }
        }
        return nullptr;
    }

    const std::vector<float> * get_val(const ggml_tensor * p, int64_t ne_out[4]) {
        if (!p) return nullptr;
        auto it = ptr_to_idx.find(p);
        if (it != ptr_to_idx.end()) {
            if (it->second < used_mask.size()) used_mask[it->second] |= CAP_NEED_VAL;
            auto & nd = nodes[it->second];
            if (!nd.has_val && nd.has_spill_val && nd.spill_native_ptr && nd.gpu_nel > 0) {
                nd.val_f32.resize((size_t) nd.gpu_nel);
                if (nd.spill_native_type == GGML_TYPE_F32) {
                    std::memcpy(nd.val_f32.data(), nd.spill_native_ptr, (size_t) nd.gpu_nel * sizeof(float));
                    nd.has_val = true;
                } else if (nd.spill_native_type == GGML_TYPE_F16) {
                    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(nd.spill_native_ptr), nd.val_f32.data(), nd.gpu_nel);
                    nd.has_val = true;
                } else if (nd.spill_native_type == GGML_TYPE_BF16) {
                    ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(nd.spill_native_ptr), nd.val_f32.data(), nd.gpu_nel);
                    nd.has_val = true;
                } else {
                    nd.val_f32.clear();
                }
            }
            if (!nd.has_val && nd.has_gpu_val && nd.gpu_native_ptr && nd.gpu_nel > 0) {
                const auto dt0 = prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const int eb = amp_polish_native_elem_bytes((int) nd.gpu_native_type);
                nd.val_f32.resize((size_t) nd.gpu_nel);
                bool d2h_ok = false;
                if (nd.gpu_native_type == GGML_TYPE_F32) {
                    d2h_ok = amp_polish_gpu_copy_d2h(static_cast<const float *>(nd.gpu_native_ptr), nd.val_f32.data(), nd.gpu_nel);
                } else if (nd.gpu_native_type == GGML_TYPE_F16 || nd.gpu_native_type == GGML_TYPE_BF16) {
                    std::vector<uint16_t> raw((size_t) nd.gpu_nel);
                    if (amp_polish_gpu_copy_d2h_bytes(nd.gpu_native_ptr, raw.data(), (size_t) nd.gpu_nel * 2u)) {
                        if (nd.gpu_native_type == GGML_TYPE_F16) {
                            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), nd.val_f32.data(), nd.gpu_nel);
                        } else {
                            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), nd.val_f32.data(), nd.gpu_nel);
                        }
                        d2h_ok = true;
                    }
                }
                if (d2h_ok) {
                    nd.has_val = true;
                    ++gpu_d2h_syncs;
                    if (prof_this_seq) {
                        ms_bwd_d2h += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                        ++cnt_d2h;
                        bytes_d2h += (uint64_t) nd.gpu_nel * (uint64_t) std::max(0, eb);
                    }
                } else {
                    nd.val_f32.clear();
                }
            }
            if (nd.has_val) {
                for (int d = 0; d < 4; ++d) ne_out[d] = nd.ne[d];
                return &nd.val_f32;
            }
            if (!nd.has_gpu_val && !nd.has_spill_val) {
                record_live_miss_if_pruned(it->second, nd, /*operand=*/-1);
            }
        }
        // Small weight or input leaf (1D norms, 2D HC norms/base/scale, graph inputs): readable cleanly.
        ggml_backend_buffer_t pbuf = tensor_backing_buffer(p);
        const int64_t pnel = p->ne[0] * p->ne[1] * p->ne[2] * p->ne[3];
        if (pbuf && p->data && pnel > 0 && pnel <= 16777216LL &&
            (p->op == GGML_OP_NONE || ggml_backend_buffer_get_usage(pbuf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
            for (int d = 0; d < 4; ++d) ne_out[d] = p->ne[d];
            auto wit = small_weight_cache.find(p);
            if (wit == small_weight_cache.end()) {
                std::vector<float> wf;
                bool loaded = false;
                if (p->type == GGML_TYPE_F32 || p->type == GGML_TYPE_F16 || p->type == GGML_TYPE_BF16) {
                    loaded = capture_tensor_f32(p, wf);
                } else if (p->ne[2] == 1 && p->ne[3] == 1) {
                    loaded = dequantize_weight_rows_f32(p, 0, p->ne[1], 0, wf);
                }
                if (!loaded) return nullptr;
                wit = small_weight_cache.emplace(p, std::move(wf)).first;
            }
            return &wit->second;
        }
        return nullptr;
    }

    bool sweep_backward_impl(
            int start_idx,
            int min_stop_idx,
            std::unordered_map<const ggml_tensor *, std::vector<float>> & grads,
            const AmpBackwardHooks & hooks,
            std::string * err_out,
            bool materialize_out_grads = false);
};

AmpReverseTape::AmpReverseTape() : impl_(new Impl()) {}
AmpReverseTape::~AmpReverseTape() {
#ifdef GGML_USE_CUDA
    if (impl_) impl_->destroy_gpu_pools();
    if (impl_ && impl_->use_cuda) amp_yaqa_cuda_wcache_clear();
#endif
    delete impl_;
}

void AmpReverseTape::set_allowed_weights(const std::unordered_set<std::string> & names) {
    impl_->allowed_weights = names;
#ifdef AMP_HAVE_TAPE_LIVE
    impl_->live_plans.clear();
    impl_->active_live_plan = nullptr;
#endif
    impl_->cf_disabled_keys.clear();
    impl_->cf_last_gf_flagged = false;
    impl_->cf_last_gf_ptr = nullptr;
    impl_->cf_last_gf_nodes.clear();
    impl_->cf_last_gf_orig_src.clear();
    impl_->cf_last_gf_orig_view_src.clear();
}
void AmpReverseTape::set_target_weights(const std::unordered_set<std::string> & names) {
    impl_->target_weights = names;
    impl_->cap_profiles.clear();
#ifdef AMP_HAVE_TAPE_LIVE
    impl_->live_plans.clear();
    impl_->active_live_plan = nullptr;
#endif
    impl_->cf_disabled_keys.clear();
    impl_->cf_last_gf_flagged = false;
    impl_->cf_last_gf_ptr = nullptr;
    impl_->cf_last_gf_nodes.clear();
    impl_->cf_last_gf_orig_src.clear();
    impl_->cf_last_gf_orig_view_src.clear();
}
void AmpReverseTape::set_use_cuda(bool use_cuda) { impl_->use_cuda = use_cuda; }
void AmpReverseTape::set_n_threads(int n_threads) { impl_->n_threads = std::max(1, n_threads); }
void AmpReverseTape::set_n_vocab(int32_t n_vocab) { impl_->n_vocab = n_vocab; }

void AmpReverseTape::set_capture_limits(int64_t base_val_cap, uint64_t large_budget_bytes) {
    impl_->base_val_cap     = (base_val_cap > 0) ? base_val_cap : 16777216LL;
    impl_->large_cap_budget = large_budget_bytes;
}

void AmpReverseTape::set_continue_from(int32_t base_pos) {
    impl_->continue_from = (base_pos >= 0) ? base_pos : -1;
}
void AmpReverseTape::set_enable_gdn_grad(bool enable) {
    if (impl_->enable_gdn_grad != enable) {
        impl_->enable_gdn_grad = enable;
        impl_->cap_profiles.clear();
#ifdef AMP_HAVE_TAPE_LIVE
        impl_->live_plans.clear();
        impl_->active_live_plan = nullptr;
#endif
        impl_->cf_disabled_keys.clear();
        impl_->cf_last_gf_flagged = false;
        impl_->cf_last_gf_ptr = nullptr;
        impl_->cf_last_gf_nodes.clear();
    impl_->cf_last_gf_orig_src.clear();
    impl_->cf_last_gf_orig_view_src.clear();
    }
}
void AmpReverseTape::set_strict_unhandled(bool strict) { impl_->strict_unhandled = strict; }
size_t AmpReverseTape::n_dropped_ops() const { return impl_ ? impl_->n_dropped_ops : 0; }
void AmpReverseTape::set_parallel_logit_grad(bool enable) { impl_->parallel_logit_grad = enable; }
void AmpReverseTape::set_profile_first_seq(bool enable) { impl_->profile_first_seq = enable; }
void AmpReverseTape::set_need_linear_y_fn(AmpNeedLinearYFn fn) {
    impl_->need_linear_y_fn = std::move(fn);
    impl_->cap_profiles.clear();
#ifdef AMP_HAVE_TAPE_LIVE
    impl_->live_plans.clear();
    impl_->active_live_plan = nullptr;
#endif
    impl_->cf_disabled_keys.clear();
    impl_->cf_last_gf_flagged = false;
    impl_->cf_last_gf_ptr = nullptr;
    impl_->cf_last_gf_nodes.clear();
    impl_->cf_last_gf_orig_src.clear();
    impl_->cf_last_gf_orig_view_src.clear();
}
void AmpReverseTape::set_row_mul_fn(AmpRowMulFn fn) { impl_->row_mul_fn = std::move(fn); }
void AmpReverseTape::set_cuda_logit_targets_fn(AmpBuildCudaTargetsFn fn) { impl_->cuda_targets_fn = std::move(fn); }
void AmpReverseTape::clear_weight_cache() {
#ifdef GGML_USE_CUDA
    amp_yaqa_cuda_wcache_clear();
#endif
}

void AmpReverseTape::set_polish_mode(bool enable) {
    impl_->polish_mode = enable;
    impl_->cap_profiles.clear();
#ifdef AMP_HAVE_TAPE_LIVE
    impl_->live_plans.clear();
    impl_->active_live_plan = nullptr;
#endif
    impl_->cf_disabled_keys.clear();
    impl_->cf_last_gf_flagged = false;
    impl_->cf_last_gf_ptr = nullptr;
    impl_->cf_last_gf_nodes.clear();
    impl_->cf_last_gf_orig_src.clear();
    impl_->cf_last_gf_orig_view_src.clear();
    if (enable && !std::getenv("AMP_YAQA_MAX_MASK_ELEMS")) impl_->max_mask_elems = 16777216;
}

bool AmpReverseTape::copy_free_tape_env_enabled() {
    const char * e = std::getenv("AMP_POLISH_COPY_FREE_TAPE");
    if (!e || !e[0]) return true; // default ON when GPU tape is active
    return e[0] != '0';
}

void AmpReverseTape::set_copy_free_tape(bool enable) {
    impl_->copy_free_opt_in = enable;
}

void AmpReverseTape::detach_copy_free(llama_context * lctx) {
    auto & imp = *impl_;
    if (!lctx || imp.cf_lctx == lctx) {
        if (imp.cf_attached && imp.cf_lctx) {
            llama_set_pre_alloc_callback(imp.cf_lctx, nullptr, nullptr);
        }
        if (imp.cf_eval_cleared && imp.cf_lctx) {
            llama_set_eval_callback(imp.cf_lctx, AmpReverseTape::eval_callback, this);
        }
        imp.cf_attached = false;
        imp.cf_eval_cleared = false;
        imp.cf_active_for_next = false;
        imp.cf_lctx = nullptr;
        imp.cf_last_gf_ptr = nullptr;
        imp.cf_last_gf_flagged = false;
        imp.cf_last_gf_nodes.clear();
        imp.cf_last_gf_orig_src.clear();
        imp.cf_last_gf_orig_view_src.clear();
    }
}

bool AmpReverseTape::last_seq_used_copy_free() const {
    return impl_ && impl_->cf_used_this_seq;
}

#ifdef GGML_USE_CUDA
static bool amp_ptr_on_cuda_device(const void * ptr, int expected_dev) {
    if (!ptr || expected_dev < 0) return false;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice && attr.device == expected_dev;
}
#endif

static const ggml_tensor * amp_cf_root_tensor(const ggml_tensor * t) {
    const ggml_tensor * cur = t;
    int guard = 0;
    while (cur && cur->view_src && guard++ < 16) {
        cur = cur->view_src;
    }
    return cur;
}

void AmpReverseTape::pre_alloc_callback(struct ggml_cgraph * gf, void * user_data) {
    auto * self = reinterpret_cast<AmpReverseTape *>(user_data);
    if (!self || !self->impl_ || !gf) return;
    auto & imp = *self->impl_;
    imp.cf_last_gf_ptr = gf;
    imp.cf_last_gf_flagged = false;
    imp.cf_last_gf_nodes.clear();
    imp.cf_last_gf_orig_src.clear();
    imp.cf_last_gf_orig_view_src.clear();
    imp.cf_nodes_flagged = 0;
    imp.cf_flagged_bytes = 0;
    if (!imp.cf_active_for_next) return;
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_LIVE)
    auto lpit = imp.live_plans.find(imp.cf_pending_cap_key);
    if (lpit == imp.live_plans.end() || lpit->second.active_hooks != imp.cf_pending_hooks) {
        imp.cf_last_safe = false;
        return;
    }
    const auto & entry = lpit->second;
    const int n_nodes = ggml_graph_n_nodes(gf);
    if (n_nodes <= 0 || (size_t) n_nodes != entry.ops.size() || entry.plan.full_capture_used) {
        imp.cf_last_safe = false;
        return;
    }
    // Verify exact graph topology (op + nelements) against the S5 live plan.
    std::vector<ggml_tensor *> gf_nodes((size_t) n_nodes, nullptr);
    std::vector<std::array<const ggml_tensor *, kMaxTapeSrc>> orig_src((size_t) n_nodes);
    std::vector<const ggml_tensor *> orig_view((size_t) n_nodes, nullptr);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (!t || t->op != entry.ops[(size_t) i] || ggml_nelements(t) != entry.nels[(size_t) i]) {
            imp.cf_last_safe = false;
            return;
        }
        gf_nodes[(size_t) i] = t;
        for (int s = 0; s < kMaxTapeSrc; ++s) orig_src[(size_t) i][(size_t) s] = t->src[s];
        orig_view[(size_t) i] = t->view_src;
    }
    // Safety check: reject copy-free on this graph if any in-place writer mutates a needed node AFTER it is produced.
    std::unordered_map<const ggml_tensor *, int> last_write_idx;
    for (int j = 0; j < n_nodes; ++j) {
        const ggml_tensor * w = gf_nodes[(size_t) j];
        const ggml_tensor * mutated = nullptr;
        if (w->op == GGML_OP_SET_ROWS) {
            const ggml_tensor * dst_mut = w->src[2] ? w->src[2] : w->view_src;
            if (dst_mut) mutated = amp_cf_root_tensor(dst_mut);
        } else if (w->op == GGML_OP_QSA_POOL_UPDATE && w->src[5]) {
            mutated = amp_cf_root_tensor(w->src[5]);
        } else if (w->op == GGML_OP_SJKVARN_SEAL && w->src[0]) {
            mutated = amp_cf_root_tensor(w->src[0]);
        } else if (w->view_src && !amp_tape_live::is_view_alias_op(w->op)) {
            mutated = amp_cf_root_tensor(w->view_src);
        }
        if (mutated) {
            last_write_idx[mutated] = j;
        }
    }
    uint64_t total_bytes = 0;
    std::unordered_set<ggml_tensor *> to_flag;
    to_flag.reserve((size_t) n_nodes / 2 + 16);
    auto queue_flag = [&](ggml_tensor * t) {
        ggml_tensor * cur = t;
        int guard = 0;
        while (cur && guard++ < 16) {
            if (cur->buffer != nullptr) break;
            if (cur->op == GGML_OP_NONE) {
                if (!imp.is_model_weight(cur)) {
                    ggml_set_output(cur);
                }
                cur = cur->view_src;
                continue;
            }
            if (to_flag.insert(cur).second) {
                if (!cur->view_src) {
                    const size_t nb = ggml_nbytes(cur);
                    total_bytes += (uint64_t) nb;
                }
            }
            cur = cur->view_src;
        }
    };
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * t = gf_nodes[(size_t) i];
        const bool need_v = (size_t) i < entry.plan.need_val.size() && entry.plan.need_val[(size_t) i];
        if (need_v) {
            const ggml_tensor * root = amp_cf_root_tensor(t);
            auto wit = last_write_idx.find(root);
            if (wit != last_write_idx.end() && wit->second > i) {
                // An in-place writer later in the graph overwrites this node's backing storage;
                // fall back to eval_callback so the pre-overwrite value is captured safely.
                imp.cf_last_safe = false;
                return;
            }
            queue_flag(t);
        }
        // Keep auxiliary inputs live as well (indices, masks, conv kernels, HC params), including
        // GGML_OP_NONE input tensors so scheduler device copies inherit GGML_TENSOR_FLAG_OUTPUT
        // and ggml_gallocr never overwrites them before copy-free backward reads them.
        auto flag_if_computed = [&](ggml_tensor * s) {
            if (!s || imp.is_model_weight(s)) return;
            if (s->buffer && ggml_backend_buffer_get_usage(s->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return;
            if (s->op == GGML_OP_NONE) {
                if (s->buffer == nullptr) {
                    ggml_set_output(s);
                }
                return;
            }
            queue_flag(s);
        };
        if (t->op == GGML_OP_SET_ROWS) {
            flag_if_computed(t->src[1]);
        } else if (t->op == GGML_OP_ROPE) {
            flag_if_computed(t->src[1]);
            flag_if_computed(t->src[2]);
        } else if (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_ADD_ID) {
            flag_if_computed(t->src[2]);
        } else if (t->op == GGML_OP_MUL_MAT_HILO_ID) {
            flag_if_computed(t->src[3]);
        } else if (t->op == GGML_OP_GET_ROWS || t->op == GGML_OP_SSM_CONV) {
            flag_if_computed(t->src[1]);
        } else if (t->op == GGML_OP_DSV4_HC_COMB) {
            flag_if_computed(t->src[1]);
            flag_if_computed(t->src[2]);
        } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            flag_if_computed(t->src[3]);
        }
    }
    // Check available VRAM before committing to persistent gallocr output buffers.
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        const size_t reserve = std::min<size_t>(2ULL << 30, total_b / 8u);
        size_t max_cf_bytes = (free_b > reserve) ? (free_b - reserve) : 0u;
        if (const char * env_mib = std::getenv("AMP_POLISH_COPY_FREE_MAX_MIB")) {
            const long long v = std::atoll(env_mib);
            if (v >= 0) max_cf_bytes = std::min<size_t>(max_cf_bytes, (size_t) v << 20);
        }
        if (total_bytes > max_cf_bytes) {
            imp.cf_last_safe = false;
            return;
        }
    }
    for (ggml_tensor * ft : to_flag) {
        ggml_set_output(ft);
    }
    imp.cf_last_gf_nodes = std::move(gf_nodes);
    imp.cf_last_gf_orig_src = std::move(orig_src);
    imp.cf_last_gf_orig_view_src = std::move(orig_view);
    imp.cf_nodes_flagged = (int32_t) to_flag.size();
    imp.cf_flagged_bytes = total_bytes;
    imp.cf_last_cap_key  = imp.cf_pending_cap_key;
    imp.cf_last_gf_flagged = true;
    imp.cf_last_safe = true;
#else
    imp.cf_last_safe = false;
#endif
}

bool AmpReverseTape::unfused_callback(struct ggml_tensor * t, bool ask, void *) {
    return !ask || (t && t->op != GGML_OP_NONE);
}

static void amp_capture_node_aux(
        TapeNode & nd_ref,
        const ggml_tensor * t_ref,
        bool gpu_tape_on,
        int tape_cuda_dev,
        int64_t max_mask_elems,
        std::function<void()> ensure_pools_fn,
        AmpGpuActSlabPool ** gpu_act_pool_pp) {
    if (nd_ref.op == GGML_OP_SET_ROWS && t_ref->src[1]) {
        capture_tensor_i64(t_ref->src[1], nd_ref.aux_i64);
    } else if (nd_ref.op == GGML_OP_ROPE) {
        if (t_ref->src[1]) capture_tensor_i32(t_ref->src[1], nd_ref.aux_i32);
        if (t_ref->src[2]) capture_tensor_f32(t_ref->src[2], nd_ref.aux_f32);
    } else if (nd_ref.op == GGML_OP_MUL_MAT_ID && t_ref->src[2]) {
        capture_tensor_i32(t_ref->src[2], nd_ref.aux_i32);
    } else if (nd_ref.op == GGML_OP_MUL_MAT_HILO_ID && t_ref->src[3]) {
        capture_tensor_i32(t_ref->src[3], nd_ref.aux_i32);
    } else if (nd_ref.op == GGML_OP_GET_ROWS && t_ref->src[1]) {
        capture_tensor_i32(t_ref->src[1], nd_ref.aux_i32);
    } else if (nd_ref.op == GGML_OP_ADD_ID && t_ref->src[2]) {
        capture_tensor_i32(t_ref->src[2], nd_ref.aux_i32);
    } else if (nd_ref.op == GGML_OP_DSV4_HC_COMB) {
        if (t_ref->src[1]) capture_tensor_f32(t_ref->src[1], nd_ref.aux_f32);
        if (t_ref->src[2]) capture_tensor_f32(t_ref->src[2], nd_ref.aux_f32_2);
    } else if (nd_ref.op == GGML_OP_FLASH_ATTN_EXT && t_ref->src[3]) {
        const ggml_tensor * mask = t_ref->src[3];
        const int64_t kv = t_ref->src[1]->ne[1];
        if (ggml_flash_attn_ext_is_kqpos(t_ref) || ggml_kqpos_input_is(mask)) {
            if (kv > 0 && capture_tensor_i32(mask, nd_ref.aux_i32) &&
                nd_ref.aux_i32.size() >= (size_t) GGML_KQPOS_HDR) {
                ggml_pos_mask_params pm{};
                std::memcpy(&pm, nd_ref.aux_i32.data(), sizeof(pm));
                const int64_t need_ints = (int64_t) GGML_KQPOS_HDR + ggml_pos_mask_desc_ints(pm);
                if (pm.n_kv == kv && pm.n_rows > 0 && pm.n_groups > 0 &&
                    pm.n_rows <= max_mask_elems / kv &&
                    (int64_t) nd_ref.aux_i32.size() >= need_ints) {
                    nd_ref.aux_f32.resize((size_t) ((int64_t) pm.n_rows * kv));
                    ggml_pos_mask_fill_host(pm, nd_ref.aux_i32.data() + GGML_KQPOS_HDR,
                                            nd_ref.aux_f32.data(), sizeof(float), /*packed=*/false);
                }
            }
        } else if (mask->type == GGML_TYPE_I32) {
            const int64_t words = mask->ne[0];
            const int64_t rows  = ggml_nrows(mask);
            if (kv > 0 && words * 32 >= kv && rows > 0 && rows <= max_mask_elems / kv) {
                bool gpu_unpacked = false;
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                ggml_backend_buffer_t mbuf = tensor_backing_buffer(mask);
                if (gpu_tape_on && mbuf && mask->data && !ggml_backend_buffer_is_host(mbuf) &&
                    amp_ptr_on_cuda_device(mask->data, tape_cuda_dev) &&
                    ggml_is_contiguous(mask) && mask->nb[0] == sizeof(int32_t) &&
                    amp::tape_misc::op_enabled(amp::tape_misc::OP_MASK_UNPACK)) {
                    ensure_pools_fn();
                    const int64_t m_nel = rows * kv;
                    float * d_unpacked = (gpu_act_pool_pp && *gpu_act_pool_pp)
                        ? amp_gpu_act_pool_alloc(*gpu_act_pool_pp, (size_t) m_nel) : nullptr;
                    if (d_unpacked) {
                        cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                        const auto ust = amp::tape_misc::mask_unpack_1bit_i32_to_f32(
                            reinterpret_cast<const int32_t *>(mask->data),
                            words, words, rows, kv, d_unpacked, st);
                        if (ust == amp::tape_misc::LaunchStatus::OK) {
                            if (amp_polish_gpu_sync()) {
                                nd_ref.aux_gpu_mask     = d_unpacked;
                                nd_ref.aux_gpu_mask_nel = m_nel;
                                nd_ref.aux_gpu_mask_ok  = true;
                                gpu_unpacked        = true;
                            } else {
                                nd_ref.aux_gpu_mask_fail_after_write = true;
                            }
                        } else if (ust == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                            nd_ref.aux_gpu_mask_fail_after_write = true;
                            gpu_unpacked = true;
                        }
                    }
                }
#else
                (void) gpu_tape_on; (void) ensure_pools_fn; (void) gpu_act_pool_pp;
#endif
                if (!gpu_unpacked && capture_tensor_i32(mask, nd_ref.aux_i32) && (int64_t) nd_ref.aux_i32.size() == rows * words) {
                    nd_ref.aux_f32.resize((size_t) (rows * kv));
                    for (int64_t r = 0; r < rows; ++r) {
                        const uint32_t * mw = reinterpret_cast<const uint32_t *>(nd_ref.aux_i32.data() + (size_t) (r * words));
                        float * dst = nd_ref.aux_f32.data() + (size_t) (r * kv);
                        for (int64_t j = 0; j < kv; ++j) {
                            dst[(size_t) j] = ((mw[(size_t) (j >> 5)] >> (j & 31)) & 1u) ? 0.0f : -INFINITY;
                        }
                    }
                    nd_ref.aux_i32.clear();
                    nd_ref.aux_i32.shrink_to_fit();
                }
            }
        } else {
            const int64_t rows = ggml_nrows(mask);
            if (kv > 0 && rows > 0 && rows <= max_mask_elems / kv) {
                if (mask->type == GGML_TYPE_I32 && mask->ne[0] == (kv + 31) / 32 && capture_tensor_i32(mask, nd_ref.aux_i32)) {
                    nd_ref.aux_f32.resize((size_t) (rows * kv));
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int64_t j = 0; j < kv; ++j) {
                            const uint32_t bits = (uint32_t) nd_ref.aux_i32[(size_t) (r * mask->ne[0] + j / 32)];
                            nd_ref.aux_f32[(size_t) (r * kv + j)] = ((bits >> (j % 32)) & 1u) ? 0.0f : -INFINITY;
                        }
                    }
                } else if (mask->type == GGML_TYPE_I64 && mask->ne[0] == 1 && capture_tensor_i64(mask, nd_ref.aux_i64)) {
                    nd_ref.aux_f32.assign((size_t) (rows * kv), -INFINITY);
                    for (int64_t r = 0; r < rows; ++r) {
                        const int64_t n = std::clamp<int64_t>(nd_ref.aux_i64[(size_t) r], 0, kv);
                        std::fill_n(nd_ref.aux_f32.data() + r * kv, n, 0.0f);
                    }
                } else if (mask->ne[0] == kv) {
                    capture_tensor_f32(mask, nd_ref.aux_f32, max_mask_elems);
                }
            }
        }
    } else if (nd_ref.op == GGML_OP_SSM_CONV && t_ref->src[1]) {
        if (ggml_nelements(t_ref->src[1]) <= 8388608LL &&
            (t_ref->src[1]->type == GGML_TYPE_F32 || t_ref->src[1]->type == GGML_TYPE_F16 || t_ref->src[1]->type == GGML_TYPE_BF16)) {
            capture_tensor_f32(t_ref->src[1], nd_ref.aux_f32);
        }
    }
}

bool AmpReverseTape::eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * self = reinterpret_cast<AmpReverseTape *>(user_data);
    if (!self || !self->impl_ || !t) return false;

    auto & imp = *self->impl_;
    if (!imp.recording) return imp.polish_mode && unfused_callback(t, ask, user_data);
    if (ask) {
        if (t->op == GGML_OP_NONE) return false;
        std::lock_guard<std::mutex> lock(imp.mu);
        size_t idx = imp.nodes.size();
        if (!imp.nodes.empty() && imp.nodes.back().ptr == t) {
            idx = imp.nodes.size() - 1;
        } else {
            TapeNode nd;
            nd.ptr  = t;
            nd.op   = t->op;
            nd.type = t->type;
            nd.name = t->name;
            std::memcpy(nd.op_params, t->op_params, sizeof(nd.op_params));
            for (int d = 0; d < 4; ++d) {
                nd.ne[d] = t->ne[d];
                nd.nb[d] = t->nb[d];
            }
            auto resolve_copy = [&](const ggml_tensor * sp) -> const ggml_tensor * {
                if (!sp || imp.ptr_to_idx.find(sp) != imp.ptr_to_idx.end() || imp.is_model_weight(sp) || !sp->name[0]) {
                    return sp;
                }
                // ggml_backend_sched names cross-backend activation copies "<backend>#<orig_name>#<copy_idx>".
                const std::string sn(sp->name);
                const size_t p1 = sn.find('#');
                const size_t p2 = sn.rfind('#');
                if (p1 == std::string::npos || p2 == std::string::npos || p2 <= p1 + 1 || p2 + 1 >= sn.size()) {
                    return sp;
                }
                for (size_t q = p2 + 1; q < sn.size(); ++q) {
                    if (sn[q] < '0' || sn[q] > '9') return sp;
                }
                const std::string orig_nm = sn.substr(p1 + 1, p2 - p1 - 1);
                auto nit = imp.name_to_idx.find(orig_nm);
                if (nit == imp.name_to_idx.end()) return sp;
                const auto & ond = imp.nodes[nit->second];
                if (ond.type == sp->type &&
                    ond.ne[0] == sp->ne[0] && ond.ne[1] == sp->ne[1] &&
                    ond.ne[2] == sp->ne[2] && ond.ne[3] == sp->ne[3]) {
                    ++imp.sched_copies_bridged;
                    return ond.ptr;
                }
                return sp;
            };
            for (int s = 0; s < kMaxTapeSrc; ++s) nd.src[s] = resolve_copy(t->src[s]);
            nd.view_src  = resolve_copy(t->view_src);
            nd.view_offs = t->view_offs;
            if (!nd.name.empty()) {
                imp.name_to_idx[nd.name] = idx;
            }
            imp.nodes.push_back(std::move(nd));
            imp.ptr_to_idx[t] = idx;
        }
        const auto & nd = imp.nodes[idx];
        const int64_t nel = nd.ne[0] * nd.ne[1] * nd.ne[2] * nd.ne[3];
        if (imp.skip_projection(nd)) return imp.polish_mode;

#ifdef AMP_HAVE_TAPE_LIVE
        if (imp.active_live_plan &&
            idx < imp.active_live_plan->ops.size() &&
            imp.active_live_plan->ops[idx] == nd.op &&
            imp.active_live_plan->nels[idx] == nel) {
            return imp.polish_mode || imp.active_live_plan->plan.should_capture_any(idx);
        }
#endif
        if (imp.active_cap_prof &&
            idx < imp.active_cap_prof->ops.size() &&
            imp.active_cap_prof->ops[idx] == nd.op &&
            imp.active_cap_prof->nels[idx] == nel) {
            return imp.polish_mode || imp.active_cap_prof->mask[idx] != 0;
        }
        return true;
    }

    std::lock_guard<std::mutex> lock(imp.mu);
    auto it = imp.ptr_to_idx.find(t);
    if (it == imp.ptr_to_idx.end()) return true;
    const size_t idx = it->second;
    auto & nd = imp.nodes[idx];
    const bool is_proj_skip = imp.skip_projection(nd);
    if (is_proj_skip && imp.model_has_post_chain == 0) return true;
    const int64_t nel = nd.ne[0] * nd.ne[1] * nd.ne[2] * nd.ne[3];

    uint8_t want = Impl::CAP_NEED_VAL | Impl::CAP_NEED_AUX;
    if (is_proj_skip) {
        // Capture raw pre-post-chain lm_head logits u (when post_chain unknown or confirmed).
        want = Impl::CAP_NEED_VAL;
    } else {
#ifdef AMP_HAVE_TAPE_LIVE
        if (imp.active_live_plan &&
            idx < imp.active_live_plan->ops.size() &&
            imp.active_live_plan->ops[idx] == nd.op &&
            imp.active_live_plan->nels[idx] == nel) {
            want = imp.active_live_plan->plan.cap_mask(idx);
        } else
#endif
        if (imp.active_cap_prof &&
            idx < imp.active_cap_prof->ops.size() &&
            imp.active_cap_prof->ops[idx] == nd.op &&
            imp.active_cap_prof->nels[idx] == nel) {
            want = imp.active_cap_prof->mask[idx];
        }
    }

    if (!want) return true;
    const auto cb_t0 = std::chrono::steady_clock::now();
    ++imp.cap_nodes_taken;
    ggml_backend_buffer_t tbuf = tensor_backing_buffer(t);
    const bool big_y_cap = (nd.op == GGML_OP_MUL_MAT_ID || nd.op == GGML_OP_MUL_MAT) && (bool) imp.need_linear_y_fn;
    const int64_t eff_raw_logits_cap = std::max<int64_t>(134217728LL, 134217728LL * std::max<int64_t>(1, (int64_t) imp.n_seqs_cur));
    int64_t val_cap = is_proj_skip
        ? std::max<int64_t>(eff_raw_logits_cap, imp.base_val_cap) // scale raw-logits cap with B (up to 512 MiB F32/seq)
        : (big_y_cap ? std::max<int64_t>(67108864LL, imp.base_val_cap) : imp.base_val_cap);
    // EXTREV-LONGCAL: oversized float nodes (deep K/V views) are captured within a per-sequence host-RAM budget.
    bool large_cap = false;
    if ((want & Impl::CAP_NEED_VAL) && nel > val_cap && imp.large_cap_budget > 0 && tbuf &&
        (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) {
        if (imp.large_cap_used + (uint64_t) nel * sizeof(float) <= imp.large_cap_budget) {
            val_cap   = nel;
            large_cap = true;
        } else if (!imp.large_cap_warned) {
            imp.large_cap_warned = true;
            fprintf(stderr, "[amp-tape] WARNING: large-node capture budget %.2f GiB exhausted at node '%s' (%lld elems); "
                            "later oversized nodes are not captured\n",
                    (double) imp.large_cap_budget / 1073741824.0, t->name, (long long) nel);
        }
    }
    if ((want & Impl::CAP_NEED_VAL) && nel > 0 && nel <= val_cap && tbuf) {
        if (t->type == GGML_TYPE_I32) {
            capture_tensor_i32(t, nd.val_i32);
        } else if (t->type == GGML_TYPE_I64) {
            capture_tensor_i64(t, nd.val_i64);
        } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
            bool captured_gpu = false;
            const int eb = amp_polish_native_elem_bytes((int) t->type);
            if (imp.gpu_tape_active() && eb > 0 && !ggml_backend_buffer_is_host(tbuf) &&
                ggml_is_contiguous(t) && t->nb[0] == ggml_type_size(t->type)) {
                imp.ensure_gpu_pools();
                const size_t nbytes = (size_t) nel * (size_t) eb;
                if (imp.gpu_act_pool) {
                    void * d_slot = amp_gpu_act_pool_alloc_bytes(imp.gpu_act_pool, nbytes);
                    size_t copied = 0;
                    if (d_slot && amp_polish_gpu_capture_native(t->data, (int) t->type, nel, d_slot, &copied)) {
                        nd.has_gpu_val     = true;
                        nd.gpu_native_ptr  = d_slot;
                        nd.gpu_native_type = t->type;
                        nd.gpu_val         = (t->type == GGML_TYPE_F32) ? static_cast<float *>(d_slot) : nullptr;
                        nd.gpu_nel         = nel;
                        captured_gpu       = true;
                        ++imp.act_gpu_hits;
                        imp.bytes_cap_vram += (uint64_t) copied;
                        if (large_cap) imp.large_cap_used += (uint64_t) copied;
                    }
                }
                // Pinned spill ring overflow (zero OOM, zero pageable malloc / page faults)
                if (!captured_gpu && imp.pinned_spill_pool) {
                    void * p_slot = amp_pinned_spill_alloc(imp.pinned_spill_pool, nbytes);
                    size_t copied = 0;
                    if (p_slot && amp_polish_gpu_spill_d2h_native(t->data, (int) t->type, nel, p_slot, &copied)) {
                        nd.has_spill_val     = true;
                        nd.spill_native_ptr  = p_slot;
                        nd.spill_native_type = t->type;
                        nd.gpu_nel           = nel;
                        captured_gpu         = true;
                        ++imp.act_spill_hits;
                        imp.bytes_cap_spill += (uint64_t) copied;
                        if (large_cap) imp.large_cap_used += (uint64_t) copied;
                    }
                }
            }
            if (!captured_gpu) {
                nd.has_val = capture_tensor_f32(t, nd.val_f32, val_cap);
                if (nd.has_val) ++imp.act_host_hits;
                if (large_cap && nd.has_val) imp.large_cap_used += (uint64_t) nel * sizeof(float);
            }
        }
    }

    // Capture auxiliary inputs (including GGML_OP_NONE leaves and strided top-k views):
    if (want & Impl::CAP_NEED_AUX) {
        amp_capture_node_aux(nd, t, imp.gpu_tape_active(), imp.tape_cuda_dev, imp.eff_max_mask_elems(),
                             [&]() { imp.ensure_gpu_pools(); }, &imp.gpu_act_pool);
    }
    imp.cb_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cb_t0).count();
    return true;
}

bool amp_match_logit_softcap_chain(const std::vector<AmpLogitPostOp> & ops, double & s_out, double & c_out) {
    auto is_pure_scale = [](const AmpLogitPostOp & op) {
        return !op.is_tanh && op.bias == 0.0f && std::isfinite(op.scale);
    };
    // Pattern A (Muse Glimmer/Spark, Grok, DFlash): [scale(s), scale(1/c), tanh, scale(c)]
    if (ops.size() == 4 && is_pure_scale(ops[0]) && is_pure_scale(ops[1]) &&
        ops[2].is_tanh && is_pure_scale(ops[3])) {
        const double s = (double) ops[0].scale;
        const double inv_c = (double) ops[1].scale;
        const double c = (double) ops[3].scale;
        if (c > 0.0 && std::fabs(inv_c * c - 1.0) <= 1e-5) {
            s_out = s;
            c_out = c;
            return true;
        }
    }
    // Pattern B (Gemma3, Mistral Large 4): [scale(1/c), tanh, scale(c)]
    if (ops.size() == 3 && is_pure_scale(ops[0]) && ops[1].is_tanh && is_pure_scale(ops[2])) {
        const double inv_c = (double) ops[0].scale;
        const double c = (double) ops[2].scale;
        if (c > 0.0 && std::fabs(inv_c * c - 1.0) <= 1e-5) {
            s_out = 1.0;
            c_out = c;
            return true;
        }
    }
    return false;
}

void amp_logit_post_chain_backward(const std::vector<AmpLogitPostOp> & ops, const float * logits, float * g, int64_t n,
                                   const float * raw_u) {
    if (ops.empty()) return;
    double soft_s = 1.0, soft_c = 0.0;
    if (amp_match_logit_softcap_chain(ops, soft_s, soft_c)) {
        if (raw_u) {
            const double ratio = soft_s / soft_c;
            for (int64_t i = 0; i < n; ++i) {
                const double z = ratio * (double) raw_u[i];
                double m = 0.0;
                if (std::fabs(z) <= 300.0) {
                    const double sech = 1.0 / std::cosh(z);
                    m = soft_s * (sech * sech);
                }
                g[i] = (float) ((double) g[i] * m);
            }
        } else {
            const double inv_c = 1.0 / soft_c;
            for (int64_t i = 0; i < n; ++i) {
                const double yc = std::clamp((double) logits[i] * inv_c, -1.0, 1.0);
                const double m  = soft_s * (1.0 - yc * yc);
                g[i] = (float) ((double) g[i] * m);
            }
        }
        return;
    }
    if (raw_u) {
        for (int64_t i = 0; i < n; ++i) {
            double v = (double) raw_u[i];
            double m = 1.0;
            for (size_t k = 0; k < ops.size(); ++k) {
                const AmpLogitPostOp & op = ops[k];
                if (op.is_tanh) {
                    if (std::fabs(v) > 300.0) {
                        m = 0.0;
                        v = (v > 0.0) ? 1.0 : -1.0;
                    } else {
                        const double sech = 1.0 / std::cosh(v);
                        m *= sech * sech;
                        v = std::tanh(v);
                    }
                } else {
                    m *= (double) op.scale;
                    v = v * (double) op.scale + (double) op.bias;
                }
            }
            g[i] = (float) ((double) g[i] * m);
        }
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        // walk the chain backwards from the output value, recovering each op's input
        double v = logits[i];
        double m = 1.0;
        for (size_t k = ops.size(); k-- > 0;) {
            const AmpLogitPostOp & op = ops[k];
            if (op.is_tanh) {
                const double y = std::clamp(v, -1.0, 1.0);
                m *= 1.0 - y * y;
                v = std::atanh(std::clamp(y, -1.0 + 1e-15, 1.0 - 1e-15));
            } else {
                m *= (double) op.scale;
                v = (op.scale != 0.0f) ? (v - (double) op.bias) / (double) op.scale : 0.0;
            }
        }
        g[i] = (float) ((double) g[i] * m);
    }
}

double AmpReverseTape::run_sequence_backward(
        llama_context * lctx,
        const llama_token * toks,
        int32_t n_tok,
        const AmpLogitGradFn & logit_grad_fn,
        const AmpBackwardHooks & hooks,
        std::string * err_out,
        const llama_token * prefix_toks,
        int32_t n_prefix) {
    if (!logit_grad_fn) {
        if (err_out) *err_out = "invalid logit_grad_fn in run_sequence_backward";
        return -1.0;
    }
    AmpMultiLogitGradFn wrapped = [&](int32_t t, int32_t /*draw_idx*/, const float * logits, int32_t n_vocab, float * gz) -> double {
        return logit_grad_fn(t, logits, n_vocab, gz);
    };
    return run_sequence_backward_draws(lctx, toks, n_tok, 1, wrapped, hooks, err_out, prefix_toks, n_prefix);
}

double AmpReverseTape::run_batch_backward(
        llama_context * lctx,
        const llama_token * const * toks_ptrs,
        int32_t n_tok,
        int32_t n_seqs,
        const AmpLogitGradFn & logit_grad_fn,
        const AmpBackwardHooks & hooks,
        std::string * err_out,
        const llama_token * const * prefix_ptrs,
        int32_t n_prefix) {
    if (!lctx || !toks_ptrs || n_tok <= 0 || n_seqs <= 0 || !logit_grad_fn || n_prefix < 0) {
        if (err_out) *err_out = "invalid arguments to run_batch_backward";
        return -1.0;
    }
    for (int32_t b = 0; b < n_seqs; ++b) {
        if (!toks_ptrs[b] || (n_prefix > 0 && prefix_ptrs && !prefix_ptrs[b])) {
            if (err_out) *err_out = "null sequence pointer in run_batch_backward";
            return -1.0;
        }
    }
    AmpMultiLogitGradFn wrapped = [&](int32_t t, int32_t /*draw_idx*/, const float * logits, int32_t n_vocab, float * gz) -> double {
        return logit_grad_fn(t, logits, n_vocab, gz);
    };
    return run_batch_backward_impl(
        lctx, toks_ptrs, n_tok, n_seqs, 1, wrapped, hooks, err_out,
        (prefix_ptrs && n_prefix > 0) ? prefix_ptrs : nullptr, n_prefix);
}

double AmpReverseTape::run_sequence_backward_draws(
        llama_context * lctx,
        const llama_token * toks,
        int32_t n_tok,
        int32_t n_draws,
        const AmpMultiLogitGradFn & logit_grad_fn,
        const AmpBackwardHooks & hooks,
        std::string * err_out,
        const llama_token * prefix_toks,
        int32_t n_prefix) {
    if (!toks) {
        if (err_out) *err_out = "invalid arguments to run_sequence_backward_draws";
        return -1.0;
    }
    const llama_token * const toks_arr[1] = { toks };
    const llama_token * const pref_arr[1] = { prefix_toks };
    return run_batch_backward_impl(
        lctx, toks_arr, n_tok, 1, n_draws, logit_grad_fn, hooks, err_out,
        (prefix_toks && n_prefix > 0) ? pref_arr : nullptr, n_prefix);
}

double AmpReverseTape::run_batch_backward_impl(
        llama_context * lctx,
        const llama_token * const * toks_ptrs,
        int32_t n_tok_per_seq,
        int32_t n_seqs,
        int32_t n_draws,
        const AmpMultiLogitGradFn & logit_grad_fn,
        const AmpBackwardHooks & hooks,
        std::string * err_out,
        const llama_token * const * prefix_ptrs,
        int32_t n_prefix) {
    auto * self = this;
    auto & imp = *impl_;
    const int32_t eff_draws = std::clamp<int32_t>(n_draws, 1, 8);
    if (!lctx || !toks_ptrs || n_tok_per_seq <= 0 || n_seqs <= 0 || !logit_grad_fn || n_prefix < 0) {
        if (err_out) *err_out = "invalid arguments to run_sequence_backward_draws";
        return -1.0;
    }
    const int32_t n_tok = n_tok_per_seq * n_seqs;
    const auto seq_t0 = std::chrono::steady_clock::now();
    imp.reset_nodes();
    imp.small_weight_cache.clear();
    imp.pos_offset = 0;
    imp.cb_d2h_ms  = 0.0;
    imp.cap_nodes_taken = 0;
    imp.n_dropped_ops = 0;
    imp.large_cap_used = 0;
    imp.large_cap_warned = false;
    imp.cf_used_this_seq = false;
#ifdef GGML_USE_CUDA
    if (imp.use_cuda) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0) {
            imp.tape_cuda_dev = dev;
        } else {
            (void) cudaGetLastError();
            imp.tape_cuda_dev = -1;
        }
    } else {
        imp.tape_cuda_dev = -1;
    }
#else
    imp.tape_cuda_dev = -1;
#endif
    const int32_t cont_base = imp.continue_from; // EXTREV-LONGCAL: -1 = normal (clear memory, positions from 0)
    imp.continue_from = -1;
    imp.skip_lm_head_capture = true;
    imp.ms_mulmat_deq = 0.0;
    imp.ms_mulmat_gemm = 0.0;
    imp.ms_hooks = 0.0;
    imp.ms_flash = 0.0;
    imp.ms_bwd_mm_ctrl = 0.0;
    imp.ms_bwd_norm = 0.0;
    imp.ms_bwd_ewise = 0.0;
    imp.ms_bwd_shape = 0.0;
    imp.ms_bwd_rope = 0.0;
    imp.ms_bwd_ssm = 0.0;
    imp.ms_bwd_gdn = 0.0;
    imp.ms_bwd_ssm_conv = 0.0;
    imp.ms_bwd_hc = 0.0;
    imp.ms_bwd_set_rows_cpy = 0.0;
    imp.ms_bwd_d2h = 0.0;
    imp.ms_bwd_h2d = 0.0;
    imp.ms_bwd_alloc = 0.0;
    imp.ms_bwd_sync = 0.0;
    imp.ms_bwd_other = 0.0;
    imp.cnt_gdn = 0;
    imp.cnt_ssm_conv = 0;
    imp.cnt_hc = 0;
    imp.cnt_set_rows_cpy = 0;
    imp.cnt_d2h = 0;
    imp.cnt_h2d = 0;
    imp.cnt_alloc = 0;
    imp.cnt_other = 0;
    imp.bytes_d2h = 0;
    imp.bytes_h2d = 0;
    imp.bytes_alloc = 0;
    imp.bytes_cap_vram = 0;
    imp.bytes_cap_spill = 0;
    imp.gpu_wcache_hits = 0;
    imp.gpu_direct_hits = 0;
    imp.gpu_flash_hits = 0;
    imp.cpu_mm_deq_fallbacks.store(0, std::memory_order_relaxed);
    imp.cpu_mm_gemm_fallbacks.store(0, std::memory_order_relaxed);
    imp.cpu_mmid_deq_fallbacks.store(0, std::memory_order_relaxed);
    imp.cpu_mmid_gemm_fallbacks.store(0, std::memory_order_relaxed);
    imp.act_gpu_hits = 0;
    imp.act_spill_hits = 0;
    imp.act_host_hits = 0;
    imp.gpu_bwd_ops = 0;
    imp.cpu_bwd_ops = 0;
    imp.gpu_d2h_syncs = 0;
    imp.gpu_h2d_syncs = 0;
#ifdef GGML_USE_CUDA
    imp.sync_timers = amp_polish_gpu_sync_timers_enabled();
#else
    imp.sync_timers = false;
#endif

    // Continued calls share one profile per n_tok (bit 31 marker); batched calls encode n_seqs in bits 23..30.
    const int64_t cap_key = (cont_base >= 0)
        ? (((int64_t) n_tok << 32) | (int64_t) 0x80000000u)
        : ((n_seqs == 1)
            ? (((int64_t) n_tok << 32) | (int64_t) (uint32_t) n_prefix)
            : (((int64_t) n_tok << 32) | ((int64_t) (n_seqs & 0xFF) << 23) | (int64_t) ((uint32_t) n_prefix & 0x007FFFFFu)));
    auto cpit = imp.cap_profiles.find(cap_key);
    imp.active_cap_prof = (cpit != imp.cap_profiles.end()) ? &cpit->second : nullptr;
#ifdef AMP_HAVE_TAPE_LIVE
    {
        uint32_t ah = amp_tape_live::AMP_HOOK_NONE;
        if (hooks.on_linear)           ah |= amp_tape_live::AMP_HOOK_LINEAR;
        if (hooks.on_moe_linear)       ah |= amp_tape_live::AMP_HOOK_MOE_LINEAR;
        if (hooks.on_input_scale_grad || hooks.on_input_scale_grad_vec) ah |= amp_tape_live::AMP_HOOK_INPUT_SCALE;
        if (hooks.on_row_scale_grad || hooks.on_moe_row_scale_grad || imp.need_linear_y_fn) ah |= amp_tape_live::AMP_HOOK_ROW_SCALE;
        if (hooks.on_bias)             ah |= amp_tape_live::AMP_HOOK_BIAS;
        if (hooks.on_norm_weight || hooks.on_norm_rows || hooks.on_norm_rows_gpu) ah |= amp_tape_live::AMP_HOOK_NORM_WEIGHT;
        if (!imp.enable_gdn_grad)      ah |= amp_tape_live::AMP_HOOK_DISABLE_GDN_GRAD;
        if (!imp.need_linear_y_fn && !hooks.on_row_scale_grad && !hooks.on_moe_row_scale_grad) {
            ah |= amp_tape_live::AMP_HOOK_LINEAR_X_ONLY;
        }
        imp.cur_active_hooks = ah;
        imp.live_miss_retry = false;
        imp.live_miss_hard_fail = false;
        imp.any_hook_fired_this_seq = false;
        // Disable liveness on continued contexts (cont_base >= 0) so a MISS retry cannot corrupt KV/SSM state.
        const bool live_env_on = (cont_base < 0) && amp_tape_live::is_enabled_from_env_value(std::getenv("AMP_TAPE_LIVENESS"));
        (void) imp.live_tracker.begin_next_sequence(live_env_on);
        imp.active_live_plan = nullptr;
        if (imp.live_tracker.using_liveness(live_env_on)) {
            auto lpit = imp.live_plans.find(cap_key);
            if (lpit != imp.live_plans.end() && lpit->second.active_hooks == ah) {
                imp.active_live_plan = &lpit->second;
            }
        }
    }
    struct ActiveLivePlanGuard {
        const Impl::LivePlanEntry * & slot;
        ~ActiveLivePlanGuard() { slot = nullptr; }
    } active_plan_guard{imp.active_live_plan};
#endif
    ++imp.seq_call_count;
    imp.prof_this_seq = imp.profile_first_seq && (imp.seq_call_count <= 4 || imp.seq_call_count == 9);
    double ms_fwd = 0.0, ms_logit_lm = 0.0, ms_resid = 0.0;
    int gpu_logit_used = 0;

    const llama_model * model = llama_get_model(lctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    imp.n_vocab = n_vocab;

    double total_loss_sum = 0.0;
    struct CfActiveGuard {
        bool & flag;
        ~CfActiveGuard() { flag = false; }
    } cf_active_guard{imp.cf_active_for_next};
    bool cf_fallback_this_call = false;
    for (int live_attempt = 0; live_attempt < 3; ++live_attempt) {
        if (live_attempt > 0) {
            imp.reset_nodes();
            imp.small_weight_cache.clear();
            imp.cb_d2h_ms = 0.0;
            imp.cap_nodes_taken = 0;
            imp.n_dropped_ops = 0;
            imp.large_cap_used = 0;
            imp.large_cap_warned = false;
            imp.cf_used_this_seq = false;
#ifdef GGML_USE_CUDA
    if (imp.use_cuda) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0) {
            imp.tape_cuda_dev = dev;
        } else {
            (void) cudaGetLastError();
            imp.tape_cuda_dev = -1;
        }
    } else {
        imp.tape_cuda_dev = -1;
    }
#else
    imp.tape_cuda_dev = -1;
#endif
            total_loss_sum = 0.0;
#ifdef AMP_HAVE_TAPE_LIVE
            if (!cf_fallback_this_call) {
                imp.live_tracker.begin_retry_full_capture();
                imp.active_live_plan = nullptr;
            }
            imp.live_miss_retry = false;
#endif
            imp.active_cap_prof = nullptr;
        }
        bool try_copy_free = false;
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_LIVE)
        if (!cf_fallback_this_call && imp.copy_free_active() && cont_base < 0 &&
            imp.cf_disabled_keys.count(cap_key) == 0 &&
            imp.active_live_plan && !imp.active_live_plan->plan.full_capture_used &&
            imp.active_live_plan->active_hooks == imp.cur_active_hooks) {
            try_copy_free = true;
        }
#endif
        if (try_copy_free) {
            if (!imp.cf_attached || imp.cf_lctx != lctx) {
                llama_set_eval_callback(lctx, nullptr, nullptr);
                llama_set_pre_alloc_callback(lctx, AmpReverseTape::pre_alloc_callback, self);
                imp.cf_attached = true;
                imp.cf_eval_cleared = true;
                imp.cf_lctx = lctx;
                imp.cf_last_gf_ptr = nullptr;
                imp.cf_last_gf_flagged = false;
                imp.cf_last_gf_nodes.clear();
                imp.cf_last_gf_orig_src.clear();
                imp.cf_last_gf_orig_view_src.clear();
            }
            imp.cf_pending_cap_key = cap_key;
            imp.cf_pending_hooks   = imp.cur_active_hooks;
            imp.cf_last_safe       = imp.cf_last_gf_flagged && (imp.cf_last_cap_key == cap_key) && !imp.cf_last_gf_nodes.empty();
        } else {
            if (imp.cf_attached && imp.cf_lctx == lctx) {
                llama_set_pre_alloc_callback(lctx, nullptr, nullptr);
                imp.cf_attached = false;
                imp.cf_last_gf_ptr = nullptr;
                imp.cf_last_gf_flagged = false;
                imp.cf_last_gf_nodes.clear();
                imp.cf_last_gf_orig_src.clear();
                imp.cf_last_gf_orig_view_src.clear();
            }
            if (imp.cf_eval_cleared && (!imp.cf_lctx || imp.cf_lctx == lctx)) {
                llama_set_eval_callback(lctx, AmpReverseTape::eval_callback, self);
                imp.cf_eval_cleared = false;
                imp.cf_lctx = nullptr;
            }
            imp.cf_active_for_next = false;
        }
        const bool was_cf_fallback = cf_fallback_this_call;
        cf_fallback_this_call = false;

        const int32_t base_pos = (cont_base >= 0) ? cont_base : 0;
        if (cont_base < 0) {
            llama_memory_clear(llama_get_memory(lctx), true);
        }
        imp.pos_offset = base_pos;
        common_batch batch(lctx);
        if (prefix_ptrs && n_prefix > 0) {
            const int32_t max_pchunk = std::max<int32_t>(1, (int32_t) llama_n_batch(lctx) / n_seqs);
            const int32_t pchunk = std::max<int32_t>(1, std::min<int32_t>(n_tok_per_seq, max_pchunk));
            imp.recording = false;
            imp.cf_active_for_next = false;
            for (int32_t pos = 0; pos < n_prefix; pos += pchunk) {
                const int32_t cur = std::min<int32_t>(pchunk, n_prefix - pos);
                batch.clear();
                for (int32_t b = 0; b < n_seqs; ++b) {
                    for (int32_t k = 0; k < cur; ++k) {
                        batch.add(prefix_ptrs[b][pos + k], base_pos + pos + k, b, /*output=*/false);
                    }
                }
                if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    if (err_out) *err_out = "prefix prefill failed in reverse tape";
                    return -1.0;
                }
            }
            imp.pos_offset = base_pos + n_prefix;
        }

        batch.clear();
        for (int32_t b = 0; b < n_seqs; ++b) {
            for (int32_t k = 0; k < n_tok_per_seq; ++k) {
                batch.add(toks_ptrs[b][k], imp.pos_offset + k, b, /*output=*/true);
            }
        }

        imp.n_tok_cur = n_tok;
        imp.n_seqs_cur = n_seqs;
        if (try_copy_free) {
            imp.recording = false;
            imp.cf_active_for_next = true;
            const int rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            imp.cf_active_for_next = false;
            if (rc != 0 || !imp.cf_last_safe || imp.cf_last_gf_nodes.empty()) {
                // Graph failed alloc, mismatched topology, or had an unsafe in-place overwrite:
                // disable copy-free for this cap_key and retry cleanly via eval_callback.
                imp.cf_disabled_keys.insert(cap_key);
                cf_fallback_this_call = true;
                (void) was_cf_fallback;
                continue;
            }
            llama_synchronize(lctx);
            const auto cf_bind_t0 = std::chrono::steady_clock::now();
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_LIVE)
            const auto & lp = imp.active_live_plan->plan;
            imp.nodes.resize(imp.cf_last_gf_nodes.size());
            imp.ptr_to_idx.reserve(imp.cf_last_gf_nodes.size() * 2 + 16);
            for (size_t i = 0; i < imp.cf_last_gf_nodes.size(); ++i) {
                ggml_tensor * t = imp.cf_last_gf_nodes[i];
                TapeNode & nd = imp.nodes[i];
                nd.ptr = t;
                nd.op = t->op;
                nd.type = t->type;
                nd.name = t->name;
                std::memcpy(nd.op_params, t->op_params, sizeof(nd.op_params));
                for (int d = 0; d < 4; ++d) {
                    nd.ne[d] = t->ne[d];
                    nd.nb[d] = t->nb[d];
                }
                for (int s = 0; s < kMaxTapeSrc; ++s) {
                    nd.src[s] = (i < imp.cf_last_gf_orig_src.size()) ? imp.cf_last_gf_orig_src[i][(size_t) s] : t->src[s];
                }
                nd.view_src = (i < imp.cf_last_gf_orig_view_src.size()) ? imp.cf_last_gf_orig_view_src[i] : t->view_src;
                nd.view_offs = t->view_offs;
                if (!nd.name.empty()) imp.name_to_idx[nd.name] = i;
                imp.ptr_to_idx[t] = i;
            }
            for (size_t i = 0; i < imp.nodes.size(); ++i) {
                TapeNode & nd = imp.nodes[i];
                ggml_tensor * t = const_cast<ggml_tensor *>(nd.ptr);
                const bool need_v = (i < lp.need_val.size() && lp.need_val[i]);
                const bool need_a = (i < lp.need_aux.size() && lp.need_aux[i]);
                if (!need_v && !need_a) continue;
                const int64_t nel = nd.ne[0] * nd.ne[1] * nd.ne[2] * nd.ne[3];
                if (need_v && nel > 0) {
                    ++imp.cap_nodes_taken;
                    ggml_backend_buffer_t tbuf = tensor_backing_buffer(t);
                    if (t->type == GGML_TYPE_I32) {
                        capture_tensor_i32(t, nd.val_i32);
                        if (imp.tape_cuda_dev >= 0) (void) cudaSetDevice(imp.tape_cuda_dev);
                    } else if (t->type == GGML_TYPE_I64) {
                        capture_tensor_i64(t, nd.val_i64);
                        if (imp.tape_cuda_dev >= 0) (void) cudaSetDevice(imp.tape_cuda_dev);
                    } else if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
                        if (t->data && tbuf && !ggml_backend_buffer_is_host(tbuf) &&
                            amp_ptr_on_cuda_device(t->data, imp.tape_cuda_dev) &&
                            ggml_is_contiguous(t) && t->nb[0] == ggml_type_size(t->type)) {
                            // Zero-copy direct bind to gallocr-preserved device tensor on the tape's CUDA device!
                            nd.has_gpu_val     = true;
                            nd.gpu_native_ptr  = t->data;
                            nd.gpu_native_type = t->type;
                            nd.gpu_val         = (t->type == GGML_TYPE_F32) ? static_cast<float *>(t->data) : nullptr;
                            nd.gpu_nel         = nel;
                            ++imp.act_gpu_hits;
                        } else if (tbuf) {
                            nd.has_val = capture_tensor_f32(t, nd.val_f32, std::max<int64_t>(nel, imp.base_val_cap));
                            if (nd.has_val) ++imp.act_host_hits;
                            if (imp.tape_cuda_dev >= 0) (void) cudaSetDevice(imp.tape_cuda_dev);
                        }
                    }
                }
                if (need_a) {
                    amp_capture_node_aux(nd, t, imp.gpu_tape_active(), imp.tape_cuda_dev, imp.eff_max_mask_elems(),
                                         [&]() { imp.ensure_gpu_pools(); }, &imp.gpu_act_pool);
                    if (imp.tape_cuda_dev >= 0) (void) cudaSetDevice(imp.tape_cuda_dev);
                }
            }
            if (imp.tape_cuda_dev >= 0) (void) cudaSetDevice(imp.tape_cuda_dev);
            imp.cf_used_this_seq = true;
#endif
            imp.cb_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cf_bind_t0).count();
        } else {
            imp.recording = true;
            const int rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            imp.recording = false;
            if (rc != 0) {
                if (err_out) *err_out = "forward pass failed in reverse tape";
                return -1.0;
            }
            llama_synchronize(lctx);
        }
        imp.used_mask.assign(imp.nodes.size(), 0u);
        ms_fwd = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - seq_t0).count();

        // Some heads compute a padded row count and retain only the first n_vocab logits.
        int lm_head_idx = -1;
        const ggml_tensor * lm_head_w  = nullptr;
        const ggml_tensor * lm_head_lo = nullptr;   // [HILO] row-split head: lm_head_w is its .hi tier
        std::vector<int32_t> lm_head_perm;
        for (int i = (int) imp.nodes.size() - 1; i >= 0; --i) {
            const auto & nd = imp.nodes[(size_t) i];
            if (nd.op == GGML_OP_MUL_MAT_HILO && nd.ne[0] >= n_vocab && nd.ne[1] == n_tok) {
                const ggml_tensor * hi = unwrap_weight_tensor(nd.src[0]);
                const ggml_tensor * lo = unwrap_weight_tensor(nd.src[1]);
                if (hi && lo && hi->ne[2] == 1 && hi->ne[3] == 1 && nd.src[3] && capture_tensor_i32(nd.src[3], lm_head_perm) &&
                    (int64_t) lm_head_perm.size() >= hi->ne[1] + lo->ne[1]) {
                    lm_head_idx = i;
                    lm_head_w   = hi;
                    lm_head_lo  = lo;
                    break;
                }
            }
            if (nd.op == GGML_OP_MUL_MAT && nd.ne[0] >= n_vocab && nd.ne[1] == n_tok && nd.src[0] && !nd.src[0]->view_offs) {
                const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                if (w && w->ne[1] >= nd.ne[0] && (nd.ne[0] == n_vocab || GraphInspector::canonical_tensor_name(w->name) == "output.weight")) {
                    lm_head_idx = i;
                    lm_head_w   = w;
                    break;
                }
            }
        }
        if (lm_head_idx < 0 || !lm_head_w) {
            if (err_out) *err_out = "could not locate lm_head MUL_MAT node in forward tape";
            return -1.0;
        }

        // The loss sees the post-processed logits but the streamed head VJP needs a gradient at the raw projection.
        std::vector<AmpLogitPostOp> post_chain;
        {
            const ggml_tensor * cur = imp.nodes[(size_t) lm_head_idx].ptr;
            for (size_t i = (size_t) lm_head_idx + 1; i < imp.nodes.size(); ++i) {
                const auto & nd = imp.nodes[i];
                bool reads_cur = false;
                for (int s = 0; s < kMaxTapeSrc; ++s) reads_cur = reads_cur || (nd.src[s] == cur);
                if (!reads_cur) continue;
                const bool same_shape = nd.ne[0] == cur->ne[0] && nd.ne[1] * nd.ne[2] * nd.ne[3] == n_tok;
                if (nd.src[0] == cur && ((same_shape && nd.op == GGML_OP_CONT) ||
                        (nd.op == GGML_OP_VIEW && nd.view_offs == 0 && nd.ne[0] == n_vocab && nd.ne[1] == n_tok &&
                         nd.nb[0] == cur->nb[0] && nd.nb[1] == cur->nb[1]))) {
                    cur = nd.ptr;
                    continue;
                }
                if (same_shape && nd.src[0] == cur && (nd.op == GGML_OP_MUL || nd.op == GGML_OP_ADD) &&
                        nd.src[1] && ggml_is_scalar(nd.src[1])) {
                    int64_t shape[4];
                    const auto * scalar = imp.get_val(nd.src[1], shape);
                    if (!scalar || scalar->size() != 1) {
                        if (err_out) *err_out = "missing scalar in logit post-processing";
                        return -1.0;
                    }
                    AmpLogitPostOp op;
                    if (nd.op == GGML_OP_MUL) op.scale = scalar->front();
                    else op.bias = scalar->front();
                    post_chain.push_back(op);
                } else if (same_shape && nd.op == GGML_OP_SCALE && nd.src[0] == cur) {
                    AmpLogitPostOp op;
                    std::memcpy(&op.scale, &nd.op_params[0], sizeof(float));
                    std::memcpy(&op.bias,  &nd.op_params[1], sizeof(float));
                    post_chain.push_back(op);
                } else if (same_shape && nd.op == GGML_OP_UNARY && nd.src[0] == cur &&
                           (ggml_unary_op) nd.op_params[0] == GGML_UNARY_OP_TANH) {
                    AmpLogitPostOp op;
                    op.is_tanh = true;
                    post_chain.push_back(op);
                } else {
                    const std::string msg = std::string("unsupported op ") + ggml_op_name(nd.op) + " between lm_head and logits";
                    if (imp.strict_unhandled) {
                        if (err_out) *err_out = msg;
                        return -1.0;
                    }
                    if (imp.warned_dropped_ops.insert(-1).second) fprintf(stderr, "[amp-tape] WARNING: %s\n", msg.c_str());
                    break;
                }
                cur = nd.ptr;
            }
            if (cur->ne[0] != n_vocab) {
                if (err_out) *err_out = "padded lm_head missing a prefix vocabulary view";
                return -1.0;
            }
            if (!post_chain.empty() && std::getenv("AMP_TAPE_SKIP_POST_CHAIN")) post_chain.clear();
            imp.model_has_post_chain = post_chain.empty() ? 0 : 1;
        }
        // Optional early-stop index: when target_weights is non-empty, find earliest node referencing any target weight!
        int min_stop_idx = 0;
        if (!imp.target_weights.empty()) {
            int earliest = lm_head_idx;
            for (int i = 0; i < lm_head_idx; ++i) {
                const auto & nd = imp.nodes[(size_t) i];
                if (nd.op == GGML_OP_MUL_MAT || nd.op == GGML_OP_MUL_MAT_ID) {
                    const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                    if (w) {
                        const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                        if (imp.target_weights.count(wn)) {
                            earliest = i;
                            break;
                        }
                    }
                }
            }
            min_stop_idx = earliest;
        }

        const int64_t K_embd = lm_head_w->ne[0];
        std::vector<const float *> logit_ptrs((size_t) n_tok, nullptr);
        for (int32_t t = 0; t < n_tok; ++t) {
            logit_ptrs[(size_t) t] = llama_get_logits_ith(lctx, t);
            if (!logit_ptrs[(size_t) t]) {
                if (err_out) *err_out = "null logits during reverse tape";
                return -1.0;
            }
        }

        ggml_backend_buffer_t lm_buf = tensor_backing_buffer(lm_head_w);
        (void) lm_buf; // read only in CUDA builds
        const ggml_tensor * lm_src1 = imp.nodes[(size_t) lm_head_idx].src[lm_head_lo ? 2 : 1];

#ifdef AMP_HAVE_TAPE_LIVE
        // Build & cache S5 static capture plan after first full-capture forward pass for this shape.
        const bool live_env_on = (cont_base < 0) && amp_tape_live::is_enabled_from_env_value(std::getenv("AMP_TAPE_LIVENESS"));
        if (!imp.active_live_plan && live_attempt == 0 && imp.live_tracker.using_liveness(live_env_on) && !imp.nodes.empty()) {
            std::vector<amp_tape_live::GraphNodeDesc> descs(imp.nodes.size());
            for (size_t i = 0; i < imp.nodes.size(); ++i) {
                const auto & nd = imp.nodes[i];
                auto & gd = descs[i];
                gd.op = nd.op;
                if (nd.op == GGML_OP_UNARY || nd.op == GGML_OP_GLU) {
                    gd.ctx.op_param0 = nd.op_params[0];
                    gd.ctx.has_op_param0 = true;
                }
                if (nd.op == GGML_OP_GLU) {
                    gd.ctx.flags |= nd.src[1] ? amp_tape_live::AMP_NODE_GLU_SPLIT : amp_tape_live::AMP_NODE_GLU_FUSED;
                }
                // S5 P2 fixes: treat QSA_POOL_UPDATE (src[5]) and SJKVARN_SEAL (0) as in-place writers,
                // and set AMP_NODE_IS_INPLACE whenever a non-view-alias node carries view_src.
                if (nd.op == GGML_OP_QSA_POOL_UPDATE) {
                    gd.ctx.flags |= amp_tape_live::AMP_NODE_IS_INPLACE;
                    gd.ctx.aliased_src_mask |= amp_tape_live::src_bit(5);
                } else if (nd.op == GGML_OP_SJKVARN_SEAL) {
                    gd.ctx.flags |= amp_tape_live::AMP_NODE_IS_INPLACE;
                } else if (nd.view_src && !amp_tape_live::is_view_alias_op(nd.op)) {
                    gd.ctx.flags |= amp_tape_live::AMP_NODE_IS_INPLACE;
                }
                if (nd.op == GGML_OP_MUL_MAT && nd.src[0] && nd.src[1]) {
                    const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                    if (w && imp.is_model_weight(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
                        nd.src[0]->ne[0] == w->ne[0] && nd.src[0]->ne[1] == w->ne[1]) {
                        gd.ctx.flags |= amp_tape_live::AMP_NODE_WEIGHT_SRC0;
                        // Do NOT set AMP_NODE_SKIP_LINEAR_HOOK: want_lin_y in both CPU and GPU MUL_MAT
                        // paths reads x for every model weight (including MoE routers and non-target layers).
                    }
                } else if (nd.op == GGML_OP_MUL_MAT_ID && nd.src[0]) {
                    const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                    if (w && imp.is_model_weight(w)) {
                        gd.ctx.flags |= amp_tape_live::AMP_NODE_WEIGHT_SRC0;
                    }
                }
                for (int s = 0; s < std::min(kMaxTapeSrc, GGML_MAX_SRC); ++s) {
                    if (nd.src[s]) {
                        auto sit = imp.ptr_to_idx.find(nd.src[s]);
                        if (sit != imp.ptr_to_idx.end()) gd.src_idx[s] = (int32_t) sit->second;
                    }
                }
                if (nd.view_src) {
                    auto vit = imp.ptr_to_idx.find(nd.view_src);
                    if (vit != imp.ptr_to_idx.end()) gd.view_src_idx = (int32_t) vit->second;
                }
            }
            Impl::LivePlanEntry entry;
            entry.active_hooks = imp.cur_active_hooks;
            entry.ops.resize(imp.nodes.size());
            entry.nels.resize(imp.nodes.size());
            for (size_t i = 0; i < imp.nodes.size(); ++i) {
                entry.ops[i]  = imp.nodes[i].op;
                entry.nels[i] = imp.nodes[i].ne[0] * imp.nodes[i].ne[1] * imp.nodes[i].ne[2] * imp.nodes[i].ne[3];
            }
            entry.plan = amp_tape_live::compute_graph_capture_plan(descs, imp.cur_active_hooks, /*force_full_capture=*/false, /*respect_env_kill_switch=*/true);
            // S5 P2 fix: always include lm_head input in capture plan (and lm_head itself when post_chain is present).
            if (lm_src1) {
                auto lsit = imp.ptr_to_idx.find(lm_src1);
                if (lsit != imp.ptr_to_idx.end() && lsit->second < entry.plan.need_val.size()) {
                    if (!entry.plan.need_val[lsit->second]) {
                        entry.plan.need_val[lsit->second] = 1u;
                        ++entry.plan.n_captured_nodes;
                    }
                }
            }
            if (!post_chain.empty() && (size_t) lm_head_idx < entry.plan.need_val.size()) {
                entry.plan.need_val[(size_t) lm_head_idx] = 1u;
            }
            imp.live_plans[cap_key] = std::move(entry);
        }

        // Pre-sweep operand validation under pruned plan (BEFORE any hook fires!).
        // Nodes exceeding capture cap are NOT liveness misses (rerunning full capture could not capture them).
        if (imp.active_live_plan && !imp.active_live_plan->plan.full_capture_used) {
            const auto & lp = imp.active_live_plan->plan;
            for (size_t i = (size_t) std::max(0, min_stop_idx); i < (size_t) lm_head_idx && i < imp.nodes.size(); ++i) {
                const auto & nd = imp.nodes[i];
                if (i < lp.need_val.size() && lp.need_val[i]) {
                    const int64_t nel = nd.ne[0] * nd.ne[1] * nd.ne[2] * nd.ne[3];
                    const bool big_y_cap = (nd.op == GGML_OP_MUL_MAT_ID || nd.op == GGML_OP_MUL_MAT) && (bool) imp.need_linear_y_fn;
                    const int64_t val_cap = big_y_cap ? std::max<int64_t>(67108864LL, imp.base_val_cap) : imp.base_val_cap;
                    if (nel > val_cap && imp.large_cap_budget == 0) continue;
                    const bool is_float = (nd.type == GGML_TYPE_F32 || nd.type == GGML_TYPE_F16 || nd.type == GGML_TYPE_BF16);
                    if (is_float && nel > 0 && !nd.has_gpu_val && !nd.has_spill_val && !nd.has_val) {
                        const auto act = imp.live_tracker.report_miss(i, nd.op, /*operand=*/-1, nd.name.c_str(), stderr);
                        if (act == amp_tape_live::MissAction::RetryFullCapture) {
                            imp.live_miss_retry = true;
                            break;
                        }
                        if (err_out) *err_out = "amp-tape-live hard miss failure";
                        return -1.0;
                    }
                }
            }
            if (imp.live_miss_retry) continue;
        }
#endif

        // Locate raw pre-post-chain lm_head logits u (captured on device or host when !post_chain.empty()).
        const auto & lm_nd = imp.nodes[(size_t) lm_head_idx];
        const int64_t raw_u_stride = lm_nd.ne[0];
        const float * raw_u_dev_ptr = nullptr;
        const float * raw_u_host_ptr = nullptr;
        std::vector<float> raw_u_host_buf;
        if (!post_chain.empty() && raw_u_stride >= n_vocab) {
            int64_t un[4] = {};
            if (imp.gpu_tape_active()) {
                raw_u_dev_ptr = imp.get_gpu_val(lm_nd.ptr, un);
                if (raw_u_dev_ptr) {
                    // Ensure async widen (if F16/BF16) completes before default-stream logit kernel reads raw_u_dev_ptr.
                    if (!amp_polish_gpu_sync()) {
                        raw_u_dev_ptr = nullptr;
                    }
                }
            }
            if (!raw_u_dev_ptr) {
                const auto * uv = imp.get_val(lm_nd.ptr, un);
                if (uv && (int64_t) uv->size() >= (int64_t) n_tok * raw_u_stride) {
                    raw_u_host_ptr = uv->data();
                }
            }
        }

        for (int32_t draw_idx = 0; draw_idx < eff_draws; ++draw_idx) {
            if (hooks.on_draw_begin) {
                hooks.on_draw_begin(draw_idx);
            }
            const auto lm_t0 = std::chrono::steady_clock::now();
            std::vector<float> G_embd((size_t) n_tok * (size_t) K_embd, 0.0f);
            double loss_sum = 0.0;

            const std::string lm_wn = GraphInspector::canonical_tensor_name(lm_head_w->name);
            const bool want_lm_scale_grad = hooks.on_row_scale_grad && !lm_head_lo && lm_wn != "token_embd.weight" &&
                                            (imp.target_weights.empty() || imp.target_weights.count(lm_wn) != 0u);
            std::vector<float> h_lm_scale_grad;

            bool fused_gpu_lm_done = false;
#ifdef GGML_USE_CUDA
            if (eff_draws == 1 && lm_head_w->ne[1] == n_vocab && post_chain.size() <= AMP_MAX_LOGIT_POST_OPS && imp.use_cuda && imp.cuda_targets_fn && !lm_head_lo && lm_head_w->data && lm_buf) {
                AmpReverseTape::CudaLogitTargets ctargets;
                if (imp.cuda_targets_fn(n_tok, n_vocab, ctargets)) {
                    if (want_lm_scale_grad) h_lm_scale_grad.assign((size_t) n_vocab, 0.0f);
                    bool lm_sg_valid = true;
                    fused_gpu_lm_done = amp_yaqa_cuda_logit_grad_and_lm_head(
                        logit_ptrs.data(), ctargets, (int) lm_head_w->type, lm_head_w->data,
                        K_embd, G_embd.data(), &loss_sum,
                        want_lm_scale_grad ? h_lm_scale_grad.data() : nullptr,
                        post_chain.empty() ? nullptr : &post_chain,
                        &lm_sg_valid,
                        raw_u_dev_ptr, raw_u_host_ptr, raw_u_stride);
                    if (fused_gpu_lm_done) {
                        gpu_logit_used = 1;
                        if (want_lm_scale_grad) {
                            if (lm_sg_valid) {
                                imp.any_hook_fired_this_seq = true;
                                hooks.on_row_scale_grad(lm_wn, lm_head_w, h_lm_scale_grad.data(), n_vocab, K_embd);
                            } else if (imp.warned_dropped_ops.insert(-2).second) {
                                fprintf(stderr, "[amp-tape] NOTE: skipping %s row-scale gradient (post-chain saturated tanh softcap or not cleanly invertible)\n",
                                        lm_wn.c_str());
                            }
                        }
                    }
                }
            }
#endif

            if (!fused_gpu_lm_done) {
                // Ensure raw_u_host_ptr is available for CPU post_chain backward if we had raw_u on GPU only.
                if (!post_chain.empty() && !raw_u_host_ptr && raw_u_dev_ptr) {
                    int64_t un[4] = {};
                    const auto * uv = imp.get_val(lm_nd.ptr, un);
                    if (uv && (int64_t) uv->size() >= (int64_t) n_tok * raw_u_stride) {
                        raw_u_host_ptr = uv->data();
                    }
                }
                std::vector<float> G_z_all((size_t) n_tok * (size_t) n_vocab);
                if (imp.parallel_logit_grad && imp.n_threads > 1 && n_tok >= 8) {
                    const int use_t = std::min<int>(imp.n_threads, (int) n_tok);
                    std::vector<double> t_loss((size_t) use_t, 0.0);
                    std::vector<uint8_t> t_ok((size_t) use_t, 1u);
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) use_t);
                    for (int tid = 0; tid < use_t; ++tid) {
                        const int32_t t0 = (n_tok * tid) / use_t;
                        const int32_t t1 = (n_tok * (tid + 1)) / use_t;
                        workers.emplace_back([&, tid, t0, t1, draw_idx]() {
                            double ls = 0.0;
                            for (int32_t t = t0; t < t1; ++t) {
                                const double lt = logit_grad_fn(t, draw_idx, logit_ptrs[(size_t) t], n_vocab,
                                                                G_z_all.data() + (size_t) t * (size_t) n_vocab);
                                if (lt < 0.0 || !std::isfinite(lt)) {
                                    t_ok[(size_t) tid] = 0u;
                                    return;
                                }
                                ls += lt;
                            }
                            t_loss[(size_t) tid] = ls;
                        });
                    }
                    for (auto & th : workers) th.join();
                    for (int tid = 0; tid < use_t; ++tid) {
                        if (!t_ok[(size_t) tid]) {
                            if (err_out) *err_out = "invalid loss/gradient from logit_grad_fn";
                            return -1.0;
                        }
                        loss_sum += t_loss[(size_t) tid];
                    }
                } else {
                    for (int32_t t = 0; t < n_tok; ++t) {
                        const double lt = logit_grad_fn(t, draw_idx, logit_ptrs[(size_t) t], n_vocab,
                                                        G_z_all.data() + (size_t) t * (size_t) n_vocab);
                        if (lt < 0.0 || !std::isfinite(lt)) {
                            if (err_out) *err_out = "invalid loss/gradient from logit_grad_fn";
                            return -1.0;
                        }
                        loss_sum += lt;
                    }
                }

                if (!post_chain.empty()) {
                    parallel_for_range(imp.n_threads, n_tok, 1, [&](int64_t t0, int64_t t1) {
                        for (int64_t t = t0; t < t1; ++t) {
                            const float * u_row = raw_u_host_ptr ? (raw_u_host_ptr + (size_t) t * (size_t) raw_u_stride) : nullptr;
                            amp_logit_post_chain_backward(post_chain, logit_ptrs[(size_t) t],
                                                          G_z_all.data() + (size_t) t * (size_t) n_vocab, n_vocab, u_row);
                        }
                    });
                }

                // Fire on_linear hook for lm_head when explicitly targeted (e.g. Stage-1 trace-only Fisher sensitivity).
                if (hooks.on_linear && lm_src1 && !lm_head_lo) {
                    if (imp.target_weights.empty() || imp.target_weights.count(lm_wn) != 0u) {
                        int64_t xln[4] = {};
                        const auto * xlv = imp.get_val(lm_src1, xln);
                        if (xlv && (int64_t) xlv->size() >= (int64_t) n_tok * K_embd) {
                            imp.any_hook_fired_this_seq = true;
                            hooks.on_linear(lm_wn, lm_head_w, xlv->data(), nullptr, G_z_all.data(), n_tok, n_vocab, K_embd);
                        }
                    }
                }
                // Accumulate exact multiplicative row-scale gradient for output.weight: g_scale[r] = sum_t g_y[t, r] * y_raw[t, r].
                // Uses raw forward logits u directly when available (zero atanh precision loss).
                if (want_lm_scale_grad) {
                    bool can_compute = true;
                    bool saturated = false;
                    if (!post_chain.empty() && !raw_u_host_ptr) {
                        for (const auto & op : post_chain) {
                            if (!op.is_tanh && !(std::fabs(op.scale) > 1e-12f)) {
                                can_compute = false;
                                break;
                            }
                        }
                    }
                    const int64_t M_lm = lm_head_w->ne[1];
                    std::vector<double> g_acc((size_t) M_lm, 0.0);
                    std::vector<float> y_raw;
                    if (can_compute) {
                        for (int32_t t = 0; t < n_tok; ++t) {
                            const float * g_row = G_z_all.data() + (size_t) t * (size_t) n_vocab;
                            const float * y_row = raw_u_host_ptr ? (raw_u_host_ptr + (size_t) t * (size_t) raw_u_stride) : logit_ptrs[(size_t) t];
                            if (!post_chain.empty() && !raw_u_host_ptr) {
                                y_raw.assign(y_row, y_row + n_vocab);
                                for (int oi = (int) post_chain.size() - 1; oi >= 0; --oi) {
                                    const auto & op = post_chain[(size_t) oi];
                                    if (op.is_tanh) {
                                        for (int32_t v = 0; v < n_vocab; ++v) {
                                            const float val = y_raw[(size_t) v];
                                            if (!(std::fabs(val) < 0.9999f)) { saturated = true; can_compute = false; break; }
                                            y_raw[(size_t) v] = std::atanh(val);
                                        }
                                    } else {
                                        const float inv_s = 1.0f / op.scale;
                                        for (int32_t v = 0; v < n_vocab; ++v) {
                                            y_raw[(size_t) v] = (y_raw[(size_t) v] - op.bias) * inv_s;
                                        }
                                    }
                                    if (!can_compute) break;
                                }
                                if (!can_compute) break;
                                y_row = y_raw.data();
                            }
                            for (int32_t v = 0; v < n_vocab; ++v) {
                                g_acc[(size_t) v] += (double) g_row[v] * (double) y_row[v];
                            }
                        }
                    }
                    if (can_compute) {
                        h_lm_scale_grad.resize((size_t) M_lm);
                        for (int64_t r = 0; r < M_lm; ++r) h_lm_scale_grad[(size_t) r] = (float) g_acc[(size_t) r];
                        imp.any_hook_fired_this_seq = true;
                        hooks.on_row_scale_grad(lm_wn, lm_head_w, h_lm_scale_grad.data(), M_lm, K_embd);
                    } else if (imp.warned_dropped_ops.insert(-2).second) {
                        fprintf(stderr, "[amp-tape] NOTE: skipping %s row-scale gradient (post-chain %s)\n",
                                lm_wn.c_str(), saturated ? "saturated tanh softcap" : "not cleanly invertible");
                    }
                }
                // Stream lm_head backward: G_embd [T, K] += G_z_blk [T, mr] @ W_out_blk [mr, K]
                constexpr int64_t kVocabBlk = 8192;
                std::vector<float> W_blk, Gz_blk;
                if (lm_head_lo && !hilo_mul_mat_bwd_f32(lm_head_w, lm_head_lo, lm_head_perm.data(), n_vocab, 0, G_z_all.data(), n_tok,
                                                        G_embd.data(), imp.use_cuda, imp.n_threads)) {
                    if (err_out) *err_out = "failed dequantizing HiLo lm_head tiers";
                    return -1.0;
                }
                for (int64_t v0 = 0; !lm_head_lo && v0 < n_vocab; v0 += kVocabBlk) {   // a HiLo head ran above
                    const int64_t mr = std::min<int64_t>(kVocabBlk, n_vocab - v0);
                    if (!dequantize_weight_rows_f32(lm_head_w, v0, mr, 0, W_blk, imp.n_threads)) {
                        if (err_out) *err_out = "failed dequantizing lm_head block";
                        return -1.0;
                    }
                    Gz_blk.resize((size_t) n_tok * (size_t) mr);
                    for (int32_t t = 0; t < n_tok; ++t) {
                        std::memcpy(Gz_blk.data() + (size_t) t * (size_t) mr,
                                    G_z_all.data() + (size_t) t * (size_t) n_vocab + (size_t) v0,
                                    (size_t) mr * sizeof(float));
                    }
                    bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                    if (imp.use_cuda) {
                        gpu_ok = amp_yaqa_cuda_gemm_nn(Gz_blk.data(), n_tok, mr, W_blk.data(), K_embd, G_embd.data(), /*accumulate=*/true);
                    }
#endif
                    if (!gpu_ok) {
                        matmul_cpu_nn(Gz_blk.data(), n_tok, mr, W_blk.data(), K_embd, G_embd.data(), /*accumulate=*/true, imp.n_threads);
                    }
                }
                std::vector<float>().swap(G_z_all);
            }
            ms_logit_lm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lm_t0).count();
            total_loss_sum += loss_sum;

            std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
            if (lm_src1) {
                grads[lm_src1] = std::move(G_embd);
            }
            if (!imp.sweep_backward_impl(lm_head_idx - 1, min_stop_idx, grads, hooks, err_out)) {
#ifdef AMP_HAVE_TAPE_LIVE
                if (imp.live_miss_retry && !imp.live_miss_hard_fail && !imp.any_hook_fired_this_seq && live_attempt == 0) {
                    break;
                }
                imp.active_live_plan = nullptr;
#endif
                return -1.0;
            }
        }
#ifdef AMP_HAVE_TAPE_LIVE
        if (imp.live_miss_retry && !imp.live_miss_hard_fail && !imp.any_hook_fired_this_seq && live_attempt == 0) {
            continue;
        }
#endif
        break;
    }
#ifdef AMP_HAVE_TAPE_LIVE
    imp.active_live_plan = nullptr;
#endif

    if (!imp.polish_mode && !imp.active_cap_prof && !imp.nodes.empty()) {
        Impl::CaptureProfile prof;
        prof.ops.resize(imp.nodes.size());
        prof.nels.resize(imp.nodes.size());
        prof.mask = imp.used_mask;
        for (size_t i = 0; i < imp.nodes.size(); ++i) {
            prof.ops[i]  = imp.nodes[i].op;
            prof.nels[i] = imp.nodes[i].ne[0] * imp.nodes[i].ne[1] * imp.nodes[i].ne[2] * imp.nodes[i].ne[3];
        }
        imp.cap_profiles[cap_key] = std::move(prof);
    }

    const double ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - seq_t0).count();
    const double ms_named_bwd = imp.ms_mulmat_deq + imp.ms_mulmat_gemm + imp.ms_hooks + imp.ms_flash +
                                imp.ms_bwd_mm_ctrl + imp.ms_bwd_norm + imp.ms_bwd_ewise + imp.ms_bwd_shape +
                                imp.ms_bwd_rope + imp.ms_bwd_ssm + imp.ms_bwd_gdn + imp.ms_bwd_ssm_conv +
                                imp.ms_bwd_hc + imp.ms_bwd_set_rows_cpy + imp.ms_bwd_d2h + imp.ms_bwd_h2d +
                                imp.ms_bwd_alloc + imp.ms_bwd_sync + imp.ms_bwd_other;
    ms_resid = std::max(0.0, ms_total - ms_fwd - ms_logit_lm - ms_named_bwd);
    if (imp.prof_this_seq) {
        const double act_mb = imp.gpu_act_pool ? (double) amp_gpu_act_pool_used_bytes(imp.gpu_act_pool) / 1048576.0 : 0.0;
        const double spill_mb = imp.pinned_spill_pool ? (double) amp_pinned_spill_used_bytes(imp.pinned_spill_pool) / 1048576.0 : 0.0;
        uint64_t live_miss = 0, live_rerun = 0;
#ifdef AMP_HAVE_TAPE_LIVE
        live_miss  = imp.live_tracker.total_misses;
        live_rerun = imp.live_tracker.total_reruns;
#endif
        printf("[amp-tape-profile] seq=%d (T=%d, B=%d, pre=%d, draws=%d, cap=%d/%zu, bridged=%d): total=%.0fms | fwd=%.0fms (cb_d2h=%.0fms) | logit+lm=%.0fms (gpu=%d) | "
               "mm_deq=%.0fms mm_gemm=%.0fms mm_ctrl=%.0fms (wcache=%d direct=%d) | hooks=%.0fms | flash=%.0fms (gpu=%d) | "
               "bwd[norm=%.0fms ewise=%.0fms shape=%.0fms rope=%.0fms gdn=%.0fms(%llu) ssm=%.0fms(%llu) hc=%.0fms(%llu) set_rows_cpy=%.0fms(%llu) "
               "d2h=%.0fms(%llu,%.1fMiB) h2d=%.0fms(%llu,%.1fMiB) alloc=%.0fms(%llu,%.1fMiB) sync=%.0fms other=%.0fms(%llu) resid=%.0fms] | "
               "gpu_tape=%d copy_free=%d cf_nodes=%d cf_mib=%.0f sync_tmr=%d act=%d/%d/%d (vram=%.0fMiB spill=%.0fMiB) bwd=%d/%d d2h=%d h2d=%d live_miss=%llu live_rerun=%llu\n",
               imp.seq_call_count, n_tok_per_seq, n_seqs, n_prefix, eff_draws, imp.cap_nodes_taken, imp.nodes.size(), imp.sched_copies_bridged, ms_total, ms_fwd, imp.cb_d2h_ms,
               ms_logit_lm, gpu_logit_used, imp.ms_mulmat_deq, imp.ms_mulmat_gemm, imp.ms_bwd_mm_ctrl,
               imp.gpu_wcache_hits, imp.gpu_direct_hits, imp.ms_hooks, imp.ms_flash, imp.gpu_flash_hits,
               imp.ms_bwd_norm, imp.ms_bwd_ewise, imp.ms_bwd_shape, imp.ms_bwd_rope,
               imp.ms_bwd_gdn, (unsigned long long) imp.cnt_gdn,
               imp.ms_bwd_ssm_conv, (unsigned long long) imp.cnt_ssm_conv,
               imp.ms_bwd_hc, (unsigned long long) imp.cnt_hc,
               imp.ms_bwd_set_rows_cpy, (unsigned long long) imp.cnt_set_rows_cpy,
               imp.ms_bwd_d2h, (unsigned long long) imp.cnt_d2h, (double) imp.bytes_d2h / 1048576.0,
               imp.ms_bwd_h2d, (unsigned long long) imp.cnt_h2d, (double) imp.bytes_h2d / 1048576.0,
               imp.ms_bwd_alloc, (unsigned long long) imp.cnt_alloc, (double) imp.bytes_alloc / 1048576.0,
               imp.ms_bwd_sync, imp.ms_bwd_other, (unsigned long long) imp.cnt_other, ms_resid,
               imp.gpu_tape_active() ? 1 : 0, imp.cf_used_this_seq ? 1 : 0, imp.cf_nodes_flagged, (double) imp.cf_flagged_bytes / 1048576.0,
               imp.sync_timers ? 1 : 0, imp.act_gpu_hits, imp.act_spill_hits, imp.act_host_hits, act_mb, spill_mb,
               imp.gpu_bwd_ops, imp.cpu_bwd_ops, imp.gpu_d2h_syncs, imp.gpu_h2d_syncs,
               (unsigned long long) live_miss, (unsigned long long) live_rerun);
        fflush(stdout);
    }

    return total_loss_sum / (double) ((int64_t) eff_draws * (int64_t) n_tok);
}

bool AmpReverseTape::eval_cgraph_backward(
        ggml_backend_sched_t sched,
        struct ggml_cgraph * gf,
        const std::vector<CGraphSeed> & seeds,
        const AmpBackwardHooks & hooks,
        std::unordered_map<const ggml_tensor *, std::vector<float>> & out_grads,
        std::string * err_out) {
    out_grads.clear();
    if (!sched || !gf || seeds.empty()) {
        if (err_out) *err_out = "invalid arguments to eval_cgraph_backward";
        return false;
    }

    auto & imp = *impl_;
    imp.reset_nodes();
    imp.small_weight_cache.clear();
    imp.pos_offset = 0;
    imp.cb_d2h_ms = 0.0;
    imp.cap_nodes_taken = 0;
    imp.n_dropped_ops = 0;
    imp.large_cap_used = 0;
    imp.large_cap_warned = false;
    imp.active_cap_prof = nullptr;
#ifdef AMP_HAVE_TAPE_LIVE
    imp.live_miss_retry = false;
    imp.live_miss_hard_fail = false;
    imp.any_hook_fired_this_seq = false;
#endif
    imp.skip_lm_head_capture = false;
    imp.n_vocab = 0;

    ggml_backend_sched_set_eval_callback(sched, AmpReverseTape::eval_callback, this);
    imp.recording = true;
    const enum ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    imp.recording = false;
    ggml_backend_sched_synchronize(sched);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    imp.skip_lm_head_capture = true;

    if (st != GGML_STATUS_SUCCESS) {
        if (err_out) *err_out = "ggml_backend_sched_graph_compute failed in eval_cgraph_backward";
        return false;
    }
    imp.used_mask.assign(imp.nodes.size(), 0u);

    for (const auto & sd : seeds) {
        if (!sd.target) {
            if (err_out) *err_out = "null seed target in eval_cgraph_backward";
            return false;
        }
        const int64_t nel = ggml_nelements(sd.target);
        if (nel <= 0 || (int64_t) sd.grad_out.size() != nel) {
            if (err_out) *err_out = "seed gradient size mismatch in eval_cgraph_backward";
            return false;
        }
        accum_broadcast(out_grads, sd.target, sd.target->ne, sd.grad_out.data(), sd.target->ne, 1.0f, imp.n_threads);
    }

    if (imp.nodes.empty()) return true;
    return imp.sweep_backward_impl((int) imp.nodes.size() - 1, 0, out_grads, hooks, err_out, /*materialize_out_grads=*/true);
}

bool AmpReverseTape::Impl::sweep_backward_impl(
        int start_idx,
        int min_stop_idx,
        std::unordered_map<const ggml_tensor *, std::vector<float>> & grads,
        const AmpBackwardHooks & hooks,
        std::string * err_out,
        bool materialize_out_grads) {
    auto & imp = *this;
    bool drop_recorded = false;
    auto record_drop = [&](ggml_op op, const std::vector<float> & g_out, int64_t nel, const char * reason) {
        if (drop_recorded) return;
        drop_recorded = true;
        double gn2 = 0.0;
        for (float v : g_out) gn2 += (double) v * (double) v;
        if (!std::isfinite(gn2) || gn2 > 0.0) {
            if (imp.n_dropped_ops == 0) imp.first_dropped_op = std::string(ggml_op_name(op)) + " (" + reason + ")";
            ++imp.n_dropped_ops;
            if (imp.warned_dropped_ops.insert((int) op).second) {
                fprintf(stderr, "[amp-tape] WARNING: %s %s dropped non-zero backward gradient (nel=%lld, norm=%.3e)\n",
                        reason, ggml_op_name(op), (long long) nel, std::sqrt(gn2));
            }
        }
    };

    const bool use_gpu_tape = imp.gpu_tape_active();
    if (use_gpu_tape) imp.ensure_gpu_pools();
    const bool gpu_ready = use_gpu_tape && imp.gpu_act_pool && imp.gpu_grad_pool;

    // Single-owner gradient map: any tensor lives in gpu_grads XOR grads (never both).
    std::unordered_map<const ggml_tensor *, std::pair<float *, int64_t>> gpu_grads;
    struct GpuGradGuard {
        AmpGpuGradPool * pool;
        std::unordered_map<const ggml_tensor *, std::pair<float *, int64_t>> & map;
        std::unordered_map<const ggml_tensor *, std::pair<float *, int64_t>> & widen_map;
        ~GpuGradGuard() {
            if (!pool) return;
            for (auto & kv : widen_map) {
                if (kv.second.first && kv.second.second > 0) {
                    amp_gpu_grad_pool_release(pool, kv.second.first, (size_t) kv.second.second);
                }
            }
            widen_map.clear();
            for (auto & kv : map) {
                if (kv.second.first && kv.second.second > 0) {
                    amp_gpu_grad_pool_release(pool, kv.second.first, (size_t) kv.second.second);
                }
            }
            map.clear();
        }
    } gpu_grad_guard{ imp.gpu_grad_pool, gpu_grads, imp.sweep_widen_cache };

    auto flush_gpu_grad_to_host = [&](const ggml_tensor * p) {
        if (!p || gpu_grads.empty()) return;
        auto it = gpu_grads.find(p);
        if (it == gpu_grads.end()) return;
        const auto sync_t0 = imp.prof_this_seq ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        float * d_ptr = it->second.first;
        const int64_t gnel = it->second.second;
        gpu_grads.erase(it);
        if (d_ptr && gnel > 0) {
            std::vector<float> hv((size_t) gnel);
            if (amp_polish_gpu_copy_d2h(d_ptr, hv.data(), gnel)) {
                ++imp.gpu_d2h_syncs;
                auto & dst = grads[p];
                if ((int64_t) dst.size() == gnel) {
                    for (int64_t i = 0; i < gnel; ++i) dst[(size_t) i] += hv[(size_t) i];
                } else {
                    dst = std::move(hv);
                }
            }
            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_ptr, (size_t) gnel);
        }
        if (imp.prof_this_seq) {
            imp.ms_bwd_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sync_t0).count();
        }
    };

    auto flush_node_srcs_to_host = [&](const TapeNode & nd) {
        if (gpu_grads.empty()) return;
        for (int s = 0; s < kMaxTapeSrc; ++s) {
            if (nd.src[s]) flush_gpu_grad_to_host(nd.src[s]);
        }
        const ggml_tensor * b = nd.view_src;
        while (b) {
            flush_gpu_grad_to_host(b);
            b = b->view_src;
        }
    };

    // Move initial host seed gradients (typically just lm_src1) onto GPU once!
    if (gpu_ready && !grads.empty()) {
        for (auto it = grads.begin(); it != grads.end(); ) {
            const int64_t gnel = (int64_t) it->second.size();
            if (it->first && gnel > 0) {
                float * d_seed = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) gnel);
                if (d_seed && amp_polish_gpu_copy_h2d(it->second.data(), d_seed, gnel)) {
                    gpu_grads[it->first] = { d_seed, gnel };
                    ++imp.gpu_h2d_syncs;
                    it = grads.erase(it);
                    continue;
                }
                if (d_seed) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_seed, (size_t) gnel);
            }
            ++it;
        }
    }

    auto ensure_dst_on_gpu = [&](const ggml_tensor * dst, int64_t dst_nel, bool zero_if_fresh, float * & d_out, bool * already_out = nullptr) -> bool {
        auto git = gpu_grads.find(dst);
        if (git != gpu_grads.end() && git->second.second == dst_nel && git->second.first) {
            d_out = git->second.first;
            if (already_out) *already_out = true;
            return true;
        }
        auto hit = grads.find(dst);
        if (hit != grads.end() && (int64_t) hit->second.size() == dst_nel) {
            float * d_new = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) dst_nel);
            if (!d_new || !amp_polish_gpu_copy_h2d(hit->second.data(), d_new, dst_nel)) {
                if (d_new) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_new, (size_t) dst_nel);
                return false;
            }
            ++imp.gpu_h2d_syncs;
            grads.erase(hit);
            gpu_grads[dst] = { d_new, dst_nel };
            d_out = d_new;
            if (already_out) *already_out = true;
            return true;
        }
        if (hit != grads.end()) grads.erase(hit);
        float * d_new = zero_if_fresh
            ? amp_gpu_grad_pool_acquire_zeroed(imp.gpu_grad_pool, (size_t) dst_nel)
            : amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) dst_nel);
        if (!d_new) return false;
        gpu_grads[dst] = { d_new, dst_nel };
        d_out = d_new;
        if (already_out) *already_out = false;
        return true;
    };

    auto accum_gpu_move_or_add = [&](const ggml_tensor * dst, const int64_t dst_ne[4], float * d_src, int64_t src_nel) {
        if (!dst || !d_src || src_nel <= 0) {
            if (d_src && src_nel > 0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_src, (size_t) src_nel);
            return;
        }
        const int64_t dst_nel = dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3];
        if (dst_nel != src_nel) {
            // Shape mismatch: fall back to host broadcast reduction cleanly.
            std::vector<float> hv((size_t) src_nel);
            if (amp_polish_gpu_copy_d2h(d_src, hv.data(), src_nel)) {
                ++imp.gpu_d2h_syncs;
                flush_gpu_grad_to_host(dst);
                accum_broadcast(grads, dst, dst_ne, hv.data(), dst_ne, 1.0f, imp.n_threads);
            }
            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_src, (size_t) src_nel);
            return;
        }
        auto git = gpu_grads.find(dst);
        if (git != gpu_grads.end() && git->second.second == dst_nel && git->second.first) {
            amp_polish_gpu_add_scale_acc(git->second.first, d_src, 1.0f, dst_nel);
            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_src, (size_t) src_nel);
            return;
        }
        auto hit = grads.find(dst);
        if (hit != grads.end() && (int64_t) hit->second.size() == dst_nel) {
            // Upgrade host grad to GPU and add d_src into it; if that fails, add on host.
            float * d_up = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) dst_nel);
            if (d_up && amp_polish_gpu_copy_h2d(hit->second.data(), d_up, dst_nel)) {
                ++imp.gpu_h2d_syncs;
                amp_polish_gpu_add_scale_acc(d_up, d_src, 1.0f, dst_nel);
                grads.erase(hit);
                gpu_grads[dst] = { d_up, dst_nel };
                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_src, (size_t) src_nel);
                return;
            }
            if (d_up) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_up, (size_t) dst_nel);
            std::vector<float> hv((size_t) dst_nel);
            if (amp_polish_gpu_copy_d2h(d_src, hv.data(), dst_nel)) {
                ++imp.gpu_d2h_syncs;
                for (int64_t i = 0; i < dst_nel; ++i) hit->second[(size_t) i] += hv[(size_t) i];
            }
            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_src, (size_t) src_nel);
            return;
        }
        if (hit != grads.end()) grads.erase(hit);
        gpu_grads[dst] = { d_src, dst_nel };
    };

    auto accum_gpu_broadcast = [&](const ggml_tensor * dst, const int64_t dst_ne[4],
                                   const float * d_src, const int64_t src_ne[4], float scale) -> bool {
        if (!dst || !d_src) return true;
        const int64_t dst_nel = dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3];
        const int64_t src_nel = src_ne[0] * src_ne[1] * src_ne[2] * src_ne[3];
        if (dst_nel <= 0 || src_nel <= 0) return true;
        bool already = false;
        float * d_dst = nullptr;
        if (!ensure_dst_on_gpu(dst, dst_nel, /*zero_if_fresh=*/false, d_dst, &already)) {
            return false;
        }
        return amp_polish_gpu_add_broadcast_acc(d_dst, dst_ne, d_src, src_ne, scale, /*overwrite=*/!already);
    };

    auto bwd_timer_bucket = [&](ggml_op op) -> double * {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_MUL_MAT_HILO:
            case GGML_OP_MUL_MAT_HILO_ID:
            case GGML_OP_FLASH_ATTN_EXT:
                return &imp.ms_bwd_mm_ctrl;
            case GGML_OP_RMS_NORM:
            case GGML_OP_NORM:
            case GGML_OP_L2_NORM:
                return &imp.ms_bwd_norm;
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_SCALE:
            case GGML_OP_MUL:
            case GGML_OP_DIV:
            case GGML_OP_UNARY:
            case GGML_OP_CLAMP:
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_MEAN:
            case GGML_OP_GLU:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_TOP_K_MASK:
            case GGML_OP_FILL:
                return &imp.ms_bwd_ewise;
            case GGML_OP_SET_ROWS:
            case GGML_OP_CPY:
                ++imp.cnt_set_rows_cpy;
                return &imp.ms_bwd_set_rows_cpy;
            case GGML_OP_RESHAPE:
            case GGML_OP_CONT:
            case GGML_OP_DUP:
            case GGML_OP_REPEAT:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONCAT:
            case GGML_OP_PAD:
            case GGML_OP_GET_ROWS:
            case GGML_OP_ADD_ID:
                return &imp.ms_bwd_shape;
            case GGML_OP_ROPE:
                return &imp.ms_bwd_rope;
            case GGML_OP_GATED_DELTA_NET:
                ++imp.cnt_gdn;
                return &imp.ms_bwd_gdn;
            case GGML_OP_SSM_CONV:
                ++imp.cnt_ssm_conv;
                return &imp.ms_bwd_ssm_conv;
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_DOWN:
            case GGML_OP_DSV4_HC_UP:
                ++imp.cnt_hc;
                return &imp.ms_bwd_hc;
            case GGML_OP_DEPTH_MIX:
            case GGML_OP_QWEN4_ATTN_GATE_MUL:
                return &imp.ms_bwd_ssm;
            default:
                ++imp.cnt_other;
                return &imp.ms_bwd_other;
        }
    };
    struct NodeTimerGuard {
        bool enabled;
        double * bucket;
        Impl * imp_ptr;
        std::chrono::steady_clock::time_point t0;
        double sub_start;
        NodeTimerGuard(bool en, double * b, Impl * ip)
            : enabled(en), bucket(b), imp_ptr(ip),
              t0(en ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}),
              sub_start(en ? (ip->ms_mulmat_deq + ip->ms_mulmat_gemm + ip->ms_hooks + ip->ms_flash +
                              ip->ms_bwd_sync + ip->ms_bwd_d2h + ip->ms_bwd_h2d + ip->ms_bwd_alloc) : 0.0) {
            if (en && ip->sync_timers) ip->sync_if_timer();
        }
        ~NodeTimerGuard() {
            if (!enabled || !bucket) return;
            if (imp_ptr->sync_timers) imp_ptr->sync_if_timer();
            const double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double sub = (imp_ptr->ms_mulmat_deq + imp_ptr->ms_mulmat_gemm + imp_ptr->ms_hooks + imp_ptr->ms_flash +
                                imp_ptr->ms_bwd_sync + imp_ptr->ms_bwd_d2h + imp_ptr->ms_bwd_h2d + imp_ptr->ms_bwd_alloc) - sub_start;
            const double self_ms = tot - sub;
            if (self_ms > 0.0) *bucket += self_ms;
        }
    };

    AmpPolishFloatArena elem_arena;
    std::vector<float> W_tmp, G_in_tmp, h_hook_a, h_hook_b;
    for (int idx = start_idx; idx >= min_stop_idx; --idx) {
        drop_recorded = false;
        const auto & nd = imp.nodes[(size_t) idx];
        NodeTimerGuard _node_timer(imp.prof_this_seq, bwd_timer_bucket(nd.op), &imp);

        // Side-effect KV-cache write ops: gradients accumulate on destination buffer (src[2] for SET_ROWS,
        // src[1] or src[1]->view_src for CPY), NOT on nd.ptr! Handle before skipping empty grads[nd.ptr].
        if (nd.op == GGML_OP_SET_ROWS && nd.src[0] && nd.src[1] && nd.src[2]) {
            if (!nd.aux_i64.empty() && (size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
            const ggml_tensor * b_src = nd.src[0];
            const ggml_tensor * a_dst = nd.src[2];
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
            if (gpu_ready && amp::tape_misc::op_enabled(amp::tape_misc::OP_SET_ROWS) &&
                !ggml_is_quantized(a_dst->type) && nd.src[1]->ne[1] > 0 && nd.src[1]->ne[2] > 0 &&
                (int64_t) nd.aux_i64.size() == ggml_nelements(nd.src[1])) {
                // Move direct grad from nd.ptr -> a_dst on GPU first if present.
                auto dp_it = gpu_grads.find(nd.ptr);
                if (dp_it != gpu_grads.end() && dp_it->second.first) {
                    float * d_dp = dp_it->second.first;
                    const int64_t d_nel = dp_it->second.second;
                    gpu_grads.erase(dp_it);
                    accum_gpu_move_or_add(a_dst, a_dst->ne, d_dp, d_nel);
                }
                const bool any_gpu_dst = gpu_grads.count(a_dst) || (a_dst->view_src && gpu_grads.count(a_dst->view_src));
                const bool any_cpu_dst = grads.count(a_dst) || (a_dst->view_src && grads.count(a_dst->view_src));
                if (!any_gpu_dst && !any_cpu_dst && !grads.count(nd.ptr)) {
                    continue;
                }
                if (any_gpu_dst && !any_cpu_dst && !grads.count(nd.ptr)) {
                    const int64_t row_w = b_src->ne[0], n_rows = b_src->ne[1];
                    const int64_t ne2 = b_src->ne[2], ne3 = b_src->ne[3];
                    const int64_t c1 = nd.src[1]->ne[1], c2 = nd.src[1]->ne[2];
                    const int64_t b_nel = ggml_nelements(b_src);
                    const int64_t a_nel = ggml_nelements(a_dst);
                    const int64_t idx_nel = (int64_t) nd.aux_i64.size();
                    std::vector<int64_t> dup_scratch;
                    if (!amp::tape_misc::set_rows_has_duplicates(nd.aux_i64.data(), idx_nel, n_rows, c1, c2, ne2, ne3, a_dst->ne[1], dup_scratch)) {
                        int64_t * d_idx = static_cast<int64_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, (size_t) idx_nel * sizeof(int64_t)));
                        float * d_gb = nullptr;
                        bool alr_gb = false;
                        float * d_a = nullptr;
                        float * d_vs = nullptr;
                        bool ok_prep = (d_idx != nullptr) &&
                            amp_polish_gpu_copy_h2d_bytes(nd.aux_i64.data(), d_idx, (size_t) idx_nel * sizeof(int64_t)) &&
                            ensure_dst_on_gpu(b_src, b_nel, /*zero_if_fresh=*/false, d_gb, &alr_gb);
                        if (ok_prep) {
                            auto ait = gpu_grads.find(a_dst);
                            if (ait != gpu_grads.end() && ait->second.second == a_nel) d_a = ait->second.first;
                            amp::tape_misc::SetRowsViewDesc vdesc{};
                            const amp::tape_misc::SetRowsViewDesc * vptr = nullptr;
                            if (a_dst->view_src) {
                                auto vit = gpu_grads.find(a_dst->view_src);
                                if (vit != gpu_grads.end() && vit->second.first && vit->second.second > 0) {
                                    const size_t elem = ggml_element_size(a_dst);
                                    if (elem > 0 && (a_dst->view_offs % elem) == 0 &&
                                        (a_dst->nb[1] % elem) == 0 && (a_dst->nb[2] % elem) == 0 && (a_dst->nb[3] % elem) == 0) {
                                        d_vs = vit->second.first;
                                        vdesc.d_g_view_src = d_vs;
                                        vdesc.view_nel     = vit->second.second;
                                        vdesc.base_off     = (int64_t) (a_dst->view_offs / elem);
                                        vdesc.nb1          = (int64_t) (a_dst->nb[1] / elem);
                                        vdesc.nb2          = (int64_t) (a_dst->nb[2] / elem);
                                        vdesc.nb3          = (int64_t) (a_dst->nb[3] / elem);
                                        vptr = &vdesc;
                                    } else {
                                        ok_prep = false;
                                    }
                                }
                            }
                            if (ok_prep) {
                                cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                const auto rst = amp::tape_misc::set_rows_bwd_f32(
                                    nd.aux_i64.data(), d_idx, idx_nel, row_w, n_rows, ne2, ne3, c1, c2, a_dst->ne[1],
                                    d_a, vptr, d_gb, /*accumulate_src=*/alr_gb, st);
                                amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_idx, (size_t) idx_nel * sizeof(int64_t));
                                if (rst == amp::tape_misc::LaunchStatus::OK) {
                                    ++imp.gpu_bwd_ops;
                                    continue;
                                }
                                if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                    if (err_out) *err_out = "amp-tape-misc SET_ROWS CUDA failure after partial write";
                                    return false;
                                }
                            } else {
                                amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_idx, (size_t) idx_nel * sizeof(int64_t));
                            }
                        } else if (d_idx) {
                            amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_idx, (size_t) idx_nel * sizeof(int64_t));
                        }
                        if (!alr_gb && d_gb) {
                            gpu_grads.erase(b_src);
                            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb, (size_t) b_nel);
                        }
                    }
                }
            }
#endif
            if (gpu_ready) {
                flush_gpu_grad_to_host(nd.ptr);
                flush_gpu_grad_to_host(nd.src[0]);
                flush_gpu_grad_to_host(nd.src[2]);
                if (nd.src[2]->view_src) flush_gpu_grad_to_host(nd.src[2]->view_src);
            }
            auto direct = grads.find(nd.ptr);
            if (direct != grads.end()) {
                auto g = std::move(direct->second);
                grads.erase(direct);
                accum_move_or_add(grads, a_dst, a_dst->ne, std::move(g), imp.n_threads);
            }
            if (!grads.count(a_dst) && (!a_dst->view_src || !grads.count(a_dst->view_src))) continue;
            const int64_t row_w = b_src->ne[0], n_rows = b_src->ne[1];
            const int64_t c1 = nd.src[1]->ne[1], c2 = nd.src[1]->ne[2];
            if (!ggml_is_quantized(a_dst->type) && c1 > 0 && c2 > 0 &&
                    (int64_t) nd.aux_i64.size() == ggml_nelements(nd.src[1])) {
                const size_t elem = ggml_element_size(a_dst);
                std::vector<float> gb((size_t) ggml_nelements(b_src), 0.0f);
                for (int64_t i3 = 0; i3 < b_src->ne[3]; ++i3) {
                    for (int64_t i2 = 0; i2 < b_src->ne[2]; ++i2) {
                        for (int64_t i1 = n_rows; i1-- > 0;) {
                            const size_t cidx = (size_t) (((i3 % c2) * c1 + (i2 % c1)) * n_rows + i1);
                            const int64_t rdst = nd.aux_i64[cidx];
                            if (rdst < 0 || rdst >= a_dst->ne[1]) continue;
                            const size_t b_pos = (size_t) (((i3 * b_src->ne[2] + i2) * n_rows + i1) * row_w);
                            // A reader can use the SET_ROWS result or alias the cache through another view.
                            auto gather = [&](const ggml_tensor * a, size_t off) {
                                const auto it = grads.find(a);
                                if (it == grads.end()) return;
                                auto & ag = it->second;
                                if (off > ag.size() || (size_t) row_w > ag.size() - off) return;
                                for (int64_t c = 0; c < row_w; ++c) {
                                    gb[b_pos + c] += ag[off + c];
                                    ag[off + c] = 0.0f;
                                }
                            };
                            gather(a_dst, (size_t) (((i3 * a_dst->ne[2] + i2) * a_dst->ne[1] + rdst) * row_w));
                            if (a_dst->view_src) {
                                gather(a_dst->view_src, (a_dst->view_offs + i3*a_dst->nb[3] + i2*a_dst->nb[2] + rdst*a_dst->nb[1]) / elem);
                            }
                        }
                    }
                }
                accum_move_or_add(grads, b_src, b_src->ne, std::move(gb), imp.n_threads);
            } else if (imp.strict_unhandled) {
                if (err_out) {
                    *err_out = "SET_ROWS missing indices or unsupported quantized cache (node='" + nd.name +
                               "' dst='" + std::string(a_dst->name) + "' dst_type=" + ggml_type_name(a_dst->type) +
                               " idx='" + std::string(nd.src[1]->name) + "' idx_type=" + ggml_type_name(nd.src[1]->type) +
                               " aux=" + std::to_string(nd.aux_i64.size()) + " ne=" + std::to_string((long long) ggml_nelements(nd.src[1])) +
                               " c1=" + std::to_string((long long) c1) + " c2=" + std::to_string((long long) c2) + ")";
                }
                return false;
            }
            continue;
        }

        if (nd.op == GGML_OP_CPY && nd.src[0] && nd.src[1]) {
            const ggml_tensor * csrc = nd.src[0];
            const ggml_tensor * cdst = nd.src[1];
            const int64_t snel = csrc->ne[0] * csrc->ne[1] * csrc->ne[2] * csrc->ne[3];
            if (gpu_ready) {
                bool handled_gpu_cpy = false;
                auto gp_it = gpu_grads.find(nd.ptr);
                if (gp_it != gpu_grads.end() && gp_it->second.second == snel && gp_it->second.first) {
                    float * d_gp = gp_it->second.first;
                    gpu_grads.erase(gp_it);
                    accum_gpu_move_or_add(csrc, csrc->ne, d_gp, snel);
                    handled_gpu_cpy = true;
                }
                bool gd_handled = false;
                auto gd_it = gpu_grads.find(cdst);
                if (gd_it != gpu_grads.end() && gd_it->second.second == snel && gd_it->second.first) {
                    float * d_gd = gd_it->second.first;
                    gpu_grads.erase(gd_it);
                    accum_gpu_move_or_add(csrc, csrc->ne, d_gd, snel);
                    handled_gpu_cpy = true;
                    gd_handled = true;
                }
                const ggml_tensor * cbase_chk = cdst;
                size_t base_view_off_chk = 0;
                while (cbase_chk && cbase_chk->view_src && !gpu_grads.count(cbase_chk) && !grads.count(cbase_chk)) {
                    base_view_off_chk += cbase_chk->view_offs;
                    cbase_chk = cbase_chk->view_src;
                }
                const bool has_host_cbase = (cbase_chk && cbase_chk != cdst && grads.count(cbase_chk) > 0);
                if (!gd_handled && !grads.count(cdst) && !has_host_cbase) {
                    if (cbase_chk && cbase_chk != cdst && !ggml_is_quantized(cbase_chk->type)) {
                        const size_t c_elem = ggml_element_size(cbase_chk);
                        const bool non_overlap =
                            (cdst->ne[0] <= 1 || cdst->nb[0] >= c_elem) &&
                            (cdst->ne[1] <= 1 || cdst->nb[1] >= (size_t) cdst->ne[0] * cdst->nb[0]) &&
                            (cdst->ne[2] <= 1 || cdst->nb[2] >= (size_t) cdst->ne[1] * cdst->nb[1]) &&
                            (cdst->ne[3] <= 1 || cdst->nb[3] >= (size_t) cdst->ne[2] * cdst->nb[2]);
                        auto gb_it = gpu_grads.find(cbase_chk);
                        if (non_overlap && gb_it != gpu_grads.end() && gb_it->second.first && gb_it->second.second > 0 && snel > 0) {
                            float * d_gs = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) snel);
                            if (d_gs && amp_polish_gpu_cpy_gather_strided(
                                    gb_it->second.first, gb_it->second.second, cdst->ne, cdst->nb,
                                    base_view_off_chk, c_elem, d_gs, /*zero_src=*/true)) {
                                accum_gpu_move_or_add(csrc, csrc->ne, d_gs, snel);
                                handled_gpu_cpy = true;
                            } else if (d_gs) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gs, (size_t) snel);
                            }
                        }
                    }
                }
                if (handled_gpu_cpy && !grads.count(nd.ptr) && !grads.count(cdst) && !has_host_cbase) {
                    ++imp.gpu_bwd_ops;
                    continue;
                }
                // Flush any remaining host/gpu grads for CPY participants before CPU fallback.
                flush_gpu_grad_to_host(nd.ptr);
                flush_gpu_grad_to_host(cdst);
                flush_gpu_grad_to_host(csrc);
                const ggml_tensor * cb = cdst;
                while (cb && cb->view_src) { cb = cb->view_src; flush_gpu_grad_to_host(cb); }
            }
            // Check direct grad on nd.ptr or cdst first. accum_broadcast may insert into `grads` (rehash), so the
            // source gradient is moved out and erased before accumulating; no iterator is held across the call.
            auto git_p = grads.find(nd.ptr);
            if (git_p != grads.end() && (int64_t) git_p->second.size() == snel) {
                const std::vector<float> gp = std::move(git_p->second);
                grads.erase(git_p);
                accum_broadcast(grads, csrc, csrc->ne, gp.data(), csrc->ne, 1.0f);
            }
            auto git_d = grads.find(cdst);
            if (git_d != grads.end() && (int64_t) git_d->second.size() == snel) {
                const std::vector<float> gd = std::move(git_d->second);
                grads.erase(git_d);
                accum_broadcast(grads, csrc, csrc->ne, gd.data(), csrc->ne, 1.0f);
            } else {
                const ggml_tensor * cbase = cdst;
                size_t base_view_off = 0;
                while (cbase && cbase->view_src && grads.find(cbase) == grads.end()) {
                    base_view_off += cbase->view_offs;
                    cbase = cbase->view_src;
                }
                if (cbase && cbase != cdst && !ggml_is_quantized(cbase->type)) {
                    auto git_b = grads.find(cbase);
                    if (git_b != grads.end() && !git_b->second.empty() && snel > 0) {
                        auto & bg = git_b->second;
                        std::vector<float> gs((size_t) snel, 0.0f);
                        size_t pos = 0;
                        for (int64_t i3 = 0; i3 < cdst->ne[3]; ++i3)
                            for (int64_t i2 = 0; i2 < cdst->ne[2]; ++i2)
                                for (int64_t i1 = 0; i1 < cdst->ne[1]; ++i1)
                                    for (int64_t i0 = 0; i0 < cdst->ne[0]; ++i0) {
                                        const size_t boff = base_view_off + (size_t) i3 * cdst->nb[3] +
                                                            (size_t) i2 * cdst->nb[2] + (size_t) i1 * cdst->nb[1] +
                                                            (size_t) i0 * cdst->nb[0];
                                        const size_t fi = boff / ggml_element_size(cbase);
                                        if (pos < gs.size() && fi < bg.size()) {
                                            gs[pos] = bg[fi];
                                            bg[fi]  = 0.0f;
                                        }
                                        ++pos;
                                    }
                        accum_broadcast(grads, csrc, csrc->ne, gs.data(), csrc->ne, 1.0f);
                    }
                }
            }
            continue;
        }

        // ---------- GPU-Resident Zero-Copy Backward Fast Path ----------
        const int64_t nel = nd.ne[0] * nd.ne[1] * nd.ne[2] * nd.ne[3];
        if (gpu_ready) {
            auto ggit = gpu_grads.find(nd.ptr);
            float * d_go = nullptr;
            int64_t d_go_nel = 0;
            bool had_gpu_go = false;
            if (ggit != gpu_grads.end()) {
                d_go = ggit->second.first;
                d_go_nel = ggit->second.second;
                gpu_grads.erase(ggit);
                had_gpu_go = (d_go != nullptr && d_go_nel > 0);
            }
            // If a host grad somehow exists on nd.ptr too, upgrade or merge cleanly.
            auto hgit = grads.find(nd.ptr);
            if (!had_gpu_go && hgit == grads.end()) {
                continue;
            }
            if (had_gpu_go && hgit != grads.end() && (int64_t) hgit->second.size() == d_go_nel) {
                float * d_h = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) d_go_nel);
                if (d_h && amp_polish_gpu_copy_h2d(hgit->second.data(), d_h, d_go_nel)) {
                    ++imp.gpu_h2d_syncs;
                    amp_polish_gpu_add_scale_acc(d_go, d_h, 1.0f, d_go_nel);
                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_h, (size_t) d_go_nel);
                    grads.erase(hgit);
                } else {
                    if (d_h) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_h, (size_t) d_go_nel);
                    std::vector<float> hv((size_t) d_go_nel);
                    if (amp_polish_gpu_copy_d2h(d_go, hv.data(), d_go_nel)) {
                        ++imp.gpu_d2h_syncs;
                        for (int64_t i = 0; i < d_go_nel; ++i) hgit->second[(size_t) i] += hv[(size_t) i];
                    }
                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_go, (size_t) d_go_nel);
                    d_go = nullptr;
                    had_gpu_go = false;
                }
            }
            if (!had_gpu_go && hgit != grads.end() && !hgit->second.empty() && (int64_t) hgit->second.size() == nel) {
                float * d_up = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                if (d_up && amp_polish_gpu_copy_h2d(hgit->second.data(), d_up, nel)) {
                    ++imp.gpu_h2d_syncs;
                    d_go = d_up;
                    d_go_nel = nel;
                    had_gpu_go = true;
                    grads.erase(hgit);
                } else if (d_up) {
                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_up, (size_t) nel);
                }
            }

            if (had_gpu_go && d_go_nel == nel) {
                bool gpu_handled = false;
                bool d_go_consumed = false;
                switch (nd.op) {
                    case GGML_OP_ADD: {
                        if (nd.src[0]) {
                            auto is_bias_src = [&](const ggml_tensor * src, const ggml_tensor * & w_out) -> bool {
                                if (!hooks.on_bias || !src) return false;
                                const ggml_tensor * w = unwrap_weight_tensor(src);
                                const bool is_1d = w && imp.is_model_weight(w) &&
                                    w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                                    src->ne[0] == w->ne[0] && src->ne[1] == 1 && src->ne[2] == 1 && src->ne[3] == 1 &&
                                    (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16);
                                if (is_1d) { w_out = w; return true; }
                                return false;
                            };
                            const ggml_tensor * wb0 = nullptr, * wb1 = nullptr;
                            const bool b0 = is_bias_src(nd.src[0], wb0);
                            const bool b1 = is_bias_src(nd.src[1], wb1);
                            float * d_dst0 = nullptr, * d_dst1 = nullptr;
                            float * d_gb0 = nullptr, * d_gb1 = nullptr;
                            bool alr0 = false, alr1 = false;
                            bool prep_ok = true;
                            if (b0) {
                                d_gb0 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wb0->ne[0]);
                                prep_ok = (d_gb0 != nullptr);
                            } else {
                                const int64_t n0 = ggml_nelements(nd.src[0]);
                                prep_ok = ensure_dst_on_gpu(nd.src[0], n0, false, d_dst0, &alr0);
                            }
                            if (prep_ok && nd.src[1]) {
                                if (b1) {
                                    d_gb1 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wb1->ne[0]);
                                    prep_ok = (d_gb1 != nullptr);
                                } else if (!b0 && nd.src[1] == nd.src[0]) {
                                    d_dst1 = d_dst0;
                                    alr1 = true;
                                } else {
                                    const int64_t n1 = ggml_nelements(nd.src[1]);
                                    prep_ok = ensure_dst_on_gpu(nd.src[1], n1, false, d_dst1, &alr1);
                                }
                            }
                            if (prep_ok) {
                                bool ok_k = true;
                                if (b0) ok_k = ok_k && amp_polish_gpu_add_broadcast_acc(d_gb0, wb0->ne, d_go, nd.ne, +1.0f, true);
                                else    ok_k = ok_k && amp_polish_gpu_add_broadcast_acc(d_dst0, nd.src[0]->ne, d_go, nd.ne, +1.0f, !alr0);
                                if (nd.src[1]) {
                                    if (b1) ok_k = ok_k && amp_polish_gpu_add_broadcast_acc(d_gb1, wb1->ne, d_go, nd.ne, +1.0f, true);
                                    else    ok_k = ok_k && amp_polish_gpu_add_broadcast_acc(d_dst1, nd.src[1]->ne, d_go, nd.ne, +1.0f, !alr1);
                                }
                                if (ok_k) {
                                    if (b0) {
                                        h_hook_a.resize((size_t) wb0->ne[0]);
                                        if (amp_polish_gpu_copy_d2h(d_gb0, h_hook_a.data(), wb0->ne[0])) {
                                            ++imp.gpu_d2h_syncs;
                                            imp.any_hook_fired_this_seq = true;
                                            hooks.on_bias(GraphInspector::canonical_tensor_name(wb0->name), wb0, h_hook_a.data(), wb0->ne[0]);
                                        }
                                    }
                                    if (b1) {
                                        h_hook_a.resize((size_t) wb1->ne[0]);
                                        if (amp_polish_gpu_copy_d2h(d_gb1, h_hook_a.data(), wb1->ne[0])) {
                                            ++imp.gpu_d2h_syncs;
                                            imp.any_hook_fired_this_seq = true;
                                            hooks.on_bias(GraphInspector::canonical_tensor_name(wb1->name), wb1, h_hook_a.data(), wb1->ne[0]);
                                        }
                                    }
                                    gpu_handled = true;
                                }
                            } else {
                                // Clean up any freshly-allocated uninitialized slot before CPU fallthrough.
                                if (!b0 && !alr0 && d_dst0) { gpu_grads.erase(nd.src[0]); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_dst0, (size_t) ggml_nelements(nd.src[0])); }
                                if (nd.src[1] && !b1 && nd.src[1] != nd.src[0] && !alr1 && d_dst1) { gpu_grads.erase(nd.src[1]); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_dst1, (size_t) ggml_nelements(nd.src[1])); }
                            }
                            if (d_gb0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb0, (size_t) wb0->ne[0]);
                            if (d_gb1) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb1, (size_t) wb1->ne[0]);
                        }
                        break;
                    }
                    case GGML_OP_SUB: {
                        if (nd.src[0]) {
                            float * d_dst0 = nullptr, * d_dst1 = nullptr;
                            bool alr0 = false, alr1 = false;
                            bool prep_ok = ensure_dst_on_gpu(nd.src[0], ggml_nelements(nd.src[0]), false, d_dst0, &alr0);
                            if (prep_ok && nd.src[1]) {
                                if (nd.src[1] == nd.src[0]) { d_dst1 = d_dst0; alr1 = true; }
                                else prep_ok = ensure_dst_on_gpu(nd.src[1], ggml_nelements(nd.src[1]), false, d_dst1, &alr1);
                            }
                            if (prep_ok) {
                                bool ok_sub = amp_polish_gpu_add_broadcast_acc(d_dst0, nd.src[0]->ne, d_go, nd.ne, +1.0f, !alr0);
                                if (ok_sub && nd.src[1]) ok_sub = amp_polish_gpu_add_broadcast_acc(d_dst1, nd.src[1]->ne, d_go, nd.ne, -1.0f, !alr1);
                                gpu_handled = ok_sub;
                            } else {
                                if (!alr0 && d_dst0) { gpu_grads.erase(nd.src[0]); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_dst0, (size_t) ggml_nelements(nd.src[0])); }
                                if (nd.src[1] && nd.src[1] != nd.src[0] && !alr1 && d_dst1) { gpu_grads.erase(nd.src[1]); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_dst1, (size_t) ggml_nelements(nd.src[1])); }
                            }
                        }
                        break;
                    }
                    case GGML_OP_SCALE: {
                        float s = 1.0f;
                        std::memcpy(&s, &nd.op_params[0], sizeof(float));
                        if (nd.src[0]) {
                            if (s == 1.0f && ggml_nelements(nd.src[0]) == nel) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_go, nel);
                                d_go_consumed = true;
                                gpu_handled = true;
                            } else {
                                gpu_handled = accum_gpu_broadcast(nd.src[0], nd.src[0]->ne, d_go, nd.ne, s);
                            }
                        }
                        break;
                    }
                    case GGML_OP_RESHAPE:
                    case GGML_OP_CONT:
                    case GGML_OP_DUP: {
                        if (nd.src[0] && ggml_nelements(nd.src[0]) == nel) {
                            accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_go, nel);
                            d_go_consumed = true;
                            gpu_handled = true;
                        }
                        break;
                    }
                    case GGML_OP_REPEAT: {
                        if (nd.src[0]) {
                            gpu_handled = accum_gpu_broadcast(nd.src[0], nd.src[0]->ne, d_go, nd.ne, 1.0f);
                        }
                        break;
                    }
                    case GGML_OP_TOP_K_MASK:
                    case GGML_OP_FILL: {
                        gpu_handled = true;
                        break;
                    }
                    case GGML_OP_VIEW: {
                        const ggml_tensor * base = nd.view_src ? nd.view_src : nd.src[0];
                        size_t tot_view_offs = nd.view_src ? nd.view_offs : 0;
                        while (base && base->view_src && !imp.ptr_to_idx.count(base)) {
                            tot_view_offs += base->view_offs;
                            base = base->view_src;
                        }
                        if (base) {
                            const int64_t bnel = base->ne[0] * base->ne[1] * base->ne[2] * base->ne[3];
                            if (imp.is_model_weight(base) && base->op == GGML_OP_NONE &&
                                (base->type != GGML_TYPE_F32 || bnel > 16777216LL)) {
                                gpu_handled = true;
                                break;
                            }
                            const size_t elem = ggml_element_size(base);
                            const bool contiguous = (!ggml_is_quantized(base->type) && nd.nb[0] == elem &&
                                nd.nb[1] == (size_t) nd.ne[0] * nd.nb[0] &&
                                nd.nb[2] == (size_t) nd.ne[1] * nd.nb[1] &&
                                nd.nb[3] == (size_t) nd.ne[2] * nd.nb[2]);
                            if (bnel == nel && tot_view_offs == 0 && contiguous) {
                                accum_gpu_move_or_add(base, base->ne, d_go, nel);
                                d_go_consumed = true;
                                gpu_handled = true;
                            } else if (!ggml_is_quantized(base->type) && (tot_view_offs % elem) == 0 && bnel > 0) {
                                float * d_bg = nullptr;
                                if (ensure_dst_on_gpu(base, bnel, /*zero_if_fresh=*/true, d_bg) &&
                                    amp_polish_gpu_view_scatter_acc(d_go, nd.ne, nd.nb, tot_view_offs, elem, d_bg, bnel)) {
                                    gpu_handled = true;
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_MUL: {
                        if (nd.src[0] && nd.src[1]) {
                            int64_t n0[4] = {}, n1[4] = {};
                            const float * d_v0 = imp.get_gpu_val(nd.src[0], n0);
                            const float * d_v1 = imp.get_gpu_val(nd.src[1], n1);
                            const int64_t s0 = nd.ne[0], s1 = nd.ne[1], s2 = nd.ne[2], s3 = nd.ne[3];
                            const int64_t n_rows = (s0 > 0) ? (nel / s0) : 0;
                            const bool s0_eq = (n0[0] == s0 && n0[1] == s1 && n0[2] == s2 && n0[3] == s3);
                            const bool s1_eq = (n1[0] == s0 && n1[1] == s1 && n1[2] == s2 && n1[3] == s3);
                            const bool s0_1d = (n0[0] == s0 && n0[1] == 1 && n0[2] == 1 && n0[3] == 1);
                            const bool s1_1d = (n1[0] == s0 && n1[1] == 1 && n1[2] == 1 && n1[3] == 1);
                            if (d_v0 && d_v1 && s0_eq && s1_1d) {
                                const ggml_tensor * w1 = unwrap_weight_tensor(nd.src[1]);
                                const bool is_norm_w1 = ((hooks.on_norm_weight || hooks.on_norm_rows) && w1 && imp.is_model_weight(w1) && ggml_is_vector(w1) && w1->ne[0] == s0);
                                const std::string w1_nm = is_norm_w1 ? GraphInspector::canonical_tensor_name(w1->name) : std::string();
                                const bool use_norm_rows = is_norm_w1 && hooks.on_norm_rows && (w1_nm.find("norm") != std::string::npos);
                                float * d_g0 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_gw = use_norm_rows ? nullptr : amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s0);
                                if (d_g0 && (d_gw || use_norm_rows) &&
                                    amp_polish_gpu_mul_1d_bwd(d_v0, d_v1, d_go, n_rows, s0, d_g0, d_gw)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_g0, nel);
                                    if (is_norm_w1) {
                                        if (use_norm_rows) {
                                            const int64_t nr_tok = (imp.n_tok_cur > 0 && n_rows % imp.n_tok_cur == 0) ? (int64_t) imp.n_tok_cur : n_rows;
                                            const int64_t nr_hd  = n_rows / nr_tok;
                                            bool gpu_nr_ok = false;
                                            if (hooks.on_norm_rows_gpu) {
                                                imp.any_hook_fired_this_seq = true;
                                                gpu_nr_ok = hooks.on_norm_rows_gpu(w1_nm, w1, d_v0, d_go, nr_tok, nr_hd, s0);
                                                if (gpu_nr_ok) ++imp.gpu_d2h_syncs;
                                            }
                                            if (!gpu_nr_ok) {
                                                h_hook_a.resize((size_t) nel);
                                                h_hook_b.resize((size_t) nel);
                                                if (amp_polish_gpu_copy_d2h(d_v0, h_hook_a.data(), nel) &&
                                                    amp_polish_gpu_copy_d2h(d_go, h_hook_b.data(), nel)) {
                                                    imp.gpu_d2h_syncs += 2;
                                                    imp.any_hook_fired_this_seq = true;
                                                    hooks.on_norm_rows(w1_nm, w1, h_hook_a.data(), h_hook_b.data(), n_rows, s0);
                                                }
                                            }
                                        } else if (hooks.on_norm_weight && d_gw) {
                                            h_hook_a.resize((size_t) s0);
                                            if (amp_polish_gpu_copy_d2h(d_gw, h_hook_a.data(), s0)) {
                                                ++imp.gpu_d2h_syncs;
                                                imp.any_hook_fired_this_seq = true;
                                                hooks.on_norm_weight(w1_nm, w1, h_hook_a.data(), w1->ne[0]);
                                            }
                                        }
                                        if (d_gw) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gw, (size_t) s0);
                                    } else {
                                        accum_gpu_move_or_add(nd.src[1], nd.src[1]->ne, d_gw, s0);
                                    }
                                    gpu_handled = true;
                                } else {
                                    if (d_g0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0, (size_t) nel);
                                    if (d_gw) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gw, (size_t) s0);
                                }
                            } else if (d_v0 && d_v1 && s0_eq && s1_eq) {
                                float * d_g0 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_g1 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                if (d_g0 && d_g1 && amp_polish_gpu_mul_eq_bwd(d_v0, d_v1, d_go, nel, d_g0, d_g1)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_g0, nel);
                                    accum_gpu_move_or_add(nd.src[1], nd.src[1]->ne, d_g1, nel);
                                    gpu_handled = true;
                                } else {
                                    if (d_g0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0, (size_t) nel);
                                    if (d_g1) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1, (size_t) nel);
                                }
                            } else if (d_v0 && d_v1 && s1_eq && s0_1d && !hooks.on_norm_rows && !hooks.on_norm_weight) {
                                float * d_g1 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_g0 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s0);
                                if (d_g1 && d_g0 && amp_polish_gpu_mul_1d_bwd(d_v1, d_v0, d_go, n_rows, s0, d_g1, d_g0)) {
                                    accum_gpu_move_or_add(nd.src[1], nd.src[1]->ne, d_g1, nel);
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_g0, s0);
                                    gpu_handled = true;
                                } else {
                                    if (d_g1) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1, (size_t) nel);
                                    if (d_g0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0, (size_t) s0);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_RMS_NORM: {
                        int64_t xn[4] = {};
                        const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                        if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                            float eps = 1e-6f;
                            std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                            const int64_t K = nd.ne[0];
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_rms_norm_bwd(d_x, d_go, nel / K, K, eps, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_NORM: {
                        if (imp.m5_ops || imp.polish_mode) {
                            int64_t xn[4] = {};
                            const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                            if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                                float eps = 1e-5f;
                                std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                                const int64_t K = nd.ne[0];
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                if (d_gx && amp_polish_gpu_norm_bwd(d_x, d_go, nel / K, K, eps, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_L2_NORM: {
                        int64_t xn[4] = {};
                        const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                        if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                            float eps = 1e-6f;
                            std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                            const int64_t K = nd.ne[0];
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_l2_norm_bwd(d_x, d_go, nel / K, K, eps, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_UNARY: {
                        const auto uop = (ggml_unary_op) nd.op_params[0];
                        if (uop == GGML_UNARY_OP_NEG && nd.src[0]) {
                            gpu_handled = accum_gpu_broadcast(nd.src[0], nd.src[0]->ne, d_go, nd.ne, -1.0f);
                            break;
                        }
                        if (uop == GGML_UNARY_OP_SGN || uop == GGML_UNARY_OP_STEP ||
                            uop == GGML_UNARY_OP_FLOOR || uop == GGML_UNARY_OP_CEIL ||
                            uop == GGML_UNARY_OP_ROUND || uop == GGML_UNARY_OP_TRUNC) {
                            gpu_handled = (nd.src[0] != nullptr);
                            break;
                        }
                        int pop = -1;
                        if      (uop == GGML_UNARY_OP_SILU)        pop = AMP_POLISH_UNARY_SILU;
                        else if (uop == GGML_UNARY_OP_RELU)        pop = AMP_POLISH_UNARY_RELU;
                        else if (uop == GGML_UNARY_OP_SIGMOID)     pop = AMP_POLISH_UNARY_SIGMOID;
                        else if (uop == GGML_UNARY_OP_TANH)        pop = AMP_POLISH_UNARY_TANH;
                        else if (uop == GGML_UNARY_OP_GELU)        pop = AMP_POLISH_UNARY_GELU;
                        else if (uop == GGML_UNARY_OP_GELU_QUICK)  pop = AMP_POLISH_UNARY_GELU_QUICK;
                        else if (uop == GGML_UNARY_OP_SOFTPLUS)    pop = AMP_POLISH_UNARY_SOFTPLUS;
                        else if (uop == GGML_UNARY_OP_GELU_ERF)    pop = AMP_POLISH_UNARY_GELU_ERF;
                        else if (uop == GGML_UNARY_OP_ELU)         pop = AMP_POLISH_UNARY_ELU;
                        else if (uop == GGML_UNARY_OP_ABS)         pop = AMP_POLISH_UNARY_ABS;
                        else if (uop == GGML_UNARY_OP_EXP)         pop = AMP_POLISH_UNARY_EXP;
                        else if (uop == GGML_UNARY_OP_EXPM1)       pop = AMP_POLISH_UNARY_EXPM1;
                        else if (uop == GGML_UNARY_OP_HARDSIGMOID) pop = AMP_POLISH_UNARY_HARDSIGMOID;
                        else if (uop == GGML_UNARY_OP_HARDSWISH)   pop = AMP_POLISH_UNARY_HARDSWISH;
                        if (pop >= 0 && nd.src[0]) {
                            int64_t xn[4] = {};
                            const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                            if (d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                if (d_gx && amp_polish_gpu_unary_bwd(pop, d_x, d_go, nel, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_CLAMP: {
                        int64_t xn[4] = {};
                        const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                        if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                            float cmin = 0.0f, cmax = 0.0f;
                            std::memcpy(&cmin, &nd.op_params[0], sizeof(float));
                            std::memcpy(&cmax, &nd.op_params[1], sizeof(float));
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_clamp_bwd(d_x, d_go, nel, cmin, cmax, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_SQR: {
                        int64_t xn[4] = {};
                        const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                        if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_sqr_bwd(d_x, d_go, nel, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        } else if (nd.src[0]) {
                            auto rit = imp.ptr_to_idx.find(nd.src[0]);
                            if (rit != imp.ptr_to_idx.end()) {
                                const auto & rnd = imp.nodes[rit->second];
                                if (rnd.op == GGML_OP_UNARY && rnd.op_params[0] == (int32_t) GGML_UNARY_OP_RELU) {
                                    int64_t pn[4] = {};
                                    const float * d_p = imp.get_gpu_val(rnd.src[0], pn);
                                    if (d_p && (pn[0] * pn[1] * pn[2] * pn[3]) == nel) {
                                        float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                        if (d_gx && amp_polish_gpu_relu2_bwd(d_p, d_go, nel, d_gx)) {
                                            accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                            gpu_handled = true;
                                        } else if (d_gx) {
                                            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_SQRT: {
                        int64_t xn[4] = {};
                        const float * d_x = imp.get_gpu_val(nd.src[0], xn);
                        if (nd.src[0] && d_x && (xn[0] * xn[1] * xn[2] * xn[3]) == nel) {
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_sqrt_bwd(d_x, d_go, nel, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_SUM_ROWS:
                    case GGML_OP_MEAN: {
                        if (nd.src[0] && nd.ne[0] == 1 &&
                            nd.ne[1] == nd.src[0]->ne[1] && nd.ne[2] == nd.src[0]->ne[2] && nd.ne[3] == nd.src[0]->ne[3]) {
                            const int64_t K = nd.src[0]->ne[0];
                            if (K > 0 && nel > 0) {
                                const float factor = (nd.op == GGML_OP_MEAN) ? (1.0f / (float) K) : 1.0f;
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (nel * K));
                                if (d_gx && amp_polish_gpu_sum_mean_rows_bwd(d_go, nel, K, factor, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel * K);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) (nel * K));
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_GLU: {
                        const auto gop = (ggml_glu_op) nd.op_params[0];
                        const bool swapped = (nd.op_params[1] != 0);
                        float glu_alpha = 1.702f, glu_limit = 0.0f;
                        std::memcpy(&glu_alpha, &nd.op_params[2], sizeof(float));
                        std::memcpy(&glu_limit, &nd.op_params[3], sizeof(float));
                        if (nd.src[0] && nd.src[1]) {
                            const ggml_tensor * g_t = swapped ? nd.src[1] : nd.src[0];
                            const ggml_tensor * u_t = swapped ? nd.src[0] : nd.src[1];
                            int64_t gn[4] = {}, un[4] = {};
                            const float * d_gv = imp.get_gpu_val(g_t, gn);
                            const float * d_uv = imp.get_gpu_val(u_t, un);
                            if (d_gv && d_uv && (gn[0]*gn[1]*gn[2]*gn[3]) == nel && (un[0]*un[1]*un[2]*un[3]) == nel) {
                                float * d_gg = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_gu = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                if (d_gg && d_gu && amp_polish_gpu_glu_bwd((int) gop, d_gv, d_uv, d_go, nel, glu_alpha, glu_limit, d_gg, d_gu)) {
                                    accum_gpu_move_or_add(g_t, g_t->ne, d_gg, nel);
                                    accum_gpu_move_or_add(u_t, u_t->ne, d_gu, nel);
                                    gpu_handled = true;
                                } else {
                                    if (d_gg) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gg, (size_t) nel);
                                    if (d_gu) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gu, (size_t) nel);
                                }
                            }
                        } else if (nd.src[0] && !nd.src[1]) {
                            int64_t xn[4] = {};
                            const float * d_xv = imp.get_gpu_val(nd.src[0], xn);
                            const int64_t H = nd.ne[0];
                            if (d_xv && H > 0 && xn[0] == 2 * H && (xn[0]*xn[1]*xn[2]*xn[3]) == 2 * nel) {
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (2 * nel));
                                if (d_gx && amp_polish_gpu_glu_packed_bwd((int) gop, swapped, d_xv, d_go, nel / H, H, glu_alpha, glu_limit, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, 2 * nel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) (2 * nel));
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_SOFT_MAX: {
                        if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                        int64_t yn[4] = {};
                        const float * d_y = imp.get_gpu_val(nd.ptr, yn);
                        float scale = 1.0f;
                        std::memcpy(&scale, &nd.op_params[0], sizeof(float));
                        if (nd.src[0] && d_y && std::isfinite(scale) && (yn[0]*yn[1]*yn[2]*yn[3]) == nel) {
                            const int64_t K = nd.ne[0];
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                            if (d_gx && amp_polish_gpu_softmax_bwd(d_y, d_go, nel / K, K, scale, d_gx)) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                gpu_handled = true;
                            } else if (d_gx) {
                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_ROPE: {
                        if (nd.src[0]) {
                            const int64_t ne0 = nd.ne[0], ne1 = nd.ne[1], ne2 = nd.ne[2], ne3 = nd.ne[3];
                            const int n_dims = nd.op_params[1], mode = nd.op_params[2], n_ctx_orig = nd.op_params[4];
                            float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f;
                            float beta_fast = 32.0f, beta_slow = 1.0f;
                            std::memcpy(&freq_base,   &nd.op_params[5],  sizeof(float));
                            std::memcpy(&freq_scale,  &nd.op_params[6],  sizeof(float));
                            std::memcpy(&ext_factor,  &nd.op_params[7],  sizeof(float));
                            std::memcpy(&attn_factor, &nd.op_params[8],  sizeof(float));
                            std::memcpy(&beta_fast,   &nd.op_params[9],  sizeof(float));
                            std::memcpy(&beta_slow,   &nd.op_params[10], sizeof(float));
                            const int offset = nd.op_params[15];
                            const int eff_dims = (mode == GGML_ROPE_TYPE_VISION) ? (int) ne0 : n_dims;
                            if (eff_dims == 0 && ggml_nelements(nd.src[0]) == nel) {
                                accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_go, nel);
                                d_go_consumed = true;
                                gpu_handled = true;
                            } else if (offset >= 0 && eff_dims > 0 && (eff_dims & 1) == 0 && offset + (int64_t) eff_dims <= ne0 &&
                                       !nd.aux_i32.empty() && (int64_t) nd.aux_i32.size() >= ne2) {
                                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                                float corr_dims[2] = { 0.0f, 0.0f };
                                if (ext_factor != 0.0f) {
                                    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(nd.ptr), corr_dims);
                                }
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                if (d_gx && amp_polish_gpu_rope_bwd(
                                        d_go, nd.aux_i32.data(), (int64_t) nd.aux_i32.size(),
                                        nd.aux_f32.empty() ? nullptr : nd.aux_f32.data(), (int64_t) nd.aux_f32.size(),
                                        ne0, ne1, ne2, ne3, n_dims, mode, eff_dims, offset,
                                        freq_base, freq_scale, ext_factor, attn_factor, corr_dims[0], corr_dims[1],
                                        nd.op_params[11], nd.op_params[12], nd.op_params[13], nd.op_params[14], d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gx, nel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) nel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_PERMUTE: {
                        if (nd.src[0]) {
                            const int64_t * sne = nd.src[0]->ne;
                            const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                            if (snel == nel) {
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) snel);
                                if (d_gx && amp_polish_gpu_permute_bwd(d_go, sne, nd.ne,
                                        nd.op_params[0], nd.op_params[1], nd.op_params[2], nd.op_params[3], d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], sne, d_gx, snel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) snel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_TRANSPOSE: {
                        if (nd.src[0]) {
                            const int64_t * sne = nd.src[0]->ne;
                            const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                            if (snel == nel) {
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) snel);
                                if (d_gx && amp_polish_gpu_transpose_bwd(d_go, sne, nd.ne, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], sne, d_gx, snel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) snel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_CONCAT: {
                        const int dim = nd.op_params[0];
                        if (nd.src[0] && nd.src[1] && dim >= 0 && dim < 4) {
                            const int64_t * ane = nd.src[0]->ne, * bne = nd.src[1]->ne;
                            const int64_t anel = ane[0]*ane[1]*ane[2]*ane[3];
                            const int64_t bnel = bne[0]*bne[1]*bne[2]*bne[3];
                            if (anel + bnel == nel) {
                                float * d_ga = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) anel);
                                float * d_gb = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) bnel);
                                if (d_ga && d_gb && amp_polish_gpu_concat_bwd(d_go, nd.ne, ane, bne, dim, d_ga, d_gb)) {
                                    accum_gpu_move_or_add(nd.src[0], ane, d_ga, anel);
                                    accum_gpu_move_or_add(nd.src[1], bne, d_gb, bnel);
                                    gpu_handled = true;
                                } else {
                                    if (d_ga) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_ga, (size_t) anel);
                                    if (d_gb) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb, (size_t) bnel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_PAD: {
                        if (nd.src[0]) {
                            const int64_t * sne = nd.src[0]->ne;
                            const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                            const int64_t lp[4] = { nd.op_params[0], nd.op_params[2],
                                                    nd.op_params[4], nd.op_params[6] };
                            const bool lp_ok = (nd.op_params[8] == 0) &&
                                               lp[0] >= 0 && lp[1] >= 0 && lp[2] >= 0 && lp[3] >= 0 &&
                                               lp[0] + sne[0] <= nd.ne[0] && lp[1] + sne[1] <= nd.ne[1] &&
                                               lp[2] + sne[2] <= nd.ne[2] && lp[3] + sne[3] <= nd.ne[3];
                            if (snel > 0 && lp_ok) {
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) snel);
                                if (d_gx && amp_polish_gpu_pad_bwd(d_go, nd.ne, sne, lp, d_gx)) {
                                    accum_gpu_move_or_add(nd.src[0], sne, d_gx, snel);
                                    gpu_handled = true;
                                } else if (d_gx) {
                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) snel);
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_GET_ROWS: {
                        const ggml_tensor * src0 = nd.src[0];
                        const ggml_tensor * ids  = nd.src[1];
                        if (src0 && ids) {
                            if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                            if (src0->op == GGML_OP_NONE && imp.is_model_weight(src0)) {
                                gpu_handled = true;
                                break;
                            }
                            auto iit = imp.ptr_to_idx.find(ids);
                            std::vector<int32_t> fallback_ids;
                            const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                                : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                                   ? &imp.nodes[iit->second].val_i32 : nullptr);
                            if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) id_ptr = &fallback_ids;
                            const int64_t nc = src0->ne[0], ne01 = src0->ne[1];
                            const int64_t ne10 = ids->ne[0], ne11 = ids->ne[1], ne12 = ids->ne[2];
                            const int64_t nr = ne10 * ne11 * ne12;
                            if (id_ptr && (int64_t) id_ptr->size() >= nr && nd.ne[0] == nc && nc > 0 && ne01 > 0 &&
                                src0->ne[2] >= ne11 && src0->ne[3] >= ne12 &&
                                nd.ne[1] == ne10 && nd.ne[2] == ne11 && nd.ne[3] == ne12) {
                                const int64_t snel = nc * ne01 * src0->ne[2] * src0->ne[3];
                                float * d_g0 = nullptr;
                                if (ensure_dst_on_gpu(src0, snel, /*zero_if_fresh=*/true, d_g0) &&
                                    amp_polish_gpu_get_rows_bwd(d_go, id_ptr->data(), (int64_t) id_ptr->size(),
                                                                nc, ne01, src0->ne[2], ne10, ne11, ne12, d_g0)) {
                                    gpu_handled = true;
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_ADD_ID: {
                        const ggml_tensor * src0 = nd.src[0];
                        const ggml_tensor * src1 = nd.src[1];
                        const ggml_tensor * ids  = nd.src[2];
                        if (src0 && src1 && ids) {
                            if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                            auto iit = imp.ptr_to_idx.find(ids);
                            std::vector<int32_t> fallback_ids;
                            const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                                : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                                   ? &imp.nodes[iit->second].val_i32 : nullptr);
                            if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) id_ptr = &fallback_ids;
                            if (id_ptr) {
                                const int64_t ne0 = nd.ne[0], ne1 = nd.ne[1], ne2 = nd.ne[2], ne3 = nd.ne[3];
                                const int64_t ne11 = src1->ne[1], n20 = ids->ne[0], n21 = ids->ne[1];
                                const bool do_src1 = !imp.is_model_weight(src1) && src1->ne[0] == ne0 && (int64_t) id_ptr->size() >= n20 * n21;
                                const int64_t s1_nel = ne0 * ne11 * src1->ne[2] * src1->ne[3];
                                float * d_dst0 = nullptr, * d_g1 = nullptr;
                                bool alr0 = false, alr1 = false;
                                bool prep_ok = ensure_dst_on_gpu(src0, ggml_nelements(src0), false, d_dst0, &alr0);
                                if (prep_ok && do_src1) {
                                    prep_ok = ensure_dst_on_gpu(src1, s1_nel, /*zero_if_fresh=*/true, d_g1, &alr1);
                                }
                                if (prep_ok) {
                                    bool ok_aid = amp_polish_gpu_add_broadcast_acc(d_dst0, src0->ne, d_go, nd.ne, 1.0f, !alr0);
                                    if (ok_aid && do_src1) {
                                        ok_aid = amp_polish_gpu_add_id_bwd(d_go, id_ptr->data(), (int64_t) id_ptr->size(),
                                                                           ne0, ne1, ne2, ne3, ne11, n20, n21, d_g1);
                                    }
                                    gpu_handled = ok_aid;
                                } else {
                                    if (!alr0 && d_dst0) { gpu_grads.erase(src0); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_dst0, (size_t) ggml_nelements(src0)); }
                                    if (do_src1 && !alr1 && d_g1) { gpu_grads.erase(src1); amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1, (size_t) s1_nel); }
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_FLASH_ATTN_EXT: {
                        if (nd.aux_gpu_mask_fail_after_write) {
                            if (err_out) *err_out = "amp-tape-misc mask_unpack CUDA failure after partial write";
                            return false;
                        }
                        const ggml_tensor * q = nd.src[0], * k = nd.src[1], * v = nd.src[2];
                        const ggml_tensor * mask = nd.src[3];
                        const bool qsa_hint_only = (nd.src[8] != nullptr) && (mask != nullptr) &&
                                (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_I32);
                        const bool is_kqpos = mask && !nd.src[6] &&
                                ((nd.op_params[GGML_FA_KQPOS_PARAM] & GGML_FA_KQPOS_BIT) != 0 || ggml_kqpos_input_is(mask));
                        const int64_t mask_heads = (mask && !is_kqpos) ? mask->ne[2] : 1;
                        const bool input_cast = mask && mask->op == GGML_OP_CPY && mask->src[0] && mask->src[0]->op == GGML_OP_NONE;
                        const bool discrete_sel_mask = mask &&
                                (std::strncmp(mask->name, "kq_mask_qsa", 11) == 0 ||
                                 std::strncmp(mask->name, "indexer_sel", 11) == 0 ||
                                 mask->op == GGML_OP_SET_ROWS);
                        const bool mask_grad = mask && mask->op != GGML_OP_NONE && !input_cast && !discrete_sel_mask &&
                                (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_BF16);
                        if (q && k && v && mask && mask_heads == 1 && !mask_grad && !nd.src[4] && !nd.src[5] &&
                            !nd.src[6] && !nd.src[7] && (!nd.src[8] || qsa_hint_only) && !nd.src[9] &&
                            !nd.src[10] && !nd.src[11]) {
                            int64_t qn[4] = {}, kn[4] = {}, vn[4] = {};
                            const float * d_Q = imp.get_gpu_val(q, qn);
                            const float * d_K = imp.get_gpu_val(k, kn);
                            const float * d_V = imp.get_gpu_val(v, vn);
                            if (d_Q && d_K && d_V && qn[0] == kn[0] && kn[2] == vn[2] && qn[2] > 0 && kn[2] > 0 && (qn[2] % kn[2]) == 0 &&
                                qn[0] <= 512 && vn[0] <= 512 && vn[1] == kn[1] && qn[3] == 1 && kn[3] == 1 && vn[3] == 1 &&
                                nd.ne[0] == vn[0] && nd.ne[1] == qn[2] && nd.ne[2] == qn[1] && nd.ne[3] == 1) {
                                const int64_t d = qn[0], dv = vn[0], T = qn[1], kv_len = kn[1], n_h = qn[2], n_h_kv = kn[2];
                                const float * h_mask_ptr = nd.aux_f32.data();
                                int64_t h_mask_nel = (int64_t) nd.aux_f32.size();
                                if (h_mask_nel == 0 && nd.aux_gpu_mask_ok && nd.aux_gpu_mask && nd.aux_gpu_mask_nel > 0) {
                                    h_hook_a.resize((size_t) nd.aux_gpu_mask_nel);
                                    if (amp_polish_gpu_copy_d2h(nd.aux_gpu_mask, h_hook_a.data(), nd.aux_gpu_mask_nel)) {
                                        ++imp.gpu_d2h_syncs;
                                        h_mask_ptr = h_hook_a.data();
                                        h_mask_nel = nd.aux_gpu_mask_nel;
                                    }
                                }
                                const bool mask_ok = is_kqpos
                                    ? (kv_len > 0 && h_mask_nel >= kv_len * T && (h_mask_nel % kv_len) == 0)
                                    : (mask->ne[1] >= T && mask->ne[3] == 1 && h_mask_nel == kv_len * ggml_nrows(mask));
                                if (mask_ok) {
                                    float scale, max_bias, softcap;
                                    std::memcpy(&scale,    &nd.op_params[0], sizeof(float));
                                    std::memcpy(&max_bias, &nd.op_params[1], sizeof(float));
                                    std::memcpy(&softcap,  &nd.op_params[2], sizeof(float));
                                    const int64_t nq = n_h * T * d, nk = n_h_kv * kv_len * d, nv = n_h_kv * kv_len * dv;
                                    float * d_gq = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nq);
                                    float * d_gk = amp_gpu_grad_pool_acquire_zeroed(imp.gpu_grad_pool, (size_t) nk);
                                    float * d_gv = amp_gpu_grad_pool_acquire_zeroed(imp.gpu_grad_pool, (size_t) nv);
                                    const auto ft0 = std::chrono::steady_clock::now();
                                    if (d_gq && d_gk && d_gv && amp_polish_gpu_flash_attn_bwd(
                                            d_Q, d_K, d_V, h_mask_ptr, h_mask_nel,
                                            d_go, T, kv_len, n_h, n_h_kv, d, dv, scale, 0,
                                            d_gq, d_gk, d_gv, softcap, max_bias)) {
                                        imp.ms_flash += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft0).count();
                                        ++imp.gpu_flash_hits;
                                        if (mask) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                                        accum_gpu_move_or_add(q, q->ne, d_gq, nq);
                                        accum_gpu_move_or_add(k, k->ne, d_gk, nk);
                                        accum_gpu_move_or_add(v, v->ne, d_gv, nv);
                                        gpu_handled = true;
                                    } else {
                                        if (d_gq) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gq, (size_t) nq);
                                        if (d_gk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gk, (size_t) nk);
                                        if (d_gv) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gv, (size_t) nv);
                                    }
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_MUL_MAT: {
                        const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                        const ggml_tensor * x = nd.src[1];
                        if (w && x && imp.is_model_weight(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
                            nd.src[0]->ne[0] == w->ne[0] && nd.src[0]->ne[1] == w->ne[1]) {
                            const int64_t K = w->ne[0], M = w->ne[1];
                            const int64_t T = nd.ne[1] * nd.ne[2] * nd.ne[3];
                            if (nd.ne[0] == M && T > 0 && K > 0 && K == x->ne[0] && T == (x->ne[1] * x->ne[2] * x->ne[3])) {
                                const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                                const bool want_lin_y = hooks.on_linear && (!imp.need_linear_y_fn || imp.need_linear_y_fn(wn, w));
                                const bool want_in_scale = (bool) hooks.on_input_scale_grad || (bool) hooks.on_input_scale_grad_vec;
                                const bool is_seg_scale = !is_whole_row_scale_format(w->type) ||
                                    (hooks.is_segmented_scale_fn && hooks.is_segmented_scale_fn(wn, w));
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                                const bool s3_rowdot_ok = amp::tape_misc::op_enabled(amp::tape_misc::OP_ROWDOT) && !is_seg_scale;
#else
                                const bool s3_rowdot_ok = false;
#endif
                                const bool can_gpu_lin_y = !want_lin_y ||
                                    (s3_rowdot_ok && hooks.on_row_scale_grad && imp.need_linear_y_fn &&
                                     (hooks.prefer_row_scale_grad || !hooks.on_linear));
                                const bool can_gpu_in_sc = !want_in_scale ||
                                    (s3_rowdot_ok && hooks.on_input_scale_grad_vec &&
                                     (hooks.prefer_row_scale_grad || !hooks.on_input_scale_grad));
                                ggml_backend_buffer_t w_buf = tensor_backing_buffer(w);
                                const bool w_on_dev = (w_buf && !ggml_backend_buffer_is_host(w_buf));
                                if (can_gpu_lin_y && can_gpu_in_sc && w->data && w_buf) {
                                    // If whole-row output scale is requested, verify d_y is available before modifying hooks/grads.
                                    int64_t yn_rs[4] = {}, xn_is[4] = {};
                                    const float * d_y_rs = (want_lin_y && hooks.on_row_scale_grad) ? imp.get_gpu_val(nd.ptr, yn_rs) : nullptr;
                                    const float * d_x_is = (want_in_scale && hooks.on_input_scale_grad_vec) ? imp.get_gpu_val(x, xn_is) : nullptr;
                                    if (want_lin_y && (!d_y_rs || (yn_rs[0] * yn_rs[1] * yn_rs[2] * yn_rs[3]) != T * M)) {
                                        break;
                                    }
                                    if (want_in_scale && (!d_x_is || (xn_is[0] * xn_is[1] * xn_is[2] * xn_is[3]) != T * K)) {
                                        break;
                                    }
                                    float * d_gin = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (T * K));
                                    if (d_gin) {
                                        bool mm_ok = false;
                                        const auto gt0 = std::chrono::steady_clock::now();
                                        if (amp_polish_gpu_direct_mm_supported((int) w->type)) {
                                            mm_ok = amp_polish_gpu_direct_mul_mat_bwd((int) w->type, w->data, w_on_dev, d_go, T, M, K, d_gin);
                                            if (mm_ok) ++imp.gpu_direct_hits;
                                        }
#ifdef GGML_USE_CUDA
                                        else if (w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_S4G64 ||
                                                 ai4_v3_is_slab16_decode_type(w->type) || ggml_is_aitvl(w->type)) {
                                            // Device-pointer direct backward for AITVL/slab16/S4G64/MXFP4 (zero H2D/D2H bounce!)
                                            mm_ok = amp_yaqa_cuda_direct_mul_mat_bwd_dev(
                                                (int) w->type, w->data, d_go, T, M, K, d_gin, amp_polish_gpu_stream_ptr());
                                            if (mm_ok) {
                                                ++imp.gpu_direct_hits;
                                            } else {
                                                // Fallback to host wcache if needed
                                                h_hook_a.resize((size_t) (T * M));
                                                G_in_tmp.resize((size_t) (T * K));
                                                if (amp_polish_gpu_copy_d2h(d_go, h_hook_a.data(), T * M)) {
                                                    ++imp.gpu_d2h_syncs;
                                                    bool y_ok = false;
                                                    if (imp.row_mul_fn && amp_yaqa_cuda_wcache_has(w)) {
                                                        y_ok = amp_yaqa_cuda_wcache_mul_mat_bwd(w, h_hook_a.data(), imp.row_mul_fn(wn, M), T, M, K, G_in_tmp.data());
                                                        if (y_ok) ++imp.gpu_wcache_hits;
                                                    }
                                                    if (y_ok && amp_polish_gpu_copy_h2d(G_in_tmp.data(), d_gin, T * K)) {
                                                        ++imp.gpu_h2d_syncs;
                                                        mm_ok = true;
                                                    }
                                                }
                                            }
                                        }
#endif
                                        if (mm_ok) {
                                            imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                                            // P1-6 fix: compute & download BOTH row-scale vectors first before firing either hook or committing d_gin!
                                            cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                            std::vector<float> h_rs_vec, h_is_vec;
                                            bool hook_prep_ok = true;
                                            if (want_lin_y) {
                                                float * d_rs = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) M);
                                                if (!d_rs) {
                                                    hook_prep_ok = false;
                                                } else {
                                                    const auto rst = amp::tape_misc::rowdot_dense_f32_fp64(d_go, d_y_rs, T, M, d_rs, /*accumulate=*/false, st);
                                                    if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_rs, (size_t) M);
                                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                                        if (err_out) *err_out = "amp-tape-misc rowdot_dense CUDA failure after partial write";
                                                        return false;
                                                    }
                                                    h_rs_vec.resize((size_t) M);
                                                    if (rst != amp::tape_misc::LaunchStatus::OK || !amp_polish_gpu_copy_d2h(d_rs, h_rs_vec.data(), M)) {
                                                        hook_prep_ok = false;
                                                    } else {
                                                        ++imp.gpu_d2h_syncs;
                                                    }
                                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_rs, (size_t) M);
                                                }
                                            }
                                            if (hook_prep_ok && want_in_scale) {
                                                float * d_is = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) K);
                                                if (!d_is) {
                                                    hook_prep_ok = false;
                                                } else {
                                                    const auto rst = amp::tape_misc::rowdot_dense_f32_fp64(d_gin, d_x_is, T, K, d_is, /*accumulate=*/false, st);
                                                    if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_is, (size_t) K);
                                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                                        if (err_out) *err_out = "amp-tape-misc rowdot_dense(in_scale) CUDA failure after partial write";
                                                        return false;
                                                    }
                                                    h_is_vec.resize((size_t) K);
                                                    if (rst != amp::tape_misc::LaunchStatus::OK || !amp_polish_gpu_copy_d2h(d_is, h_is_vec.data(), K)) {
                                                        hook_prep_ok = false;
                                                    } else {
                                                        ++imp.gpu_d2h_syncs;
                                                    }
                                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_is, (size_t) K);
                                                }
                                            }
                                            if (!hook_prep_ok) {
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                                break;
                                            }
                                            if (want_lin_y) {
                                                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                                                const auto ht0 = std::chrono::steady_clock::now();
                                                imp.any_hook_fired_this_seq = true;
                                                hooks.on_row_scale_grad(wn, w, h_rs_vec.data(), M, K);
                                                imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                                            }
                                            if (want_in_scale) {
                                                const auto ht0 = std::chrono::steady_clock::now();
                                                imp.any_hook_fired_this_seq = true;
                                                hooks.on_input_scale_grad_vec(wn, w, h_is_vec.data(), K);
                                                imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                                            }
#endif
                                            accum_gpu_move_or_add(x, x->ne, d_gin, T * K);
                                            gpu_handled = true;
                                        } else {
                                            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_MUL_MAT_ID: {
                        const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                        const ggml_tensor * x = nd.src[1];
                        const ggml_tensor * ids = nd.src[2];
                        if (w && x && ids && imp.is_model_weight(w)) {
                            const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                            const bool want_moe = hooks.on_moe_linear && (!imp.need_linear_y_fn || imp.need_linear_y_fn(wn, w));
                            const bool is_seg_scale = !is_whole_row_scale_format(w->type) ||
                                (hooks.is_segmented_scale_fn && hooks.is_segmented_scale_fn(wn, w));
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                            const bool s3_rowdot_ok = amp::tape_misc::op_enabled(amp::tape_misc::OP_ROWDOT) && !is_seg_scale;
#else
                            const bool s3_rowdot_ok = false;
#endif
                            const bool can_gpu_moe_y = !want_moe ||
                                (s3_rowdot_ok && hooks.on_moe_row_scale_grad && imp.need_linear_y_fn &&
                                 (hooks.prefer_row_scale_grad || !hooks.on_moe_linear));
                            ggml_backend_buffer_t w_buf = tensor_backing_buffer(w);
                            const bool w_on_dev = (w_buf && !ggml_backend_buffer_is_host(w_buf));
                            const bool direct_std = amp_polish_gpu_direct_mm_supported((int) w->type);
#ifdef GGML_USE_CUDA
                            const bool direct_yaqa = !direct_std && (w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_S4G64 ||
                                ai4_v3_is_slab16_decode_type(w->type) || ggml_is_aitvl(w->type));
#else
                            const bool direct_yaqa = false;
#endif
                            if (can_gpu_moe_y && w->data && w_buf && (direct_std || direct_yaqa)) {
                                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                                auto iit = imp.ptr_to_idx.find(ids);
                                std::vector<int32_t> fallback_ids;
                                const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                                    : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                                       ? &imp.nodes[iit->second].val_i32 : nullptr);
                                if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) id_ptr = &fallback_ids;
                                const int64_t K = w->ne[0], M = w->ne[1], E = w->ne[2];
                                const int64_t top_k = ids->ne[0], T = ids->ne[1], x_ne1 = x->ne[1];
                                if (id_ptr && (int64_t) id_ptr->size() >= top_k * T &&
                                    x->ne[0] == K && x->ne[2] >= T && x->ne[3] == 1 && nd.ne[3] == 1 &&
                                    nd.ne[0] == M && nd.ne[1] == top_k && nd.ne[2] == T && K > 0 && M > 0 && E > 0 && x_ne1 > 0) {
                                    int64_t yn_moe[4] = {};
                                    const float * d_y_moe = want_moe ? imp.get_gpu_val(nd.ptr, yn_moe) : nullptr;
                                    if (want_moe && (!d_y_moe || (yn_moe[0] * yn_moe[1] * yn_moe[2] * yn_moe[3]) != top_k * T * M)) {
                                        break;
                                    }
                                    std::vector<int32_t> active_exps;
                                    std::vector<int64_t> exp_offsets, slot_t, slot_rk;
                                    std::vector<int32_t> exp_offsets_i32, slot_flat_i32;
                                    bool ids_ok = false;
#if defined(AMP_HAVE_TAPE_MISC)
                                    {
                                        amp::tape_misc::MoeGrouping grp;
                                        ids_ok = amp::tape_misc::moe_group_counting_sort(
                                            id_ptr->data(), T, top_k, E, /*skip_all_negative=*/false, grp);
                                        if (ids_ok) {
                                            active_exps = std::move(grp.active_exps);
                                            exp_offsets_i32 = std::move(grp.exp_offsets);
                                            slot_flat_i32 = std::move(grp.slot_flat);
                                            exp_offsets.resize(exp_offsets_i32.size());
                                            for (size_t i = 0; i < exp_offsets_i32.size(); ++i) exp_offsets[i] = exp_offsets_i32[i];
                                            slot_t.resize(grp.slot_t.size());
                                            slot_rk.resize(grp.slot_rk.size());
                                            for (size_t i = 0; i < grp.slot_t.size(); ++i) {
                                                slot_t[i] = grp.slot_t[i];
                                                slot_rk[i] = grp.slot_rk[i];
                                            }
                                        }
                                    }
#else
                                    {
                                        std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>> by_exp;
                                        ids_ok = true;
                                        for (int64_t t = 0; t < T && ids_ok; ++t) {
                                            for (int64_t rk = 0; rk < top_k; ++rk) {
                                                const int32_t ex = (*id_ptr)[(size_t) (t * top_k + rk)];
                                                if (ex == -1) continue;
                                                if (ex < 0 || ex >= E) { ids_ok = false; break; }
                                                by_exp[ex].push_back({ t, rk });
                                            }
                                        }
                                        if (ids_ok) {
                                            exp_offsets.push_back(0);
                                            for (const auto & kv : by_exp) {
                                                active_exps.push_back(kv.first);
                                                for (const auto & sl : kv.second) { slot_t.push_back(sl.first); slot_rk.push_back(sl.second); }
                                                exp_offsets.push_back((int64_t) slot_t.size());
                                            }
                                        }
                                    }
#endif
                                    if (ids_ok && active_exps.empty()) {
                                        gpu_handled = true;
                                    } else if (ids_ok) {
                                        const int64_t total_ns = (int64_t) slot_t.size();
                                        const int64_t n_act = (int64_t) active_exps.size();
                                        const int64_t x_nel = x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3];
                                        // P1-5 fix: compute & download MoE row-scale vector BEFORE mutating d_gx!
                                        std::vector<float> h_moe_rs;
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                                        if (want_moe) {
                                            int32_t * d_eo = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, exp_offsets_i32.size() * sizeof(int32_t)));
                                            int32_t * d_sf = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, slot_flat_i32.size() * sizeof(int32_t)));
                                            float * d_rs   = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (n_act * M));
                                            bool moe_rs_ok = false;
                                            if (d_eo && d_sf && d_rs &&
                                                amp_polish_gpu_copy_h2d_bytes(exp_offsets_i32.data(), d_eo, exp_offsets_i32.size() * sizeof(int32_t)) &&
                                                amp_polish_gpu_copy_h2d_bytes(slot_flat_i32.data(), d_sf, slot_flat_i32.size() * sizeof(int32_t))) {
                                                cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                                const auto rst = amp::tape_misc::rowdot_moe_indirect_f32_fp64(
                                                    d_go, d_y_moe, d_eo, d_sf, n_act, total_ns, T * top_k, M, d_rs, /*accumulate=*/false, st);
                                                if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                    amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_eo, exp_offsets_i32.size() * sizeof(int32_t));
                                                    amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_sf, slot_flat_i32.size() * sizeof(int32_t));
                                                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_rs, (size_t) (n_act * M));
                                                    if (err_out) *err_out = "amp-tape-misc rowdot_moe_indirect CUDA failure after partial write";
                                                    return false;
                                                }
                                                h_moe_rs.resize((size_t) (n_act * M));
                                                if (rst == amp::tape_misc::LaunchStatus::OK && amp_polish_gpu_copy_d2h(d_rs, h_moe_rs.data(), n_act * M)) {
                                                    ++imp.gpu_d2h_syncs;
                                                    moe_rs_ok = true;
                                                }
                                            }
                                            if (d_eo) amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_eo, exp_offsets_i32.size() * sizeof(int32_t));
                                            if (d_sf) amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_sf, slot_flat_i32.size() * sizeof(int32_t));
                                            if (d_rs) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_rs, (size_t) (n_act * M));
                                            if (!moe_rs_ok) {
                                                // d_gx untouched; safe to fall back cleanly.
                                                break;
                                            }
                                        }
#endif
                                        float * d_gx = nullptr;
                                        const auto gt0 = std::chrono::steady_clock::now();
                                        bool ok_mmid = false;
                                        if (ensure_dst_on_gpu(x, x_nel, /*zero_if_fresh=*/true, d_gx)) {
                                            if (direct_std) {
                                                ok_mmid = amp_polish_gpu_direct_mul_mat_id_bwd(
                                                    (int) w->type, w->data, w_on_dev, M, K, E, w->nb[2],
                                                    active_exps.data(), exp_offsets.data(), n_act,
                                                    slot_t.data(), slot_rk.data(), total_ns, top_k, x_ne1, d_go, d_gx);
                                            }
#ifdef GGML_USE_CUDA
                                            else if (direct_yaqa) {
                                                float * d_g_ex = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (total_ns * M));
                                                float * d_gin_ex = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (total_ns * K));
                                                if (d_g_ex && d_gin_ex &&
                                                    amp_polish_gpu_moe_gather(d_go, slot_t.data(), slot_rk.data(), total_ns, top_k, M, d_g_ex) &&
                                                    amp_yaqa_cuda_direct_mul_mat_id_bwd_dev(
                                                        (int) w->type, w->data, M, K, E, w->nb[2],
                                                        active_exps.data(), exp_offsets.data(), n_act,
                                                        d_g_ex, d_gin_ex, amp_polish_gpu_stream_ptr()) &&
                                                    amp_polish_gpu_moe_scatter_add(d_gin_ex, slot_t.data(), slot_rk.data(), total_ns, x_ne1, K, d_gx)) {
                                                    ok_mmid = true;
                                                }
                                                if (d_g_ex) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g_ex, (size_t) (total_ns * M));
                                                if (d_gin_ex) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin_ex, (size_t) (total_ns * K));
                                            }
#endif
                                        }
                                        if (ok_mmid) {
                                            imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                                            ++imp.gpu_direct_hits;
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                                            if (want_moe) {
                                                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                                                const auto ht0 = std::chrono::steady_clock::now();
                                                imp.any_hook_fired_this_seq = true;
                                                for (int64_t ai = 0; ai < n_act; ++ai) {
                                                    hooks.on_moe_row_scale_grad(wn, w, active_exps[(size_t) ai], h_moe_rs.data() + (size_t) ai * (size_t) M, M, K);
                                                }
                                                imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                                            }
#endif
                                            gpu_handled = true;
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_MISC)
                    case GGML_OP_DIV: {
                        // P1-4 fix: reduce BOTH sides into private buffers before committing either into gpu_grads!
                        if (amp::tape_misc::op_enabled(amp::tape_misc::OP_DIV) && nd.src[0] && nd.src[1]) {
                            int64_t n0[4] = {}, n1[4] = {};
                            const float * d_v0 = imp.get_gpu_val(nd.src[0], n0);
                            const float * d_v1 = imp.get_gpu_val(nd.src[1], n1);
                            if (d_v0 && d_v1) {
                                const int64_t s0_nel = ggml_nelements(nd.src[0]);
                                const int64_t s1_nel = ggml_nelements(nd.src[1]);
                                float * d_g0_full = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_g1_full = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_g0_red  = (s0_nel == nel) ? nullptr : amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s0_nel);
                                float * d_g1_red  = (s1_nel == nel) ? nullptr : amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s1_nel);
                                const bool alloc_ok = d_g0_full && d_g1_full &&
                                    (s0_nel == nel || d_g0_red) && (s1_nel == nel || d_g1_red);
                                if (alloc_ok) {
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    const auto dst = amp::tape_misc::div_bwd_f32(
                                        d_v0, n0, d_v1, n1, d_go, nd.ne, d_g0_full, d_g1_full, /*accumulate=*/false, st);
                                    if (dst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_full, (size_t) nel);
                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_full, (size_t) nel);
                                        if (d_g0_red) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_red, (size_t) s0_nel);
                                        if (d_g1_red) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_red, (size_t) s1_nel);
                                        if (err_out) *err_out = "amp-tape-misc DIV CUDA failure after partial write";
                                        return false;
                                    }
                                    if (dst == amp::tape_misc::LaunchStatus::OK) {
                                        bool ok_red = true;
                                        if (s0_nel != nel) {
                                            const auto rst = amp::tape_misc::broadcast_reduce_add_f32(
                                                d_g0_full, nd.ne, d_g0_red, nd.src[0]->ne, 1.0f, /*accumulate=*/false, st);
                                            if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_full, (size_t) nel);
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_full, (size_t) nel);
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_red, (size_t) s0_nel);
                                                if (d_g1_red) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_red, (size_t) s1_nel);
                                                if (err_out) *err_out = "amp-tape-misc broadcast_reduce(DIV g0) CUDA failure after partial write";
                                                return false;
                                            }
                                            ok_red = (rst == amp::tape_misc::LaunchStatus::OK);
                                        }
                                        if (ok_red && s1_nel != nel) {
                                            const auto rst = amp::tape_misc::broadcast_reduce_add_f32(
                                                d_g1_full, nd.ne, d_g1_red, nd.src[1]->ne, 1.0f, /*accumulate=*/false, st);
                                            if (rst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_full, (size_t) nel);
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_full, (size_t) nel);
                                                if (d_g0_red) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_red, (size_t) s0_nel);
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_red, (size_t) s1_nel);
                                                if (err_out) *err_out = "amp-tape-misc broadcast_reduce(DIV g1) CUDA failure after partial write";
                                                return false;
                                            }
                                            ok_red = (rst == amp::tape_misc::LaunchStatus::OK);
                                        }
                                        if (ok_red) {
                                            float * c0 = (s0_nel == nel) ? d_g0_full : d_g0_red;
                                            float * c1 = (s1_nel == nel) ? d_g1_full : d_g1_red;
                                            if (s0_nel == nel) d_g0_full = nullptr; else d_g0_red = nullptr;
                                            if (s1_nel == nel) d_g1_full = nullptr; else d_g1_red = nullptr;
                                            accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, c0, s0_nel);
                                            accum_gpu_move_or_add(nd.src[1], nd.src[1]->ne, c1, s1_nel);
                                            gpu_handled = true;
                                        }
                                    }
                                }
                                if (d_g0_full) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_full, (size_t) nel);
                                if (d_g1_full) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_full, (size_t) nel);
                                if (d_g0_red)  amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g0_red, (size_t) s0_nel);
                                if (d_g1_red)  amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_g1_red, (size_t) s1_nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_DEPTH_MIX: {
                        if (amp::tape_misc::op_enabled(amp::tape_misc::OP_DEPTH_MIX) && nd.src[0] && nd.src[1]) {
                            int64_t cn[4] = {}, qn[4] = {}, sn[4] = {};
                            const float * d_cur = imp.get_gpu_val(nd.src[0], cn);
                            const float * d_q   = imp.get_gpu_val(nd.src[1], qn);
                            const float * d_stk = nd.src[2] ? imp.get_gpu_val(nd.src[2], sn) : nullptr;
                            if (d_cur && d_q && (!nd.src[2] || d_stk)) {
                                float eps = 0.0f, scale = 1.0f;
                                std::memcpy(&eps,   &nd.op_params[0], sizeof(float));
                                std::memcpy(&scale, &nd.op_params[1], sizeof(float));
                                const int64_t n = cn[0], T = cn[1], nq = qn[1], k = nd.src[2] ? sn[1] : 0;
                                const int64_t c_nel = n * T, q_nel = n * nq, s_nel = k * n * T;
                                const bool want_gq = !imp.is_model_weight(nd.src[1]);
                                float * d_gc = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) c_nel);
                                float * d_gq = want_gq ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) q_nel) : nullptr;
                                float * d_gs = (s_nel > 0) ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s_nel) : nullptr;
                                if (d_gc && (!want_gq || d_gq) && (s_nel == 0 || d_gs)) {
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    const auto dst = amp::tape_misc::depth_mix_bwd_f32(
                                        d_cur, d_q, d_stk, d_go, n, T, nq, k, eps, scale,
                                        d_gc, d_gq, d_gs, nullptr, false, false, false, st);
                                    if (dst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gc, (size_t) c_nel);
                                        if (d_gq) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gq, (size_t) q_nel);
                                        if (d_gs) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gs, (size_t) s_nel);
                                        if (err_out) *err_out = "amp-tape-misc DEPTH_MIX CUDA failure after partial write";
                                        return false;
                                    }
                                    if (dst == amp::tape_misc::LaunchStatus::OK) {
                                        accum_gpu_move_or_add(nd.src[0], cn, d_gc, c_nel); d_gc = nullptr;
                                        if (d_gs) { accum_gpu_move_or_add(nd.src[2], sn, d_gs, s_nel); d_gs = nullptr; }
                                        if (d_gq) { accum_gpu_move_or_add(nd.src[1], qn, d_gq, q_nel); d_gq = nullptr; }
                                        gpu_handled = true;
                                    }
                                }
                                if (d_gc) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gc, (size_t) c_nel);
                                if (d_gq) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gq, (size_t) q_nel);
                                if (d_gs) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gs, (size_t) s_nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_QWEN4_ATTN_GATE_MUL: {
                        if (amp::tape_misc::op_enabled(amp::tape_misc::OP_QWEN4_GATE) && nd.src[0] && nd.src[1]) {
                            int64_t cn[4] = {}, qfn[4] = {};
                            const float * d_cur = imp.get_gpu_val(nd.src[0], cn);
                            const float * d_qf  = imp.get_gpu_val(nd.src[1], qfn);
                            const int64_t hd = (int64_t) nd.op_params[0];
                            if (d_cur && d_qf && hd > 0 && (nel % hd) == 0 &&
                                (cn[0]*cn[1]*cn[2]*cn[3]) == nel && (qfn[0]*qfn[1]*qfn[2]*qfn[3]) == 2 * nel) {
                                float * d_gc  = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) nel);
                                float * d_gqf = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (2 * nel));
                                if (d_gc && d_gqf) {
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    const auto dst = amp::tape_misc::qwen4_attn_gate_mul_bwd_f32(
                                        d_cur, d_qf, d_go, nel, hd, d_gc, d_gqf, /*accumulate=*/false, st);
                                    if (dst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gc, (size_t) nel);
                                        amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gqf, (size_t) (2 * nel));
                                        if (err_out) *err_out = "amp-tape-misc QWEN4_ATTN_GATE_MUL CUDA failure after partial write";
                                        return false;
                                    }
                                    if (dst == amp::tape_misc::LaunchStatus::OK) {
                                        accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gc, nel); d_gc = nullptr;
                                        accum_gpu_move_or_add(nd.src[1], nd.src[1]->ne, d_gqf, 2 * nel); d_gqf = nullptr;
                                        gpu_handled = true;
                                    }
                                }
                                if (d_gc) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gc, (size_t) nel);
                                if (d_gqf) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gqf, (size_t) (2 * nel));
                            }
                        }
                        break;
                    }
                    case GGML_OP_MUL_MAT_HILO: {
                        if (amp::tape_misc::op_enabled(amp::tape_misc::OP_HILO)) {
                            const ggml_tensor * w_hi = unwrap_weight_tensor(nd.src[0]);
                            const ggml_tensor * w_lo = unwrap_weight_tensor(nd.src[1]);
                            const ggml_tensor * x    = nd.src[2];
                            auto to_hilo_dt = [](ggml_type t, amp::tape_misc::HiloDtype & out) -> bool {
                                if (t == GGML_TYPE_F32)  { out = amp::tape_misc::HiloDtype::F32;  return true; }
                                if (t == GGML_TYPE_F16)  { out = amp::tape_misc::HiloDtype::F16;  return true; }
                                if (t == GGML_TYPE_BF16) { out = amp::tape_misc::HiloDtype::BF16; return true; }
                                return false;
                            };
                            amp::tape_misc::HiloDtype dt_hi, dt_lo;
                            std::vector<int32_t> perm;
                            if (w_hi && w_lo && x && nd.src[3] && w_hi->ne[2] == 1 && w_hi->ne[3] == 1 &&
                                w_hi->data && w_lo->data &&
                                !ggml_backend_buffer_is_host(tensor_backing_buffer(w_hi)) &&
                                !ggml_backend_buffer_is_host(tensor_backing_buffer(w_lo)) &&
                                to_hilo_dt(w_hi->type, dt_hi) && to_hilo_dt(w_lo->type, dt_lo) &&
                                capture_tensor_i32(nd.src[3], perm) &&
                                (int64_t) perm.size() >= w_hi->ne[1] + w_lo->ne[1]) {
                                const int64_t K = w_hi->ne[0], T = nd.ne[1] * nd.ne[2] * nd.ne[3];
                                const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
                                if (K == x->ne[0] && T == x->ne[1] * x->ne[2] * x->ne[3]) {
                                    const int64_t row_blk = 4096;
                                    int32_t * d_perm = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, (size_t) m_packed * sizeof(int32_t)));
                                    float * d_gin = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (T * K));
                                    float * d_wblk = (dt_hi != amp::tape_misc::HiloDtype::F32 || dt_lo != amp::tape_misc::HiloDtype::F32)
                                        ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (row_blk * K)) : nullptr;
                                    float * d_gblk = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (T * row_blk));
                                    cublasHandle_t cub = static_cast<cublasHandle_t>(amp_polish_gpu_cublas_ptr());
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    if (cub && d_perm && d_gin && d_gblk && (d_wblk || (dt_hi == amp::tape_misc::HiloDtype::F32 && dt_lo == amp::tape_misc::HiloDtype::F32)) &&
                                        amp_polish_gpu_copy_h2d_bytes(perm.data(), d_perm, (size_t) m_packed * sizeof(int32_t))) {
                                        amp::tape_misc::HiloTierDesc thi{ dt_hi, w_hi->data, w_hi->ne[1], 0, nullptr, nullptr };
                                        amp::tape_misc::HiloTierDesc tlo{ dt_lo, w_lo->data, w_lo->ne[1], 0, nullptr, nullptr };
                                        amp::tape_misc::HiloWorkspace ws{ d_wblk, d_wblk ? (size_t) (row_blk * K) : 0, d_gblk, (size_t) (T * row_blk), nullptr, 0, row_blk };
                                        const auto dst = amp::tape_misc::hilo_mul_mat_bwd_f32(
                                            cub, thi, tlo, d_perm, nd.ne[0], K, 0, d_go, T, d_gin, false, ws, st);
                                        if (dst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                            amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_perm, (size_t) m_packed * sizeof(int32_t));
                                            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                            if (d_wblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_wblk, (size_t) (row_blk * K));
                                            amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gblk, (size_t) (T * row_blk));
                                            if (err_out) *err_out = "amp-tape-misc MUL_MAT_HILO CUDA failure after partial write";
                                            return false;
                                        }
                                        if (dst == amp::tape_misc::LaunchStatus::OK) {
                                            accum_gpu_move_or_add(x, x->ne, d_gin, T * K); d_gin = nullptr;
                                            gpu_handled = true;
                                        }
                                    }
                                    if (d_perm) amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_perm, (size_t) m_packed * sizeof(int32_t));
                                    if (d_gin)  amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin, (size_t) (T * K));
                                    if (d_wblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_wblk, (size_t) (row_blk * K));
                                    if (d_gblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gblk, (size_t) (T * row_blk));
                                }
                            }
                        }
                        break;
                    }
                    case GGML_OP_MUL_MAT_HILO_ID: {
                        if (amp::tape_misc::op_enabled(amp::tape_misc::OP_HILO)) {
                            const ggml_tensor * w_hi = unwrap_weight_tensor(nd.src[0]);
                            const ggml_tensor * w_lo = unwrap_weight_tensor(nd.src[1]);
                            const ggml_tensor * x    = nd.src[2];
                            const ggml_tensor * ids  = nd.src[3];
                            auto to_hilo_dt = [](ggml_type t, amp::tape_misc::HiloDtype & out) -> bool {
                                if (t == GGML_TYPE_F32)  { out = amp::tape_misc::HiloDtype::F32;  return true; }
                                if (t == GGML_TYPE_F16)  { out = amp::tape_misc::HiloDtype::F16;  return true; }
                                if (t == GGML_TYPE_BF16) { out = amp::tape_misc::HiloDtype::BF16; return true; }
                                return false;
                            };
                            amp::tape_misc::HiloDtype dt_hi, dt_lo;
                            std::vector<int32_t> fallback_ids, perm;
                            if (w_hi && w_lo && x && ids && nd.src[4] && w_hi->data && w_lo->data &&
                                !ggml_backend_buffer_is_host(tensor_backing_buffer(w_hi)) &&
                                !ggml_backend_buffer_is_host(tensor_backing_buffer(w_lo)) &&
                                to_hilo_dt(w_hi->type, dt_hi) && to_hilo_dt(w_lo->type, dt_lo)) {
                                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                                auto iit = imp.ptr_to_idx.find(ids);
                                const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                                    : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                                       ? &imp.nodes[iit->second].val_i32 : nullptr);
                                if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) id_ptr = &fallback_ids;
                                const int64_t K = w_hi->ne[0], E = w_hi->ne[2], m_logical = nd.ne[0];
                                const int64_t n_used = ids->ne[0], T = ids->ne[1], x_ne1 = x->ne[1];
                                const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
                                if (id_ptr && (int64_t) id_ptr->size() >= n_used * T &&
                                    nd.ne[1] == n_used && nd.ne[2] == T && K == x->ne[0] && x_ne1 > 0 &&
                                    capture_tensor_i32(nd.src[4], perm) && (int64_t) perm.size() >= m_packed) {
                                    const bool per_expert_map = E > 1 && (int64_t) perm.size() >= m_packed * E && nd.src[4]->ne[1] == E;
                                    amp::tape_misc::MoeGrouping grp;
                                    if (amp::tape_misc::moe_group_counting_sort(id_ptr->data(), T, n_used, E, /*skip_all_negative=*/true, grp)) {
                                        if (grp.active_exps.empty()) {
                                            gpu_handled = true;
                                            break;
                                        }
                                        int64_t max_ns = 0;
                                        for (size_t i = 0; i < grp.active_exps.size(); ++i) {
                                            max_ns = std::max<int64_t>(max_ns, grp.exp_offsets[i + 1] - grp.exp_offsets[i]);
                                        }
                                        const int64_t row_blk = 4096;
                                        const size_t perm_n = (size_t) m_packed * (size_t) (per_expert_map ? E : 1);
                                        int32_t * d_perm = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, perm_n * sizeof(int32_t)));
                                        int32_t * d_st   = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, (size_t) grp.total_ns * sizeof(int32_t)));
                                        int32_t * d_sr   = static_cast<int32_t *>(amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, (size_t) grp.total_ns * sizeof(int32_t)));
                                        float * d_wblk   = (dt_hi != amp::tape_misc::HiloDtype::F32 || dt_lo != amp::tape_misc::HiloDtype::F32)
                                            ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (row_blk * K)) : nullptr;
                                        float * d_gblk   = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (max_ns * row_blk));
                                        float * d_gin_ex = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) (max_ns * K));
                                        const int64_t x_nel = x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3];
                                        float * d_gx = nullptr; bool alr_gx = false;
                                        cublasHandle_t cub = static_cast<cublasHandle_t>(amp_polish_gpu_cublas_ptr());
                                        cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                        if (cub && d_perm && d_st && d_sr && d_gblk && d_gin_ex &&
                                            (d_wblk || (dt_hi == amp::tape_misc::HiloDtype::F32 && dt_lo == amp::tape_misc::HiloDtype::F32)) &&
                                            amp_polish_gpu_copy_h2d_bytes(perm.data(), d_perm, perm_n * sizeof(int32_t)) &&
                                            amp_polish_gpu_copy_h2d_bytes(grp.slot_t.data(), d_st, (size_t) grp.total_ns * sizeof(int32_t)) &&
                                            amp_polish_gpu_copy_h2d_bytes(grp.slot_rk.data(), d_sr, (size_t) grp.total_ns * sizeof(int32_t)) &&
                                            ensure_dst_on_gpu(x, x_nel, /*zero_if_fresh=*/true, d_gx, &alr_gx)) {
                                            amp::tape_misc::HiloTierDesc thi{ dt_hi, w_hi->data, w_hi->ne[1], (int64_t) (w_hi->nb[2] / ggml_type_size(w_hi->type)), nullptr, nullptr };
                                            amp::tape_misc::HiloTierDesc tlo{ dt_lo, w_lo->data, w_lo->ne[1], (int64_t) (w_lo->nb[2] / ggml_type_size(w_lo->type)), nullptr, nullptr };
                                            amp::tape_misc::HiloWorkspace ws{ d_wblk, d_wblk ? (size_t) (row_blk * K) : 0, d_gblk, (size_t) (max_ns * row_blk), d_gin_ex, (size_t) (max_ns * K), row_blk };
                                            const auto dst = amp::tape_misc::hilo_mul_mat_id_bwd_f32(
                                                cub, thi, tlo, d_perm, per_expert_map, m_logical, K, E,
                                                grp.active_exps.data(), grp.exp_offsets.data(), (int64_t) grp.active_exps.size(),
                                                d_st, d_sr, grp.total_ns, n_used, T, x_ne1, d_go, d_gx, alr_gx, ws, st);
                                            if (dst == amp::tape_misc::LaunchStatus::FAILED_AFTER_WRITE) {
                                                amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_perm, perm_n * sizeof(int32_t));
                                                amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_st, (size_t) grp.total_ns * sizeof(int32_t));
                                                amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_sr, (size_t) grp.total_ns * sizeof(int32_t));
                                                if (d_wblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_wblk, (size_t) (row_blk * K));
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gblk, (size_t) (max_ns * row_blk));
                                                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin_ex, (size_t) (max_ns * K));
                                                if (err_out) *err_out = "amp-tape-misc MUL_MAT_HILO_ID CUDA failure after partial write";
                                                return false;
                                            }
                                            if (dst == amp::tape_misc::LaunchStatus::OK) gpu_handled = true;
                                        }
                                        if (d_perm) amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_perm, perm_n * sizeof(int32_t));
                                        if (d_st)   amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_st, (size_t) grp.total_ns * sizeof(int32_t));
                                        if (d_sr)   amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_sr, (size_t) grp.total_ns * sizeof(int32_t));
                                        if (d_wblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_wblk, (size_t) (row_blk * K));
                                        if (d_gblk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gblk, (size_t) (max_ns * row_blk));
                                        if (d_gin_ex) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gin_ex, (size_t) (max_ns * K));
                                    }
                                }
                            }
                        }
                        break;
                    }
#endif
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_HC)
                    case GGML_OP_DSV4_HC_PRE: {
                        const ggml_tensor * x = nd.src[0], * w = nd.src[1];
                        int64_t xn[4] = {}, wn[4] = {};
                        const float * d_x = imp.get_gpu_val(x, xn);
                        const float * d_w = imp.get_gpu_val(w, wn);
                        if (x && w && d_x && d_w && xn[0] > 0 && xn[1] > 0 && xn[2] > 0) {
                            const int64_t x_nel = xn[0] * xn[1] * xn[2];
                            const int64_t w_nel = wn[0] * wn[1] * wn[2] * wn[3];
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) x_nel);
                            float * d_gw = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) w_nel);
                            if (d_gx && d_gw) {
                                amp_hc_pre_args a{};
                                a.x = d_x; a.w = d_w; a.g_out = d_go; a.gx = d_gx; a.gw = d_gw;
                                a.n_embd = xn[0]; a.hc = xn[1]; a.T = xn[2];
                                for (int d = 0; d < 4; ++d) { a.w_ne[d] = wn[d]; a.out_ne[d] = nd.ne[d]; }
                                a.x_ne3 = xn[3];
                                std::memcpy(&a.scale, &nd.op_params[0], sizeof(float));
                                a.gated = nd.op_params[1];
                                (void) cudaGetLastError(); // clear stale CUDA error before S2 launch
                                cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                if (amp_hc_pre_bwd_cuda(a, st) == AMP_TAPE_HC_OK) {
                                    accum_gpu_move_or_add(x, x->ne, d_gx, x_nel); d_gx = nullptr;
                                    accum_gpu_move_or_add(w, w->ne, d_gw, w_nel); d_gw = nullptr;
                                    gpu_handled = true;
                                }
                            }
                            if (d_gx) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) x_nel);
                            if (d_gw) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gw, (size_t) w_nel);
                        }
                        break;
                    }
                    case GGML_OP_DSV4_HC_POST: {
                        const ggml_tensor * x = nd.src[0], * res = nd.src[1], * post = nd.src[2], * comb = nd.src[3];
                        int64_t xn[4] = {}, rn[4] = {}, pn[4] = {}, cn[4] = {};
                        const float * d_x = imp.get_gpu_val(x, xn);
                        const float * d_p = imp.get_gpu_val(post, pn);
                        const float * d_r = comb ? imp.get_gpu_val(res, rn) : nullptr;
                        const float * d_c = comb ? imp.get_gpu_val(comb, cn) : nullptr;
                        if (x && res && post && d_x && d_p && (!comb || (d_r && d_c))) {
                            const int64_t n_embd = nd.ne[0], hc = nd.ne[1], T = nd.ne[2];
                            const int64_t x_nel = n_embd * T, r_nel = n_embd * hc * T, p_nel = hc * T, c_nel = comb ? (hc * hc * T) : 0;
                            float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) x_nel);
                            float * d_gr = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) r_nel);
                            float * d_gp = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) p_nel);
                            float * d_gc = comb ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) c_nel) : nullptr;
                            if (d_gx && d_gr && d_gp && (!comb || d_gc)) {
                                amp_hc_post_args a{};
                                a.x = d_x; a.residual = d_r; a.post = d_p; a.comb = d_c; a.g_out = d_go;
                                a.gx = d_gx; a.gres = d_gr; a.gpost = d_gp; a.gcomb = d_gc;
                                a.n_embd = n_embd; a.hc = hc; a.T = T;
                                for (int d = 0; d < 4; ++d) {
                                    a.x_ne[d] = xn[d]; a.res_ne[d] = res->ne[d]; a.post_ne[d] = pn[d];
                                    a.comb_ne[d] = comb ? cn[d] : 0; a.out_ne[d] = nd.ne[d];
                                }
                                a.op_param0 = nd.op_params[0];
                                (void) cudaGetLastError();
                                cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                if (amp_hc_post_bwd_cuda(a, st) == AMP_TAPE_HC_OK) {
                                    accum_gpu_move_or_add(x, x->ne, d_gx, x_nel); d_gx = nullptr;
                                    accum_gpu_move_or_add(res, res->ne, d_gr, r_nel); d_gr = nullptr;
                                    accum_gpu_move_or_add(post, post->ne, d_gp, p_nel); d_gp = nullptr;
                                    if (d_gc) { accum_gpu_move_or_add(comb, comb->ne, d_gc, c_nel); d_gc = nullptr; }
                                    gpu_handled = true;
                                }
                            }
                            if (d_gx) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) x_nel);
                            if (d_gr) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gr, (size_t) r_nel);
                            if (d_gp) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gp, (size_t) p_nel);
                            if (d_gc) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gc, (size_t) c_nel);
                        }
                        break;
                    }
                    case GGML_OP_DSV4_HC_COMB: {
                        const ggml_tensor * mixes = nd.src[0], * scale = nd.src[1], * base = nd.src[2];
                        int64_t mn[4] = {}, sn[4] = {}, bn[4] = {};
                        const float * d_m = imp.get_gpu_val(mixes, mn);
                        const float * d_s = imp.get_gpu_val(scale, sn);
                        const float * d_b = imp.get_gpu_val(base, bn);
                        if (mixes && scale && base && d_m && d_s && d_b && mn[0] == 24 && sn[0] >= 3 && bn[0] >= 24) {
                            const int64_t m_nel = mn[0] * mn[1], s_nel = ggml_nelements(scale), b_nel = ggml_nelements(base);
                            const bool want_gs = !imp.is_model_weight(scale);
                            const bool want_gb = !imp.is_model_weight(base);
                            float * d_gm = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) m_nel);
                            float * d_gs = want_gs ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) s_nel) : nullptr;
                            float * d_gb = want_gb ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) b_nel) : nullptr;
                            if (d_gm && (!want_gs || d_gs) && (!want_gb || d_gb)) {
                                amp_hc_comb_args a{};
                                a.mixes = d_m; a.scale = d_s; a.base = d_b; a.g_out = d_go;
                                a.gmix = d_gm; a.gscale = d_gs; a.gbase = d_gb;
                                a.hc = 4; a.mix_dim = mn[0]; a.T = mn[1]; a.mix_ne2 = mn[2]; a.mix_ne3 = mn[3];
                                a.scale_len = s_nel; a.base_len = b_nel;
                                for (int d = 0; d < 4; ++d) a.out_ne[d] = nd.ne[d];
                                std::memcpy(&a.eps, &nd.op_params[0], sizeof(float));
                                std::memcpy(&a.n_iter, &nd.op_params[1], sizeof(int32_t));
                                (void) cudaGetLastError();
                                cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                if (amp_hc_comb_bwd_cuda(a, st) == AMP_TAPE_HC_OK) {
                                    accum_gpu_move_or_add(mixes, mixes->ne, d_gm, m_nel); d_gm = nullptr;
                                    if (d_gs) { accum_gpu_move_or_add(scale, scale->ne, d_gs, s_nel); d_gs = nullptr; }
                                    if (d_gb) { accum_gpu_move_or_add(base, base->ne, d_gb, b_nel); d_gb = nullptr; }
                                    gpu_handled = true;
                                }
                            }
                            if (d_gm) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gm, (size_t) m_nel);
                            if (d_gs) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gs, (size_t) s_nel);
                            if (d_gb) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb, (size_t) b_nel);
                        }
                        break;
                    }
                    case GGML_OP_DSV4_HC_DOWN: {
                        const ggml_tensor * x = nd.src[0], * w_norm = nd.src[1], * w_down = nd.src[2], * w_inj = nd.src[3];
                        const ggml_tensor * wu_d = w_down ? unwrap_weight_tensor(w_down) : nullptr;
                        const ggml_tensor * wu_i = w_inj ? unwrap_weight_tensor(w_inj) : nullptr;
                        const bool want_lin_hooks = hooks.on_linear &&
                            ((wu_d && imp.is_model_weight(wu_d) && (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_d->name), wu_d))) ||
                             (wu_i && imp.is_model_weight(wu_i) && (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_i->name), wu_i))));
                        if (!want_lin_hooks && x && w_norm && w_down &&
                            w_down->type == GGML_TYPE_F32 && (!w_inj || w_inj->type == GGML_TYPE_F32)) {
                            int64_t xn[4] = {}, wnn[4] = {}, wdn[4] = {}, win[4] = {};
                            const float * d_x  = imp.get_gpu_val(x, xn);
                            const float * d_wn = imp.get_gpu_val(w_norm, wnn);
                            const float * d_wd = imp.get_gpu_val(w_down, wdn);
                            const float * d_wi = w_inj ? imp.get_gpu_val(w_inj, win) : nullptr;
                            if (d_x && d_wn && d_wd && (!w_inj || d_wi) &&
                                xn[0] > 0 && xn[1] > 0 && xn[2] > 0 &&
                                wnn[0] == xn[0] && wnn[1] == xn[1] && wnn[2] == 1 && wnn[3] == 1) {
                                const int64_t n_embd = xn[0], hc = xn[1], T = xn[2], R = w_down->ne[1];
                                float eps = 1e-6f, lo_scale = 1.0f, inj_scale = 1.0f; int32_t hc_inj = 0;
                                std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                                std::memcpy(&hc_inj, &nd.op_params[1], sizeof(int32_t));
                                std::memcpy(&lo_scale, &nd.op_params[2], sizeof(float));
                                std::memcpy(&inj_scale, &nd.op_params[3], sizeof(float));
                                const bool need_wd_g = !imp.is_model_weight(wu_d);
                                const bool need_wi_g = w_inj && !imp.is_model_weight(wu_i);
                                const int64_t x_nel = n_embd * hc * T, wn_nel = n_embd * hc;
                                const int64_t wd_nel = R * hc * n_embd, wi_nel = w_inj ? ((int64_t) hc_inj * hc * n_embd) : 0;
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) x_nel);
                                float * d_gwn = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wn_nel);
                                float * d_gwd = need_wd_g ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wd_nel) : nullptr;
                                float * d_gwi = need_wi_g ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wi_nel) : nullptr;
                                if (d_gx && d_gwn && (!need_wd_g || d_gwd) && (!need_wi_g || d_gwi)) {
                                    amp_hc_down_args a{};
                                    a.x = d_x; a.w_norm = d_wn; a.w_down = d_wd; a.w_inject = d_wi; a.g_out = d_go;
                                    a.gx = d_gx; a.gwn = d_gwn; a.gwd = d_gwd; a.gwi = d_gwi;
                                    a.n_embd = n_embd; a.hc = hc; a.T = T; a.R = R; a.hc_inj = hc_inj;
                                    a.g_out_nel = nel; a.x_ne3 = xn[3];
                                    a.w_down_ne0 = w_down->ne[0];
                                    a.w_inj_ne0 = w_inj ? w_inj->ne[0] : 0; a.w_inj_ne1 = w_inj ? w_inj->ne[1] : 0;
                                    a.eps = eps; a.lo_scale = lo_scale; a.inj_scale = inj_scale;
                                    (void) cudaGetLastError();
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    if (amp_hc_down_bwd_cuda(a, st) == AMP_TAPE_HC_OK) {
                                        accum_gpu_move_or_add(x, x->ne, d_gx, x_nel); d_gx = nullptr;
                                        accum_gpu_move_or_add(w_norm, w_norm->ne, d_gwn, wn_nel); d_gwn = nullptr;
                                        if (d_gwd) { accum_gpu_move_or_add(w_down, w_down->ne, d_gwd, wd_nel); d_gwd = nullptr; }
                                        if (d_gwi) { accum_gpu_move_or_add(w_inj, w_inj->ne, d_gwi, wi_nel); d_gwi = nullptr; }
                                        gpu_handled = true;
                                    }
                                }
                                if (d_gx) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) x_nel);
                                if (d_gwn) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gwn, (size_t) wn_nel);
                                if (d_gwd) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gwd, (size_t) wd_nel);
                                if (d_gwi) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gwi, (size_t) wi_nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_DSV4_HC_UP: {
                        const ggml_tensor * x = nd.src[0], * w_norm = nd.src[1], * dn = nd.src[2], * w_up = nd.src[3];
                        const ggml_tensor * wu_up = w_up ? unwrap_weight_tensor(w_up) : nullptr;
                        const bool want_lin_up = hooks.on_linear && wu_up && imp.is_model_weight(wu_up) &&
                            (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_up->name), wu_up));
                        if (!want_lin_up && x && w_norm && dn && w_up && w_up->type == GGML_TYPE_F32) {
                            int64_t xn[4] = {}, wnn[4] = {}, dnn[4] = {}, wun[4] = {};
                            const float * d_x  = imp.get_gpu_val(x, xn);
                            const float * d_wn = imp.get_gpu_val(w_norm, wnn);
                            const float * d_dn = imp.get_gpu_val(dn, dnn);
                            const float * d_wu = imp.get_gpu_val(w_up, wun);
                            if (d_x && d_wn && d_dn && d_wu &&
                                xn[0] > 0 && xn[1] > 0 && xn[2] > 0 &&
                                wnn[0] == xn[0] && wnn[1] == xn[1] && wnn[2] == 1 && wnn[3] == 1) {
                                const int64_t n_embd = xn[0], hc = xn[1], T = xn[2], R = w_up->ne[0];
                                float out_scale = 1.0f; int32_t hc_inj = 0;
                                std::memcpy(&out_scale, &nd.op_params[0], sizeof(float));
                                std::memcpy(&hc_inj, &nd.op_params[1], sizeof(int32_t));
                                const bool need_wu_g = !imp.is_model_weight(wu_up);
                                const int64_t x_nel = n_embd * hc * T, wn_nel = n_embd * hc;
                                const int64_t dn_nel = (R + hc_inj + hc) * T, wu_nel = R * hc * n_embd;
                                float * d_gx = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) x_nel);
                                float * d_gwn = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wn_nel);
                                float * d_gdn = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) dn_nel);
                                float * d_gwu = need_wu_g ? amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) wu_nel) : nullptr;
                                if (d_gx && d_gwn && d_gdn && (!need_wu_g || d_gwu)) {
                                    amp_hc_up_args a{};
                                    a.x = d_x; a.w_norm = d_wn; a.dn = d_dn; a.w_up = d_wu; a.g_out = d_go;
                                    a.gx = d_gx; a.gwn = d_gwn; a.gdn = d_gdn; a.gwup = d_gwu;
                                    a.n_embd = n_embd; a.hc = hc; a.T = T; a.R = R; a.hc_inj = hc_inj;
                                    a.dn_nel = dn_nel; a.x_ne3 = xn[3]; a.w_up_ne1 = w_up->ne[1];
                                    for (int d = 0; d < 4; ++d) a.out_ne[d] = nd.ne[d];
                                    a.out_scale = out_scale;
                                    (void) cudaGetLastError();
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    if (amp_hc_up_bwd_cuda(a, st) == AMP_TAPE_HC_OK) {
                                        accum_gpu_move_or_add(x, x->ne, d_gx, x_nel); d_gx = nullptr;
                                        accum_gpu_move_or_add(w_norm, w_norm->ne, d_gwn, wn_nel); d_gwn = nullptr;
                                        accum_gpu_move_or_add(dn, dn->ne, d_gdn, dn_nel); d_gdn = nullptr;
                                        if (d_gwu) { accum_gpu_move_or_add(w_up, w_up->ne, d_gwu, wu_nel); d_gwu = nullptr; }
                                        gpu_handled = true;
                                    }
                                }
                                if (d_gx) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gx, (size_t) x_nel);
                                if (d_gwn) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gwn, (size_t) wn_nel);
                                if (d_gdn) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gdn, (size_t) dn_nel);
                                if (d_gwu) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gwu, (size_t) wu_nel);
                            }
                        }
                        break;
                    }
#endif
#if defined(GGML_USE_CUDA) && defined(AMP_HAVE_TAPE_OPS)
                    case GGML_OP_SSM_CONV: {
                        const bool is_tree = (nd.op_params[GGML_TREE1SEQ_CONV_OP_PARAM] == GGML_TREE1SEQ_CONV_MAGIC);
                        const bool is_leaf = (nd.op_params[0] != 0);
                        if (imp.enable_gdn_grad && !is_tree && !is_leaf && nd.src[0] && nd.src[1] &&
                            (amp_tape_ops::amp_tape_ops_gpu_mask() & amp_tape_ops::AMP_TAPE_OPS_GPU_SSM_CONV) != 0u) {
                            const int64_t nc = nd.src[1]->ne[0], ncs = nd.src[0]->ne[0];
                            const int64_t nr = nd.src[0]->ne[1], n_t = nd.ne[1], n_s = nd.ne[2];
                            if (nd.ne[0] == nr && ncs == nc - 1 + n_t && (int64_t) nd.aux_f32.size() == nc * nr) {
                                const int64_t k_nel = nc * nr, gs0_nel = ncs * nr * n_s;
                                float * d_k   = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) k_nel);
                                float * d_gs0 = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) gs0_nel);
                                if (d_k && d_gs0 && amp_polish_gpu_copy_h2d_bytes(nd.aux_f32.data(), d_k, (size_t) k_nel * sizeof(float))) {
                                    (void) cudaGetLastError(); // clear stale CUDA error before S1 launch
                                    cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                    if (amp_tape_ops::amp_ssm_conv_bwd_cuda(d_go, d_k, nc, ncs, nr, n_t, n_s, d_gs0, st) == amp_tape_ops::AMP_TAPE_OPS_OK) {
                                        if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                                        accum_gpu_move_or_add(nd.src[0], nd.src[0]->ne, d_gs0, gs0_nel);
                                        d_gs0 = nullptr;
                                        gpu_handled = true;
                                    }
                                }
                                if (d_k)   amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_k, (size_t) k_nel);
                                if (d_gs0) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gs0, (size_t) gs0_nel);
                            }
                        }
                        break;
                    }
                    case GGML_OP_GATED_DELTA_NET: {
                        const bool is_tree  = (nd.op_params[GGML_TREE1SEQ_GDN_OP_PARAM] == GGML_TREE1SEQ_GDN_MAGIC);
                        const bool has_pref = (nd.op_params[2] > 0);
                        if (imp.enable_gdn_grad && !is_tree && !has_pref &&
                            (amp_tape_ops::amp_tape_ops_gpu_mask() & amp_tape_ops::AMP_TAPE_OPS_GPU_GDN) != 0u &&
                            nd.src[0] && nd.src[1] && nd.src[2] && nd.src[3] && nd.src[4] && nd.src[5]) {
                            int64_t qn[4] = {}, kn[4] = {}, vn[4] = {}, gn[4] = {}, bn[4] = {}, sn[4] = {};
                            const float * d_q = imp.get_gpu_val(nd.src[0], qn);
                            const float * d_k = imp.get_gpu_val(nd.src[1], kn);
                            const float * d_v = imp.get_gpu_val(nd.src[2], vn);
                            const float * d_g = imp.get_gpu_val(nd.src[3], gn);
                            const float * d_b = imp.get_gpu_val(nd.src[4], bn);
                            const float * d_s = imp.get_gpu_val(nd.src[5], sn);
                            if (d_q && d_k && d_v && d_g && d_b && d_s) {
                                const int64_t S_v = vn[0], H = vn[1], T = vn[2], B = vn[3];
                                const int64_t H_q = qn[1], H_k = kn[1], B_q = qn[3], B_k = kn[3], G_d = gn[0];
                                const int64_t attn_elems = S_v * H * T * B;
                                if (S_v > 0 && attn_elems > 0 && attn_elems <= nel &&
                                    qn[0] == S_v && kn[0] == S_v && qn[2] == T && kn[2] == T &&
                                    gn[1] == H && gn[2] == T && gn[3] == B &&
                                    bn[0] == 1 && bn[1] == H && bn[2] == T && bn[3] == B &&
                                    (sn[0] * sn[1] * sn[2] * sn[3]) == S_v * S_v * H * B) {
                                    size_t ws_bytes = 0;
                                    if (amp_tape_ops::amp_gdn_bwd_workspace_bytes(S_v, H, H_q, H_k, T, B, B_q, B_k, G_d, /*ckpt_stride=*/0, &ws_bytes)) {
                                        const int64_t q_nel = qn[0] * qn[1] * qn[2] * qn[3];
                                        const int64_t k_nel = kn[0] * kn[1] * kn[2] * kn[3];
                                        const int64_t v_nel = vn[0] * vn[1] * vn[2] * vn[3];
                                        const int64_t g_nel = gn[0] * gn[1] * gn[2] * gn[3];
                                        const int64_t b_nel = bn[0] * bn[1] * bn[2] * bn[3];
                                        float * d_gq = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) q_nel);
                                        float * d_gk = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) k_nel);
                                        float * d_gv = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) v_nel);
                                        float * d_gg = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) g_nel);
                                        float * d_gb = amp_gpu_grad_pool_acquire(imp.gpu_grad_pool, (size_t) b_nel);
                                        void * d_ws  = (ws_bytes > 0) ? amp_gpu_grad_pool_acquire_bytes(imp.gpu_grad_pool, ws_bytes) : nullptr;
                                        if (d_gq && d_gk && d_gv && d_gg && d_gb && (ws_bytes == 0 || d_ws)) {
                                            (void) cudaGetLastError(); // clear stale CUDA error before S1 launch
                                            cudaStream_t st = static_cast<cudaStream_t>(amp_polish_gpu_stream_ptr());
                                            const auto gst = amp_tape_ops::amp_gdn_bwd_cuda(
                                                d_q, d_k, d_v, d_g, d_b, d_s, d_go,
                                                S_v, H, H_q, H_k, T, B, B_q, B_k, G_d,
                                                d_gq, d_gk, d_gv, d_gg, d_gb, nullptr,
                                                /*ckpt_stride=*/0, d_ws, ws_bytes, st);
                                            if (gst == amp_tape_ops::AMP_TAPE_OPS_OK) {
                                                accum_gpu_move_or_add(nd.src[0], qn, d_gq, q_nel); d_gq = nullptr;
                                                accum_gpu_move_or_add(nd.src[1], kn, d_gk, k_nel); d_gk = nullptr;
                                                accum_gpu_move_or_add(nd.src[2], vn, d_gv, v_nel); d_gv = nullptr;
                                                accum_gpu_move_or_add(nd.src[3], gn, d_gg, g_nel); d_gg = nullptr;
                                                accum_gpu_move_or_add(nd.src[4], bn, d_gb, b_nel); d_gb = nullptr;
                                                gpu_handled = true;
                                            }
                                        }
                                        if (d_gq) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gq, (size_t) q_nel);
                                        if (d_gk) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gk, (size_t) k_nel);
                                        if (d_gv) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gv, (size_t) v_nel);
                                        if (d_gg) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gg, (size_t) g_nel);
                                        if (d_gb) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_gb, (size_t) b_nel);
                                        if (d_ws) amp_gpu_grad_pool_release_bytes(imp.gpu_grad_pool, d_ws, ws_bytes);
                                    }
                                }
                            }
                        }
                        break;
                    }
#endif
                    default:
                        break;
                }

                if (gpu_handled) {
                    if (!d_go_consumed) amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_go, (size_t) d_go_nel);
                    ++imp.gpu_bwd_ops;
                    continue;
                }
            }

            // Fallback to existing exact CPU switch for unsupported/hooked/overflowed op.
            std::vector<float> g_out_fb;
            if (had_gpu_go) {
                g_out_fb = elem_arena.acquire((size_t) d_go_nel);
                if (!amp_polish_gpu_copy_d2h(d_go, g_out_fb.data(), d_go_nel)) {
                    amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_go, (size_t) d_go_nel);
                    if (err_out) *err_out = "GPU-to-host gradient download failed on CPU fallback";
                    return false;
                }
                ++imp.gpu_d2h_syncs;
                amp_gpu_grad_pool_release(imp.gpu_grad_pool, d_go, (size_t) d_go_nel);
                grads[nd.ptr] = std::move(g_out_fb);
            }
            flush_node_srcs_to_host(nd);
            ++imp.cpu_bwd_ops;
        }

        auto git = grads.find(nd.ptr);
        if (git == grads.end() || git->second.empty()) continue;

        std::vector<float> g_out = std::move(git->second);
        grads.erase(git);

        if ((int64_t) g_out.size() != nel) {
            record_drop(nd.op, g_out, nel, "gradient size mismatch in");
            if (imp.strict_unhandled) return false;
            continue;
        }

        bool op_handled = false;
        switch (nd.op) {
            case GGML_OP_ADD: {
                if (hooks.on_bias) {
                    auto emit_add_src = [&](const ggml_tensor * src) {
                        if (!src) return;
                        const ggml_tensor * w = unwrap_weight_tensor(src);
                        const bool is_1d_bias = w && imp.is_model_weight(w) &&
                            w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
                            src->ne[0] == w->ne[0] && src->ne[1] == 1 && src->ne[2] == 1 && src->ne[3] == 1 &&
                            (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16);
                        if (is_1d_bias) {
                            std::unordered_map<const ggml_tensor *, std::vector<float>> tmp_g;
                            accum_broadcast(tmp_g, w, w->ne, g_out.data(), nd.ne, +1.0f, imp.n_threads);
                            const auto it_g = tmp_g.find(w);
                            if (it_g != tmp_g.end() && (int64_t) it_g->second.size() == w->ne[0]) {
                                const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                                imp.any_hook_fired_this_seq = true;
                                hooks.on_bias(wn, w, it_g->second.data(), w->ne[0]);
                            }
                            return;
                        }
                        accum_broadcast(grads, src, src->ne, g_out.data(), nd.ne, +1.0f, imp.n_threads);
                    };
                    emit_add_src(nd.src[0]);
                    emit_add_src(nd.src[1]);
                } else {
                    if (nd.src[0]) accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.ne, +1.0f, imp.n_threads);
                    if (nd.src[1]) accum_broadcast(grads, nd.src[1], nd.src[1]->ne, g_out.data(), nd.ne, +1.0f, imp.n_threads);
                }
                op_handled = (nd.src[0] != nullptr);
                break;
            }
            case GGML_OP_SUB: {
                if (nd.src[0]) accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.ne, +1.0f, imp.n_threads);
                if (nd.src[1]) accum_broadcast(grads, nd.src[1], nd.src[1]->ne, g_out.data(), nd.ne, -1.0f, imp.n_threads);
                op_handled = (nd.src[0] != nullptr);
                break;
            }
            case GGML_OP_SCALE: {
                float s = 1.0f;
                std::memcpy(&s, &nd.op_params[0], sizeof(float));
                if (nd.src[0]) {
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.ne, s, imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_MUL: {
                int64_t n0[4] = {}, n1[4] = {};
                const auto * v0 = imp.get_val(nd.src[0], n0);
                const auto * v1 = imp.get_val(nd.src[1], n1);
                const int64_t s0 = nd.ne[0], s1 = nd.ne[1], s2 = nd.ne[2], s3 = nd.ne[3];
                const int64_t n_rows = (s0 > 0) ? (nel / s0) : 0;
                const bool s0_eq = (n0[0] == s0 && n0[1] == s1 && n0[2] == s2 && n0[3] == s3);
                const bool s1_eq = (n1[0] == s0 && n1[1] == s1 && n1[2] == s2 && n1[3] == s3);
                const bool s0_1d = (n0[0] == s0 && n0[1] == 1 && n0[2] == 1 && n0[3] == 1);
                const bool s1_1d = (n1[0] == s0 && n1[1] == 1 && n1[2] == 1 && n1[3] == 1);

                // Fast path A: [s0, rows] * 1D [s0] (every RMSNorm / LayerNorm weight multiply!)
                if (nd.src[0] && nd.src[1] && v0 && v1 && s0_eq && s1_1d) {
                    const ggml_tensor * w1 = unwrap_weight_tensor(nd.src[1]);
                    const bool is_norm_w1 = ((hooks.on_norm_weight || hooks.on_norm_rows) && w1 && imp.is_model_weight(w1) && ggml_is_vector(w1) && w1->ne[0] == s0);
                    std::vector<float> g0((size_t) nel);
                    std::vector<float> gw((size_t) s0, 0.0f);
                    const float * x0p = v0->data();
                    const float * w1p = v1->data();
                    const float * gop = g_out.data();
                    bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                    if (imp.use_cuda && nel >= 262144LL) {
                        gpu_ok = amp_yaqa_cuda_mul_1d_bwd(x0p, w1p, gop, n_rows, s0, g0.data(), gw.data());
                    }
#endif
                    if (!gpu_ok) {
                        const int use_t = (imp.n_threads > 1 && nel >= 262144LL) ? std::min<int>(imp.n_threads, (int) std::max<int64_t>(1, n_rows / 16)) : 1;
                        if (use_t <= 1) {
                            for (int64_t r = 0; r < n_rows; ++r) {
                                const size_t base = (size_t) r * (size_t) s0;
                                for (int64_t c = 0; c < s0; ++c) {
                                    const float go = gop[base + (size_t) c];
                                    g0[base + (size_t) c] = go * w1p[c];
                                    gw[(size_t) c] += go * x0p[base + (size_t) c];
                                }
                            }
                        } else {
                            std::vector<std::vector<float>> gw_part((size_t) use_t, std::vector<float>((size_t) s0, 0.0f));
                            std::vector<std::thread> workers;
                            workers.reserve((size_t) use_t);
                            for (int tid = 0; tid < use_t; ++tid) {
                                const int64_t r0 = (n_rows * tid) / use_t;
                                const int64_t r1 = (n_rows * (tid + 1)) / use_t;
                                workers.emplace_back([&, tid, r0, r1]() {
                                    float * l_gw = gw_part[(size_t) tid].data();
                                    float * d_g0 = g0.data();
                                    for (int64_t r = r0; r < r1; ++r) {
                                        const size_t base = (size_t) r * (size_t) s0;
                                        for (int64_t c = 0; c < s0; ++c) {
                                            const float go = gop[base + (size_t) c];
                                            d_g0[base + (size_t) c] = go * w1p[c];
                                            l_gw[c] += go * x0p[base + (size_t) c];
                                        }
                                    }
                                });
                            }
                            for (auto & th : workers) th.join();
                            for (int tid = 0; tid < use_t; ++tid) {
                                const float * l_gw = gw_part[(size_t) tid].data();
                                for (int64_t c = 0; c < s0; ++c) gw[(size_t) c] += l_gw[c];
                            }
                        }
                    }
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(g0), imp.n_threads);
                    if (is_norm_w1) {
                        const std::string wn = GraphInspector::canonical_tensor_name(w1->name);
                        if (hooks.on_norm_rows && wn.find("norm") != std::string::npos) {
                            imp.any_hook_fired_this_seq = true;
                            hooks.on_norm_rows(wn, w1, x0p, gop, n_rows, s0);
                        } else if (hooks.on_norm_weight) {
                            imp.any_hook_fired_this_seq = true;
                            hooks.on_norm_weight(wn, w1, gw.data(), w1->ne[0]);
                        }
                    } else {
                        accum_broadcast(grads, nd.src[1], nd.src[1]->ne, gw.data(), n1, 1.0f, imp.n_threads);
                    }
                    op_handled = true;
                    break;
                }
                // Fast path B: identical shapes (e.g. SwiGLU gate * up)
                if (nd.src[0] && nd.src[1] && v0 && v1 && s0_eq && s1_eq) {
                    std::vector<float> g0((size_t) nel), g1((size_t) nel);
                    const float * p0 = v0->data(), * p1 = v1->data(), * gop = g_out.data();
                    bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                    if (imp.use_cuda && nel >= 262144LL) {
                        gpu_ok = amp_yaqa_cuda_mul_eq_bwd(p0, p1, gop, nel, g0.data(), g1.data());
                    }
#endif
                    if (!gpu_ok) {
                        parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                            float * d0 = g0.data(), * d1 = g1.data();
                            for (int64_t i = i0; i < i1; ++i) {
                                const float go = gop[i];
                                d0[i] = go * p1[i];
                                d1[i] = go * p0[i];
                            }
                        });
                    }
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(g0), imp.n_threads);
                    accum_move_or_add(grads, nd.src[1], nd.src[1]->ne, std::move(g1), imp.n_threads);
                    op_handled = true;
                    break;
                }
                // General fallback (arbitrary broadcast)
                bool did0 = (!nd.src[0]), did1 = (!nd.src[1]);
                if (nd.src[0] && v1) {
                    std::vector<float> g0((size_t) nel);
                    if (s1_eq) {
                        const float * p1 = v1->data(), * gop = g_out.data();
                        parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                            float * d0 = g0.data();
                            for (int64_t i = i0; i < i1; ++i) d0[i] = gop[i] * p1[i];
                        });
                    } else if (s1_1d) {
                        const float * p1 = v1->data(), * gop = g_out.data();
                        parallel_for_range(imp.n_threads, n_rows, 512LL, [&](int64_t r0, int64_t r1) {
                            float * d0 = g0.data();
                            for (int64_t r = r0; r < r1; ++r) {
                                const size_t base = (size_t) r * (size_t) s0;
                                for (int64_t c = 0; c < s0; ++c) d0[base + (size_t) c] = gop[base + (size_t) c] * p1[c];
                            }
                        });
                    } else {
                        for (int64_t i3 = 0; i3 < s3; ++i3)
                            for (int64_t i2 = 0; i2 < s2; ++i2)
                                for (int64_t i1 = 0; i1 < s1; ++i1)
                                    for (int64_t i0 = 0; i0 < s0; ++i0) {
                                        const size_t p = (size_t) (((i3 * s2 + i2) * s1 + i1) * s0 + i0);
                                        g0[p] = g_out[p] * eval_broadcast_val(*v1, n1, i0, i1, i2, i3);
                                    }
                    }
                    const ggml_tensor * w0 = unwrap_weight_tensor(nd.src[0]);
                    if (hooks.on_norm_weight && w0 && imp.is_model_weight(w0) && w0->ne[1] == 1 && w0->ne[2] == 1) {
                        std::unordered_map<const ggml_tensor *, std::vector<float>> tmp_g;
                        accum_broadcast(tmp_g, w0, w0->ne, g0.data(), nd.ne, 1.0f);
                        const std::string wn = GraphInspector::canonical_tensor_name(w0->name);
                        imp.any_hook_fired_this_seq = true;
                        hooks.on_norm_weight(wn, w0, tmp_g[w0].data(), w0->ne[0]);
                    } else if (s0_eq) {
                        accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(g0), imp.n_threads);
                    } else {
                        accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g0.data(), nd.ne, 1.0f, imp.n_threads);
                    }
                    did0 = true;
                }
                if (nd.src[1] && v0) {
                    std::vector<float> g1((size_t) nel);
                    if (s0_eq) {
                        const float * p0 = v0->data(), * gop = g_out.data();
                        parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                            float * d1 = g1.data();
                            for (int64_t i = i0; i < i1; ++i) d1[i] = gop[i] * p0[i];
                        });
                    } else if (s0_1d) {
                        const float * p0 = v0->data(), * gop = g_out.data();
                        parallel_for_range(imp.n_threads, n_rows, 512LL, [&](int64_t r0, int64_t r1) {
                            float * d1 = g1.data();
                            for (int64_t r = r0; r < r1; ++r) {
                                const size_t base = (size_t) r * (size_t) s0;
                                for (int64_t c = 0; c < s0; ++c) d1[base + (size_t) c] = gop[base + (size_t) c] * p0[c];
                            }
                        });
                    } else {
                        for (int64_t i3 = 0; i3 < s3; ++i3)
                            for (int64_t i2 = 0; i2 < s2; ++i2)
                                for (int64_t i1 = 0; i1 < s1; ++i1)
                                    for (int64_t i0 = 0; i0 < s0; ++i0) {
                                        const size_t p = (size_t) (((i3 * s2 + i2) * s1 + i1) * s0 + i0);
                                        g1[p] = g_out[p] * eval_broadcast_val(*v0, n0, i0, i1, i2, i3);
                                    }
                    }
                    const ggml_tensor * w1 = unwrap_weight_tensor(nd.src[1]);
                    if (hooks.on_norm_weight && w1 && imp.is_model_weight(w1) && w1->ne[1] == 1 && w1->ne[2] == 1) {
                        std::unordered_map<const ggml_tensor *, std::vector<float>> tmp_g;
                        accum_broadcast(tmp_g, w1, w1->ne, g1.data(), nd.ne, 1.0f);
                        const std::string wn = GraphInspector::canonical_tensor_name(w1->name);
                        imp.any_hook_fired_this_seq = true;
                        hooks.on_norm_weight(wn, w1, tmp_g[w1].data(), w1->ne[0]);
                    } else if (s1_eq) {
                        accum_move_or_add(grads, nd.src[1], nd.src[1]->ne, std::move(g1), imp.n_threads);
                    } else {
                        accum_broadcast(grads, nd.src[1], nd.src[1]->ne, g1.data(), nd.ne, 1.0f, imp.n_threads);
                    }
                    did1 = true;
                }
                op_handled = did0 && did1;
                break;
            }
            case GGML_OP_DIV: {
                int64_t n0[4] = {}, n1[4] = {};
                const auto * v0 = imp.get_val(nd.src[0], n0);
                const auto * v1 = imp.get_val(nd.src[1], n1);
                if (nd.src[0] && nd.src[1] && v0 && v1) {
                    const int64_t s0 = nd.ne[0], s1 = nd.ne[1], s2 = nd.ne[2], s3 = nd.ne[3];
                    std::vector<float> g0((size_t) nel), g1((size_t) nel);
                    for (int64_t i3 = 0; i3 < s3; ++i3)
                        for (int64_t i2 = 0; i2 < s2; ++i2)
                            for (int64_t i1 = 0; i1 < s1; ++i1)
                                for (int64_t i0 = 0; i0 < s0; ++i0) {
                                    const size_t p = (size_t) (((i3 * s2 + i2) * s1 + i1) * s0 + i0);
                                    const double a = (double) eval_broadcast_val(*v0, n0, i0, i1, i2, i3);
                                    const double b = (double) eval_broadcast_val(*v1, n1, i0, i1, i2, i3);
                                    const double inv_b = (b != 0.0 && std::isfinite(b)) ? (1.0 / b) : 0.0;
                                    const double go = (double) g_out[p];
                                    g0[p] = (float) (go * inv_b);
                                    g1[p] = (float) (-go * a * inv_b * inv_b);
                                }
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g0.data(), nd.ne, 1.0f, imp.n_threads);
                    accum_broadcast(grads, nd.src[1], nd.src[1]->ne, g1.data(), nd.ne, 1.0f, imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_RMS_NORM: {
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    float eps = 1e-6f;
                    std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                    const int64_t K = nd.ne[0];
                    const int64_t n_rows = nel / K;
                    std::vector<float> gx((size_t) nel);
                    bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                    if (imp.use_cuda && nel >= 262144LL) {
                        gpu_ok = amp_yaqa_cuda_rms_norm_bwd(xv->data(), g_out.data(), n_rows, K, eps, gx.data());
                    }
#endif
                    if (!gpu_ok) {
                        parallel_for_range(imp.n_threads, n_rows, (nel >= 262144LL ? 64LL : n_rows + 1), [&](int64_t r0, int64_t r1) {
                            for (int64_t r = r0; r < r1; ++r) {
                                const float * xr = xv->data() + (size_t) r * (size_t) K;
                                const float * gr = g_out.data() + (size_t) r * (size_t) K;
                                float *       dx = gx.data() + (size_t) r * (size_t) K;
                                double s2 = 0.0, dot = 0.0;
                                for (int64_t c = 0; c < K; ++c) {
                                    s2  += (double) xr[c] * (double) xr[c];
                                    dot += (double) gr[c] * (double) xr[c];
                                }
                                const double inv_rms = 1.0 / std::sqrt(s2 / (double) K + (double) eps);
                                const double coef    = (inv_rms * inv_rms * inv_rms) * dot / (double) K;
                                for (int64_t c = 0; c < K; ++c) {
                                    dx[c] = (float) (inv_rms * (double) gr[c] - coef * (double) xr[c]);
                                }
                            }
                        });
                    }
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_NORM: {
                if (!imp.m5_ops && !imp.polish_mode) {
                    record_drop(nd.op, g_out, nel, "unhandled op");
                    if (imp.strict_unhandled) {
                        if (err_out) *err_out = amp_tape_strict_drop_msg(ggml_op_name(nd.op), "unhandled op");
                        return false;
                    }
                    break;
                }
                // LayerNorm (mean + variance, no weight: weight and bias are separate MUL / ADD nodes). Needed by the
                // NemoChonk sparse-attention indexer (indexer_q_norm / indexer_k_norm are LLM_NORM with bias).
                // y = (x - mu) * inv_std,  inv_std = 1 / sqrt(var + eps);  dx = inv_std * (g - mean(g) - y * mean(g * y)).
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    float eps = 1e-5f;
                    std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                    const int64_t K = nd.ne[0];
                    const int64_t n_rows = nel / K;
                    std::vector<float> gx((size_t) nel);
                    parallel_for_range(imp.n_threads, n_rows, (nel >= 262144LL ? 64LL : n_rows + 1), [&](int64_t r0, int64_t r1) {
                        for (int64_t r = r0; r < r1; ++r) {
                            const float * xr = xv->data() + (size_t) r * (size_t) K;
                            const float * gr = g_out.data() + (size_t) r * (size_t) K;
                            float *       dx = gx.data() + (size_t) r * (size_t) K;
                            double sx = 0.0;
                            for (int64_t c = 0; c < K; ++c) sx += (double) xr[c];
                            const double mu = sx / (double) K;
                            double sv = 0.0, sg = 0.0;
                            for (int64_t c = 0; c < K; ++c) {
                                const double d = (double) xr[c] - mu;
                                sv += d * d;
                                sg += (double) gr[c];
                            }
                            const double inv = 1.0 / std::sqrt(sv / (double) K + (double) eps);
                            double sgy = 0.0;
                            for (int64_t c = 0; c < K; ++c) sgy += (double) gr[c] * (((double) xr[c] - mu) * inv);
                            const double mg = sg / (double) K, mgy = sgy / (double) K;
                            for (int64_t c = 0; c < K; ++c) {
                                const double y = ((double) xr[c] - mu) * inv;
                                dx[c] = (float) (inv * ((double) gr[c] - mg - y * mgy));
                            }
                        }
                    });
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_UNARY: {
                const auto uop = (ggml_unary_op) nd.op_params[0];
                if (uop == GGML_UNARY_OP_NEG && nd.src[0]) {
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.ne, -1.0f, imp.n_threads);
                    op_handled = true;
                    break;
                }
                if (uop == GGML_UNARY_OP_SGN || uop == GGML_UNARY_OP_STEP ||
                    uop == GGML_UNARY_OP_FLOOR || uop == GGML_UNARY_OP_CEIL ||
                    uop == GGML_UNARY_OP_ROUND || uop == GGML_UNARY_OP_TRUNC) {
                    // Piecewise-constant operations have zero derivative almost everywhere.
                    op_handled = (nd.src[0] != nullptr);
                    break;
                }
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                const bool known_uop = (
                    uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
                    uop == GGML_UNARY_OP_GELU_ERF || uop == GGML_UNARY_OP_GELU_QUICK ||
                    uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_TANH ||
                    uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_ELU ||
                    uop == GGML_UNARY_OP_ABS || uop == GGML_UNARY_OP_EXP ||
                    uop == GGML_UNARY_OP_EXPM1 || uop == GGML_UNARY_OP_SOFTPLUS ||
                    uop == GGML_UNARY_OP_HARDSIGMOID || uop == GGML_UNARY_OP_HARDSWISH);
                if (known_uop && nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    std::vector<float> gx((size_t) nel);
                    parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                        const float * xp = xv->data(), * gop = g_out.data();
                        float * dp = gx.data();
                        for (int64_t i = i0; i < i1; ++i) {
                            const float x = xp[i];
                            float d = 0.0f;
                            if (uop == GGML_UNARY_OP_SILU)          d = silu_deriv_f(x);
                            else if (uop == GGML_UNARY_OP_GELU)     d = gelu_deriv_f(x);
                            else if (uop == GGML_UNARY_OP_GELU_ERF) {
                                constexpr float inv_sqrt2 = 0.70710678118654752440f;
                                constexpr float inv_sqrt2pi = 0.39894228040143267794f;
                                d = 0.5f * (1.0f + std::erf(x * inv_sqrt2)) + x * inv_sqrt2pi * std::exp(-0.5f * x * x);
                            } else if (uop == GGML_UNARY_OP_GELU_QUICK) {
                                const float s = 1.0f / (1.0f + std::exp(-std::clamp(1.702f * x, -40.0f, 40.0f)));
                                d = s * (1.0f + 1.702f * x * (1.0f - s));
                            } else if (uop == GGML_UNARY_OP_SIGMOID) {
                                const float s = 1.0f / (1.0f + std::exp(-std::clamp(x, -40.0f, 40.0f)));
                                d = s * (1.0f - s);
                            } else if (uop == GGML_UNARY_OP_TANH) {
                                const float t = std::tanh(x);
                                d = 1.0f - t * t;
                            } else if (uop == GGML_UNARY_OP_RELU) {
                                d = (x > 0.0f) ? 1.0f : 0.0f;
                            } else if (uop == GGML_UNARY_OP_ELU) {
                                d = (x > 0.0f) ? 1.0f : std::exp(std::clamp(x, -40.0f, 20.0f));
                            } else if (uop == GGML_UNARY_OP_ABS) {
                                d = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
                            } else if (uop == GGML_UNARY_OP_EXP || uop == GGML_UNARY_OP_EXPM1) {
                                d = std::exp(std::clamp(x, -40.0f, 20.0f));
                            } else if (uop == GGML_UNARY_OP_SOFTPLUS) {
                                d = (x > 20.0f) ? 1.0f : (1.0f / (1.0f + std::exp(-std::clamp(x, -40.0f, 40.0f))));
                            } else if (uop == GGML_UNARY_OP_HARDSIGMOID) {
                                d = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
                            } else if (uop == GGML_UNARY_OP_HARDSWISH) {
                                d = (x <= -3.0f) ? 0.0f : ((x >= 3.0f) ? 1.0f : ((2.0f * x + 3.0f) / 6.0f));
                            }
                            dp[i] = gop[i] * d;
                        }
                    });
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_CLAMP: {
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    float cmin = 0.0f, cmax = 0.0f;
                    std::memcpy(&cmin, &nd.op_params[0], sizeof(float));
                    std::memcpy(&cmax, &nd.op_params[1], sizeof(float));
                    std::vector<float> gx((size_t) nel);
                    parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                        for (int64_t i = i0; i < i1; ++i) {
                            const float x = (*xv)[(size_t) i];
                            gx[(size_t) i] = (x > cmin && x < cmax) ? g_out[(size_t) i] : 0.0f;
                        }
                    });
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_TOP_K_MASK: {
                // Discrete 0/-inf attention mask selection (e.g. sparse attention when n_kv > 2048): exact stop-grad.
                op_handled = true;
                break;
            }
            case GGML_OP_SQR: {
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    std::vector<float> gx = elem_arena.acquire((size_t) nel);
                    bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                    if (imp.use_cuda && nel >= 32768LL) {
                        gpu_ok = amp_polish_cuda_sqr_bwd(xv->data(), g_out.data(), nel, gx.data());
                    }
#endif
                    if (!gpu_ok) {
                        parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                            for (int64_t i = i0; i < i1; ++i) gx[(size_t) i] = g_out[(size_t) i] * 2.0f * (*xv)[(size_t) i];
                        });
                    }
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                } else if (nd.src[0]) {
                    // Keep CUDA fusion ON: when ggml_cuda_op_relu_sqr fuses UNARY(RELU)+SQR, recover relu(x)
                    // directly from pre-ReLU input (exact) or sqrt(max(0, sqr_out)) without GGML_CUDA_DISABLE_FUSION=1.
                    auto rit = imp.ptr_to_idx.find(nd.src[0]);
                    if (rit != imp.ptr_to_idx.end()) {
                        const auto & rnd = imp.nodes[rit->second];
                        if (rnd.op == GGML_OP_UNARY && rnd.op_params[0] == (int32_t) GGML_UNARY_OP_RELU) {
                            int64_t pn[4] = {};
                            const auto * pv = imp.get_val(rnd.src[0], pn);
                            if (pv && (int64_t) pv->size() == nel) {
                                std::vector<float> gx = elem_arena.acquire((size_t) nel);
                                bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                                if (imp.use_cuda && nel >= 32768LL) {
                                    gpu_ok = amp_polish_cuda_relu2_bwd(pv->data(), g_out.data(), nel, gx.data());
                                }
#endif
                                if (!gpu_ok) {
                                    parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                                        for (int64_t i = i0; i < i1; ++i) {
                                            const float r = std::max(0.0f, (*pv)[(size_t) i]);
                                            gx[(size_t) i] = g_out[(size_t) i] * 2.0f * r;
                                        }
                                    });
                                }
                                accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                                op_handled = true;
                            } else if (nd.has_val && (int64_t) nd.val_f32.size() == nel) {
                                std::vector<float> gx = elem_arena.acquire((size_t) nel);
                                parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                                    for (int64_t i = i0; i < i1; ++i) {
                                        const float z = nd.val_f32[(size_t) i];
                                        gx[(size_t) i] = (z > 0.0f) ? (g_out[(size_t) i] * 2.0f * std::sqrt(z)) : 0.0f;
                                    }
                                });
                                accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                                op_handled = true;
                            }
                        }
                    }
                }
                break;
            }
            case GGML_OP_SQRT: {
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    std::vector<float> gx((size_t) nel);
                    parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                        for (int64_t i = i0; i < i1; ++i) {
                            const float x = (*xv)[(size_t) i];
                            gx[(size_t) i] = (x > 0.0f) ? (g_out[(size_t) i] * (0.5f / std::sqrt(x))) : 0.0f;
                        }
                    });
                    accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_SUM_ROWS:
            case GGML_OP_MEAN: {
                if (nd.src[0] && nd.ne[0] == 1 &&
                    nd.ne[1] == nd.src[0]->ne[1] && nd.ne[2] == nd.src[0]->ne[2] && nd.ne[3] == nd.src[0]->ne[3]) {
                    const int64_t K = nd.src[0]->ne[0];
                    const int64_t nr = nel;
                    if (K > 0 && nr > 0) {
                        const float factor = (nd.op == GGML_OP_MEAN) ? (1.0f / (float) K) : 1.0f;
                        std::vector<float> gx((size_t) nr * (size_t) K);
                        parallel_for_range(imp.n_threads, nr, 512LL, [&](int64_t r0, int64_t r1) {
                            for (int64_t r = r0; r < r1; ++r) {
                                const float v = g_out[(size_t) r] * factor;
                                float * dst = gx.data() + (size_t) r * (size_t) K;
                                for (int64_t c = 0; c < K; ++c) dst[c] = v;
                            }
                        });
                        accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_GLU: {
                const auto gop = (ggml_glu_op) nd.op_params[0];
                const bool swapped = (nd.op_params[1] != 0);
                float glu_alpha = 1.702f, glu_limit = 0.0f;
                std::memcpy(&glu_alpha, &nd.op_params[2], sizeof(float));
                std::memcpy(&glu_limit, &nd.op_params[3], sizeof(float));
                auto eval_glu_deriv = [&](float a, float b, float go, float & dgp, float & dup) {
                    if (gop == GGML_GLU_OP_SWIGLU_CLAMP) {
                        const float ga = std::min(a, glu_limit);
                        const float ub = std::clamp(b, -glu_limit, glu_limit);
                        const float fa = silu_f(ga);
                        const float dfa = (a < glu_limit) ? silu_deriv_f(ga) : 0.0f;
                        dup = (b > -glu_limit && b < glu_limit) ? (go * fa) : 0.0f;
                        dgp = go * ub * dfa;
                    } else if (gop == GGML_GLU_OP_SWIGLU_OAI) {
                        const float ga = std::min(a, glu_limit);
                        const float ub = std::clamp(b, -glu_limit, glu_limit);
                        const float ac = std::clamp(glu_alpha * ga, -40.0f, 40.0f);
                        const float s  = 1.0f / (1.0f + std::exp(-ac));
                        const float fa = ga * s;
                        const float dfa = (a < glu_limit) ? (s * (1.0f + glu_alpha * ga * (1.0f - s))) : 0.0f;
                        dup = (b > -glu_limit && b < glu_limit) ? (go * fa) : 0.0f;
                        dgp = go * (ub + 1.0f) * dfa;
                    } else if (gop == GGML_GLU_OP_GEGLU) {
                        dup = go * gelu_f(a);
                        dgp = go * b * gelu_deriv_f(a);
                    } else if (gop == GGML_GLU_OP_GEGLU_ERF) {
                        constexpr float inv_sqrt2 = 0.70710678118654752440f;
                        constexpr float inv_sqrt2pi = 0.39894228040143267794f;
                        const float erf_v = std::erf(a * inv_sqrt2);
                        const float fa = 0.5f * a * (1.0f + erf_v);
                        const float dfa = 0.5f * (1.0f + erf_v) + a * inv_sqrt2pi * std::exp(-0.5f * a * a);
                        dup = go * fa;
                        dgp = go * b * dfa;
                    } else if (gop == GGML_GLU_OP_GEGLU_QUICK) {
                        const float s = 1.0f / (1.0f + std::exp(-std::clamp(1.702f * a, -40.0f, 40.0f)));
                        dup = go * (a * s);
                        dgp = go * b * (s * (1.0f + 1.702f * a * (1.0f - s)));
                    } else if (gop == GGML_GLU_OP_REGLU) {
                        dup = go * std::max(0.0f, a);
                        dgp = go * b * ((a > 0.0f) ? 1.0f : 0.0f);
                    } else {
                        dup = go * silu_f(a);
                        dgp = go * b * silu_deriv_f(a);
                    }
                };
                if (nd.src[0] && nd.src[1]) {
                    const ggml_tensor * g_t = swapped ? nd.src[1] : nd.src[0];
                    const ggml_tensor * u_t = swapped ? nd.src[0] : nd.src[1];
                    int64_t gn[4] = {}, un[4] = {};
                    const auto * gv = imp.get_val(g_t, gn);
                    const auto * uv = imp.get_val(u_t, un);
                    if (gv && uv && (int64_t) gv->size() == nel && (int64_t) uv->size() == nel) {
                        std::vector<float> gg = elem_arena.acquire((size_t) nel);
                        std::vector<float> gu = elem_arena.acquire((size_t) nel);
                        bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                        if (imp.use_cuda && nel >= 262144LL) {
                            gpu_ok = amp_yaqa_cuda_glu_split_bwd(gv->data(), uv->data(), g_out.data(), nel, (int) gop, gg.data(), gu.data(), glu_alpha, glu_limit);
                        } else if (imp.use_cuda && nel >= 32768LL) {
                            gpu_ok = amp_polish_cuda_glu_bwd((int) gop, gv->data(), uv->data(), g_out.data(), nel, glu_alpha, glu_limit, gg.data(), gu.data());
                        }
#endif
                        if (!gpu_ok) {
                            parallel_for_range(imp.n_threads, nel, 262144LL, [&](int64_t i0, int64_t i1) {
                                const float * gvp = gv->data(), * uvp = uv->data(), * gop_d = g_out.data();
                                float * dgp = gg.data(), * dup = gu.data();
                                for (int64_t i = i0; i < i1; ++i) {
                                    eval_glu_deriv(gvp[i], uvp[i], gop_d[i], dgp[i], dup[i]);
                                }
                            });
                        }
                        accum_move_or_add(grads, g_t, g_t->ne, std::move(gg), imp.n_threads);
                        accum_move_or_add(grads, u_t, u_t->ne, std::move(gu), imp.n_threads);
                        op_handled = true;
                    }
                } else if (nd.src[0] && !nd.src[1]) {
                    int64_t xn[4] = {};
                    const auto * xv = imp.get_val(nd.src[0], xn);
                    const int64_t H = nd.ne[0];
                    const int64_t n_rows = (H > 0) ? (nel / H) : 0;
                    if (xv && xn[0] == 2 * H && (int64_t) xv->size() == 2 * nel) {
                        std::vector<float> gx((size_t) (2 * nel), 0.0f);
                        parallel_for_range(imp.n_threads, n_rows, (nel >= 262144LL ? 64LL : n_rows + 1), [&](int64_t r0, int64_t r1) {
                            for (int64_t r = r0; r < r1; ++r) {
                                const float * xr  = xv->data() + (size_t) r * (size_t) (2 * H);
                                const float * gor = g_out.data() + (size_t) r * (size_t) H;
                                float *       gxr = gx.data() + (size_t) r * (size_t) (2 * H);
                                const float * ga = swapped ? (xr + H) : xr;
                                const float * ub = swapped ? xr : (xr + H);
                                float *       dg = swapped ? (gxr + H) : gxr;
                                float *       du = swapped ? gxr : (gxr + H);
                                for (int64_t c = 0; c < H; ++c) {
                                    eval_glu_deriv(ga[c], ub[c], gor[c], dg[c], du[c]);
                                }
                            }
                        });
                        accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_MUL_MAT: {
                const ggml_tensor * w = unwrap_weight_tensor(nd.src[0]);
                const ggml_tensor * x = nd.src[1];
                if (w && x && imp.is_model_weight(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
                    nd.src[0]->ne[0] == w->ne[0] && nd.src[0]->ne[1] == w->ne[1]) {
                    const int64_t K = w->ne[0];
                    const int64_t M = w->ne[1];
                    const int64_t T = nd.ne[1] * nd.ne[2] * nd.ne[3];
                    if (nd.ne[0] == M && T > 0 && K > 0 && K == x->ne[0] &&
                        T == (x->ne[1] * x->ne[2] * x->ne[3])) {
                        const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                        const bool want_lin_y = hooks.on_linear && (!imp.need_linear_y_fn || imp.need_linear_y_fn(wn, w));
                        if (want_lin_y && (size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                        if (want_lin_y) {
                            const float * x_ptr = nullptr;
                            const float * y_ptr = nullptr;
                            if (!imp.need_linear_y_fn) {
                                int64_t xn[4] = {};
                                const auto * xv = imp.get_val(x, xn);
                                if (xv && (int64_t) xv->size() == T * K) x_ptr = xv->data();
                                if (!x_ptr) {
                                    record_drop(nd.op, g_out, nel, "missing activation x for on_linear in");
                                    if (imp.strict_unhandled) {
                                        if (err_out) *err_out = "missing input activation X for " + wn;
                                        return false;
                                    }
                                }
                                if (nd.has_val && (int64_t) nd.val_f32.size() == T * M) y_ptr = nd.val_f32.data();
                            } else {
                                int64_t yn[4] = {};
                                const auto * yv = imp.get_val(nd.ptr, yn);
                                if (yv && (int64_t) yv->size() == T * M) y_ptr = yv->data();
                                if (!y_ptr) {
                                    record_drop(nd.op, g_out, nel, "missing requested forward Y activation in");
                                    if (err_out) *err_out = "missing requested forward Y activation for " + wn;
                                    return false;
                                }
                            }
                            if (imp.need_linear_y_fn || x_ptr != nullptr) {
                                const auto ht0 = std::chrono::steady_clock::now();
                                imp.any_hook_fired_this_seq = true;
                                hooks.on_linear(wn, w, x_ptr, y_ptr, g_out.data(), T, M, K);
                                imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                            }
                        }

                        G_in_tmp.assign((size_t) T * (size_t) K, 0.0f);
                        bool mm_done = false;
                        ggml_backend_buffer_t w_buf = tensor_backing_buffer(w);
                        (void) w_buf; // read only in CUDA builds
#ifdef GGML_USE_CUDA
                        if (imp.use_cuda && (int64_t) T * M * K >= 65536LL) {
                            const auto gt0 = std::chrono::steady_clock::now();
                            if (w->data && w_buf &&
                                (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F16 ||
                                 w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32 ||
                                 w->type == GGML_TYPE_MXFP4 ||
                                 w->type == GGML_TYPE_S4G64 || ai4_v3_is_slab16_decode_type(w->type) ||
                                 ggml_is_aitvl(w->type))) {
                                mm_done = amp_yaqa_cuda_direct_mul_mat_bwd(
                                    (int) w->type, w->data, g_out.data(), T, M, K, G_in_tmp.data());
                                if (mm_done) ++imp.gpu_direct_hits;
                            }
                            if (!mm_done && imp.row_mul_fn && (ai4_v3_is_slab16_decode_type(w->type) || w->type == GGML_TYPE_S4G64 || ggml_is_aitvl(w->type))) {
                                const float * rmul = imp.row_mul_fn(wn, M);
                                if (amp_yaqa_cuda_wcache_has(w)) {
                                    mm_done = amp_yaqa_cuda_wcache_mul_mat_bwd(
                                        w, g_out.data(), rmul, T, M, K, G_in_tmp.data());
                                    if (mm_done) ++imp.gpu_wcache_hits;
                                }
                            }
                            if (mm_done) {
                                imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                            }
                        }
#endif
                        if (!mm_done) {
                            imp.cpu_mm_deq_fallbacks.fetch_add(1, std::memory_order_relaxed);
                            const auto dt0 = std::chrono::steady_clock::now();
                            const bool deq_ok = dequantize_weight_rows_f32(w, 0, M, 0, W_tmp, imp.n_threads);
                            imp.ms_mulmat_deq += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                            if (deq_ok) {
                                const auto gt0 = std::chrono::steady_clock::now();
                                bool gpu_ok = false;
#ifdef GGML_USE_CUDA
                                if (imp.use_cuda && (int64_t) T * M * K >= 65536LL) {
                                    if (imp.row_mul_fn && (ai4_v3_is_slab16_decode_type(w->type) || w->type == GGML_TYPE_S4G64 || ggml_is_aitvl(w->type)) && imp.seq_call_count == 1) {
                                        (void) amp_yaqa_cuda_wcache_put_f32_as_fp16(w, W_tmp.data(), M, K);
                                    }
                                    gpu_ok = amp_yaqa_cuda_gemm_nn(g_out.data(), T, M, W_tmp.data(), K, G_in_tmp.data(), false);
                                }
#endif
                                if (!gpu_ok) {
                                    imp.cpu_mm_gemm_fallbacks.fetch_add(1, std::memory_order_relaxed);
                                    matmul_cpu_nn(g_out.data(), T, M, W_tmp.data(), K, G_in_tmp.data(), false, imp.n_threads);
                                }
                                imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                                mm_done = true;
                            }
                        }
                        if (mm_done) {
                            if (hooks.on_input_scale_grad) {
                                auto xit = imp.ptr_to_idx.find(x);
                                if (xit != imp.ptr_to_idx.end() && xit->second < imp.used_mask.size()) {
                                    imp.used_mask[xit->second] |= Impl::CAP_NEED_VAL;
                                }
                                int64_t xn_suh[4] = {};
                                const auto * xv_suh = imp.get_val(x, xn_suh);
                                if (xv_suh && (int64_t) xv_suh->size() == T * K) {
                                    const auto ht0 = std::chrono::steady_clock::now();
                                    imp.any_hook_fired_this_seq = true;
                                    hooks.on_input_scale_grad(wn, w, xv_suh->data(), G_in_tmp.data(), T, M, K);
                                    imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                                }
                            }
                            accum_broadcast(grads, x, x->ne, G_in_tmp.data(), x->ne, 1.0f, imp.n_threads);
                            op_handled = true;
                        }
                    }
                } else if (nd.src[0] && nd.src[1]) {
                    // General activation x activation (or 3D/4D batched weight/head matmul) VJP:
                    // dst[i, j, b2, b3] = sum_k A[k, i, b2/r2, b3/r3] * B[k, j, b2, b3]
                    const ggml_tensor * a = nd.src[0];
                    const ggml_tensor * b = nd.src[1];
                    int64_t an[4] = {}, bn[4] = {};
                    const auto * av = imp.get_val(a, an);
                    const auto * bv = imp.get_val(b, bn);
                    const int64_t K = a->ne[0], M = a->ne[1], N = b->ne[1];
                    const int64_t ne02 = std::max<int64_t>(1, a->ne[2]), ne03 = std::max<int64_t>(1, a->ne[3]);
                    const int64_t ne12 = std::max<int64_t>(1, b->ne[2]), ne13 = std::max<int64_t>(1, b->ne[3]);
                    const bool is_w0 = (w && imp.is_model_weight(w));
                    if (K > 0 && M > 0 && N > 0 && K == b->ne[0] &&
                        nd.ne[0] == M && nd.ne[1] == N && nd.ne[2] == ne12 && nd.ne[3] == ne13 &&
                        (ne12 % ne02) == 0 && (ne13 % ne03) == 0 && bv != nullptr) {
                        const int64_t r2 = ne12 / ne02;
                        const int64_t r3 = ne13 / ne03;
                        const int64_t a_nel = K * M * ne02 * ne03;
                        const int64_t b_nel = K * N * ne12 * ne13;
                        std::vector<float> ga, gb((size_t) b_nel, 0.0f);
                        if (!is_w0) ga.assign((size_t) a_nel, 0.0f);
                        bool ok_all = true;
                        for (int64_t i13 = 0; i13 < ne13 && ok_all; ++i13) {
                            const int64_t i03 = i13 / r3;
                            for (int64_t i12 = 0; i12 < ne12 && ok_all; ++i12) {
                                const int64_t i02 = i12 / r2;
                                const float * a_slice = nullptr;
                                if (av) {
                                    a_slice = av->data() + (size_t) ((i03 * ne02 + i02) * M * K);
                                } else if (is_w0 && i03 == 0) {
                                    if (!dequantize_weight_rows_f32(w, 0, M, i02, W_tmp, imp.n_threads)) {
                                        ok_all = false;
                                        break;
                                    }
                                    a_slice = W_tmp.data();
                                } else {
                                    ok_all = false;
                                    break;
                                }
                                const float * go_sl = g_out.data() + (size_t) ((i13 * ne12 + i12) * N * M);
                                float *       gb_sl = gb.data() + (size_t) ((i13 * ne12 + i12) * N * K);
                                // G_B [N, K] = G_out [N, M] @ A [M, K]
                                matmul_cpu_nn(go_sl, N, M, a_slice, K, gb_sl, false, imp.n_threads);
                                if (!is_w0) {
                                    const float * b_sl = bv->data() + (size_t) ((i13 * ne12 + i12) * N * K);
                                    float *       ga_sl = ga.data() + (size_t) ((i03 * ne02 + i02) * M * K);
                                    // G_A [M, K] += G_out^T [M, N] @ B [N, K]
                                    for (int64_t i = 0; i < M; ++i) {
                                        float * dst_r = ga_sl + (size_t) i * (size_t) K;
                                        for (int64_t j = 0; j < N; ++j) {
                                            const float go = go_sl[(size_t) j * (size_t) M + (size_t) i];
                                            if (go == 0.0f) continue;
                                            const float * br = b_sl + (size_t) j * (size_t) K;
                                            for (int64_t k = 0; k < K; ++k) dst_r[k] += go * br[k];
                                        }
                                    }
                                }
                            }
                        }
                        if (ok_all) {
                            accum_move_or_add(grads, b, b->ne, std::move(gb), imp.n_threads);
                            if (!is_w0) {
                                accum_move_or_add(grads, a, a->ne, std::move(ga), imp.n_threads);
                            }
                            op_handled = true;
                        }
                    }
                }
                break;
            }
            case GGML_OP_MUL_MAT_ID: {
                const ggml_tensor * w   = unwrap_weight_tensor(nd.src[0]);
                const ggml_tensor * x   = nd.src[1];
                const ggml_tensor * ids = nd.src[2];
                if (w && x && ids) {
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                    auto iit = imp.ptr_to_idx.find(ids);
                    if (iit != imp.ptr_to_idx.end() && iit->second < imp.used_mask.size()) imp.used_mask[iit->second] |= Impl::CAP_NEED_VAL;
                    std::vector<int32_t> fallback_ids;
                    const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                        : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                           ? &imp.nodes[iit->second].val_i32 : nullptr);
                    if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) {
                        id_ptr = &fallback_ids;
                    }

                    const int64_t K = w->ne[0], M = w->ne[1], E = w->ne[2];
                    const int64_t top_k = ids->ne[0], T = ids->ne[1];
                    const int64_t x_ne1 = x->ne[1];
                    if (nd.ne[0] != M || nd.ne[1] != top_k || nd.ne[2] != T || K <= 0 || M <= 0 || E <= 0 || x_ne1 <= 0) {
                        record_drop(nd.op, g_out, nel, "shape mismatch in");
                        if (imp.strict_unhandled) return false;
                        break;
                    }
                    if (!id_ptr || (int64_t) id_ptr->size() < top_k * T) {
                        record_drop(nd.op, g_out, nel, "missing or truncated routing IDs in");
                        if (err_out) *err_out = "MUL_MAT_ID missing or truncated routing IDs tensor";
                        return false;
                    }

                    const auto & idv = *id_ptr;
                    std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>> by_exp;
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t rk = 0; rk < top_k; ++rk) {
                            const int32_t ex = idv[(size_t) (t * top_k + rk)];
                            if (ex == -1) continue; // bank-split masked slot
                            if (ex < 0 || ex >= E) {
                                record_drop(nd.op, g_out, nel, "out-of-range expert index in");
                                if (err_out) *err_out = "MUL_MAT_ID out-of-range expert index";
                                return false;
                            }
                            by_exp[ex].push_back({ t, rk });
                        }
                    }

                    const bool is_model_w = imp.is_model_weight(w);
                    const bool elig_moe_w = is_model_w || (imp.allowed_weights.empty() && !imp.need_linear_y_fn);
                    const std::string wn = GraphInspector::canonical_tensor_name(w->name);
                    const bool want_moe = hooks.on_moe_linear && elig_moe_w && (!imp.need_linear_y_fn || imp.need_linear_y_fn(wn, w));
                    if (want_moe && imp.need_linear_y_fn && (size_t) idx < imp.used_mask.size()) {
                        imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                    }
                    int64_t xn[4] = {};
                    const bool need_x_val = (want_moe && !imp.need_linear_y_fn) || !is_model_w;
                    const auto * xv = need_x_val ? imp.get_val(x, xn) : nullptr;
                    if ((want_moe && !imp.need_linear_y_fn) && !by_exp.empty() && !xv) {
                        record_drop(nd.op, g_out, nel, "missing activation x for on_moe_linear in");
                        if (imp.strict_unhandled) return false;
                    }

                    if (!by_exp.empty()) {
                        std::vector<int32_t> active_exps;
                        std::vector<int64_t> exp_offsets;
                        std::vector<std::pair<int64_t, int64_t>> slots_flat;
                        active_exps.reserve(by_exp.size());
                        exp_offsets.reserve(by_exp.size() + 1u);
                        int64_t total_ns = 0;
                        for (const auto & kv : by_exp) total_ns += (int64_t) kv.second.size();
                        slots_flat.reserve((size_t) total_ns);

                        const float * y_val_ptr = nullptr;
                        if (want_moe && (imp.need_linear_y_fn || nd.has_val || nd.has_gpu_val || nd.has_spill_val)) {
                            int64_t yn[4] = {};
                            const auto * yv = imp.get_val(nd.ptr, yn);
                            if (yv && (int64_t) yv->size() == top_k * T * M) y_val_ptr = yv->data();
                        }
                        if (want_moe && imp.need_linear_y_fn && !y_val_ptr) {
                            record_drop(nd.op, g_out, nel, "missing requested forward Y_ex activation in");
                            if (err_out) *err_out = "missing requested forward Y_ex activation for " + wn;
                            return false;
                        }
                        std::vector<float> g_ex_all((size_t) total_ns * (size_t) M);
                        std::vector<float> y_ex_all;
                        if (y_val_ptr) y_ex_all.resize((size_t) total_ns * (size_t) M);
                        exp_offsets.push_back(0);
                        int64_t cur_off = 0;
                        for (const auto & kv : by_exp) {
                            active_exps.push_back(kv.first);
                            for (const auto & sl : kv.second) {
                                slots_flat.push_back(sl);
                                const size_t slot_off = (size_t) ((sl.first * top_k + sl.second) * M);
                                std::memcpy(g_ex_all.data() + (size_t) cur_off * (size_t) M,
                                            g_out.data() + slot_off,
                                            (size_t) M * sizeof(float));
                                if (y_val_ptr) {
                                    std::memcpy(y_ex_all.data() + (size_t) cur_off * (size_t) M,
                                                y_val_ptr + slot_off,
                                                (size_t) M * sizeof(float));
                                }
                                ++cur_off;
                            }
                            exp_offsets.push_back(cur_off);
                        }

                        if (want_moe && (imp.need_linear_y_fn || xv != nullptr)) {
                            const int64_t x_cap = xv ? (int64_t) xv->size() : 0;
                            std::vector<float> x_ex;
                            for (size_t ai = 0; ai < active_exps.size(); ++ai) {
                                const int32_t ex = active_exps[ai];
                                const int64_t s0 = exp_offsets[ai], s1 = exp_offsets[ai + 1];
                                const int64_t ns = s1 - s0;
                                const float * x_ex_ptr = nullptr;
                                if (xv != nullptr) {
                                    x_ex.assign((size_t) ns * (size_t) K, 0.0f);
                                    for (int64_t s = 0; s < ns; ++s) {
                                        const auto & sl = slots_flat[(size_t) (s0 + s)];
                                        const int64_t i11 = sl.second % x_ne1;
                                        const int64_t x_off = (sl.first * x_ne1 + i11) * K;
                                        if (x_off >= 0 && x_off + K <= x_cap) {
                                            std::memcpy(x_ex.data() + (size_t) s * (size_t) K,
                                                        xv->data() + (size_t) x_off,
                                                        (size_t) K * sizeof(float));
                                        }
                                    }
                                    x_ex_ptr = x_ex.data();
                                }
                                const float * y_ex_ptr = y_val_ptr ? (y_ex_all.data() + (size_t) s0 * (size_t) M) : nullptr;
                                if (hooks.on_moe_slot_tokens) {
                                    std::vector<int32_t> slot_toks((size_t) ns);
                                    for (int64_t s = 0; s < ns; ++s) {
                                        slot_toks[(size_t) s] = (int32_t) slots_flat[(size_t) (s0 + s)].first;
                                    }
                                    hooks.on_moe_slot_tokens(slot_toks.data(), ns);
                                }
                                const auto ht0 = std::chrono::steady_clock::now();
                                imp.any_hook_fired_this_seq = true;
                                hooks.on_moe_linear(wn, w, ex, x_ex_ptr, y_ex_ptr, g_ex_all.data() + (size_t) s0 * (size_t) M, ns, M, K);
                                imp.ms_hooks += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ht0).count();
                            }
                        }

                        std::vector<float> gin_ex_all((size_t) total_ns * (size_t) K, 0.0f);
                        bool mmid_done = false;
                        ggml_backend_buffer_t w_buf = tensor_backing_buffer(w);
                        (void) w_buf; // read only in CUDA builds
#ifdef GGML_USE_CUDA
                        if (imp.use_cuda && is_model_w && (int64_t) total_ns * M * K >= 65536LL &&
                            w->data && w_buf &&
                            (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F16 ||
                             w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32 ||
                             w->type == GGML_TYPE_MXFP4 ||
                             w->type == GGML_TYPE_S4G64 || ai4_v3_is_slab16_decode_type(w->type) ||
                             ggml_is_aitvl(w->type))) {
                            const auto gt0 = std::chrono::steady_clock::now();
                            mmid_done = amp_yaqa_cuda_direct_mul_mat_id_bwd(
                                (int) w->type, w->data, M, K, E, w->nb[2],
                                active_exps.data(), exp_offsets.data(), (int64_t) active_exps.size(),
                                g_ex_all.data(), gin_ex_all.data());
                            if (mmid_done) {
                                ++imp.gpu_direct_hits;
                                imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                            }
                        }
#endif
                        if (!mmid_done) {
                            const size_t n_act = active_exps.size();
                            const int use_t = (imp.n_threads > 1 && n_act > 1 && total_ns * M * K >= 65536LL)
                                ? std::min<int>(imp.n_threads, (int) n_act) : 1;
                            std::vector<uint8_t> ok_flags((size_t) use_t, 1u);
                            const auto ct0 = std::chrono::steady_clock::now();
                            auto run_exp_range = [&](size_t a0, size_t a1, int tid) {
                                std::vector<float> w_loc;
                                for (size_t ai = a0; ai < a1; ++ai) {
                                    const int32_t ex = active_exps[ai];
                                    const int64_t s0 = exp_offsets[ai], s1 = exp_offsets[ai + 1];
                                    const int64_t ns = s1 - s0;
                                    if (!dequantize_weight_rows_f32(w, 0, M, ex, w_loc, use_t == 1 ? imp.n_threads : 1)) {
                                        ok_flags[(size_t) tid] = 0u;
                                        return;
                                    }
                                    imp.cpu_mmid_deq_fallbacks.fetch_add(1, std::memory_order_relaxed);
                                    imp.cpu_mmid_gemm_fallbacks.fetch_add(1, std::memory_order_relaxed);
                                    matmul_cpu_nn(g_ex_all.data() + (size_t) s0 * (size_t) M, ns, M,
                                                  w_loc.data(), K,
                                                  gin_ex_all.data() + (size_t) s0 * (size_t) K,
                                                  false, use_t == 1 ? imp.n_threads : 1);
                                }
                            };
                            if (use_t <= 1) {
                                run_exp_range(0, n_act, 0);
                            } else {
                                std::vector<std::thread> workers;
                                workers.reserve((size_t) use_t);
                                for (int tid = 0; tid < use_t; ++tid) {
                                    const size_t a0 = (n_act * (size_t) tid) / (size_t) use_t;
                                    const size_t a1 = (n_act * (size_t) (tid + 1)) / (size_t) use_t;
                                    workers.emplace_back(run_exp_range, a0, a1, tid);
                                }
                                for (auto & th : workers) th.join();
                            }
                            imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count();
                            mmid_done = std::all_of(ok_flags.begin(), ok_flags.end(), [](uint8_t f) { return f != 0u; });
                        }

                        if (!mmid_done) {
                            record_drop(nd.op, g_out, nel, "weight dequant/matmul failed in");
                            if (imp.strict_unhandled) return false;
                            break;
                        }

                        const int64_t x_nel = x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3];
                        std::vector<float> gx((size_t) x_nel, 0.0f);
                        for (int64_t s = 0; s < total_ns; ++s) {
                            const auto & sl = slots_flat[(size_t) s];
                            const int64_t i11 = sl.second % x_ne1;
                            float * dst = gx.data() + (size_t) ((sl.first * x_ne1 + i11) * K);
                            const float * src = gin_ex_all.data() + (size_t) s * (size_t) K;
                            for (int64_t c = 0; c < K; ++c) dst[c] += src[c];
                        }
                        accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);

                        if (!is_model_w && xv && w->ne[3] == 1) {
                            const int64_t w_nel = K * M * E;
                            std::vector<float> gw((size_t) w_nel, 0.0f);
                            const int64_t x_cap = (int64_t) xv->size();
                            for (size_t ai = 0; ai < active_exps.size(); ++ai) {
                                const int32_t ex = active_exps[ai];
                                const int64_t s0 = exp_offsets[ai], s1 = exp_offsets[ai + 1];
                                float * gw_e = gw.data() + (size_t) ex * (size_t) (M * K);
                                for (int64_t s = s0; s < s1; ++s) {
                                    const auto & sl = slots_flat[(size_t) s];
                                    const int64_t i11 = sl.second % x_ne1;
                                    const int64_t x_off = (sl.first * x_ne1 + i11) * K;
                                    if (x_off < 0 || x_off + K > x_cap) continue;
                                    const float * gs = g_ex_all.data() + (size_t) s * (size_t) M;
                                    const float * xs = xv->data() + (size_t) x_off;
                                    for (int64_t r = 0; r < M; ++r) {
                                        const float gr = gs[r];
                                        if (gr == 0.0f) continue;
                                        float * row_dst = gw_e + (size_t) r * (size_t) K;
                                        for (int64_t c = 0; c < K; ++c) row_dst[c] += gr * xs[c];
                                    }
                                }
                            }
                            accum_move_or_add(grads, w, w->ne, std::move(gw), imp.n_threads);
                        }
                    }
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_MUL_MAT_HILO: {
                const ggml_tensor * w_hi = unwrap_weight_tensor(nd.src[0]);
                const ggml_tensor * w_lo = unwrap_weight_tensor(nd.src[1]);
                const ggml_tensor * x    = nd.src[2];
                std::vector<int32_t> perm;
                if (!w_hi || !w_lo || !x || !nd.src[3] || w_hi->ne[2] != 1 || w_hi->ne[3] != 1 || !capture_tensor_i32(nd.src[3], perm)) break;
                const int64_t K = w_hi->ne[0];
                const int64_t T = nd.ne[1] * nd.ne[2] * nd.ne[3];
                if (K != x->ne[0] || T != x->ne[1] * x->ne[2] * x->ne[3] || (int64_t) perm.size() < w_hi->ne[1] + w_lo->ne[1]) break;
                G_in_tmp.assign((size_t) T * (size_t) K, 0.0f);
                const auto gt0 = std::chrono::steady_clock::now();
                if (hilo_mul_mat_bwd_f32(w_hi, w_lo, perm.data(), nd.ne[0], 0, g_out.data(), T, G_in_tmp.data(), imp.use_cuda, imp.n_threads)) {
                    imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                    accum_broadcast(grads, x, x->ne, G_in_tmp.data(), x->ne, 1.0f, imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_MUL_MAT_HILO_ID: {
                const ggml_tensor * w_hi = unwrap_weight_tensor(nd.src[0]);
                const ggml_tensor * w_lo = unwrap_weight_tensor(nd.src[1]);
                const ggml_tensor * x    = nd.src[2];
                const ggml_tensor * ids  = nd.src[3];
                if (!w_hi || !w_lo || !x || !ids || !nd.src[4]) break;
                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                auto iit = imp.ptr_to_idx.find(ids);
                if (iit != imp.ptr_to_idx.end() && iit->second < imp.used_mask.size()) imp.used_mask[iit->second] |= Impl::CAP_NEED_VAL;
                std::vector<int32_t> fallback_ids, perm;
                const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                    : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                       ? &imp.nodes[iit->second].val_i32 : nullptr);
                if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) {
                    id_ptr = &fallback_ids;
                }
                const int64_t K = w_hi->ne[0], E = w_hi->ne[2], m_logical = nd.ne[0];
                const int64_t n_used = ids->ne[0], T = ids->ne[1], x_ne1 = x->ne[1];
                const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
                if (!id_ptr || (int64_t) id_ptr->size() < n_used * T) {
                    record_drop(nd.op, g_out, nel, "missing or truncated routing IDs in");
                    if (err_out) *err_out = "MUL_MAT_HILO_ID missing or truncated routing IDs tensor";
                    return false;
                }
                if (nd.ne[1] != n_used || nd.ne[2] != T || K != x->ne[0] || x_ne1 <= 0 || !capture_tensor_i32(nd.src[4], perm) ||
                    (int64_t) perm.size() < m_packed) {
                    break;
                }
                const bool per_expert_map = E > 1 && (int64_t) perm.size() >= m_packed * E && nd.src[4]->ne[1] == E;
                std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>> by_exp;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t rk = 0; rk < n_used; ++rk) {
                        const int32_t ex = (*id_ptr)[(size_t) (t * n_used + rk)];
                        if (ex < 0) continue;
                        if (ex >= E) {
                            record_drop(nd.op, g_out, nel, "out-of-range expert index in");
                            if (err_out) *err_out = "MUL_MAT_HILO_ID out-of-range expert index";
                            return false;
                        }
                        by_exp[ex].push_back({ t, rk });
                    }
                }
                std::vector<float> gx((size_t) (x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3]), 0.0f);
                std::vector<float> g_ex, gin_ex;
                bool ok_all = true;
                const auto gt0 = std::chrono::steady_clock::now();
                for (const auto & kv : by_exp) {
                    const int64_t ns = (int64_t) kv.second.size();
                    g_ex.resize((size_t) ns * (size_t) m_logical);
                    for (int64_t s = 0; s < ns; ++s) {
                        const auto & sl = kv.second[(size_t) s];
                        std::memcpy(g_ex.data() + (size_t) s * (size_t) m_logical,
                                    g_out.data() + (size_t) ((sl.first * n_used + sl.second) * m_logical),
                                    (size_t) m_logical * sizeof(float));
                    }
                    gin_ex.assign((size_t) ns * (size_t) K, 0.0f);
                    const int32_t * pe = perm.data() + (per_expert_map ? (size_t) kv.first * (size_t) m_packed : 0u);
                    if (!hilo_mul_mat_bwd_f32(w_hi, w_lo, pe, m_logical, kv.first, g_ex.data(), ns, gin_ex.data(), imp.use_cuda, imp.n_threads)) {
                        ok_all = false;
                        break;
                    }
                    for (int64_t s = 0; s < ns; ++s) {
                        const auto & sl = kv.second[(size_t) s];
                        float * dst = gx.data() + (size_t) ((sl.first * x_ne1 + sl.second % x_ne1) * K);
                        const float * src = gin_ex.data() + (size_t) s * (size_t) K;
                        for (int64_t c = 0; c < K; ++c) dst[c] += src[c];
                    }
                }
                imp.ms_mulmat_gemm += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gt0).count();
                if (ok_all) {
                    accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_FLASH_ATTN_EXT: {
                if (nd.aux_gpu_mask_fail_after_write) {
                    if (err_out) *err_out = "amp-tape-misc mask_unpack CUDA failure after partial write";
                    return false;
                }
                // Exact causal scaled dot-product attention VJP on Q [d, T, n_h], K [d, kv_len, n_h_kv], V [dv, kv_len, n_h_kv]
                // Output is [dv, n_h, T] (permuted in llama.cpp flash_attn_ext!).
                const ggml_tensor * q = nd.src[0];
                const ggml_tensor * k = nd.src[1];
                const ggml_tensor * v = nd.src[2];
                int64_t qn[4] = {}, kn[4] = {}, vn[4] = {};
                const auto * qv = imp.get_val(q, qn);
                const auto * kv = imp.get_val(k, kn);
                const auto * vv = imp.get_val(v, vn);
                if (qv && kv && vv && qn[0] == kn[0] && kn[2] == vn[2] && qn[2] > 0 && kn[2] > 0 && (qn[2] % kn[2]) == 0) {
                    const int64_t d = qn[0], dv = vn[0];
                    const int64_t T = qn[1], kv_len = kn[1];
                    const int64_t n_h = qn[2], n_h_kv = kn[2];
                    const int64_t gqa = n_h / n_h_kv;
                    // Allow optional QSA selected-row acceleration hint on src[8] when the full F16/F32 or packed I32 mask is on src[3].
                    const bool qsa_hint_only = (nd.src[8] != nullptr) && (nd.src[3] != nullptr) &&
                            (nd.src[3]->type == GGML_TYPE_F16 || nd.src[3]->type == GGML_TYPE_F32 || nd.src[3]->type == GGML_TYPE_I32);
                    if (vn[1] == kv_len && qn[3] == 1 && kn[3] == 1 && vn[3] == 1 &&
                            nd.ne[0] == dv && nd.ne[1] == n_h && nd.ne[2] == T && nd.ne[3] == 1 &&
                            !nd.src[5] && !nd.src[6] && !nd.src[7] && (!nd.src[8] || qsa_hint_only) && !nd.src[9] &&
                            !nd.src[10] && !nd.src[11]) {
                        float scale, max_bias, softcap;
                        std::memcpy(&scale,    &nd.op_params[0], sizeof(float));
                        std::memcpy(&max_bias, &nd.op_params[1], sizeof(float));
                        std::memcpy(&softcap,  &nd.op_params[2], sizeof(float));
                        const int64_t h_pow2 = 1LL << (int) std::floor(std::log2((double) n_h));
                        int64_t sn[4] = {};
                        const auto * sinks = imp.get_val(nd.src[4], sn);
                        if (nd.src[4] && (!sinks || (int64_t) sinks->size() != n_h)) break;

                        const auto ft0 = std::chrono::steady_clock::now();
                        std::vector<float> gq(qv->size(), 0.0f);
                        std::vector<float> gk(kv->size(), 0.0f);
                        std::vector<float> gv(vv->size(), 0.0f);

                        const ggml_tensor * mask = nd.src[3];
                        // P1-3 fix: materialize GPU-unpacked 1-bit mask into aux_f32 before CPU fallback!
                        std::vector<float> gpu_mask_host;
                        const float * cpu_mask_ptr = nd.aux_f32.data();
                        int64_t cpu_mask_nel = (int64_t) nd.aux_f32.size();
#ifdef GGML_USE_CUDA
                        if (cpu_mask_nel == 0 && nd.aux_gpu_mask_ok && nd.aux_gpu_mask && nd.aux_gpu_mask_nel > 0) {
                            gpu_mask_host.resize((size_t) nd.aux_gpu_mask_nel);
                            if (amp_polish_gpu_copy_d2h(nd.aux_gpu_mask, gpu_mask_host.data(), nd.aux_gpu_mask_nel)) {
                                ++imp.gpu_d2h_syncs;
                                cpu_mask_ptr = gpu_mask_host.data();
                                cpu_mask_nel = nd.aux_gpu_mask_nel;
                            }
                        }
#endif
                        const bool is_kqpos = mask && !nd.src[6] &&
                                ((nd.op_params[GGML_FA_KQPOS_PARAM] & GGML_FA_KQPOS_BIT) != 0 || ggml_kqpos_input_is(mask));
                        const int64_t mask_heads = (mask && !is_kqpos) ? mask->ne[2] : 1;
                        const bool mask_bad = mask && (is_kqpos
                                ? (kv_len <= 0 || cpu_mask_nel < kv_len * T || (cpu_mask_nel % kv_len) != 0)
                                : (mask->ne[1] < T || mask->ne[3] != 1 || mask_heads <= 0 || n_h % mask_heads != 0 ||
                                   cpu_mask_nel != kv_len * ggml_nrows(mask)));
                        if (mask_bad) {
                            record_drop(nd.op, g_out, nel, "attention mask not captured on");
                            if (imp.strict_unhandled) {
                                if (err_out) *err_out = "FLASH_ATTN_EXT mask not captured (check layout and AMP_YAQA_MAX_MASK_ELEMS)";
                                return false;
                            }
                            break;
                        }
                        const int64_t mask_rows_per_head = is_kqpos ? (cpu_mask_nel / kv_len) : (mask ? mask->ne[1] : 0);
                        if (mask) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                        const bool input_cast = mask && mask->op == GGML_OP_CPY && mask->src[0] && mask->src[0]->op == GGML_OP_NONE;
                        // Hard discrete top-k sparse selection masks (e.g. QSA kq_mask_qsa / indexer_sel built from
                        // SET_ROWS of constant 0.0f / -INFINITY) have zero differentiable dependence on weights.
                        const bool discrete_sel_mask = mask &&
                                (std::strncmp(mask->name, "kq_mask_qsa", 11) == 0 ||
                                 std::strncmp(mask->name, "indexer_sel", 11) == 0 ||
                                 mask->op == GGML_OP_SET_ROWS);
                        const bool mask_grad = mask && mask->op != GGML_OP_NONE && !input_cast && !discrete_sel_mask &&
                                (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_BF16);
                        std::vector<float> gm(mask_grad ? (size_t) cpu_mask_nel : 0u, 0.0f);

                        // The mask and SET_ROWS IDs use physical KV slots. A wrapped window need not start at slot pos_offset.
                        bool fa_gpu_ok = false;
#ifdef GGML_USE_CUDA
                        if (imp.use_cuda && d <= 512 && dv <= 512 && mask && mask_heads == 1 && !mask_grad && !sinks) {
                            fa_gpu_ok = amp_yaqa_cuda_flash_attn_bwd(
                                qv->data(), kv->data(), vv->data(),
                                cpu_mask_ptr,
                                g_out.data(),
                                T, kv_len, n_h, n_h_kv, d, dv, scale, 0,
                                gq.data(), gk.data(), gv.data(), softcap, max_bias);
                            if (fa_gpu_ok) ++gpu_flash_hits;
                        }
#endif
                        if (!fa_gpu_ok) {
                            auto run_kv_head_range = [&](int64_t hkv0, int64_t hkv1) {
                                std::vector<float> p_row((size_t) kv_len), dp_row((size_t) kv_len), dcap((size_t) kv_len, 1.0f);
                                for (int64_t hkv = hkv0; hkv < hkv1; ++hkv) {
                                    for (int64_t g = 0; g < gqa; ++g) {
                                        const int64_t h = hkv * gqa + g;
                                        const float slope = max_bias <= 0.0f ? 1.0f : std::exp2(-max_bias / h_pow2 *
                                                (h < h_pow2 ? (float) (h + 1) : (float) (h - h_pow2) + 0.5f));
                                        for (int64_t qi = 0; qi < T; ++qi) {
                                            const float * q_vec = qv->data() + (size_t) ((h * T + qi) * d);
                                            const float * do_vec = g_out.data() + (size_t) ((qi * n_h + h) * dv);
                                            const size_t offset = mask ? (size_t) (((h % mask_heads) * mask_rows_per_head + qi) * kv_len) : 0;
                                            const float * m_row = mask ? cpu_mask_ptr + offset : nullptr;
                                            float mx = sinks ? (*sinks)[(size_t) h] : -INFINITY;
                                            for (int64_t kj = 0; kj < kv_len; ++kj) {
                                                if (m_row && m_row[kj] == -INFINITY) {
                                                    p_row[(size_t) kj] = -INFINITY;
                                                    continue;
                                                }
                                                const float * k_vec = kv->data() + (size_t) ((hkv * kv_len + kj) * d);
                                                float dot = 0.0f;
                                                for (int64_t c = 0; c < d; ++c) dot += q_vec[c] * k_vec[c];
                                                float sc = dot * scale;
                                                if (softcap != 0.0f) {
                                                    const float z = std::tanh(sc / softcap);
                                                    sc = softcap * z;
                                                    dcap[(size_t) kj] = 1.0f - z * z;
                                                }
                                                if (m_row) sc += slope * m_row[kj];
                                                p_row[(size_t) kj] = sc;
                                                if (sc > mx) mx = sc;
                                            }
                                            if (mx == -INFINITY) continue;
                                            double se = sinks ? std::exp((*sinks)[(size_t) h] - mx) : 0.0;
                                            for (int64_t kj = 0; kj < kv_len; ++kj) {
                                                if (p_row[(size_t) kj] == -INFINITY) {
                                                    p_row[(size_t) kj] = 0.0f;
                                                    continue;
                                                }
                                                p_row[(size_t) kj] = std::exp(p_row[(size_t) kj] - mx);
                                                se += (double) p_row[(size_t) kj];
                                            }
                                            const float inv_se = (float) (1.0 / std::max(se, 1e-30));
                                            for (int64_t kj = 0; kj < kv_len; ++kj) p_row[(size_t) kj] *= inv_se;

                                            double p_dp = 0.0;
                                            for (int64_t kj = 0; kj < kv_len; ++kj) {
                                                const float pj = p_row[(size_t) kj];
                                                if (pj == 0.0f) { dp_row[(size_t) kj] = 0.0f; continue; }
                                                const float * v_vec = vv->data() + (size_t) ((hkv * kv_len + kj) * dv);
                                                float dp = 0.0f;
                                                float * gv_vec = gv.data() + (size_t) ((hkv * kv_len + kj) * dv);
                                                for (int64_t c = 0; c < dv; ++c) {
                                                    dp += do_vec[c] * v_vec[c];
                                                    gv_vec[c] += pj * do_vec[c];
                                                }
                                                dp_row[(size_t) kj] = dp;
                                                p_dp += (double) pj * (double) dp;
                                            }

                                            float * gq_vec = gq.data() + (size_t) ((h * T + qi) * d);
                                            for (int64_t kj = 0; kj < kv_len; ++kj) {
                                                const float pj = p_row[(size_t) kj];
                                                if (pj == 0.0f) continue;
                                                const float dz = pj * (dp_row[(size_t) kj] - (float) p_dp);
                                                if (mask_grad) gm[offset + (size_t) kj] += slope * dz;
                                                const float ds = dz * dcap[(size_t) kj] * scale;
                                                const float * k_vec = kv->data() + (size_t) ((hkv * kv_len + kj) * d);
                                                float * gk_vec = gk.data() + (size_t) ((hkv * kv_len + kj) * d);
                                                for (int64_t c = 0; c < d; ++c) {
                                                    gq_vec[c] += ds * k_vec[c];
                                                    gk_vec[c] += ds * q_vec[c];
                                                }
                                            }
                                        }
                                    }
                                }
                            };

                            // A broadcast differentiable mask would otherwise have multiple writers per head.
                            const int use_t = (imp.n_threads > 1 && n_h_kv > 1 && (!mask_grad || mask_heads == n_h)) ? std::min<int>(imp.n_threads, (int) n_h_kv) : 1;
                            if (use_t <= 1) {
                                run_kv_head_range(0, n_h_kv);
                            } else {
                                std::vector<std::thread> workers;
                                workers.reserve((size_t) use_t);
                                for (int tid = 0; tid < use_t; ++tid) {
                                    const int64_t h0 = (n_h_kv * tid) / use_t;
                                    const int64_t h1 = (n_h_kv * (tid + 1)) / use_t;
                                    workers.emplace_back(run_kv_head_range, h0, h1);
                                }
                                for (auto & th : workers) th.join();
                            }
                        }
                        imp.ms_flash += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft0).count();
                        accum_broadcast(grads, q, q->ne, gq.data(), qn, 1.0f);
                        accum_broadcast(grads, k, k->ne, gk.data(), kn, 1.0f);
                        accum_broadcast(grads, v, v->ne, gv.data(), vn, 1.0f);
                        if (mask_grad) accum_move_or_add(grads, mask, mask->ne, std::move(gm), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_SOFT_MAX: {
                if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_VAL;
                int64_t yn[4] = {};
                const auto * yv = imp.get_val(nd.ptr, yn);
                if (nd.src[0] && yv && (int64_t) yv->size() == nel) {
                    float scale = 1.0f;
                    std::memcpy(&scale, &nd.op_params[0], sizeof(float));
                    if (!std::isfinite(scale)) break;
                    const int64_t K = nd.ne[0];
                    const int64_t nr = nel / K;
                    std::vector<float> gx((size_t) nel);
                    for (int64_t r = 0; r < nr; ++r) {
                        const float * pr = yv->data() + (size_t) r * (size_t) K;
                        const float * gr = g_out.data() + (size_t) r * (size_t) K;
                        float *       dx = gx.data() + (size_t) r * (size_t) K;
                        double dot = 0.0;
                        for (int64_t c = 0; c < K; ++c) dot += (double) pr[c] * (double) gr[c];
                        for (int64_t c = 0; c < K; ++c) dx[c] = scale * pr[c] * (gr[c] - (float) dot);
                    }
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, gx.data(), nd.ne, 1.0f);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_PERMUTE: {
                if (nd.src[0]) {
                    const int ax0 = nd.op_params[0], ax1 = nd.op_params[1], ax2 = nd.op_params[2], ax3 = nd.op_params[3];
                    const int64_t * sne = nd.src[0]->ne;
                    const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                    if (snel == nel) {
                        std::vector<float> gx((size_t) snel, 0.0f);
                        const int64_t n_outer = sne[3] * sne[2];
                        parallel_for_range(imp.n_threads, n_outer, (nel >= 262144LL ? 8LL : n_outer + 1), [&](int64_t o0, int64_t o1) {
                            int64_t si[4], di[4];
                            for (int64_t o = o0; o < o1; ++o) {
                                si[3] = o / sne[2];
                                si[2] = o - si[3] * sne[2];
                                for (si[1] = 0; si[1] < sne[1]; ++si[1]) {
                                    for (si[0] = 0; si[0] < sne[0]; ++si[0]) {
                                        di[ax0] = si[0]; di[ax1] = si[1]; di[ax2] = si[2]; di[ax3] = si[3];
                                        const size_t sidx = (size_t) (((si[3] * sne[2] + si[2]) * sne[1] + si[1]) * sne[0] + si[0]);
                                        const size_t didx = (size_t) (((di[3] * nd.ne[2] + di[2]) * nd.ne[1] + di[1]) * nd.ne[0] + di[0]);
                                        gx[sidx] = g_out[didx];
                                    }
                                }
                            }
                        });
                        accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_TRANSPOSE: {
                if (nd.src[0]) {
                    const int64_t * sne = nd.src[0]->ne;
                    const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                    if (snel == nel) {
                        std::vector<float> gx((size_t) snel, 0.0f);
                        for (int64_t i3 = 0; i3 < sne[3]; ++i3)
                            for (int64_t i2 = 0; i2 < sne[2]; ++i2)
                                for (int64_t i1 = 0; i1 < sne[1]; ++i1)
                                    for (int64_t i0 = 0; i0 < sne[0]; ++i0) {
                                        const size_t sidx = (size_t) (((i3 * sne[2] + i2) * sne[1] + i1) * sne[0] + i0);
                                        const size_t didx = (size_t) (((i3 * nd.ne[2] + i2) * nd.ne[1] + i0) * nd.ne[0] + i1);
                                        gx[sidx] = g_out[didx];
                                    }
                        accum_broadcast(grads, nd.src[0], nd.src[0]->ne, gx.data(), nd.src[0]->ne, 1.0f);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_ROPE: {
                if (nd.src[0]) {
                    const int64_t ne0 = nd.ne[0], ne1 = nd.ne[1], ne2 = nd.ne[2], ne3 = nd.ne[3];
                    const int n_dims     = nd.op_params[1];
                    const int mode       = nd.op_params[2];
                    const int n_ctx_orig = nd.op_params[4];
                    float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f;
                    float beta_fast = 32.0f, beta_slow = 1.0f;
                    std::memcpy(&freq_base,   &nd.op_params[5],  sizeof(float));
                    std::memcpy(&freq_scale,  &nd.op_params[6],  sizeof(float));
                    std::memcpy(&ext_factor,  &nd.op_params[7],  sizeof(float));
                    std::memcpy(&attn_factor, &nd.op_params[8],  sizeof(float));
                    std::memcpy(&beta_fast,   &nd.op_params[9],  sizeof(float));
                    std::memcpy(&beta_slow,   &nd.op_params[10], sizeof(float));
                    const bool is_neox  = (mode & GGML_ROPE_TYPE_NEOX)  != 0;
                    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;
                    const bool use_neox_pair = is_neox || is_mrope;
                    const int offset = nd.op_params[15];
                    const int eff_dims = mode == GGML_ROPE_TYPE_VISION ? (int) ne0 : n_dims;
                    if (offset < 0 || eff_dims < 0 || (eff_dims & 1) != 0 || offset + (int64_t) eff_dims > ne0) break;

                    if (eff_dims > 0 && !nd.aux_i32.empty() && (int64_t) nd.aux_i32.size() >= ne2) {
                        if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                        float corr_dims[2] = { 0.0f, 0.0f };
                        if (ext_factor != 0.0f) {
                            ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(nd.ptr), corr_dims);
                        }
                        const float theta_scale = std::pow(freq_base, -2.0f / (float) n_dims);
                        const int half = eff_dims / 2;
                        const int sec0 = nd.op_params[11], sec1 = nd.op_params[12], sec2 = nd.op_params[13], sec3 = nd.op_params[14];
                        const int sect_sum = sec0 + sec1 + sec2 + sec3;

                        std::vector<float> gx = g_out;
                        parallel_for_range(imp.n_threads, ne2, (nel >= 131072LL ? 32LL : ne2 + 1), [&](int64_t t0, int64_t t1) {
                            std::vector<float> c_tab((size_t) half), s_tab((size_t) half);
                            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                                for (int64_t i2 = t0; i2 < t1; ++i2) {
                                    float theta_pow = 1.0f;
                                    for (int k = 0; k < half; ++k) {
                                        int32_t pos = nd.aux_i32[(size_t) i2];
                                        if (is_mrope && sect_sum > 0 && (int64_t) nd.aux_i32.size() >= 4 * ne2) {
                                            const int sec = k % sect_sum;
                                            int plane = sec < sec0 ? 0 : sec < sec0 + sec1 ? 1 : sec < sec0 + sec1 + sec2 ? 2 : 3;
                                            if (mode == GGML_ROPE_TYPE_IMROPE) {
                                                plane = sec % 3;
                                                if (sec >= 3 * nd.op_params[11 + plane]) plane = 3;
                                            } else if (mode == GGML_ROPE_TYPE_VISION &&
                                                    (sec == 0 || sec == sec0 || sec == sec0 + sec1 || sec == sec0 + sec1 + sec2)) {
                                                theta_pow = 1.0f;
                                            }
                                            pos = nd.aux_i32[(size_t) (plane * ne2 + i2)];
                                        }
                                        const float ff = (k < (int) nd.aux_f32.size() && nd.aux_f32[(size_t) k] != 0.0f) ? nd.aux_f32[(size_t) k] : 1.0f;
                                        const float theta_extrap = (float) pos * theta_pow / ff;
                                        rope_yarn_cs(theta_extrap, freq_scale, corr_dims, (int64_t) (2 * k),
                                                     ext_factor, attn_factor, c_tab[(size_t) k], s_tab[(size_t) k]);
                                        theta_pow *= theta_scale;
                                    }
                                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                                        const size_t base = (size_t) (((i3 * ne2 + i2) * ne1 + i1) * ne0);
                                        const float * gy = g_out.data() + base + offset;
                                        float *       dx = gx.data() + base + offset;
                                        if (use_neox_pair) {
                                            for (int k = 0; k < half; ++k) {
                                                const float c = c_tab[(size_t) k], s = s_tab[(size_t) k];
                                                const float y0 = gy[k], y1 = gy[k + half];
                                                dx[k]        =  y0 * c + y1 * s;
                                                dx[k + half] = -y0 * s + y1 * c;
                                            }
                                        } else {
                                            for (int k = 0; k < half; ++k) {
                                                const float c = c_tab[(size_t) k], s = s_tab[(size_t) k];
                                                const float y0 = gy[2 * k], y1 = gy[2 * k + 1];
                                                dx[2 * k]     =  y0 * c + y1 * s;
                                                dx[2 * k + 1] = -y0 * s + y1 * c;
                                            }
                                        }
                                    }
                                }
                            }
                        });
                        accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gx), imp.n_threads);
                        op_handled = true;
                    } else if (eff_dims == 0) {
                        const int64_t snel = nd.src[0]->ne[0] * nd.src[0]->ne[1] * nd.src[0]->ne[2] * nd.src[0]->ne[3];
                        if (snel == nel) {
                            accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.src[0]->ne, 1.0f);
                            op_handled = true;
                        }
                    }
                }
                break;
            }
            case GGML_OP_L2_NORM: {
                int64_t xn[4] = {};
                const auto * xv = imp.get_val(nd.src[0], xn);
                if (nd.src[0] && xv && (int64_t) xv->size() == nel) {
                    float eps = 1e-6f;
                    std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                    const int64_t K = nd.ne[0];
                    const int64_t n_rows = nel / K;
                    std::vector<float> gx((size_t) nel);
                    for (int64_t r = 0; r < n_rows; ++r) {
                        const float * xr = xv->data() + (size_t) r * (size_t) K;
                        const float * gr = g_out.data() + (size_t) r * (size_t) K;
                        float *       dx = gx.data() + (size_t) r * (size_t) K;
                        double s2 = 0.0, dot = 0.0;
                        for (int64_t c = 0; c < K; ++c) {
                            s2  += (double) xr[c] * (double) xr[c];
                            dot += (double) gr[c] * (double) xr[c];
                        }
                        const double denom2  = std::max(s2, (double) eps * (double) eps);
                        const double inv_n   = 1.0 / std::sqrt(denom2);
                        const double coef    = s2 < denom2 ? 0.0 : inv_n * dot / denom2;
                        for (int64_t c = 0; c < K; ++c) {
                            dx[c] = (float) (inv_n * (double) gr[c] - coef * (double) xr[c]);
                        }
                    }
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, gx.data(), nd.ne, 1.0f);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_REPEAT: {
                if (nd.src[0]) {
                    accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.ne, 1.0f, imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_CONCAT: {
                const int dim = nd.op_params[0];
                if (nd.src[0] && nd.src[1] && dim >= 0 && dim < 4) {
                    const int64_t * a_ne = nd.src[0]->ne;
                    const int64_t * b_ne = nd.src[1]->ne;
                    const int64_t a_nel = a_ne[0] * a_ne[1] * a_ne[2] * a_ne[3];
                    const int64_t b_nel = b_ne[0] * b_ne[1] * b_ne[2] * b_ne[3];
                    if (a_nel + b_nel == nel) {
                        std::vector<float> ga((size_t) a_nel), gb((size_t) b_nel);
                        size_t pa = 0, pb = 0;
                        for (int64_t i3 = 0; i3 < nd.ne[3]; ++i3)
                            for (int64_t i2 = 0; i2 < nd.ne[2]; ++i2)
                                for (int64_t i1 = 0; i1 < nd.ne[1]; ++i1)
                                    for (int64_t i0 = 0; i0 < nd.ne[0]; ++i0) {
                                        const int64_t idx_d = (dim == 0) ? i0 : (dim == 1) ? i1 : (dim == 2) ? i2 : i3;
                                        const size_t go_p = (size_t) (((i3 * nd.ne[2] + i2) * nd.ne[1] + i1) * nd.ne[0] + i0);
                                        if (idx_d < a_ne[dim]) ga[pa++] = g_out[go_p];
                                        else                   gb[pb++] = g_out[go_p];
                                    }
                        accum_broadcast(grads, nd.src[0], a_ne, ga.data(), a_ne, 1.0f);
                        accum_broadcast(grads, nd.src[1], b_ne, gb.data(), b_ne, 1.0f);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_RESHAPE:
            case GGML_OP_CONT:
            case GGML_OP_DUP: {
                if (nd.src[0]) {
                    const int64_t snel = nd.src[0]->ne[0] * nd.src[0]->ne[1] * nd.src[0]->ne[2] * nd.src[0]->ne[3];
                    if (snel == nel) {
                        accum_broadcast(grads, nd.src[0], nd.src[0]->ne, g_out.data(), nd.src[0]->ne, 1.0f, imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_PAD: {
                if (nd.src[0]) {
                    const int64_t * sne = nd.src[0]->ne;
                    const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
                    // Always honor left padding (ggml_pad_ext lp0..lp3 in op_params[0,2,4,6]; NemoChonk pads the query on the left
                    // along the update axis; standard right-only ggml_pad sets lp0..lp3 == 0 and circular == 0).
                    // Circular padding (op_params[8] != 0) is not a plain slice: leave it unhandled so strict mode says so.
                    const int64_t lp[4] = { nd.op_params[0], nd.op_params[2],
                                            nd.op_params[4], nd.op_params[6] };
                    const bool lp_ok = (nd.op_params[8] == 0) &&
                                       lp[0] >= 0 && lp[1] >= 0 && lp[2] >= 0 && lp[3] >= 0 &&
                                       lp[0] + sne[0] <= nd.ne[0] && lp[1] + sne[1] <= nd.ne[1] &&
                                       lp[2] + sne[2] <= nd.ne[2] && lp[3] + sne[3] <= nd.ne[3];
                    if (snel > 0 && lp_ok) {
                        std::vector<float> gx((size_t) snel);
                        size_t p = 0;
                        for (int64_t i3 = 0; i3 < sne[3]; ++i3)
                            for (int64_t i2 = 0; i2 < sne[2]; ++i2)
                                for (int64_t i1 = 0; i1 < sne[1]; ++i1)
                                    for (int64_t i0 = 0; i0 < sne[0]; ++i0) {
                                        gx[p++] = g_out[(size_t) ((((i3 + lp[3]) * nd.ne[2] + (i2 + lp[2])) * nd.ne[1] + (i1 + lp[1])) * nd.ne[0] + (i0 + lp[0]))];
                                    }
                        accum_move_or_add(grads, nd.src[0], sne, std::move(gx), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_VIEW: {
                const ggml_tensor * base = nd.view_src ? nd.view_src : nd.src[0];
                size_t tot_view_offs = nd.view_src ? nd.view_offs : 0;
                while (base && base->view_src && !imp.ptr_to_idx.count(base)) {
                    tot_view_offs += base->view_offs;
                    base = base->view_src;
                }
                if (base) {
                    const int64_t bnel = base->ne[0] * base->ne[1] * base->ne[2] * base->ne[3];
                    if (imp.is_model_weight(base) && base->op == GGML_OP_NONE &&
                        (base->type != GGML_TYPE_F32 || bnel > 16777216LL)) {
                        op_handled = true;
                        break;
                    }
                    const size_t elem = ggml_element_size(base);
                    const bool contiguous = (!ggml_is_quantized(base->type) && nd.nb[0] == elem &&
                        nd.nb[1] == (size_t) nd.ne[0] * nd.nb[0] &&
                        nd.nb[2] == (size_t) nd.ne[1] * nd.nb[1] &&
                        nd.nb[3] == (size_t) nd.ne[2] * nd.nb[2]);
                    if (bnel == nel && tot_view_offs == 0 && contiguous) {
                        accum_broadcast(grads, base, base->ne, g_out.data(), base->ne, 1.0f, imp.n_threads);
                        op_handled = true;
                    } else if (!ggml_is_quantized(base->type) && (tot_view_offs % elem) == 0 && bnel > 0) {
                        auto & bg = grads[base];
                        if ((int64_t) bg.size() != bnel) bg.assign((size_t) bnel, 0.0f);
                        size_t pos = 0;
                        for (int64_t i3 = 0; i3 < nd.ne[3]; ++i3)
                            for (int64_t i2 = 0; i2 < nd.ne[2]; ++i2)
                                for (int64_t i1 = 0; i1 < nd.ne[1]; ++i1)
                                    for (int64_t i0 = 0; i0 < nd.ne[0]; ++i0) {
                                        const size_t boff = tot_view_offs + (size_t) i3 * nd.nb[3] +
                                                            (size_t) i2 * nd.nb[2] + (size_t) i1 * nd.nb[1] +
                                                            (size_t) i0 * nd.nb[0];
                                        const size_t fi = boff / elem;
                                        if (fi < bg.size()) bg[fi] += g_out[pos];
                                        ++pos;
                                    }
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_GET_ROWS: {
                const ggml_tensor * src0 = nd.src[0];
                const ggml_tensor * ids  = nd.src[1];
                if (src0 && ids) {
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                    auto iit = imp.ptr_to_idx.find(ids);
                    if (iit != imp.ptr_to_idx.end() && iit->second < imp.used_mask.size()) imp.used_mask[iit->second] |= Impl::CAP_NEED_VAL;
                    std::vector<int32_t> fallback_ids;
                    const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                        : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                           ? &imp.nodes[iit->second].val_i32 : nullptr);
                    if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) {
                        id_ptr = &fallback_ids;
                    }
                    const int64_t nc = src0->ne[0], ne01 = src0->ne[1];
                    const int64_t ne10 = ids->ne[0], ne11 = ids->ne[1], ne12 = ids->ne[2];
                    const int64_t nr = ne10 * ne11 * ne12;
                    if (src0->op == GGML_OP_NONE && imp.is_model_weight(src0)) {
                        // Embedding lookup table leaf: stop reverse flow without allocating multi-GB embedding gradients.
                        op_handled = true;
                        break;
                    }
                    if (id_ptr && (int64_t) id_ptr->size() >= nr && nd.ne[0] == nc && nc > 0 && ne01 > 0 &&
                        nd.ne[1] == ne10 && nd.ne[2] == ne11 && nd.ne[3] == ne12) {
                        const int64_t snel = nc * ne01 * src0->ne[2] * src0->ne[3];
                        auto & g0 = grads[src0];
                        if ((int64_t) g0.size() != snel) g0.assign((size_t) snel, 0.0f);
                        for (int64_t i = 0; i < nr; ++i) {
                            const int64_t i12 = i / (ne11 * ne10);
                            const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
                            const int32_t i01 = (*id_ptr)[(size_t) i];
                            if (i01 < 0 || i01 >= ne01) continue;
                            const size_t s_off = (size_t) i * (size_t) nc;
                            const size_t d_off = (size_t) (((i12 * src0->ne[2] + i11) * ne01 + i01) * nc);
                            if (d_off + (size_t) nc <= g0.size() && s_off + (size_t) nc <= g_out.size()) {
                                for (int64_t c = 0; c < nc; ++c) g0[d_off + (size_t) c] += g_out[s_off + (size_t) c];
                            }
                        }
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_ADD_ID: {
                const ggml_tensor * src0 = nd.src[0];
                const ggml_tensor * src1 = nd.src[1];
                const ggml_tensor * ids  = nd.src[2];
                if (src0 && src1 && ids) {
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                    accum_broadcast(grads, src0, src0->ne, g_out.data(), nd.ne, 1.0f, imp.n_threads);
                    auto iit = imp.ptr_to_idx.find(ids);
                    if (iit != imp.ptr_to_idx.end() && iit->second < imp.used_mask.size()) imp.used_mask[iit->second] |= Impl::CAP_NEED_VAL;
                    std::vector<int32_t> fallback_ids;
                    const std::vector<int32_t> * id_ptr = !nd.aux_i32.empty() ? &nd.aux_i32
                        : ((iit != imp.ptr_to_idx.end() && !imp.nodes[iit->second].val_i32.empty())
                           ? &imp.nodes[iit->second].val_i32 : nullptr);
                    if (!id_ptr && ids->op == GGML_OP_NONE && capture_tensor_i32(ids, fallback_ids)) {
                        id_ptr = &fallback_ids;
                    }
                    const int64_t ne0 = nd.ne[0], ne1 = nd.ne[1], ne2 = nd.ne[2], ne3 = nd.ne[3];
                    const int64_t ne11 = src1->ne[1];
                    const int64_t n20 = ids->ne[0], n21 = ids->ne[1];
                    if (!imp.is_model_weight(src1) && src1->ne[0] == ne0 && id_ptr && (int64_t) id_ptr->size() >= n20 * n21) {
                        auto & g1 = grads[src1];
                        const int64_t s1_nel = ne0 * ne11 * src1->ne[2] * src1->ne[3];
                        if ((int64_t) g1.size() != s1_nel) g1.assign((size_t) s1_nel, 0.0f);
                        for (int64_t i3 = 0; i3 < ne3; ++i3) {
                            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                                    const size_t id_pos = (size_t) ((i2 % n21) * n20 + (i1 % n20));
                                    const int32_t i11 = (*id_ptr)[id_pos];
                                    if (i11 < 0 || i11 >= ne11) continue;
                                    const size_t go_off = (size_t) (((i3 * ne2 + i2) * ne1 + i1) * ne0);
                                    const size_t d_off  = (size_t) i11 * (size_t) ne0;
                                    for (int64_t c = 0; c < ne0; ++c) g1[d_off + (size_t) c] += g_out[go_off + (size_t) c];
                                }
                            }
                        }
                    }
                    op_handled = (id_ptr != nullptr);
                }
                break;
            }
            case GGML_OP_FILL:
                op_handled = true;
                break;
            case GGML_OP_DEPTH_MIX: {
                int64_t cn[4] = {}, qn[4] = {}, sn[4] = {};
                const auto * cur = imp.get_val(nd.src[0], cn);
                const auto * query = imp.get_val(nd.src[1], qn);
                const auto * stack = imp.get_val(nd.src[2], sn);
                if (!cur || !query || (nd.src[2] && !stack)) break;
                float eps, scale;
                std::memcpy(&eps,   &nd.op_params[0], sizeof(float));
                std::memcpy(&scale, &nd.op_params[1], sizeof(float));
                const int64_t n = cn[0], T = cn[1], nq = qn[1], k = sn[1];
                std::vector<float> gc(cur->size()), gs(stack ? stack->size() : 0), gq(query->size());
                std::vector<double> prob(k + 1), dp(k + 1);
                std::vector<float> norm(n);
                for (int64_t t = 0; t < T; ++t) {
                    const float * x = cur->data() + t*n;
                    float * dx = gc.data() + t*n;
                    double ss = 0.0;
                    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * x[i];
                    const double inv = 1.0 / std::sqrt(ss / n + eps);
                    for (int64_t i = 0; i < n; ++i) norm[i] = (float) (x[i] * inv);
                    auto state = [&](int64_t j) { return j == k ? norm.data() : stack->data() + (t*k + j)*n; };
                    for (int64_t q = 0; q < nq; ++q) {
                        const float * w = query->data() + q*n;
                        const float * go = g_out.data() + (t*nq + q)*n;
                        double mx = -INFINITY;
                        for (int64_t j = 0; j <= k; ++j) {
                            const float * v = state(j);
                            prob[j] = scale * std::inner_product(v, v + n, w, 0.0);
                            dp[j] = std::inner_product(v, v + n, go, 0.0);
                            mx = std::max(mx, prob[j]);
                        }
                        double sum = 0.0;
                        for (double & p : prob) {
                            p = std::exp(p - mx);
                            sum += p;
                        }
                        const double mean = std::inner_product(prob.begin(), prob.end(), dp.begin(), 0.0) / sum;
                        for (int64_t j = 0; j <= k; ++j) {
                            const float * v = state(j);
                            float * dv = j == k ? dx : gs.data() + (t*k + j)*n;
                            const float p = (float) (prob[j] / sum);
                            const float ds = (float) (scale * p * (dp[j] - mean));
                            for (int64_t i = 0; i < n; ++i) {
                                dv[i] += p * go[i] + ds * w[i];
                                gq[q*n + i] += ds * v[i];
                            }
                        }
                    }
                    // Only the current state is normalized inside DEPTH_MIX.
                    const double dot = std::inner_product(norm.begin(), norm.end(), dx, 0.0) / n;
                    for (int64_t i = 0; i < n; ++i) dx[i] = (float) (inv * (dx[i] - norm[i] * dot));
                }
                accum_move_or_add(grads, nd.src[0], cn, std::move(gc), imp.n_threads);
                if (stack) accum_move_or_add(grads, nd.src[2], sn, std::move(gs), imp.n_threads);
                if (!imp.is_model_weight(nd.src[1])) accum_move_or_add(grads, nd.src[1], qn, std::move(gq), imp.n_threads);
                op_handled = true;
                break;
            }
            case GGML_OP_QWEN4_ATTN_GATE_MUL: {
                const ggml_tensor * cur    = nd.src[0];
                const ggml_tensor * q_full = nd.src[1];
                int64_t cn[4] = {}, qfn[4] = {};
                const auto * cv = imp.get_val(cur, cn);
                const auto * qv = imp.get_val(q_full, qfn);
                const int64_t hd = (int64_t) nd.op_params[0];
                if (cur && q_full && cv && qv && hd > 0 && (nel % hd) == 0 &&
                    (int64_t) cv->size() == nel && (int64_t) qv->size() == 2 * nel) {
                    std::vector<float> gc((size_t) nel), gqf((size_t) (2 * nel), 0.0f);
                    const int64_t n_chunks = nel / hd;
                    parallel_for_range(imp.n_threads, n_chunks, 256LL, [&](int64_t c0, int64_t c1) {
                        for (int64_t c = c0; c < c1; ++c) {
                            const float * cur_c = cv->data() + (size_t) c * (size_t) hd;
                            const float * go_c  = g_out.data() + (size_t) c * (size_t) hd;
                            const float * g_c   = qv->data() + (size_t) c * (size_t) (2 * hd) + (size_t) hd;
                            float *       gc_d  = gc.data() + (size_t) c * (size_t) hd;
                            float *       gqg_d = gqf.data() + (size_t) c * (size_t) (2 * hd) + (size_t) hd;
                            for (int64_t d = 0; d < hd; ++d) {
                                const float gv = std::clamp(g_c[d], -40.0f, 40.0f);
                                const float s  = 1.0f / (1.0f + std::exp(-gv));
                                const float go = go_c[d];
                                gc_d[d]  = go * s;
                                gqg_d[d] = go * cur_c[d] * s * (1.0f - s);
                            }
                        }
                    });
                    accum_move_or_add(grads, cur, cur->ne, std::move(gc), imp.n_threads);
                    accum_move_or_add(grads, q_full, q_full->ne, std::move(gqf), imp.n_threads);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_DSV4_HC_PRE: {
                const ggml_tensor * x = nd.src[0];
                const ggml_tensor * w = nd.src[1];
                int64_t xn[4] = {}, wn[4] = {};
                const auto * xv = imp.get_val(x, xn);
                const auto * wv = imp.get_val(w, wn);
                float scale = 1.0f;
                std::memcpy(&scale, &nd.op_params[0], sizeof(float));
                const bool gated = (nd.op_params[1] != 0);
                if (x && w && xv && wv && xn[0] > 0 && xn[1] > 0 && xn[2] > 0 &&
                    nd.ne[0] == xn[0] && nd.ne[1] == xn[2]) {
                    const int64_t n_embd = xn[0], hc = xn[1], T = xn[2];
                    const int64_t x_nel = n_embd * hc * T;
                    const int64_t w_nel = wn[0] * wn[1] * wn[2] * wn[3];
                    std::vector<float> gx((size_t) x_nel, 0.0f), gw((size_t) w_nel, 0.0f);
                    if (gated && wn[0] == n_embd && wn[1] == hc && wn[2] == T) {
                        for (int64_t it = 0; it < T; ++it) {
                            for (int64_t ih = 0; ih < hc; ++ih) {
                                const size_t x_off = (size_t) ((it * hc + ih) * n_embd);
                                const size_t d_off = (size_t) (it * n_embd);
                                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                                    const float gos = g_out[d_off + (size_t) i0] * scale;
                                    const float gv  = std::clamp((*wv)[x_off + (size_t) i0], -40.0f, 40.0f);
                                    const float s   = 1.0f / (1.0f + std::exp(-gv));
                                    gx[x_off + (size_t) i0] = gos * s;
                                    gw[x_off + (size_t) i0] = gos * (*xv)[x_off + (size_t) i0] * s * (1.0f - s);
                                }
                            }
                        }
                        op_handled = true;
                    } else if (!gated && wn[0] == hc && wn[1] == T) {
                        for (int64_t it = 0; it < T; ++it) {
                            for (int64_t ih = 0; ih < hc; ++ih) {
                                const float w_val = (*wv)[(size_t) (it * hc + ih)];
                                const size_t x_off = (size_t) ((it * hc + ih) * n_embd);
                                const size_t d_off = (size_t) (it * n_embd);
                                float dw_acc = 0.0f;
                                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                                    const float gos = g_out[d_off + (size_t) i0] * scale;
                                    gx[x_off + (size_t) i0] = gos * w_val;
                                    dw_acc += gos * (*xv)[x_off + (size_t) i0];
                                }
                                gw[(size_t) (it * hc + ih)] = dw_acc;
                            }
                        }
                        op_handled = true;
                    }
                    if (op_handled) {
                        accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);
                        accum_move_or_add(grads, w, w->ne, std::move(gw), imp.n_threads);
                    }
                }
                break;
            }
            case GGML_OP_DSV4_HC_POST: {
                const ggml_tensor * x        = nd.src[0];
                const ggml_tensor * residual = nd.src[1];
                const ggml_tensor * post     = nd.src[2];
                const ggml_tensor * comb     = nd.src[3];
                int64_t xn[4] = {}, rn[4] = {}, pn[4] = {}, cn[4] = {};
                const auto * xv = imp.get_val(x, xn);
                const auto * pv = imp.get_val(post, pn);
                const auto * rv = comb ? imp.get_val(residual, rn) : nullptr;
                const auto * cv = comb ? imp.get_val(comb, cn) : nullptr;
                if (x && residual && post && xv && pv &&
                    (!comb || (rv && cv && cn[0] == nd.ne[1] && cn[1] == nd.ne[1] && cn[2] == nd.ne[2]))) {
                    const int64_t n_embd = nd.ne[0], hc = nd.ne[1], T = nd.ne[2];
                    if (xn[0] == n_embd && xn[1] == T && pn[0] == hc && pn[1] == T &&
                        residual->ne[0] == n_embd && residual->ne[1] == hc && residual->ne[2] == T) {
                        std::vector<float> gx((size_t) (n_embd * T), 0.0f);
                        std::vector<float> gpost((size_t) (hc * T), 0.0f);
                        std::vector<float> gres((size_t) (n_embd * hc * T), 0.0f);
                        std::vector<float> gcomb;
                        if (comb) gcomb.assign((size_t) (hc * hc * T), 0.0f);
                        for (int64_t it = 0; it < T; ++it) {
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const float post_val = (*pv)[(size_t) (it * hc + idst)];
                                const size_t go_off  = (size_t) ((it * hc + idst) * n_embd);
                                const size_t x_off   = (size_t) (it * n_embd);
                                float dp = 0.0f;
                                for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                                    const float go = g_out[go_off + (size_t) i0];
                                    gx[x_off + (size_t) i0] += go * post_val;
                                    dp += go * (*xv)[x_off + (size_t) i0];
                                }
                                gpost[(size_t) (it * hc + idst)] = dp;
                                if (!comb) {
                                    for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                                        gres[go_off + (size_t) i0] += g_out[go_off + (size_t) i0];
                                    }
                                } else {
                                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                                        const float cv_val = (*cv)[(size_t) ((it * hc + isrc) * hc + idst)];
                                        const size_t r_off = (size_t) ((it * hc + isrc) * n_embd);
                                        float dc = 0.0f;
                                        for (int64_t i0 = 0; i0 < n_embd; ++i0) {
                                            const float go = g_out[go_off + (size_t) i0];
                                            gres[r_off + (size_t) i0] += go * cv_val;
                                            dc += go * (*rv)[r_off + (size_t) i0];
                                        }
                                        gcomb[(size_t) ((it * hc + isrc) * hc + idst)] += dc;
                                    }
                                }
                            }
                        }
                        accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);
                        accum_move_or_add(grads, post, post->ne, std::move(gpost), imp.n_threads);
                        accum_move_or_add(grads, residual, residual->ne, std::move(gres), imp.n_threads);
                        if (comb) accum_move_or_add(grads, comb, comb->ne, std::move(gcomb), imp.n_threads);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_DSV4_HC_COMB: {
                const ggml_tensor * mixes = nd.src[0];
                const ggml_tensor * scale = nd.src[1];
                const ggml_tensor * base  = nd.src[2];
                int64_t mn[4] = {}, sn[4] = {}, bn[4] = {};
                const auto * mv = imp.get_val(mixes, mn);
                const std::vector<float> * sv = !nd.aux_f32.empty() ? &nd.aux_f32 : (scale ? imp.get_val(scale, sn) : nullptr);
                const std::vector<float> * bv = !nd.aux_f32_2.empty() ? &nd.aux_f32_2 : (base ? imp.get_val(base, bn) : nullptr);
                if (mixes && scale && base && mv && sv && bv &&
                    !nd.aux_f32.empty()) {
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                } else if (mixes && scale && base && mv && sv && bv) {
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                }
                constexpr int64_t hc = 4;
                constexpr int64_t comb_offset = 2 * hc;
                constexpr int64_t hc_mix_dim  = (2 + hc) * hc;
                float eps = 1e-6f;
                int32_t n_iter = 1;
                std::memcpy(&eps, &nd.op_params[0], sizeof(float));
                std::memcpy(&n_iter, &nd.op_params[1], sizeof(int32_t));
                if (mixes && scale && base && mv && sv && bv &&
                    mn[0] == hc_mix_dim && sv->size() >= 3u && bv->size() >= (size_t) hc_mix_dim && n_iter > 0) {
                    const int64_t T = mn[1];
                    const float scale_comb = (*sv)[2];
                    std::vector<float> gmix(mv->size(), 0.0f);
                    std::vector<float> gscale(sv->size(), 0.0f);
                    std::vector<float> gbase(bv->size(), 0.0f);

                    auto norm_cols_bwd = [&](const float * prev, const float * post_m, float * g_mat) {
                        for (int64_t idst = 0; idst < hc; ++idst) {
                            double sum = (double) eps, dot = 0.0;
                            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                                const int64_t k = idst + hc * isrc;
                                sum += (double) prev[k];
                                dot += (double) g_mat[k] * (double) post_m[k];
                            }
                            const double inv_s = 1.0 / sum;
                            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                                const int64_t k = idst + hc * isrc;
                                g_mat[k] = (float) (((double) g_mat[k] - dot) * inv_s);
                            }
                        }
                    };
                    auto norm_rows_bwd = [&](const float * prev, const float * post_m, float * g_mat) {
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            double sum = (double) eps, dot = 0.0;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                sum += (double) prev[k];
                                dot += (double) g_mat[k] * (double) post_m[k];
                            }
                            const double inv_s = 1.0 / sum;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                g_mat[k] = (float) (((double) g_mat[k] - dot) * inv_s);
                            }
                        }
                    };

                    const int n_stages = 1 + 1 + 2 * (n_iter - 1);
                    std::vector<float> hist((size_t) n_stages * 16u);
                    for (int64_t it = 0; it < T; ++it) {
                        float * st0 = hist.data();
                        float p_sm[16];
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            float mx = -1e30f;
                            float vtmp[4];
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                const float xv = (*mv)[(size_t) (it * hc_mix_dim + comb_offset + k)];
                                const float bval = (*bv)[(size_t) (comb_offset + k)];
                                vtmp[idst] = xv * scale_comb + bval;
                                if (vtmp[idst] > mx) mx = vtmp[idst];
                            }
                            double se = 0.0;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                vtmp[idst] = std::exp(vtmp[idst] - mx);
                                se += (double) vtmp[idst];
                            }
                            const float inv_se = (float) (1.0 / se);
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                const float pk = vtmp[idst] * inv_se;
                                p_sm[k] = pk;
                                st0[k]  = pk + eps;
                            }
                        }
                        int st_idx = 1;
                        std::memcpy(hist.data() + (size_t) st_idx * 16u, st0, 16u * sizeof(float));
                        {
                            float * m = hist.data() + (size_t) st_idx * 16u;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                float s = eps;
                                for (int64_t isrc = 0; isrc < hc; ++isrc) s += m[idst + hc * isrc];
                                const float inv_s = 1.0f / s;
                                for (int64_t isrc = 0; isrc < hc; ++isrc) m[idst + hc * isrc] *= inv_s;
                            }
                        }
                        for (int32_t i = 1; i < n_iter; ++i) {
                            ++st_idx;
                            std::memcpy(hist.data() + (size_t) st_idx * 16u, hist.data() + (size_t) (st_idx - 1) * 16u, 16u * sizeof(float));
                            float * mr = hist.data() + (size_t) st_idx * 16u;
                            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                                float s = eps;
                                for (int64_t idst = 0; idst < hc; ++idst) s += mr[idst + hc * isrc];
                                const float inv_s = 1.0f / s;
                                for (int64_t idst = 0; idst < hc; ++idst) mr[idst + hc * isrc] *= inv_s;
                            }
                            ++st_idx;
                            std::memcpy(hist.data() + (size_t) st_idx * 16u, mr, 16u * sizeof(float));
                            float * mc = hist.data() + (size_t) st_idx * 16u;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                float s = eps;
                                for (int64_t isrc = 0; isrc < hc; ++isrc) s += mc[idst + hc * isrc];
                                const float inv_s = 1.0f / s;
                                for (int64_t isrc = 0; isrc < hc; ++isrc) mc[idst + hc * isrc] *= inv_s;
                            }
                        }

                        float g_mat[16];
                        std::memcpy(g_mat, g_out.data() + (size_t) it * 16u, 16u * sizeof(float));
                        int cur = n_stages - 1;
                        for (int32_t i = n_iter - 1; i >= 1; --i) {
                            norm_cols_bwd(hist.data() + (size_t) (cur - 1) * 16u, hist.data() + (size_t) cur * 16u, g_mat);
                            --cur;
                            norm_rows_bwd(hist.data() + (size_t) (cur - 1) * 16u, hist.data() + (size_t) cur * 16u, g_mat);
                            --cur;
                        }
                        norm_cols_bwd(hist.data(), hist.data() + 16u, g_mat);

                        // Softmax VJP through C_0 = p_sm + eps
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            double dot = 0.0;
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                dot += (double) p_sm[k] * (double) g_mat[k];
                            }
                            for (int64_t idst = 0; idst < hc; ++idst) {
                                const int64_t k = idst + hc * isrc;
                                const float dv = (float) ((double) p_sm[k] * ((double) g_mat[k] - dot));
                                const size_t m_idx = (size_t) (it * hc_mix_dim + comb_offset + k);
                                gmix[m_idx]  = dv * scale_comb;
                                gscale[2]   += dv * (*mv)[m_idx];
                                gbase[(size_t) (comb_offset + k)] += dv;
                            }
                        }
                    }
                    accum_move_or_add(grads, mixes, mixes->ne, std::move(gmix), imp.n_threads);
                    if (!imp.is_model_weight(scale)) accum_broadcast(grads, scale, scale->ne, gscale.data(), scale->ne, 1.0f);
                    if (!imp.is_model_weight(base))  accum_broadcast(grads, base, base->ne, gbase.data(), base->ne, 1.0f);
                    op_handled = true;
                }
                break;
            }
            case GGML_OP_DSV4_HC_DOWN: {
                const ggml_tensor * x        = nd.src[0];
                const ggml_tensor * w_norm   = nd.src[1];
                const ggml_tensor * w_down   = nd.src[2];
                const ggml_tensor * w_inject = nd.src[3];
                int64_t xn[4] = {}, wnn[4] = {};
                const auto * xv  = imp.get_val(x, xn);
                const auto * wnv = imp.get_val(w_norm, wnn);
                float eps = 1e-6f, lo_scale = 1.0f, inj_scale = 1.0f;
                int32_t hc_inj = 0;
                std::memcpy(&eps,       &nd.op_params[0], sizeof(float));
                std::memcpy(&hc_inj,    &nd.op_params[1], sizeof(int32_t));
                std::memcpy(&lo_scale,  &nd.op_params[2], sizeof(float));
                std::memcpy(&inj_scale, &nd.op_params[3], sizeof(float));
                if (x && w_norm && w_down && xv && wnv && xn[0] > 0 && xn[1] > 0 && xn[2] > 0) {
                    const int64_t n_embd = xn[0], hc = xn[1], T = xn[2];
                    const int64_t R = w_down->ne[1];
                    std::vector<float> wd_f32, wi_f32;
                    const bool ok_wd = (w_down->ne[0] == hc * n_embd) && dequantize_weight_rows_f32(w_down, 0, R, 0, wd_f32, imp.n_threads);
                    const bool ok_wi = (!w_inject) || (w_inject->ne[0] == hc * n_embd && w_inject->ne[1] == hc_inj &&
                                                       dequantize_weight_rows_f32(w_inject, 0, hc_inj, 0, wi_f32, imp.n_threads));
                    if (ok_wd && ok_wi && nel == (R + hc_inj + hc) * T) {
                        std::vector<float> gx((size_t) (n_embd * hc * T), 0.0f);
                        std::vector<float> gwn((size_t) (n_embd * hc), 0.0f);
                        const bool need_wd_grad = (w_down->type == GGML_TYPE_F32) && !imp.is_model_weight(unwrap_weight_tensor(w_down));
                        const bool need_wi_grad = w_inject && (w_inject->type == GGML_TYPE_F32) && !imp.is_model_weight(unwrap_weight_tensor(w_inject));
                        std::vector<float> gwd(need_wd_grad ? (size_t) (R * hc * n_embd) : 0u, 0.0f);
                        std::vector<float> gwi(need_wi_grad ? (size_t) (hc_inj * hc * n_embd) : 0u, 0.0f);

                        const ggml_tensor * wu_d = unwrap_weight_tensor(w_down);
                        const ggml_tensor * wu_i = w_inject ? unwrap_weight_tensor(w_inject) : nullptr;
                        const bool want_lin_hooks = hooks.on_linear &&
                            ((wu_d && imp.is_model_weight(wu_d) && (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_d->name), wu_d))) ||
                             (wu_i && imp.is_model_weight(wu_i) && (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_i->name), wu_i))));
                        std::vector<float> X_norm_hook(want_lin_hooks ? (size_t) (T * hc * n_embd) : 0u);
                        std::vector<float> G_d_hook(want_lin_hooks ? (size_t) (T * R) : 0u);
                        std::vector<float> G_i_hook((want_lin_hooks && w_inject) ? (size_t) (T * hc_inj) : 0u);

                        std::vector<float> r_s((size_t) hc), u_s((size_t) (hc * n_embd));
                        std::vector<float> z_ds((size_t) (R * hc)), z_is((size_t) (hc_inj * hc));
                        std::vector<float> gz_d((size_t) R), gz_i((size_t) hc_inj), dr((size_t) hc);

                        for (int64_t t = 0; t < T; ++t) {
                            for (int64_t s = 0; s < hc; ++s) {
                                const float * xr = xv->data() + (size_t) ((t * hc + s) * n_embd);
                                const float * gr = wnv->data() + (size_t) (s * n_embd);
                                double s2 = 0.0;
                                for (int64_t i = 0; i < n_embd; ++i) {
                                    s2 += (double) xr[i] * (double) xr[i];
                                    u_s[(size_t) (s * n_embd + i)] = xr[i] * gr[i];
                                }
                                r_s[(size_t) s] = 1.0f / std::sqrt((float) (s2 / (double) n_embd) + eps);
                                if (want_lin_hooks) {
                                    float * xh = X_norm_hook.data() + (size_t) ((t * hc + s) * n_embd);
                                    for (int64_t i = 0; i < n_embd; ++i) xh[i] = r_s[(size_t) s] * u_s[(size_t) (s * n_embd + i)];
                                }
                            }
                            for (int64_t k = 0; k < R; ++k) {
                                const float * wr = wd_f32.data() + (size_t) k * (size_t) (hc * n_embd);
                                float total = 0.0f;
                                for (int64_t s = 0; s < hc; ++s) {
                                    double acc = 0.0;
                                    const float * ws = wr + (size_t) (s * n_embd);
                                    const float * us = u_s.data() + (size_t) (s * n_embd);
                                    for (int64_t i = 0; i < n_embd; ++i) acc += (double) ws[i] * (double) us[i];
                                    z_ds[(size_t) (k * hc + s)] = (float) acc;
                                    total += r_s[(size_t) s] * (float) acc;
                                }
                                const float v = lo_scale * total;
                                const float gd = g_out[(size_t) (t * R + k)] * silu_deriv_f(v) * lo_scale;
                                gz_d[(size_t) k] = gd;
                                if (want_lin_hooks) G_d_hook[(size_t) (t * R + k)] = gd;
                            }
                            for (int64_t kr = 0; kr < hc_inj; ++kr) {
                                const float * wr = wi_f32.data() + (size_t) kr * (size_t) (hc * n_embd);
                                float total = 0.0f;
                                for (int64_t s = 0; s < hc; ++s) {
                                    double acc = 0.0;
                                    const float * ws = wr + (size_t) (s * n_embd);
                                    const float * us = u_s.data() + (size_t) (s * n_embd);
                                    for (int64_t i = 0; i < n_embd; ++i) acc += (double) ws[i] * (double) us[i];
                                    z_is[(size_t) (kr * hc + s)] = (float) acc;
                                    total += r_s[(size_t) s] * (float) acc;
                                }
                                const float v = std::clamp(inj_scale * total, -40.0f, 40.0f);
                                const float sig = 1.0f / (1.0f + std::exp(-v));
                                const float gi = g_out[(size_t) (R * T + t * hc_inj + kr)] * (2.0f * sig * (1.0f - sig)) * inj_scale;
                                gz_i[(size_t) kr] = gi;
                                if (want_lin_hooks) G_i_hook[(size_t) (t * hc_inj + kr)] = gi;
                            }
                            for (int64_t s = 0; s < hc; ++s) {
                                double d_r = (double) g_out[(size_t) ((R + hc_inj) * T + t * hc + s)];
                                for (int64_t k = 0; k < R; ++k)       d_r += (double) gz_d[(size_t) k] * (double) z_ds[(size_t) (k * hc + s)];
                                for (int64_t kr = 0; kr < hc_inj; ++kr) d_r += (double) gz_i[(size_t) kr] * (double) z_is[(size_t) (kr * hc + s)];
                                const float rval = r_s[(size_t) s];
                                const double coef_r = -d_r * (double) rval * (double) rval * (double) rval / (double) n_embd;
                                const float * xr  = xv->data() + (size_t) ((t * hc + s) * n_embd);
                                const float * gnr = wnv->data() + (size_t) (s * n_embd);
                                float * dx_r = gx.data() + (size_t) ((t * hc + s) * n_embd);
                                float * dwn_r = gwn.data() + (size_t) (s * n_embd);
                                for (int64_t i = 0; i < n_embd; ++i) {
                                    double du = 0.0;
                                    for (int64_t k = 0; k < R; ++k) {
                                        const double gzd = (double) gz_d[(size_t) k];
                                        du += gzd * (double) wd_f32[(size_t) k * (size_t) (hc * n_embd) + (size_t) (s * n_embd + i)];
                                        if (need_wd_grad) gwd[(size_t) k * (size_t) (hc * n_embd) + (size_t) (s * n_embd + i)] += (float) (gzd * (double) rval * (double) u_s[(size_t) (s * n_embd + i)]);
                                    }
                                    for (int64_t kr = 0; kr < hc_inj; ++kr) {
                                        const double gzi = (double) gz_i[(size_t) kr];
                                        du += gzi * (double) wi_f32[(size_t) kr * (size_t) (hc * n_embd) + (size_t) (s * n_embd + i)];
                                        if (need_wi_grad) gwi[(size_t) kr * (size_t) (hc * n_embd) + (size_t) (s * n_embd + i)] += (float) (gzi * (double) rval * (double) u_s[(size_t) (s * n_embd + i)]);
                                    }
                                    du *= (double) rval;
                                    dx_r[i]  += (float) (coef_r * (double) xr[i] + du * (double) gnr[i]);
                                    dwn_r[i] += (float) (du * (double) xr[i]);
                                }
                            }
                        }
                        if (want_lin_hooks) {
                            if (wu_d && wu_d == wu_i && imp.is_model_weight(wu_d) && wu_d->ne[1] == R + hc_inj) {
                                std::vector<float> G_comb((size_t) (T * (R + hc_inj)));
                                for (int64_t t = 0; t < T; ++t) {
                                    std::memcpy(G_comb.data() + (size_t) t * (size_t) (R + hc_inj), G_d_hook.data() + (size_t) t * (size_t) R, (size_t) R * sizeof(float));
                                    std::memcpy(G_comb.data() + (size_t) t * (size_t) (R + hc_inj) + (size_t) R, G_i_hook.data() + (size_t) t * (size_t) hc_inj, (size_t) hc_inj * sizeof(float));
                                }
                                imp.any_hook_fired_this_seq = true;
                                hooks.on_linear(GraphInspector::canonical_tensor_name(wu_d->name), wu_d,
                                                X_norm_hook.data(), nullptr, G_comb.data(), T, R + hc_inj, hc * n_embd);
                            } else {
                                if (wu_d && imp.is_model_weight(wu_d) && wu_d->ne[1] == R) {
                                    imp.any_hook_fired_this_seq = true;
                                    hooks.on_linear(GraphInspector::canonical_tensor_name(wu_d->name), wu_d,
                                                    X_norm_hook.data(), nullptr, G_d_hook.data(), T, R, hc * n_embd);
                                }
                                if (wu_i && imp.is_model_weight(wu_i) && wu_i->ne[1] == hc_inj) {
                                    imp.any_hook_fired_this_seq = true;
                                    hooks.on_linear(GraphInspector::canonical_tensor_name(wu_i->name), wu_i,
                                                    X_norm_hook.data(), nullptr, G_i_hook.data(), T, hc_inj, hc * n_embd);
                                }
                            }
                        }
                        accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);
                        accum_move_or_add(grads, w_norm, w_norm->ne, std::move(gwn), imp.n_threads);
                        if (need_wd_grad) accum_broadcast(grads, w_down, w_down->ne, gwd.data(), w_down->ne, 1.0f);
                        if (need_wi_grad) accum_broadcast(grads, w_inject, w_inject->ne, gwi.data(), w_inject->ne, 1.0f);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_DSV4_HC_UP: {
                const ggml_tensor * x      = nd.src[0];
                const ggml_tensor * w_norm = nd.src[1];
                const ggml_tensor * dn     = nd.src[2];
                const ggml_tensor * w_up   = nd.src[3];
                int64_t xn[4] = {}, wnn[4] = {}, dnn[4] = {};
                const auto * xv  = imp.get_val(x, xn);
                const auto * wnv = imp.get_val(w_norm, wnn);
                const auto * dnv = imp.get_val(dn, dnn);
                float out_scale = 1.0f;
                int32_t hc_inj = 0;
                std::memcpy(&out_scale, &nd.op_params[0], sizeof(float));
                std::memcpy(&hc_inj,    &nd.op_params[1], sizeof(int32_t));
                if (x && w_norm && dn && w_up && xv && wnv && dnv && xn[0] > 0 && xn[1] > 0 && xn[2] > 0) {
                    const int64_t n_embd = xn[0], hc = xn[1], T = xn[2];
                    const int64_t R = w_up->ne[0];
                    std::vector<float> wup_f32;
                    if (w_up->ne[1] == hc * n_embd && R > 0 && (int64_t) dnv->size() == (R + hc_inj + hc) * T &&
                        nd.ne[0] == n_embd && nd.ne[1] == T &&
                        dequantize_weight_rows_f32(w_up, 0, hc * n_embd, 0, wup_f32, imp.n_threads)) {
                        const float * act = dnv->data();
                        const float * r   = dnv->data() + (size_t) ((R + hc_inj) * T);
                        std::vector<float> gx((size_t) (n_embd * hc * T), 0.0f);
                        std::vector<float> gwn((size_t) (n_embd * hc), 0.0f);
                        std::vector<float> gdn(dnv->size(), 0.0f);
                        const ggml_tensor * wu_up = unwrap_weight_tensor(w_up);
                        const bool need_wup_grad = (w_up->type == GGML_TYPE_F32) && !imp.is_model_weight(wu_up);
                        std::vector<float> gwup(need_wup_grad ? (size_t) (hc * n_embd * R) : 0u, 0.0f);
                        const bool want_lin_up = hooks.on_linear && wu_up && imp.is_model_weight(wu_up) &&
                            (!imp.need_linear_y_fn || imp.need_linear_y_fn(GraphInspector::canonical_tensor_name(wu_up->name), wu_up));
                        std::vector<float> G_up_hook(want_lin_up ? (size_t) (T * hc * n_embd) : 0u);

                        for (int64_t t = 0; t < T; ++t) {
                            const float * at = act + (size_t) (t * R);
                            const float * got = g_out.data() + (size_t) (t * n_embd);
                            float * g_at = gdn.data() + (size_t) (t * R);
                            for (int64_t s = 0; s < hc; ++s) {
                                const float rs = r[(size_t) (t * hc + s)];
                                const float * xr  = xv->data() + (size_t) ((t * hc + s) * n_embd);
                                const float * gnr = wnv->data() + (size_t) (s * n_embd);
                                float * dx_r = gx.data() + (size_t) ((t * hc + s) * n_embd);
                                float * dwn_r = gwn.data() + (size_t) (s * n_embd);
                                double dr_acc = 0.0;
                                for (int64_t i = 0; i < n_embd; ++i) {
                                    const size_t row_idx = (size_t) (s * n_embd + i);
                                    const float * wr = wup_f32.data() + row_idx * (size_t) R;
                                    double g = 0.0;
                                    for (int64_t k = 0; k < R; ++k) g += (double) wr[k] * (double) at[k];
                                    const float gc = std::clamp((float) g, -40.0f, 40.0f);
                                    const float sig = 1.0f / (1.0f + std::exp(-gc));
                                    const float go = got[i] * out_scale;
                                    const float xn_val = xr[i] * rs * gnr[i];
                                    const float dxn = go * sig;
                                    dx_r[i]  += dxn * rs * gnr[i];
                                    dwn_r[i] += dxn * xr[i] * rs;
                                    dr_acc   += (double) dxn * (double) xr[i] * (double) gnr[i];
                                    const float dg = go * xn_val * sig * (1.0f - sig);
                                    if (want_lin_up) G_up_hook[(size_t) t * (size_t) (hc * n_embd) + row_idx] = dg;
                                    for (int64_t k = 0; k < R; ++k) {
                                        g_at[k] += dg * wr[k];
                                        if (need_wup_grad) gwup[row_idx * (size_t) R + (size_t) k] += dg * at[k];
                                    }
                                }
                                gdn[(size_t) ((R + hc_inj) * T + t * hc + s)] += (float) dr_acc;
                            }
                        }
                        if (want_lin_up) {
                            imp.any_hook_fired_this_seq = true;
                            hooks.on_linear(GraphInspector::canonical_tensor_name(wu_up->name), wu_up,
                                            act, nullptr, G_up_hook.data(), T, hc * n_embd, R);
                        }
                        accum_move_or_add(grads, x, x->ne, std::move(gx), imp.n_threads);
                        accum_move_or_add(grads, w_norm, w_norm->ne, std::move(gwn), imp.n_threads);
                        accum_move_or_add(grads, dn, dn->ne, std::move(gdn), imp.n_threads);
                        if (need_wup_grad) accum_broadcast(grads, w_up, w_up->ne, gwup.data(), w_up->ne, 1.0f);
                        op_handled = true;
                    }
                }
                break;
            }
            case GGML_OP_SSM_CONV: {
                const bool is_tree = (nd.op_params[GGML_TREE1SEQ_CONV_OP_PARAM] == GGML_TREE1SEQ_CONV_MAGIC);
                const bool is_leaf = (nd.op_params[0] != 0);
                if (imp.enable_gdn_grad && !is_tree && !is_leaf && nd.src[0] && nd.src[1]) {
                    const int64_t nc  = nd.src[1]->ne[0];
                    const int64_t ncs = nd.src[0]->ne[0];
                    const int64_t nr  = nd.src[0]->ne[1];
                    const int64_t n_t = nd.ne[1];
                    const int64_t n_s = nd.ne[2];
                    if ((size_t) idx < imp.used_mask.size()) imp.used_mask[(size_t) idx] |= Impl::CAP_NEED_AUX;
                    if (nd.ne[0] == nr && ncs == nc - 1 + n_t && (int64_t) nd.aux_f32.size() == nc * nr) {
                        std::vector<float> gs0((size_t) (ncs * nr * n_s), 0.0f);
                        if (amp_ssm_conv_bwd_cpu(g_out.data(), nd.aux_f32.data(), nc, ncs, nr, n_t, n_s, gs0.data(), imp.n_threads)) {
                            accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gs0), imp.n_threads);
                            op_handled = true;
                        }
                    }
                }
                if (!op_handled) {
                    record_drop(nd.op, g_out, nel, imp.enable_gdn_grad ? "incomplete capture on" : "disabled gdn_grad on");
                }
                break;
            }
            case GGML_OP_GATED_DELTA_NET: {
                const bool is_tree   = (nd.op_params[GGML_TREE1SEQ_GDN_OP_PARAM] == GGML_TREE1SEQ_GDN_MAGIC);
                const bool has_pref  = (nd.op_params[2] > 0);
                if (imp.enable_gdn_grad && !is_tree && !has_pref &&
                    nd.src[0] && nd.src[1] && nd.src[2] && nd.src[3] && nd.src[4] && nd.src[5]) {
                    int64_t qn[4] = {}, kn[4] = {}, vn[4] = {}, gn[4] = {}, bn[4] = {}, sn[4] = {};
                    const auto * qv = imp.get_val(nd.src[0], qn);
                    const auto * kv = imp.get_val(nd.src[1], kn);
                    const auto * vv = imp.get_val(nd.src[2], vn);
                    const auto * gv = imp.get_val(nd.src[3], gn);
                    const auto * bv = imp.get_val(nd.src[4], bn);
                    const auto * sv = imp.get_val(nd.src[5], sn);
                    if (qv && kv && vv && gv && bv && sv) {
                        const int64_t S_v = vn[0], H = vn[1], T = vn[2], B = vn[3];
                        const int64_t H_q = qn[1], H_k = kn[1], B_q = qn[3], B_k = kn[3], G_d = gn[0];
                        const int64_t attn_elems = S_v * H * T * B;
                        const bool state_ok = ((int64_t) sv->size() == S_v * S_v * H * B);
                        if (state_ok && S_v > 0 && attn_elems > 0 && attn_elems <= nel &&
                            qn[0] == S_v && kn[0] == S_v && qn[2] == T && kn[2] == T &&
                            gn[1] == H && gn[2] == T && gn[3] == B &&
                            bn[0] == 1 && bn[1] == H && bn[2] == T && bn[3] == B) {
                            std::vector<float> gq(qv->size()), gk(kv->size()), gvv(vv->size()), gg(gv->size()), gbeta(bv->size());
                            if (amp_gdn_bwd_cpu(
                                    qv->data(), kv->data(), vv->data(), gv->data(), bv->data(),
                                    sv->data(),
                                    g_out.data(),
                                    S_v, H, H_q, H_k, T, B, B_q, B_k, G_d,
                                    gq.data(), gk.data(), gvv.data(), gg.data(), gbeta.data(), nullptr, imp.n_threads)) {
                                accum_move_or_add(grads, nd.src[0], nd.src[0]->ne, std::move(gq), imp.n_threads);
                                accum_move_or_add(grads, nd.src[1], nd.src[1]->ne, std::move(gk), imp.n_threads);
                                accum_move_or_add(grads, nd.src[2], nd.src[2]->ne, std::move(gvv), imp.n_threads);
                                accum_move_or_add(grads, nd.src[3], nd.src[3]->ne, std::move(gg), imp.n_threads);
                                accum_move_or_add(grads, nd.src[4], nd.src[4]->ne, std::move(gbeta), imp.n_threads);
                                op_handled = true;
                            }
                        }
                    }
                }
                if (!op_handled) {
                    record_drop(nd.op, g_out, nel, imp.enable_gdn_grad ? "incomplete capture on" : "disabled gdn_grad on");
                }
                break;
            }
            default: {
                record_drop(nd.op, g_out, nel, "unhandled op");
                if (imp.strict_unhandled) {
                    if (err_out) *err_out = amp_tape_strict_drop_msg(ggml_op_name(nd.op), "unhandled op");
                    return false;
                }
                break;
            }
        }
#ifdef AMP_HAVE_TAPE_LIVE
        if (imp.live_miss_hard_fail) {
            if (err_out) *err_out = "amp-tape-live mid-sweep MISS after hook already fired (rerun with AMP_TAPE_LIVENESS=0)";
            return false;
        }
#endif
        if (!op_handled && !drop_recorded) {
            record_drop(nd.op, g_out, nel, "incomplete input/aux capture on");
            if (imp.strict_unhandled) {
                if (err_out) *err_out = std::string("incomplete input/aux capture in reverse tape: ") + ggml_op_name(nd.op);
                return false;
            }
        }
        elem_arena.release(std::move(g_out));
    }

    // Single end-of-sequence sync for all async GPU-tape kernels, then drain if caller requested host grads.
    if (gpu_ready) {
        if (!amp_polish_gpu_sync()) {
            if (err_out) *err_out = "GPU tape final stream synchronization failed";
            return false;
        }
    }
    if (gpu_ready && !gpu_grads.empty() && (materialize_out_grads || (imp.polish_mode && hooks.on_norm_weight))) {
        std::vector<const ggml_tensor *> keys;
        keys.reserve(gpu_grads.size());
        for (const auto & kv : gpu_grads) keys.push_back(kv.first);
        for (const ggml_tensor * k : keys) flush_gpu_grad_to_host(k);
    }

    // Warn loudly when Pass B backward fell back from GPU direct dequant/GEMM to CPU.
    if (imp.use_cuda) {
        const uint64_t f_mm_d   = imp.cpu_mm_deq_fallbacks.load(std::memory_order_relaxed);
        const uint64_t f_mm_g   = imp.cpu_mm_gemm_fallbacks.load(std::memory_order_relaxed);
        const uint64_t f_mmid_d = imp.cpu_mmid_deq_fallbacks.load(std::memory_order_relaxed);
        const uint64_t f_mmid_g = imp.cpu_mmid_gemm_fallbacks.load(std::memory_order_relaxed);
        if (f_mm_d || f_mm_g || f_mmid_d || f_mmid_g) {
            fprintf(stderr, "[amp-tape] WARNING: Pass B CPU backward fallbacks detected: "
                    "dense(deq=%llu gemm=%llu) moe(deq=%llu gemm=%llu)\n",
                    (unsigned long long) f_mm_d, (unsigned long long) f_mm_g,
                    (unsigned long long) f_mmid_d, (unsigned long long) f_mmid_g);
        }
    }

    // A transformed norm (e.g. SCALE before MUL) reaches its leaf through the ordinary VJP instead of the direct MUL hook.
    if (imp.polish_mode && hooks.on_norm_weight) {
        for (const auto & kv : grads) {
            const ggml_tensor * w = kv.first;
            if (w && ggml_is_vector(w) && imp.is_model_weight(w) && (int64_t) kv.second.size() == w->ne[0]) {
                const std::string name = GraphInspector::canonical_tensor_name(w->name);
                if (name.find("norm") != std::string::npos && name.find("bias") == std::string::npos) {
                    imp.any_hook_fired_this_seq = true;
                    hooks.on_norm_weight(name, w, kv.second.data(), w->ne[0]);
                }
            }
        }
    }
    if (imp.strict_unhandled && imp.n_dropped_ops > 0) {
        if (err_out) *err_out = amp_tape_strict_drop_msg(imp.first_dropped_op, nullptr, imp.n_dropped_ops);
        return false;
    }
    return true;
}

// =================================================================================================
// 3. `.ampyaqa` Atomic Binary Format Writer/Reader + Native YAQA Collection Driver
// =================================================================================================

namespace {

static constexpr char     AMPYAQ_MAGIC[8]    = { 'A', 'M', 'P', 'Y', 'A', 'Q', '0', '1' };

struct YaqaFileHdr {
    char     magic[8];
    uint32_t version;
    uint32_t endian_magic;
    uint64_t model_file_size;
    uint8_t  model_sha256[32];
    uint64_t toc_off;
    uint64_t toc_size;
    uint64_t toc_count;
    uint8_t  toc_sha256[32];
};

static bool pack_full_to_triu_f32(const double * full, int64_t N, std::vector<float> & triu) {
    const size_t ntri = (size_t) N * (size_t) (N + 1) / 2u;
    triu.resize(ntri);
    size_t pos = 0;
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = r; c < N; ++c) {
            triu[pos++] = (float) (0.5 * (full[(size_t) r * (size_t) N + (size_t) c] +
                                          full[(size_t) c * (size_t) N + (size_t) r]));
        }
    }
    return true;
}

static void normalize_diag_vec_f64_to_f32(const double * src, int64_t N, std::vector<float> & dst) {
    dst.assign((size_t) N, 1.0f);
    if (!src || N <= 0) return;
    double sum = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const double v = std::isfinite(src[i]) ? std::max(0.0, src[i]) : 0.0;
        sum += v;
    }
    const double mean = sum / (double) N;
    if (!(mean > 1e-30) || !std::isfinite(mean)) return;
    double mean2 = 0.0;
    std::vector<double> tmp((size_t) N);
    for (int64_t i = 0; i < N; ++i) {
        const double v = std::isfinite(src[i]) ? std::max(0.0, src[i]) : 0.0;
        tmp[(size_t) i] = std::max(1e-6, v / mean);
        mean2 += tmp[(size_t) i];
    }
    mean2 /= (double) N;
    const double inv2 = (mean2 > 1e-30) ? (1.0 / mean2) : 1.0;
    for (int64_t i = 0; i < N; ++i) dst[(size_t) i] = (float) (tmp[(size_t) i] * inv2);
}

static double compute_cal_raw_b_mean(const AmpHessGroupData & hg) {
    if (hg.K <= 0) return 1.0;
    auto triu_mean = [&](const float * triu) -> double {
        if (!triu) return 0.0;
        double s = 0.0;
        size_t pos = 0;
        for (int64_t r = 0; r < hg.K; ++r) {
            const double v = std::isfinite(triu[pos]) ? std::max(0.0, (double) triu[pos]) : 0.0;
            s += v;
            pos += (size_t) (hg.K - r);
        }
        return s / (double) hg.K;
    };
    if (hg.kind == AMP_HESS_FULL_TRIU) {
        if ((int64_t) hg.diag_f64.size() >= hg.K) {
            double s = 0.0;
            for (int64_t c = 0; c < hg.K; ++c) s += std::isfinite(hg.diag_f64[(size_t) c]) ? std::max(0.0, hg.diag_f64[(size_t) c]) : 0.0;
            const double m = s / (double) hg.K;
            if (m > 0.0 && std::isfinite(m)) return m;
        }
        const double tm = triu_mean(hg.shared_triu_f32.data());
        return (tm > 0.0 && std::isfinite(tm)) ? tm : 1.0;
    }
    if (!hg.shared_triu_f32.empty()) {
        const double tm = triu_mean(hg.shared_triu_f32.data());
        if (tm > 0.0 && std::isfinite(tm)) return tm;
    }
    if ((hg.kind == AMP_HESS_DIAG_ONLY || hg.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) &&
        hg.n_experts > 0 && (int64_t) hg.diag_f64.size() >= hg.n_experts * hg.K) {
        double wsum = 0.0, dsum = 0.0;
        for (int64_t e = 0; e < hg.n_experts; ++e) {
            const double w = (!hg.expert_counts.empty() && (size_t) e < hg.expert_counts.size())
                ? (double) hg.expert_counts[(size_t) e] : 1.0;
            if (!hg.expert_counts.empty() && hg.expert_counts[(size_t) e] == 0u) continue;
            const double * de = hg.diag_f64.data() + (size_t) e * (size_t) hg.K;
            double es = 0.0;
            for (int64_t c = 0; c < hg.K; ++c) es += std::isfinite(de[(size_t) c]) ? std::max(0.0, de[(size_t) c]) : 0.0;
            if (es > 0.0) {
                dsum += w * (es / (double) hg.K);
                wsum += w;
            }
        }
        if (wsum > 0.0) return dsum / wsum;
    }
    return 1.0;
}

static void extract_cal_diag_norm_slices(
        const AmpHessGroupData & hg,
        int64_t K,
        int64_t E_expected,
        bool is_moe,
        std::vector<float> & out_norm) {
    const int64_t n_slices = is_moe ? std::max<int64_t>(1, E_expected) : 1;
    out_norm.assign((size_t) n_slices * (size_t) K, 1.0f);
    if (hg.K != K || K <= 0) return;

    const bool is_unaligned = is_moe && amp_is_unaligned_moe_name(hg.rep_name);
    for (int64_t e = 0; e < n_slices; ++e) {
        std::vector<double> d_rec;
        if (!AmpCalReader::reconstruct_slice_diag(hg, is_moe ? e : -1, d_rec) || (int64_t) d_rec.size() != K) {
            continue;
        }
        if (is_unaligned && hg.expert_counts.size() > (size_t) e && hg.expert_counts[(size_t) e] == 0u) {
            // Leave cold unaligned ffn_down_exps uniform 1.0f
            continue;
        }
        std::vector<float> slice_norm;
        normalize_diag_vec_f64_to_f32(d_rec.data(), K, slice_norm);
        std::memcpy(out_norm.data() + (size_t) e * (size_t) K, slice_norm.data(), (size_t) K * sizeof(float));
    }
}

} // namespace

double amp_yaqa_sample_fisher_grad_full(
        const float * logits,
        int32_t n_vocab,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out) {
    if (!logits || !gz_out || n_vocab <= 0) return -1.0;
    const int32_t draws = std::clamp<int32_t>(n_draws, 1, 8);

    float mx = -1e30f;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1.0;
        if (logits[v] > mx) mx = logits[v];
    }
    double se = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float ev = std::exp(logits[v] - mx);
        gz_out[v] = ev;
        se += (double) ev;
    }
    const double inv_se = 1.0 / std::max(se, 1e-30);
    for (int32_t v = 0; v < n_vocab; ++v) {
        gz_out[v] = (float) ((double) gz_out[v] * inv_se);
    }

    PortableRng tok_rng(rng_seed);
    std::array<std::pair<double, int32_t>, 8> u_ord{};
    for (int32_t d = 0; d < draws; ++d) {
        u_ord[(size_t) d] = { (double) (tok_rng.next_u64() >> 11) * (1.0 / 9007199254740992.0), d };
    }
    std::sort(u_ord.begin(), u_ord.begin() + draws,
              [](const auto & a, const auto & b) { return a.first < b.first; });

    int32_t last_pos = n_vocab - 1;
    for (int32_t v = n_vocab - 1; v >= 0; --v) {
        if (gz_out[v] > 0.0f) { last_pos = v; break; }
    }
    std::array<int32_t, 8> chosen_y{};
    chosen_y.fill(last_pos);
    int32_t next_d = 0;
    double cdf = 0.0;
    for (int32_t v = 0; v < n_vocab && next_d < draws; ++v) {
        cdf += (double) gz_out[v];
        while (next_d < draws && cdf >= u_ord[(size_t) next_d].first) {
            chosen_y[(size_t) u_ord[(size_t) next_d].second] = v;
            ++next_d;
        }
    }

    double nll_sum = 0.0;
    for (int32_t d = 0; d < draws; ++d) {
        const double py = std::max((double) gz_out[chosen_y[(size_t) d]], 1e-30);
        nll_sum += -std::log(py);
    }
    for (int32_t d = 1; d < draws; ++d) {
        std::memcpy(gz_out + (size_t) d * (size_t) n_vocab, gz_out, (size_t) n_vocab * sizeof(float));
    }
    for (int32_t d = 0; d < draws; ++d) {
        gz_out[(size_t) d * (size_t) n_vocab + (size_t) chosen_y[(size_t) d]] -= 1.0f;
    }
    return nll_sum / (double) draws;
}

double amp_yaqa_sample_fisher_grad_sparse(
        const float * logits,
        int32_t n_vocab,
        AmpYaqaTarget target,
        int32_t sampler_top_k,
        double sampler_temp,
        double sampler_top_p,
        double sampler_min_p,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out) {
    if (!logits || !gz_out || n_vocab <= 0) return -1.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1.0;
    }

    kld_topk::sampler_params sp_eff;
    if (target == AMP_YAQA_TARGET_EAR50) {
        sp_eff.top_k = 50;
        sp_eff.temp  = 1.0;
        sp_eff.top_p = 1.0;
        sp_eff.min_p = 0.0;
    } else {
        sp_eff.top_k = std::clamp<int>(sampler_top_k, 1, kld_topk::MAX_SAMPLER_K);
        sp_eff.temp  = (sampler_temp > 1e-6) ? sampler_temp : 1.0;
        sp_eff.top_p = std::clamp(sampler_top_p, 1e-4, 1.0);
        sp_eff.min_p = std::clamp(sampler_min_p, 0.0, 1.0);
    }

    const int32_t draws = std::clamp<int32_t>(n_draws, 1, 8);
    const kld_topk::sampler_dist dp = kld_topk::apply_sampler(logits, n_vocab, sp_eff);
    std::memset(gz_out, 0, (size_t) draws * (size_t) n_vocab * sizeof(float));
    if (dp.n <= 0) return 0.0;

    const float inv_t_f = (float) ((sp_eff.temp > 1e-6) ? (1.0 / sp_eff.temp) : 1.0);
    for (int i = 0; i < dp.n; ++i) {
        gz_out[dp.id[i]] = (float) (dp.p[i] * (double) inv_t_f);
    }

    PortableRng tok_rng(rng_seed);
    std::array<std::pair<double, int32_t>, 8> u_ord{};
    for (int32_t d = 0; d < draws; ++d) {
        u_ord[(size_t) d] = { (double) (tok_rng.next_u64() >> 11) * (1.0 / 9007199254740992.0), d };
    }
    std::sort(u_ord.begin(), u_ord.begin() + draws,
              [](const auto & a, const auto & b) { return a.first < b.first; });

    std::array<int, 8> chosen_idx{};
    chosen_idx.fill(dp.n - 1);
    int32_t next_d = 0;
    double cdf = 0.0;
    for (int i = 0; i < dp.n && next_d < draws; ++i) {
        cdf += dp.p[i];
        while (next_d < draws && cdf >= u_ord[(size_t) next_d].first) {
            chosen_idx[(size_t) u_ord[(size_t) next_d].second] = i;
            ++next_d;
        }
    }

    double nll_sum = 0.0;
    for (int32_t d = 0; d < draws; ++d) {
        const double py = std::max(dp.p[chosen_idx[(size_t) d]], 1e-30);
        nll_sum += -std::log(py);
    }
    for (int32_t d = 1; d < draws; ++d) {
        std::memcpy(gz_out + (size_t) d * (size_t) n_vocab, gz_out, (size_t) n_vocab * sizeof(float));
    }
    for (int32_t d = 0; d < draws; ++d) {
        gz_out[(size_t) d * (size_t) n_vocab + (size_t) dp.id[chosen_idx[(size_t) d]]] -= inv_t_f;
    }
    return nll_sum / (double) draws;
}

namespace {

// Writes n_draws Rademacher-sqrt-Fisher scores for probabilities p [n] (ids optional: scatter into a zeroed V-stride
// buffer) scaled by `scale`. p_src may alias draw slot 0 of out: slot 0 is written last.
static void rademacher_scores(
        const float * p_src, const int32_t * ids, int32_t n, int32_t V, int32_t draws, float scale,
        PortableRng & rng, float * out) {
    std::array<PortableRng, 8> snap{ rng, rng, rng, rng, rng, rng, rng, rng };
    std::array<double, 8> alpha{};
    for (int32_t d = 0; d < draws; ++d) {
        snap[(size_t) d] = rng;
        double a = 0.0;
        uint64_t bits = 0;
        for (int32_t i = 0; i < n; ++i) {
            if ((i & 63) == 0) bits = rng.next_u64();
            const double u = std::sqrt(std::max(0.0, (double) p_src[i]));
            a += ((bits >> (i & 63)) & 1u) ? u : -u;
        }
        alpha[(size_t) d] = a;
    }
    for (int32_t d = draws - 1; d >= 0; --d) {
        PortableRng r = snap[(size_t) d];
        float * dst = out + (size_t) d * (size_t) V;
        const double a = alpha[(size_t) d];
        uint64_t bits = 0;
        for (int32_t i = 0; i < n; ++i) {
            if ((i & 63) == 0) bits = r.next_u64();
            const double p = std::max(0.0, (double) p_src[i]);
            const double u = std::sqrt(p);
            const double s = (((bits >> (i & 63)) & 1u) ? u : -u) - a * p;
            dst[ids ? ids[i] : i] = (float) (s * (double) scale);
        }
    }
}

} // namespace

double amp_yaqa_sample_rademacher_grad_full(
        const float * logits,
        int32_t n_vocab,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out) {
    if (!logits || !gz_out || n_vocab <= 0) return -1.0;
    const int32_t draws = std::clamp<int32_t>(n_draws, 1, 8);

    float mx = -1e30f;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1.0;
        if (logits[v] > mx) mx = logits[v];
    }
    double se = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float ev = std::exp(logits[v] - mx);
        gz_out[v] = ev;
        se += (double) ev;
    }
    const double inv_se = 1.0 / std::max(se, 1e-30);
    double ent = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double p = (double) gz_out[v] * inv_se;
        gz_out[v] = (float) p;
        if (p > 0.0) ent -= p * std::log(std::max(p, 1e-30));
    }

    PortableRng rng(rng_seed);
    rademacher_scores(gz_out, nullptr, n_vocab, n_vocab, draws, 1.0f, rng, gz_out);
    return std::max(0.0, ent);
}

double amp_yaqa_sample_rademacher_grad_sparse(
        const float * logits,
        int32_t n_vocab,
        AmpYaqaTarget target,
        int32_t sampler_top_k,
        double sampler_temp,
        double sampler_top_p,
        double sampler_min_p,
        int32_t n_draws,
        uint64_t rng_seed,
        float * gz_out) {
    if (!logits || !gz_out || n_vocab <= 0) return -1.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1.0;
    }

    kld_topk::sampler_params sp_eff;
    if (target == AMP_YAQA_TARGET_EAR50) {
        sp_eff.top_k = 50;
        sp_eff.temp  = 1.0;
        sp_eff.top_p = 1.0;
        sp_eff.min_p = 0.0;
    } else {
        sp_eff.top_k = std::clamp<int>(sampler_top_k, 1, kld_topk::MAX_SAMPLER_K);
        sp_eff.temp  = (sampler_temp > 1e-6) ? sampler_temp : 1.0;
        sp_eff.top_p = std::clamp(sampler_top_p, 1e-4, 1.0);
        sp_eff.min_p = std::clamp(sampler_min_p, 0.0, 1.0);
    }

    const int32_t draws = std::clamp<int32_t>(n_draws, 1, 8);
    const kld_topk::sampler_dist dp = kld_topk::apply_sampler(logits, n_vocab, sp_eff);
    std::memset(gz_out, 0, (size_t) draws * (size_t) n_vocab * sizeof(float));
    if (dp.n <= 0) return 0.0;

    std::vector<float>   q((size_t) dp.n);
    std::vector<int32_t> ids((size_t) dp.n);
    double ent = 0.0;
    for (int i = 0; i < dp.n; ++i) {
        q[(size_t) i]   = (float) dp.p[i];
        ids[(size_t) i] = (int32_t) dp.id[i];
        if (dp.p[i] > 0.0) ent -= dp.p[i] * std::log(std::max(dp.p[i], 1e-30));
    }
    const float inv_t_f = (float) ((sp_eff.temp > 1e-6) ? (1.0 / sp_eff.temp) : 1.0);
    PortableRng rng(rng_seed);
    rademacher_scores(q.data(), ids.data(), dp.n, n_vocab, draws, inv_t_f, rng, gz_out);
    return std::max(0.0, ent);
}

double amp_yaqa_sample_margin_grad(
        const float * logits,
        int32_t n_vocab,
        const AmpMarginGate & gate,
        uint64_t rng_seed,
        float * gz_out,
        double * out_gate_sum,
        float * out_p1) {
    if (out_gate_sum) *out_gate_sum = 0.0;
    if (out_p1) *out_p1 = 0.0f;
    if (!logits || !gz_out || n_vocab < 2 || !std::isfinite(gate.sigma0) || !(gate.sigma0 > 1e-12)) return -1.0;

    std::memset(gz_out, 0, (size_t) n_vocab * sizeof(float));

    const int32_t k_rivals = std::clamp<int32_t>(gate.top_k, 1, std::min<int32_t>(AMP_MARGIN_GATE_MAX_K, n_vocab - 1));
    const int32_t k_total  = k_rivals + 1;
    int32_t top_id[AMP_MARGIN_GATE_MAX_K + 1];
    float   top_z[AMP_MARGIN_GATE_MAX_K + 1];
    int32_t n_keep = 0;

    for (int32_t v = 0; v < n_vocab; ++v) {
        const float z = logits[v];
        if (!std::isfinite(z)) return -1.0;
        if (n_keep < k_total || z > top_z[n_keep - 1]) {
            int32_t pos = n_keep;
            if (n_keep < k_total) {
                ++n_keep;
            } else {
                pos = n_keep - 1;
            }
            while (pos > 0 && (z > top_z[pos - 1] || (z == top_z[pos - 1] && v < top_id[pos - 1]))) {
                top_z[pos]  = top_z[pos - 1];
                top_id[pos] = top_id[pos - 1];
                --pos;
            }
            top_z[pos]  = z;
            top_id[pos] = v;
        }
    }
    if (n_keep < 2) return 0.0;

    const double z0 = (double) top_z[0];
    double se = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        se += std::exp((double) logits[v] - z0);
    }
    const double p1 = 1.0 / std::max(se, 1.0);
    if (out_p1) *out_p1 = (float) p1;

    const double c = amp_smoothstep(gate.p_lo, gate.p_hi, p1);
    if (!(c > 0.0)) return 0.0;

    double a[AMP_MARGIN_GATE_MAX_K]{};
    double sum_a = 0.0;
    const int32_t nr = n_keep - 1;
    for (int32_t j = 0; j < nr; ++j) {
        const double m = z0 - (double) top_z[j + 1];
        a[j] = amp_margin_gate_weight(p1, m, gate);
        sum_a += a[j];
    }
    if (!(sum_a > 0.0)) return 0.0;

    // Cap total rival weight at 2 * a_2 to prevent multi-rival union-bound overcounting.
    const double cap_lim = 2.0 * a[0];
    const double scale   = (sum_a > cap_lim) ? (cap_lim / sum_a) : 1.0;
    const double eff_sum = sum_a * scale;
    if (out_gate_sum) *out_gate_sum = eff_sum;

    PortableRng rng(rng_seed);
    double s0 = 0.0;
    uint64_t bits = rng.next_u64();
    for (int32_t j = 0; j < nr; ++j) {
        const double wj = a[j] * scale;
        if (!(wj > 0.0)) continue;
        const double r = ((bits >> (j & 63)) & 1u) ? 1.0 : -1.0;
        const double s = std::sqrt(wj) * r;
        gz_out[top_id[j + 1]] = (float) (-s);
        s0 += s;
    }
    gz_out[top_id[0]] = (float) s0;
    return eff_sum;
}

static double weighted_median_pairs(std::vector<std::pair<double, double>> & vw) {
    if (vw.empty()) return 0.0;
    std::sort(vw.begin(), vw.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    double w_tot = 0.0;
    for (const auto & p : vw) w_tot += p.second;
    if (!(w_tot > 0.0) || !std::isfinite(w_tot)) return 0.0;
    const double half = 0.5 * w_tot;
    double cum = 0.0;
    for (const auto & p : vw) {
        cum += p.second;
        if (cum >= half) return p.first;
    }
    return vw.back().first;
}

uint64_t amp_yaqa_winsorize_margin_leverage(
        AmpMarginLeverageCap & cap,
        const float * G,
        int64_t N,
        int64_t M,
        const double * two_a,
        const double * fallback_two_a,
        float * scale_out,
        uint64_t * n_capped_out,
        double * max_ratio_out) {
    if (n_capped_out) *n_capped_out = 0;
    if (max_ratio_out) *max_ratio_out = 1.0;
    if (!G || !scale_out || N <= 0 || M <= 0) return 0;

    std::vector<double> g2((size_t) N, 0.0);
    for (int64_t t = 0; t < N; ++t) {
        const float * gt = G + (size_t) t * (size_t) M;
        double acc = 0.0;
        for (int64_t r = 0; r < M; ++r) acc += (double) gt[r] * (double) gt[r];
        g2[(size_t) t] = (std::isfinite(acc) && acc > 0.0) ? acc : 0.0;
        scale_out[t]   = 1.0f;
    }

    double med_rho = 0.0;
    if (cap.cap_mult > 1.0) {
        std::vector<std::pair<double, double>> pool;
        pool.reserve(cap.rho_ring.size() + (size_t) N);
        pool.insert(pool.end(), cap.rho_ring.begin(), cap.rho_ring.end());
        if (cap.rho_ring.size() < cap.tok_min_hist && two_a) {
            for (int64_t t = 0; t < N; ++t) {
                const double ga = two_a[t];
                if (std::isfinite(ga) && ga > 0.0 && g2[(size_t) t] > 0.0) {
                    const double fb = (fallback_two_a && std::isfinite(fallback_two_a[t]) && fallback_two_a[t] > 0.0)
                        ? fallback_two_a[t] : 0.0;
                    const double eff_ga = std::max(ga, fb);
                    const double rho = g2[(size_t) t] / eff_ga;
                    if (std::isfinite(rho) && rho > 0.0) {
                        pool.emplace_back(rho, ga);
                    }
                }
            }
        }
        med_rho = weighted_median_pairs(pool);
    }

    uint64_t n_capped = 0;
    double max_ratio = 1.0;
    const double rho_lim = cap.cap_mult * med_rho;
    for (int64_t t = 0; t < N; ++t) {
        const double gt2 = g2[(size_t) t];
        if (!(gt2 > 0.0)) {
            scale_out[t] = 0.0f;
            continue;
        }
        cap.raw_trace_sum += gt2;
        const double ga = (two_a && std::isfinite(two_a[t]) && two_a[t] > 0.0) ? two_a[t] : 0.0;
        const double fb = (fallback_two_a && std::isfinite(fallback_two_a[t]) && fallback_two_a[t] > 0.0)
            ? fallback_two_a[t] : 0.0;
        // Cap against max(own_gate, future_gate) so tokens with a tiny nonzero own gate that carry
        // upstream causal gradient from future fragile tokens are never falsely clipped.
        const double eff_ga = std::max(ga, fb);
        double mult = 1.0;
        if (eff_ga > 0.0) {
            double rho_eff = gt2 / eff_ga;
            if (cap.cap_mult > 1.0 && med_rho > 0.0 && rho_eff > rho_lim) {
                max_ratio = std::max(max_ratio, rho_eff / med_rho);
                mult = rho_lim / rho_eff;
                rho_eff = rho_lim;
                ++n_capped;
            }
            // Only own-gate tokens (ga > 0) enter the gate-weighted median ring.
            if (ga > 0.0 && cap.tok_window > 0 && std::isfinite(rho_eff) && rho_eff > 0.0) {
                if (cap.rho_ring.size() < cap.tok_window) {
                    cap.rho_ring.emplace_back(rho_eff, ga);
                } else {
                    cap.rho_ring[cap.ring_pos] = { rho_eff, ga };
                    cap.ring_pos = (cap.ring_pos + 1) % cap.tok_window;
                }
            }
        }
        scale_out[t] = (float) mult;
        const double ht = gt2 * mult;
        cap.cap_trace_sum += ht;
        cap.h_sum         += ht;
        cap.h_sq_sum      += ht * ht;
        cap.h_max          = std::max(cap.h_max, ht);
    }
    cap.n_capped += n_capped;
    cap.max_ratio = std::max(cap.max_ratio, max_ratio);
    if (n_capped_out) *n_capped_out = n_capped;
    if (max_ratio_out) *max_ratio_out = max_ratio;
    return n_capped;
}

void amp_yaqa_finalize_moe_flip_traces(
        int64_t E,
        const std::vector<double> & expert_flip_gx_acc,
        const std::vector<double> & expert_kl_gx_acc,
        const std::vector<uint64_t> & expert_flip_hits,
        const std::vector<uint64_t> & expert_kl_hits,
        double prior_weight,
        int32_t n_kl_draws,
        std::vector<float> & expert_margin_trace_out) {
    if (E <= 0) {
        expert_margin_trace_out.clear();
        return;
    }
    expert_margin_trace_out.assign((size_t) E, 1.0f);

    const double k_prior = std::max(0.0, prior_weight);
    const double kl_div  = (double) std::max<int32_t>(1, n_kl_draws);

    double total_flip_gx = 0.0;
    double total_kl_gx   = 0.0;
    uint64_t total_kl_hits = 0;
    for (int64_t e = 0; e < E; ++e) {
        const double fv = ((size_t) e < expert_flip_gx_acc.size() && std::isfinite(expert_flip_gx_acc[(size_t) e]))
            ? std::max(0.0, expert_flip_gx_acc[(size_t) e]) : 0.0;
        const double kv = ((size_t) e < expert_kl_gx_acc.size() && std::isfinite(expert_kl_gx_acc[(size_t) e]))
            ? std::max(0.0, expert_kl_gx_acc[(size_t) e]) : 0.0;
        total_flip_gx += fv;
        total_kl_gx   += kv;
        if ((size_t) e < expert_kl_hits.size()) total_kl_hits += expert_kl_hits[(size_t) e];
    }
    if (!(total_flip_gx > 1e-30) || !std::isfinite(total_flip_gx)) return;

    const double mean_kl_per_hit = (total_kl_hits > 0u && total_kl_gx > 1e-30)
        ? (total_kl_gx / (double) total_kl_hits)
        : 1.0;
    // ratio_layer = (layer flip trace per draw) / (layer KL trace per draw)
    const double kl_per_draw = total_kl_gx / kl_div;
    const double ratio_layer = (kl_per_draw > 1e-30 && std::isfinite(kl_per_draw))
        ? (total_flip_gx / kl_per_draw)
        : 1.0;

    std::vector<double> shrunk((size_t) E, 0.0);
    double w_sum = 0.0;
    double wt_sum = 0.0;
    for (int64_t e = 0; e < E; ++e) {
        const uint64_t fh = ((size_t) e < expert_flip_hits.size()) ? expert_flip_hits[(size_t) e] : 0u;
        const uint64_t kh = ((size_t) e < expert_kl_hits.size())   ? expert_kl_hits[(size_t) e]   : 0u;
        const double fv = ((size_t) e < expert_flip_gx_acc.size() && std::isfinite(expert_flip_gx_acc[(size_t) e]))
            ? std::max(0.0, expert_flip_gx_acc[(size_t) e]) : 0.0;
        const double kv = ((size_t) e < expert_kl_gx_acc.size() && std::isfinite(expert_kl_gx_acc[(size_t) e]))
            ? std::max(0.0, expert_kl_gx_acc[(size_t) e]) : 0.0;

        const double kl_e   = (kh > 0u && kv > 0.0) ? (kv / (double) kh) : mean_kl_per_hit;
        const double prior_e = ratio_layer * kl_e;
        const double flip_e = (fh > 0u) ? (fv / (double) fh) : prior_e;
        const double n_e    = (double) fh;
        // Empirical-Bayes ratio shrinkage: cold experts shrink to ratio_layer * kl_e (not the layer mean).
        const double val    = (n_e + k_prior > 0.0)
            ? ((n_e * flip_e + k_prior * prior_e) / (n_e + k_prior))
            : prior_e;
        shrunk[(size_t) e] = (std::isfinite(val) && val > 0.0) ? val : 0.0;
        const double weight = (fh > 0u) ? (double) fh : ((kh > 0u) ? ((double) kh / kl_div) : 0.0);
        if (weight > 0.0) {
            w_sum  += weight;
            wt_sum += weight * shrunk[(size_t) e];
        }
    }
    double norm_mean = (w_sum > 0.0 && wt_sum > 1e-30) ? (wt_sum / w_sum) : 0.0;
    if (!(norm_mean > 1e-30)) {
        double s = 0.0;
        for (double v : shrunk) s += v;
        norm_mean = s / (double) E;
    }
    if (!(norm_mean > 1e-30) || !std::isfinite(norm_mean)) return;
    const double inv = 1.0 / norm_mean;
    for (int64_t e = 0; e < E; ++e) {
        const double v = shrunk[(size_t) e] * inv;
        expert_margin_trace_out[(size_t) e] = (std::isfinite(v) && v >= 0.0) ? (float) v : 1.0f;
    }
}

void amp_yaqa_effective_flip_cfg(const AmpYaqaOptions & opts, bool & flip_on_out, AmpMarginGate & gate_out) {
    gate_out = opts.margin_gate;
    flip_on_out = false;
    if (!opts.flip_aware_force_off) {
        flip_on_out = opts.flip_aware_cal;
        if (!flip_on_out) {
            if (const char * v = std::getenv("AMP_CAL_FLIP_AWARE")) {
                if (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T') {
                    flip_on_out = true;
                }
            }
        }
    }
    if (!opts.flip_sigma_cli_set) {
        if (const char * s = std::getenv("AMP_CAL_FLIP_SIGMA")) {
            char * endp = nullptr;
            const double v = std::strtod(s, &endp);
            if (endp != s && std::isfinite(v) && v > 1e-6) gate_out.sigma0 = v;
        }
    }
    if (!opts.flip_nu_cli_set) {
        if (const char * s = std::getenv("AMP_CAL_FLIP_NU")) {
            char * endp = nullptr;
            const double v = std::strtod(s, &endp);
            if (endp != s && std::isfinite(v) && v > 0.5) gate_out.nu = v;
        }
    }
    if (gate_out.p_lo > gate_out.p_hi) {
        std::swap(gate_out.p_lo, gate_out.p_hi);
    }
    gate_out.top_k = std::clamp<int32_t>(gate_out.top_k, 1, AMP_MARGIN_GATE_MAX_K);
}

double AmpGradSpikeCap::compute_scale(double energy_per_tok) {
    if (!std::isfinite(energy_per_tok) || !(energy_per_tok > 0.0)) return 1.0;
    double scale = 1.0;
    double recorded = energy_per_tok;
    if (cap_mult > 1.0 && history.size() >= min_samples) {
        std::vector<double> tmp = history;
        std::sort(tmp.begin(), tmp.end());
        const size_t n = tmp.size();
        const double med = (n & 1u) ? tmp[n / 2u] : 0.5 * (tmp[n / 2u - 1u] + tmp[n / 2u]);
        if (med > 0.0 && energy_per_tok > cap_mult * med) {
            const double ratio = energy_per_tok / med;
            if (ratio > max_ratio) max_ratio = ratio;
            ++n_clamped;
            recorded = cap_mult * med;
            scale = std::sqrt(recorded / energy_per_tok);
        }
    }
    if (history.size() < max_window) {
        history.push_back(recorded);
    } else if (max_window > 0) {
        // Bounded FIFO ring to keep median adaptive & O(1) memory
        history.erase(history.begin());
        history.push_back(recorded);
    }
    return scale;
}

const float * amp_apply_grad_spike_cap(
        AmpGradSpikeCap & cap,
        const float * G,
        int64_t T,
        int64_t M,
        std::vector<float> & G_buf) {
    if (!G || T <= 0 || M <= 0 || !(cap.cap_mult > 1.0)) return G;
    const size_t n = (size_t) T * (size_t) M;
    double e_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double) G[i];
        e_sum += g * g;
    }
    const double e_tok = e_sum / (double) T;
    const double sc = cap.compute_scale(e_tok);
    if (!(sc < 1.0 - 1e-12)) return G;
    G_buf.resize(n);
    const float sc_f = (float) sc;
    for (size_t i = 0; i < n; ++i) G_buf[i] = G[i] * sc_f;
    return G_buf.data();
}

namespace {

template <typename Fn>
static void parallel_for_dynamic(int n_threads, int64_t n_items, Fn && fn) {
    if (n_items <= 0) return;
    const int use_t = (int) std::min<int64_t>(std::max(1, n_threads), n_items);
    if (use_t <= 1) {
        for (int64_t i = 0; i < n_items; ++i) fn(i);
        return;
    }
    std::atomic<int64_t> next{0};
    auto worker = [&]() {
        for (int64_t i = next.fetch_add(1); i < n_items; i = next.fetch_add(1)) fn(i);
    };
    std::vector<std::thread> pool;
    pool.reserve((size_t) use_t - 1);
    for (int t = 1; t < use_t; ++t) pool.emplace_back(worker);
    worker();
    for (auto & th : pool) th.join();
}

// In-place lower Cholesky A = L L^T of a symmetric row-major [n, n] matrix (lower triangle read, upper zeroed).
static bool chol_lower_inplace_f64(double * A, int64_t n, int n_threads) {
    constexpr int64_t NB = 96;
    for (int64_t k0 = 0; k0 < n; k0 += NB) {
        const int64_t k1 = std::min<int64_t>(n, k0 + NB);
        for (int64_t j = k0; j < k1; ++j) {
            double * aj = A + (size_t) j * (size_t) n;
            double d = aj[j];
            for (int64_t p = k0; p < j; ++p) d -= aj[p] * aj[p];
            if (!(d > 0.0) || !std::isfinite(d)) return false;
            const double ljj = std::sqrt(d);
            aj[j] = ljj;
            for (int64_t i = j + 1; i < k1; ++i) {
                double * ai = A + (size_t) i * (size_t) n;
                double s = ai[j];
                for (int64_t p = k0; p < j; ++p) s -= ai[p] * aj[p];
                ai[j] = s / ljj;
            }
        }
        if (k1 >= n) break;
        const int64_t n_rest = n - k1;
        // Panel below the diagonal block: L_ik = A_ik L_kk^-T, row by row.
        parallel_for_dynamic(n_threads, (n_rest + 31) / 32, [&](int64_t cb) {
            const int64_t i0 = k1 + cb * 32, i1 = std::min<int64_t>(n, i0 + 32);
            for (int64_t i = i0; i < i1; ++i) {
                double * ai = A + (size_t) i * (size_t) n;
                for (int64_t j = k0; j < k1; ++j) {
                    const double * aj = A + (size_t) j * (size_t) n;
                    double s = ai[j];
                    for (int64_t p = k0; p < j; ++p) s -= ai[p] * aj[p];
                    ai[j] = s / aj[j];
                }
            }
        });
        // Trailing update of the lower triangle: A_ij -= L_i,k0:k1 . L_j,k0:k1.
        parallel_for_dynamic(n_threads, (n_rest + 15) / 16, [&](int64_t cb) {
            const int64_t i0 = n - (cb + 1) * 16 < k1 ? k1 : n - (cb + 1) * 16;
            const int64_t i1 = n - cb * 16;
            for (int64_t i = i0; i < i1; ++i) {
                double * ai = A + (size_t) i * (size_t) n;
                const double * li = ai + k0;
                for (int64_t j = k1; j <= i; ++j) {
                    const double * lj = A + (size_t) j * (size_t) n + k0;
                    double s = 0.0;
                    for (int64_t p = 0; p < k1 - k0; ++p) s += li[p] * lj[p];
                    ai[j] -= s;
                }
            }
        });
    }
    for (int64_t i = 0; i < n; ++i) {
        std::fill(A + (size_t) i * (size_t) n + (size_t) i + 1, A + (size_t) (i + 1) * (size_t) n, 0.0);
    }
    return true;
}

// Y = L^-1 for lower-triangular row-major L [n, n]; columns are independent, solved in blocks of 64.
static void tri_lower_inverse_f64(const double * L, int64_t n, double * Y, int n_threads) {
    std::fill(Y, Y + (size_t) n * (size_t) n, 0.0);
    static constexpr int64_t CB = 64;
    parallel_for_dynamic(n_threads, (n + CB - 1) / CB, [&](int64_t cb) {
        const int64_t c0 = cb * CB, c1 = std::min<int64_t>(n, c0 + CB), w = c1 - c0;
        double acc[CB];
        for (int64_t i = c0; i < n; ++i) {
            const double * li = L + (size_t) i * (size_t) n;
            for (int64_t c = 0; c < w; ++c) acc[c] = (c0 + c == i) ? 1.0 : 0.0;
            for (int64_t k = c0; k < i; ++k) {
                const double lik = li[k];
                if (lik == 0.0) continue;
                const double * yk = Y + (size_t) k * (size_t) n + (size_t) c0;
                for (int64_t c = 0; c < w; ++c) acc[c] -= lik * yk[c];
            }
            double * yi = Y + (size_t) i * (size_t) n + (size_t) c0;
            const double inv = 1.0 / li[i];
            const int64_t c_hi = std::min<int64_t>(w, i - c0 + 1);
            for (int64_t c = 0; c < c_hi; ++c) yi[c] = acc[c] * inv;
        }
    });
}

static double median_of(std::vector<double> & v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) (n / 2), v.end());
    const double hi = v[n / 2];
    if (n & 1u) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + (ptrdiff_t) (n / 2));
    return 0.5 * (lo + hi);
}

static bool parse_env_double(const char * name, double & out) {
    const char * e = std::getenv(name);
    if (!e || !e[0]) return false;
    char * end = nullptr;
    const double v = std::strtod(e, &end);
    if (end == e || !std::isfinite(v)) return false;
    out = v;
    return true;
}

} // namespace

uint64_t amp_yaqa_winsorize_tok_weights(
        AmpGradSpikeCap & cap,
        const float * G,
        int64_t T,
        int64_t M,
        float * w_io,
        uint64_t * n_tok_capped_out,
        double * max_tok_ratio_out) {
    if (n_tok_capped_out) *n_tok_capped_out = 0;
    if (max_tok_ratio_out) *max_tok_ratio_out = 1.0;
    if (!G || !w_io || T <= 0 || M <= 0) return 0;

    std::vector<double> h((size_t) T, 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const float * gt = G + (size_t) t * (size_t) M;
        double g2 = 0.0;
        for (int64_t r = 0; r < M; ++r) g2 += (double) gt[r] * (double) gt[r];
        const double w = (double) w_io[t];
        const double ht = (std::isfinite(w) && w > 0.0 && std::isfinite(g2)) ? w * g2 : 0.0;
        h[(size_t) t] = ht;
    }

    double ref = 0.0;
    if (cap.cap_mult > 1.0) {
        std::vector<double> pool;
        pool.reserve(cap.tok_ring.size() + (size_t) T);
        pool.insert(pool.end(), cap.tok_ring.begin(), cap.tok_ring.end());
        if (cap.tok_ring.size() < cap.tok_min_hist) {
            for (double ht : h) if (ht > 0.0) pool.push_back(ht);
        }
        ref = median_of(pool);
    }

    uint64_t n_capped = 0;
    double max_ratio = 1.0;
    const double lim = cap.cap_mult * ref;
    for (int64_t t = 0; t < T; ++t) {
        double ht = h[(size_t) t];
        if (!(ht > 0.0)) continue;
        if (ref > 0.0 && ht > lim) {
            max_ratio = std::max(max_ratio, ht / ref);
            w_io[t] = (float) ((double) w_io[t] * (lim / ht));
            ht = lim;
            ++n_capped;
        }
        if (cap.tok_window > 0) {
            if (cap.tok_ring.size() < cap.tok_window) {
                cap.tok_ring.push_back(ht);
            } else {
                cap.tok_ring[cap.tok_ring_pos] = ht;
                cap.tok_ring_pos = (cap.tok_ring_pos + 1) % cap.tok_window;
            }
        }
        cap.tok_h_sum    += ht;
        cap.tok_h_sq_sum += ht * ht;
        cap.tok_h_max     = std::max(cap.tok_h_max, ht);
    }
    cap.n_clamped += n_capped;
    cap.max_ratio  = std::max(cap.max_ratio, max_ratio);
    if (n_tok_capped_out) *n_tok_capped_out = n_capped;
    if (max_tok_ratio_out) *max_tok_ratio_out = max_ratio;
    return n_capped;
}

bool amp_damped_spd_inv_chol_f64_to_f32(
        const double * B,
        int64_t K,
        double damp,
        std::vector<float> & Y_f32,
        int n_threads,
        bool use_gpu) {
    Y_f32.clear();
    if (!B || K <= 0 || !(damp >= 0.0) || !std::isfinite(damp)) return false;
    const size_t n2 = (size_t) K * (size_t) K;
    double tr = 0.0;
    for (int64_t c = 0; c < K; ++c) {
        const double v = B[(size_t) c * (size_t) K + (size_t) c];
        if (!std::isfinite(v)) return false;
        tr += std::max(0.0, v);
    }
    const double mean_b = tr / (double) K;
    if (!(mean_b > 1e-30) || !std::isfinite(mean_b)) return false;
    const double inv_b = 1.0 / mean_b;

    std::vector<double> Bd(n2);
    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            const double v = 0.5 * (B[(size_t) i * (size_t) K + (size_t) j] + B[(size_t) j * (size_t) K + (size_t) i]) * inv_b;
            if (!std::isfinite(v)) return false;
            Bd[(size_t) i * (size_t) K + (size_t) j] = v;
            Bd[(size_t) j * (size_t) K + (size_t) i] = v;
        }
    }

    std::vector<double> Y(n2);
    std::vector<double> work;
    double ridge = damp;
    bool ok = false;
#ifndef GGML_USE_CUDA
    (void) use_gpu;
#endif
    for (int attempt = 0; attempt < 6 && !ok; ++attempt) {
        work = Bd;
        for (int64_t i = 0; i < K; ++i) work[(size_t) i * (size_t) K + (size_t) i] += ridge;
#ifdef GGML_USE_CUDA
        if (use_gpu && K > 512) {
            const int rc = amp_yaqa_cuda_chol_inverse_f64(work.data(), K, Y.data());
            if (rc > 0) {
                ok = true;
                break;
            }
            if (rc == 0) {
                ridge = std::max(ridge * 10.0, 1e-6);
                continue;
            }
        }
#endif
        if (chol_lower_inplace_f64(work.data(), K, n_threads)) {
            tri_lower_inverse_f64(work.data(), K, Y.data(), n_threads);
            ok = true;
            break;
        }
        ridge = std::max(ridge * 10.0, 1e-6);
    }
    if (!ok) return false;
    if (ridge > damp) {
        fprintf(stderr, "[amp-yaqa] WARNING: damped input factor (K=%lld) needed ridge %.3g > %.3g to factor\n",
                (long long) K, ridge, damp);
    }

    Y_f32.resize(n2);
    for (size_t i = 0; i < n2; ++i) {
        if (!std::isfinite(Y[i])) { Y_f32.clear(); return false; }
        Y_f32[i] = (float) Y[i];
    }
    return true;
}

bool amp_invert_damped_spd_f64_to_f32(
        const double * B_norm,
        int64_t K,
        double damp,
        std::vector<float> & B_inv_f32,
        int n_threads) {
    B_inv_f32.clear();
    std::vector<float> Y;
    if (!amp_damped_spd_inv_chol_f64_to_f32(B_norm, K, damp, Y, n_threads, false)) return false;
    B_inv_f32.assign((size_t) K * (size_t) K, 0.0f);
    parallel_for_dynamic(n_threads, K, [&](int64_t i) {
        for (int64_t j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int64_t k = i; k < K; ++k) {
                s += (double) Y[(size_t) k * (size_t) K + (size_t) i] * (double) Y[(size_t) k * (size_t) K + (size_t) j];
            }
            B_inv_f32[(size_t) i * (size_t) K + (size_t) j] = (float) s;
            B_inv_f32[(size_t) j * (size_t) K + (size_t) i] = (float) s;
        }
    });
    return true;
}

AmpYaqaCollectCfg amp_yaqa_collect_cfg(const AmpYaqaOptions & opts) {
    AmpYaqaCollectCfg cfg;
    cfg.tok_cap = opts.tok_cap_mult;
    if (const char * e = std::getenv("AMP_YAQA_SCORE")) {
        const std::string v(e);
        if (v == "cat")      cfg.score = AMP_YAQA_SCORE_CAT;
        else if (v == "rad") cfg.score = AMP_YAQA_SCORE_RAD;
    }
    if (const char * e = std::getenv("AMP_YAQA_WEIGHT_MODE")) {
        const std::string v(e);
        if (v == "inv")       cfg.weight = AMP_YAQA_WEIGHT_INV;
        else if (v == "kfac") cfg.weight = AMP_YAQA_WEIGHT_KFAC;
        else if (v == "frob") cfg.weight = AMP_YAQA_WEIGHT_FROB;
    }
    double v = 0.0;
    if (parse_env_double("AMP_YAQA_B_DAMP", v) && v > 0.0) cfg.b_damp = v;
    if (parse_env_double("AMP_YAQA_TOK_CAP", v)) cfg.tok_cap = v;
    if (!std::isfinite(cfg.tok_cap)) cfg.tok_cap = 16.0;
    return cfg;
}

std::string amp_yaqa_collect_tag(const AmpYaqaCollectCfg & cfg) {
    static const char * score_names[]  = { "rad", "cat" };
    static const char * weight_names[] = { "inv", "kfac", "frob" };
    char buf[160];
    snprintf(buf, sizeof(buf), "collect-v1:score=%s;weight=%s;b_damp=%.17g;tok_cap=%.17g",
             score_names[cfg.score == AMP_YAQA_SCORE_CAT ? 1 : 0],
             weight_names[cfg.weight == AMP_YAQA_WEIGHT_FROB ? 2 : (cfg.weight == AMP_YAQA_WEIGHT_KFAC ? 1 : 0)],
             cfg.weight == AMP_YAQA_WEIGHT_INV ? cfg.b_damp : 0.0,
             cfg.tok_cap > 1.0 ? cfg.tok_cap : 0.0);
    return std::string(buf);
}

void amp_yaqa_shrink_row_weights(
        const float * raw_rows,
        int64_t M,
        float * out_rows,
        double lo,
        double hi) {
    if (!raw_rows || !out_rows || M <= 0) return;
    if (lo <= 0.0) lo = 0.5;
    if (hi < lo)   hi = lo;
    double mean_a = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double v = (std::isfinite(raw_rows[r]) && raw_rows[r] > 0.0f) ? (double) raw_rows[r] : 0.0;
        mean_a += v;
    }
    mean_a /= (double) M;
    if (!(mean_a > 1e-30)) {
        for (int64_t r = 0; r < M; ++r) out_rows[r] = 1.0f;
        return;
    }
    double sum_w = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double v = (std::isfinite(raw_rows[r]) && raw_rows[r] > 0.0f) ? (double) raw_rows[r] : 0.0;
        const double w = std::clamp(0.5 + 0.5 * std::sqrt(v / mean_a), lo, hi);
        out_rows[r] = (float) w;
        sum_w += w;
    }
    const double inv_mean = (sum_w > 1e-30) ? ((double) M / sum_w) : 1.0;
    for (int64_t r = 0; r < M; ++r) out_rows[r] = (float) ((double) out_rows[r] * inv_mean);
}

uint64_t amp_yaqa_cap_row_outliers(std::vector<float> & rows, double cap_mult) {
    if (rows.empty() || !(cap_mult > 1.0)) return 0;
    std::vector<double> pos;
    pos.reserve(rows.size());
    for (float v : rows) {
        if (std::isfinite(v) && v > 0.0f) pos.push_back((double) v);
    }
    if (pos.size() < 3u) return 0;
    std::sort(pos.begin(), pos.end());
    const size_t n = pos.size();
    const double med = (n & 1u) ? pos[n / 2u] : 0.5 * (pos[n / 2u - 1u] + pos[n / 2u]);
    if (!(med > 0.0)) return 0;
    const float cap_v = (float) (cap_mult * med);
    uint64_t capped = 0;
    for (float & v : rows) {
        if (std::isfinite(v) && v > cap_v) {
            v = cap_v;
            ++capped;
        }
    }
    return capped;
}

void amp_yaqa_finalize_moe_diag_rows(
        int64_t E,
        int64_t M,
        const std::vector<double> & A_acc,
        const std::vector<uint64_t> & expert_hits,
        std::vector<float> & out_em,
        bool align_outputs,
        double prior_weight,
        int32_t hits_per_event,
        std::vector<float> * expert_trace_out,
        std::vector<float> * expert_freq_out,
        const std::vector<uint64_t> * freq_hits_override,
        const std::vector<double> * expert_w_sum,
        const std::vector<double> * expert_w2_sum) {
    if (E <= 0 || M <= 0) {
        out_em.clear();
        if (expert_trace_out) expert_trace_out->clear();
        if (expert_freq_out)  expert_freq_out->clear();
        return;
    }
    out_em.assign((size_t) E * (size_t) M, 1.0f);
    if (expert_trace_out) expert_trace_out->assign((size_t) E, 1.0f);
    if (expert_freq_out)  expert_freq_out->assign((size_t) E, 1.0f / (float) E);
    if (A_acc.size() < (size_t) E * (size_t) M) return;

    const double draws_div = (double) std::max<int32_t>(1, hits_per_event);
    const double tau = std::max(0.0, prior_weight);

    std::vector<double> pooled_acc((size_t) M, 0.0);
    std::vector<float>  raw_norm_em((size_t) E * (size_t) M, 1.0f);
    std::vector<uint8_t> valid_ex((size_t) E, 0u);
    std::vector<double> ex_raw_trace((size_t) E, 0.0);
    std::vector<float>  tmp_row((size_t) M);
    uint64_t total_valid_hits   = 0;
    double   total_valid_w      = 0.0;
    uint64_t total_routing_hits = 0;
    const std::vector<uint64_t> & freq_src = freq_hits_override ? *freq_hits_override : expert_hits;
    double global_trace_num = 0.0;

    for (int64_t ex = 0; ex < E; ++ex) {
        const uint64_t fcnt = ((size_t) ex < freq_src.size()) ? freq_src[(size_t) ex] : 0u;
        total_routing_hits += fcnt;
        const uint64_t hcnt = ((size_t) ex < expert_hits.size()) ? expert_hits[(size_t) ex] : 0u;
        if (hcnt == 0u) continue;
        const double * src = A_acc.data() + (size_t) ex * (size_t) M;
        double rsum = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            if (std::isfinite(src[(size_t) r]) && src[(size_t) r] > 0.0) rsum += src[(size_t) r];
        }
        if (!(rsum > 1e-30) || !std::isfinite(rsum)) continue;

        const double w1 = (expert_w_sum && (size_t) ex < expert_w_sum->size() && (*expert_w_sum)[(size_t) ex] > 0.0 &&
                           std::isfinite((*expert_w_sum)[(size_t) ex]))
            ? (*expert_w_sum)[(size_t) ex]
            : (double) hcnt;

        normalize_diag_vec_f64_to_f32(src, M, tmp_row);
        std::memcpy(raw_norm_em.data() + (size_t) ex * (size_t) M, tmp_row.data(), (size_t) M * sizeof(float));
        valid_ex[(size_t) ex] = 1u;
        total_valid_hits += hcnt;
        total_valid_w    += w1;
        // P0-3: divide by actual weight sum w1 (not raw unweighted hit count hcnt)
        ex_raw_trace[(size_t) ex] = rsum / ((double) M * w1);
        global_trace_num += rsum / (double) M;
        if (align_outputs) {
            const double hw = (double) hcnt;
            for (int64_t r = 0; r < M; ++r) {
                pooled_acc[(size_t) r] += hw * (double) tmp_row[(size_t) r];
            }
        }
    }

    std::vector<float> prior_prof((size_t) M, 1.0f);
    if (align_outputs && total_valid_hits > 0u) {
        normalize_diag_vec_f64_to_f32(pooled_acc.data(), M, prior_prof);
    }

    const double mean_trace = (total_valid_w > 0.0 && global_trace_num > 0.0)
        ? (global_trace_num / total_valid_w)
        : 1.0;
    const double inv_mean_trace = (mean_trace > 1e-30 && std::isfinite(mean_trace)) ? (1.0 / mean_trace) : 1.0;

    std::vector<double> shrunk_d((size_t) M);
    for (int64_t ex = 0; ex < E; ++ex) {
        const uint64_t hcnt = ((size_t) ex < expert_hits.size()) ? expert_hits[(size_t) ex] : 0u;
        const uint64_t fcnt = ((size_t) ex < freq_src.size()) ? freq_src[(size_t) ex] : 0u;
        // P0-3: Kish effective sample size n_eff = (sum w)^2 / (sum w^2 * draws_div) when weight sums are supplied
        double n_eff = (double) hcnt / draws_div;
        if (expert_w_sum && expert_w2_sum &&
            (size_t) ex < expert_w_sum->size() && (size_t) ex < expert_w2_sum->size()) {
            const double w1 = (*expert_w_sum)[(size_t) ex];
            const double w2 = (*expert_w2_sum)[(size_t) ex];
            if (w1 > 0.0 && w2 > 0.0 && std::isfinite(w1) && std::isfinite(w2)) {
                n_eff = (w1 * w1) / (w2 * draws_div);
            }
        }
        const double alpha  = (!valid_ex[(size_t) ex]) ? 0.0
                            : ((tau > 0.0) ? (n_eff / (n_eff + tau)) : 1.0);

        if (!valid_ex[(size_t) ex] || alpha <= 1e-12) {
            std::memcpy(out_em.data() + (size_t) ex * (size_t) M, prior_prof.data(), (size_t) M * sizeof(float));
        } else if (alpha >= 1.0 - 1e-12) {
            std::memcpy(out_em.data() + (size_t) ex * (size_t) M, raw_norm_em.data() + (size_t) ex * (size_t) M, (size_t) M * sizeof(float));
        } else {
            const float * u_ex = raw_norm_em.data() + (size_t) ex * (size_t) M;
            const double one_m_a = 1.0 - alpha;
            for (int64_t r = 0; r < M; ++r) {
                shrunk_d[(size_t) r] = alpha * (double) u_ex[(size_t) r] + one_m_a * (double) prior_prof[(size_t) r];
            }
            normalize_diag_vec_f64_to_f32(shrunk_d.data(), M, tmp_row);
            std::memcpy(out_em.data() + (size_t) ex * (size_t) M, tmp_row.data(), (size_t) M * sizeof(float));
        }

        if (expert_trace_out) {
            const double rel_tr = valid_ex[(size_t) ex] ? (ex_raw_trace[(size_t) ex] * inv_mean_trace) : 1.0;
            const double st = alpha * rel_tr + (1.0 - alpha) * 1.0;
            (*expert_trace_out)[(size_t) ex] = (std::isfinite(st) && st > 0.0) ? (float) st : 1.0f;
        }
        if (expert_freq_out) {
            (*expert_freq_out)[(size_t) ex] = (total_routing_hits > 0u)
                ? (float) ((double) fcnt / (double) total_routing_hits)
                : (1.0f / (float) E);
        }
    }
}

bool amp_yaqa_finalize_moe_shared_full_a(
        int64_t E,
        int64_t M,
        std::vector<double> & A_acc_io,
        const std::vector<double> & expert_trace_acc,
        const std::vector<uint64_t> & expert_hits,
        double prior_weight,
        int32_t hits_per_event,
        std::vector<float> * expert_trace_out,
        std::vector<float> * expert_freq_out,
        const std::vector<uint64_t> * freq_hits_override) {
    if (E <= 0 || M <= 0 || A_acc_io.size() != (size_t) M * (size_t) M) {
        if (expert_trace_out) expert_trace_out->clear();
        if (expert_freq_out)  expert_freq_out->clear();
        return false;
    }
    if (expert_trace_out) expert_trace_out->assign((size_t) E, 1.0f);
    if (expert_freq_out)  expert_freq_out->assign((size_t) E, 1.0f / (float) E);

    double tr = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double d = A_acc_io[(size_t) r * (size_t) M + (size_t) r];
        if (!std::isfinite(d)) return false;
        tr += std::max(0.0, d);
    }
    const double mean_d = tr / (double) M;
    if (!(mean_d > 1e-30) || !std::isfinite(mean_d)) return false;
    const double inv = 1.0 / mean_d;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = r; c < M; ++c) {
            const double a_rc = A_acc_io[(size_t) r * (size_t) M + (size_t) c];
            const double a_cr = A_acc_io[(size_t) c * (size_t) M + (size_t) r];
            if (!std::isfinite(a_rc) || !std::isfinite(a_cr)) return false;
            const double v = 0.5 * (a_rc + a_cr) * inv;
            A_acc_io[(size_t) r * (size_t) M + (size_t) c] = v;
            A_acc_io[(size_t) c * (size_t) M + (size_t) r] = v;
        }
        if (A_acc_io[(size_t) r * (size_t) M + (size_t) r] < 0.0) {
            A_acc_io[(size_t) r * (size_t) M + (size_t) r] = 0.0;
        }
    }

    const double draws_div = (double) std::max<int32_t>(1, hits_per_event);
    const double tau = std::max(0.0, prior_weight);
    const std::vector<uint64_t> & freq_src = freq_hits_override ? *freq_hits_override : expert_hits;
    uint64_t total_valid_hits   = 0;
    uint64_t total_routing_hits = 0;
    double global_trace_num = 0.0;
    std::vector<double> ex_raw_trace((size_t) E, 0.0);
    std::vector<uint8_t> valid_ex((size_t) E, 0u);
    for (int64_t ex = 0; ex < E; ++ex) {
        const uint64_t fcnt = ((size_t) ex < freq_src.size()) ? freq_src[(size_t) ex] : 0u;
        total_routing_hits += fcnt;
        const uint64_t hcnt = ((size_t) ex < expert_hits.size()) ? expert_hits[(size_t) ex] : 0u;
        const double tsum   = ((size_t) ex < expert_trace_acc.size()) ? expert_trace_acc[(size_t) ex] : 0.0;
        if (hcnt == 0u || !std::isfinite(tsum) || !(tsum > 0.0)) continue;
        valid_ex[(size_t) ex] = 1u;
        total_valid_hits += hcnt;
        ex_raw_trace[(size_t) ex] = tsum / ((double) M * (double) hcnt);
        global_trace_num += tsum / (double) M;
    }
    const double mean_trace = (total_valid_hits > 0u && global_trace_num > 0.0)
        ? (global_trace_num / (double) total_valid_hits)
        : 1.0;
    const double inv_mean_trace = (mean_trace > 1e-30 && std::isfinite(mean_trace)) ? (1.0 / mean_trace) : 1.0;
    for (int64_t ex = 0; ex < E; ++ex) {
        const uint64_t hcnt = ((size_t) ex < expert_hits.size()) ? expert_hits[(size_t) ex] : 0u;
        const uint64_t fcnt = ((size_t) ex < freq_src.size()) ? freq_src[(size_t) ex] : 0u;
        const double n_eff  = (double) hcnt / draws_div;
        const double alpha  = (!valid_ex[(size_t) ex]) ? 0.0
                            : ((tau > 0.0) ? (n_eff / (n_eff + tau)) : 1.0);
        if (expert_trace_out) {
            const double rel_tr = valid_ex[(size_t) ex] ? (ex_raw_trace[(size_t) ex] * inv_mean_trace) : 1.0;
            const double st = alpha * rel_tr + (1.0 - alpha) * 1.0;
            (*expert_trace_out)[(size_t) ex] = (std::isfinite(st) && st > 0.0) ? (float) st : 1.0f;
        }
        if (expert_freq_out) {
            (*expert_freq_out)[(size_t) ex] = (total_routing_hits > 0u)
                ? (float) ((double) fcnt / (double) total_routing_hits)
                : (1.0f / (float) E);
        }
    }
    return true;
}

AmpYaqaReader::~AmpYaqaReader() { close(); }
void AmpYaqaReader::close() {
    version_ = 0;
    has_flip_aware_ = false;
    margin_gate_ = AmpMarginGate{};
    path_.clear();
    toc_.clear();
    name_to_idx_.clear();
    file_size_ = 0;
    model_file_size_ = 0;
    ple_file_size_ = 0;
    model_sha256_.fill(0u);
    ple_sha256_.fill(0u);
    toc_sha256_.fill(0u);
}

static bool finalize_yaqa_stream_v5_v6(
        std::ofstream & ofs,
        uint64_t toc_off,
        uint64_t model_file_size,
        const std::array<uint8_t, 32> & model_sha256,
        uint64_t ple_file_size,
        const std::array<uint8_t, 32> & ple_sha256,
        const std::vector<AmpYaqaCkptTocEntry> & out_toc,
        bool write_v6,
        const AmpMarginGate * gate_opt) {
    std::vector<char> toc_bytes;
    auto push_bytes = [&](const void * src, size_t n) {
        const size_t o = toc_bytes.size();
        toc_bytes.resize(o + n);
        std::memcpy(toc_bytes.data() + o, src, n);
    };
    for (const auto & e : out_toc) {
        const uint32_t slen = (uint32_t) e.name.size();
        push_bytes(&slen, 4);
        if (slen > 0) push_bytes(e.name.data(), slen);
        push_bytes(&e.M, 8);
        push_bytes(&e.K, 8);
        push_bytes(&e.E, 8);
        push_bytes(&e.a_is_diag, 1);
        push_bytes(&e.raw_trace, 8);
        if (write_v6) {
            push_bytes(&e.raw_flip_trace, 8);
            push_bytes(&e.mean_w2, 8);
        }
        push_bytes(&e.off, 8);
        push_bytes(&e.size, 8);
        push_bytes(e.sha.data(), 32);
    }
    push_bytes(&ple_file_size, 8);
    push_bytes(ple_sha256.data(), 32);
    if (write_v6) {
        const AmpMarginGate g = gate_opt ? *gate_opt : AmpMarginGate{};
        push_bytes(&g.sigma0, 8);
        push_bytes(&g.nu, 8);
        push_bytes(&g.p_lo, 8);
        push_bytes(&g.p_hi, 8);
        push_bytes(&g.top_k, 4);
        push_bytes(&g.m_cut_mult, 8);
    }

    ofs.write(toc_bytes.data(), (std::streamsize) toc_bytes.size());

    YaqaFileHdr hdr{};
    std::memcpy(hdr.magic, AMPYAQ_MAGIC, 8);
    hdr.version         = write_v6 ? AMPYAQ_VERSION_V6 : AMPYAQ_VERSION_V5;
    hdr.endian_magic    = AMPCAL_ENDIAN_LE;
    hdr.model_file_size = model_file_size;
    std::memcpy(hdr.model_sha256, model_sha256.data(), 32);
    hdr.toc_off   = toc_off;
    hdr.toc_size  = (uint64_t) toc_bytes.size();
    hdr.toc_count = (uint64_t) out_toc.size();
    Sha256 tsha;
    tsha.update(toc_bytes.data(), toc_bytes.size());
    const auto tdig = tsha.finish();
    std::memcpy(hdr.toc_sha256, tdig.data(), 32);

    ofs.seekp(0, std::ios::beg);
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.flush();
    return ofs.good();
}

bool amp_yaqa_write_factors_file(
        const std::string & out_path,
        uint64_t model_file_size,
        const std::array<uint8_t, 32> & model_sha256,
        uint64_t ple_file_size,
        const std::array<uint8_t, 32> & ple_sha256,
        const std::vector<AmpYaqaFactor> & factors,
        bool write_v6,
        const AmpMarginGate * gate_opt,
        std::string * err) {
    if (out_path.empty()) {
        if (err) *err = "empty output .ampyaqa path";
        return false;
    }
    const fs::path out_p(out_path);
    const fs::path tmp_p = make_unique_tmp_path(out_p);
    std::ofstream ofs(tmp_p, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "cannot open temp .ampyaqa file: " + tmp_p.string();
        return false;
    }
    YaqaFileHdr hdr{};
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    uint64_t cursor = sizeof(hdr);

    std::vector<AmpYaqaCkptTocEntry> out_toc;
    out_toc.reserve(factors.size());
    for (const auto & fac : factors) {
        if (fac.tensor_name.empty() || fac.M <= 0 || fac.K <= 0 || fac.E < 1) {
            ofs.close();
            std::error_code ec; fs::remove(tmp_p, ec);
            if (err) *err = "invalid factor dimensions for '" + fac.tensor_name + "'";
            return false;
        }
        uint8_t mode_flag = 0u;
        size_t expected_a = 0u;
        if (fac.a_is_moe_shared_full) {
            mode_flag = 3u;
            expected_a = (size_t) fac.M * (size_t) (fac.M + 1) / 2u;
        } else if (fac.a_is_moe_diag) {
            mode_flag = 2u;
            expected_a = (size_t) fac.E * (size_t) fac.M;
        } else if (fac.a_is_diag) {
            mode_flag = 1u;
            expected_a = (size_t) fac.M;
        } else {
            mode_flag = 0u;
            expected_a = (size_t) fac.M * (size_t) (fac.M + 1) / 2u;
        }
        if (fac.A_triu_f32.size() != expected_a) {
            ofs.close();
            std::error_code ec; fs::remove(tmp_p, ec);
            if (err) *err = "A_triu_f32 size mismatch for '" + fac.tensor_name + "'";
            return false;
        }
        const bool is_moe_mode = (mode_flag == 2u || mode_flag == 3u);
        const size_t n_meta = is_moe_mode ? ((write_v6 ? 3u : 2u) * (size_t) fac.E) : 0u;
        std::vector<float> a_out(expected_a + n_meta);
        std::memcpy(a_out.data(), fac.A_triu_f32.data(), expected_a * sizeof(float));
        if (is_moe_mode) {
            for (size_t e = 0; e < (size_t) fac.E; ++e) {
                a_out[expected_a + e] = (e < fac.expert_trace_f32.size()) ? fac.expert_trace_f32[e] : 1.0f;
                a_out[expected_a + (size_t) fac.E + e] = (e < fac.expert_freq_f32.size()) ? fac.expert_freq_f32[e] : (1.0f / (float) fac.E);
                if (write_v6) {
                    a_out[expected_a + 2u * (size_t) fac.E + e] =
                        (e < fac.expert_margin_trace_f32.size()) ? fac.expert_margin_trace_f32[e] : 1.0f;
                }
            }
        }
        const size_t expected_b = (size_t) fac.K * (size_t) (fac.K + 1) / 2u;
        if (!fac.B_triu_f32.empty() && fac.B_triu_f32.size() != expected_b) {
            ofs.close();
            std::error_code ec; fs::remove(tmp_p, ec);
            if (err) *err = "B_triu_f32 size mismatch for '" + fac.tensor_name + "'";
            return false;
        }
        Sha256 sha;
        sha.update(a_out.data(), a_out.size() * sizeof(float));
        if (!fac.B_triu_f32.empty()) {
            sha.update(fac.B_triu_f32.data(), fac.B_triu_f32.size() * sizeof(float));
        }

        AmpYaqaCkptTocEntry te;
        te.name           = fac.tensor_name;
        te.M              = fac.M;
        te.K              = fac.K;
        te.E              = fac.E;
        te.a_is_diag      = mode_flag;
        te.raw_trace      = (std::isfinite(fac.raw_trace) && fac.raw_trace >= 0.0) ? fac.raw_trace : 0.0;
        te.raw_flip_trace = (std::isfinite(fac.raw_flip_trace) && fac.raw_flip_trace >= 0.0) ? fac.raw_flip_trace : 0.0;
        te.mean_w2        = (std::isfinite(fac.mean_w2) && fac.mean_w2 >= 0.0) ? fac.mean_w2 : 0.0;
        te.off            = cursor;
        te.size           = (uint64_t) (a_out.size() + fac.B_triu_f32.size()) * sizeof(float);
        te.sha            = sha.finish();

        ofs.write(reinterpret_cast<const char *>(a_out.data()), (std::streamsize) (a_out.size() * sizeof(float)));
        if (!fac.B_triu_f32.empty()) {
            ofs.write(reinterpret_cast<const char *>(fac.B_triu_f32.data()), (std::streamsize) (fac.B_triu_f32.size() * sizeof(float)));
        }
        cursor += te.size;
        out_toc.push_back(std::move(te));
    }

    const bool ok_w = finalize_yaqa_stream_v5_v6(
        ofs, cursor, model_file_size, model_sha256, ple_file_size, ple_sha256, out_toc, write_v6, gate_opt);
    ofs.close();
    if (!ok_w || !atomic_replace_file(tmp_p, out_p)) {
        std::error_code ec; fs::remove(tmp_p, ec);
        if (err) *err = "failed finalizing .ampyaqa file: " + out_path;
        return false;
    }
    return true;
}

bool AmpYaqaReader::open(const std::string & path, std::string * err) {
    close();
    std::error_code ec;
    file_size_ = fs::file_size(fs::path(path), ec);
    if (ec || file_size_ < sizeof(YaqaFileHdr)) {
        if (err) *err = "cannot open or file too small: " + path;
        return false;
    }
    std::ifstream ifs(fs::path(path), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    YaqaFileHdr hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, AMPYAQ_MAGIC, 8) != 0 ||
        (hdr.version < AMPYAQ_VERSION_V1 || hdr.version > AMPYAQ_VERSION) ||
        hdr.endian_magic != AMPCAL_ENDIAN_LE) {
        if (err) *err = "invalid .ampyaqa header";
        return false;
    }
    if (hdr.toc_off < sizeof(YaqaFileHdr) || hdr.toc_size > file_size_ ||
        hdr.toc_off > file_size_ - hdr.toc_size || hdr.toc_count > 100000u) {
        if (err) *err = "corrupt .ampyaqa TOC bounds";
        return false;
    }
    std::vector<char> toc_buf((size_t) hdr.toc_size);
    ifs.seekg((std::streamoff) hdr.toc_off, std::ios::beg);
    ifs.read(toc_buf.data(), (std::streamsize) hdr.toc_size);
    if ((uint64_t) ifs.gcount() != hdr.toc_size) {
        if (err) *err = "short read on .ampyaqa TOC";
        return false;
    }
    Sha256 sha;
    sha.update(toc_buf.data(), toc_buf.size());
    const auto got_sha = sha.finish();
    if (std::memcmp(got_sha.data(), hdr.toc_sha256, 32) != 0) {
        if (err) *err = "SHA-256 mismatch on .ampyaqa TOC";
        return false;
    }

    const char * p = toc_buf.data();
    const char * end = p + toc_buf.size();
    auto rd = [&](void * dst, size_t n) -> bool {
        if ((size_t) (end - p) < n) return false;
        std::memcpy(dst, p, n);
        p += n;
        return true;
    };

    toc_.reserve((size_t) hdr.toc_count);
    for (uint64_t i = 0; i < hdr.toc_count; ++i) {
        TocEntry e;
        uint32_t slen = 0;
        if (!rd(&slen, 4) || slen > 4096u) return false;
        e.name.resize(slen);
        if (slen > 0 && !rd(e.name.data(), slen)) return false;
        if (!rd(&e.M, 8) || !rd(&e.K, 8)) return false;
        if (hdr.version >= AMPYAQ_VERSION_V2) {
            if (!rd(&e.E, 8)) return false;
        } else {
            e.E = 1;
        }
        if (!rd(&e.a_is_diag, 1)) return false;
        if (hdr.version >= AMPYAQ_VERSION_V3) {
            if (!rd(&e.raw_trace, 8)) return false;
        } else {
            e.raw_trace = 0.0;
        }
        if (hdr.version >= AMPYAQ_VERSION_V6) {
            if (!rd(&e.raw_flip_trace, 8) || !rd(&e.mean_w2, 8)) return false;
        } else {
            e.raw_flip_trace = 0.0;
            e.mean_w2        = 0.0;
        }
        if (!rd(&e.file_off, 8) || !rd(&e.byte_size, 8) || !rd(e.sha256.data(), 32)) {
            return false;
        }
        if (e.M <= 0 || e.K <= 0 || e.M > AMPCAL_MAX_K || e.K > AMPCAL_MAX_K ||
            e.E < 1 || e.E > AMPCAL_MAX_EXPS || e.a_is_diag > 3u ||
            (hdr.version == AMPYAQ_VERSION_V1 && e.a_is_diag > 1u) ||
            (hdr.version < AMPYAQ_VERSION_V5 && e.a_is_diag > 2u) ||
            (e.a_is_diag == 0u && e.E != 1) ||
            !std::isfinite(e.raw_trace) || e.raw_trace < 0.0 ||
            !std::isfinite(e.raw_flip_trace) || e.raw_flip_trace < 0.0 ||
            !std::isfinite(e.mean_w2) || e.mean_w2 < 0.0 ||
            e.file_off < sizeof(YaqaFileHdr) || e.byte_size > file_size_ ||
            e.file_off > file_size_ - e.byte_size ||
            e.file_off + e.byte_size > hdr.toc_off) {
            return false;
        }
        const size_t n_a_e = (e.a_is_diag == 3u)
            ? ((size_t) e.M * (size_t) (e.M + 1) / 2u)
            : ((e.a_is_diag == 2u)
                ? ((size_t) e.E * (size_t) e.M)
                : ((e.a_is_diag == 1u) ? (size_t) e.M : ((size_t) e.M * (size_t) (e.M + 1) / 2u)));
        const size_t n_meta_e = (e.a_is_diag == 2u || e.a_is_diag == 3u)
            ? ((hdr.version >= AMPYAQ_VERSION_V6) ? (3u * (size_t) e.E)
               : ((hdr.version >= AMPYAQ_VERSION_V3) ? (2u * (size_t) e.E) : 0u))
            : 0u;
        const uint64_t a_bytes_e = (uint64_t) (n_a_e + n_meta_e) * sizeof(float);
        e.has_b = (e.byte_size > a_bytes_e);
        if (!name_to_idx_.emplace(e.name, toc_.size()).second) return false;
        toc_.push_back(std::move(e));
    }
    if (hdr.version >= AMPYAQ_VERSION_V4) {
        if (!rd(&ple_file_size_, 8) || !rd(ple_sha256_.data(), 32)) return false;
    } else {
        ple_file_size_ = 0;
        ple_sha256_.fill(0u);
    }
    if (hdr.version >= AMPYAQ_VERSION_V6) {
        AmpMarginGate g{};
        if (!rd(&g.sigma0, 8) || !rd(&g.nu, 8) || !rd(&g.p_lo, 8) || !rd(&g.p_hi, 8) ||
            !rd(&g.top_k, 4) || !rd(&g.m_cut_mult, 8)) {
            return false;
        }
        if (!std::isfinite(g.sigma0) || !(g.sigma0 > 0.0) || !std::isfinite(g.nu) || !(g.nu > 0.0) ||
            !std::isfinite(g.p_lo) || !std::isfinite(g.p_hi) ||
            g.p_lo < 0.0 || g.p_hi > 1.0 || g.p_lo > g.p_hi ||
            g.top_k < 1 || g.top_k > AMP_MARGIN_GATE_MAX_K ||
            !std::isfinite(g.m_cut_mult) || g.m_cut_mult < 0.0) {
            return false;
        }
        margin_gate_    = g;
        has_flip_aware_ = true;
    } else {
        margin_gate_    = AmpMarginGate{};
        has_flip_aware_ = false;
    }
    if (p != end) return false;

    version_         = hdr.version;
    path_            = path;
    model_file_size_ = hdr.model_file_size;
    std::memcpy(model_sha256_.data(), hdr.model_sha256, 32);
    std::memcpy(toc_sha256_.data(), hdr.toc_sha256, 32);
    return true;
}

bool AmpYaqaReader::has_tensor(const std::string & name) const {
    return name_to_idx_.count(name) > 0;
}

bool AmpYaqaReader::tensor_has_full_a(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    return toc_[it->second].a_is_diag == 0u || toc_[it->second].a_is_diag == 3u;
}

bool AmpYaqaReader::tensor_has_diag_a(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    return toc_[it->second].a_is_diag == 1u || toc_[it->second].a_is_diag == 2u;
}

bool AmpYaqaReader::tensor_has_moe_diag_a(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    return toc_[it->second].a_is_diag == 2u;
}

bool AmpYaqaReader::tensor_has_moe_shared_full_a(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    return toc_[it->second].a_is_diag == 3u;
}

bool AmpYaqaReader::tensor_has_b(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    return toc_[it->second].has_b;
}

int64_t AmpYaqaReader::tensor_n_experts(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return 0;
    return toc_[it->second].E;
}

double AmpYaqaReader::tensor_raw_trace(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return 0.0;
    return toc_[it->second].raw_trace;
}

double AmpYaqaReader::tensor_raw_flip_trace(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return 0.0;
    return toc_[it->second].raw_flip_trace;
}

double AmpYaqaReader::tensor_mean_w2(const std::string & name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return 0.0;
    return toc_[it->second].mean_w2;
}

std::vector<std::string> AmpYaqaReader::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(toc_.size());
    for (const auto & e : toc_) out.push_back(e.name);
    return out;
}

bool AmpYaqaReader::load_factor(const std::string & name, AmpYaqaFactor & out, std::string * err) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return false;
    const auto & e = toc_[it->second];

    std::ifstream ifs(fs::path(path_), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot reopen " + path_;
        return false;
    }
    std::vector<char> raw((size_t) e.byte_size);
    ifs.seekg((std::streamoff) e.file_off, std::ios::beg);
    ifs.read(raw.data(), (std::streamsize) e.byte_size);
    if ((uint64_t) ifs.gcount() != e.byte_size) {
        if (err) *err = "short read on YAQA factor " + name;
        return false;
    }
    Sha256 sha;
    sha.update(raw.data(), raw.size());
    const auto got = sha.finish();
    if (std::memcmp(got.data(), e.sha256.data(), 32) != 0) {
        if (err) *err = "SHA-256 mismatch on YAQA factor " + name;
        return false;
    }

    const size_t n_a = (e.a_is_diag == 3u)
        ? ((size_t) e.M * (size_t) (e.M + 1) / 2u)
        : ((e.a_is_diag == 2u)
            ? ((size_t) e.E * (size_t) e.M)
            : ((e.a_is_diag == 1u) ? (size_t) e.M : ((size_t) e.M * (size_t) (e.M + 1) / 2u)));
    const size_t n_moe_meta = (e.a_is_diag == 2u || e.a_is_diag == 3u)
        ? ((version_ >= AMPYAQ_VERSION_V6) ? (3u * (size_t) e.E)
           : ((version_ >= AMPYAQ_VERSION_V3) ? (2u * (size_t) e.E) : 0u))
        : 0u;
    const size_t n_a_tot = n_a + n_moe_meta;
    const size_t n_b = (size_t) e.K * (size_t) (e.K + 1) / 2u;
    const size_t expect_ab = (n_a_tot + n_b) * sizeof(float);
    const size_t expect_a  = n_a_tot * sizeof(float);
    if (raw.size() != expect_ab && raw.size() != expect_a) {
        if (err) *err = "size mismatch on YAQA factor " + name;
        return false;
    }
    out.tensor_name          = e.name;
    out.M                    = e.M;
    out.K                    = e.K;
    out.E                    = e.E;
    out.a_is_diag            = (e.a_is_diag == 1u || e.a_is_diag == 2u);
    out.a_is_moe_diag        = (e.a_is_diag == 2u);
    out.a_is_moe_shared_full = (e.a_is_diag == 3u);
    out.raw_trace            = e.raw_trace;
    out.raw_flip_trace       = e.raw_flip_trace;
    out.mean_w2              = e.mean_w2;
    out.A_triu_f32.resize(n_a);
    std::memcpy(out.A_triu_f32.data(), raw.data(), n_a * sizeof(float));
    if (n_moe_meta > 0u) {
        out.expert_trace_f32.resize((size_t) e.E);
        out.expert_freq_f32.resize((size_t) e.E);
        std::memcpy(out.expert_trace_f32.data(), raw.data() + n_a * sizeof(float), (size_t) e.E * sizeof(float));
        std::memcpy(out.expert_freq_f32.data(), raw.data() + (n_a + (size_t) e.E) * sizeof(float), (size_t) e.E * sizeof(float));
        if (version_ >= AMPYAQ_VERSION_V6) {
            out.expert_margin_trace_f32.resize((size_t) e.E);
            std::memcpy(out.expert_margin_trace_f32.data(), raw.data() + (n_a + 2u * (size_t) e.E) * sizeof(float), (size_t) e.E * sizeof(float));
            for (float v : out.expert_margin_trace_f32) {
                if (!std::isfinite(v) || v < 0.0f) {
                    if (err) *err = "invalid expert_margin_trace_f32 in YAQA factor " + name;
                    return false;
                }
            }
        } else {
            out.expert_margin_trace_f32.clear();
        }
    } else {
        out.expert_trace_f32.clear();
        out.expert_freq_f32.clear();
        out.expert_margin_trace_f32.clear();
    }
    if (raw.size() == expect_ab) {
        out.B_triu_f32.resize(n_b);
        std::memcpy(out.B_triu_f32.data(), raw.data() + n_a_tot * sizeof(float), n_b * sizeof(float));
    } else {
        out.B_triu_f32.clear();
    }
    auto valid_factor = [](const std::vector<float> & data, int64_t dim, bool diagonal) {
        size_t next = 0;
        for (size_t i = 0; i < data.size(); ++i) {
            if (!std::isfinite(data[i])) return false;
            if (i == next) {
                if (data[i] < 0.0f) return false;
                next += diagonal ? 1 : (size_t) dim;
                if (!diagonal) --dim;
            }
        }
        return true;
    };
    if (!valid_factor(out.A_triu_f32, out.M, out.a_is_diag) || !valid_factor(out.B_triu_f32, out.K, false)) {
        if (err) *err = "invalid curvature in YAQA factor " + name;
        return false;
    }
    return true;
}

std::string amp_yaqa_mask_policy_tag() {
    const char * r = std::getenv("AMP_YAQA_REQUIRE_MASK");
    const char * m = std::getenv("AMP_YAQA_M5_OPS");
    const bool req = r && r[0] == '1';
    const bool ops = m && m[0] == '1';
    if (!req && !ops) return std::string();
    const char * c = std::getenv("AMP_YAQA_MAX_MASK_ELEMS");
    const long long cap = (c && std::atoll(c) > 0) ? std::atoll(c) : 8388608LL;
    return std::string("m5-policy:require_mask=") + (req ? "1" : "0") + ";m5_ops=" + (ops ? "1" : "0") + ";mask_cap=" + std::to_string(cap);
}

std::string amp_compute_yaqa_cache_hex(
        const std::array<uint8_t, 32> & model_sha,
        const std::array<uint8_t, 32> & cal_toc_sha,
        const AmpYaqaOptions & opts) {
    Sha256 ysha;
    ysha.update_str("amp-autoyaqa-v11");
    ysha.update(model_sha.data(), 32);
    ysha.update(cal_toc_sha.data(), 32);
    if (!opts.ple_path.empty()) {
        ysha.update_str("ple:");
        ysha.update_str(opts.ple_path);
        std::array<uint8_t, 32> ple_sha{};
        uint64_t ple_sz = 0;
        if (fingerprint_file_sha256(opts.ple_path, ple_sha, ple_sz)) {
            ysha.update_pod(ple_sz);
            ysha.update(ple_sha.data(), 32);
        } else {
            return "";
        }
    }
    if (opts.calib_text_path.empty()) {
        ysha.update_str("builtin-tmpl-v2-ps1");
    } else {
        ysha.update_str("file-sha-ps1-v2:");
        ysha.update_str(opts.calib_text_path);
        std::array<uint8_t, 32> fsha{};
        uint64_t fsz = 0;
        if (fingerprint_file_sha256(opts.calib_text_path, fsha, fsz)) {
            ysha.update_pod(fsz);
            ysha.update(fsha.data(), 32);
        } else {
            return "";
        }
    }
    const uint32_t ylv = (uint32_t) opts.level;
    ysha.update_pod(ylv);
    if (opts.target != AMP_YAQA_TARGET_FULL) {
        const uint32_t yt = (uint32_t) opts.target;
        ysha.update_pod(yt);
        ysha.update_pod(opts.sampler_top_k);
        ysha.update_pod(opts.sampler_temp);
        ysha.update_pod(opts.sampler_top_p);
        ysha.update_pod(opts.sampler_min_p);
    }
    ysha.update_pod(opts.iters);
    ysha.update_pod(opts.n_tokens);
    ysha.update_pod(opts.seq_len);
    ysha.update_pod(opts.yaqa_draws);
    int64_t eff_max_m = (opts.max_yaqa_m > 0) ? opts.max_yaqa_m : amp_auto_max_yaqa_m(get_available_host_ram_bytes());
    if (const char * em = std::getenv("AMP_YAQA_MAX_M")) {
        const long long v = std::atoll(em);
        if (v >= 16) eff_max_m = (int64_t) v;
    }
    ysha.update_pod(eff_max_m);
    if (const char * elr = std::getenv("AMP_YAQA_LAYER_RANGE")) {
        if (elr[0] != '\0') {
            ysha.update_str("layer-range-v1:");
            ysha.update_str(elr);
        }
    }
    ysha.update_pod(opts.seed);
    if (opts.depth_sched.enabled) {
        // EXTREV-LONGCAL: hashed only when ON (OFF fingerprints unchanged).
        ysha.update_str("depth-sched-v1:");
        ysha.update_pod(opts.depth_sched.min_pos);
        ysha.update_pod(opts.depth_sched.max_pos);
    }
    const uint8_t y_gdn    = opts.enable_gdn_grad ? 1u : 0u;
    const uint8_t y_kcb    = opts.keep_cal_b ? 1u : 0u;
    const uint8_t y_moe    = opts.include_moe_diag ? 1u : 0u;
    const uint8_t y_strict = opts.strict_tape ? 1u : 0u;
    ysha.update_pod(y_gdn);
    ysha.update_pod(y_kcb);
    ysha.update_pod(y_moe);
    ysha.update_pod(y_strict);
    {   // results collected under another sparse-mask policy are a different measurement; empty tag (switch off) keeps old keys
        const std::string tag = amp_yaqa_mask_policy_tag();
        if (!tag.empty()) ysha.update_str(tag);
    }
    if (opts.tmask) {
        ysha.update_str("tmask-v1:"); // EXTREV-MTOKLOSS: only hashed when on, so flag-off keys are unchanged
    }
    {
        bool flip_on = false;
        AmpMarginGate fg{};
        amp_yaqa_effective_flip_cfg(opts, flip_on, fg);
        if (flip_on) {
            // Hashed ONLY when flip_aware_cal is ON so flag-OFF cache keys stay bit-identical.
            ysha.update_str("flip-aware-v1:");
            ysha.update_pod(fg.sigma0);
            ysha.update_pod(fg.nu);
            ysha.update_pod(fg.p_lo);
            ysha.update_pod(fg.p_hi);
            ysha.update_pod(fg.top_k);
            ysha.update_pod(fg.m_cut_mult);
        }
    }
    ysha.update_str(amp_yaqa_collect_tag(amp_yaqa_collect_cfg(opts)));
    return Sha256::to_hex(ysha.finish());
}

static double compute_tensor_mean_w2(const ggml_tensor * w) {
    if (!w) return 0.0;
    const int64_t K = w->ne[0];
    const int64_t total_rows = w->ne[1] * std::max<int64_t>(1, w->ne[2]) * std::max<int64_t>(1, w->ne[3]);
    if (K <= 0 || total_rows <= 0) return 0.0;
    const ggml_type_traits * tr = ggml_get_type_traits(w->type);
    const bool is_f32 = (w->type == GGML_TYPE_F32);
    if (!is_f32 && (!tr || !tr->to_float)) return 0.0;
    const size_t row_bytes = ggml_row_size(w->type, K);
    if (row_bytes == 0) return 0.0;
    const int64_t max_chunk_rows = std::max<int64_t>(1, std::min<int64_t>(total_rows, (int64_t) ((8ULL << 20) / std::max<size_t>(1, row_bytes))));
    std::vector<uint8_t> raw_buf((size_t) max_chunk_rows * row_bytes);
    std::vector<float> f32_row((size_t) K);
    double sum_sq = 0.0;
    int64_t done = 0;
    while (done < total_rows) {
        const int64_t nr = std::min<int64_t>(max_chunk_rows, total_rows - done);
        const size_t off = (size_t) done * row_bytes;
        const size_t nbytes = (size_t) nr * row_bytes;
        if (w->buffer) {
            ggml_backend_tensor_get(w, raw_buf.data(), off, nbytes);
        } else if (w->data) {
            std::memcpy(raw_buf.data(), reinterpret_cast<const uint8_t *>(w->data) + off, nbytes);
        } else {
            return 0.0;
        }
        for (int64_t r = 0; r < nr; ++r) {
            const uint8_t * rp = raw_buf.data() + (size_t) r * row_bytes;
            const float * fp = nullptr;
            if (is_f32) {
                fp = reinterpret_cast<const float *>(rp);
            } else {
                tr->to_float(rp, f32_row.data(), K);
                fp = f32_row.data();
            }
            double row_sq = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                const double v = (double) fp[c];
                row_sq += v * v;
            }
            sum_sq += row_sq;
        }
        done += nr;
    }
    const double n_elem = (double) K * (double) total_rows;
    return (n_elem > 0.0 && std::isfinite(sum_sq)) ? (sum_sq / n_elem) : 0.0;
}

// Multi-threaded L1-blocked weighted outer product: acc_full_f64 [D, D] += sum_t w_t * x_t * x_t^T.
static constexpr int64_t kSyrkBlk = 64;
static void weighted_syrk_f64_cpu(
        const float * X,
        const float * w,
        int64_t T, int64_t D,
        double * acc_full_f64,
        int n_threads) {
    if (!X || !acc_full_f64 || T <= 0 || D <= 0) return;
    std::vector<float> Xw((size_t) T * (size_t) D);
    for (int64_t t = 0; t < T; ++t) {
        const float wt = w ? std::max(0.0f, w[t]) : 1.0f;
        const float sw = std::sqrt(wt);
        const float * src = X + (size_t) t * (size_t) D;
        float *       dst = Xw.data() + (size_t) t * (size_t) D;
        for (int64_t c = 0; c < D; ++c) dst[c] = src[c] * sw;
    }
    const int64_t nb = (D + kSyrkBlk - 1) / kSyrkBlk;
    // Build upper-triangle block list (ib <= jb) so parallel_for_dynamic distributes work evenly without write races.
    std::vector<std::pair<int64_t, int64_t>> blocks;
    blocks.reserve((size_t) (nb * (nb + 1) / 2));
    for (int64_t ib = 0; ib < nb; ++ib) {
        for (int64_t jb = ib; jb < nb; ++jb) blocks.emplace_back(ib, jb);
    }
    parallel_for_dynamic(n_threads, (int64_t) blocks.size(), [&](int64_t bidx) {
        const int64_t ib = blocks[(size_t) bidx].first;
        const int64_t jb = blocks[(size_t) bidx].second;
        const int64_t i0 = ib * kSyrkBlk, i1 = std::min<int64_t>(D, i0 + kSyrkBlk);
        const int64_t j0 = jb * kSyrkBlk, j1 = std::min<int64_t>(D, j0 + kSyrkBlk);
        const int64_t mi = i1 - i0, mj = j1 - j0;
        double tile[kSyrkBlk][kSyrkBlk] = {};
        if (ib == jb) {
            for (int64_t t = 0; t < T; ++t) {
                const float * xt = Xw.data() + (size_t) t * (size_t) D + (size_t) i0;
                for (int64_t di = 0; di < mi; ++di) {
                    const double xi = (double) xt[di];
                    if (xi == 0.0) continue;
                    double * tr = tile[di];
                    for (int64_t dj = di; dj < mj; ++dj) tr[dj] += xi * (double) xt[dj];
                }
            }
            for (int64_t di = 0; di < mi; ++di) {
                double * dst = acc_full_f64 + (size_t) (i0 + di) * (size_t) D + (size_t) i0;
                for (int64_t dj = di; dj < mj; ++dj) dst[dj] += tile[di][dj];
            }
            for (int64_t dj = 0; dj < mj; ++dj) {
                double * dst = acc_full_f64 + (size_t) (i0 + dj) * (size_t) D + (size_t) i0;
                for (int64_t di = 0; di < dj; ++di) dst[di] += tile[di][dj];
            }
        } else {
            for (int64_t t = 0; t < T; ++t) {
                const float * xi_p = Xw.data() + (size_t) t * (size_t) D + (size_t) i0;
                const float * xj_p = Xw.data() + (size_t) t * (size_t) D + (size_t) j0;
                for (int64_t di = 0; di < mi; ++di) {
                    const double xi = (double) xi_p[di];
                    if (xi == 0.0) continue;
                    double * tr = tile[di];
                    for (int64_t dj = 0; dj < mj; ++dj) tr[dj] += xi * (double) xj_p[dj];
                }
            }
            for (int64_t di = 0; di < mi; ++di) {
                double * dst = acc_full_f64 + (size_t) (i0 + di) * (size_t) D + (size_t) j0;
                for (int64_t dj = 0; dj < mj; ++dj) dst[dj] += tile[di][dj];
            }
            for (int64_t dj = 0; dj < mj; ++dj) {
                double * dst = acc_full_f64 + (size_t) (j0 + dj) * (size_t) D + (size_t) i0;
                for (int64_t di = 0; di < mi; ++di) dst[di] += tile[di][dj];
            }
        }
    });
}

static constexpr char     kYaqaCkptMagic[8] = { 'Y','A','Q','C','K','P','T','1' };
static constexpr uint32_t kYaqaCkptVersion  = 3u; // 3: adds raw_flip_trace per TOC entry (v2 still readable)

static void ckpt_push(std::vector<uint8_t> & buf, const void * p, size_t n) {
    const size_t o = buf.size();
    buf.resize(o + n);
    if (n > 0) std::memcpy(buf.data() + o, p, n);
}

static bool ckpt_pop(const uint8_t * data, size_t len, size_t & pos, void * out, size_t n) {
    if (n > len - pos) return false;
    if (n > 0) std::memcpy(out, data + pos, n);
    pos += n;
    return true;
}

bool amp_yaqa_ckpt_save_atomic(const std::string & ckpt_path, const AmpYaqaCkptState & st, std::string * err) {
    if (ckpt_path.empty()) {
        if (err) *err = "empty YAQA checkpoint path";
        return false;
    }
    std::vector<uint8_t> payload;
    const uint32_t cfg_len = (uint32_t) st.cfg_hex.size();
    ckpt_push(payload, &cfg_len, 4);
    if (cfg_len > 0) ckpt_push(payload, st.cfg_hex.data(), cfg_len);
    ckpt_push(payload, &st.n_slices, 4);
    ckpt_push(payload, &st.next_slice, 4);
    ckpt_push(payload, &st.n_layers_done, 4);
    ckpt_push(payload, &st.cursor, 8);
    ckpt_push(payload, &st.worst_rel, 8);
    ckpt_push(payload, &st.n_tensors, 4);
    ckpt_push(payload, &st.n_full_a, 4);
    ckpt_push(payload, &st.n_moe_shared_full_a, 4);
    ckpt_push(payload, &st.n_diag_a, 4);
    ckpt_push(payload, &st.n_moe_diag_a, 4);
    ckpt_push(payload, &st.n_zero_grad, 4);
    ckpt_push(payload, &st.n_spike_clamped, 8);
    ckpt_push(payload, &st.max_spike_ratio, 8);
    ckpt_push(payload, &st.n_tok_capped, 8);
    ckpt_push(payload, &st.max_top1_share, 8);
    const uint64_t n_neff = (uint64_t) st.tok_n_eff_all.size();
    ckpt_push(payload, &n_neff, 8);
    if (n_neff > 0) ckpt_push(payload, st.tok_n_eff_all.data(), (size_t) n_neff * sizeof(double));
    const uint64_t n_toc = (uint64_t) st.toc.size();
    ckpt_push(payload, &n_toc, 8);
    bool has_any_flip_meta = false;
    for (const auto & e : st.toc) {
        if (e.raw_flip_trace > 0.0 || e.mean_w2 > 0.0) { has_any_flip_meta = true; break; }
    }
    // Emit legacy v2 bytes when no flip metadata is present so flag-OFF checkpoints stay byte-identical and backward compatible.
    const uint32_t write_ckpt_ver = has_any_flip_meta ? kYaqaCkptVersion : 2u;
    for (const auto & e : st.toc) {
        const uint32_t nl = (uint32_t) e.name.size();
        ckpt_push(payload, &nl, 4);
        if (nl > 0) ckpt_push(payload, e.name.data(), nl);
        ckpt_push(payload, &e.M, 8);
        ckpt_push(payload, &e.K, 8);
        ckpt_push(payload, &e.E, 8);
        ckpt_push(payload, &e.a_is_diag, 1);
        ckpt_push(payload, &e.raw_trace, 8);
        if (write_ckpt_ver >= 3u) {
            ckpt_push(payload, &e.raw_flip_trace, 8);
            ckpt_push(payload, &e.mean_w2, 8);
        }
        ckpt_push(payload, &e.off, 8);
        ckpt_push(payload, &e.size, 8);
        ckpt_push(payload, e.sha.data(), 32);
    }

    Sha256 sh;
    sh.update(payload.data(), payload.size());
    const auto dig = sh.finish();
    const uint64_t pay_sz = (uint64_t) payload.size();

    const fs::path dst_p(ckpt_path);
    const fs::path tmp_p = make_unique_tmp_path(dst_p);
    FILE * f = std::fopen(tmp_p.string().c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot open temp YAQA checkpoint file: " + tmp_p.string();
        return false;
    }
    bool ok = (std::fwrite(kYaqaCkptMagic, 1, 8, f) == 8) &&
              (std::fwrite(&write_ckpt_ver, 4, 1, f) == 1) &&
              (std::fwrite(&pay_sz, 8, 1, f) == 1) &&
              (std::fwrite(dig.data(), 1, 32, f) == 32) &&
              (payload.empty() || std::fwrite(payload.data(), 1, payload.size(), f) == payload.size()) &&
              (std::fflush(f) == 0);
#if !defined(_WIN32)
    if (ok) ok = (::fsync(fileno(f)) == 0);
#endif
    const bool closed = (std::fclose(f) == 0);
    if (!ok || !closed || !atomic_replace_file(tmp_p, dst_p)) {
        std::error_code ec;
        fs::remove(tmp_p, ec);
        if (err) *err = "failed finalizing YAQA checkpoint: " + ckpt_path;
        return false;
    }
    return true;
}

bool amp_yaqa_ckpt_load(
        const std::string & ckpt_path, const std::string & expect_cfg_hex, int32_t expect_n_slices,
        AmpYaqaCkptState & out, std::string * err) {
    out = {};
    std::ifstream ifs(ckpt_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "cannot open YAQA checkpoint";
        return false;
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz < 52) {
        if (err) *err = "YAQA checkpoint truncated header";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    char magic[8];
    uint32_t ver = 0;
    uint64_t pay_sz = 0;
    std::array<uint8_t, 32> want_dig{};
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char *>(&ver), 4);
    ifs.read(reinterpret_cast<char *>(&pay_sz), 8);
    ifs.read(reinterpret_cast<char *>(want_dig.data()), 32);
    if (!ifs.good() || std::memcmp(magic, kYaqaCkptMagic, 8) != 0 || (ver != 2u && ver != kYaqaCkptVersion) ||
        (uint64_t) fsz != 52u + pay_sz || pay_sz > (512ULL << 20)) {
        if (err) *err = "YAQA checkpoint magic/version/size mismatch";
        return false;
    }
    std::vector<uint8_t> payload((size_t) pay_sz);
    if (pay_sz > 0) ifs.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) pay_sz);
    if (!ifs.good()) {
        if (err) *err = "YAQA checkpoint payload read error";
        return false;
    }
    Sha256 sh;
    sh.update(payload.data(), payload.size());
    if (sh.finish() != want_dig) {
        if (err) *err = "YAQA checkpoint SHA-256 mismatch";
        return false;
    }

    size_t pos = 0;
    uint32_t cfg_len = 0;
    if (!ckpt_pop(payload.data(), payload.size(), pos, &cfg_len, 4) || cfg_len > 256u) {
        if (err) *err = "YAQA checkpoint corrupt cfg_len";
        return false;
    }
    out.cfg_hex.resize(cfg_len);
    if (cfg_len > 0 && !ckpt_pop(payload.data(), payload.size(), pos, out.cfg_hex.data(), cfg_len)) {
        if (err) *err = "YAQA checkpoint corrupt cfg_hex";
        return false;
    }
    if (!ckpt_pop(payload.data(), payload.size(), pos, &out.n_slices, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.next_slice, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_layers_done, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.cursor, 8) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.worst_rel, 8) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_tensors, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_full_a, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_moe_shared_full_a, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_diag_a, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_moe_diag_a, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_zero_grad, 4) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_spike_clamped, 8) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.max_spike_ratio, 8) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.n_tok_capped, 8) ||
        !ckpt_pop(payload.data(), payload.size(), pos, &out.max_top1_share, 8)) {
        if (err) *err = "YAQA checkpoint corrupt header counters";
        return false;
    }
    uint64_t n_neff = 0, n_toc = 0;
    if (!ckpt_pop(payload.data(), payload.size(), pos, &n_neff, 8) || n_neff > (1ULL << 20)) {
        if (err) *err = "YAQA checkpoint corrupt n_eff count";
        return false;
    }
    out.tok_n_eff_all.resize((size_t) n_neff);
    if (n_neff > 0 && !ckpt_pop(payload.data(), payload.size(), pos, out.tok_n_eff_all.data(), (size_t) n_neff * sizeof(double))) {
        if (err) *err = "YAQA checkpoint corrupt n_eff data";
        return false;
    }
    if (!ckpt_pop(payload.data(), payload.size(), pos, &n_toc, 8) || n_toc > (1ULL << 20)) {
        if (err) *err = "YAQA checkpoint corrupt toc count";
        return false;
    }
    out.toc.reserve((size_t) n_toc);
    for (uint64_t i = 0; i < n_toc; ++i) {
        AmpYaqaCkptTocEntry e;
        uint32_t nl = 0;
        if (!ckpt_pop(payload.data(), payload.size(), pos, &nl, 4) || nl > 4096u) {
            if (err) *err = "YAQA checkpoint corrupt toc name len";
            return false;
        }
        e.name.resize(nl);
        if ((nl > 0 && !ckpt_pop(payload.data(), payload.size(), pos, e.name.data(), nl)) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.M, 8) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.K, 8) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.E, 8) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.a_is_diag, 1) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.raw_trace, 8) ||
            (ver >= 3u && (!ckpt_pop(payload.data(), payload.size(), pos, &e.raw_flip_trace, 8) ||
                           !ckpt_pop(payload.data(), payload.size(), pos, &e.mean_w2, 8))) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.off, 8) ||
            !ckpt_pop(payload.data(), payload.size(), pos, &e.size, 8) ||
            !ckpt_pop(payload.data(), payload.size(), pos, e.sha.data(), 32) ||
            !std::isfinite(e.raw_flip_trace) || e.raw_flip_trace < 0.0 ||
            !std::isfinite(e.mean_w2) || e.mean_w2 < 0.0) {
            if (err) *err = "YAQA checkpoint corrupt toc entry";
            return false;
        }
        out.toc.push_back(std::move(e));
    }
    if (pos != payload.size()) {
        if (err) *err = "YAQA checkpoint trailing bytes";
        return false;
    }
    if (!expect_cfg_hex.empty() && out.cfg_hex != expect_cfg_hex) {
        if (err) *err = "YAQA checkpoint config hash mismatch";
        return false;
    }
    if (expect_n_slices > 0 && out.n_slices != expect_n_slices) {
        if (err) *err = "YAQA checkpoint slice count mismatch";
        return false;
    }
    if (out.next_slice < 0 || out.next_slice > out.n_slices || out.cursor < sizeof(YaqaFileHdr)) {
        if (err) *err = "YAQA checkpoint slice/cursor out of bounds";
        return false;
    }
    return true;
}

AmpYaqaSummary amp_run_yaqa_collection(const AmpYaqaOptions & opts) {
    AmpYaqaSummary sum;
    const auto t0 = std::chrono::steady_clock::now();
    const bool trace_only = opts.trace_only;
    const bool write_yaqa_file = !opts.out_path.empty();

    bool eff_flip_aware = false;
    AmpMarginGate eff_margin_gate{};
    amp_yaqa_effective_flip_cfg(opts, eff_flip_aware, eff_margin_gate);
    if (trace_only && !opts.flip_aware_cal) {
        eff_flip_aware = false;
    }
    if (eff_flip_aware && opts.level == AMP_YAQA_SEQ) {
        sum.error_msg = "--flip-aware-cal requires --yaqa-level token (seq-level trace normalization is incompatible with per-token margin draws)";
        return sum;
    }

    if (opts.model_path.empty()) {
        sum.error_msg = "model_path is required for YAQA";
        return sum;
    }
    if (!trace_only && (opts.cal_path.empty() || opts.out_path.empty())) {
        sum.error_msg = "model_path, cal_path, and out_path are required for YAQA";
        return sum;
    }

    AmpCalReader cal;
    const bool have_cal_file = !opts.cal_path.empty();
    if (have_cal_file) {
        std::string cerr;
        if (!cal.open(opts.cal_path, &cerr)) {
            sum.error_msg = "failed opening .ampcal for YAQA: " + cerr;
            return sum;
        }
    }

    AmpModelSource model_src;
    std::string src_err;
    if (!amp_inspect_model_sources(opts.model_path, opts.ple_path, model_src, &src_err, false)) {
        sum.error_msg = "failed inspecting model sources for YAQA: " + src_err;
        return sum;
    }

    std::array<uint8_t, 32> model_sha{}, ple_sha{};
    uint64_t model_sz = 0, ple_sz = 0;
    if (have_cal_file || write_yaqa_file) {
        if (!compute_model_source_fingerprint(opts.model_path, opts.ple_path, model_sha, model_sz, ple_sha, ple_sz)) {
            sum.error_msg = "failed fingerprinting model/PLE sources";
            return sum;
        }
    }
    if (have_cal_file) {
        if (model_sha != cal.meta().model_sha256 || model_sz != cal.meta().model_file_size) {
            std::string xnote, xerr;
            if (!opts.allow_cross_precision_cal) {
                sum.error_msg = "YAQA .ampcal fingerprint mismatch with input model (cross-precision reuse needs explicit --allow-cross-precision-cal)";
                return sum;
            }
            if (!amp_cal_accepts_cross_precision(cal.meta(), opts.model_path, opts.ple_path, &xnote, &xerr)) {
                sum.error_msg = "YAQA .ampcal fingerprint mismatch with input model (" + xerr + ")";
                return sum;
            }
            std::fprintf(stderr, "[yaqa] .ampcal accepted across precisions: %s\n", xnote.c_str());
        }
        if ((!opts.ple_path.empty() || cal.version() >= AMPCAL_VERSION_V3) &&
            (ple_sha != cal.meta().ple_sha256 || ple_sz != cal.meta().ple_file_size)) {
            sum.error_msg = "YAQA .ampcal external PLE fingerprint mismatch (recalibrate with current --ple)";
            return sum;
        }
    }

    // Populate allowed_names (and GGUF tensor inventory for standalone trace_only mode without .ampcal)
    std::unordered_set<std::string> allowed_names;
    std::vector<AmpTensorRecord> gguf_linear_tensors;
    for (const auto & lp : model_src.split_paths) {
        struct ggml_context * gctx = nullptr;
        struct gguf_init_params gp = { true, &gctx };
        struct gguf_context * gf_inv = gguf_init_from_file(lp.c_str(), gp);
        if (gf_inv) {
            const int64_t nt = gguf_get_n_tensors(gf_inv);
            for (int64_t i = 0; i < nt; ++i) {
                const char * nm = gguf_get_tensor_name(gf_inv, i);
                if (!nm || !nm[0]) continue;
                allowed_names.insert(nm);
                if (!have_cal_file && gctx) {
                    const ggml_tensor * gt = ggml_get_tensor(gctx, nm);
                    if (!gt || gt->ne[0] <= 1 || gt->ne[1] <= 1) continue;
                    AmpTensorRecord tr;
                    tr.name = nm;
                    for (int d = 0; d < 4; ++d) tr.ne[d] = gt->ne[d];
                    tr.ggml_type = (int32_t) gt->type;
                    tr.layer_idx = amp_parse_layer_idx(tr.name);
                    tr.is_moe_3d = (gt->ne[2] > 1) ? 1u : 0u;
                    tr.role_flags = amp_classify_tensor_role(tr.name, gt->ne[0], gt->ne[1], gt->ne[2]);
                    gguf_linear_tensors.push_back(std::move(tr));
                }
            }
            gguf_free(gf_inv);
            if (gctx) ggml_free(gctx);
        }
    }

    const bool max_m_env = (std::getenv("AMP_YAQA_MAX_M") && std::atoll(std::getenv("AMP_YAQA_MAX_M")) >= 16);
    const bool max_m_auto = !max_m_env && (opts.max_yaqa_m <= 0);
    int64_t eff_max_yaqa_m = (opts.max_yaqa_m > 0) ? opts.max_yaqa_m : amp_auto_max_yaqa_m(get_available_host_ram_bytes());
    if (max_m_env) {
        eff_max_yaqa_m = (int64_t) std::atoll(std::getenv("AMP_YAQA_MAX_M"));
    }
    if (max_m_auto) {
        printf("[amp-yaqa] Auto-scaled max_yaqa_m=%lld from %.1f GiB free host RAM\n",
               (long long) eff_max_yaqa_m,
               (double) get_available_host_ram_bytes() / (1024.0 * 1024.0 * 1024.0));
    }
    bool have_layer_range = false;
    int32_t layer_lo = 0, layer_hi = INT32_MAX;
    if (const char * elr = std::getenv("AMP_YAQA_LAYER_RANGE")) {
        if (elr[0] != '\0') {
            int lo = 0, hi = 0;
            if (std::sscanf(elr, "%d:%d", &lo, &hi) == 2 && lo <= hi && lo >= 0) {
                have_layer_range = true;
                layer_lo = (int32_t) lo;
                layer_hi = (int32_t) hi;
                printf("[amp-yaqa] Layer range filter: [%d, %d] (AMP_YAQA_LAYER_RANGE=%s)\n", layer_lo, layer_hi, elr);
            } else {
                sum.error_msg = std::string("invalid AMP_YAQA_LAYER_RANGE='") + elr + "' (expected L0:L1 with 0 <= L0 <= L1)";
                return sum;
            }
        }
    }

    // Collect eligible 2D linear trunk tensors AND 3D MoE experts
    const std::vector<AmpTensorRecord> & src_tensors = have_cal_file ? cal.meta().topology.tensors : gguf_linear_tensors;
    std::vector<AmpTensorRecord> active_tensors;
    std::set<int32_t> layer_set;
    const bool keep_head = trace_only || opts.include_output_head;
    for (const auto & tr : src_tensors) {
        allowed_names.insert(tr.name);
        if (have_layer_range && (tr.layer_idx < layer_lo || tr.layer_idx > layer_hi)) continue;
        const bool is_moe = (tr.is_moe_3d != 0u || tr.ne[2] > 1);
        if (is_moe && (!opts.include_moe_diag || tr.ne[2] <= 1 || tr.ne[2] > AMPCAL_MAX_EXPS)) continue;
        if (tr.role_flags & AMP_ROLE_EMBED) continue;
        if (!trace_only && (tr.role_flags & (AMP_ROLE_STRUCTURAL | AMP_ROLE_MOE_ROUTER))) continue;
        if (!keep_head && (tr.role_flags & AMP_ROLE_OUTPUT)) continue;
        if (trace_only && amp_is_named_structural_tensor(tr.name) && !(tr.role_flags & AMP_ROLE_MOE_ROUTER)) continue;
        if (!trace_only && ((tr.ne[0] % 128) != 0 || (tr.ne[1] % 16) != 0)) continue;
        if (tr.ne[0] <= 1 || tr.ne[1] <= 1) continue;
        active_tensors.push_back(tr);
        layer_set.insert(tr.layer_idx);
    }
    if (active_tensors.empty()) {
        sum.error_msg = "no eligible linear tensors for YAQA Kronecker Fisher";
        return sum;
    }

    // Optional external calibration text (if empty, built-in corpus will be rendered cleanly using the model chat template)
    std::string calib_text;
    if (!opts.calib_text_path.empty()) {
        std::ifstream tf(fs::path(opts.calib_text_path), std::ios::binary | std::ios::ate);
        if (!tf) {
            sum.error_msg = "cannot open calibration text file '" + opts.calib_text_path + "' for YAQA";
            return sum;
        }
        const auto sz_pos = tf.tellg();
        if (sz_pos < 0) {
            sum.error_msg = "failed to determine size of calibration text file '" + opts.calib_text_path + "' for YAQA";
            return sum;
        }
        const uint64_t file_sz = (uint64_t) sz_pos;
        constexpr uint64_t kMaxCalibBytes = 64ULL << 20;
        if (file_sz > kMaxCalibBytes) {
            fprintf(stderr, "[amp-yaqa] WARNING: calibration text file '%s' is %.2f MiB (exceeds 64 MiB safety cap); refusing silent truncation!\n",
                    opts.calib_text_path.c_str(), (double) file_sz / 1048576.0);
            sum.error_msg = "calibration text file exceeds 64 MiB cap (refusing silent truncation); split or subsample it first";
            return sum;
        }
        const size_t read_sz = (size_t) file_sz;
        tf.seekg(0, std::ios::beg);
        calib_text.resize(read_sz);
        if (read_sz > 0) {
            tf.read(&calib_text[0], (std::streamsize) read_sz);
            if (!tf) calib_text.resize((size_t) tf.gcount());
        }
        if (calib_text.size() < 256u) {
            sum.error_msg = "YAQA calibration text file is too small (< 256 bytes)";
            return sum;
        }
    }
    if (opts.tmask && (calib_text.empty() || !amp_tmask_text_has_markers(calib_text))) {
        sum.error_msg = "YAQA --tmask needs a masked calibration text file (tools/amp-quant/tmask_build.py)";
        return sum;
    }
    if (!opts.tmask && amp_tmask_text_has_markers(calib_text)) {
        printf("[amp-yaqa] %s\n", amp_tmask_off_warning());
    }

    llama_backend_init();
    const uint64_t total_load_sz = (model_src.total_size_bytes > 0) ? model_src.total_size_bytes : model_sz;
    const int32_t eff_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : amp_estimate_auto_ngl(opts.model_path, total_load_sz, opts.cpu_only, opts.vram_budget_gib,
                                3.0 + (opts.depth_sched.enabled   // EXTREV-LONGCAL: F32 KV up to the band end
                                       ? amp_depth_kv_cache_gib(opts.model_path,
                                             std::min<int64_t>(131072, opts.depth_sched.max_pos > 0 ? opts.depth_sched.max_pos : 131072), 4.0)
                                       : 0.0));

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers    = eff_ngl;
    mparams.load_mode       = LLAMA_LOAD_MODE_MMAP;
    mparams.use_extra_bufts = false; // Keep raw unrepacked weights: CPU_REPACK iface.get_tensor is nullptr and SIGSEGVs tape dequant on MXFP4/MoE CPU layers

    // Check O(1) TOC metadata: fixed-cal-B 1-pass A-only mode requires every active 2D tensor to have a full .ampcal Hessian.
    // 3D MoE tensors use per-expert diagonal H_out + per-expert B_diag_norm from .ampcal without forcing coupled-ALS.
    // In trace_only mode, ALWAYS bypass coupled-ALS and dense A/B allocation (even with compact/missing .ampcal).
    std::unordered_map<uint32_t, const AmpHessTocEntry *> gid_to_toc;
    if (have_cal_file) {
        for (const auto & te : cal.meta().hess_toc) gid_to_toc[te.group_id] = &te;
    }
    uint32_t n_missing_full_cal_h = 0;
    size_t n_dense_active = 0;
    std::unordered_set<std::string> full_cal_names;
    if (!trace_only) {
        for (const auto & tr : active_tensors) {
            if (tr.is_moe_3d != 0u || tr.ne[2] > 1) continue;
            ++n_dense_active;
            const uint32_t gid = cal.find_group_for_tensor(tr.name);
            auto tit = gid_to_toc.find(gid);
            const bool has_full = (gid != UINT32_MAX && tit != gid_to_toc.end() &&
                                   tit->second->K == tr.ne[0] &&
                                   tit->second->kind != AMP_HESS_NONE &&
                                   tit->second->kind != AMP_HESS_DIAG_ONLY);
            if (has_full) full_cal_names.insert(tr.name);
            else ++n_missing_full_cal_h;
        }
    }
    const bool partial_ram_demoted = have_cal_file &&
                                     n_dense_active > 0 && n_missing_full_cal_h > 0 && n_missing_full_cal_h < n_dense_active;
    const bool fixed_cal_b_fast = trace_only ||
                                  (opts.keep_cal_b && (opts.level == AMP_YAQA_TOKEN) &&
                                   (n_missing_full_cal_h == 0 || partial_ram_demoted));
    if (!trace_only && opts.keep_cal_b && (opts.level == AMP_YAQA_TOKEN) && n_missing_full_cal_h > 0) {
        if (partial_ram_demoted) {
            printf("[amp-yaqa] Note: %u/%zu dense active tensors use diagonal .ampcal B (RAM-demoted); "
                   "keeping fixed-cal-B-1pass mode (full B where available, calibrated diag B on demoted tensors)\n",
                   n_missing_full_cal_h, n_dense_active);
        } else {
            fprintf(stderr, "[amp-yaqa] WARNING: %u/%zu dense active tensors lack a full .ampcal Hessian (diagonal-only/missing); "
                    "falling back from fixed-cal-B-1pass into %d-iter compact-cal coupled-ALS mode (slower)\n",
                    n_missing_full_cal_h, n_dense_active, opts.iters);
        }
    }

    const int32_t base_yaqa_draws = std::clamp<int32_t>(opts.yaqa_draws, 1, 8);
    const int32_t yaqa_draws      = eff_flip_aware ? std::max<int32_t>(2, base_yaqa_draws) : base_yaqa_draws;
    const int32_t n_kl_draws      = eff_flip_aware ? (yaqa_draws - 1) : yaqa_draws;
    const int32_t flip_draw_idx   = eff_flip_aware ? (yaqa_draws - 1) : -1;
    const AmpYaqaCollectCfg ccfg = amp_yaqa_collect_cfg(opts);
    printf("[amp-yaqa] Collector: %s%s\n", amp_yaqa_collect_tag(ccfg).c_str(),
           opts.level == AMP_YAQA_TOKEN ? "" : " (seq level: legacy weights and whole-sequence cap)");
    if (eff_flip_aware) {
        printf("[amp-yaqa] Flip-aware calibration ON: kl_draws=%d flip_draw_idx=%d gate(sigma0=%.3f nu=%.2f p=[%.2f,%.2f] top_k=%d m_cut=%.2f)\n",
               n_kl_draws, flip_draw_idx, eff_margin_gate.sigma0, eff_margin_gate.nu,
               eff_margin_gate.p_lo, eff_margin_gate.p_hi, eff_margin_gate.top_k, eff_margin_gate.m_cut_mult);
    }
    printf("[amp-yaqa] Loading '%s' (splits=%zu%s%s, ngl=%d, level=%s, mode=%s, iters=%d, tokens=%lld, seq=%d, draws=%d, moe_diag=%s, gdn_grad=%s, active=%zu tensors)...\n",
           opts.model_path.c_str(),
           model_src.split_paths.size(),
           opts.ple_path.empty() ? "" : ", ple=",
           opts.ple_path.empty() ? "" : opts.ple_path.c_str(),
           eff_ngl,
           opts.level == AMP_YAQA_TOKEN ? "token" : "seq",
           trace_only ? "trace-only-fisher-1pass" : (fixed_cal_b_fast ? "fixed-cal-B-1pass" : "coupled-ALS"),
           fixed_cal_b_fast ? 1 : opts.iters, (long long) opts.n_tokens, opts.seq_len,
           yaqa_draws, opts.include_moe_diag ? "ON" : "OFF",
           opts.enable_gdn_grad ? "ON" : "OFF", active_tensors.size());
    fflush(stdout);

    llama_model * model = amp_load_model_with_sources(model_src, mparams);
    if (!model) {
        sum.error_msg = "failed loading model for YAQA";
        return sum;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    const int64_t tok_pool_cap = std::clamp<int64_t>(opts.n_tokens, 4096LL, 4194304LL);
    std::vector<llama_token> all_toks;
    std::vector<std::vector<llama_token>> depth_docs; // EXTREV-LONGCAL: whole docs, only kept when depth_sched is on
    std::vector<std::vector<uint8_t>>     depth_docs_tgt; // token flags per depth doc (only with depth + tmask)
    std::vector<uint8_t> all_tgt; // EXTREV-MTOKLOSS token flags (only when opts.tmask)
    if (opts.tmask) {
        AmpTmaskCorpus tc;
        std::string terr;
        if (!amp_tmask_tokenize_corpus_vocab(vocab, calib_text, tc, &terr)) {
            llama_model_free(model);
            sum.error_msg = "YAQA " + terr;
            return sum;
        }
        calib_text.clear();
        calib_text.shrink_to_fit();
        if (opts.depth_sched.enabled) {
            // EXTREV-LONGCAL x MTOKLOSS: deep windows come from whole sessions; keep their target flags aligned.
            depth_docs     = tc.docs;
            depth_docs_tgt = tc.docs_tgt;
        }
        all_toks = std::move(tc.flat);
        all_tgt  = std::move(tc.flat_tgt);
        // Masked windows skip context-only stretches, so keep the whole file (up to the 4M safety cap), not n_tokens.
        constexpr size_t kTmaskPoolCap = 4194304u;
        if (all_toks.size() > kTmaskPoolCap) {
            all_toks.resize(kTmaskPoolCap);
            all_tgt.resize(kTmaskPoolCap);
        }
    } else if (calib_text.size() >= 256) {
        std::vector<std::vector<llama_token>> dummy_docs;
        amp_tokenize_calib_docs_preserving_controls(
            vocab, amp_split_calib_text_docs_with_delims(calib_text), dummy_docs, all_toks);
        if (opts.depth_sched.enabled) depth_docs = std::move(dummy_docs);
        calib_text.clear();
        calib_text.shrink_to_fit();
        if ((int64_t) all_toks.size() > tok_pool_cap) {
            all_toks.resize((size_t) tok_pool_cap);
        }
    }
    if (all_toks.empty()) {
        AmpCalibMixRecipe rec;
        rec.frac_deep_100k = 0.0; // YAQA backward sequences use fixed seq_len windows (e.g. 256)
        const size_t cap_bytes = (size_t) std::min<int64_t>(tok_pool_cap * 6LL, 24LL << 20);
        const std::vector<AmpCalibSegment> segs = build_calibration_segments(cap_bytes, rec);
        all_toks.reserve((size_t) std::min<int64_t>(tok_pool_cap, 1048576LL));
        for (const auto & seg : segs) {
            std::vector<llama_token> st = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, nullptr);
            if (st.empty()) continue;
            const size_t remain = (size_t) tok_pool_cap - std::min<size_t>(all_toks.size(), (size_t) tok_pool_cap);
            if (remain == 0) break;
            const size_t take = std::min(remain, st.size());
            all_toks.insert(all_toks.end(), st.begin(), st.begin() + (ptrdiff_t) take);
        }
        if (all_toks.empty()) {
            const std::string fb = build_default_calibration_corpus((size_t) std::min<int64_t>(tok_pool_cap * 6LL, 4LL << 20));
            all_toks = common_tokenize(vocab, fb, false, true);
        }
    }
    if (all_toks.empty()) {
        llama_model_free(model);
        sum.error_msg = "calibration corpus tokenized to 0 tokens for YAQA";
        return sum;
    }
    const int32_t seq_len = std::clamp<int32_t>(opts.seq_len, 32, 512);

    // EXTREV-LONGCAL: Fisher windows sampled inside the depth band of long docs. Each doc is prefilled once (forward
    // only) up to its first window; later windows of the same doc continue the context (tape.set_continue_from).
    struct DepthWin { size_t doc; int32_t start; int32_t prev_end; }; // prev_end < 0 = first window of its doc
    std::vector<DepthWin> depth_wins;
    std::vector<std::vector<uint8_t>> depth_docs_lmask; // logit masks per depth doc (only with depth + tmask)
    int32_t depth_ctx = 0;
    if (opts.depth_sched.enabled) {
        if (depth_docs.empty()) {
            // Built-in corpus: ask for genuine long segments reaching the band.
            AmpCalibMixRecipe drec;
            drec.frac_deep_100k = 0.5;
            drec.deep_ctx_len   = std::max<int32_t>(opts.depth_sched.max_pos, opts.depth_sched.min_pos + 8 * seq_len);
            const size_t dbytes = (size_t) std::min<int64_t>(64LL << 20, std::max<int64_t>(8LL << 20, (int64_t) drec.deep_ctx_len * 12LL));
            for (const auto & seg : build_calibration_segments(dbytes, drec)) {
                if (!seg.is_deep) continue;
                std::vector<llama_token> st = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, nullptr);
                if (!st.empty()) depth_docs.push_back(std::move(st));
            }
        }
        const int32_t ctx_train = llama_model_n_ctx_train(model);
        const int64_t len_cap = std::min<int64_t>(131072, ctx_train > 0 ? (int64_t) ctx_train : 131072);
        std::vector<size_t> lens;
        for (const auto & d : depth_docs) lens.push_back((size_t) std::min<int64_t>((int64_t) d.size(), len_cap));
        const std::vector<AmpDepthPlanEntry> plan = amp_plan_depth_windows(lens, seq_len, opts.depth_sched, opts.n_tokens);
        for (const auto & e : plan) {
            int32_t prev_end = -1;
            for (int32_t st : e.starts) {
                depth_wins.push_back({ e.doc, st, prev_end });
                prev_end = st + seq_len;
            }
            depth_ctx = std::max<int32_t>(depth_ctx, e.starts.back() + seq_len + 1);
        }
        if (opts.tmask) {
            // EXTREV-LONGCAL x MTOKLOSS: keep only deep windows holding a model-written logit position; re-chain prev_end.
            depth_docs_lmask.resize(depth_docs.size());
            for (size_t d = 0; d < depth_docs.size(); ++d) depth_docs_lmask[d] = amp_tmask_logit_mask(depth_docs_tgt[d]);
            std::vector<DepthWin> kept;
            for (const auto & w : depth_wins) {
                if (amp_tmask_count(depth_docs_lmask[w.doc], (size_t) w.start, (size_t) seq_len) == 0) continue;
                const int32_t prev = (!kept.empty() && kept.back().doc == w.doc) ? kept.back().start + seq_len : -1;
                kept.push_back({ w.doc, w.start, prev });
            }
            printf("[amp-yaqa] DEPTH-SAMPLE x TMASK: %zu of %zu deep windows hold model-written positions\n", kept.size(), depth_wins.size());
            depth_wins.swap(kept);
        }
        printf("[amp-yaqa] DEPTH-SAMPLE ENGAGED: band=%s | %zu/%zu docs reach the band | %zu Fisher windows x %d tok | ctx=%d\n",
               amp_depth_schedule_str(opts.depth_sched).c_str(), plan.size(), depth_docs.size(), depth_wins.size(), seq_len, depth_ctx);
        fflush(stdout);
        if (depth_wins.empty()) {
            llama_model_free(model);
            sum.error_msg = "YAQA --depth-sample " + amp_depth_schedule_str(opts.depth_sched) +
                            (opts.tmask ? ": no deep window in the band holds a model-written (--tmask) position"
                                        : ": no calibration document reaches the band");
            return sum;
        }
        if ((int64_t) depth_wins.size() * seq_len < opts.n_tokens) {
            printf("[amp-yaqa] DEPTH-SAMPLE WARNING: band capacity %lld < %lld Fisher tokens requested; using what fits\n",
                   (long long) depth_wins.size() * seq_len, (long long) opts.n_tokens);
        }
    }
    const int64_t n_seqs  = depth_wins.empty() ? std::max<int64_t>(1, opts.n_tokens / seq_len) : (int64_t) depth_wins.size();

    // EXTREV-MTOKLOSS: windows that hold model-written positions; logit grads are seeded only there and scaled by
    // sqrt(positions / targets) so the Fisher factors stay a per-target-token mean (the finalize divides by positions).
    std::vector<uint8_t> tm_lmask;
    std::vector<size_t>  tm_wins;
    float                tm_gscale = 1.0f;
    if (opts.tmask && !depth_wins.empty()) {
        uint64_t n_tgt_visited = 0;
        for (const auto & w : depth_wins) n_tgt_visited += amp_tmask_count(depth_docs_lmask[w.doc], (size_t) w.start, (size_t) seq_len);
        const double c = (double) (n_seqs * (int64_t) seq_len) / (double) std::max<uint64_t>(1, n_tgt_visited);
        tm_gscale = (float) std::sqrt(c);
        printf("[amp-yaqa] TMASK ENGAGED (deep windows): %llu model-written positions over %lld seqs (%.1f%%), grad scale %.4f\n",
               (unsigned long long) n_tgt_visited, (long long) n_seqs, 100.0 / c, (double) tm_gscale);
        fflush(stdout);
    } else if (opts.tmask) {
        tm_lmask = amp_tmask_logit_mask(all_tgt);
        tm_wins  = amp_tmask_window_starts(all_toks.size(), seq_len, tm_lmask);
        if (tm_wins.empty()) {
            llama_model_free(model);
            sum.error_msg = "YAQA --tmask: no " + std::to_string(seq_len) + "-token window holds a model-written position";
            return sum;
        }
        const size_t tm_n_avail = tm_wins.size();
        // More target windows than sequences: spread the picks over the whole file; fewer: cycle them.
        if ((int64_t) tm_wins.size() > n_seqs) {
            std::vector<size_t> spread((size_t) n_seqs);
            for (int64_t sq = 0; sq < n_seqs; ++sq) {
                spread[(size_t) sq] = tm_wins[(size_t) ((sq * (int64_t) tm_wins.size()) / n_seqs)];
            }
            tm_wins.swap(spread);
        }
        uint64_t n_tgt_visited = 0;
        for (int64_t sq = 0; sq < n_seqs; ++sq) {
            n_tgt_visited += amp_tmask_count(tm_lmask, tm_wins[(size_t) sq % tm_wins.size()], (size_t) seq_len);
        }
        const double c = (double) (n_seqs * (int64_t) seq_len) / (double) std::max<uint64_t>(1, n_tgt_visited);
        tm_gscale = (float) std::sqrt(c);
        printf("[amp-yaqa] TMASK ENGAGED: %zu target window(s) of %d, %llu model-written positions over %lld seqs (%.1f%%), grad scale %.4f\n",
               tm_n_avail, seq_len, (unsigned long long) n_tgt_visited, (long long) n_seqs,
               100.0 / c, (double) tm_gscale);
        fflush(stdout);
    }

    const int32_t nt = (opts.n_threads > 0) ? opts.n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);

    AmpReverseTape tape;
    tape.set_allowed_weights(allowed_names);
    tape.set_copy_free_tape(false); // autoyaqa has not been verified with copy-free tape yet
    tape.set_use_cuda(!opts.cpu_only);
    tape.set_n_threads(nt);
    tape.set_n_vocab(llama_vocab_n_tokens(vocab));
    if (!depth_wins.empty()) {
        // EXTREV-LONGCAL: deep K/V views (d * kv_len * n_head_kv > 16M elems at 50-100K) must be captured for the
        // FLASH_ATTN_EXT VJP; allow them within half of free host RAM per sequence.
        const uint64_t av = get_available_host_ram_bytes();
        const uint64_t budget = (av > 0) ? av / 2u : (8ULL << 30);
        tape.set_capture_limits(16777216LL, budget);
        printf("[amp-yaqa] DEPTH-SAMPLE tape: large-node capture budget %.2f GiB/sequence\n", (double) budget / 1073741824.0);
    }
    tape.set_enable_gdn_grad(opts.enable_gdn_grad);
    tape.set_strict_unhandled(opts.strict_tape);
    tape.set_parallel_logit_grad(true);
    tape.set_profile_first_seq(true);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) (depth_wins.empty() ? seq_len : depth_ctx);
    cparams.n_batch           = (uint32_t) seq_len;
    cparams.n_ubatch          = (uint32_t) seq_len;
    cparams.n_threads         = nt;
    cparams.n_threads_batch   = nt;
    cparams.type_k            = GGML_TYPE_F32; // Exact F32 KV cache so SET_ROWS/VIEW backprop reaches attn_k/attn_v cleanly!
    cparams.type_v            = GGML_TYPE_F32;
    cparams.sj_kvarn_bits_k   = 0;
    cparams.sj_kvarn_bits_v   = 0;
    cparams.op_offload        = false;
    cparams.moe_cache_size    = SIZE_MAX;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval           = AmpReverseTape::eval_callback;
    cparams.cb_eval_user_data = &tape;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        lctx = llama_init_from_model(model, cparams);
    }
    if (!lctx) {
        llama_model_free(model);
        sum.error_msg = "failed creating llama_context for YAQA";
        return sum;
    }

    // Partition layers into RAM-budgeted slices so full M x M + K x K accumulators NEVER OOM!
    std::vector<int32_t> layers(layer_set.begin(), layer_set.end());
    const uint64_t avail_ram = get_available_host_ram_bytes();
    uint64_t yaqa_ram_budget = 8ULL << 30;
    if (opts.max_acc_ram_gib > 0.0) {
        yaqa_ram_budget = (uint64_t) (opts.max_acc_ram_gib * 1024.0 * 1024.0 * 1024.0);
    } else if (avail_ram > 0) {
        // Scale budget with free host RAM (up to 45%, capped at 192 GiB) instead of hardcoding 12 GiB,
        // preventing 20x auto-slicing on 30B+ dense models when running on high-RAM GPU boxes.
        yaqa_ram_budget = std::clamp<uint64_t>((avail_ram * 45u) / 100u, 2ULL << 30, 192ULL << 30);
    }
    int32_t auto_lpp = fixed_cal_b_fast ? 16 : 8;
    if (yaqa_ram_budget >= (24ULL << 30)) {
        auto_lpp = fixed_cal_b_fast ? 64 : 32;
    }
    const int32_t max_lpp = std::max<int32_t>(1, (opts.layers_per_pass == 8) ? auto_lpp : opts.layers_per_pass);

    std::unordered_map<int32_t, uint64_t> layer_bytes;
    for (const auto & tr : active_tensors) {
        const uint64_t K = (uint64_t) tr.ne[0];
        const uint64_t M = (uint64_t) tr.ne[1];
        const bool is_moe = (tr.is_moe_3d != 0u || tr.ne[2] > 1);
        const uint64_t E = is_moe ? (uint64_t) std::max<int64_t>(1, tr.ne[2]) : 1u;
        const bool use_moe_shared_a = is_moe && !trace_only && amp_moe_use_shared_full_a(tr.name, tr.ne[1], eff_max_yaqa_m);
        const bool diag_a = !use_moe_shared_a && (is_moe || (tr.ne[1] > eff_max_yaqa_m));
        const bool is_unaligned = is_moe && amp_is_unaligned_moe_name(tr.name);
        if (fixed_cal_b_fast || is_unaligned) {
            const uint64_t b_need = full_cal_names.count(tr.name) ? (K * K * 4u) : (K * 4u);
            if (use_moe_shared_a) {
                layer_bytes[tr.layer_idx] += (2u * M * M * 8u + M * M * 4u) + E * (K * 4u + 16u);
            } else if (is_moe) {
                layer_bytes[tr.layer_idx] += E * (M * 8u + K * 4u + 8u);
            } else if (diag_a) {
                layer_bytes[tr.layer_idx] += (M * 8u + b_need);
            } else {
                layer_bytes[tr.layer_idx] += (M * M * 8u + b_need);
            }
        } else {
            const uint64_t a_b = use_moe_shared_a ? (2u * M * M * 8u + M * M * 4u + E * 16u)
                               : (is_moe ? (2u * E * M * 8u + E * 8u)
                                         : (diag_a ? (2u * M * 8u) : (2u * M * M * 8u + M * M * 4u)));
            const uint64_t b_b = 2u * K * K * 8u + K * K * 4u;
            layer_bytes[tr.layer_idx] += (a_b + b_b);
        }
    }

    std::vector<std::vector<int32_t>> layer_slices;
    auto pack_layers = [&](size_t first) {
        std::vector<int32_t> cur;
        uint64_t cur_b = 0;
        for (size_t i = first; i < layers.size(); ++i) {
            const int32_t L = layers[i];
            const uint64_t lb = layer_bytes[L];
            if (!cur.empty() && ((int32_t) cur.size() >= max_lpp || cur_b + lb > yaqa_ram_budget)) {
                layer_slices.push_back(std::move(cur));
                cur.clear();
                cur_b = 0;
            }
            cur.push_back(L);
            cur_b += lb;
        }
        if (!cur.empty()) layer_slices.push_back(std::move(cur));
    };
    if (trace_only) {
        // Trace-only mode stores only O(1) scalars per tensor -> run ALL layers in 1 single pass!
        if (!layers.empty()) layer_slices.push_back(layers);
    } else {
        pack_layers(0);
    }
    printf("[amp-yaqa] Auto-packed %zu layers into %zu memory-safe slices (RAM budget %.2f GiB, avail %.1f GiB, max_lpp=%d, max_yaqa_m=%lld%s)\n",
           layers.size(), layer_slices.size(),
           (double) yaqa_ram_budget / (1024.0 * 1024.0 * 1024.0),
           (double) avail_ram / (1024.0 * 1024.0 * 1024.0),
           (int) max_lpp,
           (long long) eff_max_yaqa_m,
           trace_only ? ", trace-only scalar mode" : "");
    if (!trace_only && layer_slices.size() > 2u) {
        printf("[amp-yaqa] WARNING: %zu slices will multiply full backward pass wall time by %zu x! "
               "Pass --yaqa-max-m 4096, raise --max-acc-ram, or use a higher-RAM host to reduce slices.\n",
               layer_slices.size(), layer_slices.size());
    }
    fflush(stdout);

    // Atomic output writer with optional per-slice resumable checkpointing (.part + .yaqackpt)
    const fs::path out_p(opts.out_path);
    const fs::path ckpt_p = write_yaqa_file
        ? (opts.ckpt_path.empty() ? fs::path(opts.out_path + ".yaqackpt") : fs::path(opts.ckpt_path))
        : fs::path();
    const bool use_ckpt = write_yaqa_file && opts.auto_resume;
    const fs::path tmp_p = write_yaqa_file
        ? (use_ckpt ? fs::path(opts.out_path + ".part") : make_unique_tmp_path(out_p))
        : fs::path();
    const std::string ckpt_cfg_hex = use_ckpt
        ? amp_compute_yaqa_cache_hex(model_sha, cal.meta_toc_sha256(), opts)
        : std::string();

    std::ofstream ofs;
    YaqaFileHdr hdr{};
    uint64_t cursor = sizeof(hdr);
    using OutToc = AmpYaqaCkptTocEntry;
    std::vector<OutToc> out_toc;
    int32_t n_slices = (int32_t) layer_slices.size();
    int32_t start_slice = 0;
    double worst_rel = 0.0;
    std::vector<double> tok_n_eff_all;
    std::vector<double> flip_n_eff_all;
    double flip_gate_mass_sum[4] = { 0.0, 0.0, 0.0, 0.0 }; // <0.90, [0.90,0.99), [0.99,0.999), >=0.999
    bool flip_gate_mass_recorded = false;

    if (use_ckpt && !ckpt_cfg_hex.empty() && fs::exists(ckpt_p) && fs::exists(tmp_p)) {
        AmpYaqaCkptState cst;
        std::string cerr;
        std::error_code ec;
        const uint64_t part_sz = fs::file_size(tmp_p, ec);
        if (!ec && amp_yaqa_ckpt_load(ckpt_p.string(), ckpt_cfg_hex, 0, cst, &cerr) && part_sz >= cst.cursor &&
                cst.n_layers_done > 0 && (size_t) cst.n_layers_done <= layers.size()) {
            if (part_sz > cst.cursor) {
                fs::resize_file(tmp_p, cst.cursor, ec);
            }
            if (!ec) {
                // the slice borders depend on the free RAM at the start: the finished layers are one slice, the others
                // are packed again for the RAM of this run
                layer_slices.clear();
                layer_slices.emplace_back(layers.begin(), layers.begin() + cst.n_layers_done);
                pack_layers((size_t) cst.n_layers_done);
                n_slices                = (int32_t) layer_slices.size();
                start_slice             = 1;
                cursor                  = cst.cursor;
                worst_rel               = cst.worst_rel;
                sum.n_tensors           = cst.n_tensors;
                sum.n_full_a            = cst.n_full_a;
                sum.n_moe_shared_full_a = cst.n_moe_shared_full_a;
                sum.n_diag_a            = cst.n_diag_a;
                sum.n_moe_diag_a        = cst.n_moe_diag_a;
                sum.n_zero_grad         = cst.n_zero_grad;
                sum.n_spike_clamped     = cst.n_spike_clamped;
                sum.max_spike_ratio     = cst.max_spike_ratio;
                sum.n_tok_capped        = cst.n_tok_capped;
                sum.max_top1_share      = cst.max_top1_share;
                tok_n_eff_all           = std::move(cst.tok_n_eff_all);
                out_toc                 = std::move(cst.toc);
                printf("[amp-yaqa] Resuming from checkpoint '%s' at slice %d/%d (%zu tensors, %.2f GiB on disk)\n",
                       ckpt_p.string().c_str(), start_slice + 1, n_slices, out_toc.size(),
                       (double) cursor / (1024.0 * 1024.0 * 1024.0));
                fflush(stdout);
            }
        } else if (!cerr.empty()) {
            fprintf(stderr, "[amp-yaqa] Ignoring checkpoint '%s': %s\n", ckpt_p.string().c_str(), cerr.c_str());
        }
    }

    if (write_yaqa_file) {
        if (start_slice > 0) {
            ofs.open(tmp_p, std::ios::in | std::ios::out | std::ios::binary);
            if (!ofs) {
                llama_free(lctx);
                llama_model_free(model);
                sum.error_msg = "cannot reopen partial .ampyaqa file for resume";
                return sum;
            }
            ofs.seekp((std::streamoff) cursor, std::ios::beg);
        } else {
            ofs.open(tmp_p, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                llama_free(lctx);
                llama_model_free(model);
                sum.error_msg = "cannot open temp .ampyaqa file";
                return sum;
            }
            ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        }
    }

    for (int32_t si = start_slice; si < n_slices; ++si) {
        std::unordered_set<int32_t> slice_layers(layer_slices[(size_t) si].begin(), layer_slices[(size_t) si].end());

        struct TensorKronState {
            std::string           name;
            int32_t               layer            = -1;
            int64_t               M = 0, K = 0, E = 1;
            bool                  a_is_diag            = false;
            bool                  a_is_moe_shared_full = false;
            bool                  is_moe               = false;
            bool                  unaligned_moe_b      = false;
            bool                  single_pass_only     = false;
            bool                  have_mean_w2         = false;
            double                mean_w2              = 0.0;
            std::vector<double>   A_cur; // [M*M], [M], or [E*M]
            std::vector<double>   B_cur; // [K*K]
            std::vector<double>   expert_trace_acc; // [E] per-expert scalar sum ws * ||g_s||^2 (v5 shared full A)
            std::vector<float>    expert_trace_f32; // [E]
            std::vector<float>    expert_freq_f32;  // [E]
            std::vector<double>   expert_kl_gx_acc;        // [E] per-expert KL sum ||g||^2 ||x||^2 (for EB ratio prior)
            std::vector<double>   expert_flip_trace_acc;   // [E] per-expert flip sum scale*||g_flip||^2 ||x||^2
            std::vector<uint64_t> expert_flip_hits;        // [E] per-expert Draw-1 slice hits
            std::vector<float>    expert_margin_trace_f32; // [E] EB ratio-shrunk per-expert margin trace (v6)
            std::vector<float>    A_cur_f32; // Cached FP32 copy refreshed once per pass for GPU GEMM
            std::vector<float>    B_cur_f32;
            std::vector<float>    B_diag_norm_f32; // [K] or [E*K] normalized diag input Hessian from .ampcal (or 1.0 isotropic)
            std::vector<double>   A_acc;
            std::vector<double>   B_acc;
            std::vector<uint64_t> expert_hits;
            std::vector<uint64_t> expert_seq_hits;
            std::vector<double>   expert_w_sum;   // P0-3: sum(w_s) per expert (after winsorization)
            std::vector<double>   expert_w2_sum;  // P0-3: sum(w_s^2) per expert for Kish n_eff
            double                b_raw_mean           = 1.0;
            double                emp_fisher_trace_sum = 0.0;
            double                raw_trace            = 0.0;
            double                emp_flip_trace_sum   = 0.0;
            double                raw_flip_trace       = 0.0;
            uint64_t              flip_hits            = 0;
            double                rel_a = 0.0, rel_b = 0.0;
            double                grad_norm_sq         = 0.0;
            uint64_t              hits                 = 0;
            bool                  a_valid              = true;
            bool                  a_gpu_acc_active     = false;
            bool                  a_gpu_acc_disabled   = false;
            bool                  b_gpu_acc_active     = false;
            bool                  b_gpu_acc_disabled   = false;
            AmpGradSpikeCap       spike_cap; // whole-sequence cap (seq level, ALS passes, or per-token cap off)
            AmpGradSpikeCap       tok_cap;   // per-token winsorizer (token level single pass and pass 0)
            AmpMarginLeverageCap  flip_cap;  // dedicated leverage winsorizer for Draw-1 margin stream (NEVER uses 16x median energy cap)
            std::shared_ptr<const std::vector<float>> Yt_inv; // [K*K] (L^-1)^T of the damped mean-1 input factor
        };
        // Weight mode inv: one inverse factor per .ampcal group (tensors sharing an input share it).
        std::unordered_map<uint32_t, std::shared_ptr<const std::vector<float>>> inv_cache;
        // Sets ts.Yt_inv from a full input factor B [K*K]; falls back to the normalized diagonal of B in
        // ts.B_diag_norm_f32 when the dense factor is unaffordable on this host or fails to factor.
        auto prep_inv_input = [&](TensorKronState & ts, uint32_t gid, const double * B) {
            const int64_t K = ts.K;
            if (gid != UINT32_MAX) {
                auto cit = inv_cache.find(gid);
                if (cit != inv_cache.end()) {
                    ts.Yt_inv = cit->second;
                    return;
                }
            }
            bool can_dense = (K <= 8192);
#ifdef GGML_USE_CUDA
            can_dense = can_dense || !opts.cpu_only;
#endif
            std::vector<float> Y;
            if (can_dense && amp_damped_spd_inv_chol_f64_to_f32(B, K, ccfg.b_damp, Y, nt, !opts.cpu_only)) {
                auto Yt = std::make_shared<std::vector<float>>((size_t) K * (size_t) K);
                for (int64_t i = 0; i < K; ++i) {
                    for (int64_t j = 0; j < K; ++j) {
                        (*Yt)[(size_t) j * (size_t) K + (size_t) i] = Y[(size_t) i * (size_t) K + (size_t) j];
                    }
                }
                ts.Yt_inv = Yt;
                if (gid != UINT32_MAX) inv_cache[gid] = Yt;
                return;
            }
            fprintf(stderr, "[amp-yaqa] WARNING: '%s' (K=%lld): dense damped input inverse %s; using its diagonal\n",
                    ts.name.c_str(), (long long) K, can_dense ? "failed" : "too large for CPU");
            std::vector<double> d((size_t) K);
            for (int64_t c = 0; c < K; ++c) d[(size_t) c] = B[(size_t) c * (size_t) K + (size_t) c];
            normalize_diag_vec_f64_to_f32(d.data(), K, ts.B_diag_norm_f32);
        };
        // Per-token input weights w [T] for X [T, K]. inv: ||L^-1 x||^2 / K (dense) or (1/K) sum x^2 / (b + damp);
        // kfac: 1; frob (legacy): x^T B x (dense) or (1/K) sum b x^2. b_diag == nullptr means b = 1.
        auto tok_weights = [&](const float * Yt, const float * B_full, const float * b_diag,
                               const float * X, int64_t T, int64_t K, std::vector<float> & w) {
            w.assign((size_t) T, 0.0f);
            if (ccfg.weight == AMP_YAQA_WEIGHT_KFAC) {
                std::fill(w.begin(), w.end(), 1.0f);
                return;
            }
            const double inv_k = 1.0 / (double) std::max<int64_t>(1, K);
            const float * Bm = Yt ? Yt : B_full;
            if (Bm) {
                std::vector<float> Z((size_t) T * (size_t) K, 0.0f);
                bool z_ok = false;
#ifdef GGML_USE_CUDA
                if (!opts.cpu_only) {
                    z_ok = amp_yaqa_cuda_gemm_nn(X, T, K, Bm, K, Z.data(), false);
                }
#endif
                if (!z_ok) {
                    matmul_cpu_nn(X, T, K, Bm, K, Z.data(), false, nt);
                }
                for (int64_t t = 0; t < T; ++t) {
                    double wt = 0.0;
                    const float * xt = X + (size_t) t * (size_t) K;
                    const float * zt = Z.data() + (size_t) t * (size_t) K;
                    if (Yt) {
                        for (int64_t c = 0; c < K; ++c) wt += (double) zt[c] * (double) zt[c];
                        wt *= inv_k;
                    } else {
                        for (int64_t c = 0; c < K; ++c) wt += (double) xt[c] * (double) zt[c];
                        wt *= inv_k; // P1-6: match INV & diag fallback 1/K scaling
                    }
                    w[(size_t) t] = (float) std::max(0.0, wt);
                }
                return;
            }
            const bool inv = (ccfg.weight == AMP_YAQA_WEIGHT_INV);
            const double lam = ccfg.b_damp;
            for (int64_t t = 0; t < T; ++t) {
                double wt = 0.0;
                const float * xt = X + (size_t) t * (size_t) K;
                for (int64_t c = 0; c < K; ++c) {
                    const double bv = b_diag ? (double) b_diag[c] : 1.0;
                    if (inv) {
                        wt += (double) xt[c] * (double) xt[c] / (bv + lam);
                    } else {
                        wt += bv * (double) xt[c] * (double) xt[c];
                    }
                }
                w[(size_t) t] = (float) std::max(0.0, wt * inv_k);
            }
        };
        // Pass-0 diagnostics with per-token multipliers m_t = w_t / w_raw_t from the winsorizer (1 when uncapped).
        auto pass0_stats = [&](TensorKronState & ts, const float * G, const float * X, int64_t T, int64_t M, int64_t K,
                               const std::vector<float> * w_raw, const std::vector<float> * w_cap) {
            double g2_sum = 0.0;
            double emp_tr = 0.0;
            const bool accum_tok_trace = (opts.level == AMP_YAQA_TOKEN);
            for (int64_t t = 0; t < T; ++t) {
                const float * gt = G + (size_t) t * (size_t) M;
                const float * xt = X + (size_t) t * (size_t) K;
                double g2t = 0.0;
                for (int64_t r = 0; r < M; ++r) g2t += (double) gt[r] * (double) gt[r];
                if (w_raw && w_cap) {
                    const double wr = (double) (*w_raw)[(size_t) t];
                    if (wr > 0.0) g2t *= (double) (*w_cap)[(size_t) t] / wr;
                }
                g2_sum += g2t;
                if (accum_tok_trace) {
                    double x2t = 0.0;
                    for (int64_t c = 0; c < K; ++c) x2t += (double) xt[c] * (double) xt[c];
                    emp_tr += g2t * x2t;
                }
            }
            ts.grad_norm_sq += g2_sum;
            if (accum_tok_trace) ts.emp_fisher_trace_sum += emp_tr;
        };
        std::unordered_map<std::string, TensorKronState> st_map;
        std::vector<std::string> slice_names;

        for (const auto & tr : active_tensors) {
            if (!slice_layers.count(tr.layer_idx)) continue;
            TensorKronState ts;
            ts.name            = tr.name;
            ts.layer           = tr.layer_idx;
            ts.K               = tr.ne[0];
            ts.M               = tr.ne[1];
            ts.is_moe               = (tr.is_moe_3d != 0u || tr.ne[2] > 1);
            ts.E                    = ts.is_moe ? std::max<int64_t>(1, tr.ne[2]) : 1;
            ts.a_is_moe_shared_full = ts.is_moe && !trace_only && amp_moe_use_shared_full_a(ts.name, ts.M, eff_max_yaqa_m);
            ts.a_is_diag            = trace_only || (!ts.a_is_moe_shared_full && (ts.is_moe || (ts.M > eff_max_yaqa_m)));
            ts.unaligned_moe_b      = ts.is_moe && amp_is_unaligned_moe_name(ts.name);
            ts.expert_hits.assign((size_t) ts.E, 0u);
            ts.expert_seq_hits.assign((size_t) ts.E, 0u);
            ts.expert_w_sum.assign((size_t) ts.E, 0.0);
            ts.expert_w2_sum.assign((size_t) ts.E, 0.0);
            if (ts.a_is_moe_shared_full) ts.expert_trace_acc.assign((size_t) ts.E, 0.0);
            if (eff_flip_aware && ts.is_moe) {
                ts.expert_kl_gx_acc.assign((size_t) ts.E, 0.0);
                ts.expert_flip_trace_acc.assign((size_t) ts.E, 0.0);
                ts.expert_flip_hits.assign((size_t) ts.E, 0u);
            }
            ts.spike_cap.cap_mult = opts.spike_cap_mult;
            ts.tok_cap.cap_mult   = ccfg.tok_cap;
            ts.flip_cap.cap_mult  = (ccfg.tok_cap > 1.0) ? ccfg.tok_cap : 16.0;

            if (trace_only) {
                ts.single_pass_only = true;
                slice_names.push_back(tr.name);
                st_map[tr.name] = std::move(ts);
                continue;
            }

            const uint32_t gid = cal.find_group_for_tensor(tr.name);
            AmpHessGroupData hg;
            std::string herr;
            bool hg_ok = false;
            if (gid != UINT32_MAX) {
                if (!cal.load_hess_group(gid, hg, &herr)) {
                    fprintf(stderr, "[amp-yaqa] ERROR: failed loading Hessian group %u for '%s': %s\n",
                            gid, tr.name.c_str(), herr.c_str());
                    ofs.close();
                    std::error_code ec; fs::remove(tmp_p, ec);
                    llama_free(lctx);
                    llama_model_free(model);
                    sum.error_msg = "failed loading Hessian group for '" + tr.name + "': " + herr;
                    return sum;
                }
                hg_ok = (hg.K == ts.K);
            }
            ts.b_raw_mean = hg_ok ? compute_cal_raw_b_mean(hg) : 1.0;
            ts.single_pass_only = fixed_cal_b_fast || ts.unaligned_moe_b ||
                                  (opts.keep_cal_b && opts.level == AMP_YAQA_TOKEN && ts.is_moe && hg_ok);

            if (ts.single_pass_only) {
                if (ts.is_moe) {
                    if (hg_ok && (opts.keep_cal_b || (fixed_cal_b_fast))) {
                        extract_cal_diag_norm_slices(hg, ts.K, ts.E, true, ts.B_diag_norm_f32);
                    } else {
                        ts.B_diag_norm_f32.assign((size_t) ts.E * (size_t) ts.K, 1.0f);
                    }
                } else {
                    std::vector<double> h_full, h_diag;
                    if (hg_ok && AmpCalReader::reconstruct_slice_hess(hg, -1, h_full, h_diag) &&
                        (int64_t) h_full.size() == ts.K * ts.K) {
                        if (ccfg.weight == AMP_YAQA_WEIGHT_INV) {
                            prep_inv_input(ts, gid, h_full.data());
                        } else if (ccfg.weight == AMP_YAQA_WEIGHT_FROB) {
                            double tr_b = 0.0;
                            for (int64_t c = 0; c < ts.K; ++c) tr_b += std::max(0.0, h_full[(size_t) c * (size_t) ts.K + (size_t) c]);
                            const double mean_b = tr_b / (double) ts.K;
                            const double inv_b  = (mean_b > 1e-30 && std::isfinite(mean_b)) ? (1.0 / mean_b) : 1.0;
                            ts.B_cur_f32.resize(h_full.size());
                            for (size_t i = 0; i < h_full.size(); ++i) ts.B_cur_f32[i] = (float) (h_full[i] * inv_b);
                        }
                    } else if (hg_ok) {
                        extract_cal_diag_norm_slices(hg, ts.K, 1, false, ts.B_diag_norm_f32);
                    } else {
                        ts.B_diag_norm_f32.assign((size_t) ts.K, 1.0f);
                    }
                }
            } else {
                // Seed B_cur from .ampcal's Pass-1 Hessian (or calibrated diagonal, else identity fallback)
                std::vector<double> h_full, h_diag;
                if (hg_ok && !ts.is_moe && AmpCalReader::reconstruct_slice_hess(hg, -1, h_full, h_diag)) {
                    if ((int64_t) h_full.size() == ts.K * ts.K) {
                        ts.B_cur = std::move(h_full);
                    } else if ((int64_t) h_diag.size() == ts.K) {
                        ts.B_cur.assign((size_t) ts.K * (size_t) ts.K, 0.0);
                        for (int64_t c = 0; c < ts.K; ++c) {
                            const double dv = std::isfinite(h_diag[(size_t) c]) ? std::max(0.0, h_diag[(size_t) c]) : 0.0;
                            ts.B_cur[(size_t) c * (size_t) ts.K + (size_t) c] = dv;
                        }
                    }
                } else if (hg_ok && ts.is_moe && !ts.unaligned_moe_b) {
                    // P1-7: seed shared MoE B_cur from pooled (-1), never expert 0 (avoids cold/outlier tilt)
                    if (AmpCalReader::reconstruct_slice_hess(hg, -1, h_full, h_diag)) {
                        if ((int64_t) h_full.size() == ts.K * ts.K) {
                            ts.B_cur = std::move(h_full);
                        } else if ((int64_t) h_diag.size() == ts.K) {
                            ts.B_cur.assign((size_t) ts.K * (size_t) ts.K, 0.0);
                            for (int64_t c = 0; c < ts.K; ++c) {
                                const double dv = std::isfinite(h_diag[(size_t) c]) ? std::max(0.0, h_diag[(size_t) c]) : 0.0;
                                ts.B_cur[(size_t) c * (size_t) ts.K + (size_t) c] = dv;
                            }
                        }
                    }
                }
                if ((int64_t) ts.B_cur.size() != ts.K * ts.K) {
                    ts.B_cur.assign((size_t) ts.K * (size_t) ts.K, 0.0);
                    for (int64_t c = 0; c < ts.K; ++c) ts.B_cur[(size_t) c * (size_t) ts.K + (size_t) c] = 1.0;
                }
                if (ccfg.weight == AMP_YAQA_WEIGHT_INV && opts.level == AMP_YAQA_TOKEN) {
                    // Pass-0 token weights use the inverse of the seed input factor (diagonal for MoE).
                    bool b_is_diag = true;
                    for (int64_t i = 0; i < ts.K && b_is_diag; ++i) {
                        for (int64_t j = 0; j < ts.K; ++j) {
                            if (i != j && ts.B_cur[(size_t) i * (size_t) ts.K + (size_t) j] != 0.0) { b_is_diag = false; break; }
                        }
                    }
                    if (ts.is_moe || b_is_diag) {
                        std::vector<double> d((size_t) ts.K);
                        for (int64_t c = 0; c < ts.K; ++c) d[(size_t) c] = ts.B_cur[(size_t) c * (size_t) ts.K + (size_t) c];
                        normalize_diag_vec_f64_to_f32(d.data(), ts.K, ts.B_diag_norm_f32);
                    } else {
                        prep_inv_input(ts, UINT32_MAX, ts.B_cur.data());
                    }
                }

                // Seed A_cur = Identity (iteration 0 will measure exact pass-0 output Fisher, then passes 1..iters refine coupled A x B!)
                if (ts.a_is_moe_shared_full) {
                    ts.A_cur.assign((size_t) ts.M * (size_t) ts.M, 0.0);
                    for (int64_t r = 0; r < ts.M; ++r) ts.A_cur[(size_t) r * (size_t) ts.M + (size_t) r] = 1.0;
                } else if (ts.is_moe) {
                    ts.A_cur.assign((size_t) ts.E * (size_t) ts.M, 1.0);
                } else if (ts.a_is_diag) {
                    ts.A_cur.assign((size_t) ts.M, 1.0);
                } else {
                    ts.A_cur.assign((size_t) ts.M * (size_t) ts.M, 0.0);
                    for (int64_t r = 0; r < ts.M; ++r) ts.A_cur[(size_t) r * (size_t) ts.M + (size_t) r] = 1.0;
                }
            }
            slice_names.push_back(tr.name);
            st_map[tr.name] = std::move(ts);
        }
        std::unordered_set<std::string> slice_name_set(slice_names.begin(), slice_names.end());
        tape.set_target_weights(slice_name_set);

        bool slice_has_coupled = false;
        for (const auto & nm : slice_names) {
            if (!st_map[nm].single_pass_only) { slice_has_coupled = true; break; }
        }
        const int32_t total_passes = (!slice_has_coupled) ? 1 : (1 + std::max<int32_t>(1, opts.iters));
        std::vector<llama_token> seq_toks((size_t) seq_len);
        for (int32_t pass = 0; pass < total_passes; ++pass) {
            const auto pass_t0 = std::chrono::steady_clock::now();
            double last_beat_s = 0.0;
            for (auto & kv : st_map) {
                auto & ts = kv.second;
                if (ts.single_pass_only && pass > 0) continue;
                ts.hits = 0;
                ts.expert_hits.assign((size_t) ts.E, 0u);
                ts.expert_seq_hits.assign((size_t) ts.E, 0u);
                ts.expert_w_sum.assign((size_t) ts.E, 0.0);
                ts.expert_w2_sum.assign((size_t) ts.E, 0.0);
                if (pass == 0) {
                    ts.grad_norm_sq = 0.0;
                    ts.emp_fisher_trace_sum = 0.0;
                    ts.raw_trace = 0.0;
                }
                if (trace_only) continue;
                if (ts.a_is_moe_shared_full) {
                    ts.A_acc.assign((size_t) ts.M * (size_t) ts.M, 0.0);
                    ts.expert_trace_acc.assign((size_t) ts.E, 0.0);
                } else if (ts.is_moe) {
                    ts.A_acc.assign((size_t) ts.E * (size_t) ts.M, 0.0);
                } else if (ts.a_is_diag) {
                    ts.A_acc.assign((size_t) ts.M, 0.0);
                } else {
                    ts.A_acc.assign((size_t) ts.M * (size_t) ts.M, 0.0);
                    if (!ts.single_pass_only && pass > 0 && !opts.cpu_only) {
                        ts.A_cur_f32.resize(ts.A_cur.size());
                        for (size_t i = 0; i < ts.A_cur.size(); ++i) ts.A_cur_f32[i] = (float) ts.A_cur[i];
                    }
                }
                if (!ts.single_pass_only) {
                    ts.B_acc.assign((size_t) ts.K * (size_t) ts.K, 0.0);
                    if (pass > 0 && !opts.cpu_only) {
                        ts.B_cur_f32.resize(ts.B_cur.size());
                        for (size_t i = 0; i < ts.B_cur.size(); ++i) ts.B_cur_f32[i] = (float) ts.B_cur[i];
                    }
                }
            }

            // Opt-out kill switch for GPU-resident FP64 Pass-2 outer-product accumulators (default ON).
            const bool use_gpu_acc = []() {
                const char * v = std::getenv("AMP_YAQA_GPU_ACC");
                return !(v && (v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F'));
            }();
            uint64_t pass_gpu_acc_calls = 0;
            uint64_t pass_syrk_fb_calls = 0;
            std::string gpu_acc_fatal_err;
#ifdef GGML_USE_CUDA
            if (!opts.cpu_only) amp_yaqa_cuda_acc_clear();
#endif
            auto accum_outer_f64 = [&](TensorKronState & ts, bool is_a,
                                       const float * X_in, const float * w_in, bool unit_w,
                                       int64_t T_in, int64_t D_in, bool allow_gpu_syrk) -> bool {
                std::vector<double> & acc = is_a ? ts.A_acc : ts.B_acc;
                const float * w_ptr = unit_w ? nullptr : w_in;
#ifdef GGML_USE_CUDA
                if (!opts.cpu_only && allow_gpu_syrk) {
                    bool & gpu_active   = is_a ? ts.a_gpu_acc_active : ts.b_gpu_acc_active;
                    bool & gpu_disabled = is_a ? ts.a_gpu_acc_disabled : ts.b_gpu_acc_disabled;
                    const void * key = static_cast<const void *>(&acc);
                    if (use_gpu_acc && !gpu_disabled) {
                        if (amp_yaqa_cuda_acc_weighted_outer_f64(key, X_in, w_ptr, T_in, D_in)) {
                            gpu_active = true;
                            ++pass_gpu_acc_calls;
                            return true;
                        }
                        if (amp_yaqa_cuda_acc_has(key)) {
                            if (!amp_yaqa_cuda_acc_finalize_f64(key, acc.data(), D_in, /*add_to_host=*/true)) {
                                gpu_acc_fatal_err = "failed flushing partial GPU FP64 accumulator on '" + ts.name + "'";
                                return false;
                            }
                            gpu_active = false;
                        }
                        gpu_disabled = true;
                    }
                    if (amp_yaqa_cuda_weighted_syrk_f64(X_in, w_ptr, T_in, D_in, acc.data())) {
                        ++pass_syrk_fb_calls;
                        return true;
                    }
                    static std::atomic<bool> warned_syrk_fb{ false };
                    if (!warned_syrk_fb.exchange(true)) {
                        fprintf(stderr, "[amp-yaqa] WARNING: CUDA weighted SYRK/acc failed on '%s' (T=%lld, D=%lld); falling back to multi-threaded CPU SYRK\n",
                                ts.name.c_str(), (long long) T_in, (long long) D_in);
                    }
                }
#else
                (void) use_gpu_acc; (void) allow_gpu_syrk; (void) is_a; (void) unit_w;
#endif
                weighted_syrk_f64_cpu(X_in, w_in, T_in, D_in, acc.data(), nt);
                return true;
            };

            const int32_t pass_draws = (eff_flip_aware && pass > 0) ? n_kl_draws : yaqa_draws;
            const bool record_gate_mass_this_pass = eff_flip_aware && pass == 0 && !flip_gate_mass_recorded;
            std::vector<double> seq_gate_2a((size_t) seq_len, 0.0);
            std::vector<float>  seq_p1((size_t) seq_len, 0.0f);
            std::vector<double> seq_future_max_2a((size_t) seq_len, 0.0);
            bool                seq_future_ready = false;
            int32_t             cur_draw_idx     = 0;
            std::vector<int32_t> cur_moe_tok_ids;

            auto ensure_seq_future_max = [&]() {
                if (seq_future_ready) return;
                double running_max = 0.0;
                for (int32_t t = seq_len - 1; t >= 0; --t) {
                    seq_future_max_2a[(size_t) t] = running_max;
                    if (seq_gate_2a[(size_t) t] > running_max) running_max = seq_gate_2a[(size_t) t];
                }
                seq_future_ready = true;
            };

            for (int64_t sq = 0; sq < n_seqs; ++sq) {
                const DepthWin * dwin = depth_wins.empty() ? nullptr : &depth_wins[(size_t) sq];
                const size_t avail_n = all_toks.size();
                const size_t base_off = dwin ? 0 : (opts.tmask ? tm_wins[(size_t) sq % tm_wins.size()] : (size_t) sq * (size_t) seq_len);
                if (dwin) {
                    const auto & ddoc = depth_docs[dwin->doc];
                    std::copy(ddoc.begin() + dwin->start, ddoc.begin() + dwin->start + seq_len, seq_toks.begin());
                } else {
                    for (int32_t k = 0; k < seq_len; ++k) {
                        seq_toks[(size_t) k] = all_toks[(base_off + (size_t) k) % avail_n];
                    }
                }

                // One output-gradient draw: Rademacher sqrt-Fisher score (default) or a sampled categorical label.
                auto sample_score = [&](const float * logits, int32_t n_vocab, uint64_t rng_seed, float * gz_out) -> double {
                    const bool sparse = (opts.target == AMP_YAQA_TARGET_EAR50 || opts.target == AMP_YAQA_TARGET_SAMPLER20);
                    if (ccfg.score == AMP_YAQA_SCORE_RAD) {
                        return sparse
                            ? amp_yaqa_sample_rademacher_grad_sparse(
                                  logits, n_vocab, opts.target,
                                  opts.sampler_top_k, opts.sampler_temp, opts.sampler_top_p, opts.sampler_min_p,
                                  1, rng_seed, gz_out)
                            : amp_yaqa_sample_rademacher_grad_full(logits, n_vocab, 1, rng_seed, gz_out);
                    }
                    return sparse
                        ? amp_yaqa_sample_fisher_grad_sparse(
                              logits, n_vocab, opts.target,
                              opts.sampler_top_k, opts.sampler_temp, opts.sampler_top_p, opts.sampler_min_p,
                              1, rng_seed, gz_out)
                        : amp_yaqa_sample_fisher_grad_full(logits, n_vocab, 1, rng_seed, gz_out);
                };
                // Deterministic per-(seq, tok, draw_idx) RNG: 100% thread-safe under parallel_logit_grad=true!
                AmpMultiLogitGradFn grad_fn = [&](int32_t t, int32_t draw_idx, const float * logits, int32_t n_vocab, float * gz_out) -> double {
                    const uint64_t rng_seed = opts.seed ^
                                              ((uint64_t) (sq + 1) * 0x9E3779B97F4A7C15ULL) ^
                                              ((uint64_t) (t + 1) * 0xBF58476D1CE4E5B9ULL) ^
                                              ((uint64_t) (draw_idx + 1) * 0x94D049BB133111EBULL);
                    const bool is_flip_draw = eff_flip_aware && (draw_idx == flip_draw_idx);
                    if (opts.tmask) {
                        const uint8_t is_tgt = dwin ? depth_docs_lmask[dwin->doc][(size_t) dwin->start + (size_t) t]
                                                    : tm_lmask[(base_off + (size_t) t) % avail_n];
                        if (!is_tgt) {
                            std::fill(gz_out, gz_out + n_vocab, 0.0f);
                            if (is_flip_draw && t >= 0 && t < seq_len) {
                                seq_gate_2a[(size_t) t] = 0.0;
                                seq_p1[(size_t) t]      = 0.0f;
                            }
                            return 0.0;
                        }
                        if (is_flip_draw) {
                            double gsum = 0.0;
                            float p1_v = 0.0f;
                            const double lt = amp_yaqa_sample_margin_grad(logits, n_vocab, eff_margin_gate, rng_seed, gz_out, &gsum, &p1_v);
                            if (lt >= 0.0) {
                                for (int32_t v = 0; v < n_vocab; ++v) gz_out[v] *= tm_gscale;
                                if (t >= 0 && t < seq_len) {
                                    seq_gate_2a[(size_t) t] = 2.0 * gsum * (double) tm_gscale * (double) tm_gscale;
                                    seq_p1[(size_t) t]      = p1_v;
                                }
                            }
                            return lt;
                        }
                        const double lt = sample_score(logits, n_vocab, rng_seed, gz_out);
                        if (lt >= 0.0) {
                            for (int32_t v = 0; v < n_vocab; ++v) gz_out[v] *= tm_gscale;
                        }
                        return lt;
                    }
                    if (is_flip_draw) {
                        double gsum = 0.0;
                        float p1_v = 0.0f;
                        const double lt = amp_yaqa_sample_margin_grad(logits, n_vocab, eff_margin_gate, rng_seed, gz_out, &gsum, &p1_v);
                        if (lt >= 0.0 && t >= 0 && t < seq_len) {
                            seq_gate_2a[(size_t) t] = 2.0 * gsum;
                            seq_p1[(size_t) t]      = p1_v;
                        }
                        return lt;
                    }
                    return sample_score(logits, n_vocab, rng_seed, gz_out);
                };

                AmpBackwardHooks hooks;
                if (eff_flip_aware) {
                    hooks.on_draw_begin = [&](int32_t draw_idx) {
                        cur_draw_idx     = draw_idx;
                        seq_future_ready = false;
                        cur_moe_tok_ids.clear();
                    };
                    hooks.on_moe_slot_tokens = [&](const int32_t * tok_ids, int64_t ns) {
                        cur_moe_tok_ids.assign(tok_ids, tok_ids + ns);
                    };
                }
                hooks.on_linear = [&](const std::string & wname, const ggml_tensor * w_tensor,
                                      const float * X, const float *, const float * G_raw,
                                      int64_t T, int64_t M, int64_t K) {
                    auto it = st_map.find(wname);
                    if (it == st_map.end()) return;
                    auto & ts = it->second;
                    if (ts.is_moe || ts.M != M || ts.K != K || !X || !G_raw) return;
                    if (ts.single_pass_only && pass > 0) return;
                    if (eff_flip_aware && !ts.have_mean_w2 && w_tensor) {
                        ts.mean_w2 = compute_tensor_mean_w2(w_tensor);
                        ts.have_mean_w2 = true;
                    }
                    if (eff_flip_aware && cur_draw_idx == flip_draw_idx) {
                        if (pass != 0) return;
                        ts.flip_hits += 1u;
                        ensure_seq_future_max();
                        const double * two_a_ptr = (T == seq_len) ? seq_gate_2a.data() : nullptr;
                        const double * fb_ptr    = (T == seq_len) ? seq_future_max_2a.data() : nullptr;
                        std::vector<float> scale_t((size_t) T, 1.0f);
                        (void) amp_yaqa_winsorize_margin_leverage(ts.flip_cap, G_raw, T, M, two_a_ptr, fb_ptr, scale_t.data());
                        double emp_flip = 0.0;
                        for (int64_t t = 0; t < T; ++t) {
                            const double sc = (double) scale_t[(size_t) t];
                            if (!(sc > 0.0)) continue;
                            const float * gt = G_raw + (size_t) t * (size_t) M;
                            const float * xt = X + (size_t) t * (size_t) K;
                            double g2t = 0.0, x2t = 0.0;
                            for (int64_t r = 0; r < M; ++r) g2t += (double) gt[r] * (double) gt[r];
                            for (int64_t c = 0; c < K; ++c) x2t += (double) xt[c] * (double) xt[c];
                            emp_flip += sc * g2t * x2t;
                        }
                        ts.emp_flip_trace_sum += emp_flip;
                        return;
                    }
                    ts.hits += 1u;
                    if (trace_only) {
                        if (!ts.have_mean_w2 && w_tensor) {
                            ts.mean_w2 = compute_tensor_mean_w2(w_tensor);
                            ts.have_mean_w2 = true;
                        }
                        if (pass == 0) {
                            double g2_sum = 0.0;
                            double emp_tr = 0.0;
                            for (int64_t t = 0; t < T; ++t) {
                                const float * gt = G_raw + (size_t) t * (size_t) M;
                                const float * xt = X + (size_t) t * (size_t) K;
                                double g2t = 0.0;
                                for (int64_t r = 0; r < M; ++r) g2t += (double) gt[r] * (double) gt[r];
                                g2_sum += g2t;
                                double x2t = 0.0;
                                for (int64_t c = 0; c < K; ++c) x2t += (double) xt[c] * (double) xt[c];
                                emp_tr += g2t * x2t;
                            }
                            ts.grad_norm_sq += g2_sum;
                            ts.emp_fisher_trace_sum += emp_tr;
                        }
                        return;
                    }
                    // Token level single pass and pass 0 weight each token and winsorize w_t ||g_t||^2 per token;
                    // seq level, ALS passes and a disabled per-token cap keep the whole-sequence cap.
                    const bool tok_path    = (opts.level == AMP_YAQA_TOKEN) && (ts.single_pass_only || pass == 0);
                    const bool use_tok_cap = tok_path && ts.tok_cap.cap_mult > 1.0;
                    std::vector<float> G_cap_buf;
                    const float * G = use_tok_cap ? G_raw : amp_apply_grad_spike_cap(ts.spike_cap, G_raw, T, M, G_cap_buf);

                    if (tok_path) {
                        // Coupled pass 0 measures the unweighted output Fisher unless weight mode inv is on.
                        const bool weighted = ts.single_pass_only || ccfg.weight == AMP_YAQA_WEIGHT_INV;
                        std::vector<float> w_raw;
                        if (weighted) {
                            const float * bd = ((int64_t) ts.B_diag_norm_f32.size() == K) ? ts.B_diag_norm_f32.data() : nullptr;
                            tok_weights(ts.Yt_inv ? ts.Yt_inv->data() : nullptr,
                                        ts.B_cur_f32.empty() || !ts.single_pass_only ? nullptr : ts.B_cur_f32.data(),
                                        bd, X, T, K, w_raw);
                        } else {
                            w_raw.assign((size_t) T, 1.0f);
                        }
                        std::vector<float> w_f32 = w_raw;
                        // Cap off (<= 1) leaves w unchanged and only records the n_eff / top1 diagnostics.
                        (void) amp_yaqa_winsorize_tok_weights(ts.tok_cap, G, T, M, w_f32.data());
                        if (pass == 0) pass0_stats(ts, G, X, T, M, K, &w_raw, &w_f32);

                        if (ts.a_is_diag) {
                            for (int64_t t = 0; t < T; ++t) {
                                const double wt = (double) w_f32[(size_t) t];
                                if (!(wt > 0.0)) continue;
                                const float * gt = G + (size_t) t * (size_t) M;
                                for (int64_t r = 0; r < M; ++r) {
                                    ts.A_acc[(size_t) r] += wt * (double) gt[r] * (double) gt[r];
                                }
                            }
                            return;
                        }

                        {
                            const bool unit_w = !weighted && !use_tok_cap;
                            (void) accum_outer_f64(ts, /*is_a=*/true, G, w_f32.data(), unit_w, T, M, true);
                        }
                        return;
                    }

                    if (pass == 0) {
                        // Seq level pass 0 (token level returned above).
                        pass0_stats(ts, G, X, T, M, K, nullptr, nullptr);
                        if (ts.a_is_diag) {
                            (void) amp_kron_accumulate_diag_cpu(
                                G, T, M, X, K, nullptr, nullptr, nullptr, false,
                                AMP_YAQA_SEQ, ts.A_acc.data(), nullptr, &ts.emp_fisher_trace_sum, nt);
                        } else {
                            (void) amp_kron_seq_pass0_full_cpu(
                                G, T, M, X, K, ts.A_acc.data(), &ts.emp_fisher_trace_sum);
                        }
                        return;
                    }

                    // Coupled Kronecker ALS pass (pass >= 1)
                    if (ts.a_is_diag) {
                        if (opts.level == AMP_YAQA_SEQ) {
                            (void) amp_kron_accumulate_diag_cpu(
                                G, T, M, X, K, ts.A_cur.data(), ts.B_cur.data(), nullptr, false,
                                AMP_YAQA_SEQ, ts.A_acc.data(), ts.B_acc.data(), nullptr, nt);
                            return;
                        }
                        // Diagonal-A token coupled update: w_t = x_t^T B x_t (GPU GEMM!), v_t = sum_r A_r g_{t,r}^2
                        std::vector<float> w_f32((size_t) T, 0.0f);
                        bool xb_ok = false;
#ifdef GGML_USE_CUDA
                        if (!opts.cpu_only && !ts.B_cur_f32.empty()) {
                            std::vector<float> XB((size_t) T * (size_t) K);
                            if (amp_yaqa_cuda_gemm_nn(X, T, K, ts.B_cur_f32.data(), K, XB.data(), false)) {
                                for (int64_t t = 0; t < T; ++t) {
                                    double wt = 0.0;
                                    const float * xt  = X + (size_t) t * (size_t) K;
                                    const float * xbt = XB.data() + (size_t) t * (size_t) K;
                                    for (int64_t c = 0; c < K; ++c) wt += (double) xt[c] * (double) xbt[c];
                                    w_f32[(size_t) t] = (float) std::max(0.0, wt);
                                }
                                xb_ok = true;
                            }
                        }
#endif
                        if (!xb_ok) {
                            parallel_for_range(nt, T, 4LL, [&](int64_t t0, int64_t t1) {
                                for (int64_t t = t0; t < t1; ++t) {
                                    const float * xt = X + (size_t) t * (size_t) K;
                                    double wt = 0.0;
                                    for (int64_t i = 0; i < K; ++i) {
                                        const double xi = (double) xt[i];
                                        if (xi == 0.0) continue;
                                        const double * bi = ts.B_cur.data() + (size_t) i * (size_t) K;
                                        double s = 0.0;
                                        for (int64_t j = 0; j < K; ++j) s += bi[j] * (double) xt[j];
                                        wt += xi * s;
                                    }
                                    w_f32[(size_t) t] = (float) std::max(0.0, wt);
                                }
                            });
                        }
                        std::vector<float> v_f32((size_t) T, 0.0f);
                        for (int64_t t = 0; t < T; ++t) {
                            const float * gt = G + (size_t) t * (size_t) M;
                            const double wt = (double) w_f32[(size_t) t];
                            double vt = 0.0;
                            for (int64_t r = 0; r < M; ++r) {
                                const double g2 = (double) gt[r] * (double) gt[r];
                                ts.A_acc[(size_t) r] += wt * g2;
                                vt += ts.A_cur[(size_t) r] * g2;
                            }
                            v_f32[(size_t) t] = (float) std::max(0.0, vt);
                        }
                        (void) accum_outer_f64(ts, /*is_a=*/false, X, v_f32.data(), false, T, K, true);
                    } else if (opts.level == AMP_YAQA_TOKEN && !opts.cpu_only) {
#ifdef GGML_USE_CUDA
                        // Fast GPU token-level coupled Kronecker accumulation using pass-cached FP32 A/B:
                        std::vector<float> XB((size_t) T * (size_t) K), GA((size_t) T * (size_t) M);
                        const bool ok1 = !ts.B_cur_f32.empty() && amp_yaqa_cuda_gemm_nn(X, T, K, ts.B_cur_f32.data(), K, XB.data(), false);
                        const bool ok2 = !ts.A_cur_f32.empty() && amp_yaqa_cuda_gemm_nn(G, T, M, ts.A_cur_f32.data(), M, GA.data(), false);
                        if (ok1 && ok2) {
                            std::vector<float> w_f32((size_t) T), v_f32((size_t) T);
                            for (int64_t t = 0; t < T; ++t) {
                                double wt = 0.0, vt = 0.0;
                                for (int64_t c = 0; c < K; ++c) wt += (double) X[t * K + c] * (double) XB[t * K + c];
                                for (int64_t c = 0; c < M; ++c) vt += (double) G[t * M + c] * (double) GA[t * M + c];
                                w_f32[(size_t) t] = (float) std::max(0.0, wt);
                                v_f32[(size_t) t] = (float) std::max(0.0, vt);
                            }
                            (void) accum_outer_f64(ts, /*is_a=*/true,  G, w_f32.data(), false, T, M, true);
                            (void) accum_outer_f64(ts, /*is_a=*/false, X, v_f32.data(), false, T, K, true);
                            return;
                        }
#endif
                        (void) amp_kron_accumulate_cpu(G, T, M, X, K, ts.A_cur.data(), ts.B_cur.data(),
                                                       opts.level, ts.A_acc.data(), ts.B_acc.data());
                    } else {
                        (void) amp_kron_accumulate_cpu(G, T, M, X, K, ts.A_cur.data(), ts.B_cur.data(),
                                                       opts.level, ts.A_acc.data(), ts.B_acc.data());
                    }
                };

                hooks.on_moe_linear = [&](const std::string & wname, const ggml_tensor * w_tensor,
                                          int32_t expert_idx, const float * X_ex, const float *,
                                          const float * G_ex_raw, int64_t ns, int64_t M, int64_t K) {
                    auto it = st_map.find(wname);
                    if (it == st_map.end()) return;
                    auto & ts = it->second;
                    if (!ts.is_moe || ts.M != M || ts.K != K || expert_idx < 0 || expert_idx >= ts.E || ns <= 0 || !X_ex || !G_ex_raw) return;
                    if (ts.single_pass_only && pass > 0) return;
                    if (eff_flip_aware && !ts.have_mean_w2 && w_tensor) {
                        ts.mean_w2 = compute_tensor_mean_w2(w_tensor);
                        ts.have_mean_w2 = true;
                    }
                    if (eff_flip_aware && cur_draw_idx == flip_draw_idx) {
                        if (pass != 0) return;
                        ts.flip_hits += (uint64_t) ns;
                        ts.expert_flip_hits[(size_t) expert_idx] += (uint64_t) ns;
                        ensure_seq_future_max();
                        std::vector<double> slice_2a((size_t) ns, 0.0);
                        std::vector<double> slice_fb((size_t) ns, 0.0);
                        const bool have_tok_ids = ((int64_t) cur_moe_tok_ids.size() == ns);
                        if (have_tok_ids) {
                            for (int64_t s = 0; s < ns; ++s) {
                                const int32_t tid = cur_moe_tok_ids[(size_t) s];
                                if (tid >= 0 && tid < seq_len) {
                                    slice_2a[(size_t) s] = seq_gate_2a[(size_t) tid];
                                    slice_fb[(size_t) s] = seq_future_max_2a[(size_t) tid];
                                }
                            }
                        }
                        std::vector<float> scale_s((size_t) ns, 1.0f);
                        (void) amp_yaqa_winsorize_margin_leverage(
                            ts.flip_cap, G_ex_raw, ns, M,
                            have_tok_ids ? slice_2a.data() : nullptr,
                            have_tok_ids ? slice_fb.data() : nullptr,
                            scale_s.data());
                        double emp_flip_e = 0.0;
                        for (int64_t s = 0; s < ns; ++s) {
                            const double sc = (double) scale_s[(size_t) s];
                            if (!(sc > 0.0)) continue;
                            const float * gs = G_ex_raw + (size_t) s * (size_t) M;
                            const float * xs = X_ex + (size_t) s * (size_t) K;
                            double g2s = 0.0, x2s = 0.0;
                            for (int64_t r = 0; r < M; ++r) g2s += (double) gs[r] * (double) gs[r];
                            for (int64_t c = 0; c < K; ++c) x2s += (double) xs[c] * (double) xs[c];
                            emp_flip_e += sc * g2s * x2s;
                        }
                        ts.emp_flip_trace_sum += emp_flip_e;
                        ts.expert_flip_trace_acc[(size_t) expert_idx] += emp_flip_e;
                        return;
                    }
                    ts.hits += (uint64_t) ns;
                    ts.expert_hits[(size_t) expert_idx] += (uint64_t) ns;
                    ts.expert_seq_hits[(size_t) expert_idx] += 1u;
                    if (trace_only) {
                        if (!ts.have_mean_w2 && w_tensor) {
                            ts.mean_w2 = compute_tensor_mean_w2(w_tensor);
                            ts.have_mean_w2 = true;
                        }
                        if (pass == 0) {
                            double g2_sum = 0.0;
                            double emp_tr = 0.0;
                            for (int64_t s = 0; s < ns; ++s) {
                                const float * gs = G_ex_raw + (size_t) s * (size_t) M;
                                const float * xs = X_ex + (size_t) s * (size_t) K;
                                double g2s = 0.0;
                                for (int64_t r = 0; r < M; ++r) g2s += (double) gs[r] * (double) gs[r];
                                g2_sum += g2s;
                                double x2s = 0.0;
                                for (int64_t c = 0; c < K; ++c) x2s += (double) xs[c] * (double) xs[c];
                                emp_tr += g2s * x2s;
                            }
                            ts.grad_norm_sq += g2_sum;
                            ts.emp_fisher_trace_sum += emp_tr;
                            if (eff_flip_aware) ts.expert_kl_gx_acc[(size_t) expert_idx] += emp_tr;
                        }
                        return;
                    }
                    const bool tok_path    = (opts.level == AMP_YAQA_TOKEN) && (ts.single_pass_only || pass == 0);
                    const bool use_tok_cap = tok_path && ts.tok_cap.cap_mult > 1.0;
                    std::vector<float> G_ex_cap_buf;
                    const float * G_ex = use_tok_cap ? G_ex_raw : amp_apply_grad_spike_cap(ts.spike_cap, G_ex_raw, ns, M, G_ex_cap_buf);

                    double * a_row = ts.a_is_moe_shared_full ? nullptr : (ts.A_acc.data() + (size_t) expert_idx * (size_t) M);
                    if (tok_path) {
                        const bool weighted = ts.single_pass_only || ccfg.weight == AMP_YAQA_WEIGHT_INV;
                        std::vector<float> w_raw;
                        if (weighted) {
                            const float * b_diag = nullptr;
                            if ((int64_t) ts.B_diag_norm_f32.size() >= (expert_idx + 1) * K) {
                                b_diag = ts.B_diag_norm_f32.data() + (size_t) expert_idx * (size_t) K;
                            } else if ((int64_t) ts.B_diag_norm_f32.size() == K) {
                                b_diag = ts.B_diag_norm_f32.data();
                            }
                            tok_weights(nullptr, nullptr, b_diag, X_ex, ns, K, w_raw);
                        } else {
                            w_raw.assign((size_t) ns, 1.0f);
                        }
                        std::vector<float> w_f32 = w_raw;
                        // Cap off (<= 1) leaves w unchanged and only records the n_eff / top1 diagnostics.
                        (void) amp_yaqa_winsorize_tok_weights(ts.tok_cap, G_ex, ns, M, w_f32.data());
                        if (pass == 0) {
                            const double prev_tr = ts.emp_fisher_trace_sum;
                            pass0_stats(ts, G_ex, X_ex, ns, M, K, &w_raw, &w_f32);
                            if (eff_flip_aware) {
                                ts.expert_kl_gx_acc[(size_t) expert_idx] += std::max(0.0, ts.emp_fisher_trace_sum - prev_tr);
                            }
                        }
                        if (ts.a_is_moe_shared_full) {
                            double t_acc = 0.0;
                            for (int64_t s = 0; s < ns; ++s) {
                                const double ws = (double) w_f32[(size_t) s];
                                if (!(ws > 0.0)) continue;
                                const float * gs = G_ex + (size_t) s * (size_t) M;
                                double g2 = 0.0;
                                for (int64_t r = 0; r < M; ++r) g2 += (double) gs[r] * (double) gs[r];
                                t_acc += ws * g2;
                            }
                            ts.expert_trace_acc[(size_t) expert_idx] += t_acc;
                            const bool unit_w = !weighted && !use_tok_cap;
                            (void) accum_outer_f64(ts, /*is_a=*/true, G_ex, w_f32.data(), unit_w, ns, M, ns >= 16);
                            return;
                        }
                        for (int64_t s = 0; s < ns; ++s) {
                            const double ws = (double) w_f32[(size_t) s];
                            if (!(ws > 0.0)) continue;
                            ts.expert_w_sum[(size_t) expert_idx]  += ws;
                            ts.expert_w2_sum[(size_t) expert_idx] += ws * ws;
                            const float * gs = G_ex + (size_t) s * (size_t) M;
                            for (int64_t r = 0; r < M; ++r) {
                                a_row[(size_t) r] += ws * (double) gs[r] * (double) gs[r];
                            }
                        }
                        return;
                    }

                    // Seq level (any pass 0 or single pass) keeps the legacy accumulation.
                    if (pass == 0) {
                        pass0_stats(ts, G_ex, X_ex, ns, M, K, nullptr, nullptr);
                        if (eff_flip_aware) {
                            double gx_s = 0.0;
                            for (int64_t s = 0; s < ns; ++s) {
                                const float * gs = G_ex + (size_t) s * (size_t) M;
                                const float * xs = X_ex + (size_t) s * (size_t) K;
                                double g2s = 0.0, x2s = 0.0;
                                for (int64_t r = 0; r < M; ++r) g2s += (double) gs[r] * (double) gs[r];
                                for (int64_t c = 0; c < K; ++c) x2s += (double) xs[c] * (double) xs[c];
                                gx_s += g2s * x2s;
                            }
                            ts.expert_kl_gx_acc[(size_t) expert_idx] += gx_s;
                        }
                    }
                    if (ts.a_is_moe_shared_full) {
                        double t_acc = 0.0;
                        for (int64_t s = 0; s < ns; ++s) {
                            const float * gs = G_ex + (size_t) s * (size_t) M;
                            double g2 = 0.0;
                            for (int64_t r = 0; r < M; ++r) g2 += (double) gs[r] * (double) gs[r];
                            t_acc += g2;
                        }
                        ts.expert_trace_acc[(size_t) expert_idx] += t_acc;
                        weighted_syrk_f64_cpu(G_ex, nullptr, ns, M, ts.A_acc.data(), nt);
                        return;
                    }
                    if (ts.single_pass_only || pass == 0) {
                        const float * b_diag = (ts.single_pass_only && (int64_t) ts.B_diag_norm_f32.size() >= (expert_idx + 1) * K)
                            ? (ts.B_diag_norm_f32.data() + (size_t) expert_idx * (size_t) K)
                            : nullptr;
                        (void) amp_kron_accumulate_diag_cpu(
                            G_ex, ns, M, X_ex, K, nullptr, nullptr, b_diag, ts.single_pass_only,
                            AMP_YAQA_SEQ, a_row, nullptr, &ts.emp_fisher_trace_sum, nt);
                        return;
                    }

                    // Coupled ALS pass >= 1 for aligned 3D MoE experts ONLY (unaligned_moe_b already returned above!).
                    const double * a_cur_row = ts.A_cur.data() + (size_t) expert_idx * (size_t) M;
                    if (opts.level == AMP_YAQA_SEQ) {
                        (void) amp_kron_accumulate_diag_cpu(
                            G_ex, ns, M, X_ex, K, a_cur_row, ts.B_cur.data(), nullptr, false,
                            AMP_YAQA_SEQ, a_row, ts.B_acc.data(), nullptr, nt);
                        return;
                    }

                    std::vector<float> w_f32((size_t) ns, 0.0f);
                    bool xb_ok = false;
#ifdef GGML_USE_CUDA
                    if (!opts.cpu_only && ns >= 16 && !ts.B_cur_f32.empty()) {
                        std::vector<float> XB((size_t) ns * (size_t) K);
                        if (amp_yaqa_cuda_gemm_nn(X_ex, ns, K, ts.B_cur_f32.data(), K, XB.data(), false)) {
                            for (int64_t s = 0; s < ns; ++s) {
                                double ws = 0.0;
                                const float * xs  = X_ex + (size_t) s * (size_t) K;
                                const float * xbs = XB.data() + (size_t) s * (size_t) K;
                                for (int64_t c = 0; c < K; ++c) ws += (double) xs[c] * (double) xbs[c];
                                w_f32[(size_t) s] = (float) std::max(0.0, ws);
                            }
                            xb_ok = true;
                        }
                    }
#endif
                    if (!xb_ok) {
                        for (int64_t s = 0; s < ns; ++s) {
                            const float * xs = X_ex + (size_t) s * (size_t) K;
                            double ws = 0.0;
                            for (int64_t i = 0; i < K; ++i) {
                                const double xi = (double) xs[i];
                                if (xi == 0.0) continue;
                                const double * bi = ts.B_cur.data() + (size_t) i * (size_t) K;
                                double acc = 0.0;
                                for (int64_t j = 0; j < K; ++j) acc += bi[j] * (double) xs[j];
                                ws += xi * acc;
                            }
                            w_f32[(size_t) s] = (float) std::max(0.0, ws);
                        }
                    }

                    std::vector<float> v_f32((size_t) ns, 0.0f);
                    for (int64_t s = 0; s < ns; ++s) {
                        const float * gs = G_ex + (size_t) s * (size_t) M;
                        const double ws = (double) w_f32[(size_t) s];
                        double vs = 0.0;
                        for (int64_t r = 0; r < M; ++r) {
                            const double g2 = (double) gs[r] * (double) gs[r];
                            a_row[(size_t) r] += ws * g2;
                            vs += a_cur_row[(size_t) r] * g2;
                        }
                        v_f32[(size_t) s] = (float) std::max(0.0, vs);
                    }

                    (void) accum_outer_f64(ts, /*is_a=*/false, X_ex, v_f32.data(), false, ns, K, ns >= 16);
                };

                std::string terr;
                const llama_token * dpre = nullptr;
                int32_t n_dpre = 0;
                if (dwin) {
                    const auto & ddoc = depth_docs[dwin->doc];
                    if (dwin->prev_end < 0) {
                        dpre = ddoc.data();                       // fresh doc: clear memory, prefill [0, start)
                        n_dpre = dwin->start;
                    } else {
                        tape.set_continue_from(dwin->prev_end);   // same doc: keep [0, prev_end), prefill the gap
                        dpre = ddoc.data() + dwin->prev_end;
                        n_dpre = dwin->start - dwin->prev_end;
                    }
                }
                const double nll = tape.run_sequence_backward_draws(
                    lctx, seq_toks.data(), seq_len, pass_draws, grad_fn, hooks, &terr, dpre, n_dpre);
                if (nll >= 0.0 && record_gate_mass_this_pass) {
                    for (int32_t t = 0; t < seq_len; ++t) {
                        const double a2 = seq_gate_2a[(size_t) t];
                        if (!(a2 > 0.0)) continue;
                        const float p1_v = seq_p1[(size_t) t];
                        if (p1_v < 0.90f)       flip_gate_mass_sum[0] += a2;
                        else if (p1_v < 0.99f)  flip_gate_mass_sum[1] += a2;
                        else if (p1_v < 0.999f) flip_gate_mass_sum[2] += a2;
                        else                    flip_gate_mass_sum[3] += a2;
                    }
                }
                if (nll < 0.0 || !gpu_acc_fatal_err.empty()) {
#ifdef GGML_USE_CUDA
                    if (!opts.cpu_only) amp_yaqa_cuda_acc_clear();
#endif
                    if (write_yaqa_file) {
                        ofs.close();
                        std::error_code ec; fs::remove(tmp_p, ec);
                    }
                    llama_free(lctx);
                    llama_model_free(model);
                    sum.error_msg = !gpu_acc_fatal_err.empty() ? gpu_acc_fatal_err : ("YAQA backward pass failed: " + terr);
                    return sum;
                }
                if (sq == 0 && tape.n_dropped_ops() > 0) {
                    fprintf(stderr, "[amp-yaqa] WARNING: slice %d/%d pass %d reverse tape dropped %zu non-zero gradient nodes\n",
                            si + 1, n_slices, pass, tape.n_dropped_ops());
                }
                {
                    // Heartbeat: a slice pass can take many minutes; print seq progress + ETA every ~30 s.
                    const auto now = std::chrono::steady_clock::now();
                    const double el = std::chrono::duration<double>(now - pass_t0).count();
                    if (el - last_beat_s >= 30.0 && sq + 1 < n_seqs) {
                        last_beat_s = el;
                        const double done = (double) (sq + 1);
                        const double eta = el / done * (double) (n_seqs - sq - 1);
                        printf("[amp-yaqa] slice %d/%d pass %d: seq %lld/%lld, %.0f tok/s, elapsed %.0fs, eta %.0fs\n",
                               si + 1, n_slices, pass, (long long) (sq + 1), (long long) n_seqs,
                               done * (double) seq_len / std::max(1e-9, el), el, eta);
                        fflush(stdout);
                    }
                }
            }

            // Finalize any GPU-resident FP64 accumulators (add_to_host=true merges any CPU/SYRK fallback tiles).
#ifdef GGML_USE_CUDA
            if (!opts.cpu_only) {
                for (const auto & nm : slice_names) {
                    auto & ts = st_map[nm];
                    if (ts.a_gpu_acc_active) {
                        if (!amp_yaqa_cuda_acc_finalize_f64(&ts.A_acc, ts.A_acc.data(), ts.M, /*add_to_host=*/true)) {
                            amp_yaqa_cuda_acc_clear();
                            if (write_yaqa_file) { ofs.close(); std::error_code ec; fs::remove(tmp_p, ec); }
                            llama_free(lctx);
                            llama_model_free(model);
                            sum.error_msg = "failed finalizing GPU FP64 A accumulator for '" + ts.name + "'";
                            return sum;
                        }
                        ts.a_gpu_acc_active = false;
                    }
                    if (ts.b_gpu_acc_active) {
                        if (!amp_yaqa_cuda_acc_finalize_f64(&ts.B_acc, ts.B_acc.data(), ts.K, /*add_to_host=*/true)) {
                            amp_yaqa_cuda_acc_clear();
                            if (write_yaqa_file) { ofs.close(); std::error_code ec; fs::remove(tmp_p, ec); }
                            llama_free(lctx);
                            llama_model_free(model);
                            sum.error_msg = "failed finalizing GPU FP64 B accumulator for '" + ts.name + "'";
                            return sum;
                        }
                        ts.b_gpu_acc_active = false;
                    }
                    ts.a_gpu_acc_disabled = false;
                    ts.b_gpu_acc_disabled = false;
                }
                amp_yaqa_cuda_acc_clear();
                if (pass_gpu_acc_calls > 0 || pass_syrk_fb_calls > 0) {
                    printf("[amp-yaqa] slice %d/%d pass %d outer accumulators: gpu_fp64_acc=%llu syrk_fallback=%llu\n",
                           si + 1, n_slices, pass, (unsigned long long) pass_gpu_acc_calls, (unsigned long long) pass_syrk_fb_calls);
                }
            }
#endif

            if (record_gate_mass_this_pass) flip_gate_mass_recorded = true;
            // Finalize factors for this pass! (Use per-tensor ts.hits so looped models don't inflate B by loop count!)
            const double total_tok_draws = (double) std::max<int64_t>(1, n_seqs * (int64_t) seq_len * (int64_t) n_kl_draws);
            const double total_seq_draws = (double) std::max<int64_t>(1, n_seqs * (int64_t) n_kl_draws);
            const double emp_denom = (opts.level == AMP_YAQA_SEQ) ? total_seq_draws : total_tok_draws;
            const double flip_tok_draws = (double) std::max<int64_t>(1, n_seqs * (int64_t) seq_len);
            for (const auto & nm : slice_names) {
                auto & ts = st_map[nm];
                if (ts.single_pass_only && pass > 0) continue;
                if (ts.hits == 0) continue;

                if (pass == 0) {
                    const double norm_den = trace_only ? total_tok_draws : emp_denom;
                    ts.raw_trace = (std::isfinite(ts.emp_fisher_trace_sum) && ts.emp_fisher_trace_sum > 0.0)
                        ? (ts.emp_fisher_trace_sum / ((double) ts.E * (double) ts.M * (double) ts.K * norm_den))
                        : 0.0;
                    if (eff_flip_aware) {
                        ts.raw_flip_trace = (std::isfinite(ts.emp_flip_trace_sum) && ts.emp_flip_trace_sum > 0.0)
                            ? (ts.emp_flip_trace_sum / ((double) ts.E * (double) ts.M * (double) ts.K * flip_tok_draws))
                            : 0.0;
                        if (ts.is_moe) {
                            amp_yaqa_finalize_moe_flip_traces(
                                ts.E, ts.expert_flip_trace_acc, ts.expert_kl_gx_acc,
                                ts.expert_flip_hits, ts.expert_hits, 64.0, n_kl_draws,
                                ts.expert_margin_trace_f32);
                        }
                    }
                }
                if (trace_only) {
                    ts.a_valid = std::isfinite(ts.grad_norm_sq) && ts.grad_norm_sq > 0.0;
                    continue;
                }

                double n_samples = 0.0;
                if (ts.is_moe) {
                    if (opts.level == AMP_YAQA_SEQ) {
                        for (uint64_t sh : ts.expert_seq_hits) n_samples += (double) sh;
                    } else {
                        n_samples = (double) ts.hits;
                    }
                } else {
                    n_samples = (double) ((opts.level == AMP_YAQA_SEQ) ? ts.hits : (ts.hits * (uint64_t) seq_len));
                }
                const std::vector<uint64_t> & moe_shrink_hits =
                    (opts.level == AMP_YAQA_SEQ) ? ts.expert_seq_hits : ts.expert_hits;
                const std::vector<uint64_t> * moe_freq_hits =
                    (opts.level == AMP_YAQA_SEQ) ? &ts.expert_hits : nullptr;

                if (ts.single_pass_only) {
                    if (ts.a_is_moe_shared_full) {
                        const bool ok_sh = amp_yaqa_finalize_moe_shared_full_a(
                            ts.E, ts.M, ts.A_acc, ts.expert_trace_acc, moe_shrink_hits,
                            64.0, n_kl_draws, &ts.expert_trace_f32, &ts.expert_freq_f32, moe_freq_hits);
                        ts.a_valid = ok_sh && std::isfinite(ts.grad_norm_sq) && ts.grad_norm_sq > 0.0;
                        if (!ok_sh) {
                            fprintf(stderr, "[amp-yaqa] WARNING: MoE shared full-A tensor '%s' produced degenerate output Fisher; skipping\n",
                                    ts.name.c_str());
                        }
                    } else if (ts.is_moe) {
                        std::vector<float> moe_em;
                        amp_yaqa_finalize_moe_diag_rows(
                            ts.E, ts.M, ts.A_acc, moe_shrink_hits, moe_em,
                            amp_is_moe_aligned_output_name(ts.name), 64.0, n_kl_draws,
                            &ts.expert_trace_f32, &ts.expert_freq_f32, moe_freq_hits,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w_sum,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w2_sum);
                        ts.A_cur.resize(moe_em.size());
                        for (size_t i = 0; i < moe_em.size(); ++i) ts.A_cur[i] = (double) moe_em[i];
                        ts.a_valid = std::isfinite(ts.grad_norm_sq) && ts.grad_norm_sq > 0.0;
                    } else if (ts.a_is_diag) {
                        double mean_d = 0.0;
                        for (double v : ts.A_acc) mean_d += std::isfinite(v) ? std::max(0.0, v) : 0.0;
                        mean_d /= (double) ts.M;
                        if (mean_d > 1e-30 && std::isfinite(mean_d)) {
                            std::vector<float> df32;
                            normalize_diag_vec_f64_to_f32(ts.A_acc.data(), ts.M, df32);
                            ts.A_cur.resize((size_t) ts.M);
                            for (int64_t r = 0; r < ts.M; ++r) ts.A_cur[(size_t) r] = (double) df32[(size_t) r];
                            ts.a_valid = true;
                        } else {
                            ts.a_valid = false;
                            fprintf(stderr, "[amp-yaqa] WARNING: diag tensor '%s' produced degenerate fixed-B output Fisher (mean_diag=%.3e); skipping\n",
                                    ts.name.c_str(), mean_d);
                        }
                    } else if (!ts.A_acc.empty()) {
                        double tr = 0.0;
                        for (int64_t r = 0; r < ts.M; ++r) tr += std::max(0.0, ts.A_acc[(size_t) r * (size_t) ts.M + (size_t) r]);
                        const double mean_d = tr / (double) ts.M;
                        if (mean_d > 1e-30 && std::isfinite(mean_d)) {
                            const double inv = 1.0 / mean_d;
                            for (int64_t r = 0; r < ts.M; ++r) {
                                for (int64_t c = r; c < ts.M; ++c) {
                                    const double v = 0.5 * (ts.A_acc[(size_t) r * (size_t) ts.M + (size_t) c] +
                                                            ts.A_acc[(size_t) c * (size_t) ts.M + (size_t) r]) * inv;
                                    ts.A_acc[(size_t) r * (size_t) ts.M + (size_t) c] = v;
                                    ts.A_acc[(size_t) c * (size_t) ts.M + (size_t) r] = v;
                                }
                            }
                            ts.a_valid = true;
                        } else {
                            ts.a_valid = false;
                            fprintf(stderr, "[amp-yaqa] WARNING: tensor '%s' produced degenerate/non-finite fixed-B output Fisher (mean_diag=%.3e); skipping\n",
                                    ts.name.c_str(), mean_d);
                        }
                    }
                    continue;
                }
                if (pass == 0) {
                    if (ts.is_moe) {
                        std::vector<float> moe_em;
                        amp_yaqa_finalize_moe_diag_rows(
                            ts.E, ts.M, ts.A_acc, moe_shrink_hits, moe_em,
                            amp_is_moe_aligned_output_name(ts.name), 64.0, n_kl_draws,
                            &ts.expert_trace_f32, &ts.expert_freq_f32, moe_freq_hits,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w_sum,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w2_sum);
                        for (size_t i = 0; i < moe_em.size(); ++i) ts.A_cur[i] = (double) moe_em[i];
                    } else if (ts.a_is_diag) {
                        double mean_d = 0.0;
                        for (double v : ts.A_acc) mean_d += std::max(0.0, v);
                        mean_d /= (double) ts.M;
                        if (mean_d > 1e-30) {
                            for (int64_t r = 0; r < ts.M; ++r) ts.A_cur[(size_t) r] = std::max(1e-6, ts.A_acc[(size_t) r] / mean_d);
                        } else if (opts.level == AMP_YAQA_SEQ) {
                            std::fill(ts.A_cur.begin(), ts.A_cur.end(), 0.0);
                        }
                    } else {
                        double tr = 0.0;
                        for (int64_t r = 0; r < ts.M; ++r) tr += std::max(0.0, ts.A_acc[(size_t) r * (size_t) ts.M + (size_t) r]);
                        const double mean_d = tr / (double) ts.M;
                        if (mean_d > 1e-30) {
                            const double inv = 1.0 / mean_d;
                            for (int64_t r = 0; r < ts.M; ++r) {
                                for (int64_t c = r; c < ts.M; ++c) {
                                    const double v = 0.5 * (ts.A_acc[(size_t) r * (size_t) ts.M + (size_t) c] +
                                                            ts.A_acc[(size_t) c * (size_t) ts.M + (size_t) r]) * inv;
                                    ts.A_cur[(size_t) r * (size_t) ts.M + (size_t) c] = v;
                                    ts.A_cur[(size_t) c * (size_t) ts.M + (size_t) r] = v;
                                }
                            }
                        } else if (opts.level == AMP_YAQA_SEQ) {
                            std::fill(ts.A_cur.begin(), ts.A_cur.end(), 0.0);
                        }
                    }
                } else {
                    if (ts.is_moe) {
                        double tr_a_prev = 0.0, na_tot = 0.0;
                        for (double v : ts.A_cur) { na_tot += v * v; tr_a_prev += v; }
                        const double na = na_tot / (double) ts.E;
                        const double s_prev = tr_a_prev / (double) (ts.E * ts.M);
                        std::vector<float> moe_em;
                        amp_yaqa_finalize_moe_diag_rows(
                            ts.E, ts.M, ts.A_acc, moe_shrink_hits, moe_em,
                            amp_is_moe_aligned_output_name(ts.name), 64.0, n_kl_draws,
                            &ts.expert_trace_f32, &ts.expert_freq_f32, moe_freq_hits,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w_sum,
                            opts.level == AMP_YAQA_SEQ ? nullptr : &ts.expert_w2_sum);
                        std::vector<double> A_new(moe_em.size());
                        for (size_t i = 0; i < moe_em.size(); ++i) A_new[i] = (double) moe_em[i];
                        if (na > 0.0 && s_prev > 0.0 && n_samples > 0.0 && std::isfinite(s_prev)) {
                            std::vector<double> B_new((size_t) ts.K * (size_t) ts.K);
                            const double scale_b = s_prev / (n_samples * na);
                            for (int64_t i = 0; i < ts.K; ++i)
                                for (int64_t j = i; j < ts.K; ++j) {
                                    const double v = 0.5 * (ts.B_acc[(size_t) i * (size_t) ts.K + (size_t) j] +
                                                            ts.B_acc[(size_t) j * (size_t) ts.K + (size_t) i]) * scale_b;
                                    B_new[(size_t) i * (size_t) ts.K + (size_t) j] = v;
                                    B_new[(size_t) j * (size_t) ts.K + (size_t) i] = v;
                                }
                            ts.rel_a = amp_kron_rel_change(A_new.data(), ts.A_cur.data(), A_new.size());
                            ts.rel_b = amp_kron_rel_change(B_new.data(), ts.B_cur.data(), B_new.size());
                            ts.A_cur = std::move(A_new);
                            ts.B_cur = std::move(B_new);
                            worst_rel = std::max({ worst_rel, ts.rel_a, ts.rel_b });
                        }
                    } else if (ts.a_is_diag) {
                        double tr_a = 0.0, tr_a_prev = 0.0, na = 0.0, nb = 0.0;
                        for (double v : ts.A_cur) { na += v * v; tr_a_prev += v; }
                        for (double v : ts.B_cur) nb += v * v;
                        const double s_prev = tr_a_prev / (double) ts.M;
                        if (na > 0.0 && nb > 0.0 && s_prev > 0.0 && std::isfinite(s_prev)) {
                            std::vector<double> A_new((size_t) ts.M);
                            for (int64_t r = 0; r < ts.M; ++r) {
                                A_new[(size_t) r] = std::max(0.0, ts.A_acc[(size_t) r] / (n_samples * nb));
                                tr_a += A_new[(size_t) r];
                            }
                            const double s_raw = tr_a / (double) ts.M;
                            if (s_raw > 0.0 && std::isfinite(s_raw)) {
                                for (double & v : A_new) v /= s_raw;
                                std::vector<double> B_new((size_t) ts.K * (size_t) ts.K);
                                const double scale_b = s_prev / (n_samples * na);
                                for (int64_t i = 0; i < ts.K; ++i)
                                    for (int64_t j = i; j < ts.K; ++j) {
                                        const double v = 0.5 * (ts.B_acc[(size_t) i * (size_t) ts.K + (size_t) j] +
                                                                ts.B_acc[(size_t) j * (size_t) ts.K + (size_t) i]) * scale_b;
                                        B_new[(size_t) i * (size_t) ts.K + (size_t) j] = v;
                                        B_new[(size_t) j * (size_t) ts.K + (size_t) i] = v;
                                    }
                                ts.rel_a = amp_kron_rel_change(A_new.data(), ts.A_cur.data(), A_new.size());
                                ts.rel_b = amp_kron_rel_change(B_new.data(), ts.B_cur.data(), B_new.size());
                                ts.A_cur = std::move(A_new);
                                ts.B_cur = std::move(B_new);
                                worst_rel = std::max({ worst_rel, ts.rel_a, ts.rel_b });
                            }
                        }
                    } else {
                        std::vector<double> A_new, B_new;
                        if (amp_kron_finalize_cpu(ts.A_acc.data(), ts.B_acc.data(), ts.M, ts.K, n_samples,
                                                  ts.A_cur.data(), ts.B_cur.data(), A_new, B_new)) {
                            ts.rel_a = amp_kron_rel_change(A_new.data(), ts.A_cur.data(), A_new.size());
                            ts.rel_b = amp_kron_rel_change(B_new.data(), ts.B_cur.data(), B_new.size());
                            ts.A_cur = std::move(A_new);
                            ts.B_cur = std::move(B_new);
                            worst_rel = std::max({ worst_rel, ts.rel_a, ts.rel_b });
                        }
                    }
                }
            }

            if (opts.progress_cb) {
                const double done_frac = (double) (si * total_passes + pass + 1) / (double) (n_slices * total_passes);
                opts.progress_cb("yaqa-fisher", done_frac,
                                 "slice " + std::to_string(si + 1) + "/" + std::to_string(n_slices) +
                                 " iter " + std::to_string(pass) + "/" + std::to_string(opts.iters));
            }
            uint64_t slice_hits = 0;
            uint32_t slice_hit_tensors = 0;
            std::vector<std::string> zero_grad_names;
            std::vector<std::string> nonfinite_grad_names;
            for (const auto & nm : slice_names) {
                const auto & ts = st_map[nm];
                const bool grad_valid = (pass > 0) || (std::isfinite(ts.grad_norm_sq) && ts.grad_norm_sq > 0.0);
                if (ts.hits > 0 && grad_valid) {
                    slice_hits += ts.hits;
                    ++slice_hit_tensors;
                } else if (pass == 0) {
                    if (!std::isfinite(ts.grad_norm_sq)) nonfinite_grad_names.push_back(nm);
                    else zero_grad_names.push_back(nm);
                }
            }
            const double pass_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - pass_t0).count();
            printf("[amp-yaqa] Slice %d/%d pass %d/%d done in %.1fs (hit_tensors=%u/%zu, max_rel=%.3e)\n",
                   si + 1, n_slices, pass, fixed_cal_b_fast ? 0 : opts.iters, pass_sec,
                   slice_hit_tensors, slice_names.size(), worst_rel);
            if (pass == 0 && !zero_grad_names.empty()) {
                sum.n_zero_grad += (uint32_t) zero_grad_names.size();
                std::string sample;
                const size_t show = std::min<size_t>(zero_grad_names.size(), 6u);
                for (size_t zi = 0; zi < show; ++zi) {
                    if (zi > 0) sample += ", ";
                    sample += zero_grad_names[zi];
                }
                if (zero_grad_names.size() > show) sample += ", ...";
                fprintf(stderr, "[amp-yaqa] WARNING: %zu/%zu active tensors in slice %d received ZERO backward gradient (%s)\n",
                        zero_grad_names.size(), slice_names.size(), si + 1, sample.c_str());
            }
            if (pass == 0 && !nonfinite_grad_names.empty()) {
                sum.n_zero_grad += (uint32_t) nonfinite_grad_names.size();
                std::string sample;
                const size_t show = std::min<size_t>(nonfinite_grad_names.size(), 6u);
                for (size_t zi = 0; zi < show; ++zi) {
                    if (zi > 0) sample += ", ";
                    sample += nonfinite_grad_names[zi];
                }
                if (nonfinite_grad_names.size() > show) sample += ", ...";
                fprintf(stderr, "[amp-yaqa] WARNING: %zu/%zu active tensors in slice %d received NON-FINITE backward gradient (%s)\n",
                        nonfinite_grad_names.size(), slice_names.size(), si + 1, sample.c_str());
            }
            fflush(stdout);
            if (pass == 0 && (slice_hits == 0 || (!trace_only && opts.strict_tape && (!zero_grad_names.empty() || !nonfinite_grad_names.empty())))) {
                if (write_yaqa_file) {
                    ofs.close();
                    std::error_code ec; fs::remove(tmp_p, ec);
                }
                llama_free(lctx);
                llama_model_free(model);
                sum.error_msg = (slice_hits == 0)
                    ? ("YAQA backward pass recorded 0 linear gradient hits on slice " + std::to_string(si + 1))
                    : ("YAQA strict tape mode aborted: " + std::to_string(zero_grad_names.size() + nonfinite_grad_names.size()) +
                       " active tensors in slice " + std::to_string(si + 1) + " missed backward gradient (pass --allow-partial-tape to override)");
                return sum;
            }
        }

        if (trace_only) {
            for (const auto & nm : slice_names) {
                const auto & ts = st_map[nm];
                if (ts.hits == 0 || !std::isfinite(ts.raw_trace) || !(ts.raw_trace > 0.0)) continue;
                const double N_i = (double) ts.E * (double) ts.M * (double) ts.K;
                const double mw2 = (ts.have_mean_w2 && std::isfinite(ts.mean_w2) && ts.mean_w2 > 0.0) ? ts.mean_w2 : 1.0;
                // R_i = raw_trace * N_i; first-order isotropic proxy L_i(f) = 0.5 * R_i * mean(W_i^2) * d_i(f)
                const double total_s = 0.5 * ts.raw_trace * N_i * mw2;
                AmpFisherTraceEntry fe;
                fe.name       = ts.name;
                fe.group      = amp_floor_group(ts.name);
                fe.layer      = ts.layer;
                fe.M          = ts.M;
                fe.K          = ts.K;
                fe.E          = ts.E;
                fe.hits       = ts.hits;
                fe.raw_trace  = ts.raw_trace;
                fe.mean_w2    = mw2;
                fe.total_sens = total_s;
                fe.per_weight_sens = total_s / N_i;
                sum.trace_entries.push_back(std::move(fe));
                ++sum.n_tensors;
            }
            continue;
        }

        // Stream slice factors to .ampyaqa and free RAM immediately!
        for (const auto & nm : slice_names) {
            const auto & ts = st_map[nm];
            sum.n_spike_clamped += ts.spike_cap.n_clamped;
            if (ts.spike_cap.max_ratio > sum.max_spike_ratio) sum.max_spike_ratio = ts.spike_cap.max_ratio;
            if (ts.tok_cap.tok_h_sum > 0.0) {
                sum.n_tok_capped  += ts.tok_cap.n_clamped;
                sum.max_top1_share = std::max(sum.max_top1_share, ts.tok_cap.tok_top1_share());
                tok_n_eff_all.push_back(ts.tok_cap.tok_n_eff());
            }
            if (eff_flip_aware && ts.flip_cap.h_sum > 0.0) {
                sum.n_flip_capped       += ts.flip_cap.n_capped;
                sum.flip_removed_frac    = std::max(sum.flip_removed_frac, ts.flip_cap.removed_frac());
                sum.flip_max_top1_share  = std::max(sum.flip_max_top1_share, ts.flip_cap.top1_share());
                flip_n_eff_all.push_back(ts.flip_cap.n_eff());
            }
            if (ts.hits == 0 || !std::isfinite(ts.grad_norm_sq) || !(ts.grad_norm_sq > 0.0)) continue;
            if (ts.single_pass_only && !ts.a_valid) continue;
            std::vector<float> a_out, b_out;
            uint8_t mode_flag = 0u;
            const size_t moe_meta_mult = eff_flip_aware ? 3u : 2u;
            if (ts.a_is_moe_shared_full) {
                std::vector<float> a_triu;
                pack_full_to_triu_f32(ts.A_acc.data(), ts.M, a_triu);
                const size_t n_triu = a_triu.size();
                a_out.resize(n_triu + moe_meta_mult * (size_t) ts.E);
                std::memcpy(a_out.data(), a_triu.data(), n_triu * sizeof(float));
                for (size_t e = 0; e < (size_t) ts.E; ++e) {
                    a_out[n_triu + e] = (e < ts.expert_trace_f32.size()) ? ts.expert_trace_f32[e] : 1.0f;
                    a_out[n_triu + (size_t) ts.E + e] = (e < ts.expert_freq_f32.size()) ? ts.expert_freq_f32[e] : (1.0f / (float) ts.E);
                    if (eff_flip_aware) {
                        a_out[n_triu + 2u * (size_t) ts.E + e] =
                            (e < ts.expert_margin_trace_f32.size()) ? ts.expert_margin_trace_f32[e] : 1.0f;
                    }
                }
                mode_flag = 3u;
                ++sum.n_moe_shared_full_a;
            } else if (ts.is_moe) {
                a_out.resize((size_t) ts.E * (size_t) ts.M + moe_meta_mult * (size_t) ts.E);
                const size_t n_em = (size_t) ts.E * (size_t) ts.M;
                for (size_t i = 0; i < n_em; ++i) a_out[i] = (float) ts.A_cur[i];
                for (size_t e = 0; e < (size_t) ts.E; ++e) {
                    a_out[n_em + e] = (e < ts.expert_trace_f32.size()) ? ts.expert_trace_f32[e] : 1.0f;
                    a_out[n_em + (size_t) ts.E + e] = (e < ts.expert_freq_f32.size()) ? ts.expert_freq_f32[e] : (1.0f / (float) ts.E);
                    if (eff_flip_aware) {
                        a_out[n_em + 2u * (size_t) ts.E + e] =
                            (e < ts.expert_margin_trace_f32.size()) ? ts.expert_margin_trace_f32[e] : 1.0f;
                    }
                }
                mode_flag = 2u;
                ++sum.n_moe_diag_a;
            } else if (ts.a_is_diag) {
                a_out.resize((size_t) ts.M);
                for (int64_t r = 0; r < ts.M; ++r) a_out[(size_t) r] = (float) ts.A_cur[(size_t) r];
                mode_flag = 1u;
                ++sum.n_diag_a;
            } else {
                const double * a_src = ts.single_pass_only ? ts.A_acc.data() : ts.A_cur.data();
                pack_full_to_triu_f32(a_src, ts.M, a_out);
                mode_flag = 0u;
                ++sum.n_full_a;
            }
            if (!ts.single_pass_only) {
                pack_full_to_triu_f32(ts.B_cur.data(), ts.K, b_out);
            }

            Sha256 sha;
            sha.update(a_out.data(), a_out.size() * sizeof(float));
            if (!b_out.empty()) sha.update(b_out.data(), b_out.size() * sizeof(float));

            OutToc te;
            te.name           = ts.name;
            te.M              = ts.M;
            te.K              = ts.K;
            te.E              = ts.E;
            te.a_is_diag      = mode_flag;
            te.raw_trace      = (std::isfinite(ts.raw_trace) && ts.raw_trace >= 0.0) ? ts.raw_trace : 0.0;
            te.raw_flip_trace = (eff_flip_aware && std::isfinite(ts.raw_flip_trace) && ts.raw_flip_trace >= 0.0) ? ts.raw_flip_trace : 0.0;
            te.mean_w2        = (eff_flip_aware && ts.have_mean_w2 && std::isfinite(ts.mean_w2) && ts.mean_w2 >= 0.0) ? ts.mean_w2 : 0.0;
            te.off            = cursor;
            te.size           = (uint64_t) (a_out.size() + b_out.size()) * sizeof(float);
            te.sha            = sha.finish();

            ofs.write(reinterpret_cast<const char *>(a_out.data()), (std::streamsize) (a_out.size() * sizeof(float)));
            if (!b_out.empty()) {
                ofs.write(reinterpret_cast<const char *>(b_out.data()), (std::streamsize) (b_out.size() * sizeof(float)));
            }
            cursor += te.size;
            out_toc.push_back(std::move(te));
            ++sum.n_tensors;
        }

        // Persist atomic per-slice checkpoint immediately so crash/preemption resumes cleanly at si + 1.
        if (use_ckpt && !ckpt_cfg_hex.empty() && ofs.good()) {
            ofs.flush();
            AmpYaqaCkptState cst;
            cst.cfg_hex             = ckpt_cfg_hex;
            cst.n_slices            = n_slices;
            cst.next_slice          = si + 1;
            for (int32_t i = 0; i <= si; ++i) {
                cst.n_layers_done += (int32_t) layer_slices[(size_t) i].size();
            }
            cst.cursor              = cursor;
            cst.worst_rel           = worst_rel;
            cst.n_tensors           = sum.n_tensors;
            cst.n_full_a            = sum.n_full_a;
            cst.n_moe_shared_full_a = sum.n_moe_shared_full_a;
            cst.n_diag_a            = sum.n_diag_a;
            cst.n_moe_diag_a        = sum.n_moe_diag_a;
            cst.n_zero_grad         = sum.n_zero_grad;
            cst.n_spike_clamped     = sum.n_spike_clamped;
            cst.max_spike_ratio     = sum.max_spike_ratio;
            cst.n_tok_capped        = sum.n_tok_capped;
            cst.max_top1_share      = sum.max_top1_share;
            cst.tok_n_eff_all       = tok_n_eff_all;
            cst.toc                 = out_toc;
            std::string cerr;
            if (!amp_yaqa_ckpt_save_atomic(ckpt_p.string(), cst, &cerr)) {
                fprintf(stderr, "[amp-yaqa] WARNING: failed saving slice checkpoint '%s': %s\n",
                        ckpt_p.string().c_str(), cerr.c_str());
            } else {
                printf("[amp-yaqa] Checkpoint saved: slice %d/%d -> '%s'\n",
                       si + 1, n_slices, ckpt_p.string().c_str());
                fflush(stdout);
            }
        }
        if (opts.stop_after_slices > 0 && si + 1 - start_slice >= opts.stop_after_slices) {
            ofs.close();
            llama_free(lctx);
            llama_model_free(model);
            sum.error_msg = "stopped by stop_after_slices";
            return sum;
        }
    }

    llama_free(lctx);
    llama_model_free(model);

    if (trace_only) {
        if (sum.trace_entries.empty()) {
            sum.error_msg = "trace-only Fisher pass recorded 0 tensors with positive trace";
            return sum;
        }
        std::vector<AmpFloorSensRow> rows;
        rows.reserve(sum.trace_entries.size());
        int32_t max_layer = -1;
        for (const auto & fe : sum.trace_entries) {
            AmpFloorSensRow r;
            r.name                = fe.name;
            r.group               = fe.group;
            r.layer               = fe.layer;
            r.params              = (double) fe.E * (double) fe.M * (double) fe.K;
            r.total_sens          = fe.total_sens;
            r.raw_per_weight_sens = fe.per_weight_sens;
            rows.push_back(std::move(r));
            max_layer = std::max(max_layer, fe.layer);
        }
        std::string serr;
        if (!amp_floor_normalize_sens(rows, &serr)) {
            sum.error_msg = "trace-only Fisher normalization failed: " + serr;
            return sum;
        }
        for (size_t i = 0; i < sum.trace_entries.size(); ++i) {
            sum.trace_entries[i].per_weight_sens = rows[i].sens;
        }
        amp_floor_print_sens_summary(rows, max_layer + 1, 4, stdout, "fisher-sens");
        if (!opts.sens_out_path.empty()) {
            char hdr_buf[512];
            std::snprintf(hdr_buf, sizeof(hdr_buf),
                          "Stage-1 trace-only Fisher downstream sensitivities\n"
                          "model=%s tokens=%lld seq_len=%d draws=%d tensors=%zu",
                          opts.model_path.c_str(), (long long) (n_seqs * (int64_t) seq_len),
                          seq_len, yaqa_draws, rows.size());
            if (!amp_floor_write_sens_rows(opts.sens_out_path, rows, hdr_buf, &serr)) {
                sum.error_msg = "failed writing Fisher sensitivity file: " + serr;
                return sum;
            }
            printf("[amp-yaqa] Trace-only Fisher sensitivities (%zu tensors) -> %s\n",
                   rows.size(), opts.sens_out_path.c_str());
            fflush(stdout);
        }
        sum.ok          = true;
        sum.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return sum;
    }

    // Serialize TOC and backpatch header atomically using the shared v5/v6 serializer.
    const bool ok_w = finalize_yaqa_stream_v5_v6(
        ofs, cursor, model_sz, model_sha, ple_sz, ple_sha, out_toc, eff_flip_aware,
        eff_flip_aware ? &eff_margin_gate : nullptr);
    ofs.close();
    if (!ok_w || !atomic_replace_file(tmp_p, out_p)) {
        if (!use_ckpt) { std::error_code ec; fs::remove(tmp_p, ec); }
        sum.error_msg = "failed finalizing .ampyaqa file";
        return sum;
    }
    if (use_ckpt) {
        std::error_code ec;
        fs::remove(ckpt_p, ec);
    }

    sum.ok             = true;
    sum.max_rel_change = worst_rel;
    sum.elapsed_sec    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.sens_out_path.empty()) {
        // Export fused single-pass sensitivity records (per-tensor + EB-shrunk per-expert) directly from the written .ampyaqa!
        AmpYaqaReader sr;
        std::string serr;
        if (sr.open(opts.out_path, &serr)) {
            const double prior_floor = []() {
                const char * v = std::getenv("AMP_ZERO_HIT_PRIOR_FLOOR");
                if (!v || !v[0]) return 0.05;
                char * end = nullptr;
                const double x = std::strtod(v, &end);
                return (end != v && std::isfinite(x) && x >= 0.0) ? x : 0.05;
            }();
            std::vector<AmpSensRecord> recs;
            size_t total_zero_hit_floored = 0;
            for (const std::string & nm : sr.tensor_names()) {
                const double rt = sr.tensor_raw_trace(nm);
                if (!(rt > 0.0) || !std::isfinite(rt)) continue;
                if (sr.tensor_has_moe_diag_a(nm) || sr.tensor_has_moe_shared_full_a(nm)) {
                    AmpYaqaFactor fac;
                    if (sr.load_factor(nm, fac) && !fac.expert_trace_f32.empty()) {
                        std::vector<double> eff_trace, eff_freq_scale;
                        const auto pf_st = amp_apply_expert_prior_floors(
                            eff_trace, eff_freq_scale,
                            fac.expert_trace_f32.data(),
                            fac.expert_freq_f32.empty() ? nullptr : fac.expert_freq_f32.data(),
                            fac.expert_trace_f32.size(),
                            prior_floor);
                        total_zero_hit_floored += pf_st.n_zero_hit;
                        for (size_t e = 0; e < fac.expert_trace_f32.size(); ++e) {
                            const double s_e = rt * eff_trace[e] * eff_freq_scale[e];
                            recs.push_back({ nm, (int32_t) e, "*", s_e });
                        }
                        continue;
                    }
                }
                recs.push_back({ nm, -1, "*", rt });
            }
            if (total_zero_hit_floored > 0) {
                printf("[amp-yaqa] Applied zero-hit expert prior floor (%.4f of uniform share) to %zu expert record(s)\n",
                       prior_floor, total_zero_hit_floored);
            }
            if (!amp_save_sens_file(opts.sens_out_path, recs, &serr)) {
                fprintf(stderr, "[amp-yaqa] WARNING: failed writing fused sensitivity file '%s': %s\n",
                        opts.sens_out_path.c_str(), serr.c_str());
            } else {
                printf("[amp-yaqa] Exported %zu fused sensitivity records to '%s' (spike_clamped=%llu, max_ratio=%.1fx)\n",
                       recs.size(), opts.sens_out_path.c_str(),
                       (unsigned long long) sum.n_spike_clamped, sum.max_spike_ratio);
            }
        }
    } else if (sum.n_spike_clamped > 0) {
        printf("[amp-yaqa] Gradient spike cap (%.1fx): clamped %llu microbatches (max_ratio=%.1fx)\n",
               opts.spike_cap_mult, (unsigned long long) sum.n_spike_clamped, sum.max_spike_ratio);
    }
    if (!tok_n_eff_all.empty()) {
        std::sort(tok_n_eff_all.begin(), tok_n_eff_all.end());
        sum.min_n_eff    = tok_n_eff_all.front();
        sum.median_n_eff = tok_n_eff_all[tok_n_eff_all.size() / 2];
        printf("[amp-yaqa] Token weights (%s): cap %.1fx capped %llu tokens; n_eff min=%.1f median=%.1f; max top1 share=%.4f over %zu tensors\n",
               amp_yaqa_collect_tag(ccfg).c_str(), ccfg.tok_cap > 1.0 ? ccfg.tok_cap : 0.0,
               (unsigned long long) sum.n_tok_capped, sum.min_n_eff, sum.median_n_eff, sum.max_top1_share,
               tok_n_eff_all.size());
    }
    if (eff_flip_aware) {
        const double gm_tot = flip_gate_mass_sum[0] + flip_gate_mass_sum[1] + flip_gate_mass_sum[2] + flip_gate_mass_sum[3];
        if (gm_tot > 0.0) {
            sum.flip_gate_mass_lt90   = flip_gate_mass_sum[0] / gm_tot;
            sum.flip_gate_mass_90_99  = flip_gate_mass_sum[1] / gm_tot;
            sum.flip_gate_mass_99_999 = flip_gate_mass_sum[2] / gm_tot;
            sum.flip_gate_mass_gt999  = flip_gate_mass_sum[3] / gm_tot;
        }
        if (!flip_n_eff_all.empty()) {
            std::sort(flip_n_eff_all.begin(), flip_n_eff_all.end());
            sum.flip_min_n_eff = flip_n_eff_all.front();
        }
        printf("[amp-yaqa] Flip-margin stream: leverage-capped=%llu max_removed=%.1f%% min_n_eff=%.1f max_top1=%.4f | "
               "gate_mass(<0.90=%.1f%%, 0.90-0.99=%.1f%%, 0.99-0.999=%.1f%%, >=0.999=%.1f%%)\n",
               (unsigned long long) sum.n_flip_capped, 100.0 * sum.flip_removed_frac,
               sum.flip_min_n_eff, sum.flip_max_top1_share,
               100.0 * sum.flip_gate_mass_lt90, 100.0 * sum.flip_gate_mass_90_99,
               100.0 * sum.flip_gate_mass_99_999, 100.0 * sum.flip_gate_mass_gt999);
        if (sum.flip_gate_mass_gt999 > 0.10) {
            fprintf(stderr, "[amp-yaqa] WARNING: flip-margin gate mass at p>=0.999 is %.1f%% (>10%%); "
                            "consider --flip-cal-mcut 6.0 or adjusting --flip-cal-sigma/--flip-cal-nu\n",
                    100.0 * sum.flip_gate_mass_gt999);
        }
        if (sum.flip_removed_frac > 0.20) {
            fprintf(stderr, "[amp-yaqa] WARNING: margin leverage winsorizer removed %.1f%% (>20%%) of raw flip trace on at least one tensor\n",
                    100.0 * sum.flip_removed_frac);
        }
    }
    if (sum.n_zero_grad > 0) {
        fprintf(stderr, "[amp-yaqa] WARNING: %u/%zu active tensors received ZERO backward gradient across all slices!\n",
                sum.n_zero_grad, active_tensors.size());
    }
    return sum;
}

} // namespace amp
