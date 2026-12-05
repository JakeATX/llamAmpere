#include "amp_cal_engine.h"
#include "amp_cal_cuda.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_portability.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace amp {

// =================================================================================================
// 1. Pure-CPU SYRK & MoE Fallback Implementations (Exact FP64, Multi-Threaded)
// =================================================================================================

bool amp_cal_cpu_syrk_upper(
        const float * X_host,
        int64_t K,
        int64_t N_tok,
        int64_t lda,
        double * H_triu_acc_f64,
        double * diag_acc_f64,
        int n_threads) {
    if (!X_host || !H_triu_acc_f64 || K <= 0 || N_tok <= 0 || lda < K) return false;

    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int nt = (n_threads > 0) ? std::min(n_threads, hw) : std::min(8, hw);

    auto triu_row_off = [&](int64_t r) -> size_t {
        return (size_t) r * (size_t) K - (size_t) r * (size_t) (r - 1) / 2u;
    };

    auto worker = [&](int tid) {
        // Interleaved row assignment balances triangular work evenly across threads.
        for (int64_t r = tid; r < K; r += nt) {
            double * dst_row = H_triu_acc_f64 + triu_row_off(r);
            double d_acc = 0.0;
            for (int64_t t = 0; t < N_tok; ++t) {
                const float * xr = X_host + (size_t) t * (size_t) lda;
                const double vr = (double) xr[r];
                if (vr == 0.0) continue;
                d_acc += vr * vr;
                dst_row[0] += vr * vr;
                for (int64_t c = r + 1; c < K; ++c) {
                    dst_row[c - r] += vr * (double) xr[c];
                }
            }
            if (diag_acc_f64) {
                diag_acc_f64[r] += d_acc;
            }
        }
    };

    if (nt <= 1 || K < 128) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t) nt);
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto & th : pool) th.join();
    }
    return true;
}

bool amp_cal_cpu_moe_diag(
        const float * src1_host,
        const int32_t * ids_host,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * diag_acc_f64,
        uint64_t * counts_acc) {
    if (!src1_host || !ids_host || !diag_acc_f64 || !counts_acc) return false;
    if (K <= 0 || src1_ne1 <= 0 || n_top_k <= 0 || n_tok <= 0 || n_experts <= 0) return false;

    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row_ids = ids_host + t * ids_nb1_i;
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = row_ids[rk];
            if (ex < 0 || ex >= n_experts) continue;
            const int64_t i11 = rk % src1_ne1;
            const float * x = src1_host + i11 * src1_nb1_f + t * src1_nb2_f;
            double * dst = diag_acc_f64 + (size_t) ex * (size_t) K;
            counts_acc[ex] += 1u;
            for (int64_t k = 0; k < K; ++k) {
                const double v = (double) x[k];
                dst[k] += v * v;
            }
        }
    }
    return true;
}

bool amp_cal_cpu_moe_small_k_full(
        const float * src1_host,
        const int32_t * ids_host,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * pooled_triu_acc_f64,
        double * expert_triu_acc_f64,
        uint64_t * counts_acc) {
    if (!src1_host || !ids_host || !pooled_triu_acc_f64 || !expert_triu_acc_f64 || !counts_acc) return false;
    if (K <= 0 || src1_ne1 <= 0 || n_top_k <= 0 || n_tok <= 0 || n_experts <= 0) return false;

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row_ids = ids_host + t * ids_nb1_i;
        for (int64_t rk = 0; rk < n_top_k; ++rk) {
            const int32_t ex = row_ids[rk];
            if (ex < 0 || ex >= n_experts) continue;
            const int64_t i11 = rk % src1_ne1;
            const float * x = src1_host + i11 * src1_nb1_f + t * src1_nb2_f;
            double * e_dst = expert_triu_acc_f64 + (size_t) ex * n_tri;
            counts_acc[ex] += 1u;
            size_t pos = 0;
            for (int64_t r = 0; r < K; ++r) {
                const double vr = (double) x[r];
                const int64_t len = K - r;
                if (vr != 0.0) {
                    for (int64_t d = 0; d < len; ++d) {
                        const double prod = vr * (double) x[r + d];
                        e_dst[pos + (size_t) d] += prod;
                        pooled_triu_acc_f64[pos + (size_t) d] += prod;
                    }
                }
                pos += (size_t) len;
            }
        }
    }
    return true;
}

// =================================================================================================
// 2. Calibration Collector + Native Forward-Only Sensitivity Probe Implementation
// =================================================================================================

namespace {

struct HessAccumState {
    uint32_t              group_id    = 0;
    std::string           rep_name;
    int64_t               K           = 0;
    int64_t               n_experts   = 1;
    AmpHessKind           kind        = AMP_HESS_NONE;
    double                shared_ntok = 0.0;
    std::vector<double>   shared_triu_f64;
    std::vector<double>   diag_f64;
    std::vector<uint64_t> expert_counts;
    std::vector<double>   expert_triu_f64;
};

struct CalCallbackContext {
    enum Phase {
        PHASE_DISCOVER = 0,
        PHASE_COLLECT  = 1,
        PHASE_OFF      = 2,
    };

    Phase                                          phase = PHASE_OFF;
    GraphInspector                                 inspector;
    std::unordered_map<std::string, uint32_t>      rep_name_to_group;
    std::vector<HessAccumState>                    groups;
    std::vector<char>                              host_src1_buf;
    std::vector<char>                              host_ids_buf;
    int                                            n_threads = 0;
    bool                                           use_cuda  = false;
#ifdef GGML_USE_CUDA
    AmpCalCudaCtx *                                cuda_ctx  = nullptr;
#endif
    bool                                           had_error = false;
    std::string                                    error_msg;
    std::mutex                                     mu;
};

static bool cal_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = reinterpret_cast<CalCallbackContext *>(user_data);
    if (!ctx || ctx->phase == CalCallbackContext::PHASE_OFF) return false;

    if (ctx->phase == CalCallbackContext::PHASE_DISCOVER) {
        if (ask) {
            ctx->inspector.observe_node(t);
        }
        return false; // Zero mid-graph syncs during discovery!
    }

    // PHASE_COLLECT
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    const ggml_tensor * w = t->src[0];
    while (w && (w->view_src != nullptr || w->op == GGML_OP_VIEW || w->op == GGML_OP_RESHAPE || w->op == GGML_OP_CONT)) {
        w = w->view_src ? w->view_src : w->src[0];
    }
    if (!w) return false;

    const std::string wname = GraphInspector::canonical_tensor_name(w->name);
    auto it = ctx->rep_name_to_group.find(wname);
    if (it == ctx->rep_name_to_group.end()) {
        return false;
    }

    const ggml_tensor * src1 = t->src[1];
    if (!src1 || src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float)) {
        return false;
    }

    if (ask) {
        return true;
    }

    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->had_error) return false;

    auto & g = ctx->groups[it->second];
    const int64_t K = src1->ne[0];
    if (K != g.K) {
        return true; // Dimension mismatch (e.g. auxiliary op) -> skip safely
    }

    const bool src1_is_host = ggml_backend_buffer_is_host(src1->buffer);
    const bool src1_is_dev  = !src1_is_host;

    if (t->op == GGML_OP_MUL_MAT) {
        const int64_t n_tok = src1->ne[1] * src1->ne[2] * src1->ne[3];
        if (n_tok <= 0) return true;
        // For standard 2D activations [K, n_tok], lda = nb[1] / 4; for 3D+ flattened, copy contiguous if strided.
        const bool is_2d = (src1->ne[2] == 1 && src1->ne[3] == 1);
        const int64_t lda = (int64_t) (src1->nb[1] / sizeof(float));

        const float * x_ptr = nullptr;
        bool x_is_dev = false;
        int64_t eff_lda = lda;

        if (is_2d && (src1_is_host || (src1_is_dev && ctx->use_cuda))) {
            x_ptr    = reinterpret_cast<const float *>(src1->data);
            x_is_dev = src1_is_dev;
        } else {
            const size_t nb = ggml_nbytes(src1);
            ctx->host_src1_buf.resize(nb);
            ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
            x_ptr    = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
            x_is_dev = false;
            eff_lda  = is_2d ? lda : K;
        }

        if (g.kind == AMP_HESS_FULL_TRIU) {
            bool ok = false;
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                ok = ctx->cuda_ctx->accumulate_syrk_upper(
                    x_ptr, x_is_dev, K, n_tok, eff_lda,
                    g.shared_triu_f64.data(), g.diag_f64.data());
            } else
#endif
            {
                if (x_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    x_ptr = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                ok = amp_cal_cpu_syrk_upper(
                    x_ptr, K, n_tok, eff_lda,
                    g.shared_triu_f64.data(), g.diag_f64.data(), ctx->n_threads);
            }
            if (!ok) {
                ctx->had_error = true;
                ctx->error_msg = "SYRK accumulation failed on '" + g.rep_name + "'";
                return false;
            }
            g.shared_ntok += (double) n_tok;
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
            if (x_is_dev) {
                const size_t nb = ggml_nbytes(src1);
                ctx->host_src1_buf.resize(nb);
                ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                x_ptr = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
            }
            for (int64_t r = 0; r < n_tok; ++r) {
                const float * xr = x_ptr + (size_t) r * (size_t) eff_lda;
                for (int64_t c = 0; c < K; ++c) {
                    const double v = (double) xr[c];
                    g.diag_f64[(size_t) c] += v * v;
                }
            }
            g.expert_counts[0] += (uint64_t) n_tok;
            g.shared_ntok += (double) n_tok;
        }
    } else if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) return true;

        const int64_t n_top_k   = ids->ne[0];
        const int64_t n_tok     = ids->ne[1];
        const int64_t src1_ne1  = src1->ne[1];
        const int64_t nb1_f     = (int64_t) (src1->nb[1] / sizeof(float));
        const int64_t nb2_f     = (int64_t) (src1->nb[2] / sizeof(float));
        const int64_t ids_nb1_i = (int64_t) (ids->nb[1] / sizeof(int32_t));
        if (n_tok <= 0 || n_top_k <= 0 || src1->ne[2] != n_tok) return true;

        const bool ids_is_host = ggml_backend_buffer_is_host(ids->buffer);
        const bool ids_is_dev  = !ids_is_host;

        const float * s1_ptr = reinterpret_cast<const float *>(src1->data);
        const int32_t * id_ptr = reinterpret_cast<const int32_t *>(ids->data);

        bool ok = true;
        if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
            // 1) Shared full Hessian across tokens (when src1_ne1 == 1, each token appears once; else flatten n_tok * src1_ne1).
            const int64_t n_rows_shared = (src1_ne1 == 1) ? n_tok : (n_tok * src1_ne1);
            const int64_t lda_shared    = (src1_ne1 == 1) ? nb2_f : nb1_f;
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                if (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f) {
                    ok = ctx->cuda_ctx->accumulate_syrk_upper(
                        s1_ptr, src1_is_dev, K, n_rows_shared, lda_shared,
                        g.shared_triu_f64.data(), nullptr);
                } else {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    std::vector<float> flat((size_t) n_rows_shared * (size_t) K);
                    const float * hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                    for (int64_t tk = 0; tk < n_tok; ++tk)
                        for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                            std::memcpy(flat.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                                        hs + i11 * nb1_f + tk * nb2_f, (size_t) K * sizeof(float));
                    ok = ctx->cuda_ctx->accumulate_syrk_upper(
                        flat.data(), false, K, n_rows_shared, K,
                        g.shared_triu_f64.data(), nullptr);
                }
                if (ok) {
                    ok = ctx->cuda_ctx->accumulate_moe_diag(
                        s1_ptr, src1_is_dev, id_ptr, ids_is_dev,
                        K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data());
                }
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (src1_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                const int32_t * hi = id_ptr;
                if (ids_is_dev) {
                    const size_t nbi = ggml_nbytes(ids);
                    ctx->host_ids_buf.resize(nbi);
                    ggml_backend_tensor_get(ids, ctx->host_ids_buf.data(), 0, nbi);
                    hi = reinterpret_cast<const int32_t *>(ctx->host_ids_buf.data());
                }
                if (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f) {
                    ok = amp_cal_cpu_syrk_upper(hs, K, n_rows_shared, lda_shared, g.shared_triu_f64.data(), nullptr, ctx->n_threads);
                } else {
                    std::vector<float> flat((size_t) n_rows_shared * (size_t) K);
                    for (int64_t tk = 0; tk < n_tok; ++tk)
                        for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                            std::memcpy(flat.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                                        hs + i11 * nb1_f + tk * nb2_f, (size_t) K * sizeof(float));
                    ok = amp_cal_cpu_syrk_upper(flat.data(), K, n_rows_shared, K, g.shared_triu_f64.data(), nullptr, ctx->n_threads);
                }
                if (ok) {
                    ok = amp_cal_cpu_moe_diag(
                        hs, hi, K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data());
                }
            }
            g.shared_ntok += (double) n_rows_shared;
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                ok = ctx->cuda_ctx->accumulate_moe_small_k_full(
                    s1_ptr, src1_is_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.shared_triu_f64.data(), g.expert_triu_f64.data(), g.expert_counts.data());
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (src1_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                const int32_t * hi = id_ptr;
                if (ids_is_dev) {
                    const size_t nbi = ggml_nbytes(ids);
                    ctx->host_ids_buf.resize(nbi);
                    ggml_backend_tensor_get(ids, ctx->host_ids_buf.data(), 0, nbi);
                    hi = reinterpret_cast<const int32_t *>(ctx->host_ids_buf.data());
                }
                ok = amp_cal_cpu_moe_small_k_full(
                    hs, hi, K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.shared_triu_f64.data(), g.expert_triu_f64.data(), g.expert_counts.data());
            }
            g.shared_ntok += (double) (n_tok * n_top_k);
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                ok = ctx->cuda_ctx->accumulate_moe_diag(
                    s1_ptr, src1_is_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.diag_f64.data(), g.expert_counts.data());
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (src1_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                const int32_t * hi = id_ptr;
                if (ids_is_dev) {
                    const size_t nbi = ggml_nbytes(ids);
                    ctx->host_ids_buf.resize(nbi);
                    ggml_backend_tensor_get(ids, ctx->host_ids_buf.data(), 0, nbi);
                    hi = reinterpret_cast<const int32_t *>(ctx->host_ids_buf.data());
                }
                ok = amp_cal_cpu_moe_diag(
                    hs, hi, K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.diag_f64.data(), g.expert_counts.data());
            }
            g.shared_ntok += (double) (n_tok * n_top_k);
        }

        if (!ok) {
            ctx->had_error = true;
            ctx->error_msg = "MoE Hessian accumulation failed on '" + g.rep_name + "'";
            return false;
        }
    }

    return true;
}

// Sparse top-K log-prob record for fast forward-only KLD sensitivity probing.
struct ProbePosRef {
    static constexpr int TOPK = 64;
    int32_t ids[TOPK];
    float   probs[TOPK];
    float   logp[TOPK];
    int     n = 0;
};

static void build_sparse_ref(const float * logits, int n_vocab, ProbePosRef & out) {
    float max_l = -1e30f;
    for (int i = 0; i < n_vocab; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_l));
    }
    const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));

    // Partial top-K selection (top 64 covers >99.5% probability mass on well-calibrated LMs).
    const int K = std::min(ProbePosRef::TOPK, n_vocab);
    std::vector<int32_t> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b];
    });

    out.n = K;
    double p_sum = 0.0;
    for (int k = 0; k < K; ++k) {
        const int32_t id = idx[(size_t) k];
        const double lp = (double) logits[id] - lse;
        const double p  = std::exp(lp);
        out.ids[k]   = id;
        out.logp[k]  = (float) lp;
        out.probs[k] = (float) p;
        p_sum += p;
    }
    if (p_sum > 1e-12) {
        const float inv = (float) (1.0 / p_sum);
        for (int k = 0; k < K; ++k) out.probs[k] *= inv;
    }
}

static double eval_sparse_kld(const float * logits, int n_vocab, const ProbePosRef & ref) {
    float max_l = -1e30f;
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) return 1e6;
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_l));
    }
    const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));

    double kl = 0.0;
    for (int k = 0; k < ref.n; ++k) {
        const double p = (double) ref.probs[k];
        if (p <= 0.0) continue;
        const double lp_q = (double) logits[ref.ids[k]] - lse;
        kl += p * ((double) ref.logp[k] - lp_q);
    }
    return std::max(0.0, kl);
}

static uint64_t fnv1a_str(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= (uint64_t) c;
        h *= 1099598103934665603ULL;
    }
    return h;
}

// Inject deterministic block-RMS Gaussian quantization noise matching `rel_mse` (optionally H-tilted).
static bool perturb_tensor_bytes(
        const ggml_tensor * w,
        const std::vector<uint8_t> & clean_bytes,
        const std::vector<double> * h_diag_opt,
        double rel_mse,
        std::vector<uint8_t> & noisy_out) {
    const int64_t K = w->ne[0];
    const int64_t M_tot = w->ne[1] * w->ne[2] * w->ne[3];
    if (K <= 0 || M_tot <= 0) return false;

    const auto * traits = ggml_get_type_traits(w->type);
    const bool is_f32  = (w->type == GGML_TYPE_F32);
    const bool is_f16  = (w->type == GGML_TYPE_F16);
    const bool is_bf16 = (w->type == GGML_TYPE_BF16);
    if (!is_f32 && !is_f16 && !is_bf16 && (!traits || !traits->to_float || !traits->from_float_ref)) {
        return false;
    }

    const size_t row_bytes = ggml_row_size(w->type, K);
    if (clean_bytes.size() != (size_t) M_tot * row_bytes) return false;
    noisy_out.resize(clean_bytes.size());

    // Optional column tilt c[k] ~ (h_k / mean_h)^(-0.25), normalized to mean(c^2) == 1.
    std::vector<float> col_tilt((size_t) K, 1.0f);
    if (h_diag_opt && (int64_t) h_diag_opt->size() >= K) {
        double mean_h = 0.0;
        for (int64_t c = 0; c < K; ++c) mean_h += std::max(0.0, (*h_diag_opt)[(size_t) c]);
        mean_h /= (double) K;
        if (mean_h > 1e-20) {
            const double eps = 1e-6 * mean_h;
            double sum_c2 = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                const double h = std::max(0.0, (*h_diag_opt)[(size_t) c]);
                const double v = std::pow((h + eps) / (mean_h + eps), -0.25);
                col_tilt[(size_t) c] = (float) std::clamp(v, 0.25, 4.0);
                sum_c2 += (double) col_tilt[(size_t) c] * (double) col_tilt[(size_t) c];
            }
            const float inv_rms = (float) std::sqrt((double) K / std::max(sum_c2, 1e-12));
            for (float & v : col_tilt) v *= inv_rms;
        }
    }

    const float sigma_scale = (float) std::sqrt(std::max(rel_mse, 1e-9));
    const int64_t blk = 256;
    std::mt19937_64 rng(fnv1a_str(GraphInspector::canonical_tensor_name(w->name)) ^ 0xA5A55A5A12345678ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> row_f32((size_t) K);
    for (int64_t r = 0; r < M_tot; ++r) {
        const uint8_t * src_r = clean_bytes.data() + (size_t) r * row_bytes;
        uint8_t * dst_r       = noisy_out.data() + (size_t) r * row_bytes;

        if (is_f32) {
            std::memcpy(row_f32.data(), src_r, (size_t) K * sizeof(float));
        } else if (is_f16) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src_r), row_f32.data(), K);
        } else if (is_bf16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src_r), row_f32.data(), K);
        } else {
            traits->to_float(src_r, row_f32.data(), K);
        }

        for (int64_t b0 = 0; b0 < K; b0 += blk) {
            const int64_t b1 = std::min(K, b0 + blk);
            double sum2 = 0.0;
            for (int64_t c = b0; c < b1; ++c) sum2 += (double) row_f32[(size_t) c] * (double) row_f32[(size_t) c];
            const float rms = (float) std::sqrt(sum2 / (double) (b1 - b0));
            const float amp = sigma_scale * rms;
            if (amp > 0.0f) {
                for (int64_t c = b0; c < b1; ++c) {
                    row_f32[(size_t) c] += amp * col_tilt[(size_t) c] * nd(rng);
                }
            }
        }

        if (is_f32) {
            std::memcpy(dst_r, row_f32.data(), (size_t) K * sizeof(float));
        } else if (is_f16) {
            ggml_fp32_to_fp16_row(row_f32.data(), reinterpret_cast<ggml_fp16_t *>(dst_r), K);
        } else if (is_bf16) {
            ggml_fp32_to_bf16_row_ref(row_f32.data(), reinterpret_cast<ggml_bf16_t *>(dst_r), K);
        } else {
            traits->from_float_ref(row_f32.data(), dst_r, K);
        }
    }
    return true;
}

static int32_t estimate_auto_ngl(const std::string & model_path, uint64_t model_file_size, bool cpu_only) {
    if (cpu_only) return 0;
    size_t max_free_vram = 0;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dt = ggml_backend_dev_type(dev);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            if (free_b > max_free_vram) max_free_vram = free_b;
        }
    }
    if (max_free_vram == 0) return 0;

    // Leave >= 2.5 GiB headroom for KV cache, compute scratch, and 64 MiB cuBLAS Hessian tile buffer.
    const uint64_t headroom = 2560ULL * 1024ULL * 1024ULL;
    if (max_free_vram <= headroom) return 0;
    const uint64_t usable = max_free_vram - headroom;
    if (model_file_size <= usable) return 999;

    // Peek block_count from GGUF metadata for safe partial offload.
    int64_t n_layers = 32;
    {
        struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
        struct gguf_context * gf = gguf_init_from_file(model_path.c_str(), gp);
        if (gf) {
            std::string arch;
            const int64_t aid = gguf_find_key(gf, "general.architecture");
            if (aid >= 0 && gguf_get_kv_type(gf, aid) == GGUF_TYPE_STRING) {
                arch = gguf_get_val_str(gf, aid);
                const std::string bk = arch + ".block_count";
                const int64_t bid = gguf_find_key(gf, bk.c_str());
                if (bid >= 0 && gguf_get_kv_type(gf, bid) == GGUF_TYPE_UINT32) {
                    n_layers = (int64_t) gguf_get_val_u32(gf, bid);
                }
            }
            gguf_free(gf);
        }
    }
    const double frac = (double) usable / (double) std::max<uint64_t>(model_file_size, 1u);
    const int32_t ngl = (int32_t) std::floor(frac * (double) n_layers * 0.90);
    return std::max<int32_t>(0, std::min<int32_t>(ngl, (int32_t) n_layers));
}

} // namespace

AmpCalSummary amp_run_calibration(const AmpCalOptions & opts) {
    AmpCalSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    if (opts.model_path.empty() || opts.out_path.empty()) {
        sum.error_msg = "model_path and out_path are required";
        return sum;
    }

    AmpCalMetadata meta;
    if (!fingerprint_gguf_header(opts.model_path, meta.model_sha256, meta.model_file_size)) {
        sum.error_msg = "failed to fingerprint input GGUF '" + opts.model_path + "'";
        return sum;
    }

    // Load calibration text (user file or built-in permissive mixed corpus).
    std::string calib_text;
    if (!opts.calib_text_path.empty()) {
        std::ifstream tf(opts.calib_text_path, std::ios::binary);
        if (!tf) {
            sum.error_msg = "cannot open calibration text file '" + opts.calib_text_path + "'";
            return sum;
        }
        calib_text.assign((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        if (calib_text.size() < 256) {
            sum.error_msg = "calibration text file is too small (< 256 bytes)";
            return sum;
        }
    } else {
        // ~4.5 bytes/token average -> build ample text for requested n_tokens + probe_tokens.
        const size_t target_bytes = (size_t) std::max<int64_t>(512LL * 1024LL, (opts.n_tokens + opts.probe_tokens) * 5LL);
        calib_text = build_default_calibration_corpus(target_bytes);
    }

    llama_backend_init();

    const int32_t eff_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : estimate_auto_ngl(opts.model_path, meta.model_file_size, opts.cpu_only);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = eff_ngl;

    printf("[llama-amp-cal] Loading '%s' (%.2f GiB, ngl=%d, mode=%s)...\n",
           opts.model_path.c_str(),
           (double) meta.model_file_size / (1024.0 * 1024.0 * 1024.0),
           eff_ngl,
           opts.cpu_only ? "cpu-only" : "cuda+auto");

    llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
    if (!model) {
        sum.error_msg = "llama_model_load_from_file failed for '" + opts.model_path + "'";
        return sum;
    }

    char arch_buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        meta.arch = arch_buf;
    } else {
        meta.arch = "unknown";
    }
    meta.n_layers = (uint32_t) std::max<int32_t>(0, llama_model_n_layer(model));

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(vocab, calib_text, /*add_special=*/false, /*parse_special=*/false);
    if ((int64_t) tokens.size() < std::max<int64_t>(64, opts.chunk_size)) {
        llama_model_free(model);
        sum.error_msg = "calibration text tokenized to too few tokens (" + std::to_string(tokens.size()) + ")";
        return sum;
    }
    // If a short user text was provided, tile it cleanly up to requested n_tokens.
    const int64_t min_needed = std::max<int64_t>(opts.n_tokens, opts.run_probe ? opts.probe_tokens : 0);
    if ((int64_t) tokens.size() < min_needed) {
        const size_t base_n = tokens.size();
        tokens.reserve((size_t) min_needed);
        while ((int64_t) tokens.size() < min_needed) {
            const size_t copy_n = std::min(base_n, (size_t) min_needed - tokens.size());
            tokens.insert(tokens.end(), tokens.begin(), tokens.begin() + (ptrdiff_t) copy_n);
        }
    }

    CalCallbackContext cb_ctx;
    cb_ctx.n_threads = (opts.n_threads > 0) ? opts.n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);

#ifdef GGML_USE_CUDA
    AmpCalCudaCtx cuda_ctx;
    if (!opts.cpu_only) {
        std::string cu_err;
        if (cuda_ctx.init(-1, &cu_err)) {
            cb_ctx.use_cuda = true;
            cb_ctx.cuda_ctx = &cuda_ctx;
        } else {
            printf("[llama-amp-cal] CUDA unavailable (%s); falling back to multi-threaded CPU\n", cu_err.c_str());
        }
    }
#endif

    const int32_t chunk_sz = std::max<int32_t>(32, opts.chunk_size);
    const int32_t ctx_sz   = std::max<int32_t>(chunk_sz, opts.run_probe ? opts.probe_chunk : chunk_sz);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) ctx_sz;
    cparams.n_batch           = (uint32_t) ctx_sz;
    cparams.n_ubatch          = (uint32_t) ctx_sz;
    cparams.n_threads         = cb_ctx.n_threads;
    cparams.n_threads_batch   = cb_ctx.n_threads;
    cparams.cb_eval           = cal_eval_callback;
    cparams.cb_eval_user_data = &cb_ctx;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        llama_model_free(model);
        sum.error_msg = "llama_init_from_model failed";
        return sum;
    }

    common_batch batch(lctx);
    const llama_token bos = llama_vocab_bos(vocab);

    // ---------------------------------------------------------------------------------------------
    // Pass 0: Fast 32-token Graph Topology Discovery (zero mid-graph syncs!)
    // ---------------------------------------------------------------------------------------------
    cb_ctx.phase = CalCallbackContext::PHASE_DISCOVER;
    cb_ctx.inspector.reset();
    llama_memory_clear(llama_get_memory(lctx), true);
    batch.clear();
    const int32_t disc_n = std::min<int32_t>(32, (int32_t) tokens.size());
    for (int32_t k = 0; k < disc_n; ++k) {
        const llama_token tk = (k == 0 && bos >= 0) ? bos : tokens[(size_t) k];
        batch.add(tk, k, 0, /*output=*/true); // output=true ensures output.weight is included in graph!
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        llama_free(lctx);
        llama_model_free(model);
        sum.error_msg = "Pass 0 graph discovery forward pass failed";
        return sum;
    }
    llama_synchronize(lctx);

    meta.topology = cb_ctx.inspector.finalize();

    // Allocate Hessian accumulators (one per deduplicated group_id, choosing dense vs tiered MoE automatically).
    uint32_t max_gid = 0;
    for (const auto & tr : meta.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX && tr.hess_group_id >= max_gid) {
            max_gid = tr.hess_group_id + 1u;
        }
    }
    cb_ctx.groups.resize(max_gid);
    std::vector<uint8_t> group_inited(max_gid, 0);

    size_t total_acc_bytes = 0;
    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || group_inited[gid]) continue;
        group_inited[gid] = 1;

        auto & g = cb_ctx.groups[gid];
        g.group_id  = gid;
        g.rep_name  = tr.name;
        g.K         = tr.ne[0];
        g.n_experts = tr.is_moe_3d ? tr.ne[2] : 1;

        const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
        if (opts.compact_cal || g.K > opts.max_full_k) {
            g.kind = AMP_HESS_DIAG_ONLY;
            g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
            total_acc_bytes += g.diag_f64.size() * sizeof(double);
        } else if (g.n_experts == 1) {
            g.kind = AMP_HESS_FULL_TRIU;
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.diag_f64.assign((size_t) g.K, 0.0);
            total_acc_bytes += (n_tri + (size_t) g.K) * sizeof(double);
        } else if (g.K <= opts.moe_small_k_cap) {
            // MoE small-K (e.g. ffn_down_exps K=512..1024): per-expert full H + pooled H!
            g.kind = AMP_HESS_MOE_PER_EXPERT_FULL;
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.expert_triu_f64.assign((size_t) g.n_experts * n_tri, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
            total_acc_bytes += (size_t) (g.n_experts + 1) * n_tri * sizeof(double);
        } else {
            // MoE larger K (e.g. ffn_gate/up_exps K=2048..4096): shared full H + per-expert diag + counts!
            g.kind = AMP_HESS_MOE_SHARED_PLUS_DIAG;
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
            total_acc_bytes += (n_tri + g.diag_f64.size()) * sizeof(double);
        }
        cb_ctx.rep_name_to_group[g.rep_name] = gid;
    }

    printf("[llama-amp-cal] Discovered arch='%s': %zu linear tensors -> %u unique Hessian groups "
           "| %zu PIS norms | %zu SwiGLU triplets | %zu head-norm folds (acc RAM %.2f GiB)\n",
           meta.arch.c_str(),
           meta.topology.tensors.size(),
           max_gid,
           meta.topology.pis_groups.size(),
           meta.topology.swiglu_triplets.size(),
           meta.topology.head_norm_folds.size(),
           (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0));

    // ---------------------------------------------------------------------------------------------
    // Pass 1: Hessian & MoE Routing Calibration Chunks
    // ---------------------------------------------------------------------------------------------
    cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;
    const int64_t n_chunks = std::max<int64_t>(1, opts.n_tokens / chunk_sz);
    uint64_t total_toks = 0;

    for (int64_t ci = 0; ci < n_chunks; ++ci) {
        const size_t start = (size_t) (ci * chunk_sz);
        if (start + (size_t) chunk_sz > tokens.size()) break;

        llama_memory_clear(llama_get_memory(lctx), true);
        batch.clear();
        for (int32_t k = 0; k < chunk_sz; ++k) {
            const llama_token tk = (k == 0 && bos >= 0) ? bos : tokens[start + (size_t) k];
            batch.add(tk, k, 0, /*output=*/true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || cb_ctx.had_error) {
            sum.error_msg = cb_ctx.had_error ? cb_ctx.error_msg : "calibration forward pass failed at chunk " + std::to_string(ci);
            llama_free(lctx);
            llama_model_free(model);
            return sum;
        }
        total_toks += (uint64_t) chunk_sz;

        if (opts.verbose || ci == 0 || ((ci + 1) % 8 == 0) || (ci + 1 == n_chunks)) {
            printf("[llama-amp-cal] Chunk %lld/%lld (%llu tokens collected)\n",
                   (long long) (ci + 1), (long long) n_chunks, (unsigned long long) total_toks);
            fflush(stdout);
        }
    }

    meta.n_tokens_cal = total_toks;
    meta.n_chunks     = (uint32_t) n_chunks;

    // Normalize FP64 accumulators by token counts into final means.
    for (auto & g : cb_ctx.groups) {
        if (g.kind == AMP_HESS_NONE) continue;
        if (g.kind == AMP_HESS_FULL_TRIU && g.shared_ntok > 0.0) {
            const double inv = 1.0 / g.shared_ntok;
            for (double & v : g.shared_triu_f64) v *= inv;
            for (double & v : g.diag_f64)        v *= inv;
        } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
            if (g.shared_ntok > 0.0) {
                const double inv = 1.0 / g.shared_ntok;
                for (double & v : g.shared_triu_f64) v *= inv;
            }
            for (int64_t e = 0; e < g.n_experts; ++e) {
                const uint64_t cnt = g.expert_counts[(size_t) e];
                if (cnt == 0) continue;
                const double inv = 1.0 / (double) cnt;
                double * d = g.diag_f64.data() + (size_t) e * (size_t) g.K;
                for (int64_t c = 0; c < g.K; ++c) d[c] *= inv;
            }
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
            const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
            if (g.shared_ntok > 0.0) {
                const double inv = 1.0 / g.shared_ntok;
                for (double & v : g.shared_triu_f64) v *= inv;
            }
            for (int64_t e = 0; e < g.n_experts; ++e) {
                const uint64_t cnt = g.expert_counts[(size_t) e];
                if (cnt == 0) continue;
                const double inv = 1.0 / (double) cnt;
                double * et = g.expert_triu_f64.data() + (size_t) e * n_tri;
                for (size_t i = 0; i < n_tri; ++i) et[i] *= inv;
            }
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
            for (int64_t e = 0; e < g.n_experts; ++e) {
                const uint64_t cnt = g.expert_counts[(size_t) e];
                if (cnt == 0) continue;
                const double inv = 1.0 / (double) cnt;
                double * d = g.diag_f64.data() + (size_t) e * (size_t) g.K;
                for (int64_t c = 0; c < g.K; ++c) d[c] *= inv;
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Pass 2: Fast Native Forward-Only Sensitivity Probe (--probe)
    // ---------------------------------------------------------------------------------------------
    cb_ctx.phase = CalCallbackContext::PHASE_OFF;
    if (opts.run_probe && opts.probe_tokens > 0) {
        const int32_t p_chunk  = std::max<int32_t>(32, std::min<int32_t>(opts.probe_chunk, ctx_sz));
        const int32_t p_stride = std::max<int32_t>(1, opts.probe_stride);
        const int64_t p_chunks = std::max<int64_t>(1, opts.probe_tokens / p_chunk);
        const int n_vocab = llama_vocab_n_tokens(vocab);

        auto run_probe_pass = [&](std::vector<ProbePosRef> * refs_out, const std::vector<ProbePosRef> * refs_in, double * kld_out) -> bool {
            double kld_sum = 0.0;
            size_t ref_idx = 0;
            for (int64_t ci = 0; ci < p_chunks; ++ci) {
                const size_t start = (size_t) (ci * p_chunk);
                if (start + (size_t) p_chunk > tokens.size()) break;
                llama_memory_clear(llama_get_memory(lctx), true);
                batch.clear();
                std::vector<int32_t> scored_pos;
                for (int32_t k = 0; k < p_chunk; ++k) {
                    const bool score = (k % p_stride == 0);
                    const llama_token tk = (k == 0 && bos >= 0) ? bos : tokens[start + (size_t) k];
                    batch.add(tk, k, 0, /*output=*/score);
                    if (score) scored_pos.push_back(k);
                }
                if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
                for (int32_t pos_i : scored_pos) {
                    const float * logits = llama_get_logits_ith(lctx, pos_i);
                    if (!logits) return false;
                    if (refs_out) {
                        ProbePosRef ref;
                        build_sparse_ref(logits, n_vocab, ref);
                        refs_out->push_back(ref);
                    } else if (refs_in && ref_idx < refs_in->size()) {
                        kld_sum += eval_sparse_kld(logits, n_vocab, (*refs_in)[ref_idx]);
                    }
                    ++ref_idx;
                }
            }
            if (kld_out) {
                *kld_out = (ref_idx > 0) ? (kld_sum / (double) ref_idx) : 0.0;
            }
            return true;
        };

        std::vector<ProbePosRef> base_refs;
        if (!run_probe_pass(&base_refs, nullptr, nullptr) || base_refs.empty()) {
            printf("[llama-amp-cal] WARNING: baseline probe pass failed; continuing without probe table\n");
        } else {
            // Select candidate non-embedding, non-structural tensors to probe.
            std::vector<size_t> cand_indices;
            for (size_t ti = 0; ti < meta.topology.tensors.size(); ++ti) {
                const auto & tr = meta.topology.tensors[ti];
                if (tr.role_flags & (AMP_ROLE_EMBED | AMP_ROLE_STRUCTURAL)) continue;
                cand_indices.push_back(ti);
            }
            const size_t total_cands = cand_indices.size();
            const size_t step = (opts.probe_max_count > 0 && total_cands > (size_t) opts.probe_max_count)
                ? std::max<size_t>(1, total_cands / (size_t) opts.probe_max_count)
                : 1;

            printf("[llama-amp-cal] Probing sensitivity on %zu/%zu tensors (%zu scored positions, rel_mse=%.4f)...\n",
                   (total_cands + step - 1) / step, total_cands, base_refs.size(), opts.probe_rel_mse);

            const auto & live_map = cb_ctx.inspector.live_weights();
            std::vector<uint8_t> clean_bytes, noisy_bytes;
            size_t done_probes = 0;

            for (size_t idx = 0; idx < cand_indices.size(); idx += step) {
                const auto & tr = meta.topology.tensors[cand_indices[idx]];
                auto lit = live_map.find(tr.name);
                if (lit == live_map.end() || !lit->second) continue;
                auto * w = const_cast<ggml_tensor *>(lit->second);
                const size_t nb = ggml_nbytes(w);
                if (nb == 0 || !w->buffer) continue;

                clean_bytes.resize(nb);
                ggml_backend_tensor_get(w, clean_bytes.data(), 0, nb);

                const std::vector<double> * h_diag_ptr = nullptr;
                if (tr.hess_group_id < cb_ctx.groups.size() && !cb_ctx.groups[tr.hess_group_id].diag_f64.empty()) {
                    h_diag_ptr = &cb_ctx.groups[tr.hess_group_id].diag_f64;
                }

                if (!perturb_tensor_bytes(w, clean_bytes, h_diag_ptr, opts.probe_rel_mse, noisy_bytes)) {
                    continue;
                }

                double delta_kld = 0.0;
                bool probe_ok = false;
                const bool is_host = ggml_backend_buffer_is_host(w->buffer);
                if (!is_host) {
                    // GPU-resident tensor: writable via ggml_backend_tensor_set directly!
                    ggml_backend_tensor_set(w, noisy_bytes.data(), 0, nb);
                    probe_ok = run_probe_pass(nullptr, &base_refs, &delta_kld);
                    ggml_backend_tensor_set(w, clean_bytes.data(), 0, nb);
                } else {
                    // Host tensor (potentially read-only mmap): swap w->data safely via RAII guard!
                    void * saved_ptr = w->data;
                    w->data = noisy_bytes.data();
                    probe_ok = run_probe_pass(nullptr, &base_refs, &delta_kld);
                    w->data = saved_ptr;
                }

                if (probe_ok && std::isfinite(delta_kld)) {
                    AmpProbeRecord pr;
                    pr.tensor_name   = tr.name;
                    pr.probe_rel_mse = opts.probe_rel_mse;
                    pr.delta_kld     = std::max(1e-9, delta_kld);
                    pr.probe_tokens  = (uint64_t) base_refs.size();
                    pr.layer_idx     = tr.layer_idx;
                    pr.is_measured   = 1u;
                    meta.probes.push_back(std::move(pr));
                    ++done_probes;
                    if (opts.verbose || (done_probes % 32 == 0)) {
                        printf("[llama-amp-cal]   probe %zu: %-38s delta_KLD=%.6f\n",
                               done_probes, tr.name.c_str(), delta_kld);
                        fflush(stdout);
                    }
                }
            }
        }
    }

    llama_free(lctx);
    llama_model_free(model);

    // ---------------------------------------------------------------------------------------------
    // Pass 3: Stream All Normalized Hessian Groups + Metadata Atomically to `.ampcal`
    // ---------------------------------------------------------------------------------------------
    AmpCalWriter writer;
    std::string io_err;
    if (!writer.open(opts.out_path, meta, &io_err)) {
        sum.error_msg = io_err;
        return sum;
    }

    uint32_t written_groups = 0;
    for (auto & g : cb_ctx.groups) {
        if (g.kind == AMP_HESS_NONE) continue;

        AmpHessGroupData out_g;
        out_g.group_id    = g.group_id;
        out_g.rep_name    = g.rep_name;
        out_g.K           = g.K;
        out_g.n_experts   = g.n_experts;
        out_g.kind        = g.kind;
        out_g.shared_ntok = g.shared_ntok;

        if (!g.shared_triu_f64.empty()) {
            out_g.shared_triu_f32.resize(g.shared_triu_f64.size());
            for (size_t i = 0; i < g.shared_triu_f64.size(); ++i) {
                out_g.shared_triu_f32[i] = (float) g.shared_triu_f64[i];
            }
        }
        out_g.diag_f64      = std::move(g.diag_f64);
        out_g.expert_counts = std::move(g.expert_counts);
        if (!g.expert_triu_f64.empty()) {
            out_g.expert_triu_f32.resize(g.expert_triu_f64.size());
            for (size_t i = 0; i < g.expert_triu_f64.size(); ++i) {
                out_g.expert_triu_f32[i] = (float) g.expert_triu_f64[i];
            }
        }

        if (!writer.write_hess_group(out_g, &io_err)) {
            sum.error_msg = io_err;
            return sum;
        }
        // Release host accumulator memory immediately after streaming each group!
        g.shared_triu_f64.clear(); g.shared_triu_f64.shrink_to_fit();
        g.expert_triu_f64.clear(); g.expert_triu_f64.shrink_to_fit();
        ++written_groups;
    }

    if (!writer.finalize(meta, &io_err)) {
        sum.error_msg = io_err;
        return sum;
    }

    const auto t1 = std::chrono::steady_clock::now();
    sum.ok               = true;
    sum.arch             = meta.arch;
    sum.tokens_processed = total_toks;
    sum.n_tensors        = (uint32_t) meta.topology.tensors.size();
    sum.n_hess_groups    = written_groups;
    sum.n_pis_groups     = (uint32_t) meta.topology.pis_groups.size();
    sum.n_swiglu_trips   = (uint32_t) meta.topology.swiglu_triplets.size();
    sum.n_head_folds     = (uint32_t) meta.topology.head_norm_folds.size();
    sum.n_probes         = (uint32_t) meta.probes.size();
    sum.elapsed_sec      = std::chrono::duration<double>(t1 - t0).count();
    return sum;
}

} // namespace amp
