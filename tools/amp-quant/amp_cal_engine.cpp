#include "amp_cal_engine.h"
#include "amp_cal_cuda.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_portability.h"
#include "kld-topk.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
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
    int nt = (n_threads > 0) ? std::min(n_threads, hw) : std::min(8, hw);
    if (nt <= 1 || K < 128) nt = 1;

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

bool amp_cal_gather_strided_f32(
        const char * src_bytes,
        size_t src_nbytes,
        int64_t K,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3,
        size_t nb0,
        size_t nb1,
        size_t nb2,
        size_t nb3,
        std::vector<float> & out_contig) {
    if (!src_bytes || K <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) return false;
    size_t n_rows = 0;
    if (!safe_mul_size((size_t) ne1, (size_t) ne2, n_rows)) return false;
    if (!safe_mul_size(n_rows, (size_t) ne3, n_rows)) return false;
    size_t total_f = 0;
    if (!safe_mul_size(n_rows, (size_t) K, total_f)) return false;

    const size_t max_off =
        (size_t) (ne3 - 1) * nb3 +
        (size_t) (ne2 - 1) * nb2 +
        (size_t) (ne1 - 1) * nb1 +
        (size_t) (K   - 1) * nb0 +
        sizeof(float);
    if (max_off > src_nbytes) return false;

    out_contig.resize(total_f);
    float * dst = out_contig.data();
    const bool row_contig = (nb0 == sizeof(float));
    size_t row_idx = 0;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        const size_t off3 = (size_t) i3 * nb3;
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const size_t off2 = off3 + (size_t) i2 * nb2;
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const char * row_ptr = src_bytes + off2 + (size_t) i1 * nb1;
                float * dst_row = dst + row_idx * (size_t) K;
                if (row_contig) {
                    std::memcpy(dst_row, row_ptr, (size_t) K * sizeof(float));
                } else {
                    for (int64_t i0 = 0; i0 < K; ++i0) {
                        float v = 0.0f;
                        std::memcpy(&v, row_ptr + (size_t) i0 * nb0, sizeof(float));
                        dst_row[i0] = v;
                    }
                }
                ++row_idx;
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
    std::vector<uint64_t> raw_expert_counts;
    std::vector<double>   expert_triu_f64;
    uint8_t               has_gate_mass = 0;   // v4: per-expert sum / sum of squares of the final router gate weights
    std::vector<double>   gate_sum;
    std::vector<double>   gate_sq;
};

// Router gate mass of one MoE layer, captured at the "ffn_moe_weighted-<il>" multiply (final normalised + scaled weights,
// ORIGINAL expert ids). Shared by all projection groups of the layer.
struct GateLayerAcc {
    int64_t               n_expert = 0;
    uint64_t              events   = 0;   // routed (token, slot) events captured
    std::vector<uint64_t> hits;
    std::vector<double>   sum;
    std::vector<double>   sq;
};
struct RouteIdStash {
    int64_t               n_used = 0, n_tok = 0, n_expert = 0;
    std::vector<int32_t>  ids;            // [n_tok][n_used], host copy taken when the expert matmul ran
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
    std::vector<float>                             host_contig_f32;
    std::vector<float>                             host_weighted_f32;
    bool                                           weighting_active     = false;
    const std::vector<float> *                     cur_batch_sqrt_w     = nullptr;
    double                                         cur_batch_w_sum      = 0.0;
    bool                                           cur_batch_has_w      = false;
    const std::vector<float> *                     cur_batch_out_sqrt_w = nullptr;
    double                                         cur_batch_out_w_sum  = 0.0;
    bool                                           cur_batch_out_has_w  = false;
    std::vector<std::vector<double>>               group_expert_w_sums;  // per-group per-expert float64 weight sums when weighting_active
    std::vector<std::vector<double>>               group_expert_w2_sums; // per-group per-expert float64 weight^2 sums (for Kish n_eff)
    uint64_t                                       unmatched_weight_ops = 0;
    std::map<int, GateLayerAcc>                    gate_layers;
    std::map<int, RouteIdStash>                    id_stash;
    std::map<int, int64_t>                         layer_n_expert;
    std::set<int>                                  moe_layers_active;     // layers with at least one accumulating routed group
    uint64_t                                       gate_unmatched = 0;    // weighted multiplies of an active layer with no / mismatching ids
    uint64_t                                       gate_nonfinite = 0;
    int                                            n_threads = 0;
    bool                                           use_cuda  = false;
#ifdef GGML_USE_CUDA
    AmpCalCudaCtx *                                cuda_ctx  = nullptr;
#endif
    bool                                           had_error = false;
    std::string                                    error_msg;
    std::mutex                                     mu;
};

static bool cal_eval_callback_impl(struct ggml_tensor * t, bool ask, void * user_data);

// AMP_CAL_TIMERS=1: split wall time into callback body vs the rest (scheduler sync, graph compute). Diagnostic only; off = zero cost beyond one static bool.
// Buckets: 0 ask phase, 1 router gate capture, 2+AmpHessKind data phase (2 none, 3 FULL_TRIU, 4 MOE_SHARED_PLUS_DIAG, 5 MOE_PER_EXPERT_FULL, 6 DIAG_ONLY), 7 other.
static thread_local int g_tl_kind = -1;
struct CalTimers {
    double   sec[8] = {};
    uint64_t n[8]   = {};
    std::chrono::steady_clock::time_point first{}, last{};
    bool     any = false;
    ~CalTimers() {
        if (!any) return;
        static const char * nm[8] = {"ask", "gate-capture", "no-group", "FULL_TRIU", "MOE_SHARED+DIAG", "MOE_PER_EXPERT_FULL", "DIAG_ONLY", "other"};
        const double wall = std::chrono::duration<double>(last - first).count();
        double cb = 0; for (double s : sec) cb += s;
        printf("[amp-cal-timers] wall(first..last callback) %.1f s | callback body %.1f s (%.0f%%)\n", wall, cb, wall > 0 ? 100.0 * cb / wall : 0.0);
        for (int i = 0; i < 8; ++i) {
            if (n[i]) printf("[amp-cal-timers]   %-20s %8.1f s  n=%llu  %.1f ms/call\n", nm[i], sec[i], (unsigned long long) n[i], 1000.0 * sec[i] / (double) n[i]);
        }
    }
};
static CalTimers g_cal_timers;

static bool cal_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    static const bool on = std::getenv("AMP_CAL_TIMERS") != nullptr;
    if (!on) return cal_eval_callback_impl(t, ask, user_data);
    const auto t0 = std::chrono::steady_clock::now();
    if (!g_cal_timers.any) { g_cal_timers.any = true; g_cal_timers.first = t0; }
    g_tl_kind = -1;
    const bool r = cal_eval_callback_impl(t, ask, user_data);
    const auto t1 = std::chrono::steady_clock::now();
    const bool gate = std::strncmp(t->name, "ffn_moe_topk-", 13) == 0 || std::strncmp(t->name, "ffn_moe_weighted-", 17) == 0;
    const int k = ask ? 0 : gate ? 1 : (g_tl_kind >= 0 ? 2 + g_tl_kind : 7);
    g_cal_timers.sec[k] += std::chrono::duration<double>(t1 - t0).count();
    g_cal_timers.n[k]++;
    g_cal_timers.last = t1;
    return r;
}

static bool cal_eval_callback_impl(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = reinterpret_cast<CalCallbackContext *>(user_data);
    if (!ctx || ctx->phase == CalCallbackContext::PHASE_OFF) return false;

    if (ctx->phase == CalCallbackContext::PHASE_DISCOVER) {
        if (ask) {
            ctx->inspector.observe_node(t);
        }
        return false; // Zero mid-graph syncs during discovery!
    }

    // PHASE_COLLECT
    // Router ids are taken where the router produces them ("ffn_moe_topk-<il>"), which is before BOTH weighting orders: the weights are applied after
    // the expert FFN in most archs but before it in llama4, so stashing at the expert matmul would pair weights with the wrong (or stale) ids.
    if (std::strncmp(t->name, "ffn_moe_topk-", 13) == 0) {
        char * tend = nullptr;
        const long til = std::strtol(t->name + 13, &tend, 10);
        if (tend == t->name + 13 || (*tend != '\0' && *tend != ' ')) return false;
        if (!ctx->moe_layers_active.count((int) til)) return false;
        if (ask) return true;
        if (t->type != GGML_TYPE_I32 || !t->buffer || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1) return true;
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::vector<char> idb(ggml_nbytes(t));
        ggml_backend_tensor_get(t, idb.data(), 0, idb.size());
        RouteIdStash & st = ctx->id_stash[(int) til];   // overwritten by every batch: a stale entry can never survive into the next one
        st.n_used = t->ne[0]; st.n_tok = t->ne[1]; st.n_expert = ctx->layer_n_expert[(int) til];
        st.ids.resize((size_t) (st.n_used * st.n_tok));
        for (int64_t tk = 0; tk < st.n_tok; ++tk)
            for (int64_t k = 0; k < st.n_used; ++k)
                std::memcpy(&st.ids[(size_t) (tk * st.n_used + k)], idb.data() + (size_t) tk * t->nb[1] + (size_t) k * t->nb[0], sizeof(int32_t));
        return true;
    }
    if (t->op == GGML_OP_MUL && std::strncmp(t->name, "ffn_moe_weighted-", 17) == 0) {
        char * end = nullptr;
        const long il = std::strtol(t->name + 17, &end, 10);
        if (end == t->name + 17 || (*end != '\0' && *end != ' ')) return false;
        if (ask) return true;
        std::lock_guard<std::mutex> lock(ctx->mu);
        if (!ctx->moe_layers_active.count((int) il)) return true; // layer outside the calibrated range
        auto sit = ctx->id_stash.find((int) il);
        const ggml_tensor * wt = (t->src[1] && t->src[1]->ne[0] == 1) ? t->src[1] : ((t->src[0] && t->src[0]->ne[0] == 1) ? t->src[0] : nullptr);
        if (sit == ctx->id_stash.end() || !wt || wt->type != GGML_TYPE_F32 || !wt->buffer ||
            wt->ne[1] != sit->second.n_used || wt->ne[2] != sit->second.n_tok || wt->ne[3] != 1) {
            ++ctx->gate_unmatched;
            if (sit != ctx->id_stash.end()) ctx->id_stash.erase(sit);
            return true;
        }
        RouteIdStash & st = sit->second;
        const size_t nbw = ggml_nbytes(wt);
        std::vector<char> wbuf(nbw);
        ggml_backend_tensor_get(wt, wbuf.data(), 0, nbw);
        GateLayerAcc & ga = ctx->gate_layers[(int) il];
        if (ga.n_expert == 0) {
            ga.n_expert = st.n_expert;
            ga.hits.assign((size_t) st.n_expert, 0u);
            ga.sum.assign((size_t) st.n_expert, 0.0);
            ga.sq.assign((size_t) st.n_expert, 0.0);
        }
        if (ga.n_expert != st.n_expert) {
            ++ctx->gate_unmatched;
        } else {
            for (int64_t tk = 0; tk < st.n_tok; ++tk) {
                for (int64_t k = 0; k < st.n_used; ++k) {
                    const int32_t id = st.ids[(size_t) (tk * st.n_used + k)];
                    float wv = 0.0f;
                    std::memcpy(&wv, wbuf.data() + (size_t) k * wt->nb[1] + (size_t) tk * wt->nb[2], sizeof(float));
                    if (id < 0 || id >= (int32_t) ga.n_expert) continue;
                    if (!std::isfinite(wv)) { ++ctx->gate_nonfinite; continue; }
                    ga.hits[(size_t) id] += 1u;
                    ga.sum[(size_t) id]  += (double) wv;
                    ga.sq[(size_t) id]   += (double) wv * (double) wv;
                    ga.events            += 1u;
                }
            }
        }
        ctx->id_stash.erase(sit);
        return true;
    }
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
    if (!src1 || src1->type != GGML_TYPE_F32 || !src1->buffer) {
        return false;
    }

    if (ask) {
        return true;
    }

    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->had_error) return false;

    auto & g = ctx->groups[it->second];
    g_tl_kind = (int) g.kind;
    const int64_t K = src1->ne[0];
    if (K != g.K) {
        return true; // Dimension mismatch (e.g. auxiliary op) -> skip safely
    }

    const bool src1_is_host = ggml_backend_buffer_is_host(src1->buffer);
    const bool src1_is_dev  = !src1_is_host;

    if (t->op == GGML_OP_MUL_MAT) {
        const int64_t n_tok = src1->ne[1] * src1->ne[2] * src1->ne[3];
        if (n_tok <= 0) return true;

        // B3: Direct strided pointer is ONLY valid when rows are contiguous floats, nb[1] is float-aligned >= K*4,
        // and higher dims (ne[2], ne[3]) are strictly packed with no inter-plane stride gaps.
        const bool row_stride_ok = (src1->nb[0] == sizeof(float)) &&
                                   (src1->nb[1] >= (size_t) K * sizeof(float)) &&
                                   ((src1->nb[1] % sizeof(float)) == 0);
        const bool dim2_ok = (src1->ne[2] == 1) || (src1->nb[2] == (size_t) src1->ne[1] * src1->nb[1]);
        const bool dim3_ok = (src1->ne[3] == 1) || (src1->nb[3] == (size_t) src1->ne[2] * src1->nb[2]);
        const bool flat_strided_ok = row_stride_ok && dim2_ok && dim3_ok;

        const float * x_ptr = nullptr;
        bool x_is_dev = false;
        int64_t eff_lda = K;

        if (flat_strided_ok && (src1_is_host || (src1_is_dev && ctx->use_cuda))) {
            x_ptr    = reinterpret_cast<const float *>(src1->data);
            x_is_dev = src1_is_dev;
            eff_lda  = (int64_t) (src1->nb[1] / sizeof(float));
        } else {
            const size_t nb = ggml_nbytes(src1);
            const char * raw_host = nullptr;
            if (src1_is_host) {
                raw_host = reinterpret_cast<const char *>(src1->data);
            } else {
                ctx->host_src1_buf.resize(nb);
                ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                raw_host = ctx->host_src1_buf.data();
            }
            if (flat_strided_ok) {
                x_ptr    = reinterpret_cast<const float *>(raw_host);
                x_is_dev = false;
                eff_lda  = (int64_t) (src1->nb[1] / sizeof(float));
            } else {
                // Arbitrarily strided / permuted / transposed view (e.g. DeepSeek MLA): gather exact rows!
                if (!amp_cal_gather_strided_f32(
                        raw_host, nb, K, src1->ne[1], src1->ne[2], src1->ne[3],
                        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                        ctx->host_contig_f32)) {
                    ctx->had_error = true;
                    ctx->error_msg = "non-contiguous src1 gather failed on '" + g.rep_name + "'";
                    return false;
                }
                x_ptr    = ctx->host_contig_f32.data();
                x_is_dev = false;
                eff_lda  = K;
            }
        }

        const std::vector<float> * sel_sqrt_w = nullptr;
        double sel_w_sum = (double) n_tok;
        bool   sel_has_w = false;
        if (ctx->weighting_active) {
            if (ctx->cur_batch_sqrt_w && (int64_t) ctx->cur_batch_sqrt_w->size() == n_tok) {
                sel_sqrt_w = ctx->cur_batch_sqrt_w;
                sel_w_sum  = ctx->cur_batch_w_sum;
                sel_has_w  = ctx->cur_batch_has_w;
            } else if (ctx->cur_batch_out_sqrt_w && (int64_t) ctx->cur_batch_out_sqrt_w->size() == n_tok) {
                sel_sqrt_w = ctx->cur_batch_out_sqrt_w;
                sel_w_sum  = ctx->cur_batch_out_w_sum;
                sel_has_w  = ctx->cur_batch_out_has_w;
            } else {
                ++ctx->unmatched_weight_ops;
            }
        }
        const bool apply_tok_w = (sel_sqrt_w != nullptr && sel_has_w);
        if (apply_tok_w) {
            if (x_is_dev) {
                const size_t nb = ggml_nbytes(src1);
                ctx->host_src1_buf.resize(nb);
                ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                x_ptr    = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                x_is_dev = false;
            }
            ctx->host_weighted_f32.resize((size_t) n_tok * (size_t) K);
            const float * sw = sel_sqrt_w->data();
            for (int64_t r = 0; r < n_tok; ++r) {
                const float s = sw[r];
                const float * sr = x_ptr + (size_t) r * (size_t) eff_lda;
                float * dr = ctx->host_weighted_f32.data() + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) dr[c] = sr[c] * s;
            }
            x_ptr    = ctx->host_weighted_f32.data();
            x_is_dev = false;
            eff_lda  = K;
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
            g.shared_ntok += sel_w_sum;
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
            if (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && !ctx->group_expert_w_sums[it->second].empty()) {
                ctx->group_expert_w_sums[it->second][0] += sel_w_sum;
            }
            g.shared_ntok += sel_w_sum;
        }
    } else if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        if (!ids || !ids->buffer || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            (ids->nb[1] % sizeof(int32_t)) != 0) {
            return true;
        }

        const int64_t n_top_k   = ids->ne[0];
        const int64_t n_tok     = ids->ne[1];
        const int64_t src1_ne1  = src1->ne[1];
        const int64_t ids_nb1_i = (int64_t) (ids->nb[1] / sizeof(int32_t));
        if (n_tok <= 0 || n_top_k <= 0 || src1_ne1 <= 0 || src1->ne[2] != n_tok) return true;

        const bool ids_is_host = ggml_backend_buffer_is_host(ids->buffer);
        const bool ids_is_dev  = !ids_is_host;

        const bool moe_strided_ok = (src1->nb[0] == sizeof(float)) &&
                                    ((src1->nb[1] % sizeof(float)) == 0) &&
                                    ((src1->nb[2] % sizeof(float)) == 0);
        const float * s1_ptr = reinterpret_cast<const float *>(src1->data);
        bool eff_s1_dev = src1_is_dev;
        int64_t nb1_f = moe_strided_ok ? (int64_t) (src1->nb[1] / sizeof(float)) : K;
        int64_t nb2_f = moe_strided_ok ? (int64_t) (src1->nb[2] / sizeof(float)) : (src1_ne1 * K);

        if (!moe_strided_ok) {
            const size_t nb = ggml_nbytes(src1);
            const char * raw_host = nullptr;
            if (src1_is_host) {
                raw_host = reinterpret_cast<const char *>(src1->data);
            } else {
                ctx->host_src1_buf.resize(nb);
                ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                raw_host = ctx->host_src1_buf.data();
            }
            if (!amp_cal_gather_strided_f32(
                    raw_host, nb, K, src1_ne1, n_tok, 1,
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    ctx->host_contig_f32)) {
                ctx->had_error = true;
                ctx->error_msg = "non-contiguous MoE src1 gather failed on '" + g.rep_name + "'";
                return false;
            }
            s1_ptr     = ctx->host_contig_f32.data();
            eff_s1_dev = false;
            nb1_f      = K;
            nb2_f      = src1_ne1 * K;
        }

        const std::vector<float> * sel_moe_sqrt_w = nullptr;
        double sel_moe_w_sum = (double) n_tok;
        bool   sel_moe_has_w = false;
        if (ctx->weighting_active) {
            if (ctx->cur_batch_sqrt_w && (int64_t) ctx->cur_batch_sqrt_w->size() == n_tok) {
                sel_moe_sqrt_w = ctx->cur_batch_sqrt_w;
                sel_moe_w_sum  = ctx->cur_batch_w_sum;
                sel_moe_has_w  = ctx->cur_batch_has_w;
            } else if (ctx->cur_batch_out_sqrt_w && (int64_t) ctx->cur_batch_out_sqrt_w->size() == n_tok) {
                sel_moe_sqrt_w = ctx->cur_batch_out_sqrt_w;
                sel_moe_w_sum  = ctx->cur_batch_out_w_sum;
                sel_moe_has_w  = ctx->cur_batch_out_has_w;
            } else {
                ++ctx->unmatched_weight_ops;
            }
        }
        const bool apply_moe_w = (sel_moe_sqrt_w != nullptr && sel_moe_has_w);
        if (apply_moe_w) {
            const float * hs = s1_ptr;
            if (eff_s1_dev) {
                const size_t nb = ggml_nbytes(src1);
                ctx->host_src1_buf.resize(nb);
                ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
            }
            ctx->host_weighted_f32.resize((size_t) n_tok * (size_t) src1_ne1 * (size_t) K);
            const float * sw = sel_moe_sqrt_w->data();
            for (int64_t tk = 0; tk < n_tok; ++tk) {
                const float s = sw[tk];
                for (int64_t i11 = 0; i11 < src1_ne1; ++i11) {
                    const float * sr = hs + i11 * nb1_f + tk * nb2_f;
                    float * dr = ctx->host_weighted_f32.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K;
                    for (int64_t c = 0; c < K; ++c) dr[c] = sr[c] * s;
                }
            }
            s1_ptr     = ctx->host_weighted_f32.data();
            eff_s1_dev = false;
            nb1_f      = K;
            nb2_f      = src1_ne1 * K;
        }

        const int32_t * id_ptr = reinterpret_cast<const int32_t *>(ids->data);

        // When weighting_active, accumulate exact per-expert floating-point weight sums for H1 normalization parity.
        auto accum_expert_w_sums = [&]() -> double {
            double valid_w_total = 0.0;
            if (!ctx->weighting_active || it->second >= ctx->group_expert_w_sums.size() ||
                ctx->group_expert_w_sums[it->second].size() != (size_t) g.n_experts) {
                return (double) (n_tok * n_top_k);
            }
            const int32_t * hi = id_ptr;
            if (ids_is_dev) {
                const size_t nbi = ggml_nbytes(ids);
                ctx->host_ids_buf.resize(nbi);
                ggml_backend_tensor_get(ids, ctx->host_ids_buf.data(), 0, nbi);
                hi = reinterpret_cast<const int32_t *>(ctx->host_ids_buf.data());
            }
            auto & w_sums  = ctx->group_expert_w_sums[it->second];
            auto & w2_sums = ctx->group_expert_w2_sums[it->second];
            for (int64_t tk = 0; tk < n_tok; ++tk) {
                const double wt = apply_moe_w
                    ? ((double) (*sel_moe_sqrt_w)[(size_t) tk] * (double) (*sel_moe_sqrt_w)[(size_t) tk])
                    : 1.0;
                const double wt2 = wt * wt;
                const int32_t * row_ids = hi + tk * ids_nb1_i;
                for (int64_t rk = 0; rk < n_top_k; ++rk) {
                    const int32_t ex = row_ids[rk];
                    if (ex >= 0 && ex < g.n_experts) {
                        w_sums[(size_t) ex]  += wt;
                        w2_sums[(size_t) ex] += wt2;
                        valid_w_total += wt;
                    }
                }
            }
            return valid_w_total;
        };

        bool ok = true;
        if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG || g.kind == AMP_HESS_FULL_TRIU) {
            // 1) Shared full Hessian across tokens (when src1_ne1 == 1, each token appears once; else flatten n_tok * src1_ne1).
            const int64_t n_rows_shared = (src1_ne1 == 1) ? n_tok : (n_tok * src1_ne1);
            const int64_t lda_shared    = (src1_ne1 == 1) ? nb2_f : nb1_f;
            double * diag_out_shared    = (g.kind == AMP_HESS_FULL_TRIU && !g.diag_f64.empty()) ? g.diag_f64.data() : nullptr;
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                if (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f) {
                    ok = ctx->cuda_ctx->accumulate_syrk_upper(
                        s1_ptr, eff_s1_dev, K, n_rows_shared, lda_shared,
                        g.shared_triu_f64.data(), diag_out_shared);
                } else {
                    const size_t nb = ggml_nbytes(src1);
                    const float * hs = s1_ptr;
                    if (eff_s1_dev) {
                        ctx->host_src1_buf.resize(nb);
                        ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                        hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                    }
                    std::vector<float> flat((size_t) n_rows_shared * (size_t) K);
                    for (int64_t tk = 0; tk < n_tok; ++tk)
                        for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                            std::memcpy(flat.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                                        hs + i11 * nb1_f + tk * nb2_f, (size_t) K * sizeof(float));
                    ok = ctx->cuda_ctx->accumulate_syrk_upper(
                        flat.data(), false, K, n_rows_shared, K,
                        g.shared_triu_f64.data(), diag_out_shared);
                }
                if (ok && g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                    ok = ctx->cuda_ctx->accumulate_moe_diag(
                        s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                        K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data());
                }
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (eff_s1_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    hs = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                const int32_t * hi = id_ptr;
                if (ids_is_dev && g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                    const size_t nbi = ggml_nbytes(ids);
                    ctx->host_ids_buf.resize(nbi);
                    ggml_backend_tensor_get(ids, ctx->host_ids_buf.data(), 0, nbi);
                    hi = reinterpret_cast<const int32_t *>(ctx->host_ids_buf.data());
                }
                if (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f) {
                    ok = amp_cal_cpu_syrk_upper(hs, K, n_rows_shared, lda_shared, g.shared_triu_f64.data(), diag_out_shared, ctx->n_threads);
                } else {
                    std::vector<float> flat((size_t) n_rows_shared * (size_t) K);
                    for (int64_t tk = 0; tk < n_tok; ++tk)
                        for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                            std::memcpy(flat.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                                        hs + i11 * nb1_f + tk * nb2_f, (size_t) K * sizeof(float));
                    ok = amp_cal_cpu_syrk_upper(flat.data(), K, n_rows_shared, K, g.shared_triu_f64.data(), diag_out_shared, ctx->n_threads);
                }
                if (ok && g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                    ok = amp_cal_cpu_moe_diag(
                        hs, hi, K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data());
                }
            }
            if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG && ctx->weighting_active) {
                (void) accum_expert_w_sums();
            }
            g.shared_ntok += sel_moe_w_sum * (double) src1_ne1;
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                ok = ctx->cuda_ctx->accumulate_moe_small_k_full(
                    s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.shared_triu_f64.data(), g.expert_triu_f64.data(), g.expert_counts.data());
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (eff_s1_dev) {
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
            g.shared_ntok += ctx->weighting_active ? accum_expert_w_sums() : (double) (n_tok * n_top_k);
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
                ok = ctx->cuda_ctx->accumulate_moe_diag(
                    s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.diag_f64.data(), g.expert_counts.data());
            } else
#endif
            {
                const float * hs = s1_ptr;
                if (eff_s1_dev) {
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
            g.shared_ntok += ctx->weighting_active ? accum_expert_w_sums() : (double) (n_tok * n_top_k);
        }

        if (!ok) {
            ctx->had_error = true;
            ctx->error_msg = "MoE Hessian accumulation failed on '" + g.rep_name + "'";
            return false;
        }
    }

    return true;
}

// Exact full-vocabulary FP32 log-probability reference (zero top-K or FP16 floor bias; <= 125 MiB at 128 positions x 250K vocab).
struct ProbePosExact {
    std::vector<float>        logp_f32;
    kld_topk::top_k_n<50>     top50;
    kld_topk::top_k_n<100>    top100;
    kld_topk::sampler_dist    sdist;
    std::vector<int32_t>      p999_ids;
    std::vector<float>        p999_probs;
    double                    p999_tail  = 0.0;
    double                    entropy    = 0.0; // Shannon entropy H(p_base) in nats
    int32_t                   base_top   = 0;
    float                     base_p_top = 0.0f;
};

static const char * probe_metric_name(AmpProbeMetric m) {
    switch (m) {
        case AMP_PROBE_KLD:         return "kld";
        case AMP_PROBE_EAR50:       return "ear50";
        case AMP_PROBE_EAR100:      return "ear100";
        case AMP_PROBE_SAMPLER_EAR: return "sampler-ear";
        case AMP_PROBE_KL_P999:     return "kl-p999";
        default:                    return "kld";
    }
}

static void build_exact_ref(
        const float * logits,
        int n_vocab,
        AmpProbeMetric metric,
        const kld_topk::sampler_params & sp,
        ProbePosExact & out,
        bool compute_entropy = false) {
    float max_l = (n_vocab > 0) ? logits[0] : -1e30f;
    int32_t max_id = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            max_id = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_l));
    }
    const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));
    out.base_top   = max_id;
    out.base_p_top = (n_vocab > 0) ? (float) std::exp((double) max_l - lse) : 0.0f;
    out.entropy = 0.0;
    if (compute_entropy) {
        double ent = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            const double lp = (double) logits[i] - lse;
            const double p  = std::exp(lp);
            if (p > 0.0) ent -= p * lp;
        }
        out.entropy = std::max(0.0, ent);
    }

    if (metric == AMP_PROBE_KLD) {
        out.logp_f32.resize((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            out.logp_f32[(size_t) i] = (float) ((double) logits[i] - lse);
        }
    } else if (metric == AMP_PROBE_EAR50) {
        out.top50 = {};
        for (int i = 0; i < n_vocab; ++i) {
            out.top50.push(i, (float) ((double) logits[i] - lse));
        }
    } else if (metric == AMP_PROBE_EAR100) {
        out.top100 = {};
        for (int i = 0; i < n_vocab; ++i) {
            out.top100.push(i, (float) ((double) logits[i] - lse));
        }
    } else if (metric == AMP_PROBE_SAMPLER_EAR) {
        out.sdist = kld_topk::apply_sampler(logits, n_vocab, sp);
    } else if (metric == AMP_PROBE_KL_P999) {
        constexpr double kMassTarget = 0.999;
        std::vector<std::pair<double, int32_t>> cand;
        cand.reserve(1024);
        double cand_mass = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            const double p = std::exp((double) logits[i] - lse);
            if (p >= 1e-7) {
                cand.push_back({ p, i });
                cand_mass += p;
            }
        }
        if (cand_mass < kMassTarget) {
            cand.clear();
            cand.reserve((size_t) n_vocab);
            for (int i = 0; i < n_vocab; ++i) {
                cand.push_back({ std::exp((double) logits[i] - lse), i });
            }
        }
        std::sort(cand.begin(), cand.end(),
                  [](const auto & a, const auto & b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });
        out.p999_ids.clear();
        out.p999_probs.clear();
        double mass = 0.0;
        for (const auto & kv : cand) {
            out.p999_ids.push_back(kv.second);
            out.p999_probs.push_back((float) kv.first);
            mass += kv.first;
            if (mass >= kMassTarget) break;
        }
        out.p999_tail = std::max(0.0, 1.0 - mass);
    }
}

static double eval_exact_kld(const float * logits, int n_vocab, const ProbePosExact & ref, int32_t * out_q_top = nullptr) {
    if ((int) ref.logp_f32.size() != n_vocab || n_vocab <= 0) {
        if (out_q_top) *out_q_top = 0;
        return 0.0;
    }
    float max_l = logits[0];
    int32_t q_top = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            if (out_q_top) *out_q_top = 0;
            return 1e6;
        }
        if (logits[i] > max_l) {
            max_l = logits[i];
            q_top = i;
        }
    }
    if (out_q_top) *out_q_top = q_top;
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_l));
    }
    const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));

    double kl = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const double lp_p = (double) ref.logp_f32[(size_t) i];
        const double p    = std::exp(lp_p);
        if (p <= 0.0) continue;
        const double lp_q = (double) logits[i] - lse;
        kl += p * (lp_p - lp_q);
    }
    return std::max(0.0, kl);
}

static double eval_probe_metric(
        const float * logits,
        int n_vocab,
        const ProbePosExact & ref,
        AmpProbeMetric metric,
        const kld_topk::sampler_params & sp,
        int32_t * out_q_top = nullptr) {
    if (metric == AMP_PROBE_KLD) {
        return eval_exact_kld(logits, n_vocab, ref, out_q_top);
    }
    int32_t q_top = 0;
    float max_l_scan = (n_vocab > 0) ? logits[0] : -1e30f;
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            if (out_q_top) *out_q_top = 0;
            return 1.0;
        }
        if (logits[i] > max_l_scan) {
            max_l_scan = logits[i];
            q_top = i;
        }
    }
    if (out_q_top) *out_q_top = q_top;
    if (metric == AMP_PROBE_EAR50) {
        float lq[50];
        for (int k = 0; k < ref.top50.n; ++k) lq[k] = logits[ref.top50.id[k]];
        const double ear = kld_topk::over(ref.top50.lp, lq, ref.top50.n).ear;
        const double err = std::clamp(1.0 - ear, 0.0, 1.0);
        return err * err; // Variance-additive (scales as sigma_w^2 ~ 2^(-2*bpw) for MCKP!)
    }
    if (metric == AMP_PROBE_EAR100) {
        float lq[100];
        for (int k = 0; k < ref.top100.n; ++k) lq[k] = logits[ref.top100.id[k]];
        const double ear = kld_topk::over(ref.top100.lp, lq, ref.top100.n).ear;
        const double err = std::clamp(1.0 - ear, 0.0, 1.0);
        return err * err;
    }
    if (metric == AMP_PROBE_SAMPLER_EAR) {
        const kld_topk::sampler_dist dq = kld_topk::apply_sampler(logits, n_vocab, sp);
        const double ear = kld_topk::sampler_ear(ref.sdist, dq);
        const double err = std::clamp(1.0 - ear, 0.0, 1.0);
        return err * err;
    }
    if (metric == AMP_PROBE_KL_P999) {
        float max_l = -1e30f;
        for (int i = 0; i < n_vocab; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }
        double sum_exp = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            sum_exp += std::exp((double) (logits[i] - max_l));
        }
        const double lse = (double) max_l + std::log(std::max(sum_exp, 1e-30));
        double kl = 0.0;
        double q_in = 0.0;
        for (size_t k = 0; k < ref.p999_ids.size(); ++k) {
            const int32_t vid = ref.p999_ids[k];
            const double pt = (double) ref.p999_probs[k];
            const double lp_q = (double) logits[vid] - lse;
            q_in += std::exp(lp_q);
            if (pt > 1e-30) kl += pt * (std::log(pt) - lp_q);
        }
        const double q_tail = std::max(1e-30, 1.0 - q_in);
        if (ref.p999_tail > 1e-15) {
            kl += ref.p999_tail * std::log(ref.p999_tail / q_tail);
        }
        return std::max(0.0, kl);
    }
    return eval_exact_kld(logits, n_vocab, ref, out_q_top);
}

static void build_col_tilt_slice(const double * h_diag_slice, int64_t K, std::vector<float> & col_tilt) {
    col_tilt.assign((size_t) K, 1.0f);
    if (!h_diag_slice || K <= 0) return;
    double mean_h = 0.0;
    for (int64_t c = 0; c < K; ++c) mean_h += std::max(0.0, h_diag_slice[c]);
    mean_h /= (double) K;
    if (mean_h <= 1e-20) return;

    const double eps = 1e-6 * mean_h;
    double sum_c2 = 0.0;
    for (int64_t c = 0; c < K; ++c) {
        const double h = std::max(0.0, h_diag_slice[c]);
        const double v = std::pow((h + eps) / (mean_h + eps), -0.25);
        col_tilt[(size_t) c] = (float) std::clamp(v, 0.25, 4.0);
        sum_c2 += (double) col_tilt[(size_t) c] * (double) col_tilt[(size_t) c];
    }
    const float inv_rms = (float) std::sqrt((double) K / std::max(sum_c2, 1e-12));
    for (float & v : col_tilt) v *= inv_rms;
}

// Inject deterministic cross-platform block-RMS Gaussian quantization noise matching `rel_mse`
// (with per-expert H-diagonal tilt for 3D MoE tensors). Supports F32, F16, BF16, Q8_0, NVFP4, MXFP4, etc.
static bool perturb_tensor_bytes(
        const ggml_tensor * w,
        const std::vector<uint8_t> & clean_bytes,
        const std::vector<double> * h_diag_opt,
        double rel_mse,
        std::vector<uint8_t> & noisy_out) {
    if (!w) return false;
    return amp_cal_perturb_raw_tensor(
        (int32_t) w->type,
        w->name,
        w->ne[0],
        std::max<int64_t>(1, w->ne[1]),
        std::max<int64_t>(1, w->ne[2]),
        std::max<int64_t>(1, w->ne[3]),
        clean_bytes,
        h_diag_opt,
        rel_mse,
        noisy_out);
}

struct HostDataSwapGuard {
    ggml_tensor * t     = nullptr;
    void *        saved = nullptr;
    HostDataSwapGuard(ggml_tensor * tensor, void * replacement) : t(tensor), saved(tensor ? tensor->data : nullptr) {
        if (t) t->data = replacement;
    }
    ~HostDataSwapGuard() {
        if (t) t->data = saved;
    }
    HostDataSwapGuard(const HostDataSwapGuard &) = delete;
    HostDataSwapGuard & operator=(const HostDataSwapGuard &) = delete;
};

struct DevDataRestoreGuard {
    ggml_tensor *   t     = nullptr;
    const uint8_t * clean = nullptr;
    size_t          nb    = 0;
    DevDataRestoreGuard(ggml_tensor * tensor, const uint8_t * clean_ptr, size_t nbytes)
        : t(tensor), clean(clean_ptr), nb(nbytes) {}
    ~DevDataRestoreGuard() {
        if (t && clean && nb > 0) {
            ggml_backend_tensor_set(t, clean, 0, nb);
        }
    }
    DevDataRestoreGuard(const DevDataRestoreGuard &) = delete;
    DevDataRestoreGuard & operator=(const DevDataRestoreGuard &) = delete;
};

struct ProbeResolveCtx {
    bool                                                  active = false;
    const std::unordered_set<std::string> *               allowed_names = nullptr;
    std::unordered_map<std::string, const ggml_tensor *>  live_weights;
};

static bool probe_resolve_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = reinterpret_cast<ProbeResolveCtx *>(user_data);
    if (!ctx || !ctx->active || !ask || !t) return false;
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) return false;

    const ggml_tensor * w = t->src[0];
    while (w && (w->view_src != nullptr || w->op == GGML_OP_VIEW || w->op == GGML_OP_RESHAPE || w->op == GGML_OP_CONT)) {
        w = w->view_src ? w->view_src : w->src[0];
    }
    if (!w || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const std::string wname = GraphInspector::canonical_tensor_name(w->name);
    if (wname.empty()) return false;
    if (ctx->allowed_names && !ctx->allowed_names->empty() && !ctx->allowed_names->count(wname)) {
        return false;
    }
    ctx->live_weights[wname] = w;
    return false; // Zero mid-graph syncs!
}

static size_t group_acc_bytes(const HessAccumState & g) {
    const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
    switch (g.kind) {
        case AMP_HESS_DIAG_ONLY:
            return (size_t) g.n_experts * (size_t) g.K * sizeof(double) + (size_t) g.n_experts * sizeof(uint64_t);
        case AMP_HESS_FULL_TRIU:
            return (n_tri + (size_t) g.K) * sizeof(double);
        case AMP_HESS_MOE_PER_EXPERT_FULL:
            return (size_t) (g.n_experts + 1) * n_tri * sizeof(double) + (size_t) g.n_experts * sizeof(uint64_t);
        case AMP_HESS_MOE_SHARED_PLUS_DIAG:
            return (n_tri + (size_t) g.n_experts * (size_t) g.K) * sizeof(double) + (size_t) g.n_experts * sizeof(uint64_t);
        default:
            return 0u;
    }
}

} // namespace

bool amp_type_is_calibratable_weight(int32_t ggml_type_id) {
    if (ggml_type_id < 0 || ggml_type_id >= (int32_t) GGML_TYPE_COUNT) return false;
    const ggml_type tt = (ggml_type) ggml_type_id;
    if (tt == GGML_TYPE_F32 || tt == GGML_TYPE_F16 || tt == GGML_TYPE_BF16) return true;
    const auto * traits = ggml_get_type_traits(tt);
    return traits != nullptr && traits->to_float != nullptr && traits->from_float_ref != nullptr;
}

bool amp_cal_perturb_raw_tensor(
        int32_t ggml_type_id,
        const char * tensor_name,
        int64_t K,
        int64_t M,
        int64_t E,
        int64_t D3,
        const std::vector<uint8_t> & clean_bytes,
        const std::vector<double> * h_diag_opt,
        double rel_mse,
        std::vector<uint8_t> & noisy_out) {
    if (!amp_type_is_calibratable_weight(ggml_type_id)) return false;
    const ggml_type tt = (ggml_type) ggml_type_id;
    const int64_t M_tot = M * E * D3;
    if (K <= 0 || M <= 0 || E <= 0 || D3 <= 0 || M_tot <= 0) return false;
    const int64_t blck = ggml_blck_size(tt);
    if (blck <= 0 || (K % blck) != 0) return false;

    const auto * traits = ggml_get_type_traits(tt);
    const bool is_f32  = (tt == GGML_TYPE_F32);
    const bool is_f16  = (tt == GGML_TYPE_F16);
    const bool is_bf16 = (tt == GGML_TYPE_BF16);

    const size_t row_bytes = ggml_row_size(tt, K);
    if (clean_bytes.size() != (size_t) M_tot * row_bytes) return false;
    noisy_out.resize(clean_bytes.size());

    const bool has_per_expert_diag = (h_diag_opt && E > 1 && (int64_t) h_diag_opt->size() == E * K);
    const bool has_shared_diag     = (h_diag_opt && (int64_t) h_diag_opt->size() >= K);

    std::vector<float> col_tilt((size_t) K, 1.0f);
    if (!has_per_expert_diag && has_shared_diag) {
        build_col_tilt_slice(h_diag_opt->data(), K, col_tilt);
    }

    const float sigma_scale = (float) std::sqrt(std::max(rel_mse, 1e-9));
    const int64_t blk = 256;
    const std::string cname = tensor_name ? GraphInspector::canonical_tensor_name(tensor_name) : std::string("anon");
    PortableRng rng(fnv1a_64_str(cname) ^ 0xA5A55A5A12345678ULL);

    std::vector<float> row_f32((size_t) K);
    // [ENCFIX-B 12] realized perturbation of a quantized tensor: the requantizer can swallow or inflate the requested noise (block scales, rounding
    // boundaries), so measure what actually changed in decoded weight space and reject a degenerate probe instead of recording it as if it had the requested strength.
    const bool measure_realized = !(is_f32 || is_f16 || is_bf16);
    std::vector<float> clean_f32, back_f32;
    if (measure_realized) { clean_f32.resize((size_t) K); back_f32.resize((size_t) K); }
    double real_num = 0.0, real_den = 0.0;
    for (int64_t d3 = 0; d3 < D3; ++d3) {
        for (int64_t e = 0; e < E; ++e) {
            if (has_per_expert_diag) {
                build_col_tilt_slice(h_diag_opt->data() + (size_t) e * (size_t) K, K, col_tilt);
            }
            for (int64_t r0 = 0; r0 < M; ++r0) {
                const int64_t r = (d3 * E + e) * M + r0;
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

                if (measure_realized) std::memcpy(clean_f32.data(), row_f32.data(), (size_t) K * sizeof(float));
                for (int64_t b0 = 0; b0 < K; b0 += blk) {
                    const int64_t b1 = std::min(K, b0 + blk);
                    double sum2 = 0.0;
                    for (int64_t c = b0; c < b1; ++c) {
                        const double v = std::isfinite(row_f32[(size_t) c]) ? (double) row_f32[(size_t) c] : 0.0;
                        sum2 += v * v;
                    }
                    const float rms = (float) std::sqrt(sum2 / (double) (b1 - b0));
                    const float amp = sigma_scale * rms;
                    if (amp > 0.0f) {
                        for (int64_t c = b0; c < b1; ++c) {
                            const float nv = row_f32[(size_t) c] + amp * col_tilt[(size_t) c] * rng.next_normal_f32();
                            row_f32[(size_t) c] = std::isfinite(nv) ? nv : 0.0f;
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
                    traits->to_float(dst_r, back_f32.data(), K);
                    for (int64_t c = 0; c < K; ++c) {
                        const double cv = std::isfinite(clean_f32[(size_t) c]) ? (double) clean_f32[(size_t) c] : 0.0;
                        const double dv = (double) back_f32[(size_t) c] - cv;
                        real_num += dv * dv;
                        real_den += cv * cv;
                    }
                }
            }
        }
    }
    if (measure_realized && real_den > 0.0 && rel_mse > 0.0) {
        const double realized = real_num / real_den;
        if (!(realized >= 0.1 * rel_mse && realized <= 10.0 * rel_mse)) {
            fprintf(stderr, "[llama-amp-cal] probe on %s rejected: the requantized weights changed by rel_mse %.3g, requested %.3g (outside 0.1x..10x): the probe strength is not what was asked for\n",
                    tensor_name ? tensor_name : "?", realized, rel_mse);
            return false;
        }
    }
    return true;
}

int32_t amp_estimate_auto_ngl(
        const std::string & model_path,
        uint64_t model_file_size,
        bool cpu_only,
        double vram_budget_gib,
        double headroom_gib) {
    if (cpu_only) return 0;
    const uint64_t headroom_per_gpu = (uint64_t) std::llround(std::max(1.5, headroom_gib) * 1024.0 * 1024.0 * 1024.0);
    const uint64_t cap_per_gpu = (vram_budget_gib > 0.0)
        ? (uint64_t) std::llround(vram_budget_gib * 1024.0 * 1024.0 * 1024.0)
        : 0ULL;
    uint64_t total_usable = 0;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dt = ggml_backend_dev_type(dev);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            uint64_t eff_free = (uint64_t) free_b;
            if (cap_per_gpu > 0 && eff_free > cap_per_gpu) eff_free = cap_per_gpu;
            if (eff_free > headroom_per_gpu) {
                total_usable += eff_free - headroom_per_gpu;
            }
        }
    }
    if (total_usable == 0) return 0;
    if (model_file_size <= total_usable) return 999;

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
    const double frac = (double) total_usable / (double) std::max<uint64_t>(model_file_size, 1u);
    const int32_t ngl = (int32_t) std::floor(frac * (double) n_layers * 0.88);
    return std::max<int32_t>(0, std::min<int32_t>(ngl, (int32_t) n_layers));
}

// Self-generate on-policy tokens directly from the loaded target model (supports BF16/F16/Q8_0/NVFP4/mixed).
static bool run_self_gen_on_model(
        llama_model * model,
        const llama_vocab * vocab,
        int64_t target_tokens,
        int32_t n_threads,
        const std::string & cache_path,
        bool allow_reuse,
        bool verbose,
        const AmpProgressCb & progress_cb,
        std::vector<std::vector<llama_token>> & out_seqs,
        uint64_t & out_gen_count) {
    out_seqs.clear();
    out_gen_count = 0;
    if (!model || !vocab || target_tokens <= 0) return true;

    // Check optional self-gen cache file first for instant resume (only when >= target_tokens and allow_reuse).
    if (allow_reuse && !cache_path.empty() && std::filesystem::exists(std::filesystem::path(cache_path))) {
        std::ifstream cf(std::filesystem::path(cache_path), std::ios::binary);
        if (cf) {
            std::string cached((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            if (cached.size() >= 256) {
                std::vector<llama_token> toks = common_tokenize(vocab, cached, false, true);
                if ((int64_t) toks.size() >= target_tokens) {
                    out_gen_count = (uint64_t) toks.size();
                    out_seqs.push_back(std::move(toks));
                    printf("[llama-amp-cal] Reused cached --self-gen traces from '%s' (%llu tokens)\n",
                           cache_path.c_str(), (unsigned long long) out_gen_count);
                    return true;
                }
            }
        }
    }

    const auto prompts = get_self_gen_seed_prompts();
    if (prompts.empty()) return true;

    const int32_t max_per_prompt = (int32_t) std::clamp<int64_t>(
        (target_tokens + (int64_t) prompts.size() - 1) / (int64_t) prompts.size(), 128, 2048);

    llama_context_params gparams = llama_context_default_params();
    gparams.n_ctx           = (uint32_t) std::min<int32_t>(4096, std::max<int32_t>(1024, max_per_prompt + 512));
    gparams.n_batch         = 512;
    gparams.n_ubatch        = 512;
    gparams.n_threads       = n_threads;
    gparams.n_threads_batch = n_threads;
    gparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    gparams.sj_kvarn_bits_k = 4;
    gparams.sj_kvarn_bits_v = 4;

    llama_context * gctx = llama_init_from_model(model, gparams);
    if (!gctx) {
        // Retry with default KV if SJ-KVaRN not supported on this tiny synthetic model
        gparams.sj_kvarn_bits_k = 0;
        gparams.sj_kvarn_bits_v = 0;
        gparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        gctx = llama_init_from_model(model, gparams);
    }
    if (!gctx) {
        printf("[llama-amp-cal] WARNING: --self-gen context init failed; continuing with fallback corpus\n");
        return false;
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.80f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(20261208u));

    const char * tmpl = llama_model_chat_template(model, nullptr);
    const auto t_sg0 = std::chrono::steady_clock::now();
    std::string all_text;
    common_batch gbatch(gctx);

    printf("[llama-amp-cal] Running --self-gen on-policy generation (%lld target tokens across %zu prompts)...\n",
           (long long) target_tokens, prompts.size());
    fflush(stdout);

    for (size_t pi = 0; pi < prompts.size() && (int64_t) out_gen_count < target_tokens; ++pi) {
        const auto & pr = prompts[pi];
        const std::vector<AmpChatTurn> turns = {
            { "system", pr.system_prompt },
            { "user",   pr.user_prompt   },
        };
        const std::string fallback = "System: " + pr.system_prompt + "\nUser: " + pr.user_prompt + "\nAssistant:\n";
        const std::string formatted = amp_format_chat_template(tmpl, turns, /*add_generation_prompt=*/true, fallback);

        std::vector<llama_token> ptoks = common_tokenize(vocab, formatted, /*add_special=*/true, /*parse_special=*/true);
        const int32_t max_prompt_len = (int32_t) gparams.n_ctx - max_per_prompt - 8;
        if (ptoks.empty() || max_prompt_len < 32) continue;
        if ((int32_t) ptoks.size() > max_prompt_len) ptoks.resize((size_t) max_prompt_len);

        llama_memory_clear(llama_get_memory(gctx), true);
        llama_sampler_reset(smpl);
        gbatch.clear();
        for (size_t k = 0; k < ptoks.size(); ++k) {
            gbatch.add(ptoks[k], (llama_pos) k, 0, k + 1 == ptoks.size());
        }
        if (llama_process(gctx, LLAMA_PROCESS_TYPE_DECODE, gbatch.get()) != 0) continue;

        std::vector<llama_token> seq = ptoks;
        int32_t cur_pos = (int32_t) ptoks.size();
        const int32_t want_here = (int32_t) std::min<int64_t>(max_per_prompt, target_tokens - (int64_t) out_gen_count);
        int32_t gen_here = 0;

        for (int32_t step = 0; step < want_here && cur_pos + 1 < (int32_t) gparams.n_ctx; ++step) {
            const llama_token next_t = llama_sampler_sample(smpl, gctx, -1);
            llama_sampler_accept(smpl, next_t);
            if (llama_vocab_is_eog(vocab, next_t)) break;
            seq.push_back(next_t);
            ++gen_here;
            ++out_gen_count;

            gbatch.clear();
            gbatch.add(next_t, cur_pos++, 0, true);
            if (llama_process(gctx, LLAMA_PROCESS_TYPE_DECODE, gbatch.get()) != 0) break;
        }

        if (!cache_path.empty()) {
            all_text += "\n### Self-Gen [" + pr.domain + "]\n";
            for (llama_token tk : seq) {
                char piece[256];
                const int n = llama_token_to_piece(vocab, tk, piece, sizeof(piece), 0, true);
                if (n > 0) all_text.append(piece, (size_t) std::min<int>(n, (int) sizeof(piece)));
            }
            all_text += "\n";
        }
        out_seqs.push_back(std::move(seq));

        if (progress_cb) {
            progress_cb("self-gen", std::min(1.0, (double) out_gen_count / (double) std::max<int64_t>(1, target_tokens)),
                        std::to_string(out_gen_count) + "/" + std::to_string(target_tokens) + " on-policy tokens");
        }
        if (verbose || pi + 1 == prompts.size() || ((pi + 1) % 4 == 0)) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sg0).count();
            printf("[llama-amp-cal]   self-gen prompt %zu/%zu: +%d tok (%llu/%lld total, %.1f tok/s)\n",
                   pi + 1, prompts.size(), gen_here, (unsigned long long) out_gen_count,
                   (long long) target_tokens, dt > 0.0 ? ((double) out_gen_count / dt) : 0.0);
            fflush(stdout);
        }
    }

    llama_sampler_free(smpl);
    llama_free(gctx);

    if (!cache_path.empty() && !all_text.empty()) {
        const std::filesystem::path cp(cache_path);
        const std::filesystem::path tmp = make_unique_tmp_path(cp);
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(all_text.data(), (std::streamsize) all_text.size());
            ofs.flush();
            const bool ok = ofs.good();
            ofs.close();
            if (ok) (void) atomic_replace_file(tmp, cp);
        }
    }
    return true;
}

// Create a calibration llama_context using the dynamic ub ladder (ceiling -> 2048 -> 1024 -> 512)
// and SJ-KVaRN 4/4 KV + FlashAttn when supported, stepping down gracefully on tight VRAM.
static llama_context * init_cal_context_dynamic_ub(
        llama_model * model,
        int32_t want_ctx,
        int32_t max_ub,
        int32_t n_threads,
        bool prefer_sjkvarn4,
        CalCallbackContext * cb_ctx,
        int32_t & out_ub,
        int32_t & out_ctx,
        bool & out_used_sjkvarn4) {
    out_used_sjkvarn4 = false;
    const int32_t ub_cap = std::clamp<int32_t>(max_ub, 64, 4096);
    std::vector<int32_t> ub_ladder;
    for (int32_t u : { ub_cap, 2048, 1024, 512, 256 }) {
        if (u <= ub_cap && u >= 64) {
            if (ub_ladder.empty() || ub_ladder.back() != u) ub_ladder.push_back(u);
        }
    }
    if (ub_ladder.empty()) ub_ladder.push_back(ub_cap);

    std::vector<int32_t> ctx_ladder = { want_ctx };
    if (want_ctx > 32768) ctx_ladder.push_back(65536);
    if (want_ctx > 16384) ctx_ladder.push_back(32768);
    if (want_ctx > 8192)  ctx_ladder.push_back(16384);
    if (want_ctx > 4096)  ctx_ladder.push_back(8192);

    for (int32_t cur_ctx : ctx_ladder) {
        if (cur_ctx > want_ctx) continue;
        for (int32_t cur_ub : ub_ladder) {
            const int32_t eff_ub = std::min(cur_ub, cur_ctx);
            for (int kv_try = 0; kv_try < (prefer_sjkvarn4 ? 2 : 1); ++kv_try) {
                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx             = (uint32_t) cur_ctx;
                cparams.n_batch           = (uint32_t) eff_ub;
                cparams.n_ubatch          = (uint32_t) eff_ub;
                cparams.n_threads         = n_threads;
                cparams.n_threads_batch   = n_threads;
                // Enable GPU op_offload in Pass 1 so partial-offload models stream host layers onto
                // GPU Tensor Cores instead of stalling on CPU! (Pass 0 already verified USAGE_WEIGHTS.)
                cparams.op_offload        = (cb_ctx && cb_ctx->use_cuda);
                cparams.moe_cache_size    = SIZE_MAX; // Blocker #1: disable auto MoE expert cache
                cparams.cb_eval           = cal_eval_callback;
                cparams.cb_eval_user_data = cb_ctx;
                const bool try_sj = (prefer_sjkvarn4 && kv_try == 0);
                if (try_sj) {
                    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cparams.sj_kvarn_bits_k = 4;
                    cparams.sj_kvarn_bits_v = 4;
                } else {
                    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                    cparams.sj_kvarn_bits_k = 0;
                    cparams.sj_kvarn_bits_v = 0;
                }
                llama_context * lctx = llama_init_from_model(model, cparams);
                if (lctx) {
                    out_ub            = eff_ub;
                    out_ctx           = cur_ctx;
                    out_used_sjkvarn4 = try_sj;
                    return lctx;
                }
            }
        }
    }
    return nullptr;
}

bool amp_enumerate_routed_tensors(
        const std::vector<std::string> & gguf_paths,
        std::vector<AmpRoutedExpected> & out,
        std::string * err,
        int64_t * expert_used_count) {
    out.clear();
    if (expert_used_count) *expert_used_count = 0;
    if (gguf_paths.empty()) {
        if (err) *err = "no GGUF path to enumerate routed tensors from";
        return false;
    }
    int64_t block_count = -1, n_nextn = 0;
    for (size_t pi = 0; pi < gguf_paths.size(); ++pi) {
        struct ggml_context * mctx = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&mctx };
        struct gguf_context * gf = gguf_init_from_file(gguf_paths[pi].c_str(), gp);
        if (!gf) {
            if (err) *err = "cannot read GGUF '" + gguf_paths[pi] + "' to enumerate routed expert tensors";
            return false;
        }
        const int64_t akey = gguf_find_key(gf, "general.architecture");
        if (akey >= 0 && gguf_get_kv_type(gf, akey) == GGUF_TYPE_STRING) {
            const std::string arch = gguf_get_val_str(gf, akey);
            auto read_i = [&](const std::string & k, int64_t & dst) {
                const int64_t id = gguf_find_key(gf, k.c_str());
                if (id < 0) return;
                const gguf_type kt = gguf_get_kv_type(gf, id);
                if (kt == GGUF_TYPE_UINT32) dst = (int64_t) gguf_get_val_u32(gf, id);
                else if (kt == GGUF_TYPE_INT32) dst = (int64_t) gguf_get_val_i32(gf, id);
                else if (kt == GGUF_TYPE_UINT16) dst = (int64_t) gguf_get_val_u16(gf, id);
            };
            read_i(arch + ".block_count", block_count);
            read_i(arch + ".nextn_predict_layers", n_nextn);
            if (expert_used_count && pi == 0) { int64_t u = 0; read_i(arch + ".expert_used_count", u); *expert_used_count = u; }
        }
        const int64_t nt = gguf_get_n_tensors(gf);
        for (int64_t i = 0; i < nt; ++i) {
            const char * nm = gguf_get_tensor_name(gf, i);
            if (!nm) continue;
            const std::string name = nm;
            if (name.find("_exps") == std::string::npos) continue;
            const struct ggml_tensor * t = mctx ? ggml_get_tensor(mctx, nm) : nullptr;
            if (!t) {
                gguf_free(gf);
                if (mctx) ggml_free(mctx);
                if (err) *err = "tensor '" + name + "' has no shape in '" + gguf_paths[pi] + "'";
                return false;
            }
            if (t->ne[2] <= 1) continue; // 2D bias etc.
            AmpRoutedExpected e;
            e.name      = name;
            e.layer     = amp_parse_layer_idx(name);
            e.n_experts = t->ne[2];
            out.push_back(std::move(e));
        }
        gguf_free(gf);
        if (mctx) ggml_free(mctx);
    }
    if (n_nextn > 0 && block_count > 0) {
        for (auto & e : out) e.mtp = (e.layer >= 0 && e.layer >= block_count - n_nextn);
    }
    std::sort(out.begin(), out.end(), [](const AmpRoutedExpected & a, const AmpRoutedExpected & b) { return a.name < b.name; });
    out.erase(std::unique(out.begin(), out.end(), [](const AmpRoutedExpected & a, const AmpRoutedExpected & b) { return a.name == b.name; }), out.end());
    return true;
}

bool amp_check_routed_coverage(
        const std::vector<AmpRoutedExpected> & expected,
        const std::unordered_map<std::string, AmpRoutedStat> & stat,
        int32_t layer_min, int32_t layer_max,
        bool require_gate_mass,
        std::string * err,
        size_t * n_mtp_skipped) {
    const bool use_range = (layer_min >= 0 || layer_max >= 0);
    std::string msg;
    size_t n_bad = 0, n_req = 0, n_mtp = 0;
    auto add = [&](const std::string & line) {
        ++n_bad;
        if (n_bad <= 12) msg += "  - " + line + "\n";
    };
    for (const auto & e : expected) {
        if (e.mtp) { ++n_mtp; continue; }
        if (use_range && !(e.layer >= layer_min && e.layer <= layer_max)) continue;
        ++n_req;
        auto it = stat.find(e.name);
        if (it == stat.end() || !it->second.has_group) {
            add("routed tensor '" + e.name + "' has no calibration group (never discovered or never accumulated)");
            continue;
        }
        const AmpRoutedStat & st = it->second;
        if (st.n_experts != e.n_experts) {
            add("routed tensor '" + e.name + "': group has " + std::to_string(st.n_experts) + " experts, GGUF has " + std::to_string(e.n_experts));
            continue;
        }
        if (st.raw_total == 0) {
            add("routed tensor '" + e.name + "': zero route mass (no token was routed to any expert)");
            continue;
        }
        if (st.expected_events > 0.0 && std::fabs((double) st.raw_total - st.expected_events) > 0.02 * st.expected_events) {
            add("routed tensor '" + e.name + "': saw " + std::to_string(st.raw_total) + " routed events, tokens x top-k says " + std::to_string((long long) st.expected_events) +
                " (a layer that sees only some of the tokens, e.g. a final FFN cropped to output rows)");
            continue;
        }
        if (require_gate_mass) {
            if (!st.has_gate) {
                add("routed tensor '" + e.name + "': no router gate mass recorded");
            } else if (st.gate_events != st.raw_total) {
                add("routed tensor '" + e.name + "': gate capture saw " + std::to_string(st.gate_events) + " routed events but the Hessian side counted " + std::to_string(st.raw_total));
            } else if (!(st.gate_sum > 0.0) || !std::isfinite(st.gate_sum)) {
                add("routed tensor '" + e.name + "': gate mass is zero or non-finite");
            }
        }
    }
    if (n_mtp_skipped) *n_mtp_skipped = n_mtp;
    if (expected.empty()) return true;   // a dense model: nothing is routed, nothing to cover
    if (n_req == 0) {
        if (err) *err = "the GGUF lists routed expert tensors but none in the calibrated layer range / none outside MTP layers; nothing to calibrate";
        return false;
    }
    if (n_bad) {
        if (err) *err = std::to_string(n_bad) + " of " + std::to_string(n_req) + " required routed tensor(s) are not covered:\n" + msg +
                        (n_bad > 12 ? "  ...\n" : "");
        return false;
    }
    return true;
}

bool amp_inspect_model_sources(
        const std::string & model_path,
        const std::string & ple_path,
        AmpModelSource & out,
        std::string * err,
        bool skip_ple_if_present_in_base) {
    out.split_paths.clear();
    out.base_split_paths.clear();
    out.tensor_names.clear();
    out.ple_exclusive_names.clear();
    out.total_size_bytes = 0;

    if (model_path.empty()) {
        if (err) *err = "empty model_path";
        return false;
    }

    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context * gf_inv = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf_inv) {
        if (err) *err = "failed reading GGUF tensor inventory from '" + model_path + "'";
        return false;
    }
    auto read_u32_kv = [&](const char * key, int32_t def_val) -> int32_t {
        const int64_t kid = gguf_find_key(gf_inv, key);
        if (kid < 0) return def_val;
        const gguf_type kt = gguf_get_kv_type(gf_inv, kid);
        if (kt == GGUF_TYPE_UINT16) return (int32_t) gguf_get_val_u16(gf_inv, kid);
        if (kt == GGUF_TYPE_UINT32) return (int32_t) gguf_get_val_u32(gf_inv, kid);
        if (kt == GGUF_TYPE_INT32)  return gguf_get_val_i32(gf_inv, kid);
        return def_val;
    };
    const int32_t split_count = read_u32_kv("split.count", 1);
    const int32_t split_no    = read_u32_kv("split.no", 0);
    if (split_count > 1) {
        std::vector<char> pbuf(model_path.size() + 64, '\0');
        if (llama_split_prefix(pbuf.data(), pbuf.size(), model_path.c_str(), split_no, split_count) > 0) {
            const std::string prefix(pbuf.data());
            for (int32_t si = 0; si < split_count; ++si) {
                std::vector<char> sbuf(prefix.size() + 64, '\0');
                if (llama_split_path(sbuf.data(), sbuf.size(), prefix.c_str(), si, split_count) > 0) {
                    out.split_paths.emplace_back(sbuf.data());
                }
            }
        }
    }
    if (out.split_paths.empty()) {
        out.split_paths.push_back(model_path);
    }
    out.base_split_paths = out.split_paths;

    const int64_t nt0 = gguf_get_n_tensors(gf_inv);
    out.tensor_names.reserve((size_t) nt0 * (size_t) std::max<int32_t>(1, split_count));
    for (int64_t i = 0; i < nt0; ++i) {
        const char * nm = gguf_get_tensor_name(gf_inv, i);
        if (nm && nm[0]) out.tensor_names.insert(nm);
    }
    gguf_free(gf_inv);

    for (size_t si = 0; si < out.split_paths.size(); ++si) {
        if (out.split_paths[si] == model_path) continue;
        struct gguf_context * gf_sp = gguf_init_from_file(out.split_paths[si].c_str(), gp);
        if (!gf_sp) {
            if (err) *err = "failed reading GGUF tensor inventory from split '" + out.split_paths[si] + "'";
            return false;
        }
        const int64_t nts = gguf_get_n_tensors(gf_sp);
        for (int64_t i = 0; i < nts; ++i) {
            const char * nm = gguf_get_tensor_name(gf_sp, i);
            if (nm && nm[0]) out.tensor_names.insert(nm);
        }
        gguf_free(gf_sp);
    }

    if (!ple_path.empty()) {
        struct gguf_context * gf_ple = gguf_init_from_file(ple_path.c_str(), gp);
        if (!gf_ple) {
            if (err) *err = "failed reading GGUF tensor inventory from --ple '" + ple_path + "'";
            return false;
        }
        const int64_t np = gguf_get_n_tensors(gf_ple);
        std::vector<std::string> ple_names;
        ple_names.reserve((size_t) std::max<int64_t>(0, np));
        bool any_missing_in_base = (np > 0) ? false : true;
        for (int64_t i = 0; i < np; ++i) {
            const char * nm = gguf_get_tensor_name(gf_ple, i);
            if (nm && nm[0]) {
                ple_names.emplace_back(nm);
                if (out.tensor_names.find(ple_names.back()) == out.tensor_names.end()) {
                    any_missing_in_base = true;
                    out.ple_exclusive_names.insert(ple_names.back());
                }
            }
        }
        gguf_free(gf_ple);

        if (!skip_ple_if_present_in_base || any_missing_in_base) {
            out.split_paths.push_back(ple_path);
            for (auto & nm : ple_names) out.tensor_names.insert(std::move(nm));
        }
    }

    for (const auto & sp : out.split_paths) {
        std::error_code ec;
        const uint64_t sz = (uint64_t) std::filesystem::file_size(std::filesystem::path(sp), ec);
        if (!ec) out.total_size_bytes += sz;
    }
    return true;
}

bool amp_cal_accepts_cross_precision(
        const AmpCalMetadata & meta,
        const std::string & model_path,
        const std::string & ple_path,
        std::string * note,
        std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    if (meta.topology.tensors.empty()) return fail("cal has no tensor topology to compare");
    AmpModelSource src;
    std::string serr;
    if (!amp_inspect_model_sources(model_path, ple_path, src, &serr, false)) return fail("cannot inspect model: " + serr);
    struct Shape { int64_t ne[4]; ggml_type type; };
    std::unordered_map<std::string, Shape> have;
    std::string arch;
    int64_t block_count = -1;
    int64_t nextn = 0;
    for (const auto & lp : src.split_paths) {
        struct ggml_context * mctx = nullptr;
        struct gguf_init_params gp = { true, &mctx };
        struct gguf_context * g = gguf_init_from_file(lp.c_str(), gp);
        if (!g) return fail("cannot read GGUF " + lp);
        const int64_t aid = gguf_find_key(g, "general.architecture");
        if (aid >= 0 && arch.empty()) {
            arch = gguf_get_val_str(g, aid);
            const int64_t bid = gguf_find_key(g, (arch + ".block_count").c_str());
            if (bid >= 0) block_count = (int64_t) gguf_get_val_u32(g, bid);
            const int64_t nid = gguf_find_key(g, (arch + ".nextn_predict_layers").c_str());
            if (nid >= 0) nextn = (int64_t) gguf_get_val_u32(g, nid);
        }
        for (struct ggml_tensor * t = ggml_get_first_tensor(mctx); t; t = ggml_get_next_tensor(mctx, t)) {
            Shape sh;
            for (int d = 0; d < 4; ++d) sh.ne[d] = t->ne[d];
            sh.type = t->type;
            have[ggml_get_name(t)] = sh;
        }
        gguf_free(g);
        ggml_free(mctx);
    }
    // Identity metadata must be present on both sides: a missing field must not skip the comparison.
    if (meta.arch.empty() || meta.arch == "unknown" || arch.empty()) return fail("architecture missing in the cal or the model; cannot verify the same model");
    if (meta.arch != arch) return fail("architecture differs (cal '" + meta.arch + "', model '" + arch + "')");
    if (meta.n_layers == 0 || block_count < 0) return fail("layer count missing in the cal or the model; cannot verify the same model");
    // the cal records llama_model_n_layer() = block_count - nextn_predict_layers (MTP blocks are not trunk layers)
    const int64_t trunk_layers = block_count - nextn;
    if ((int64_t) meta.n_layers != trunk_layers) {
        return fail("layer count differs (cal " + std::to_string(meta.n_layers) + ", model trunk " + std::to_string(trunk_layers) +
                    " = block_count " + std::to_string(block_count) + " - nextn " + std::to_string(nextn) + ")");
    }
    auto exact = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; };
    // precision rank: quantized 1 < 16-bit 2 < F32 3. Only a strictly lower-precision cal against an exact target is a documented change.
    auto rank = [&](ggml_type t) { return t == GGML_TYPE_F32 ? 3 : (t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) ? 2 : 1; };
    size_t n_diff = 0;
    std::string from_ty, to_ty;
    for (const auto & tr : meta.topology.tensors) {
        auto it = have.find(tr.name);
        if (it == have.end()) return fail("cal tensor '" + tr.name + "' is not in the model");
        for (int d = 0; d < 4; ++d) {
            if (tr.ne[d] != it->second.ne[d]) return fail("tensor '" + tr.name + "' shape differs from the cal");
        }
        if ((int32_t) it->second.type != tr.ggml_type) {
            if (!exact(it->second.type)) {
                return fail("tensor '" + tr.name + "' type differs and the model tensor is not exact (BF16/F16/F32); only a lossless-source model may differ in precision");
            }
            // the serialized type is untrusted: only a real float or quantized type may be a calibration source
            if (tr.ggml_type < 0 || tr.ggml_type >= (int32_t) GGML_TYPE_COUNT ||
                !(exact((ggml_type) tr.ggml_type) || ggml_is_quantized((ggml_type) tr.ggml_type))) {
                return fail("cal tensor '" + tr.name + "' has an invalid or non-weight type id " + std::to_string((long long) tr.ggml_type));
            }
            if (rank((ggml_type) tr.ggml_type) >= rank(it->second.type)) {
                return fail("tensor '" + tr.name + "' cal type is not lower precision than the model tensor (" +
                            ggml_type_name((ggml_type) tr.ggml_type) + " vs " + ggml_type_name(it->second.type) + ")");
            }
            if (n_diff == 0) {
                from_ty = ggml_type_name((ggml_type) tr.ggml_type);
                to_ty   = ggml_type_name(it->second.type);
            }
            ++n_diff;
        }
    }
    if (n_diff == 0) return fail("fingerprint differs but every tensor type and shape matches: file contents differ (a different model or fine-tune); recalibrate");
    if (note) {
        *note = std::to_string(n_diff) + " of " + std::to_string(meta.topology.tensors.size()) + " tensors calibrated at lower precision (e.g. " +
                from_ty + ") than the exact encode source (e.g. " + to_ty + "); shapes, names, arch and layer count identical";
    }
    return true;
}

llama_model * amp_load_model_with_sources(
        const AmpModelSource & src,
        const llama_model_params & mparams) {
    if (src.split_paths.empty()) return nullptr;
    if (src.split_paths.size() == 1) {
        return llama_model_load_from_file(src.split_paths[0].c_str(), mparams);
    }
    std::vector<const char *> split_c;
    split_c.reserve(src.split_paths.size());
    for (const auto & sp : src.split_paths) split_c.push_back(sp.c_str());
    return llama_model_load_from_splits(split_c.data(), split_c.size(), mparams);
}

static bool is_control_delim_marker(const std::string & d) {
    return d.size() >= 4u && d.compare(0, 2, "<|") == 0 && d.compare(d.size() - 2u, 2, "|>") == 0;
}

std::vector<AmpCalibDocSplit> amp_split_calib_text_docs_with_delims(const std::string & text) {
    auto split_on_delims = [&](const std::string & src, const std::vector<std::string> & delims) {
        std::vector<AmpCalibDocSplit> out;
        size_t start = 0;
        while (start < src.size()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            std::string best_delim;
            for (const auto & d : delims) {
                const size_t p = src.find(d, start);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_len = d.size();
                    best_delim = d;
                }
            }
            const size_t end = (best_pos == std::string::npos) ? src.size() : best_pos;
            const std::string ctrl = (best_pos != std::string::npos && is_control_delim_marker(best_delim)) ? best_delim : std::string();
            if (end > start) {
                std::string piece = src.substr(start, end - start);
                if (piece.find_first_not_of(" \t\r\n") != std::string::npos) {
                    out.push_back({ std::move(piece), ctrl });
                } else if (!ctrl.empty() && !out.empty() && out.back().trailing_control.empty()) {
                    out.back().trailing_control = ctrl;
                }
            } else if (!ctrl.empty() && !out.empty() && out.back().trailing_control.empty()) {
                out.back().trailing_control = ctrl;
            }
            if (best_pos == std::string::npos) break;
            start = best_pos + best_len;
        }
        return out;
    };

    std::vector<AmpCalibDocSplit> docs = split_on_delims(text, { "<|endoftext|>", "\n\n\n" });
    if (docs.size() < 8u && text.size() >= 8192u) {
        std::vector<AmpCalibDocSplit> dash_docs = split_on_delims(text, { "<|endoftext|>", "\n\n---\n\n", "\n\n\n" });
        if (dash_docs.size() > docs.size()) {
            docs = std::move(dash_docs);
        }
        if (docs.size() < 8u) {
            std::vector<AmpCalibDocSplit> para_docs;
            const std::vector<AmpCalibDocSplit> src_docs = docs.empty()
                ? std::vector<AmpCalibDocSplit>{{ text, "" }}
                : docs;
            for (const auto & sdoc : src_docs) {
                const size_t base_idx = para_docs.size();
                std::string cur;
                size_t pos = 0;
                while (pos < sdoc.text.size()) {
                    const size_t np = sdoc.text.find("\n\n", pos);
                    const size_t end = (np == std::string::npos) ? sdoc.text.size() : np;
                    if (end > pos) {
                        if (!cur.empty()) cur += "\n\n";
                        cur.append(sdoc.text, pos, end - pos);
                        if (cur.size() >= 4096u) {
                            para_docs.push_back({ std::move(cur), "" });
                            cur.clear();
                        }
                    }
                    if (np == std::string::npos) break;
                    pos = np + 2u;
                }
                if (!cur.empty()) {
                    if (para_docs.size() > base_idx && cur.size() < 512u) {
                        para_docs.back().text += "\n\n";
                        para_docs.back().text += cur;
                    } else {
                        para_docs.push_back({ std::move(cur), "" });
                    }
                }
                if (!sdoc.trailing_control.empty() && para_docs.size() > base_idx) {
                    para_docs.back().trailing_control = sdoc.trailing_control;
                }
            }
            if (para_docs.size() > docs.size()) {
                docs = std::move(para_docs);
            }
        }
    }
    if (docs.empty() && !text.empty()) {
        docs.push_back({ text, "" });
    }
    return docs;
}

std::vector<std::string> amp_split_calib_text_docs(const std::string & text) {
    const std::vector<AmpCalibDocSplit> splits = amp_split_calib_text_docs_with_delims(text);
    std::vector<std::string> docs;
    docs.reserve(splits.size());
    for (const auto & ds : splits) {
        docs.push_back(ds.text);
    }
    return docs;
}

void amp_tokenize_calib_docs_preserving_controls(
        const llama_vocab * vocab,
        const std::vector<AmpCalibDocSplit> & splits,
        std::vector<std::vector<llama_token>> & docs_out,
        std::vector<llama_token> & flat_tokens_out) {
    docs_out.clear();
    flat_tokens_out.clear();
    if (!vocab) return;
    docs_out.reserve(splits.size());
    for (const auto & ds : splits) {
        std::vector<llama_token> dt = common_tokenize(vocab, ds.text, /*add_special=*/false, /*parse_special=*/true);
        if (!ds.trailing_control.empty()) {
            const std::vector<llama_token> ct = common_tokenize(vocab, ds.trailing_control, /*add_special=*/false, /*parse_special=*/true);
            dt.insert(dt.end(), ct.begin(), ct.end());
        }
        if (dt.empty()) continue;
        flat_tokens_out.insert(flat_tokens_out.end(), dt.begin(), dt.end());
        docs_out.push_back(std::move(dt));
    }
}

std::vector<std::vector<llama_token>> amp_pack_deep_context_sequences(
        const std::vector<std::vector<llama_token>> & docs,
        size_t seq_cap,
        llama_token sep_tok,
        const std::function<bool(llama_token)> & is_control_fn,
        size_t max_seqs) {
    std::vector<std::vector<llama_token>> out;
    if (docs.empty() || seq_cap == 0u) return out;

    auto flush_cur = [&](std::vector<llama_token> & cur) {
        if (cur.empty()) return false;
        out.push_back(std::move(cur));
        cur.clear();
        return (max_seqs > 0u && out.size() >= max_seqs);
    };

    std::vector<llama_token> cur;
    for (const auto & d : docs) {
        if (d.empty()) continue;
        if (d.size() > seq_cap) {
            if (flush_cur(cur)) return out;
            // Slice a very long single document linearly without wrapping or duplicating any tokens.
            for (size_t off = 0; off < d.size(); off += seq_cap) {
                const size_t take = std::min(seq_cap, d.size() - off);
                out.emplace_back(d.begin() + (ptrdiff_t) off, d.begin() + (ptrdiff_t) (off + take));
                if (max_seqs > 0u && out.size() >= max_seqs) return out;
            }
            continue;
        }
        const bool need_sep = !cur.empty() && sep_tok >= 0 && !(is_control_fn && is_control_fn(cur.back()));
        const size_t add_len = d.size() + (need_sep ? 1u : 0u);
        if (!cur.empty() && cur.size() + add_len > seq_cap) {
            if (flush_cur(cur)) return out;
        }
        if (!cur.empty() && sep_tok >= 0 && !(is_control_fn && is_control_fn(cur.back()))) {
            cur.push_back(sep_tok);
        }
        cur.insert(cur.end(), d.begin(), d.end());
    }
    (void) flush_cur(cur);
    return out;
}

AmpProbeSchedule amp_plan_probe_schedule(
        const std::vector<size_t> & candidate_chunk_starts,
        int32_t chunk_len,
        size_t pool_end_off,
        int32_t min_stride,
        int64_t max_pos_budget) {
    AmpProbeSchedule sched;
    if (candidate_chunk_starts.empty() || chunk_len < 4 || max_pos_budget <= 0) {
        return sched;
    }
    const int64_t hard_budget = std::min<int64_t>(512LL, max_pos_budget);
    const int32_t stride_eff  = std::max<int32_t>(1, min_stride);

    std::vector<std::pair<size_t, int32_t>> valid_chunks;
    valid_chunks.reserve(candidate_chunk_starts.size());
    for (size_t st : candidate_chunk_starts) {
        const int32_t cur_len = (int32_t) std::min<size_t>((size_t) chunk_len, (pool_end_off > st) ? (pool_end_off - st) : 0u);
        if (cur_len >= 4) {
            valid_chunks.push_back({ st, cur_len });
        }
    }
    if (valid_chunks.empty()) return sched;

    std::vector<std::pair<size_t, int32_t>> chosen;
    if ((int64_t) valid_chunks.size() > hard_budget) {
        chosen.reserve((size_t) hard_budget);
        const size_t vn = valid_chunks.size();
        for (int64_t i = 0; i < hard_budget; ++i) {
            const size_t idx = (size_t) ((i * (int64_t) vn) / hard_budget);
            chosen.push_back(valid_chunks[idx]);
        }
    } else {
        chosen = std::move(valid_chunks);
    }

    const int64_t n_c = (int64_t) chosen.size();
    sched.chunk_starts.reserve((size_t) n_c);
    sched.chunk_positions.reserve((size_t) n_c);

    for (int64_t ci = 0; ci < n_c; ++ci) {
        const int64_t q0 = (ci * hard_budget) / n_c;
        const int64_t q1 = ((ci + 1) * hard_budget) / n_c;
        const int64_t want = q1 - q0;
        const int32_t cur_len = chosen[(size_t) ci].second;
        const int64_t avail_by_stride = ((int64_t) cur_len + stride_eff - 1) / stride_eff;
        const int64_t take = std::min(want, avail_by_stride);

        std::vector<int32_t> pos_list;
        pos_list.reserve((size_t) take);
        if (take == 1) {
            pos_list.push_back((int32_t) ((ci * (int64_t) stride_eff) % (int64_t) cur_len));
        } else if (take > 1) {
            const int32_t eff_stride = std::max<int32_t>(stride_eff, (int32_t) (cur_len / take));
            const int32_t max_span   = (int32_t) ((take - 1) * eff_stride);
            const int32_t slack      = std::max<int32_t>(0, cur_len - 1 - max_span);
            const int32_t phase      = (slack > 0) ? (int32_t) ((ci * 7LL) % (slack + 1)) : 0;
            for (int64_t j = 0; j < take; ++j) {
                const int32_t p = phase + (int32_t) (j * eff_stride);
                if (p < cur_len) pos_list.push_back(p);
            }
        }
        if (!pos_list.empty()) {
            sched.chunk_starts.push_back(chosen[(size_t) ci].first);
            sched.total_positions += (int64_t) pos_list.size();
            sched.chunk_positions.push_back(std::move(pos_list));
        }
    }
    return sched;
}

static bool read_text_file_bounded(const std::string & path, size_t max_bytes, std::string & out, std::string * err = nullptr) {
    out.clear();
    std::ifstream tf(std::filesystem::path(path), std::ios::binary | std::ios::ate);
    if (!tf) {
        if (err) *err = "cannot open text file '" + path + "'";
        return false;
    }
    const auto sz_pos = tf.tellg();
    if (sz_pos < 0) {
        if (err) *err = "failed sizing text file '" + path + "'";
        return false;
    }
    const size_t read_sz = std::min<size_t>((size_t) sz_pos, max_bytes);
    tf.seekg(0, std::ios::beg);
    out.resize(read_sz);
    if (read_sz > 0) {
        tf.read(&out[0], (std::streamsize) read_sz);
        if (!tf) out.resize((size_t) tf.gcount());
    }
    return true;
}

std::string amp_compute_cal_cache_hex(
        const std::array<uint8_t, 32> & model_sha,
        const AmpCalOptions & opts) {
    Sha256 s;
    s.update_str("amp-autocal-v9"); // v9: Winsorized probe (v7 gemini) + A guard overrides / gate mass / routed coverage (v8): older cached calibrations are not reused
    s.update(model_sha.data(), 32);
    if (!opts.ple_path.empty()) {
        s.update_str("ple:");
        s.update_str(opts.ple_path);
        std::array<uint8_t, 32> ple_sha{};
        uint64_t ple_sz = 0;
        if (!fingerprint_file_sha256(opts.ple_path, ple_sha, ple_sz)) {
            return "";
        }
        s.update_pod(ple_sz);
        s.update(ple_sha.data(), 32);
    }
    if (opts.calib_text_path.empty()) {
        s.update_str("builtin-tmpl-v4-ps1");
    } else {
        s.update_str("file-sha-ps1-v2:");
        s.update_str(opts.calib_text_path);
        std::array<uint8_t, 32> fsha{};
        uint64_t fsz = 0;
        if (!fingerprint_file_sha256(opts.calib_text_path, fsha, fsz)) {
            return "";
        }
        s.update_pod(fsz);
        s.update(fsha.data(), 32);
    }
    if (!opts.probe_text_path.empty()) {
        s.update_str("probe-file-sha:");
        s.update_str(opts.probe_text_path);
        std::array<uint8_t, 32> psha{};
        uint64_t psz = 0;
        if (!fingerprint_file_sha256(opts.probe_text_path, psha, psz)) {
            return "";
        }
        s.update_pod(psz);
        s.update(psha.data(), 32);
    }
    s.update_pod(opts.n_tokens);
    s.update_pod(opts.chunk_size);
    const uint8_t bflags = (opts.run_probe ? 1u : 0u) | (opts.compact_cal ? 2u : 0u) |
                           (opts.legacy_mix ? 4u : 0u) | (opts.self_gen ? 8u : 0u) |
                           (opts.allow_degraded_cal ? 16u : 0u) | (opts.allow_incomplete_routed_cal ? 32u : 0u) | (opts.cal_all_outputs ? 64u : 0u) |
                           (opts.probe_raw_mean ? 128u : 0u);
    s.update_pod(bflags);
    const uint32_t pm = (uint32_t) opts.probe_metric;
    s.update_pod(pm);
    s.update_pod(opts.probe_tokens);
    s.update_pod(opts.probe_chunk);
    s.update_pod(opts.probe_stride);
    s.update_pod(opts.probe_rel_mse);
    s.update_pod(opts.probe_max_count);
    if (opts.probe_metric != AMP_PROBE_KLD) {
        s.update_pod(opts.sampler_top_k);
        s.update_pod(opts.sampler_temp);
        s.update_pod(opts.sampler_top_p);
        s.update_pod(opts.sampler_min_p);
    }
    s.update_pod(opts.deep_frac);
    s.update_pod(opts.deep_ctx_len);
    s.update_pod(opts.self_gen_tokens);
    s.update_pod(opts.max_acc_ram_gib);
    s.update_str("agentic-w-v3:");
    s.update_pod(opts.structural_token_weight);
    s.update_pod(opts.high_entropy_weight);
    s.update_pod(opts.high_entropy_nats);
    return Sha256::to_hex(s.finish());
}

AmpCalSummary amp_run_calibration(const AmpCalOptions & opts) {
    AmpCalSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    if (opts.model_path.empty() || opts.out_path.empty()) {
        sum.error_msg = "model_path and out_path are required";
        return sum;
    }

    AmpCalMetadata meta;
    if (!compute_model_source_fingerprint(
            opts.model_path, opts.ple_path,
            meta.model_sha256, meta.model_file_size,
            meta.ple_sha256, meta.ple_file_size)) {
        sum.error_msg = "failed to fingerprint input GGUF/PLE '" + opts.model_path + "'";
        return sum;
    }

    // Build calibration recipe & text/segments (user file OR upgraded 40/25/20/15 + 10% @ 100K built-in corpus).
    AmpCalibMixRecipe recipe;
    recipe.legacy_uniform = opts.legacy_mix;
    recipe.frac_deep_100k = opts.legacy_mix ? 0.0 : std::clamp(opts.deep_frac, 0.0, 0.50);
    recipe.deep_ctx_len   = opts.deep_ctx_len;

    std::string calib_text;
    std::string probe_text;
    std::vector<AmpCalibSegment> calib_segments;
    if (!opts.calib_text_path.empty()) {
        std::string ferr;
        if (!read_text_file_bounded(opts.calib_text_path, 64ULL << 20, calib_text, &ferr)) {
            sum.error_msg = ferr;
            return sum;
        }
        if (calib_text.size() < 256) {
            sum.error_msg = "calibration text file is too small (< 256 bytes)";
            return sum;
        }
    } else {
        // ~4.5 bytes/token average -> build ample text for disjoint calibration + probe tokens.
        const size_t target_bytes = (size_t) std::max<int64_t>(512LL * 1024LL, (opts.n_tokens + opts.probe_tokens) * 6LL);
        calib_segments = build_calibration_segments(target_bytes, recipe);
    }
    if (opts.run_probe && !opts.probe_text_path.empty()) {
        std::string perr;
        if (!read_text_file_bounded(opts.probe_text_path, 16ULL << 20, probe_text, &perr)) {
            sum.error_msg = perr;
            return sum;
        }
        if (probe_text.size() < 128) {
            sum.error_msg = "probe text file is too small (< 128 bytes)";
            return sum;
        }
    }

    llama_backend_init();

    const bool want_deep = (!opts.legacy_mix && recipe.frac_deep_100k > 0.0 && opts.n_tokens >= 32768);
    const double headroom_gib = want_deep ? 3.5 : 2.5;

    AmpModelSource model_src;
    {
        std::string src_err;
        if (!amp_inspect_model_sources(opts.model_path, opts.ple_path, model_src, &src_err)) {
            sum.error_msg = src_err;
            return sum;
        }
    }
    std::vector<AmpRoutedExpected> routed_expected;
    int64_t routed_topk = 0;
    {
        std::string rerr;
        if (!amp_enumerate_routed_tensors(model_src.base_split_paths, routed_expected, &rerr, &routed_topk)) {
            sum.error_msg = rerr;
            return sum;
        }
        size_t n_mtp = 0;
        for (const auto & e : routed_expected) if (e.mtp) ++n_mtp;
        printf("[llama-amp-cal] GGUF lists %zu routed expert tensors (%zu in MTP/nextn layers, not routed by a trunk forward and not required)\n",
               routed_expected.size(), n_mtp);
        fflush(stdout);
    }
    // Stats per routed tensor from the groups the calibrator holds; structural_only fakes route mass so only coverage is judged.
    auto routed_stats = [&](const std::vector<HessAccumState> & groups, const AmpCalMetadata & m, bool structural_only,
                            const std::map<int, GateLayerAcc> * gate_layers) {
        const double exp_events = (!structural_only && routed_topk > 0) ? (double) routed_topk * (double) m.n_tokens_cal : 0.0;
        std::unordered_map<std::string, AmpRoutedStat> out;
        for (const auto & tr : m.topology.tensors) {
            if (tr.name.find("_exps") == std::string::npos || tr.ne[2] <= 1) continue;
            AmpRoutedStat st;
            const uint32_t gid = tr.hess_group_id;
            if (gid != UINT32_MAX && gid < groups.size() && groups[gid].kind != AMP_HESS_NONE) {
                const auto & g = groups[gid];
                st.has_group = true;
                st.n_experts = g.n_experts;
                const auto & cnt = (g.raw_expert_counts.size() == g.expert_counts.size() && !g.raw_expert_counts.empty()) ? g.raw_expert_counts : g.expert_counts;
                for (uint64_t c : cnt) st.raw_total += c;
                if (structural_only) st.raw_total = std::max<uint64_t>(st.raw_total, 1u);
                st.expected_events = exp_events;
                st.has_gate = (g.has_gate_mass != 0);
                if (!st.has_gate && gate_layers && gate_layers->count(tr.layer_idx)) {   // live accumulation (not yet handed to the groups)
                    st.has_gate = true;
                    for (double v : gate_layers->at(tr.layer_idx).sum) st.gate_sum += v;
                } else if (st.has_gate) {
                    for (double v : g.gate_sum) st.gate_sum += v;
                }
                if (st.has_gate) {
                    uint64_t ev = st.raw_total; // reused file: the capture cannot be recounted
                    if (gate_layers) {
                        const auto git = gate_layers->find(tr.layer_idx);
                        ev = (git != gate_layers->end()) ? git->second.events : 0u;
                    }
                    st.gate_events = ev;
                }
            }
            out[tr.name] = st;
        }
        return out;
    };
    auto routed_guard = [&](bool structural_only, const std::vector<HessAccumState> & groups, const AmpCalMetadata & m,
                            const std::map<int, GateLayerAcc> * gl, bool & fail) {
        std::string cerr;
        size_t n_mtp = 0;
        const auto stats = routed_stats(groups, m, structural_only, gl);
        if (!amp_check_routed_coverage(routed_expected, stats, opts.cal_layer_min, opts.cal_layer_max, !structural_only, &cerr, &n_mtp)) {
            if (opts.allow_incomplete_routed_cal) {
                printf("[llama-amp-cal] WARNING --allow-incomplete-routed-cal: writing a calibration with INCOMPLETE routed-expert coverage:\n%s", cerr.c_str());
            } else {
                sum.error_msg = "routed-expert coverage check failed (use --allow-incomplete-routed-cal only to knowingly override):\n" + cerr;
                fail = true;
            }
        }
    };
    const std::vector<std::string> & model_split_paths = model_src.split_paths;
    const std::unordered_set<std::string> & gguf_tensor_names = model_src.tensor_names;
    const uint64_t est_model_size_bytes = std::max<uint64_t>(meta.model_file_size, model_src.total_size_bytes);

    const int32_t eff_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : (opts.cpu_moe && !opts.cpu_only) ? 99
        : amp_estimate_auto_ngl(opts.model_path, est_model_size_bytes, opts.cpu_only, opts.vram_budget_gib, headroom_gib);
    sum.ngl_used = eff_ngl;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = eff_ngl;
    mparams.load_mode    = LLAMA_LOAD_MODE_MMAP;
    // --cpu-moe: routed expert tensors live in host memory (same pattern as llama.cpp --cpu-moe); all else follows ngl.
    // As upstream, the extra MTP draft layer is not covered by the blanket override while it loads (loader rule), so its experts stay on the GPU.
    static const llama_model_tensor_buft_override cpu_moe_ov[2] = { { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    if (opts.cpu_moe && !opts.cpu_only) { mparams.tensor_buft_overrides = cpu_moe_ov; }

    printf("[llama-amp-cal] Loading '%s' (%.2f GiB, splits=%zu, ngl=%d, mode=%s, mix=%s)...\n",
           opts.model_path.c_str(),
           (double) est_model_size_bytes / (1024.0 * 1024.0 * 1024.0),
           model_split_paths.size(),
           eff_ngl,
           opts.cpu_only ? "cpu-only" : "cuda+auto",
           !opts.calib_text_path.empty() ? "custom-file" : (opts.legacy_mix ? "legacy-25/25/25/25" : "v2-40/25/20/15+100K"));
    fflush(stdout);

    llama_model * model = amp_load_model_with_sources(model_src, mparams);
    if (!model) {
        sum.error_msg = "llama_model_load failed for '" + opts.model_path + "'" +
                        (opts.ple_path.empty() ? "" : (" + ple '" + opts.ple_path + "'"));
        return sum;
    }

    char arch_buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        meta.arch = arch_buf;
    } else {
        meta.arch = "unknown";
    }
    meta.n_layers = (uint32_t) std::max<int32_t>(0, llama_model_n_layer(model));
    // Item 7: Qwen4 crops its final FFN to the rows that produce an output, so with strided outputs the last MoE layer sees ~1/16 of the
    // calibration tokens (routing counts, gate mass, Hessians). Such archs get an output row for every token; any arch with --cal-all-outputs.
    const bool cal_all_out = opts.cal_all_outputs || (meta.arch == "qwen4exp");
    if (cal_all_out) { printf("[llama-amp-cal] output rows requested for EVERY calibration token (final-FFN output cropping would otherwise starve the last MoE layer)\n"); }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_threads_eff = (opts.n_threads > 0) ? opts.n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);

    // Optional Pass 0A: Built-in --self-gen on-policy token generation directly from target model!
    std::vector<std::vector<llama_token>> self_gen_seqs;
    if (opts.self_gen && opts.self_gen_tokens > 0) {
        (void) run_self_gen_on_model(
            model, vocab, opts.self_gen_tokens, n_threads_eff,
            opts.self_gen_out_path, opts.self_gen_allow_reuse, opts.verbose, opts.progress_cb,
            self_gen_seqs, sum.self_gen_tokens_generated);
    }

    // Tokenize calibration documents into short/medium sequences + deep continuous sequences + disjoint probe pool.
    std::vector<std::vector<llama_token>> short_docs;
    std::vector<std::vector<llama_token>> deep_docs;
    std::vector<llama_token> tokens; // Flat pool used for discovery & disjoint probe slice
    bool pools_share_source = false;   // item 10: the short and deep pools were built from the same source tokens (copy / packing), so both passes read the same text

    for (auto & sg : self_gen_seqs) {
        if (sg.size() >= 32) {
            tokens.insert(tokens.end(), sg.begin(), sg.end());
            short_docs.push_back(std::move(sg));
        }
    }

    const char * chat_tmpl = llama_model_chat_template(model, nullptr);
    size_t n_templated_segs = 0;
    if (!opts.calib_text_path.empty()) {
        const std::vector<AmpCalibDocSplit> doc_splits = amp_split_calib_text_docs_with_delims(calib_text);
        std::vector<std::vector<llama_token>> split_toks;
        std::vector<llama_token> file_flat_toks;
        amp_tokenize_calib_docs_preserving_controls(vocab, doc_splits, split_toks, file_flat_toks);
        tokens.insert(tokens.end(), file_flat_toks.begin(), file_flat_toks.end());

        const int32_t deep_doc_thresh = std::min<int32_t>(std::max<int32_t>(4096, opts.deep_ctx_len / 6), 16384);
        for (auto & ft : split_toks) {
            if (want_deep && (int32_t) ft.size() >= deep_doc_thresh) {
                deep_docs.push_back(std::move(ft));
            } else {
                short_docs.push_back(std::move(ft));
            }
        }
        // If custom file had only shorter documents, compose coherent deep-context sequences without wrapping/repeating.
        if (want_deep && deep_docs.empty() && !short_docs.empty() && tokens.size() >= 32768u) {
            const size_t target_len = (size_t) std::clamp<int32_t>(opts.deep_ctx_len, 8192, 131072);
            const llama_token eos_sep = llama_vocab_eos(vocab);
            auto is_ctrl_fn = [&](llama_token tk) { return llama_vocab_is_control(vocab, tk); };
            deep_docs = amp_pack_deep_context_sequences(short_docs, target_len, eos_sep, is_ctrl_fn, 8u);
            pools_share_source = true;
        }
        if (short_docs.empty() && !deep_docs.empty()) {
            short_docs = deep_docs;
            pools_share_source = true;
        }
        if ((int64_t) tokens.size() < 64) {
            llama_model_free(model);
            sum.error_msg = "calibration text tokenized to too few tokens (" + std::to_string(tokens.size()) + ")";
            return sum;
        }
        printf("[llama-amp-cal] Custom corpus split into %zu short + %zu deep doc(s), %zu tokens (parse_special=true, controls preserved)\n",
               short_docs.size(), deep_docs.size(), tokens.size());
        fflush(stdout);
    } else {
        for (const auto & seg : calib_segments) {
            bool used_tmpl = false;
            std::vector<llama_token> st = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, &used_tmpl);
            if (used_tmpl) ++n_templated_segs;
            if (st.size() < 32) continue;
            if (tokens.size() < (size_t) (opts.n_tokens + (opts.probe_text_path.empty() ? opts.probe_tokens : 0) + 4096)) {
                tokens.insert(tokens.end(), st.begin(), st.end());
            }
            if (seg.is_deep && want_deep) {
                deep_docs.push_back(std::move(st));
            } else {
                short_docs.push_back(std::move(st));
            }
        }
    }
    if (opts.calib_text_path.empty()) {
        printf("[llama-amp-cal] Chat-templated calibration segments: %zu/%zu (parse_special=true, template=%s)\n",
               n_templated_segs, calib_segments.size(), (chat_tmpl && chat_tmpl[0]) ? "model-native" : "plain-fallback");
        fflush(stdout);
    }

    if (tokens.size() < 64) {
        llama_model_free(model);
        sum.error_msg = "calibration corpus tokenized to too few tokens (" + std::to_string(tokens.size()) + ")";
        return sum;
    }
    std::vector<llama_token> probe_file_tokens;
    if (opts.run_probe && !opts.probe_text_path.empty()) {
        probe_file_tokens = common_tokenize(vocab, probe_text, /*add_special=*/false, /*parse_special=*/true);
        probe_text.clear();
        probe_text.shrink_to_fit();
        if (probe_file_tokens.size() < 64u) {
            llama_model_free(model);
            sum.error_msg = "probe text file tokenized to too few tokens (" + std::to_string(probe_file_tokens.size()) + ")";
            return sum;
        }
    }
    const uint64_t unique_pool_tokens = (uint64_t) tokens.size();   // item 10: before the pool is cycled up to the target below
    const int64_t min_needed = opts.n_tokens + ((opts.run_probe && opts.probe_text_path.empty()) ? opts.probe_tokens : 0);
    if ((int64_t) tokens.size() < min_needed) {
        const std::vector<llama_token> base_toks = tokens;
        const size_t base_n = base_toks.size();
        tokens.reserve((size_t) min_needed);
        while ((int64_t) tokens.size() < min_needed) {
            const size_t copy_n = std::min(base_n, (size_t) min_needed - tokens.size());
            tokens.insert(tokens.end(), base_toks.begin(), base_toks.begin() + (ptrdiff_t) copy_n);
        }
    }

    CalCallbackContext cb_ctx;
    cb_ctx.n_threads = n_threads_eff;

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
    const llama_token bos  = llama_vocab_bos(vocab);
    const bool use_bos     = (bos >= 0 && llama_vocab_get_add_bos(vocab));
    auto apply_sink_if_needed = [&](int32_t local_k, llama_token raw_tk) -> llama_token {
        // Never overwrite BOS or real control/chat delimiters (e.g. <|im_start|>, <|begin_of_text|>) at chunk starts!
        if (local_k == 0 && use_bos && raw_tk != bos && !llama_vocab_is_control(vocab, raw_tk)) {
            return bos;
        }
        return raw_tk;
    };

    AmpCalReader reuse_reader;
    const bool reuse_hess = !opts.reuse_hess_path.empty();
    uint64_t total_toks = 0;

    if (reuse_hess) {
        std::string rerr;
        if (!reuse_reader.open(opts.reuse_hess_path, &rerr)) {
            llama_model_free(model);
            sum.error_msg = "failed opening --reuse-hess '" + opts.reuse_hess_path + "': " + rerr;
            return sum;
        }
        if (reuse_reader.meta().model_sha256 != meta.model_sha256 ||
            reuse_reader.meta().model_file_size != meta.model_file_size) {
            llama_model_free(model);
            sum.error_msg = "--reuse-hess fingerprint mismatch against model";
            return sum;
        }
        if ((!opts.ple_path.empty() || reuse_reader.version() >= AMPCAL_VERSION_V3) &&
            (reuse_reader.meta().ple_sha256 != meta.ple_sha256 ||
             reuse_reader.meta().ple_file_size != meta.ple_file_size)) {
            llama_model_free(model);
            sum.error_msg = "--reuse-hess external PLE fingerprint mismatch against --ple";
            return sum;
        }
        meta.topology     = reuse_reader.meta().topology;
        meta.n_tokens_cal = reuse_reader.meta().n_tokens_cal;
        meta.n_chunks     = reuse_reader.meta().n_chunks;
        meta.n_layers     = reuse_reader.meta().n_layers;
        total_toks        = meta.n_tokens_cal;
        uint32_t max_gid = 0;
        for (const auto & tr : meta.topology.tensors) {
            if (tr.hess_group_id != UINT32_MAX && tr.hess_group_id >= max_gid) max_gid = tr.hess_group_id + 1u;
        }
        cb_ctx.groups.resize(max_gid);
        for (const auto & te : reuse_reader.meta().hess_toc) {
            AmpHessGroupData hg;
            if (te.group_id < cb_ctx.groups.size() && reuse_reader.load_hess_group(te.group_id, hg)) {
                cb_ctx.groups[te.group_id].group_id          = hg.group_id;
                cb_ctx.groups[te.group_id].rep_name          = hg.rep_name;
                cb_ctx.groups[te.group_id].K                 = hg.K;
                cb_ctx.groups[te.group_id].n_experts         = hg.n_experts;
                cb_ctx.groups[te.group_id].kind              = hg.kind;
                cb_ctx.groups[te.group_id].diag_f64          = std::move(hg.diag_f64);
                cb_ctx.groups[te.group_id].expert_counts     = std::move(hg.expert_counts);
                cb_ctx.groups[te.group_id].raw_expert_counts = std::move(hg.raw_expert_counts);
                cb_ctx.groups[te.group_id].has_gate_mass     = hg.has_gate_mass;
                cb_ctx.groups[te.group_id].gate_sum          = std::move(hg.gate_sum);
                cb_ctx.groups[te.group_id].gate_sq           = std::move(hg.gate_sq);
            }
        }
        printf("[llama-amp-cal] Reusing exact Pass-1 Hessians from '%s' (%llu tokens, %zu groups); running Pass-2 probe only\n",
               opts.reuse_hess_path.c_str(), (unsigned long long) total_toks, reuse_reader.meta().hess_toc.size());
        fflush(stdout);
    }

    // ---------------------------------------------------------------------------------------------
    // Pass 0: Fast 32-token Graph Topology Discovery
    // Blocker #1: op_offload=false + moe_cache_size=SIZE_MAX + WEIGHTS buffer + GGUF tensor allowlist!
    // ---------------------------------------------------------------------------------------------
    if (!reuse_hess) {
    {
        llama_context_params dparams = llama_context_default_params();
        dparams.n_ctx             = 64;
        dparams.n_batch           = 64;
        dparams.n_ubatch          = 64;
        dparams.n_threads         = cb_ctx.n_threads;
        dparams.n_threads_batch   = cb_ctx.n_threads;
        dparams.op_offload        = false;    // Blocker #1: no scheduler temporary weight copies
        dparams.moe_cache_size    = SIZE_MAX; // Blocker #1: disable auto MoE expert cache banks!
        dparams.cb_eval           = cal_eval_callback;
        dparams.cb_eval_user_data = &cb_ctx;

        llama_context * lctx_disc = llama_init_from_model(model, dparams);
        if (!lctx_disc) {
            llama_model_free(model);
            sum.error_msg = "llama_init_from_model failed for Pass 0 graph discovery";
            return sum;
        }

        common_batch disc_batch(lctx_disc);
        cb_ctx.phase = CalCallbackContext::PHASE_DISCOVER;
        cb_ctx.inspector.reset(/*require_weights_buffer=*/true);
        cb_ctx.inspector.set_allowed_weight_names(gguf_tensor_names);
        llama_memory_clear(llama_get_memory(lctx_disc), true);
        disc_batch.clear();
        const int32_t disc_n = std::min<int32_t>(32, (int32_t) tokens.size());
        for (int32_t k = 0; k < disc_n; ++k) {
            const llama_token tk = apply_sink_if_needed(k, tokens[(size_t) k]);
            disc_batch.add(tk, k, 0, /*output=*/true); // output=true ensures output.weight is included in graph!
        }
        const int rc_disc = llama_process(lctx_disc, LLAMA_PROCESS_TYPE_DECODE, disc_batch.get());
        if (rc_disc != 0) {
            llama_free(lctx_disc);
            llama_model_free(model);
            sum.error_msg = "Pass 0 graph discovery forward pass failed";
            return sum;
        }
        llama_synchronize(lctx_disc);
        meta.topology = cb_ctx.inspector.finalize();
        llama_free(lctx_disc);
    }

    // ---------------------------------------------------------------------------------------------
    // B4: Plan Hessian Accumulator Modes & Enforce Host RAM Budget BEFORE Allocating Pass 1 Buffers
    // ---------------------------------------------------------------------------------------------
    uint32_t max_gid = 0;
    for (const auto & tr : meta.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX && tr.hess_group_id >= max_gid) {
            max_gid = tr.hess_group_id + 1u;
        }
    }
    cb_ctx.groups.resize(max_gid);
    std::vector<uint8_t> group_inited(max_gid, 0);
    std::vector<uint8_t> group_is_moe_id(max_gid, 0);
    for (const auto & site : cb_ctx.inspector.matmul_sites()) {
        if (site.is_moe_id && site.hess_group_id < max_gid) {
            group_is_moe_id[site.hess_group_id] = 1u;
        }
    }

    const int64_t eff_moe_small_k = std::min<int64_t>(opts.moe_small_k_cap, AMP_CAL_MAX_CUDA_TILE);
    const bool use_layer_range = (opts.cal_layer_min >= 0 || opts.cal_layer_max >= 0);
    if (use_layer_range && (opts.cal_layer_min < 0 || opts.cal_layer_max < opts.cal_layer_min)) {
        llama_model_free(model);
        sum.error_msg = "invalid --cal-layer-range: require 0 <= L0 <= L1";
        return sum;
    }
    // Compute canonical layer index per Hessian group across ALL member tensors (independent of DFS order).
    std::vector<int32_t> group_layer_idx(max_gid, -1);
    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || gid >= max_gid) continue;
        if (tr.layer_idx >= 0) {
            if (group_layer_idx[gid] < 0 || tr.layer_idx < group_layer_idx[gid]) {
                group_layer_idx[gid] = tr.layer_idx;
            }
        }
    }

    size_t total_acc_bytes = 0;

    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || group_inited[gid]) continue;
        group_inited[gid] = 1;

        if (use_layer_range) {
            const int32_t gl = group_layer_idx[gid];
            const bool in_range = (gl >= 0)
                ? (gl >= opts.cal_layer_min && gl <= opts.cal_layer_max)
                : (opts.cal_layer_min == 0);
            if (!in_range) {
                cb_ctx.groups[gid].group_id = gid;
                cb_ctx.groups[gid].kind     = AMP_HESS_NONE;
                continue;
            }
        }

        auto & g = cb_ctx.groups[gid];
        g.group_id  = gid;
        g.rep_name  = tr.name;
        g.K         = tr.ne[0];
        const bool is_moe_group = (group_is_moe_id[gid] != 0u) || (tr.is_moe_3d != 0u);
        g.n_experts = is_moe_group ? std::max<int64_t>(1, tr.ne[2]) : 1;

        const bool is_unaligned = (g.n_experts > 1) && amp_is_unaligned_moe_name(g.rep_name);
        if (opts.compact_cal || g.K > opts.max_full_k) {
            g.kind = AMP_HESS_DIAG_ONLY;
        } else if (!is_moe_group) {
            g.kind = AMP_HESS_FULL_TRIU;
        } else if (g.n_experts > 1 && g.K <= eff_moe_small_k) {
            g.kind = AMP_HESS_MOE_PER_EXPERT_FULL;
        } else if (is_unaligned) {
            // Unaligned intermediate states (ffn_down_exps) MUST NEVER fall back to MOE_SHARED_PLUS_DIAG!
            g.kind = AMP_HESS_DIAG_ONLY;
        } else {
            g.kind = AMP_HESS_MOE_SHARED_PLUS_DIAG;
        }
        total_acc_bytes += group_acc_bytes(g);
        cb_ctx.rep_name_to_group[g.rep_name] = gid;
    }

    const uint64_t avail_ram = get_available_host_ram_bytes();
    uint64_t ram_budget = 8ULL << 30;
    if (opts.max_acc_ram_gib > 0.0) {
        ram_budget = (uint64_t) (opts.max_acc_ram_gib * 1024.0 * 1024.0 * 1024.0);
    } else if (avail_ram > 0) {
        ram_budget = std::clamp<uint64_t>(avail_ram / 2u, 4ULL << 30, 32ULL << 30);
        ram_budget = std::min<uint64_t>(ram_budget, (avail_ram * 3u) / 4u);
    }

    uint32_t n_downgraded = 0;
    while (total_acc_bytes > (size_t) ram_budget) {
        int best_idx = -1;
        size_t best_bytes = 0;
        AmpHessKind next_kind = AMP_HESS_NONE;

        for (int stage = 0; stage < 3 && best_idx < 0; ++stage) {
            const AmpHessKind target_kind = (stage == 0) ? AMP_HESS_MOE_PER_EXPERT_FULL
                                          : (stage == 1) ? AMP_HESS_FULL_TRIU
                                                         : AMP_HESS_MOE_SHARED_PLUS_DIAG;
            for (size_t i = 0; i < cb_ctx.groups.size(); ++i) {
                if (cb_ctx.groups[i].kind != target_kind) continue;
                const bool g_unaligned = (cb_ctx.groups[i].n_experts > 1) &&
                    amp_is_unaligned_moe_name(cb_ctx.groups[i].rep_name);
                const AmpHessKind demote_kind = (stage == 0 && !g_unaligned)
                    ? AMP_HESS_MOE_SHARED_PLUS_DIAG
                    : AMP_HESS_DIAG_ONLY;
                const size_t b = group_acc_bytes(cb_ctx.groups[i]);
                if (b > best_bytes) {
                    best_bytes = b;
                    best_idx   = (int) i;
                    next_kind  = demote_kind;
                }
            }
        }
        if (best_idx < 0) break;

        auto & g = cb_ctx.groups[(size_t) best_idx];
        const size_t old_b = group_acc_bytes(g);
        g.kind = next_kind;
        const size_t new_b = group_acc_bytes(g);
        total_acc_bytes = (total_acc_bytes >= old_b) ? (total_acc_bytes - old_b + new_b) : new_b;
        ++n_downgraded;
    }

    if (n_downgraded > 0) {
        printf("[llama-amp-cal] RAM budget %.2f GiB: auto-downgraded %u largest-K Hessian group(s) -> %.2f GiB\n",
               (double) ram_budget / (1024.0 * 1024.0 * 1024.0),
               n_downgraded,
               (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    if (opts.max_acc_ram_gib > 0.0 && (uint64_t) total_acc_bytes > ram_budget) {
        llama_model_free(model);
        sum.error_msg = "Pass 1 accumulators require " +
                        std::to_string((double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0)) +
                        " GiB even after diagonal downgrade, exceeding explicit --max-acc-ram (" +
                        std::to_string(opts.max_acc_ram_gib) + " GiB)";
        return sum;
    }

    if (avail_ram > 0 && (uint64_t) total_acc_bytes > (avail_ram * 85u) / 100u) {
        llama_model_free(model);
        sum.error_msg = "Pass 1 accumulators require " +
                        std::to_string((double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0)) +
                        " GiB, exceeding 85% of available host RAM (" +
                        std::to_string((double) avail_ram / (1024.0 * 1024.0 * 1024.0)) +
                        " GiB); pass --compact-cal or lower --max-acc-ram";
        return sum;
    }

    // Allocate Pass 1 accumulators now that RAM budget is verified safe!
    const double eff_struct_w = std::clamp(opts.structural_token_weight, 1.0, 16.0);
    cb_ctx.weighting_active = (eff_struct_w > 1.0 + 1e-6);
    if (cb_ctx.weighting_active) {
        cb_ctx.group_expert_w_sums.resize(cb_ctx.groups.size());
        cb_ctx.group_expert_w2_sums.resize(cb_ctx.groups.size());
    }
    for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {
        auto & g = cb_ctx.groups[gi];
        if (g.kind == AMP_HESS_NONE) continue;
        if (cb_ctx.weighting_active) {
            cb_ctx.group_expert_w_sums[gi].assign((size_t) std::max<int64_t>(1, g.n_experts), 0.0);
            cb_ctx.group_expert_w2_sums[gi].assign((size_t) std::max<int64_t>(1, g.n_experts), 0.0);
        }
        const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
        if (g.kind == AMP_HESS_DIAG_ONLY) {
            g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
        } else if (g.kind == AMP_HESS_FULL_TRIU) {
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.diag_f64.assign((size_t) g.K, 0.0);
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.expert_triu_f64.assign((size_t) g.n_experts * n_tri, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
        } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
            g.shared_triu_f64.assign(n_tri, 0.0);
            g.diag_f64.assign((size_t) g.n_experts * (size_t) g.K, 0.0);
            g.expert_counts.assign((size_t) g.n_experts, 0u);
        }
    }

    for (const auto & tr : meta.topology.tensors) {
        const uint32_t gid = tr.hess_group_id;
        if (gid == UINT32_MAX || gid >= cb_ctx.groups.size()) continue;
        const auto & g = cb_ctx.groups[gid];
        if (g.kind == AMP_HESS_NONE || g.n_experts <= 1 || tr.layer_idx < 0) continue;
        cb_ctx.moe_layers_active.insert(tr.layer_idx);
        cb_ctx.layer_n_expert[tr.layer_idx] = g.n_experts;
    }

    {
        bool fail = false;
        routed_guard(/*structural_only=*/true, cb_ctx.groups, meta, nullptr, fail);
        if (fail) { llama_model_free(model); return sum; }
    }

    printf("[llama-amp-cal] Discovered arch='%s': %zu linear tensors -> %u unique Hessian groups "
           "| %zu PIS norms | %zu SwiGLU triplets | %zu head-norm folds (acc RAM %.2f GiB / budget %.2f GiB)\n",
           meta.arch.c_str(),
           meta.topology.tensors.size(),
           max_gid,
           meta.topology.pis_groups.size(),
           meta.topology.swiglu_triplets.size(),
           meta.topology.head_norm_folds.size(),
           (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0),
           (double) ram_budget / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);

    // ---------------------------------------------------------------------------------------------
    // Pass 1: Fast Dynamic-ub (4096) GPU-Streaming Hessian Calibration + Continuous 100K-Depth Slice
    // ---------------------------------------------------------------------------------------------
    const auto t_cal0 = std::chrono::steady_clock::now();
    total_toks = 0;
    uint64_t deep_toks  = 0;
    uint32_t chunks_done = 0;

    const int64_t deep_target = (want_deep && !deep_docs.empty())
        ? (int64_t) std::llround((double) opts.n_tokens * recipe.frac_deep_100k)
        : 0LL;
    const int64_t short_target = std::max<int64_t>(0, opts.n_tokens - deep_target);

    // 1A: Short & Medium Multi-Domain Documents (dynamic ub=4096, SJ-KVaRN 4/4 KV, strided output logits)
    std::vector<size_t> short_doc_offs(short_docs.size(), 0u);
    std::vector<uint64_t> short_doc_fed(short_docs.size(), 0u);   // tokens fed from each short doc so far (item 10: actual reuse, not pool size)
    uint64_t short_repeated_toks = 0;
    size_t short_doc_idx = 0;
    auto run_short_pass = [&](int64_t stop_total_toks, const char * phase_label) -> bool {
        if ((int64_t) total_toks >= stop_total_toks || short_docs.empty()) return true;
        const int32_t model_ctx_train = llama_model_n_ctx_train(model);
        const int32_t raw_short_want  = opts.legacy_mix ? std::max<int32_t>(512, chunk_sz) : std::max<int32_t>(8192, chunk_sz);
        const int32_t short_ctx_want  = (model_ctx_train > 0) ? std::min<int32_t>(raw_short_want, model_ctx_train) : raw_short_want;
        int32_t eff_ub = 0, eff_ctx = 0;
        bool used_sjkvarn4 = false;
        llama_context * lctx_cal = init_cal_context_dynamic_ub(
            model, short_ctx_want, chunk_sz, cb_ctx.n_threads, !opts.cpu_only, &cb_ctx, eff_ub, eff_ctx, used_sjkvarn4);
        if (!lctx_cal) {
            llama_model_free(model);
            sum.error_msg = std::string("llama_init_from_model failed for Pass 1 ") + phase_label;
            return false;
        }
        if (sum.ub_used == 0) sum.ub_used = eff_ub;
        printf("[llama-amp-cal] Pass 1A %s: target=%lld tokens (cur=%llu) | ub=%d | n_ctx=%d | KV=%s\n",
               phase_label, (long long) stop_total_toks, (unsigned long long) total_toks,
               eff_ub, eff_ctx, used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default");
        fflush(stdout);

        common_batch cal_batch(lctx_cal);
        cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;

        const bool multi_docs = (short_docs.size() > 1);
        while ((int64_t) total_toks < stop_total_toks) {
            const size_t cur_d = short_doc_idx % short_docs.size();
            const auto & doc = short_docs[cur_d];
            if (doc.empty()) { ++short_doc_idx; continue; }

            llama_memory_clear(llama_get_memory(lctx_cal), true);
            int32_t pos = 0;
            const int32_t doc_cap = (multi_docs && doc.size() <= (size_t) eff_ctx)
                ? (int32_t) doc.size()
                : eff_ctx;
            const int32_t max_doc_ctx = std::min<int32_t>(doc_cap, (int32_t) std::min<int64_t>(stop_total_toks - (int64_t) total_toks, (int64_t) doc_cap));
            const size_t seq_start_off = (multi_docs && doc.size() <= (size_t) eff_ctx) ? 0u : short_doc_offs[cur_d];

            while (pos < max_doc_ctx && (int64_t) total_toks < stop_total_toks) {
                const int32_t step_n = std::min<int32_t>({
                    eff_ub,
                    max_doc_ctx - pos,
                    (int32_t) std::min<int64_t>((int64_t) eff_ub, stop_total_toks - (int64_t) total_toks)
                });
                if (step_n <= 0) break;

                // Stride lm_head output positions to <= 256 per ubatch so ub=4096 never blows logits VRAM!
                const int32_t out_stride = cal_all_out ? 1 : std::max<int32_t>(1, step_n / 256);
                cal_batch.clear();
                std::vector<float> batch_sqrt_w, batch_out_sqrt_w;
                double w_sum = 0.0, out_w_sum = 0.0;
                bool has_w = false, out_has_w = false;
                std::vector<std::string> step_pieces;
                std::vector<uint8_t> step_want_out;
                if (cb_ctx.weighting_active) {
                    step_pieces.resize((size_t) step_n);
                    step_want_out.resize((size_t) step_n, 0u);
                }
                for (int32_t k = 0; k < step_n; ++k) {
                    const size_t ti = (seq_start_off + (size_t) pos + (size_t) k) % doc.size();
                    const llama_token raw_tk = doc[ti];
                    const llama_token tk = (pos == 0) ? apply_sink_if_needed(k, raw_tk) : raw_tk;
                    const bool want_out = ((k % out_stride) == 0 || k + 1 == step_n);
                    cal_batch.add(tk, pos + k, 0, want_out);
                    if (cb_ctx.weighting_active) {
                        char pbuf[128];
                        const int pn = llama_token_to_piece(vocab, tk, pbuf, sizeof(pbuf), 0, true);
                        if (pn > 0) step_pieces[(size_t) k].assign(pbuf, (size_t) std::min<int>(pn, (int) sizeof(pbuf)));
                        step_want_out[(size_t) k] = want_out ? 1u : 0u;
                    }
                }
                if (cb_ctx.weighting_active) {
                    const std::vector<float> step_w = amp_compute_token_weights(step_pieces, eff_struct_w);
                    batch_sqrt_w.resize((size_t) step_n);
                    for (int32_t k = 0; k < step_n; ++k) {
                        const float wt = step_w[(size_t) k];
                        const float sw = std::sqrt(wt);
                        batch_sqrt_w[(size_t) k] = sw;
                        w_sum += (double) wt;
                        if (wt > 1.0f + 1e-6f) has_w = true;
                        if (step_want_out[(size_t) k]) {
                            batch_out_sqrt_w.push_back(sw);
                            out_w_sum += (double) wt;
                            if (wt > 1.0f + 1e-6f) out_has_w = true;
                        }
                    }
                }
                cb_ctx.cur_batch_sqrt_w     = cb_ctx.weighting_active ? &batch_sqrt_w : nullptr;
                cb_ctx.cur_batch_w_sum      = cb_ctx.weighting_active ? w_sum : (double) step_n;
                cb_ctx.cur_batch_has_w      = has_w;
                cb_ctx.cur_batch_out_sqrt_w = cb_ctx.weighting_active ? &batch_out_sqrt_w : nullptr;
                cb_ctx.cur_batch_out_w_sum  = cb_ctx.weighting_active ? out_w_sum : (double) batch_out_sqrt_w.size();
                cb_ctx.cur_batch_out_has_w  = out_has_w;
                if (llama_process(lctx_cal, LLAMA_PROCESS_TYPE_DECODE, cal_batch.get()) != 0 || cb_ctx.had_error) {
                    cb_ctx.cur_batch_sqrt_w = nullptr;
                    cb_ctx.cur_batch_out_sqrt_w = nullptr;
                    sum.error_msg = cb_ctx.had_error ? cb_ctx.error_msg : "calibration forward pass failed at chunk " + std::to_string(chunks_done);
                    llama_free(lctx_cal);
                    llama_model_free(model);
                    return false;
                }
                cb_ctx.cur_batch_sqrt_w     = nullptr;
                cb_ctx.cur_batch_out_sqrt_w = nullptr;
                pos             += step_n;
                if (!multi_docs || doc.size() > (size_t) eff_ctx) {
                    short_doc_offs[cur_d] = (seq_start_off + (size_t) pos) % doc.size();
                }
                total_toks      += (uint64_t) step_n;
                {   // anything fed beyond one full pass over this document is a repeat
                    const uint64_t f0 = short_doc_fed[cur_d], f1 = f0 + (uint64_t) step_n;
                    const uint64_t len = (uint64_t) doc.size();
                    short_repeated_toks += f1 - std::max<uint64_t>(f0, std::min<uint64_t>(f1, len)) ;
                    short_doc_fed[cur_d] = f1;
                }
                ++chunks_done;

                if (chunks_done == 1 && !opts.allow_incomplete_routed_cal) {
                    // Fail after the FIRST chunk, not after hours: every routed layer must already show tokens x top-k events and a consistent gate
                    // capture. A layer whose final FFN is cropped to the output rows shows a fraction of that (fix: --cal-all-outputs).
                    AmpCalMetadata m1 = meta;
                    m1.n_tokens_cal = total_toks;
                    std::string e1; size_t n_mtp1 = 0;
                    const auto st1 = routed_stats(cb_ctx.groups, m1, /*structural_only=*/false, &cb_ctx.gate_layers);
                    if (!amp_check_routed_coverage(routed_expected, st1, opts.cal_layer_min, opts.cal_layer_max, true, &e1, &n_mtp1)) {
                        sum.error_msg = "routed-expert coverage is already wrong after the first calibration chunk (" + std::to_string((unsigned long long) total_toks) +
                                        " tokens); not spending the full run on it. If the failing layers saw only part of the tokens, rerun with --cal-all-outputs. "
                                        "--allow-incomplete-routed-cal overrides:\n" + e1;
                        llama_free(lctx_cal);
                        llama_model_free(model);
                        return false;
                    }
                    printf("[llama-amp-cal] first-chunk check OK: every routed layer saw tokens x top-k routed events and the gate capture agrees\n");
                }

                if (opts.progress_cb) {
                    const double frac = std::min(1.0, (double) total_toks / (double) std::max<int64_t>(1, opts.n_tokens));
                    opts.progress_cb("calibrate", frac, std::to_string(total_toks) + "/" + std::to_string(opts.n_tokens) + " tok (ub=" + std::to_string(eff_ub) + ")");
                }
                if (opts.verbose || chunks_done == 1 || (chunks_done % 16 == 0) || (int64_t) total_toks >= stop_total_toks) {
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
                    printf("[llama-amp-cal] Chunk %u | %llu/%lld tok (%.0f tok/s, ub=%d)\n",
                           chunks_done, (unsigned long long) total_toks, (long long) opts.n_tokens,
                           dt > 0.0 ? ((double) total_toks / dt) : 0.0, eff_ub);
                    fflush(stdout);
                }
            }
            ++short_doc_idx;
        }
        llama_free(lctx_cal);
        return true;
    };

    if (short_target > 0) {
        if (!run_short_pass(short_target, "short/medium streaming")) return sum;
    }

    // 1B: Genuine Continuous Deep-Context Calibration Slice (distinct docs packed without repeating!)
    if (deep_target > 0 && !deep_docs.empty()) {
        const int32_t raw_train = llama_model_n_ctx_train(model);
        const int32_t model_ctx_train = (raw_train > 0) ? raw_train : opts.deep_ctx_len;
        const int32_t want_deep_ctx = std::min<int32_t>(
            std::min<int32_t>(opts.deep_ctx_len, model_ctx_train),
            (int32_t) std::min<int64_t>(deep_target, 131072LL));
        int32_t deep_ub = 0, deep_ctx = 0;
        bool deep_used_sjkvarn4 = false;
        llama_context * lctx_deep = init_cal_context_dynamic_ub(
            model, want_deep_ctx, chunk_sz, cb_ctx.n_threads, !opts.cpu_only, &cb_ctx, deep_ub, deep_ctx, deep_used_sjkvarn4);
        if (lctx_deep) {
            if (sum.ub_used == 0) sum.ub_used = deep_ub;
            const llama_token eos_sep = llama_vocab_eos(vocab);
            auto is_ctrl_fn = [&](llama_token tk) { return llama_vocab_is_control(vocab, tk); };
            const std::vector<std::vector<llama_token>> deep_seqs =
                amp_pack_deep_context_sequences(deep_docs, (size_t) deep_ctx, eos_sep, is_ctrl_fn, 0u);
            printf("[llama-amp-cal] Pass 1B deep-context streaming: target=%lld tokens | ctx_cap=%d | seqs=%zu | ub=%d | KV=%s\n",
                   (long long) deep_target, deep_ctx, deep_seqs.size(), deep_ub, deep_used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default");
            fflush(stdout);

            common_batch deep_batch(lctx_deep);
            cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;

            int32_t max_depth_seen = 0;
            for (size_t dseq_idx = 0; dseq_idx < deep_seqs.size() && (int64_t) deep_toks < deep_target; ++dseq_idx) {
                const auto & seq = deep_seqs[dseq_idx];
                if (seq.empty()) continue;

                // Clear KV ONCE per unique deep sequence, then stream linearly without ever wrapping!
                llama_memory_clear(llama_get_memory(lctx_deep), true);
                int32_t pos = 0;
                const int32_t seq_cap = (int32_t) std::min<int64_t>({
                    (int64_t) deep_ctx,
                    (int64_t) seq.size(),
                    deep_target - (int64_t) deep_toks
                });
                max_depth_seen = std::max(max_depth_seen, seq_cap);

                while (pos < seq_cap) {
                    const int32_t step_n = std::min<int32_t>(deep_ub, seq_cap - pos);
                    const int32_t out_stride = cal_all_out ? 1 : std::max<int32_t>(1, step_n / 128);
                    deep_batch.clear();
                    std::vector<float> deep_sqrt_w, deep_out_sqrt_w;
                    double w_sum = 0.0, out_w_sum = 0.0;
                    bool has_w = false, out_has_w = false;
                    std::vector<std::string> d_pieces;
                    std::vector<uint8_t> d_want_out;
                    if (cb_ctx.weighting_active) {
                        d_pieces.resize((size_t) step_n);
                        d_want_out.resize((size_t) step_n, 0u);
                    }
                    for (int32_t k = 0; k < step_n; ++k) {
                        const llama_token raw_tk = seq[(size_t) pos + (size_t) k];
                        const llama_token tk = (pos == 0) ? apply_sink_if_needed(k, raw_tk) : raw_tk;
                        const bool want_out = ((k % out_stride) == 0 || k + 1 == step_n);
                        deep_batch.add(tk, pos + k, 0, want_out);
                        if (cb_ctx.weighting_active) {
                            char pbuf[128];
                            const int pn = llama_token_to_piece(vocab, tk, pbuf, sizeof(pbuf), 0, true);
                            if (pn > 0) d_pieces[(size_t) k].assign(pbuf, (size_t) std::min<int>(pn, (int) sizeof(pbuf)));
                            d_want_out[(size_t) k] = want_out ? 1u : 0u;
                        }
                    }
                    if (cb_ctx.weighting_active) {
                        const std::vector<float> d_w = amp_compute_token_weights(d_pieces, eff_struct_w);
                        deep_sqrt_w.resize((size_t) step_n);
                        for (int32_t k = 0; k < step_n; ++k) {
                            const float wt = d_w[(size_t) k];
                            const float sw = std::sqrt(wt);
                            deep_sqrt_w[(size_t) k] = sw;
                            w_sum += (double) wt;
                            if (wt > 1.0f + 1e-6f) has_w = true;
                            if (d_want_out[(size_t) k]) {
                                deep_out_sqrt_w.push_back(sw);
                                out_w_sum += (double) wt;
                                if (wt > 1.0f + 1e-6f) out_has_w = true;
                            }
                        }
                    }
                    cb_ctx.cur_batch_sqrt_w     = cb_ctx.weighting_active ? &deep_sqrt_w : nullptr;
                    cb_ctx.cur_batch_w_sum      = cb_ctx.weighting_active ? w_sum : (double) step_n;
                    cb_ctx.cur_batch_has_w      = has_w;
                    cb_ctx.cur_batch_out_sqrt_w = cb_ctx.weighting_active ? &deep_out_sqrt_w : nullptr;
                    cb_ctx.cur_batch_out_w_sum  = cb_ctx.weighting_active ? out_w_sum : (double) deep_out_sqrt_w.size();
                    cb_ctx.cur_batch_out_has_w  = out_has_w;
                    if (llama_process(lctx_deep, LLAMA_PROCESS_TYPE_DECODE, deep_batch.get()) != 0 || cb_ctx.had_error) {
                        cb_ctx.cur_batch_sqrt_w = nullptr;
                        cb_ctx.cur_batch_out_sqrt_w = nullptr;
                        sum.error_msg = cb_ctx.had_error ? cb_ctx.error_msg : "deep-context calibration failed at pos " + std::to_string(pos);
                        llama_free(lctx_deep);
                        llama_model_free(model);
                        return sum;
                    }
                    cb_ctx.cur_batch_sqrt_w     = nullptr;
                    cb_ctx.cur_batch_out_sqrt_w = nullptr;
                    pos                    += step_n;
                    deep_toks              += (uint64_t) step_n;
                    sum.deep_unique_tokens += (uint64_t) step_n;
                    total_toks             += (uint64_t) step_n;
                    ++chunks_done;

                    if (opts.progress_cb) {
                        const double frac = std::min(1.0, (double) total_toks / (double) std::max<int64_t>(1, opts.n_tokens));
                        opts.progress_cb("calibrate-100k", frac, "deep pos " + std::to_string(pos) + "/" + std::to_string(seq_cap));
                    }
                    if (opts.verbose || (pos % (deep_ub * 4) == 0) || pos >= seq_cap) {
                        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
                        printf("[llama-amp-cal]   deep seq %zu pos %d/%d | total %llu/%lld tok (%.0f tok/s)\n",
                               dseq_idx + 1, pos, seq_cap, (unsigned long long) total_toks,
                               (long long) opts.n_tokens, dt > 0.0 ? ((double) total_toks / dt) : 0.0);
                        fflush(stdout);
                    }
                }
            }
            sum.deep_ctx_achieved = max_depth_seen;
            llama_free(lctx_deep);
            printf("[llama-amp-cal] Pass 1B deep summary: unique=%llu repeated=%llu max_depth=%d\n",
                   (unsigned long long) sum.deep_unique_tokens,
                   (unsigned long long) sum.deep_repeated_tokens,
                   sum.deep_ctx_achieved);
            fflush(stdout);
            if ((int64_t) total_toks < opts.n_tokens && !short_docs.empty()) {
                printf("[llama-amp-cal] Unique deep sequences exhausted at %llu/%lld tokens; topping up via short/medium pass\n",
                       (unsigned long long) total_toks, (long long) opts.n_tokens);
                if (!run_short_pass(opts.n_tokens, "short top-up after unique deep docs")) return sum;
            }
        } else {
            printf("[llama-amp-cal] WARNING: deep-context context init failed (VRAM tight); recovering missing tokens via short/medium pass\n");
            if ((int64_t) total_toks < opts.n_tokens && !run_short_pass(opts.n_tokens, "fallback short top-up")) {
                return sum;
            }
        }
    }

    const double cal_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
    sum.deep_tokens_processed = deep_toks;
    sum.cal_tokens_per_sec    = (cal_elapsed > 0.0) ? ((double) total_toks / cal_elapsed) : 0.0;

    meta.n_tokens_cal = total_toks;
    meta.n_chunks     = chunks_done;

    if (!reuse_hess) {   // item 10: a reported million tokens must be a million tokens of the evidence that was asked for
        sum.unique_source_tokens = unique_pool_tokens;
        const uint64_t short_fed_total = (total_toks > deep_toks) ? (total_toks - deep_toks) : 0u;
        // Both passes start at the beginning of the same source: whatever the deep pass reads was already read by the short pass.
        const uint64_t cross_pass = pools_share_source ? std::min<uint64_t>(short_fed_total, deep_toks) : 0u;
        sum.repeated_tokens      = short_repeated_toks + sum.deep_repeated_tokens + cross_pass;
        if (opts.self_gen && opts.self_gen_tokens > 0 && (int64_t) sum.self_gen_tokens_generated < opts.self_gen_tokens)
            sum.self_gen_shortfall_tokens = (uint64_t) opts.self_gen_tokens - sum.self_gen_tokens_generated;
        const int64_t deep_wanted = want_deep ? (int64_t) std::llround((double) opts.n_tokens * recipe.frac_deep_100k) : 0LL;
        if (deep_wanted > 0 && (int64_t) deep_toks < deep_wanted - deep_wanted / 10)
            sum.deep_shortfall_tokens = (uint64_t) deep_wanted - deep_toks;
        printf("[llama-amp-cal] Evidence: %llu tokens fed from %llu unique source tokens (%llu repeated) | deep-context %llu of %lld requested | self-gen %llu of %lld requested\n",
               (unsigned long long) total_toks, (unsigned long long) sum.unique_source_tokens, (unsigned long long) sum.repeated_tokens,
               (unsigned long long) deep_toks, (long long) deep_wanted, (unsigned long long) sum.self_gen_tokens_generated, (long long) (opts.self_gen ? opts.self_gen_tokens : 0));
        std::string deg;
        if (sum.repeated_tokens > 0)
            deg += "  - " + std::to_string((unsigned long long) sum.repeated_tokens) + " of " + std::to_string((unsigned long long) total_toks) + " calibration tokens are repeats: the corpus holds only " + std::to_string((unsigned long long) sum.unique_source_tokens) + " unique tokens\n";
        if (sum.deep_shortfall_tokens > 0)
            deg += "  - the deep-context slice got " + std::to_string((unsigned long long) deep_toks) + " of " + std::to_string((long long) deep_wanted) + " requested tokens (replaced by ordinary short/medium samples)\n";
        if (sum.self_gen_shortfall_tokens > 0)
            deg += "  - --self-gen produced " + std::to_string((unsigned long long) sum.self_gen_tokens_generated) + " of " + std::to_string((long long) opts.self_gen_tokens) + " requested tokens\n";
        if (!deg.empty()) {
            if (opts.allow_degraded_cal) {
                printf("[llama-amp-cal] WARNING *** --allow-degraded-cal: calibration evidence is degraded ***\n%s", deg.c_str());
            } else {
                llama_model_free(model);
                sum.error_msg = "calibration evidence is degraded (--allow-degraded-cal accepts it knowingly):\n" + deg;
                return sum;
            }
        }
    }

    if (cb_ctx.weighting_active && cb_ctx.unmatched_weight_ops > 0) {
        printf("[llama-amp-cal] NOTE: %llu auxiliary op(s) had non-batch row counts and used uniform weighting\n",
               (unsigned long long) cb_ctx.unmatched_weight_ops);
    }

    // Normalize FP64 accumulators by token counts (or float64 weight sums when weighting_active) into final means.
    for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {
        auto & g = cb_ctx.groups[gi];
        if (g.kind == AMP_HESS_NONE) continue;
        const bool have_w_sums = (cb_ctx.weighting_active && gi < cb_ctx.group_expert_w_sums.size() &&
                                  cb_ctx.group_expert_w_sums[gi].size() == (size_t) std::max<int64_t>(1, g.n_experts));
        const bool have_w2_sums = (cb_ctx.weighting_active && gi < cb_ctx.group_expert_w2_sums.size() &&
                                   cb_ctx.group_expert_w2_sums[gi].size() == (size_t) std::max<int64_t>(1, g.n_experts));
        auto expert_denom = [&](int64_t e) -> double {
            if (have_w_sums) return cb_ctx.group_expert_w_sums[gi][(size_t) e];
            return (double) g.expert_counts[(size_t) e];
        };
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
                const double denom = expert_denom(e);
                if (denom <= 0.0) continue;
                const double inv = 1.0 / denom;
                double * d = g.diag_f64.data() + (size_t) e * (size_t) g.K;
                for (int64_t c = 0; c < g.K; ++c) d[c] *= inv;
            }
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
            const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
            if (g.shared_ntok > 0.0) {
                const double inv = 1.0 / g.shared_ntok;
                for (double & v : g.shared_triu_f64) v *= inv;
                if (amp_is_unaligned_moe_name(g.rep_name) && g.shared_triu_f64.size() == n_tri) {
                    // Preserve pooled diagonal energy only; scrub unaligned cross-expert off-diagonals!
                    size_t pos = 0;
                    for (int64_t r = 0; r < g.K; ++r) {
                        for (int64_t d = 1; d < g.K - r; ++d) {
                            g.shared_triu_f64[pos + (size_t) d] = 0.0;
                        }
                        pos += (size_t) (g.K - r);
                    }
                }
            }
            for (int64_t e = 0; e < g.n_experts; ++e) {
                const double denom = expert_denom(e);
                if (denom <= 0.0) continue;
                const double inv = 1.0 / denom;
                double * et = g.expert_triu_f64.data() + (size_t) e * n_tri;
                for (size_t i = 0; i < n_tri; ++i) et[i] *= inv;
            }
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
            for (int64_t e = 0; e < g.n_experts; ++e) {
                const double denom = expert_denom(e);
                if (denom <= 0.0) continue;
                const double inv = 1.0 / denom;
                double * d = g.diag_f64.data() + (size_t) e * (size_t) g.K;
                for (int64_t c = 0; c < g.K; ++c) d[c] *= inv;
            }
        }
        // Preserve raw unweighted routing hit counts separately from Kish effective sample counts n_eff!
        g.raw_expert_counts = g.expert_counts;
        // Store Kish effective sample count n_eff = (sum w)^2 / sum w^2 so weighted rare hits don't over-confidently bypass shrinkage!
        if (have_w_sums && have_w2_sums && !g.expert_counts.empty()) {
            for (size_t e = 0; e < g.expert_counts.size(); ++e) {
                if (g.expert_counts[e] == 0u) continue;
                const double w1 = cb_ctx.group_expert_w_sums[gi][e];
                const double w2 = cb_ctx.group_expert_w2_sums[gi][e];
                if (w1 > 0.0 && w2 > 0.0) {
                    const double n_eff = (w1 * w1) / w2;
                    if (std::isfinite(n_eff) && n_eff >= 1.0) {
                        g.expert_counts[e] = (uint64_t) std::llround(n_eff);
                    }
                }
            }
        }
    }
    // Router gate mass: hand each routed group the per-expert sums of its layer (same ORIGINAL expert ids, same events).
    if (!reuse_hess) {
        for (auto & g : cb_ctx.groups) {
            if (g.kind == AMP_HESS_NONE || g.n_experts <= 1) continue;
            const int32_t L = amp_parse_layer_idx(g.rep_name);
            auto it = cb_ctx.gate_layers.find(L);
            if (L < 0 || it == cb_ctx.gate_layers.end() || it->second.n_expert != g.n_experts) continue;
            g.has_gate_mass = 1;
            g.gate_sum      = it->second.sum;
            g.gate_sq       = it->second.sq;
        }
        if (cb_ctx.gate_unmatched > 0 || cb_ctx.gate_nonfinite > 0) {
            printf("[llama-amp-cal] WARNING: router gate capture: %llu weighted multiplies without matching routed ids, %llu non-finite gate weights\n",
                   (unsigned long long) cb_ctx.gate_unmatched, (unsigned long long) cb_ctx.gate_nonfinite);
        }
    }
    } // end if (!reuse_hess)

    // ---------------------------------------------------------------------------------------------
    // Pass 2: Unbiased Exact Full-Vocab Forward-Only Sensitivity Probe (--probe)
    // B1: Dedicated context with op_offload=false + strict WEIGHTS buffer verification!
    // ---------------------------------------------------------------------------------------------
    cb_ctx.phase = CalCallbackContext::PHASE_OFF;
    if (opts.run_probe && opts.probe_tokens > 0) {
        const int32_t p_chunk = std::max<int32_t>(32, opts.probe_chunk);
        const int n_vocab = llama_vocab_n_tokens(vocab);

        // Select dedicated --probe-file token pool if provided; otherwise slice out-of-sample tail from calibration tokens.
        const std::vector<llama_token> * probe_pool_ptr = &probe_file_tokens;
        size_t probe_pool_off = 0u;
        size_t probe_pool_len = probe_file_tokens.size();
        if (probe_file_tokens.empty()) {
            probe_pool_ptr = &tokens;
            const size_t min_tail = (size_t) p_chunk;
            if (tokens.size() >= (size_t) opts.n_tokens + min_tail) {
                probe_pool_off = (size_t) opts.n_tokens;
                probe_pool_len = tokens.size() - probe_pool_off;
            } else {
                probe_pool_off = 0u;
                probe_pool_len = tokens.size();
            }
        }
        const int64_t avail_chunks = std::max<int64_t>(1, (int64_t) probe_pool_len / (int64_t) p_chunk);
        const int64_t want_chunks  = std::max<int64_t>(1, opts.probe_tokens / (int64_t) p_chunk);
        const int64_t p_chunks     = std::min<int64_t>(want_chunks, avail_chunks);

        // Hard RAM-bounded scored-position budget <= 512 accounting for complete ProbePosExact storage (<= 25% avail host RAM).
        const uint64_t avail_probe_ram = get_available_host_ram_bytes();
        const uint64_t payload_per_pos = (opts.probe_metric == AMP_PROBE_KLD)
            ? ((uint64_t) std::max(1, n_vocab) * (uint64_t) sizeof(float))
            : ((opts.probe_metric == AMP_PROBE_KL_P999)
                ? ((uint64_t) std::max(1, n_vocab) * (uint64_t) (sizeof(int32_t) + sizeof(float)))
                : 0ULL);
        const uint64_t per_pos_bytes = (uint64_t) sizeof(ProbePosExact) + payload_per_pos + 1024ULL;
        const int64_t ram_pos_cap = (avail_probe_ram > 0)
            ? (int64_t) ((avail_probe_ram / 4u) / per_pos_bytes)
            : 512LL;
        const int64_t max_probe_pos = std::min<int64_t>(512LL, ram_pos_cap);

        // Sample p_chunks evenly across the entire probe pool with rotating intra-bucket offsets to prevent periodic domain aliasing.
        std::vector<size_t> candidate_starts;
        candidate_starts.reserve((size_t) p_chunks);
        if (probe_pool_len < (size_t) p_chunk) {
            if (probe_pool_len >= 16u) candidate_starts.push_back(probe_pool_off);
        } else if (avail_chunks <= p_chunks) {
            for (int64_t ci = 0; ci < p_chunks; ++ci) {
                candidate_starts.push_back(probe_pool_off + (size_t) (ci * p_chunk));
            }
        } else {
            for (int64_t ci = 0; ci < p_chunks; ++ci) {
                const int64_t b0   = (ci * avail_chunks) / p_chunks;
                const int64_t b1   = std::max(b0 + 1, ((ci + 1) * avail_chunks) / p_chunks);
                const int64_t cidx = b0 + (ci % (b1 - b0));
                candidate_starts.push_back(probe_pool_off + (size_t) (cidx * p_chunk));
            }
        }
        const size_t ppool_end = probe_pool_off + probe_pool_len;
        const AmpProbeSchedule probe_sched = amp_plan_probe_schedule(
            candidate_starts, p_chunk, ppool_end, std::max<int32_t>(1, opts.probe_stride), max_probe_pos);
        if (max_probe_pos < 1 || probe_sched.total_positions <= 0) {
            printf("[llama-amp-cal] WARNING: skipping Pass-2 probe (RAM-derived position budget=%lld)\n",
                   (long long) max_probe_pos);
        }

        ProbeResolveCtx probe_res;
        probe_res.allowed_names = &gguf_tensor_names;

        llama_context_params pparams = llama_context_default_params();
        pparams.n_ctx             = (uint32_t) p_chunk;
        pparams.n_batch           = (uint32_t) p_chunk;
        pparams.n_ubatch          = (uint32_t) p_chunk;
        pparams.n_threads         = cb_ctx.n_threads;
        pparams.n_threads_batch   = cb_ctx.n_threads;
        pparams.op_offload        = false;    // Blocker #1: read WEIGHTS buffers directly
        pparams.moe_cache_size    = SIZE_MAX; // Blocker #1: disable auto MoE expert cache banks!
        pparams.cb_eval           = probe_resolve_callback;
        pparams.cb_eval_user_data = &probe_res;

        llama_context * lctx_probe = probe_sched.chunk_starts.empty() ? nullptr : llama_init_from_model(model, pparams);
        if (probe_sched.chunk_starts.empty()) {
            // RAM budget exhausted or empty probe pool — already warned above when max_probe_pos < 1.
        } else if (!lctx_probe) {
            printf("[llama-amp-cal] WARNING: llama_init_from_model failed for probe context; continuing without probe table\n");
        } else {
            common_batch pbatch(lctx_probe);
            kld_topk::sampler_params probe_sp;
            probe_sp.top_k = std::clamp(opts.sampler_top_k, 1, kld_topk::MAX_SAMPLER_K);
            probe_sp.temp  = (opts.sampler_temp > 1e-6) ? opts.sampler_temp : 1.0;
            probe_sp.top_p = std::clamp(opts.sampler_top_p, 1e-4, 1.0);
            probe_sp.min_p = std::clamp(opts.sampler_min_p, 0.0, 1.0);

            const double probe_struct_w = std::clamp(opts.structural_token_weight, 1.0, 16.0);
            const double probe_ent_w    = std::clamp(opts.high_entropy_weight, 1.0, 16.0);
            const double probe_ent_thr  = std::max(0.0, opts.high_entropy_nats);
            const auto & ppool = *probe_pool_ptr;
            auto run_probe_pass = [&](std::vector<ProbePosExact> * refs_out,
                                      const std::vector<ProbePosExact> * refs_in,
                                      double * kld_out,
                                      AmpProbeDiagMetrics * diag_out = nullptr) -> bool {
                double kld_sum = 0.0;
                double w_sum   = 0.0;
                std::vector<double>  pos_klds;
                std::vector<double>  pos_weights;
                std::vector<float>   pos_p_top;
                std::vector<uint8_t> pos_same_top;
                if ((kld_out || diag_out) && refs_in) {
                    pos_klds.reserve(refs_in->size());
                    pos_weights.reserve(refs_in->size());
                }
                if (diag_out && refs_in) {
                    pos_p_top.reserve(refs_in->size());
                    pos_same_top.reserve(refs_in->size());
                }
                size_t ref_idx = 0;
                for (size_t ci = 0; ci < probe_sched.chunk_starts.size(); ++ci) {
                    const size_t start = probe_sched.chunk_starts[ci];
                    const std::vector<int32_t> & cpos = probe_sched.chunk_positions[ci];
                    const int32_t cur_len = (int32_t) std::min<size_t>((size_t) p_chunk, (ppool_end > start) ? (ppool_end - start) : 0u);
                    if (cur_len < 4 || cpos.empty()) continue;
                    llama_memory_clear(llama_get_memory(lctx_probe), true);
                    pbatch.clear();
                    std::vector<std::pair<int32_t, llama_token>> scored_pos;
                    size_t cpos_idx = 0;
                    for (int32_t k = 0; k < cur_len; ++k) {
                        bool score = false;
                        if (cpos_idx < cpos.size() && cpos[cpos_idx] == k) {
                            score = true;
                            ++cpos_idx;
                        }
                        const llama_token tk = apply_sink_if_needed(k, ppool[start + (size_t) k]);
                        pbatch.add(tk, k, 0, /*output=*/score);
                        if (score) {
                            const llama_token target_tk = (k + 1 < cur_len)
                                ? ppool[start + (size_t) (k + 1)]
                                : ((start + (size_t) cur_len < ppool_end) ? ppool[start + (size_t) cur_len] : -1);
                            scored_pos.push_back({ k, target_tk });
                        }
                    }
                    if (llama_process(lctx_probe, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()) != 0) return false;
                    const bool need_ent = (probe_ent_w > 1.0 + 1e-6);
                    for (const auto & sp_entry : scored_pos) {
                        const float * logits = llama_get_logits_ith(lctx_probe, sp_entry.first);
                        if (!logits) return false;
                        if (refs_out) {
                            ProbePosExact ref;
                            build_exact_ref(logits, n_vocab, opts.probe_metric, probe_sp, ref, need_ent);
                            refs_out->push_back(std::move(ref));
                        } else if (refs_in && ref_idx < refs_in->size()) {
                            double pw = 1.0;
                            if (probe_struct_w > 1.0 + 1e-6 && sp_entry.second >= 0) {
                                char pbuf[128];
                                const int pn = llama_token_to_piece(vocab, sp_entry.second, pbuf, sizeof(pbuf), 0, true);
                                if (pn > 0 && amp_classify_structural_token_piece(std::string(pbuf, (size_t) std::min<int>(pn, (int) sizeof(pbuf))))) {
                                    pw *= probe_struct_w;
                                }
                            }
                            if (need_ent && (*refs_in)[ref_idx].entropy >= probe_ent_thr) {
                                pw *= probe_ent_w;
                            }
                            int32_t q_top = 0;
                            const double mval = eval_probe_metric(logits, n_vocab, (*refs_in)[ref_idx], opts.probe_metric, probe_sp,
                                                                  diag_out ? &q_top : nullptr);
                            kld_sum += pw * mval;
                            w_sum   += pw;
                            if (kld_out || diag_out) {
                                pos_klds.push_back(mval);
                                pos_weights.push_back(pw);
                            }
                            if (diag_out) {
                                pos_p_top.push_back((*refs_in)[ref_idx].base_p_top);
                                pos_same_top.push_back(q_top == (*refs_in)[ref_idx].base_top ? 1u : 0u);
                            }
                        }
                        ++ref_idx;
                    }
                }
                if (kld_out) {
                    if (opts.probe_raw_mean || opts.probe_metric == AMP_PROBE_KL_P999) {
                        *kld_out = (w_sum > 0.0) ? (kld_sum / w_sum) : 0.0;
                    } else {
                        *kld_out = amp_weighted_winsorized_mean(pos_klds, pos_weights, 0.99);
                    }
                }
                if (diag_out && refs_in) {
                    *diag_out = amp_compute_kld_diag(pos_klds, pos_p_top, pos_same_top);
                }
                return true;
            };

            std::vector<ProbePosExact> base_refs;
            double unpert_kld = 0.0;
            AmpProbeDiagMetrics base_diag;
            // Blocker #1: Re-resolve live weight pointers from Pass 2's own lctx_probe during baseline pass!
            probe_res.active = true;
            const bool base_ok = run_probe_pass(&base_refs, nullptr, nullptr) && !base_refs.empty();
            probe_res.active = false;
            if (!base_ok) {
                printf("[llama-amp-cal] WARNING: baseline probe pass failed; continuing without probe table\n");
            } else {
                // Measure unperturbed repeatability noise floor (rejects noisy probes indistinguishable from floor).
                if (!run_probe_pass(nullptr, &base_refs, &unpert_kld, &base_diag) || !std::isfinite(unpert_kld)) {
                    unpert_kld = 0.0;
                }
                const double noise_floor = (unpert_kld > 1e-9) ? (3.0 * unpert_kld) : 0.0;

                // Select candidate non-embedding, non-structural calibratable weights backed by Pass-2 WEIGHTS buffers
                // (supports BF16, F16, F32, Q8_0, NVFP4, MXFP4, and any type with to_float + from_float_ref).
                const auto & live_map = probe_res.live_weights;
                std::vector<size_t> cand_indices;
                for (size_t ti = 0; ti < meta.topology.tensors.size(); ++ti) {
                    const auto & tr = meta.topology.tensors[ti];
                    if (tr.role_flags & (AMP_ROLE_EMBED | AMP_ROLE_STRUCTURAL)) continue;
                    if (opts.cal_layer_min >= 0) {
                        const bool in_range = (tr.layer_idx >= 0)
                            ? (tr.layer_idx >= opts.cal_layer_min && tr.layer_idx <= opts.cal_layer_max)
                            : (opts.cal_layer_min == 0);
                        if (!in_range) continue;
                    }
                    auto lit = live_map.find(tr.name);
                    if (lit == live_map.end() || !lit->second || !lit->second->buffer) continue;
                    const ggml_tensor * wt = lit->second;
                    if (ggml_backend_buffer_get_usage(wt->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
                    if (!amp_type_is_calibratable_weight((int32_t) wt->type)) continue;
                    const int64_t blck = ggml_blck_size(wt->type);
                    if (blck <= 0 || (wt->ne[0] % blck) != 0) continue;
                    cand_indices.push_back(ti);
                }
                const size_t total_cands = cand_indices.size();
                const size_t step = (opts.probe_max_count > 0 && total_cands > (size_t) opts.probe_max_count)
                    ? std::max<size_t>(1, (total_cands + (size_t) opts.probe_max_count - 1) / (size_t) opts.probe_max_count) // ceiling: 100 candidates, max 60 -> stride 2, never above the cap
                    : 1;

                printf("[llama-amp-cal] Probing sensitivity (metric=%s) on %zu/%zu tensors (%zu positions, %llu p90, "
                       "rel_mse=%.4f, noise_floor=%.2e, base_trim1=%.2e)...\n",
                       probe_metric_name(opts.probe_metric),
                       (total_cands + step - 1) / step, total_cands, base_refs.size(),
                       (unsigned long long) base_diag.n_p90,
                       opts.probe_rel_mse, noise_floor, base_diag.trim1_kld);

                std::vector<uint8_t> clean_bytes, noisy_bytes;
                size_t done_probes = 0;
                size_t skipped_floor = 0;
                size_t skipped_ram = 0;
                double max_probe_trim1 = 0.0;
                double max_probe_flip_p90 = 0.0;
                bool   any_probe_p90 = false;

                for (size_t idx = 0; idx < cand_indices.size(); idx += step) {
                    const auto & tr = meta.topology.tensors[cand_indices[idx]];
                    auto lit = live_map.find(tr.name);
                    if (lit == live_map.end() || !lit->second) continue;
                    auto * w = const_cast<ggml_tensor *>(lit->second);
                    const size_t nb = ggml_nbytes(w);
                    if (nb == 0 || !w->buffer ||
                        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }

                    // Major #9: Budget transient probe copies (clean + noisy = 2 * nb) against available host RAM!
                    const uint64_t avail_now = get_available_host_ram_bytes();
                    if (avail_now > 0 && (uint64_t) nb > avail_now / 4u) {
                        ++skipped_ram;
                        if (opts.verbose) {
                            printf("[llama-amp-cal]   skip probe '%s' (2 x %.2f GiB exceeds 50%% available RAM %.2f GiB)\n",
                                   tr.name.c_str(),
                                   (double) nb / (1024.0 * 1024.0 * 1024.0),
                                   (double) avail_now / (1024.0 * 1024.0 * 1024.0));
                        }
                        continue;
                    }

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
                    AmpProbeDiagMetrics pdiag;
                    bool probe_ok = false;
                    const bool is_host = ggml_backend_buffer_is_host(w->buffer);
                    if (!is_host) {
                        // GPU-resident tensor: RAII guard guarantees exact restoration even on failure!
                        DevDataRestoreGuard restore_guard(w, clean_bytes.data(), nb);
                        ggml_backend_tensor_set(w, noisy_bytes.data(), 0, nb);
                        probe_ok = run_probe_pass(nullptr, &base_refs, &delta_kld, &pdiag);
                    } else {
                        // Host tensor (potentially read-only mmap): RAII guard guarantees pointer restoration!
                        HostDataSwapGuard swap_guard(w, noisy_bytes.data());
                        probe_ok = run_probe_pass(nullptr, &base_refs, &delta_kld, &pdiag);
                    }

                    if (probe_ok && std::isfinite(delta_kld)) {
                        if (noise_floor > 0.0 && delta_kld <= noise_floor) {
                            ++skipped_floor;
                            continue;
                        }
                        const double eff_kld = std::max(1e-9, delta_kld - unpert_kld);
                        max_probe_trim1 = std::max(max_probe_trim1, pdiag.trim1_kld);
                        if (pdiag.n_p90 > 0) {
                            max_probe_flip_p90 = std::max(max_probe_flip_p90, pdiag.flip_p90_rate);
                            any_probe_p90 = true;
                        }
                        AmpProbeRecord pr;
                        pr.tensor_name   = tr.name;
                        pr.probe_rel_mse = opts.probe_rel_mse;
                        pr.delta_kld     = eff_kld;
                        pr.probe_tokens  = (uint64_t) base_refs.size();
                        pr.layer_idx     = tr.layer_idx;
                        pr.is_measured   = 1u;
                        meta.probes.push_back(std::move(pr));
                        ++done_probes;
                        if (opts.verbose || (done_probes % 32 == 0)) {
                            char p90_buf[32];
                            if (pdiag.n_p90 > 0) std::snprintf(p90_buf, sizeof(p90_buf), "%.2f%%", 100.0 * pdiag.flip_p90_rate);
                            else std::snprintf(p90_buf, sizeof(p90_buf), "N/A");
                            printf("[llama-amp-cal]   probe %zu: %-38s %s_delta=%.6f raw=%.6f med=%.6f trim1=%.6f flip_p90=%s (%llu/%llu)\n",
                                   done_probes, tr.name.c_str(), probe_metric_name(opts.probe_metric), eff_kld,
                                   pdiag.mean_kld, pdiag.median_kld, pdiag.trim1_kld, p90_buf,
                                   (unsigned long long) pdiag.n_p90_flips, (unsigned long long) pdiag.n_p90);
                            fflush(stdout);
                        }
                    }
                }
                if (done_probes > 0) {
                    char p90_max_buf[32];
                    if (any_probe_p90) std::snprintf(p90_max_buf, sizeof(p90_max_buf), "%.2f%%", 100.0 * max_probe_flip_p90);
                    else std::snprintf(p90_max_buf, sizeof(p90_max_buf), "N/A");
                    printf("[llama-amp-cal] Probe diagnostics summary (%zu tensors, obj=%s): max_trim1=%.6f | max_flip_p90=%s\n",
                           done_probes, probe_metric_name(opts.probe_metric), max_probe_trim1, p90_max_buf);
                }
                if (skipped_floor > 0) {
                    printf("[llama-amp-cal] Rejected %zu probe(s) below repeatability noise floor (%.2e)\n",
                           skipped_floor, noise_floor);
                }
                if (skipped_ram > 0) {
                    printf("[llama-amp-cal] Skipped %zu oversized tensor probe(s) to preserve host RAM headroom\n",
                           skipped_ram);
                }
            }
            llama_free(lctx_probe);
        }
    }

    llama_model_free(model);

    {   // item 1/5: every routed tensor needs a group, positive route mass and a consistent gate-mass block before anything is published
        bool fail = false;
        routed_guard(/*structural_only=*/false, cb_ctx.groups, meta, reuse_hess ? nullptr : &cb_ctx.gate_layers, fail);
        if (fail) return sum;
    }

    // ---------------------------------------------------------------------------------------------
    // Pass 3: Stream All Normalized Hessian Groups + Metadata Atomically to `.ampcal`
    // ---------------------------------------------------------------------------------------------
    FileLock out_lock;
    if (!out_lock.try_lock(std::filesystem::path(opts.out_path + ".lock"))) {
        sum.error_msg = "another process holds lock on '" + opts.out_path + ".lock'";
        return sum;
    }

    AmpCalWriter writer;
    std::string io_err;
    if (!writer.open(opts.out_path, meta, &io_err)) {
        sum.error_msg = io_err;
        return sum;
    }

    uint32_t written_groups = 0;
    if (reuse_hess) {
        for (const auto & te : reuse_reader.meta().hess_toc) {
            AmpHessGroupData out_g;
            if (!reuse_reader.load_hess_group(te.group_id, out_g, &io_err)) {
                sum.error_msg = "failed reading reused Hessian group: " + io_err;
                return sum;
            }
            if (!writer.write_hess_group(out_g, &io_err)) {
                sum.error_msg = io_err;
                return sum;
            }
            ++written_groups;
        }
    } else for (auto & g : cb_ctx.groups) {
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
        out_g.diag_f64          = std::move(g.diag_f64);
        out_g.expert_counts     = std::move(g.expert_counts);
        out_g.raw_expert_counts = std::move(g.raw_expert_counts);
        out_g.has_gate_mass     = g.has_gate_mass;
        out_g.gate_sum          = std::move(g.gate_sum);
        out_g.gate_sq           = std::move(g.gate_sq);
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

bool amp_merge_calibrations(
        const std::vector<std::string> & in_paths,
        const std::string & out_path,
        std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    if (in_paths.size() < 2 || out_path.empty()) {
        return fail("amp_merge_calibrations requires at least 2 input files and a non-empty output path");
    }

    std::vector<std::unique_ptr<AmpCalReader>> readers;
    readers.reserve(in_paths.size());
    for (const auto & p : in_paths) {
        auto r = std::make_unique<AmpCalReader>();
        std::string rerr;
        if (!r->open(p, &rerr)) {
            return fail("failed opening '" + p + "': " + rerr);
        }
        readers.push_back(std::move(r));
    }

    const AmpCalMetadata & ref = readers[0]->meta();
    for (size_t i = 1; i < readers.size(); ++i) {
        const AmpCalMetadata & m = readers[i]->meta();
        if (m.model_sha256 != ref.model_sha256 || m.model_file_size != ref.model_file_size) {
            return fail("model fingerprint mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        }
        if (m.ple_sha256 != ref.ple_sha256 || m.ple_file_size != ref.ple_file_size) {
            return fail("external PLE fingerprint mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        }
        if (m.arch != ref.arch || m.n_layers != ref.n_layers) {
            return fail("model arch/n_layers mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        }
        if (m.n_tokens_cal != ref.n_tokens_cal) {
            return fail("calibration token count mismatch between '" + in_paths[0] + "' (" +
                        std::to_string(ref.n_tokens_cal) + ") and '" + in_paths[i] + "' (" +
                        std::to_string(m.n_tokens_cal) + ")");
        }
        if (m.topology.tensors.size() != ref.topology.tensors.size()) {
            return fail("topology tensor count mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        }
        for (size_t ti = 0; ti < ref.topology.tensors.size(); ++ti) {
            if (m.topology.tensors[ti].name != ref.topology.tensors[ti].name ||
                m.topology.tensors[ti].hess_group_id != ref.topology.tensors[ti].hess_group_id) {
                return fail("topology mismatch at tensor index " + std::to_string(ti) +
                            " ('" + ref.topology.tensors[ti].name + "' vs '" + m.topology.tensors[ti].name + "')");
            }
        }
    }

    // Map every group_id -> source reader index; reject overlaps loudly.
    std::unordered_map<uint32_t, size_t> group_owner;
    std::vector<uint32_t> all_gids;
    for (size_t ri = 0; ri < readers.size(); ++ri) {
        for (const auto & te : readers[ri]->meta().hess_toc) {
            auto ins = group_owner.emplace(te.group_id, ri);
            if (!ins.second) {
                return fail("overlapping Hessian group_id " + std::to_string(te.group_id) +
                            " ('" + te.rep_name + "') in '" + in_paths[ins.first->second] +
                            "' and '" + in_paths[ri] + "'");
            }
            all_gids.push_back(te.group_id);
        }
    }

    // Verify complete coverage of all topology Hessian groups.
    for (const auto & tr : ref.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX && group_owner.find(tr.hess_group_id) == group_owner.end()) {
            return fail("missing Hessian group_id " + std::to_string(tr.hess_group_id) +
                        " for tensor '" + tr.name + "' across merged inputs");
        }
    }
    std::sort(all_gids.begin(), all_gids.end());

    AmpCalMetadata merged_meta = ref;
    merged_meta.hess_toc.clear();
    merged_meta.probes.clear();
    std::unordered_set<std::string> seen_probes;
    for (size_t ri = 0; ri < readers.size(); ++ri) {
        for (const auto & pr : readers[ri]->meta().probes) {
            if (seen_probes.insert(pr.tensor_name).second) {
                merged_meta.probes.push_back(pr);
            }
        }
    }

    FileLock out_lock;
    if (!out_lock.try_lock(std::filesystem::path(out_path + ".lock"))) {
        return fail("another process holds lock on '" + out_path + ".lock'");
    }

    AmpCalWriter writer;
    std::string io_err;
    if (!writer.open(out_path, merged_meta, &io_err)) {
        return fail(io_err);
    }

    for (uint32_t gid : all_gids) {
        const size_t ri = group_owner.at(gid);
        AmpHessGroupData g;
        if (!readers[ri]->load_hess_group(gid, g, &io_err)) {
            return fail("failed reading group " + std::to_string(gid) + " from '" + in_paths[ri] + "': " + io_err);
        }
        if (g.n_experts > 1 && g.kind != AMP_HESS_FULL_TRIU) {
            uint64_t tot = 0;
            for (uint64_t c : (g.raw_expert_counts.empty() ? g.expert_counts : g.raw_expert_counts)) tot += c;
            if (tot == 0) {
                return fail("group " + std::to_string(gid) + " ('" + g.rep_name + "') in '" + in_paths[ri] + "' has zero route mass; refusing to merge it");
            }
        }
        if (!writer.write_hess_group(g, &io_err)) {
            return fail("failed writing group " + std::to_string(gid) + ": " + io_err);
        }
    }

    if (!writer.finalize(merged_meta, &io_err)) {
        return fail(io_err);
    }

    printf("[llama-amp-cal] MERGED %zu files -> %s (%zu groups, %zu probes, %llu tokens)\n",
           in_paths.size(), out_path.c_str(), all_gids.size(), merged_meta.probes.size(),
           (unsigned long long) merged_meta.n_tokens_cal);
    return true;
}

std::string amp_format_chat_template(
        const char * tmpl,
        const std::vector<AmpChatTurn> & turns,
        bool add_generation_prompt,
        const std::string & fallback_text,
        bool * out_used_template) {
    if (out_used_template) *out_used_template = false;
    if (tmpl && tmpl[0] && !turns.empty()) {
        std::vector<llama_chat_message> msgs;
        msgs.reserve(turns.size());
        size_t approx_bytes = 0;
        for (const auto & t : turns) {
            msgs.push_back({ t.role.c_str(), t.content.c_str() });
            approx_bytes += t.role.size() + t.content.size() + 32u;
        }
        std::vector<char> buf(std::max<size_t>(4096u, approx_bytes + 512u));
        int32_t n = llama_chat_apply_template(
            tmpl, msgs.data(), msgs.size(), add_generation_prompt, buf.data(), (int32_t) buf.size());
        if (n > (int32_t) buf.size()) {
            buf.resize((size_t) n + 1u);
            n = llama_chat_apply_template(
                tmpl, msgs.data(), msgs.size(), add_generation_prompt, buf.data(), (int32_t) buf.size());
        }
        if (n > 0) {
            if (out_used_template) *out_used_template = true;
            return std::string(buf.data(), (size_t) n);
        }
    }
    return fallback_text;
}

std::vector<llama_token> amp_tokenize_calib_segment(
        const llama_vocab * vocab,
        const char * chat_tmpl,
        const AmpCalibSegment & seg,
        bool * out_used_template) {
    if (out_used_template) *out_used_template = false;
    if (!vocab) return {};
    bool used_tmpl = false;
    const std::string rendered = amp_format_chat_template(
        chat_tmpl, seg.chat_turns, /*add_generation_prompt=*/false, seg.text, &used_tmpl);
    if (out_used_template) *out_used_template = used_tmpl;

    const llama_token bos = llama_vocab_bos(vocab);
    const bool use_bos = (bos >= 0 && llama_vocab_get_add_bos(vocab));
    bool starts_with_bos = false;
    if (use_bos) {
        char bbuf[128];
        const int bn = llama_token_to_piece(vocab, bos, bbuf, sizeof(bbuf), 0, true);
        if (bn > 0) {
            const std::string bos_piece(bbuf, (size_t) std::min<int>(bn, (int) sizeof(bbuf)));
            starts_with_bos = (rendered.size() >= bos_piece.size() &&
                               rendered.compare(0, bos_piece.size(), bos_piece) == 0);
        }
    }
    const bool add_sp = (use_bos && !starts_with_bos);
    return common_tokenize(vocab, rendered, add_sp, /*parse_special=*/true);
}

bool amp_classify_structural_token_piece(const std::string & piece) {
    if (piece.empty()) return false;
    // Tool-call, XML, chat template delimiters, and reasoning transition markers
    if (piece.find("<think") != std::string::npos || piece.find("</think") != std::string::npos ||
        piece.find("tool_call") != std::string::npos || piece.find("tool_response") != std::string::npos ||
        piece.find("tool_use") != std::string::npos || piece.find("tool_result") != std::string::npos ||
        piece.find("function_call") != std::string::npos || piece.find("<|im_") != std::string::npos ||
        piece.find("<|start_header_id|>") != std::string::npos || piece.find("<|end_header_id|>") != std::string::npos ||
        piece.find("<|eot_id|>") != std::string::npos || piece.find("<|eom_id|>") != std::string::npos ||
        piece.find("<start_of_turn>") != std::string::npos || piece.find("<end_of_turn>") != std::string::npos ||
        piece.find("<|channel|>") != std::string::npos || piece.find("<|message|>") != std::string::npos ||
        piece.find("<|return|>") != std::string::npos || piece.find("<|call|>") != std::string::npos ||
        piece.find("<|user|>") != std::string::npos || piece.find("<|assistant|>") != std::string::npos ||
        piece.find("<|system|>") != std::string::npos || piece.find("<|tool_") != std::string::npos ||
        piece.find("[INST]") != std::string::npos || piece.find("[/INST]") != std::string::npos) {
        return true;
    }
    // JSON / code structural delimiters & patch markers
    for (char ch : piece) {
        if (ch == '{' || ch == '}' || ch == '[' || ch == ']') return true;
    }
    if (piece.find("\":") != std::string::npos || piece.find("=>") != std::string::npos ||
        piece.find("->") != std::string::npos || piece.find("::") != std::string::npos ||
        piece.find("@@") != std::string::npos || piece.find("diff --git") != std::string::npos) {
        return true;
    }
    // Exact code-keyword match after trimming leading/trailing BPE whitespace (avoids false positives like "default"/"important")
    size_t b = 0, e = piece.size();
    while (b < e && (piece[b] == ' ' || piece[b] == '\t' || piece[b] == '\n' || piece[b] == '\r')) ++b;
    while (e > b && (piece[e - 1] == ' ' || piece[e - 1] == '\t' || piece[e - 1] == '\n' || piece[e - 1] == '\r')) --e;
    if (e > b) {
        const std::string trimmed = piece.substr(b, e - b);
        if (trimmed == "def" || trimmed == "class" || trimmed == "return" || trimmed == "import" ||
            trimmed == "async" || trimmed == "await" || trimmed == "function") {
            return true;
        }
    }
    return false;
}

std::vector<float> amp_compute_token_weights(
        const std::vector<std::string> & pieces,
        double structural_weight) {
    const float sw = (float) std::clamp(structural_weight, 1.0, 16.0);
    std::vector<float> weights(pieces.size(), 1.0f);
    if (sw <= 1.0f + 1e-6f) return weights;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (amp_classify_structural_token_piece(pieces[i])) {
            weights[i] = sw;
        }
    }
    return weights;
}

double amp_compute_routing_agreement(
        const std::vector<AmpRoutingSample> & ref_samples,
        const std::vector<AmpRoutingSample> & cand_samples,
        uint64_t * out_tokens_checked,
        uint32_t * out_layers_checked) {
    if (out_tokens_checked) *out_tokens_checked = 0;
    if (out_layers_checked) *out_layers_checked = 0;
    if (ref_samples.empty() || cand_samples.empty()) return -1.0;

    std::unordered_map<std::string, const AmpRoutingSample *> cand_map;
    cand_map.reserve(cand_samples.size());
    for (const auto & cs : cand_samples) {
        if (cs.top_k > 0 && !cs.expert_ids.empty() && (cs.expert_ids.size() % (size_t) cs.top_k) == 0u) {
            cand_map.emplace(cs.layer_name, &cs);
        }
    }

    double sum_overlap = 0.0;
    uint64_t total_toks = 0;
    uint32_t matched_layers = 0;
    std::vector<int32_t> r_uniq, c_uniq;

    for (const auto & rs : ref_samples) {
        if (rs.top_k <= 0 || rs.expert_ids.empty() || (rs.expert_ids.size() % (size_t) rs.top_k) != 0u) continue;
        auto it = cand_map.find(rs.layer_name);
        if (it == cand_map.end()) continue;
        const AmpRoutingSample & cs = *it->second;
        if (cs.top_k != rs.top_k || cs.expert_ids.size() != rs.expert_ids.size()) continue;
        const size_t k = (size_t) rs.top_k;
        const size_t n_tok = rs.expert_ids.size() / k;
        if (n_tok == 0) continue;
        ++matched_layers;
        for (size_t t = 0; t < n_tok; ++t) {
            const int32_t * rrow = rs.expert_ids.data() + t * k;
            const int32_t * crow = cs.expert_ids.data() + t * k;
            r_uniq.assign(rrow, rrow + k);
            c_uniq.assign(crow, crow + k);
            std::sort(r_uniq.begin(), r_uniq.end());
            r_uniq.erase(std::unique(r_uniq.begin(), r_uniq.end()), r_uniq.end());
            std::sort(c_uniq.begin(), c_uniq.end());
            c_uniq.erase(std::unique(c_uniq.begin(), c_uniq.end()), c_uniq.end());
            size_t hits = 0;
            size_t ia = 0, ib = 0;
            while (ia < r_uniq.size() && ib < c_uniq.size()) {
                if (r_uniq[ia] == c_uniq[ib]) { ++hits; ++ia; ++ib; }
                else if (r_uniq[ia] < c_uniq[ib]) ++ia;
                else ++ib;
            }
            const size_t denom = std::max(r_uniq.size(), c_uniq.size());
            if (denom > 0) {
                sum_overlap += (double) hits / (double) denom;
                ++total_toks;
            }
        }
    }

    if (out_tokens_checked) *out_tokens_checked = total_toks;
    if (out_layers_checked) *out_layers_checked = matched_layers;
    return (total_toks > 0) ? (sum_overlap / (double) total_toks) : -1.0;
}

double amp_compute_length_inflation_ratio(uint32_t student_tokens, uint32_t ref_tokens) {
    if (ref_tokens == 0u) return -1.0;
    return (double) student_tokens / (double) ref_tokens;
}

AmpProbeDiagMetrics amp_compute_kld_diag(
        const std::vector<double> & klds,
        const std::vector<float> & base_p_top,
        const std::vector<uint8_t> & same_top) {
    AmpProbeDiagMetrics out;
    const size_t n = std::min({ klds.size(), base_p_top.size(), same_top.size() });
    if (n == 0u) return out;

    std::vector<double> finite_klds;
    finite_klds.reserve(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double kv = klds[i];
        if (std::isfinite(kv)) {
            finite_klds.push_back(kv);
            sum += kv;
        }
        if (std::isfinite(base_p_top[i]) && base_p_top[i] >= 0.90f) {
            ++out.n_p90;
            if (same_top[i] == 0u) ++out.n_p90_flips;
        }
    }

    out.n_positions   = (uint64_t) n;
    out.flip_p90_rate = (out.n_p90 > 0u) ? ((double) out.n_p90_flips / (double) out.n_p90) : 0.0;
    if (!finite_klds.empty()) {
        std::sort(finite_klds.begin(), finite_klds.end());
        out.mean_kld = sum / (double) finite_klds.size();
        const size_t mid = finite_klds.size() / 2u;
        out.median_kld = (finite_klds.size() % 2u == 1u)
            ? finite_klds[mid]
            : 0.5 * (finite_klds[mid - 1u] + finite_klds[mid]);
        const size_t trim_drop = finite_klds.size() / 100u;
        const size_t keep = std::max<size_t>(1u, finite_klds.size() - trim_drop);
        double tsum = 0.0;
        for (size_t i = 0; i < keep; ++i) tsum += finite_klds[i];
        out.trim1_kld = tsum / (double) keep;
        out.n_trimmed = (uint64_t) (finite_klds.size() - keep);
    }
    return out;
}

double amp_weighted_winsorized_mean(
        const std::vector<double> & vals,
        const std::vector<double> & weights,
        double cap_quantile) {
    const size_t n = std::min(vals.size(), weights.size());
    if (n == 0u) return 0.0;
    std::vector<std::pair<double, double>> vw;
    vw.reserve(n);
    double total_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(vals[i]) && std::isfinite(weights[i]) && weights[i] > 0.0) {
            vw.emplace_back(vals[i], weights[i]);
            total_w += weights[i];
        }
    }
    if (vw.empty() || !std::isfinite(total_w) || total_w <= 0.0) return 0.0;
    if (!std::isfinite(cap_quantile)) cap_quantile = 0.99;
    if (cap_quantile >= 1.0 || vw.size() < 2u) {
        double s = 0.0;
        for (const auto & p : vw) s += p.first * p.second;
        return s / total_w;
    }
    std::sort(vw.begin(), vw.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    const double q = std::clamp(cap_quantile, 0.0, 1.0);
    const double target_w = q * total_w;
    double cum_w = 0.0;
    double cap_val = vw.back().first;
    for (const auto & p : vw) {
        cum_w += p.second;
        if (cum_w >= target_w) {
            cap_val = p.first;
            break;
        }
    }
    double wsum = 0.0;
    for (const auto & p : vw) {
        wsum += std::min(p.first, cap_val) * p.second;
    }
    return wsum / total_w;
}

} // namespace amp
