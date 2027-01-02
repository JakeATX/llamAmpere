#include "amp_cal_engine.h"
#include "amp_cal_cuda.h"
#include "amp_cal_ckpt.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_hessdown.h"
#include "amp_encfix_c.h"
#include "amp_portability.h"
#include "amp_tmask.h"
#include "kld-topk.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static bool amp_model_has_routed_experts(const llama_model * model) {
    char arch[128] = {0};
    if (!model || llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) <= 0) return false;
    char buf[64] = {0};
    const std::string key = std::string(arch) + ".expert_count";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) <= 0) return false;
    return std::atoll(buf) > 1;
}

namespace amp {

// =================================================================================================
// 1. Pure-CPU SYRK & MoE Fallback Implementations (Exact FP64, Multi-Threaded)
// =================================================================================================

// Filter non-finite activation rows on host before FP64 accumulation so a single NaN/Inf token cannot poison a group.
static bool amp_cal_filter_finite_rows(
        const float * src,
        int64_t K,
        int64_t n_rows,
        int64_t lda,
        std::vector<float> & clean_out,
        int64_t & n_bad_out) {
    n_bad_out = 0;
    if (!src || K <= 0 || n_rows <= 0 || lda < K) return false;
    std::vector<int64_t> bad_rows;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * xr = src + (size_t) r * (size_t) lda;
        for (int64_t c = 0; c < K; ++c) {
            if (!std::isfinite(xr[c])) {
                bad_rows.push_back(r);
                break;
            }
        }
    }
    n_bad_out = (int64_t) bad_rows.size();
    if (n_bad_out == 0) return true;
    const int64_t keep = n_rows - n_bad_out;
    if (keep <= 0) return false;
    clean_out.resize((size_t) keep * (size_t) K);
    size_t bi = 0, out_r = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        if (bi < bad_rows.size() && bad_rows[bi] == r) { ++bi; continue; }
        std::memcpy(clean_out.data() + out_r * (size_t) K, src + (size_t) r * (size_t) lda, (size_t) K * sizeof(float));
        ++out_r;
    }
    return true;
}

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
            bool finite_row = true;
            for (int64_t k = 0; k < K; ++k) {
                if (!std::isfinite(x[k])) { finite_row = false; break; }
            }
            if (!finite_row) continue;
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
            bool finite_row = true;
            for (int64_t k = 0; k < K; ++k) {
                if (!std::isfinite(x[k])) { finite_row = false; break; }
            }
            if (!finite_row) continue;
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
    uint8_t               has_weight_sums = 0; // v5: optional exact sum(w) and sum(w^2) for weighted token-slice merges
    std::vector<double>   expert_w_sum;
    std::vector<double>   expert_w2_sum;
    // AMP_HESS_MOE_SUBSET_FULL (HESSDOWN): full fp32 Gram of the selected experts only, fed through per-expert row buffers
    std::vector<int32_t>  subset_ids;          // ascending ORIGINAL expert ids
    std::vector<int32_t>  subset_slot_of;      // [E] -> slot in subset_ids, -1 = not selected
    std::vector<float>    subset_triu_f32;     // n_sel * K*(K+1)/2 (FP32 fallback when RAM tight or AMP_HESSDOWN_FP32=1)
    std::vector<double>   subset_triu_f64;     // n_sel * K*(K+1)/2 (exact FP64 accumulator when RAM permits)
    bool                  subset_use_f64 = false;
    std::vector<float>    subset_buf;          // n_sel * buf_rows * K pending rows
    std::vector<int64_t>  subset_buf_n;        // [n_sel] rows pending per slot (int64: saved in the checkpoint's diag slot)
    int32_t               subset_buf_rows = 0;
};
static bool subset_flush_slot(HessAccumState & g, size_t slot, int n_threads);   // HESSDOWN (defined below)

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
        PHASE_DISCOVER   = 0,
        PHASE_COLLECT    = 1,
        PHASE_OFF        = 2,
        PHASE_PROBE_CROP = 3,
    };

    Phase                                          phase = PHASE_OFF;
    GraphInspector                                 inspector;
    std::unordered_map<std::string, uint32_t>      rep_name_to_group;
    std::vector<HessAccumState>                    groups;
    std::vector<char>                              host_src1_buf;
    std::vector<char>                              host_ids_buf;
    std::vector<char>                              host_gate_w_buf;
    std::vector<float>                             host_contig_f32;
    std::vector<float>                             host_weighted_f32;
    std::map<int, int64_t>                         probe_moe_min_ntok;
    bool                                           gpu_acc_dirty_groups = false;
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

// Always-on: host-side time spent inside the callback body (accumulation: GPU SYRK launches + CPU fallbacks + gate capture). The rest of the
// wall time is graph compute (GPU kernels and any CPU-resident layers) plus scheduler sync. Shown on every progress line .
static uint64_t g_cb_ns_total = 0;
static bool cal_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    static const bool on = std::getenv("AMP_CAL_TIMERS") != nullptr;
    if (!on) {
        const auto c0 = std::chrono::steady_clock::now();
        const bool r = cal_eval_callback_impl(t, ask, user_data);
        g_cb_ns_total += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c0).count();
        return r;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!g_cal_timers.any) { g_cal_timers.any = true; g_cal_timers.first = t0; }
    g_tl_kind = -1;
    const bool r = cal_eval_callback_impl(t, ask, user_data);
    const auto t1 = std::chrono::steady_clock::now();
    g_cb_ns_total += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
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
    if (ctx->phase == CalCallbackContext::PHASE_PROBE_CROP) {
        if (ask && t->op == GGML_OP_MUL_MAT_ID && t->src[2] && t->src[2]->ne[1] > 0) {
            const ggml_tensor * w = t->src[0];
            while (w && (w->view_src != nullptr || w->op == GGML_OP_VIEW || w->op == GGML_OP_RESHAPE || w->op == GGML_OP_CONT)) {
                w = w->view_src ? w->view_src : w->src[0];
            }
            const int32_t il = w ? amp_parse_layer_idx(GraphInspector::canonical_tensor_name(w->name)) : -1;
            if (il >= 0) {
                const int64_t nt = t->src[2]->ne[1];
                auto pit = ctx->probe_moe_min_ntok.find((int) il);
                if (pit == ctx->probe_moe_min_ntok.end() || nt < pit->second) {
                    ctx->probe_moe_min_ntok[(int) il] = nt;
                }
            }
        }
        return false; // Shape-only check: zero syncs, zero D2H!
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
#ifdef GGML_USE_CUDA
        if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready() && !ggml_backend_buffer_is_host(t->buffer)) {
            if (ctx->cuda_ctx->stash_gate_ids(
                    (int) til, reinterpret_cast<const int32_t *>(t->data),
                    t->ne[0], t->ne[1], t->nb[0], t->nb[1], ctx->layer_n_expert[(int) til])) {
                ctx->id_stash.erase((int) til);
                return true;
            }
        }
#endif
        const size_t idnb = ggml_nbytes(t);
        ctx->host_ids_buf.resize(idnb);
        ggml_backend_tensor_get(t, ctx->host_ids_buf.data(), 0, idnb);
        RouteIdStash & st = ctx->id_stash[(int) til];   // overwritten by every batch: a stale entry can never survive into the next one
        st.n_used = t->ne[0]; st.n_tok = t->ne[1]; st.n_expert = ctx->layer_n_expert[(int) til];
        st.ids.resize((size_t) (st.n_used * st.n_tok));
        for (int64_t tk = 0; tk < st.n_tok; ++tk)
            for (int64_t k = 0; k < st.n_used; ++k)
                std::memcpy(&st.ids[(size_t) (tk * st.n_used + k)], ctx->host_ids_buf.data() + (size_t) tk * t->nb[1] + (size_t) k * t->nb[0], sizeof(int32_t));
        return true;
    }
    if (t->op == GGML_OP_MUL && std::strncmp(t->name, "ffn_moe_weighted-", 17) == 0) {
        char * end = nullptr;
        const long il = std::strtol(t->name + 17, &end, 10);
        if (end == t->name + 17 || (*end != '\0' && *end != ' ')) return false;
        if (ask) return true;
        std::lock_guard<std::mutex> lock(ctx->mu);
        if (!ctx->moe_layers_active.count((int) il)) return true; // layer outside the calibrated range
        const ggml_tensor * wt = (t->src[1] && t->src[1]->ne[0] == 1) ? t->src[1] : ((t->src[0] && t->src[0]->ne[0] == 1) ? t->src[0] : nullptr);
#ifdef GGML_USE_CUDA
        if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready() &&
            wt && wt->type == GGML_TYPE_F32 && wt->buffer && !ggml_backend_buffer_is_host(wt->buffer) &&
            wt->ne[3] == 1 && !ctx->id_stash.count((int) il)) {
            const int64_t n_exp = ctx->layer_n_expert[(int) il];
            GateLayerAcc & ga = ctx->gate_layers[(int) il];
            if (ga.n_expert == 0 && n_exp > 0) {
                ga.n_expert = n_exp;
                ga.hits.assign((size_t) n_exp, 0u);
                ga.sum.assign((size_t) n_exp, 0.0);
                ga.sq.assign((size_t) n_exp, 0.0);
            }
            bool matched = false;
            if (ga.n_expert > 0 && ctx->cuda_ctx->accumulate_gate_mass(
                    (int) il, reinterpret_cast<const float *>(wt->data),
                    wt->ne[1], wt->ne[2], wt->nb[1], wt->nb[2],
                    ga.hits.data(), ga.sum.data(), ga.sq.data(), &ga.events, &ctx->gate_nonfinite, &matched)) {
                ctx->gpu_acc_dirty_groups = true;
                return true;
            }
            ctx->cuda_ctx->clear_gate_stash((int) il);
            if (!ctx->cuda_ctx->flush_and_release_gate_acc((int) il)) {
                ctx->had_error = true;
                ctx->error_msg = "failed flushing GPU gate-mass state on fallback for layer " + std::to_string((int) il);
                return false;
            }
        } else if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready()) {
            ctx->cuda_ctx->clear_gate_stash((int) il);
            if (!ctx->cuda_ctx->flush_and_release_gate_acc((int) il)) {
                ctx->had_error = true;
                ctx->error_msg = "failed flushing GPU gate-mass state on fallback for layer " + std::to_string((int) il);
                return false;
            }
        }
#endif
        auto sit = ctx->id_stash.find((int) il);
        if (sit == ctx->id_stash.end() || !wt || wt->type != GGML_TYPE_F32 || !wt->buffer ||
            wt->ne[1] != sit->second.n_used || wt->ne[2] != sit->second.n_tok || wt->ne[3] != 1) {
            ++ctx->gate_unmatched;
            if (sit != ctx->id_stash.end()) ctx->id_stash.erase(sit);
            return true;
        }
        RouteIdStash & st = sit->second;
        const size_t nbw = ggml_nbytes(wt);
        ctx->host_gate_w_buf.resize(nbw);
        ggml_backend_tensor_get(wt, ctx->host_gate_w_buf.data(), 0, nbw);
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
                    std::memcpy(&wv, ctx->host_gate_w_buf.data() + (size_t) k * wt->nb[1] + (size_t) tk * wt->nb[2], sizeof(float));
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
        const float * gpu_sqrt_w = apply_tok_w ? sel_sqrt_w->data() : nullptr;
#ifdef GGML_USE_CUDA
        const bool can_gpu_mul_mat = (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready());
#else
        const bool can_gpu_mul_mat = false;
#endif
        if (apply_tok_w && !(can_gpu_mul_mat && x_is_dev)) {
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
            gpu_sqrt_w = nullptr;
        }

        if (g.kind == AMP_HESS_FULL_TRIU) {
            bool ok = false;
            bool used_gpu_path = false;
#ifdef GGML_USE_CUDA
            if (can_gpu_mul_mat) {
                used_gpu_path = true;
                ok = ctx->cuda_ctx->accumulate_syrk_upper(
                    x_ptr, x_is_dev, K, n_tok, eff_lda,
                    g.shared_triu_f64.data(), g.diag_f64.data(), 0, gpu_sqrt_w);
                if (ok) ctx->gpu_acc_dirty_groups = true;
            } else
#endif
            {
                if (x_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    x_ptr = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                std::vector<float> clean_rows;
                int64_t n_bad = 0;
                const float * s_ptr = x_ptr;
                int64_t s_rows = n_tok, s_lda = eff_lda;
                if (!amp_cal_filter_finite_rows(x_ptr, K, n_tok, eff_lda, clean_rows, n_bad) ||
                    n_bad > std::max<int64_t>(64, n_tok / 100)) {
                    ctx->had_error = true;
                    ctx->error_msg = "non-finite activation rows (" + std::to_string((long long) n_bad) + "/" + std::to_string((long long) n_tok) + ") exceeded threshold on '" + g.rep_name + "'";
                    return false;
                }
                if (n_bad > 0) {
                    fprintf(stderr, "[llama-amp-cal] WARN: dropped %lld/%lld non-finite activation row(s) on '%s'\n",
                            (long long) n_bad, (long long) n_tok, g.rep_name.c_str());
                    s_ptr = clean_rows.data();
                    s_rows = n_tok - n_bad;
                    s_lda = K;
                }
                ok = amp_cal_cpu_syrk_upper(
                    s_ptr, K, s_rows, s_lda,
                    g.shared_triu_f64.data(), g.diag_f64.data(), ctx->n_threads);
            }
            if (ok && !used_gpu_path && !g.diag_f64.empty()) {
                for (int64_t ci = 0; ci < K; ++ci) {
                    if (!std::isfinite(g.diag_f64[(size_t) ci])) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite Hessian diagonal detected on '" + g.rep_name + "' (NaN/Inf activation poisoned accumulation)";
                        return false;
                    }
                }
            }
            if (!ok) {
                ctx->had_error = true;
                ctx->error_msg = "SYRK accumulation failed on '" + g.rep_name + "'";
                return false;
            }
            g.shared_ntok += sel_w_sum;
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
            bool gpu_diag_done = false;
#ifdef GGML_USE_CUDA
            if (can_gpu_mul_mat && x_is_dev) {
                double * w_ptr  = (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && !ctx->group_expert_w_sums[it->second].empty())
                    ? &ctx->group_expert_w_sums[it->second][0] : nullptr;
                double * w2_ptr = (ctx->weighting_active && it->second < ctx->group_expert_w2_sums.size() && !ctx->group_expert_w2_sums[it->second].empty())
                    ? &ctx->group_expert_w2_sums[it->second][0] : nullptr;
                if (ctx->cuda_ctx->accumulate_diag_only(
                        x_ptr, x_is_dev, K, n_tok, eff_lda, gpu_sqrt_w,
                        g.diag_f64.data(), &g.expert_counts[0], w_ptr, w2_ptr)) {
                    gpu_diag_done = true;
                    ctx->gpu_acc_dirty_groups = true;
                    g.shared_ntok += sel_w_sum;
                }
            }
#endif
            if (!gpu_diag_done) {
                if (x_is_dev) {
                    const size_t nb = ggml_nbytes(src1);
                    ctx->host_src1_buf.resize(nb);
                    ggml_backend_tensor_get(src1, ctx->host_src1_buf.data(), 0, nb);
                    x_ptr = reinterpret_cast<const float *>(ctx->host_src1_buf.data());
                }
                int64_t n_bad = 0;
                double clean_w_sum  = 0.0;
                double clean_w2_sum = 0.0;
                const float * sw_diag = apply_tok_w ? sel_sqrt_w->data() : nullptr;
                for (int64_t r = 0; r < n_tok; ++r) {
                    const float * xr = x_ptr + (size_t) r * (size_t) eff_lda;
                    bool finite_row = true;
                    for (int64_t c = 0; c < K; ++c) {
                        if (!std::isfinite(xr[c])) { finite_row = false; break; }
                    }
                    if (!finite_row) { ++n_bad; continue; }
                    const double wr = sw_diag ? ((double) sw_diag[(size_t) r] * (double) sw_diag[(size_t) r]) : 1.0;
                    clean_w_sum  += wr;
                    clean_w2_sum += wr * wr;
                    for (int64_t c = 0; c < K; ++c) {
                        const double v = (double) xr[c];
                        g.diag_f64[(size_t) c] += v * v;
                    }
                }
                if (n_bad > std::max<int64_t>(64, n_tok / 100) || n_bad == n_tok) {
                    ctx->had_error = true;
                    ctx->error_msg = "non-finite activation rows (" + std::to_string((long long) n_bad) + "/" + std::to_string((long long) n_tok) + ") exceeded threshold on '" + g.rep_name + "'";
                    return false;
                }
                if (n_bad > 0) {
                    fprintf(stderr, "[llama-amp-cal] WARN: dropped %lld/%lld non-finite activation row(s) on '%s'\n",
                            (long long) n_bad, (long long) n_tok, g.rep_name.c_str());
                }
                for (int64_t c = 0; c < K; ++c) {
                    if (!std::isfinite(g.diag_f64[(size_t) c])) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite Hessian diagonal detected on '" + g.rep_name + "' (NaN/Inf activation poisoned accumulation)";
                        return false;
                    }
                }
                g.expert_counts[0] += (uint64_t) (n_tok - n_bad);
                if (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && !ctx->group_expert_w_sums[it->second].empty()) {
                    ctx->group_expert_w_sums[it->second][0] += clean_w_sum;
                    if (it->second < ctx->group_expert_w2_sums.size() && !ctx->group_expert_w2_sums[it->second].empty()) {
                        ctx->group_expert_w2_sums[it->second][0] += clean_w2_sum;
                    }
                }
                g.shared_ntok += clean_w_sum;
            }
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
        const float * gpu_moe_sqrt_w = apply_moe_w ? sel_moe_sqrt_w->data() : nullptr;
#ifdef GGML_USE_CUDA
        const bool can_gpu_moe = (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready());
#else
        const bool can_gpu_moe = false;
#endif
        const bool gpu_handles_moe_w = can_gpu_moe && eff_s1_dev &&
            (g.kind == AMP_HESS_DIAG_ONLY ||
             (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG && (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f)) ||
             g.kind == AMP_HESS_MOE_PER_EXPERT_FULL);
        if (apply_moe_w && !gpu_handles_moe_w) {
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
            gpu_moe_sqrt_w = nullptr;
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
        bool used_gpu_moe_path = false;
        bool gpu_w_sums_done   = false;
        if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG || g.kind == AMP_HESS_FULL_TRIU) {
            // 1) Shared full Hessian across tokens (when src1_ne1 == 1, each token appears once; else flatten n_tok * src1_ne1).
            const int64_t n_rows_shared = (src1_ne1 == 1) ? n_tok : (n_tok * src1_ne1);
            const int64_t lda_shared    = (src1_ne1 == 1) ? nb2_f : nb1_f;
            double * diag_out_shared    = (g.kind == AMP_HESS_FULL_TRIU && !g.diag_f64.empty()) ? g.diag_f64.data() : nullptr;
#ifdef GGML_USE_CUDA
            if (can_gpu_moe) {
                used_gpu_moe_path = true;
                if (src1_ne1 == 1 || nb2_f == src1_ne1 * nb1_f) {
                    // For src1_ne1 > 1 with gpu_moe_sqrt_w, we must avoid passing n_tok-length sqrt_w to n_rows_shared unless src1_ne1 == 1.
                    // If src1_ne1 == 1, pass gpu_moe_sqrt_w directly into accumulate_syrk_upper!
                    if (gpu_moe_sqrt_w && src1_ne1 > 1) {
                        std::vector<float> rep_sw((size_t) n_rows_shared);
                        for (int64_t tk = 0; tk < n_tok; ++tk)
                            for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                                rep_sw[(size_t) tk * (size_t) src1_ne1 + (size_t) i11] = gpu_moe_sqrt_w[(size_t) tk];
                        ok = ctx->cuda_ctx->accumulate_syrk_upper(
                            s1_ptr, eff_s1_dev, K, n_rows_shared, lda_shared,
                            g.shared_triu_f64.data(), diag_out_shared, 0, rep_sw.data());
                    } else {
                        ok = ctx->cuda_ctx->accumulate_syrk_upper(
                            s1_ptr, eff_s1_dev, K, n_rows_shared, lda_shared,
                            g.shared_triu_f64.data(), diag_out_shared, 0, gpu_moe_sqrt_w);
                    }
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
                    double * w_ptr  = (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && ctx->group_expert_w_sums[it->second].size() == (size_t) g.n_experts)
                        ? ctx->group_expert_w_sums[it->second].data() : nullptr;
                    double * w2_ptr = (ctx->weighting_active && it->second < ctx->group_expert_w2_sums.size() && ctx->group_expert_w2_sums[it->second].size() == (size_t) g.n_experts)
                        ? ctx->group_expert_w2_sums[it->second].data() : nullptr;
                    ok = ctx->cuda_ctx->accumulate_moe_diag(
                        s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                        K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data(),
                        gpu_moe_sqrt_w, w_ptr, w2_ptr, &gpu_w_sums_done);
                }
                if (ok) ctx->gpu_acc_dirty_groups = true;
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
                    std::vector<float> clean_s;
                    int64_t n_bad_s = 0;
                    const float * s_ptr = hs;
                    int64_t s_rows = n_rows_shared, s_lda = lda_shared;
                    if (!amp_cal_filter_finite_rows(hs, K, n_rows_shared, lda_shared, clean_s, n_bad_s) ||
                        n_bad_s > std::max<int64_t>(64, n_rows_shared / 100)) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite MoE activation rows (" + std::to_string((long long) n_bad_s) + "/" + std::to_string((long long) n_rows_shared) + ") exceeded threshold on '" + g.rep_name + "'";
                        return false;
                    }
                    if (n_bad_s > 0) {
                        fprintf(stderr, "[llama-amp-cal] WARN: dropped %lld/%lld non-finite MoE row(s) on '%s'\n",
                                (long long) n_bad_s, (long long) n_rows_shared, g.rep_name.c_str());
                        s_ptr = clean_s.data();
                        s_rows = n_rows_shared - n_bad_s;
                        s_lda = K;
                    }
                    ok = amp_cal_cpu_syrk_upper(s_ptr, K, s_rows, s_lda, g.shared_triu_f64.data(), diag_out_shared, ctx->n_threads);
                } else {
                    std::vector<float> flat((size_t) n_rows_shared * (size_t) K);
                    for (int64_t tk = 0; tk < n_tok; ++tk)
                        for (int64_t i11 = 0; i11 < src1_ne1; ++i11)
                            std::memcpy(flat.data() + ((size_t) tk * (size_t) src1_ne1 + (size_t) i11) * (size_t) K,
                                        hs + i11 * nb1_f + tk * nb2_f, (size_t) K * sizeof(float));
                    std::vector<float> clean_f;
                    int64_t n_bad_f = 0;
                    const float * s_ptr = flat.data();
                    int64_t s_rows = n_rows_shared;
                    if (!amp_cal_filter_finite_rows(flat.data(), K, n_rows_shared, K, clean_f, n_bad_f) ||
                        n_bad_f > std::max<int64_t>(64, n_rows_shared / 100)) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite MoE activation rows (" + std::to_string((long long) n_bad_f) + "/" + std::to_string((long long) n_rows_shared) + ") exceeded threshold on '" + g.rep_name + "'";
                        return false;
                    }
                    if (n_bad_f > 0) {
                        fprintf(stderr, "[llama-amp-cal] WARN: dropped %lld/%lld non-finite MoE row(s) on '%s'\n",
                                (long long) n_bad_f, (long long) n_rows_shared, g.rep_name.c_str());
                        s_ptr = clean_f.data();
                        s_rows = n_rows_shared - n_bad_f;
                    }
                    ok = amp_cal_cpu_syrk_upper(s_ptr, K, s_rows, K, g.shared_triu_f64.data(), diag_out_shared, ctx->n_threads);
                }
                if (ok && g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                    ok = amp_cal_cpu_moe_diag(
                        hs, hi, K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.diag_f64.data(), g.expert_counts.data());
                }
            }
            if (ok && !used_gpu_moe_path && !g.diag_f64.empty()) {
                for (double dv : g.diag_f64) {
                    if (!std::isfinite(dv)) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite MoE Hessian diagonal detected on '" + g.rep_name + "' (NaN/Inf activation poisoned accumulation)";
                        return false;
                    }
                }
            }
            if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG && ctx->weighting_active && !gpu_w_sums_done) {
                (void) accum_expert_w_sums();
            }
            g.shared_ntok += sel_moe_w_sum * (double) src1_ne1;
        } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
#ifdef GGML_USE_CUDA
            if (can_gpu_moe) {
                used_gpu_moe_path = true;
                double * w_ptr  = (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && ctx->group_expert_w_sums[it->second].size() == (size_t) g.n_experts)
                    ? ctx->group_expert_w_sums[it->second].data() : nullptr;
                double * w2_ptr = (ctx->weighting_active && it->second < ctx->group_expert_w2_sums.size() && ctx->group_expert_w2_sums[it->second].size() == (size_t) g.n_experts)
                    ? ctx->group_expert_w2_sums[it->second].data() : nullptr;
                ok = ctx->cuda_ctx->accumulate_moe_small_k_full(
                    s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.shared_triu_f64.data(), g.expert_triu_f64.data(), g.expert_counts.data(),
                    gpu_moe_sqrt_w, w_ptr, w2_ptr, &gpu_w_sums_done);
                if (ok) {
                    ctx->gpu_acc_dirty_groups = true;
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
            if (ok && !used_gpu_moe_path) {
                const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
                auto triu_diag_finite = [&](const double * triu) -> bool {
                    size_t pos = 0;
                    for (int64_t r = 0; r < K; ++r) {
                        if (!std::isfinite(triu[pos])) return false;
                        pos += (size_t) (K - r);
                    }
                    return true;
                };
                if (!g.shared_triu_f64.empty() && !triu_diag_finite(g.shared_triu_f64.data())) {
                    ctx->had_error = true;
                    ctx->error_msg = "non-finite MoE per-expert Hessian diagonal detected on '" + g.rep_name + "' (NaN/Inf activation poisoned accumulation)";
                    return false;
                }
                if (!g.expert_triu_f64.empty()) {
                    for (int64_t ex = 0; ex < g.n_experts; ++ex) {
                        if (!triu_diag_finite(g.expert_triu_f64.data() + (size_t) ex * n_tri)) {
                            ctx->had_error = true;
                            ctx->error_msg = "non-finite MoE per-expert Hessian diagonal detected on '" + g.rep_name + "' expert " + std::to_string((long long) ex);
                            return false;
                        }
                    }
                }
            }
            g.shared_ntok += (ctx->weighting_active && !gpu_w_sums_done) ? accum_expert_w_sums() : (ctx->weighting_active ? sel_moe_w_sum * (double) n_top_k : (double) (n_tok * n_top_k));
        } else if (g.kind == AMP_HESS_DIAG_ONLY) {
#ifdef GGML_USE_CUDA
            if (can_gpu_moe) {
                used_gpu_moe_path = true;
                double * w_ptr  = (ctx->weighting_active && it->second < ctx->group_expert_w_sums.size() && ctx->group_expert_w_sums[it->second].size() == (size_t) g.n_experts)
                    ? ctx->group_expert_w_sums[it->second].data() : nullptr;
                double * w2_ptr = (ctx->weighting_active && it->second < ctx->group_expert_w2_sums.size() && ctx->group_expert_w2_sums[it->second].size() == (size_t) g.n_experts)
                    ? ctx->group_expert_w2_sums[it->second].data() : nullptr;
                ok = ctx->cuda_ctx->accumulate_moe_diag(
                    s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                    K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                    g.diag_f64.data(), g.expert_counts.data(),
                    gpu_moe_sqrt_w, w_ptr, w2_ptr, &gpu_w_sums_done);
                if (ok) ctx->gpu_acc_dirty_groups = true;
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
            if (ok && !used_gpu_moe_path && !g.diag_f64.empty()) {
                for (double dv : g.diag_f64) {
                    if (!std::isfinite(dv)) {
                        ctx->had_error = true;
                        ctx->error_msg = "non-finite MoE Hessian diagonal detected on '" + g.rep_name + "' (NaN/Inf activation poisoned accumulation)";
                        return false;
                    }
                }
            }
            g.shared_ntok += (ctx->weighting_active && !gpu_w_sums_done) ? accum_expert_w_sums() : (ctx->weighting_active ? sel_moe_w_sum * (double) n_top_k : (double) (n_tok * n_top_k));
        } else if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
            // HESSDOWN: every routed event is counted (cross-check against the main calibration's counts); rows of selected experts are
            // buffered and folded into their fp32 Gram buf_rows at a time. When CUDA calibration is active and src1 resides on device,
            // gather only selected rows on-device via W1-D's gather_selected_rows_to_host(); otherwise fall back to the host path.
            const size_t B = (size_t) g.subset_buf_rows;
            int64_t n_bad_sub = 0;
            int64_t n_sel_rows = 0;
            bool gpu_gathered = false;
#ifdef GGML_USE_CUDA
            if (ctx->use_cuda && ctx->cuda_ctx && ctx->cuda_ctx->is_ready() && eff_s1_dev) {
                std::vector<float>   gathered;
                std::vector<int32_t> g_slots;
                std::vector<int32_t> g_eids;
                if (ctx->cuda_ctx->gather_selected_rows_to_host(
                        s1_ptr, eff_s1_dev, id_ptr, ids_is_dev,
                        K, src1_ne1, nb1_f, nb2_f, n_top_k, n_tok, ids_nb1_i, g.n_experts,
                        g.subset_slot_of.data(), gathered, g_slots, g_eids, &g.expert_counts)) {
                    gpu_gathered = true;
                    const size_t n_sel = g_slots.size();
                    for (size_t i = 0; i < n_sel && ok; ++i) {
                        const float * x = gathered.data() + i * (size_t) K;
                        bool finite_row = true;
                        for (int64_t c = 0; c < K; ++c) {
                            if (!std::isfinite(x[c])) { finite_row = false; break; }
                        }
                        if (!finite_row) { ++n_bad_sub; continue; }
                        ++n_sel_rows;
                        const int32_t slot = g_slots[i];
                        const int32_t ex   = g_eids[i];
                        g.expert_counts[(size_t) ex] += 1u;
                        float * dst = g.subset_buf.data() + ((size_t) slot * B + (size_t) g.subset_buf_n[(size_t) slot]) * (size_t) K;
                        std::memcpy(dst, x, (size_t) K * sizeof(float));
                        if ((size_t) ++g.subset_buf_n[(size_t) slot] == B && !subset_flush_slot(g, (size_t) slot, ctx->n_threads)) { ok = false; break; }
                    }
                }
            }
#endif
            if (!gpu_gathered) {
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
                for (int64_t tk = 0; tk < n_tok && ok; ++tk) {
                    const int32_t * row_ids = hi + tk * ids_nb1_i;
                    for (int64_t rk = 0; rk < n_top_k; ++rk) {
                        const int32_t ex = row_ids[rk];
                        if (ex < 0 || ex >= g.n_experts) continue;
                        const int32_t slot = g.subset_slot_of[(size_t) ex];
                        if (slot < 0) {
                            g.expert_counts[(size_t) ex] += 1u;
                            continue;
                        }
                        const float * x = hs + (rk % src1_ne1) * nb1_f + tk * nb2_f;
                        bool finite_row = true;
                        for (int64_t c = 0; c < K; ++c) {
                            if (!std::isfinite(x[c])) { finite_row = false; break; }
                        }
                        if (!finite_row) { ++n_bad_sub; continue; }
                        ++n_sel_rows;
                        g.expert_counts[(size_t) ex] += 1u;
                        float * dst = g.subset_buf.data() + ((size_t) slot * B + (size_t) g.subset_buf_n[(size_t) slot]) * (size_t) K;
                        std::memcpy(dst, x, (size_t) K * sizeof(float));
                        if ((size_t) ++g.subset_buf_n[(size_t) slot] == B && !subset_flush_slot(g, (size_t) slot, ctx->n_threads)) { ok = false; break; }
                    }
                }
            }
            if (ok && n_bad_sub > std::max<int64_t>(64, (n_bad_sub + n_sel_rows) / 100)) {
                ctx->had_error = true;
                ctx->error_msg = "non-finite HESSDOWN activation rows (" + std::to_string((long long) n_bad_sub) + "/" + std::to_string((long long) (n_bad_sub + n_sel_rows)) + ") exceeded threshold on '" + g.rep_name + "'";
                return false;
            }
            if (n_bad_sub > 0) {
                fprintf(stderr, "[llama-amp-cal] WARN: dropped %lld/%lld non-finite HESSDOWN row(s) on '%s'\n",
                        (long long) n_bad_sub, (long long) (n_bad_sub + n_sel_rows), g.rep_name.c_str());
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
    AmpProbeFlipRef           flip_ref;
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
        bool compute_entropy = false,
        bool compute_q_flip = false,
        const AmpMarginGate * flip_gate = nullptr) {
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
    if (compute_q_flip) {
        const AmpMarginGate g = flip_gate ? *flip_gate : AmpMarginGate{};
        amp_build_probe_flip_ref(logits, (int32_t) n_vocab, g, out.flip_ref);
    } else {
        out.flip_ref = {};
    }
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
        std::vector<uint8_t> & noisy_out,
        int n_threads,
        double & realized) {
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
        noisy_out,
        n_threads, &realized);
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
    const llama_model *                                   model = nullptr;   // resolves scheduler copies of host weights
    std::unordered_map<std::string, const ggml_tensor *>  live_weights;
    size_t                                                n_via_copy = 0;    // weights reached through a copy (op offload)
};

// A GPU that runs the op of a CPU-resident weight (op offload, partial -ngl) reads a scheduler copy named
// "<backend>#<weight>#<copy>" that is refilled from the host weight on every evaluation. The probe must perturb
// the host weight itself, so map the copy back to it by name. Returns nullptr when <t> is not such a copy.
static const ggml_tensor * probe_host_weight_of_copy(const ProbeResolveCtx * ctx, const ggml_tensor * t) {
    if (!ctx || !ctx->model || !t) return nullptr;
    const char * nm = t->name;
    const char * a  = std::strchr(nm, '#');
    const char * b  = a ? std::strrchr(nm, '#') : nullptr;
    if (!a || !b || b <= a + 1) return nullptr;
    const std::string inner(a + 1, (size_t) (b - a - 1));
    const ggml_tensor * w = llama_model_get_weight_tensor(ctx->model, inner.c_str());
    if (!w || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return nullptr;
    if (!ggml_backend_buffer_is_host(w->buffer)) return nullptr;   // only host weights are copied per evaluation
    if (w->type != t->type || !ggml_are_same_shape(w, t)) return nullptr;
    return w;
}

static bool probe_resolve_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = reinterpret_cast<ProbeResolveCtx *>(user_data);
    if (!ctx || !ctx->active || !ask || !t) return false;
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) return false;

    const ggml_tensor * w = t->src[0];
    while (w && (w->view_src != nullptr || w->op == GGML_OP_VIEW || w->op == GGML_OP_RESHAPE || w->op == GGML_OP_CONT)) {
        w = w->view_src ? w->view_src : w->src[0];
    }
    bool via_copy = false;
    if (w && w->buffer && ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        const ggml_tensor * hw = probe_host_weight_of_copy(ctx, w);
        if (hw) { w = hw; via_copy = true; }
    }
    if (!w || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const std::string wname = GraphInspector::canonical_tensor_name(w->name);
    if (wname.empty()) return false;
    if (ctx->allowed_names && !ctx->allowed_names->empty() && !ctx->allowed_names->count(wname)) {
        return false;
    }
    auto ins = ctx->live_weights.emplace(wname, w);
    if (!ins.second) ins.first->second = w;
    else if (via_copy) ++ctx->n_via_copy;
    return false; // Zero mid-graph syncs!
}

static uint64_t subset_acc_bytes(const HessAccumState & g, bool use_f64) {
    const uint64_t gram_b = hd_bytes_per_expert(g.K) * (use_f64 ? 2ull : 1ull);
    const uint64_t per = gram_b + (uint64_t) g.subset_buf_rows * (uint64_t) g.K * sizeof(float) + sizeof(int64_t) + sizeof(int32_t);
    return per * g.subset_ids.size() + (uint64_t) g.n_experts * (sizeof(uint64_t) + sizeof(int32_t));
}

static uint64_t subset_acc_bytes(const HessAccumState & g) {
    return subset_acc_bytes(g, g.subset_use_f64);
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
        case AMP_HESS_MOE_SUBSET_FULL:
            return (size_t) subset_acc_bytes(g);
        default:
            return 0u;
    }
}

// HESSDOWN: fold the pending rows of one selected expert (or all of them) into its FP64 (or FP32 fallback) Gram.
static bool subset_flush_slot(HessAccumState & g, size_t slot, int n_threads) {
    const int64_t n = g.subset_buf_n[slot];
    if (n <= 0) return true;
    const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
    const float * rows = g.subset_buf.data() + slot * (size_t) g.subset_buf_rows * (size_t) g.K;
    const bool ok = g.subset_use_f64
        ? amp_cal_cpu_syrk_upper(rows, g.K, n, g.K, g.subset_triu_f64.data() + slot * n_tri, nullptr, n_threads)
        : hd_rank_update_f32(g.subset_triu_f32.data() + slot * n_tri, g.K, rows, n, n_threads);
    g.subset_buf_n[slot] = 0;
    return ok;
}
static bool subset_flush_all(std::vector<HessAccumState> & groups, int n_threads) {
    for (auto & g : groups) {
        if (g.kind != AMP_HESS_MOE_SUBSET_FULL) continue;
        for (size_t s = 0; s < g.subset_ids.size(); ++s) if (!subset_flush_slot(g, s, n_threads)) return false;
    }
    return true;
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
        std::vector<uint8_t> & noisy_out,
        int n_threads,
        double * realized_rel_mse) {
    if (realized_rel_mse) *realized_rel_mse = 0.0;
    if (!amp_type_is_calibratable_weight(ggml_type_id)) return false;
    const ggml_type tt = (ggml_type) ggml_type_id;
    if (K <= 0 || M <= 0 || E <= 0 || D3 <= 0 || M > INT64_MAX / E || M * E > INT64_MAX / D3) return false;
    const int64_t M_tot = M * E * D3;
    const int64_t blck = ggml_blck_size(tt);
    if (blck <= 0 || (K % blck) != 0) return false;

    const auto * traits = ggml_get_type_traits(tt);
    const bool is_f32  = (tt == GGML_TYPE_F32);
    const bool is_f16  = (tt == GGML_TYPE_F16);
    const bool is_bf16 = (tt == GGML_TYPE_BF16);

    const size_t row_bytes = ggml_row_size(tt, K);
    if (!row_bytes || (size_t) M_tot > SIZE_MAX / row_bytes || clean_bytes.size() != (size_t) M_tot * row_bytes) return false;
    noisy_out.resize(clean_bytes.size());

    const bool has_per_expert_diag = (h_diag_opt && E > 1 && (int64_t) h_diag_opt->size() == E * K);
    const bool has_shared_diag     = (h_diag_opt && (int64_t) h_diag_opt->size() >= K);

    std::vector<float> col_tilt((size_t) K, 1.0f);
    static const bool no_tilt = std::getenv("AMP_CAL_PROBE_NO_TILT") != nullptr;   // diagnostic: plain block-RMS noise, no H-diagonal shaping
    if (!has_per_expert_diag && has_shared_diag && !no_tilt) {
        build_col_tilt_slice(h_diag_opt->data(), K, col_tilt);
    }

    const float sigma_scale = (float) std::sqrt(std::max(rel_mse, 1e-9));
    const int64_t blk = 256;
    const std::string cname = tensor_name ? GraphInspector::canonical_tensor_name(tensor_name) : std::string("anon");
    PortableRng rng(fnv1a_64_str(cname) ^ 0xA5A55A5A12345678ULL);

    // realized perturbation of a quantized tensor: the requantizer can swallow or inflate the requested noise (block scales, rounding
    // boundaries), so measure what actually changed in decoded weight space and reject a degenerate probe instead of recording it as if it had the requested strength.
    const bool measure_realized = realized_rel_mse || !(is_f32 || is_f16 || is_bf16);
    const int64_t n_blk = (K + blk - 1) / blk;

    // Rows run in chunks, three phases each: (1) parallel decode + per-block amplitude, (2) a sequential pass that snapshots the noise
    // stream at each row start (skip_normals, no Box-Muller), (3) parallel noise + requantize. Every element gets the same normal draw as
    // a single sequential loop, so the output bytes do not depend on the thread count.
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    int nt = std::max(1, std::min(n_threads, hw));
    if ((int64_t) M_tot * K < (int64_t) 1 << 16) nt = 1;
    const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(M, ((int64_t) 8 << 20) / K));

    std::vector<float> buf((size_t) chunk_rows * (size_t) K);
    std::vector<float> clean_buf(measure_realized ? (size_t) chunk_rows * (size_t) K : 0);
    std::vector<float> amps((size_t) chunk_rows * (size_t) n_blk);
    std::vector<uint64_t> n_draw((size_t) chunk_rows);
    std::vector<PortableRng> row_rng((size_t) chunk_rows, rng);
    std::vector<double> row_num((size_t) chunk_rows), row_den((size_t) chunk_rows);
    std::vector<std::vector<float>> back_tls(measure_realized ? (size_t) nt : 0, std::vector<float>((size_t) K));

    auto run_rows = [&](int64_t n_rows, const std::function<void(int, int64_t)> & fn) {
        const int use = (int) std::min<int64_t>(nt, n_rows);
        if (use <= 1) { for (int64_t i = 0; i < n_rows; ++i) fn(0, i); return; }
        std::vector<std::thread> th;
        th.reserve((size_t) use);
        for (int t = 0; t < use; ++t) {
            th.emplace_back([&, t]() {
                const int64_t i0 = n_rows * t / use, i1 = n_rows * (t + 1) / use;
                for (int64_t i = i0; i < i1; ++i) fn(t, i);
            });
        }
        for (auto & x : th) x.join();
    };

    // The realized-MSE sums are added per row and then in row order: the same for any thread count, including the differenced slope.
    double real_num = 0.0, real_den = 0.0;
    for (int64_t d3 = 0; d3 < D3; ++d3) {
        for (int64_t e = 0; e < E; ++e) {
            if (has_per_expert_diag && !no_tilt) {
                build_col_tilt_slice(h_diag_opt->data() + (size_t) e * (size_t) K, K, col_tilt);
            }
            for (int64_t c0 = 0; c0 < M; c0 += chunk_rows) {
                const int64_t n_rows = std::min(chunk_rows, M - c0);
                const int64_t rbase  = (d3 * E + e) * M + c0;

                run_rows(n_rows, [&](int, int64_t i) {
                    const uint8_t * src_r = clean_bytes.data() + (size_t) (rbase + i) * row_bytes;
                    float * row_f32 = buf.data() + (size_t) i * (size_t) K;
                    if (is_f32) {
                        std::memcpy(row_f32, src_r, (size_t) K * sizeof(float));
                    } else if (is_f16) {
                        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src_r), row_f32, K);
                    } else if (is_bf16) {
                        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src_r), row_f32, K);
                    } else {
                        traits->to_float(src_r, row_f32, K);
                    }
                    if (measure_realized) std::memcpy(clean_buf.data() + (size_t) i * (size_t) K, row_f32, (size_t) K * sizeof(float));
                    uint64_t nd = 0;
                    for (int64_t b = 0; b < n_blk; ++b) {
                        const int64_t b0 = b * blk, b1 = std::min(K, b0 + blk);
                        double sum2 = 0.0;
                        for (int64_t c = b0; c < b1; ++c) {
                            const double v = std::isfinite(row_f32[c]) ? (double) row_f32[c] : 0.0;
                            sum2 += v * v;
                        }
                        const float rms = (float) std::sqrt(sum2 / (double) (b1 - b0));
                        const float amp = sigma_scale * rms;
                        amps[(size_t) (i * n_blk + b)] = amp;
                        if (amp > 0.0f) nd += (uint64_t) (b1 - b0);
                    }
                    n_draw[(size_t) i] = nd;
                });

                for (int64_t i = 0; i < n_rows; ++i) {
                    row_rng[(size_t) i] = rng;
                    rng.skip_normals(n_draw[(size_t) i]);
                }

                run_rows(n_rows, [&](int t, int64_t i) {
                    float * row_f32 = buf.data() + (size_t) i * (size_t) K;
                    PortableRng lr = row_rng[(size_t) i];
                    for (int64_t b = 0; b < n_blk; ++b) {
                        const float amp = amps[(size_t) (i * n_blk + b)];
                        if (!(amp > 0.0f)) continue;
                        const int64_t b0 = b * blk, b1 = std::min(K, b0 + blk);
                        for (int64_t c = b0; c < b1; ++c) {
                            const float nv = row_f32[c] + amp * col_tilt[(size_t) c] * lr.next_normal_f32();
                            row_f32[c] = std::isfinite(nv) ? nv : 0.0f;
                        }
                    }
                    uint8_t * dst_r = noisy_out.data() + (size_t) (rbase + i) * row_bytes;
                    if (is_f32) {
                        std::memcpy(dst_r, row_f32, (size_t) K * sizeof(float));
                    } else if (is_f16) {
                        ggml_fp32_to_fp16_row(row_f32, reinterpret_cast<ggml_fp16_t *>(dst_r), K);
                    } else if (is_bf16) {
                        ggml_fp32_to_bf16_row_ref(row_f32, reinterpret_cast<ggml_bf16_t *>(dst_r), K);
                    } else {
                        traits->from_float_ref(row_f32, dst_r, K);
                    }
                    if (measure_realized) {
                        float * back_f32 = is_f32 ? row_f32 : back_tls[(size_t) t].data();
                        const float * clean_f32 = clean_buf.data() + (size_t) i * (size_t) K;
                        if (is_f16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(dst_r), back_f32, K);
                        else if (is_bf16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(dst_r), back_f32, K);
                        else if (!is_f32) traits->to_float(dst_r, back_f32, K);
                        double num = 0.0, den = 0.0;
                        for (int64_t c = 0; c < K; ++c) {
                            const double cv = std::isfinite(clean_f32[c]) ? (double) clean_f32[c] : 0.0;
                            const double dv = (double) back_f32[c] - cv;
                            num += dv * dv;
                            den += cv * cv;
                        }
                        row_num[(size_t) i] = num;
                        row_den[(size_t) i] = den;
                    }
                });
                if (measure_realized) {
                    for (int64_t i = 0; i < n_rows; ++i) { real_num += row_num[(size_t) i]; real_den += row_den[(size_t) i]; }
                }
            }
        }
    }
    if (measure_realized && real_den > 0.0 && rel_mse > 0.0) {
        const double realized = real_num / real_den;
        if (realized_rel_mse) *realized_rel_mse = realized;
        if (!(realized >= 0.1 * rel_mse && realized <= 10.0 * rel_mse)) {
            fprintf(stderr, "[llama-amp-cal] probe on %s rejected: the requantized weights changed by rel_mse %.3g, requested %.3g (outside 0.1x..10x): the probe strength is not what was asked for\n",
                    tensor_name ? tensor_name : "?", realized, rel_mse);
            return false;
        }
    }
    return true;
}

double amp_probe_slope(double delta_lo, double delta_hi, double realized_lo, double realized_hi, double reference) {
    if (!(realized_hi > realized_lo)) return 0.0;
    return (delta_hi - delta_lo) / (realized_hi - realized_lo) * reference;
}

double amp_probe_slope_floor(double noise_floor, double lever) {
    if (!(lever > 0.0) || !std::isfinite(lever)) return std::numeric_limits<double>::infinity();
    return std::max(1e-9, noise_floor / lever);
}

double amp_probe_retry_strength(double slope, double noise_floor, double high_strength) {
    if (slope > std::max(noise_floor, 1e-9) || high_strength >= 0.5) return 0.0;
    return std::min(0.5, 3.0 * high_strength);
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
        bool & out_used_sjkvarn4,
        int32_t force_ub = 0, int32_t force_ctx = 0, int32_t force_kv = -1) {   // force_*: a resume rebuilds EXACTLY the saved plan (0/-1 = ladder as usual)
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

    if (force_ub > 0 && force_ctx > 0) { ub_ladder = { force_ub }; ctx_ladder = { force_ctx }; }
    for (int32_t cur_ctx : ctx_ladder) {
        if (cur_ctx > want_ctx && !(force_ub > 0 && force_ctx > 0)) continue;
        for (int32_t cur_ub : ub_ladder) {
            const int32_t eff_ub = std::min(cur_ub, cur_ctx);
            for (int kv_try = 0; kv_try < (prefer_sjkvarn4 ? 2 : 1); ++kv_try) {
                if (force_kv >= 0 && ((prefer_sjkvarn4 && kv_try == 0) ? 1 : 0) != force_kv) continue;
                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx             = (uint32_t) cur_ctx;
                cparams.n_batch           = (uint32_t) eff_ub;
                cparams.n_ubatch          = (uint32_t) eff_ub;
                cparams.n_threads         = n_threads;
                cparams.n_threads_batch   = n_threads;
                // Enable GPU op_offload in Pass 1 so partial-offload models stream host layers onto
                // GPU Tensor Cores instead of stalling on CPU! (Pass 0 already verified USAGE_WEIGHTS.)
                cparams.op_offload        = (cb_ctx && cb_ctx->use_cuda);
                cparams.moe_cache_size    = SIZE_MAX; // disable auto MoE expert cache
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
                    out_ub            = (int32_t) llama_n_ubatch(lctx);   // the context's own value (== eff_ub unless the loader clamped it)
                    if (out_ub != eff_ub) printf("[llama-amp-cal] NOTE: context reports n_ubatch=%d, requested %d\n", out_ub, eff_ub);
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
        const llama_model_params & params) {
    if (src.split_paths.empty()) return nullptr;
    llama_model_params mparams = params;
    mparams.moe_keep_on_gpu = false; // the tools size their own buffers with the experts in host storage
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

std::vector<AmpCalibDocSplit> amp_split_calib_text_docs_with_delims(const std::string & text, bool split_paragraphs) {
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

    const bool has_explicit_ctrl_delim =
        text.find("<|amp_doc|>") != std::string::npos ||
        text.find("<|end_of_text|>") != std::string::npos ||
        text.find("<|endoftext|>") != std::string::npos;
    // When explicit document/EOS control delimiters are present, split ONLY on them so
    // whole documents (e.g. Python files with blank-line "\n\n\n" spacing) stay intact.
    std::vector<AmpCalibDocSplit> docs = has_explicit_ctrl_delim
        ? split_on_delims(text, { "<|amp_doc|>", "<|end_of_text|>", "<|endoftext|>" })
        : split_on_delims(text, { "<|amp_doc|>", "<|end_of_text|>", "<|endoftext|>", "\n\n\n" });
    if (!has_explicit_ctrl_delim && split_paragraphs && docs.size() < 8u && text.size() >= 8192u) {
        std::vector<AmpCalibDocSplit> dash_docs = split_on_delims(text, { "<|amp_doc|>", "<|end_of_text|>", "<|endoftext|>", "\n\n---\n\n", "\n\n\n" });
        if (dash_docs.size() > docs.size()) {
            docs = std::move(dash_docs);
        }
        if (docs.size() < 8u) {
            std::vector<AmpCalibDocSplit> para_docs;
            std::vector<AmpCalibDocSplit> src_docs = docs;
            if (src_docs.empty()) {
                src_docs.push_back(AmpCalibDocSplit{ text, "" });
            }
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
        int64_t max_pos_budget,
        int32_t long_ctx,
        double long_frac) {
    AmpProbeSchedule sched;
    if (candidate_chunk_starts.empty() || chunk_len < 4 || max_pos_budget <= 0) {
        return sched;
    }
    int64_t hard_budget = std::min<int64_t>(16384LL, max_pos_budget);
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

    if (long_ctx > chunk_len && long_frac > 0.0 && long_frac <= 1.0) {
        int64_t available = 0;
        for (const auto & c : valid_chunks) available += ((int64_t) c.second + stride_eff - 1) / stride_eff;
        const int32_t first = std::max(chunk_len, long_ctx / 2);
        const int64_t capacity = 1 + (long_ctx - 1 - first) / stride_eff;
        const int64_t count = std::min<int64_t>(capacity, std::llround(long_frac * std::min(available, hard_budget)));
        for (int64_t i = 0; i < count; ++i) {
            sched.long_positions.push_back(long_ctx - 1 - (int32_t) ((count - 1 - i) * (long_ctx - first) / count));
        }
        sched.total_positions = count;
        hard_budget = std::min(available, hard_budget) - count;
        if (hard_budget == 0) return sched;
    }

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

static std::string probe_stratified_role(const AmpTensorRecord & tr) {
    const std::string & n = tr.name;
    if (tr.role_flags & AMP_ROLE_OUTPUT)     return "output";
    if (tr.role_flags & AMP_ROLE_MOE_ROUTER) return "router";
    if (tr.role_flags & AMP_ROLE_SHARED_EXP) return "shared_exp";
    if (tr.role_flags & AMP_ROLE_SSM_GDN)    return "ssm_gdn";
    if (n.find("ffn_down") != std::string::npos) return "ffn_down";
    if (n.find("ffn_gate_up") != std::string::npos) return "ffn_gate_up";
    if (n.find("ffn_gate") != std::string::npos) return "ffn_gate";
    if (n.find("ffn_up")   != std::string::npos) return "ffn_up";
    if (n.find("attn_output") != std::string::npos) return "attn_output";
    if (n.find("attn_gate")   != std::string::npos) return "attn_gate";
    if (n.find("attn_qkv")    != std::string::npos) return "attn_qkv";
    if (n.find("attn_q")      != std::string::npos) return "attn_q";
    if (n.find("attn_k")      != std::string::npos) return "attn_k";
    if (n.find("attn_v")      != std::string::npos) return "attn_v";
    if (tr.role_flags & AMP_ROLE_ATTN) return "attn";
    if (tr.role_flags & AMP_ROLE_FFN)  return "ffn";
    return "other";
}

std::vector<size_t> amp_select_stratified_probe_indices(
        const std::vector<AmpTensorRecord> & tensors,
        const std::vector<size_t> & cand_indices,
        int32_t n_bands,
        int32_t max_count) {
    if (cand_indices.empty()) return {};
    if (max_count <= 0 || (size_t) max_count >= cand_indices.size()) return cand_indices;
    int32_t max_layer = -1;
    for (size_t ci : cand_indices) {
        if (ci < tensors.size()) max_layer = std::max(max_layer, tensors[ci].layer_idx);
    }
    const int32_t n_layers = std::max(1, max_layer + 1);
    const int32_t eff_bands = std::clamp(n_bands, 1, n_layers);

    // Group candidate indices into deterministic (band, role) buckets (-1 = non-layer such as output head).
    std::map<std::pair<int32_t, std::string>, std::vector<size_t>> buckets;
    for (size_t ci : cand_indices) {
        if (ci >= tensors.size()) continue;
        const auto & tr = tensors[ci];
        const int32_t band = (tr.layer_idx >= 0)
            ? std::min(eff_bands - 1, (int32_t) (((int64_t) tr.layer_idx * eff_bands) / n_layers))
            : -1;
        buckets[{ band, probe_stratified_role(tr) }].push_back(ci);
    }
    // Round-robin across buckets picking evenly-spaced representatives within each bucket.
    struct BucketCursor {
        std::vector<size_t> items;
        size_t              picked = 0;
    };
    std::vector<BucketCursor> order;
    order.reserve(buckets.size());
    for (auto & kv : buckets) {
        order.push_back({ std::move(kv.second), 0u });
    }
    std::vector<size_t> selected;
    selected.reserve((size_t) max_count);
    std::unordered_set<size_t> used;
    used.reserve((size_t) max_count * 2u);
    size_t round = 0;
    while ((int32_t) selected.size() < max_count) {
        bool any = false;
        for (auto & bc : order) {
            if ((int32_t) selected.size() >= max_count) break;
            if (bc.picked >= bc.items.size()) continue;
            // Pick middle item first on round 0, then spread across remaining items.
            const size_t n = bc.items.size();
            size_t pick_pos = (round == 0) ? (n / 2u) : ((bc.picked * n) / std::min<size_t>(n, (size_t) max_count));
            // Advance linearly if already taken
            for (size_t tries = 0; tries < n; ++tries) {
                const size_t cand_i = bc.items[(pick_pos + tries) % n];
                if (!used.count(cand_i)) {
                    used.insert(cand_i);
                    selected.push_back(cand_i);
                    ++bc.picked;
                    any = true;
                    break;
                }
            }
        }
        if (!any) break;
        ++round;
    }
    std::sort(selected.begin(), selected.end());
    return selected;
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
    if (!tf) {
        if (err) *err = "failed seeking in text file '" + path + "'";
        return false;
    }
    out.resize(read_sz);
    if (read_sz > 0) {
        tf.read(&out[0], (std::streamsize) read_sz);
        if (!tf || (size_t) tf.gcount() != read_sz) {   // a short read would silently change the whole calibration corpus
            const size_t got = (size_t) tf.gcount();
            out.clear();
            if (err) *err = "short read of text file '" + path + "': got " + std::to_string(got) + " of " + std::to_string(read_sz) + " bytes";
            return false;
        }
    }
    return true;
}

std::string amp_compute_cal_cache_hex(
        const std::array<uint8_t, 32> & model_sha,
        const AmpCalOptions & opts) {
    Sha256 s;
    s.update_str("amp-autocal-v12"); // bumped for whole-doc delimiter splitting & achievable deep-ctx floor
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
    const char * no_chat_ck = std::getenv("AMP_CAL_NO_CHAT_MIX");
    const uint8_t no_chat_b = (no_chat_ck && std::strcmp(no_chat_ck, "1") == 0) ? 1u : 0u;
    const char * force_chat_ck = std::getenv("AMP_CAL_FORCE_CHAT_MIX");
    const uint8_t force_chat_b = (force_chat_ck && std::strcmp(force_chat_ck, "1") == 0) ? 1u : 0u;
    s.update_pod(no_chat_b); // P1-2: include AMP_CAL_NO_CHAT_MIX in calibration cache key
    if (!no_chat_b) {
        s.update_str("chat20-cap-262k-524k"); // invalidate pre-v0.9.6 64K-capped native-chat caches
    }
    if (force_chat_b) {
        s.update_str("force-chat-mix-1");
    }
    const uint32_t pm = (uint32_t) opts.probe_metric;
    s.update_pod(pm);
    s.update_pod(opts.probe_tokens);
    s.update_pod(opts.probe_chunk);
    s.update_pod(opts.probe_stride);
    s.update_pod(opts.probe_long_ctx);
    s.update_pod(opts.probe_long_frac);
    s.update_pod(opts.probe_rel_mse);
    if (opts.probe_diff_mult > 1.0) s.update_pod(opts.probe_diff_mult);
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
    if (opts.depth_sched.enabled) {
        // EXTREV-LONGCAL: only hashed when ON, so OFF fingerprints stay byte-identical to the base.
        s.update_str("depth-sched-v1:");
        s.update_pod(opts.depth_sched.min_pos);
        s.update_pod(opts.depth_sched.max_pos);
        s.update_pod(opts.depth_win);
        const uint8_t dprobe = opts.depth_probe ? 1u : 0u;
        s.update_pod(dprobe);
        s.update_pod(opts.depth_probe_span);
        s.update_pod(opts.depth_probe_docs);
    }
    if (opts.moe_pool_aligned) {
        s.update_str("moe-pool-aligned-v1");
    }
    if (opts.probe_max_positions != 512) {
        s.update_str("probe-max-pos-v1:");
        s.update_pod(opts.probe_max_positions);
    }
    if (opts.probe_stratified) {
        s.update_str("probe-strat-v1:");
        s.update_pod(opts.probe_bands);
    }
    if (opts.tmask) {
        s.update_str("tmask-v1:"); // EXTREV-MTOKLOSS: only hashed when on, so flag-off keys are unchanged
    }
    if (std::getenv("AMP_CAL_PROBE_NO_TILT") != nullptr) {
        s.update_str("probe-no-tilt-v1:");
    }
    if (opts.compute_q_flip) {
        s.update_str("qflip-v1:");
        s.update_pod(opts.flip_margin_gate.sigma0);
        s.update_pod(opts.flip_margin_gate.nu);
        s.update_pod(opts.flip_margin_gate.p_lo);
        s.update_pod(opts.flip_margin_gate.p_hi);
        s.update_pod(opts.flip_margin_gate.top_k);
        s.update_pod(opts.flip_margin_gate.m_cut_mult);
    }
    return Sha256::to_hex(s.finish());
}

namespace {

// Per-tensor probe journal (<out>.probes), v2. Every finished probe measurement is appended as one checksummed line and fsynced, so a crash or OOM kill in the
// sensitivity probe (a crash during a long probe pass) costs at most the tensor in flight. The journal stores RAW measurements; the noise-floor decision and the
// baseline subtraction are applied when the final table is assembled, with ONE baseline for the whole journal (the one recorded by its first session).
// The header is a SHA-256 over everything that determines what is measured (model, plan, Pass 1 evidence incl. every Hessian diagonal, probe settings and the
// actual probe tokens/positions, candidate list, --reuse-hess source): a journal for any other evidence is moved aside (.stale), never reused.
struct ProbeJournal {
    struct Rec { double delta = 0.0, trim1 = 0.0, flip = 0.0, lever = 0.0, q_flip = 0.0; bool has_p90 = false, has_q_flip = false; int32_t layer = -1; uint64_t ntok = 0; };
    std::string path, err;
    std::unordered_map<std::string, Rec> done;
    bool have_baseline = false; double base_unpert = 0.0;
    bool failed = false;
    FILE * f = nullptr;
    size_t torn_bytes_dropped = 0;

    static uint64_t fnv(const std::string & x) { uint64_t h = 1469598103934665603ull; for (unsigned char c : x) h = (h ^ c) * 1099511628211ull; return h; }
    static bool num(const std::string & t, double & v) { if (t.empty()) return false; char * e = nullptr; v = std::strtod(t.c_str(), &e); return e && *e == '\0' && std::isfinite(v); }
    static bool inum(const std::string & t, long long & v) { if (t.empty()) return false; char * e = nullptr; v = std::strtoll(t.c_str(), &e, 10); return e && *e == '\0'; }
    static std::vector<std::string> split(const std::string & l) {
        std::vector<std::string> t; size_t a = 0;
        for (;;) { const size_t b = l.find('\t', a); t.push_back(l.substr(a, b == std::string::npos ? std::string::npos : b - a)); if (b == std::string::npos) break; a = b + 1; }
        return t;
    }
    static bool sync_dir(const std::string & file) {
#if !defined(_WIN32)
        std::filesystem::path d = std::filesystem::path(file).parent_path(); if (d.empty()) d = ".";
        const int fd = ::open(d.c_str(), O_RDONLY); if (fd < 0) return false; const bool ok = (::fsync(fd) == 0); ::close(fd); return ok;
#else
        (void) file; return true;
#endif
    }
    bool write_line(const std::string & payload) {
        if (!f) { failed = true; err = "journal not open"; return false; }
        char crc[24]; std::snprintf(crc, sizeof(crc), "%016llx", (unsigned long long) fnv(payload));
        const std::string line = payload + "\t" + crc + "\n";
        if (std::fwrite(line.data(), 1, line.size(), f) != line.size() || std::fflush(f) != 0 || std::ferror(f)
#if !defined(_WIN32)
            || ::fsync(fileno(f)) != 0
#endif
        ) { failed = true; err = "write/flush/fsync of '" + path + "' failed"; return false; }
        return true;
    }
    // expect_ntok: scored positions of this session's baseline; a record with another count belongs to different evidence.
    // `candidates`: tensor name -> layer; a record outside it, with another layer, a duplicate, or an impossible value ends the reusable prefix.
    // Recovery never destroys progress on an I/O failure: an unreadable existing journal makes open() FAIL (nothing is truncated, renamed or replaced).
    bool open(const std::string & p, const std::string & key, uint64_t expect_ntok, const std::unordered_map<std::string, int32_t> & candidates) {
        namespace fsx = std::filesystem;
        path = p;
        const std::string header = "AMPPROBES2 " + key;
        std::string data; bool existed = false;
        {
            std::error_code ec0; const bool ex = fsx::exists(p, ec0);
            if (ec0) { failed = true; err = "cannot stat '" + p + "': " + ec0.message(); return false; }
            if (ex) {
                FILE * in = std::fopen(p.c_str(), "rb");
                if (!in) { failed = true; err = "cannot open the existing journal '" + p + "' for reading (it is left untouched)"; return false; }
                existed = true; char buf[65536]; size_t n;
                while ((n = std::fread(buf, 1, sizeof(buf), in)) > 0) data.append(buf, n);
                const bool rerr = std::ferror(in) != 0;
                const bool cerr = std::fclose(in) != 0;
                if (rerr || cerr) { failed = true; err = "read error on the existing journal '" + p + "' (it is left untouched)"; return false; }
            }
        }
        size_t valid_end = 0; bool match = false;
        if (existed && !data.empty()) {
            size_t pos = 0; const size_t nl = data.find('\n');
            if (nl != std::string::npos && data.compare(0, nl, header) == 0) { match = true; pos = nl + 1; valid_end = pos; }
            while (match && pos < data.size()) {
                const size_t e = data.find('\n', pos);
                if (e == std::string::npos) break;                                  // torn tail: dropped
                const std::string line = data.substr(pos, e - pos);
                const size_t lt = line.rfind('\t');
                if (lt == std::string::npos) break;
                const std::string payload = line.substr(0, lt);
                char crc[24]; std::snprintf(crc, sizeof(crc), "%016llx", (unsigned long long) fnv(payload));
                if (line.substr(lt + 1) != crc) break;                              // corrupt line: it and everything after is dropped
                const auto t = split(payload);
                long long a1 = 0, a2 = 0; double d0 = 0, d1 = 0, d2 = 0;
                if (t.size() == 3 && t[0] == "B" && num(t[1], d0) && d0 >= 0.0 && inum(t[2], a1) && (uint64_t) a1 == expect_ntok && !have_baseline) { have_baseline = true; base_unpert = d0; }
                else if ((t.size() == 8 || t.size() == 9 || t.size() == 10) && t[0] == "R" && have_baseline && num(t[2], d0) && d0 >= 0.0 && inum(t[3], a1) && inum(t[4], a2) && (uint64_t) a2 == expect_ntok &&
                         num(t[5], d1) && d1 >= 0.0 && num(t[6], d2) && d2 >= 0.0 && d2 <= 1.0 && (t[7] == "0" || t[7] == "1") && !done.count(t[1])) {
                    const auto cit = candidates.find(t[1]);
                    if (cit == candidates.end() || (long long) cit->second != a1) break;   // not a candidate of this run / another layer
                    double lever = 0.0, qf = 0.0;
                    if (t.size() >= 9 && (!num(t[8], lever) || lever < 0.0)) break;
                    if (t.size() == 10 && (!num(t[9], qf) || qf < 0.0)) break;
                    Rec r; r.delta = d0; r.layer = (int32_t) a1; r.ntok = (uint64_t) a2; r.trim1 = d1; r.flip = d2; r.has_p90 = (t[7] == "1"); r.lever = lever;
                    r.has_q_flip = (t.size() == 10); r.q_flip = qf;
                    done[t[1]] = r;
                } else break;
                pos = e + 1; valid_end = pos;
            }
        }
        std::error_code ec;
        if (existed && !data.empty() && !match) {   // a journal for other evidence: keep it for inspection, start clean
            std::string stale;   // never replace an earlier stale generation: no-replace rename (checked), retried over fresh names
            ec.clear();
            bool moved = false;
            for (int n = 0; n < 100000 && !moved; ++n) {
                stale = p + (n == 0 ? std::string(".stale") : ".stale." + std::to_string(n));
                int en = 0; bool aliased = false;
                if (amp_rename_noreplace(p, stale, &en, &aliased)) { moved = true; break; }
                if (aliased) { failed = true; err = "'" + p + "' and '" + stale + "' are now the same file (unlink failed, errno " + std::to_string(en) + "); refusing to open a new journal over them"; return false; }
                if (en != EEXIST) { ec = std::make_error_code((std::errc) en); break; }
            }
            if (!moved && !ec) ec = std::make_error_code(std::errc::file_exists);
            if (ec) { failed = true; err = "cannot move the journal of other evidence aside to '" + stale + "': " + ec.message() + " (it is left untouched)"; return false; }
            printf("[llama-amp-cal] probe journal '%s' belongs to different evidence/settings: moved to %s, starting a fresh journal\n", p.c_str(), stale.c_str());
            done.clear(); have_baseline = false;
            if (!sync_dir(p)) { failed = true; err = "directory sync failed after moving '" + p + "' aside"; return false; }
        }
        if (match) {
            torn_bytes_dropped = data.size() - valid_end;
            if (torn_bytes_dropped > 0) {   // cut the damaged tail BEFORE appending, or the next record would be glued onto it
                fsx::resize_file(p, valid_end, ec);
                if (ec) { failed = true; err = "cannot truncate the torn tail of '" + p + "': " + ec.message(); return false; }
                printf("[llama-amp-cal] probe journal: dropped %zu torn/corrupt trailing byte(s)\n", torn_bytes_dropped);
            }
            f = std::fopen(p.c_str(), "ab");
            if (!f) { failed = true; err = "cannot open '" + p + "' for append"; return false; }
        } else {
            done.clear(); have_baseline = false;
            f = std::fopen(p.c_str(), "wbx");   // exclusive: never truncate something that still exists under this name
            if (!f) { failed = true; err = "cannot create '" + p + "' exclusively (it exists or the directory is unwritable)"; return false; }
            if (std::fwrite(header.data(), 1, header.size(), f) != header.size() || std::fputc('\n', f) == EOF || std::fflush(f) != 0) { failed = true; err = "cannot write the header of '" + p + "'"; return false; }
#if !defined(_WIN32)
            if (::fsync(fileno(f)) != 0) { failed = true; err = "fsync of '" + p + "' failed"; return false; }
#endif
            if (!sync_dir(p)) { failed = true; err = "directory sync failed after creating '" + p + "'"; return false; }
        }
        return true;
    }
    // Checked close + sync before publication; false = the journal's last records may not be durable.
    bool finish() {
        if (!f) return !failed;
        bool ok = std::fflush(f) == 0 && !std::ferror(f);
#if !defined(_WIN32)
        ok = ok && ::fsync(fileno(f)) == 0;
#endif
        ok = (std::fclose(f) == 0) && ok; f = nullptr;
        if (!ok) { failed = true; err = "final flush/fsync/close of '" + path + "' failed"; }
        return ok && !failed;
    }
    bool set_baseline(double unpert, uint64_t ntok) {
        if (have_baseline) return true;
        char b[160]; std::snprintf(b, sizeof(b), "B\t%.17g\t%llu", unpert, (unsigned long long) ntok);
        if (!write_line(b)) return false;
        have_baseline = true; base_unpert = unpert; return true;
    }
    // lever: realized strength gap of a differenced probe over the reference strength (0 = not differenced or unknown)
    bool add(const std::string & name, double delta, int32_t layer, uint64_t ntok, double trim1, double flip, bool has_p90, double lever,
             bool has_q_flip = false, double q_flip = 0.0) {
        char b[640];
        if (has_q_flip) {
            std::snprintf(b, sizeof(b), "R\t%s\t%.17g\t%d\t%llu\t%.17g\t%.17g\t%d\t%.17g\t%.17g",
                          name.c_str(), delta, (int) layer, (unsigned long long) ntok, trim1, flip, has_p90 ? 1 : 0, lever, q_flip);
        } else {
            std::snprintf(b, sizeof(b), "R\t%s\t%.17g\t%d\t%llu\t%.17g\t%.17g\t%d\t%.17g",
                          name.c_str(), delta, (int) layer, (unsigned long long) ntok, trim1, flip, has_p90 ? 1 : 0, lever);
        }
        return write_line(b);
    }
    ~ProbeJournal() { if (f) std::fclose(f); }
};
} // namespace

std::vector<double> amp_expert_diag_from_packed_triu_f32(const float * tri, int64_t K, int64_t E) {
    std::vector<double> d;
    if (!tri || K <= 0 || E <= 0) return d;
    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    d.resize((size_t) E * (size_t) K);
    for (int64_t e = 0; e < E; ++e)
        for (int64_t i = 0; i < K; ++i)   // row i of the packed upper triangle starts at i*K - i*(i-1)/2 and its first element is the diagonal
            d[(size_t) e * (size_t) K + (size_t) i] = (double) tri[(size_t) e * n_tri + (size_t) i * (size_t) K - (size_t) i * (size_t) (i > 0 ? i - 1 : 0) / 2u];
    return d;
}
static std::vector<double> expert_diag_from_triu_f64(const double * tri, int64_t K, int64_t E) {
    std::vector<double> d;
    if (!tri || K <= 0 || E <= 0) return d;
    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    d.resize((size_t) E * (size_t) K);
    for (int64_t e = 0; e < E; ++e)
        for (int64_t i = 0; i < K; ++i)
            d[(size_t) e * (size_t) K + (size_t) i] = tri[(size_t) e * n_tri + (size_t) i * (size_t) K - (size_t) i * (size_t) (i > 0 ? i - 1 : 0) / 2u];
    return d;
}

AmpCalSummary amp_run_calibration(const AmpCalOptions & opts) {
    AmpCalSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    if (opts.model_path.empty() || opts.out_path.empty()) {
        sum.error_msg = "model_path and out_path are required";
        return sum;
    }
    if (opts.stream_layers) {
        return amp_run_streaming_calibration(opts);
    }
    // HESSDOWN targeted pass: load + validate the selection up front (its digest is part of the checkpoint config)
    const bool hessdown = !opts.hessdown_select_path.empty();
    HdSelection hd_sel;
    std::map<int32_t, std::vector<int32_t>> hd_by;
    if (hessdown) {
        std::string e;
        if (!opts.reuse_hess_path.empty() || opts.compact_cal || opts.cal_layer_min >= 0) {
            sum.error_msg = "--hessdown-select cannot be combined with --reuse-hess, --compact-cal or --cal-layer-range";
            return sum;
        }
        if (opts.hessdown_shard_n < 1 || opts.hessdown_shard_i < 0 || opts.hessdown_shard_i >= opts.hessdown_shard_n) {
            sum.error_msg = "--hessdown-shard expects i/n with 0 <= i < n";
            return sum;
        }
        if (opts.hessdown_buf_rows < 1 || opts.hessdown_buf_rows > 4096) {
            sum.error_msg = "--hessdown-buf-rows must be in [1, 4096]";
            return sum;
        }
        const auto clash = amp_find_path_alias({ { "--out", opts.out_path }, { "checkpoint", opts.out_path + ".ckpt" },
                                                 { "checkpoint temp", opts.out_path + ".ckpt.tmp" }, { "degraded output", opts.out_path + ".degraded" } },
                                               { { "--hessdown-select", opts.hessdown_select_path }, { "--model", opts.model_path },
                                                 { "--ple", opts.ple_path }, { "--file", opts.calib_text_path } });
        if (!clash.empty()) { sum.error_msg = clash; return sum; }
        HdSelection full;
        if (!hd_read_selection(opts.hessdown_select_path, full, &e)) { sum.error_msg = e; return sum; }
        hd_sel = hd_shard(full, opts.hessdown_shard_i, opts.hessdown_shard_n);
        if (hd_sel.entries.empty()) { sum.error_msg = "--hessdown-shard leaves no entry of the selection"; return sum; }
        if (!hd_by_layer(hd_sel, hd_by, &e)) { sum.error_msg = e; return sum; }
        printf("[llama-amp-cal] HESSDOWN: targeted pass, %zu (layer, expert) ffn_down_exps pairs in %zu layers (shard %d/%d of %zu), digest %s; "
               "all other groups and the probe are OFF\n", hd_sel.entries.size(), hd_by.size(), (int) opts.hessdown_shard_i, (int) opts.hessdown_shard_n,
               full.entries.size(), hd_selection_digest(hd_sel).c_str());
    }
    if (hessdown && opts.run_probe) {
        sum.error_msg = "--hessdown-select needs --no-probe (the targeted pass writes Hessians only)";
        return sum;
    }
    if (!hessdown && opts.run_probe && opts.probe_tokens <= 0) {
        sum.error_msg = "--probe-tokens must be positive when the probe is on (use --no-probe to publish without a probe table)";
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

    if (hessdown && hd_sel.model_hex != Sha256::to_hex(meta.model_sha256)) {
        sum.error_msg = "--hessdown-select was ranked on a different model";
        return sum;
    }

    // Output lock taken BEFORE the first checkpoint write (and held to the end): two runs on the same <out> would otherwise clobber each
    // other's <out>.ckpt / .ckpt.tmp. Released automatically on any return.
    FileLock out_lock;
    if (!out_lock.try_lock(std::filesystem::path(opts.out_path + ".lock"))) {
        sum.error_msg = "another process holds lock on '" + opts.out_path + ".lock' (a second calibration of the same output would corrupt its checkpoint)";
        return sum;
    }

    // ---- checkpoint / resume : Pass 1 state lives in <out>.ckpt; a compatible one found here is resumed ----
    const bool        reuse_hess_early = !opts.reuse_hess_path.empty();
    const std::string ckpt_path        = opts.out_path + ".ckpt";
    const auto cfg_string = [&]() {
        // Every option that changes the accumulated numbers. Probe/threads/ngl options are deliberately absent: they do not touch Pass 1 state.
        char b[640];
        std::snprintf(b, sizeof(b), "n_tokens=%lld;chunk=%d;legacy_mix=%d;deep_frac=%.17g;deep_ctx=%d;layers=%d:%d;compact=%d;max_full_k=%lld;moe_small_k=%lld;"
                      "struct_w=%.17g;all_outputs=%d;self_gen=%d:%lld;calib_file=%d;calalg=4",
                      (long long) opts.n_tokens, (int) opts.chunk_size, (int) opts.legacy_mix, opts.deep_frac, (int) opts.deep_ctx_len,
                      (int) opts.cal_layer_min, (int) opts.cal_layer_max, (int) opts.compact_cal, (long long) opts.max_full_k,
                      (long long) opts.moe_small_k_cap, std::clamp(opts.structural_token_weight, 1.0, 16.0), (int) opts.cal_all_outputs,
                      (int) opts.self_gen, (long long) (opts.self_gen ? opts.self_gen_tokens : 0), (int) !opts.calib_text_path.empty());
        std::string c(b);
        if (opts.depth_sched.enabled) {
            char db[160];
            std::snprintf(db, sizeof(db), ";depth_sched=1:%d:%d:%d",
                          (int) opts.depth_sched.min_pos, (int) opts.depth_sched.max_pos, (int) opts.depth_win);
            c += db;
        }
        if (opts.moe_pool_aligned) c += ";moe_pool_aligned=1";
        if (std::getenv("AMP_CAL_PROBE_NO_TILT") != nullptr) c += ";probe_no_tilt=1";
        if (hessdown) c += ";hessdown=" + hd_selection_digest(hd_sel) + ";hd_buf=" + std::to_string(opts.hessdown_buf_rows);   // buf size changes fp32 rounding
        return c;
    };
    // Numerical backend actually in force (Gram kernel, cuBLAS math mode, CUDA on/off, MoE placement): a different one changes the sums
    // beyond rounding for some groups (Nano's 3x3 hyper-connection mixes), so a resume must match it.
    std::function<std::string()> plan_string;   // filled in once the CUDA context decision is known
    CkptHeader ck_in;
    CkptReader ck_reader;
    bool       resuming = false;
    std::string resume_src;
    bool        ckpt_owned = false;   // this run wrote, or resumed from, <out>.ckpt: only then may it replace or remove it
    {
        namespace fsx = std::filesystem;
        std::error_code ec;
        if (opts.ckpt_enable && fsx::exists(ckpt_path + ".tmp", ec)) {   // --no-ckpt touches no checkpoint file at all
            ec.clear();
            fsx::remove(ckpt_path + ".tmp", ec);
            if (!ec) printf("[llama-amp-cal] removed '%s.tmp' (left by an interrupted checkpoint write; the last complete checkpoint is untouched)\n", ckpt_path.c_str());
        }
        if (reuse_hess_early && !opts.resume_path.empty()) {
            sum.error_msg = "--resume does not apply to --reuse-hess runs (they have no Pass 1 to continue)";
            return sum;
        }
        if (opts.ckpt_enable && !opts.ckpt_auto_resume) {
            std::error_code ecq; const bool jex = fsx::exists(opts.out_path + ".probes", ecq);
            if (ecq) { sum.error_msg = "cannot determine whether the probe journal '" + opts.out_path + ".probes' exists (" + ecq.message() + "); refusing to continue"; return sum; }
            if (jex) {
                std::error_code ec5; fsx::rename(opts.out_path + ".probes", opts.out_path + ".probes.prev", ec5);
                if (ec5) { sum.error_msg = "automatic resume is off but the existing probe journal could not be moved aside (" + ec5.message() + "); refusing so it cannot be reused or overwritten"; return sum; }
                printf("[llama-amp-cal] NOTE: automatic resume is off: existing probe journal moved to .probes.prev\n");
            }
        }
        std::string src;
        if (!reuse_hess_early) {
            if (!opts.resume_path.empty()) {
                src = opts.resume_path;
                std::error_code ec2;
                const bool have_out_ckpt = fsx::exists(ckpt_path, ec2);
                if (ec2) { sum.error_msg = "cannot determine whether '" + ckpt_path + "' exists (" + ec2.message() + "); refusing to continue so no checkpoint can be overwritten"; return sum; }
                if (have_out_ckpt && !fsx::equivalent(src, ckpt_path, ec2)) {
                    sum.error_msg = "--resume '" + src + "' conflicts with the existing '" + ckpt_path + "' (a different checkpoint of this output): move one of them aside; refusing so neither is overwritten or deleted";
                    return sum;
                }
            } else if (const bool ck_present = fsx::exists(ckpt_path, ec); ec) {
                sum.error_msg = "cannot determine whether the checkpoint '" + ckpt_path + "' exists (" + ec.message() + "); refusing to start from scratch next to a possibly valid checkpoint";
                return sum;
            } else if (ck_present) {
                if (opts.ckpt_enable && !opts.ckpt_auto_resume) {
                    std::error_code ec4;
                    fsx::rename(ckpt_path, ckpt_path + ".prev", ec4);
                    printf("[llama-amp-cal] NOTE: automatic resume is off (--no-resume): existing '%s' %s\n", ckpt_path.c_str(), ec4 ? "could not be moved aside; it will be overwritten" : "moved to .ckpt.prev, starting from scratch");
                }
                else if (opts.ckpt_enable) src = ckpt_path;
                else printf("[llama-amp-cal] NOTE: '%s' exists but --no-ckpt is set and no --resume was given: it is ignored (and not touched)\n", ckpt_path.c_str());
            }
        }
        if (!src.empty()) {
            std::string e;
            if (!ck_reader.open(src, ck_in, &e)) {
                sum.error_msg = "cannot resume from checkpoint: " + e + " (delete or move it aside to start the calibration from scratch)";
                return sum;
            }
            std::string diff;
            if (ck_in.model_sha != meta.model_sha256 || ck_in.model_size != meta.model_file_size) diff += "  - model GGUF fingerprint differs\n";
            if (ck_in.ple_sha != meta.ple_sha256 || ck_in.ple_size != meta.ple_file_size) diff += "  - external --ple fingerprint differs\n";
            if (ck_in.cfg != cfg_string()) diff += "  - options differ:\n      checkpoint: " + ck_in.cfg + "\n      this run:   " + cfg_string() + "\n";
            if (!diff.empty()) {
                sum.error_msg = "checkpoint '" + src + "' belongs to a different calibration; refusing to resume (nothing was changed):\n" + diff +
                                "  Re-run with the original model/options, or move the checkpoint aside to start from scratch.";
                return sum;
            }
            resuming = true;
            resume_src = src;
            { std::error_code ec3; ckpt_owned = opts.ckpt_enable && fsx::exists(ckpt_path, ec3) && fsx::equivalent(src, ckpt_path, ec3); }
            printf("[llama-amp-cal] RESUME: '%s' (%s): Pass 1 phase %u at %llu/%lld tokens, %llu chunks, %zu groups, %.2f GiB state; "
                   "model + options match; continuing from there\n",
                   src.c_str(), opts.resume_path.empty() ? "auto-detected" : "--resume", (unsigned) ck_in.phase, (unsigned long long) ck_in.total_toks,
                   (long long) opts.n_tokens, (unsigned long long) ck_in.chunks_done, ck_in.groups.size(),
                   (double) ck_in.payload_bytes() / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    // Build calibration recipe & text/segments (user file OR upgraded 40/25/20/15 + 10% @ 100K built-in corpus).
    AmpCalibMixRecipe recipe;
    recipe.legacy_uniform = opts.legacy_mix;
    // EXTREV-LONGCAL: with a depth schedule the deep pass may take the whole budget (same-budget A/B vs short slices).
    const bool depth_on = opts.depth_sched.enabled && !opts.legacy_mix;
    if (opts.depth_sched.enabled && opts.legacy_mix) {
        sum.error_msg = "--depth-sample needs the v2 calibration mix (not --calib-mix legacy)";
        return sum;
    }
    recipe.frac_deep_100k = opts.legacy_mix ? 0.0 : std::clamp(opts.deep_frac, 0.0, depth_on ? 1.0 : 0.50);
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
    // EXTREV-MTOKLOSS: --tmask needs a masked custom corpus; refuse combinations whose targets are undefined.
    if (opts.tmask) {
        if (opts.calib_text_path.empty()) {
            sum.error_msg = "--tmask needs -f <masked calibration text> (tools/amp-quant/tmask_build.py)";
            return sum;
        }
        if (opts.self_gen) {
            sum.error_msg = "--tmask cannot be combined with --self-gen (self-generated text has no role spans)";
            return sum;
        }
        if (!amp_tmask_text_has_markers(calib_text)) {
            sum.error_msg = std::string("--tmask is on but '") + opts.calib_text_path + "' has no " + AMP_TMASK_ON + " markers";
            return sum;
        }
        if (!probe_text.empty() && !amp_tmask_text_has_markers(probe_text)) {
            sum.error_msg = std::string("--tmask is on but --probe-file '") + opts.probe_text_path + "' has no " + AMP_TMASK_ON + " markers";
            return sum;
        }
    } else if (amp_tmask_text_has_markers(calib_text) || amp_tmask_text_has_markers(probe_text)) {
        printf("[llama-amp-cal] %s\n", amp_tmask_off_warning());
    }

    llama_backend_init();

    const bool want_deep = (!opts.legacy_mix && recipe.frac_deep_100k > 0.0 && opts.n_tokens >= 32768);
    double headroom_gib = want_deep ? 5.5 : 2.5;
    if (opts.depth_sched.enabled && !opts.legacy_mix && opts.run_probe && opts.depth_probe) {
        // Depth-sampled probing holds an F16 KV cache up to the band end; reserve it on top.
        const int64_t pctx = std::min<int64_t>(131072, opts.depth_sched.max_pos > 0 ? opts.depth_sched.max_pos
                                                                                     : std::max<int64_t>(opts.deep_ctx_len, opts.depth_sched.min_pos + 4096));
        const double kv_gib = amp_depth_kv_cache_gib(opts.model_path, pctx, 2.0);
        headroom_gib += kv_gib;
        printf("[llama-amp-cal] DEPTH-PROBE VRAM: reserving +%.2f GiB F16 KV for a %lld-token probe context\n", kv_gib, (long long) pctx);
    }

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
        if (hessdown) {   // only the selected layers' ffn_down_exps are accumulated: coverage is judged on exactly those
            std::vector<AmpRoutedExpected> keep;
            for (const auto & e : routed_expected)
                if (!e.mtp && hd_by.count(e.layer) && hd_is_down_weight(e.name)) keep.push_back(e);
            routed_expected.swap(keep);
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
    bool routed_override_used = false;
    auto routed_guard = [&](bool structural_only, const std::vector<HessAccumState> & groups, const AmpCalMetadata & m,
                            const std::map<int, GateLayerAcc> * gl, bool & fail) {
        std::string cerr;
        size_t n_mtp = 0;
        const auto stats = routed_stats(groups, m, structural_only, gl);
        if (!amp_check_routed_coverage(routed_expected, stats, opts.cal_layer_min, opts.cal_layer_max, !structural_only, &cerr, &n_mtp)) {
            if (opts.allow_incomplete_routed_cal) {
                routed_override_used = true;
                printf("[llama-amp-cal] WARNING --allow-incomplete-routed-cal: writing a calibration with INCOMPLETE routed-expert coverage (the output will carry the degraded flag):\n%s", cerr.c_str());
            } else {
                sum.error_msg = "routed-expert coverage check failed (use --allow-incomplete-routed-cal only to knowingly override):\n" + cerr;
                fail = true;
            }
        }
    };
    const std::vector<std::string> & model_split_paths = model_src.split_paths;
    const std::unordered_set<std::string> & gguf_tensor_names = model_src.tensor_names;
    const uint64_t est_model_size_bytes = std::max<uint64_t>(meta.model_file_size, model_src.total_size_bytes);

    int32_t eff_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : (opts.cpu_moe && !opts.cpu_only) ? 99
        : amp_estimate_auto_ngl(opts.model_path, est_model_size_bytes, opts.cpu_only, opts.vram_budget_gib, headroom_gib);
    if (resuming) {   // same placement as the saved run: the graph (and with it the router picks / sampled outputs) must not change under the accumulators
        if (opts.n_gpu_layers >= 0 && opts.n_gpu_layers != ck_in.ngl && ck_in.ngl >= 0) {
            sum.error_msg = "checkpoint '" + resume_src + "' was made with " + std::to_string(ck_in.ngl) + " GPU layers, this run asks for " + std::to_string(opts.n_gpu_layers) + "; refusing to resume (drop -ngl to reuse the saved placement)";
            return sum;
        }
        if (ck_in.ngl >= 0) eff_ngl = opts.cpu_only ? 0 : ck_in.ngl;
        printf("[llama-amp-cal] resume: GPU layers fixed to the checkpoint's %d (no automatic rebalance)\n", (int) eff_ngl);
    }
    sum.ngl_used = eff_ngl;

    // Microbatch policy : llama_context's own dynamic ub ladder silently steps the rows down at decode time (4096 -> 512 in the 12-18 Nano
    // run) and the callback's per-batch token weights then no longer match. A checkpointed calibration therefore runs with the internal ladder OFF
    // (the calibrator's own context ladder still picks ub at creation, and that value is verified on resume). AMP_CAL_DYNAMIC_UB=1 restores it
    // (recorded in the plan; such a checkpoint only resumes under the same setting).
    const bool dyn_ub = opts.legacy_resources || (std::getenv("AMP_CAL_DYNAMIC_UB") != nullptr && std::strcmp(std::getenv("AMP_CAL_DYNAMIC_UB"), "0") != 0);
    struct EnvRestore {   // the fixed-ub switch is scoped to this call: the previous value of the variable comes back on every return path
        std::string name, old; bool had = false, armed = false;
        void arm(const char * n) { name = n; const char * v = std::getenv(n); had = v != nullptr; if (v) old = v; armed = true; }
        ~EnvRestore() {
            if (!armed) return;
#if defined(_WIN32)
            _putenv_s(name.c_str(), had ? old.c_str() : "");
#else
            if (had) setenv(name.c_str(), old.c_str(), 1); else unsetenv(name.c_str());
#endif
        }
    } env_restore, env_restore2;
    if (opts.ckpt_enable && !dyn_ub) {
        env_restore.arm("LLAMA_DEEPCTX_LADDER");
        env_restore2.arm("LLAMA_MOE_CACHE_RELEASE_PROMPT");   // prompt-release resizing is a second way to shrink the microbatch behind our back: off for the call
#if defined(_WIN32)
        _putenv_s("LLAMA_MOE_CACHE_RELEASE_PROMPT", "0");
#else
        setenv("LLAMA_MOE_CACHE_RELEASE_PROMPT", "0", 1);
#endif
#if defined(_WIN32)
        _putenv_s("LLAMA_DEEPCTX_LADDER", "0");
#else
        setenv("LLAMA_DEEPCTX_LADDER", "0", 1);
#endif
        printf("[llama-amp-cal] microbatch policy: FIXED (llama_context dynamic ub ladder off for a checkpointed run; AMP_CAL_DYNAMIC_UB=1 restores it)\n");
    }
    // Device split: explicit fractions from the free VRAM of each GPU (the rule the loader would use by default), recorded in the plan and reused on resume.
    std::string tsplit_str;
    std::vector<float> tsplit_vec((size_t) std::max(1, (int) llama_max_devices()), 0.0f);
    std::string dev_str;
    {
        size_t gi = 0; double tot = 0.0; std::vector<double> fr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto dt = ggml_backend_dev_type(dev);
            if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            size_t fb = 0, tb = 0;
            ggml_backend_dev_memory(dev, &fb, &tb);
            ggml_backend_dev_props dp{}; ggml_backend_dev_get_props(dev, &dp);
            fr.push_back((double) fb); tot += (double) fb;
            // ordered physical identity: name, description and PCI bus id (two identical cards still differ by bus id), total MiB
            dev_str += std::string(dev_str.empty() ? "" : ",") + dp.name + "/" + (dp.description ? dp.description : "?") + "/" + (dp.device_id ? dp.device_id : "?") + ":" + std::to_string((unsigned long long) (tb >> 20));
            ++gi;
        }
        if (resuming) {   // reuse the saved fractions exactly
            const size_t k = ck_in.plan.find("tsplit=");
            if (k != std::string::npos) {
                const size_t e = ck_in.plan.find(';', k);
                tsplit_str = ck_in.plan.substr(k + 7, e == std::string::npos ? std::string::npos : e - (k + 7));
            }
        } else if (gi >= 2 && tot > 0.0 && !opts.cpu_only && !opts.legacy_resources) {
            char b[32];
            for (size_t i = 0; i < fr.size(); ++i) { std::snprintf(b, sizeof(b), "%s%.4f", i ? "," : "", fr[i] / tot); tsplit_str += b; }
        }
        if (!tsplit_str.empty()) {
            size_t pos = 0, i = 0;
            while (pos <= tsplit_str.size() && i < tsplit_vec.size()) {
                const size_t c = tsplit_str.find(',', pos);
                tsplit_vec[i++] = (float) std::atof(tsplit_str.substr(pos, c == std::string::npos ? std::string::npos : c - pos).c_str());
                if (c == std::string::npos) break;
                pos = c + 1;
            }
        }
    }
    llama_model_params mparams = llama_model_default_params();
    // CPU_REPACK (interleaved packed weights, selected through "extra buffer types") has no readable canonical bytes: the sensitivity probe reads and rewrites weights,
    // so a probe-only job loads without them. A fresh calibration keeps them (CPU-layer speed) and treats any repacked tensor as an un-probeable candidate (incomplete probe).
    if (!opts.reuse_hess_path.empty()) mparams.use_extra_bufts = false;
    if (!tsplit_str.empty()) mparams.tensor_split = tsplit_vec.data();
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
    if (!opts.cpu_only && opts.reuse_hess_path.empty() && opts.n_gpu_layers < 0 && !opts.cpu_moe) {
        size_t total_gpu_vram = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto dt = ggml_backend_dev_type(dev);
            if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            size_t fb = 0, tb = 0;
            ggml_backend_dev_memory(dev, &fb, &tb);
            total_gpu_vram += tb;
        }
        if (total_gpu_vram > 0 && est_model_size_bytes > (uint64_t) total_gpu_vram) {
            printf("[llama-amp-cal] TIP: full model (%.2f GiB) exceeds visible GPU VRAM (%.2f GiB). "
                   "Re-run with --stream-layers for single-pass 100%% GPU-resident layer-by-layer calibration (zero CPU spill, zero Hessian demotions)!\n",
                   (double) est_model_size_bytes / 1073741824.0,
                   (double) total_gpu_vram / 1073741824.0);
        }
    }
    if (opts.calib_text_path.empty()) {
        fprintf(stderr, "[llama-amp-cal] WARNING: no -f/--file given: the built-in corpus is procedurally recombined from a small set of seed passages and is meant for smoke tests; pass -f <text> with real, representative data (chat-templated code, tool use, long-context documents) for release-quality calibration\n");
    }
    fflush(stdout);

    llama_model * model = amp_load_model_with_sources(model_src, mparams);
    if (!model) {
        sum.error_msg = "llama_model_load failed for '" + opts.model_path + "'" +
                        (opts.ple_path.empty() ? "" : (" + ple '" + opts.ple_path + "'"));
        return sum;
    }

    {   // Dynamic layer placement from MEASURED free VRAM after load, with per-GPU minimum headroom check so
        // multi-GPU deep-context Phase 1 never breaches the tightest GPU's KV/compute headroom.
        const int32_t nl = llama_model_n_layer(model);
        if (opts.n_gpu_layers < 0 && !resuming && !opts.legacy_resources && !opts.cpu_moe && !opts.cpu_only && eff_ngl < nl && !std::getenv("AMP_CAL_NO_REBALANCE")) {
            const double rebal_headroom_gib = headroom_gib + (want_deep ? 1.0 : 0.5);
            const double headroom_b = rebal_headroom_gib * 1073741824.0;
            double usable = 0.0;
            double min_gpu_above = std::numeric_limits<double>::infinity();
            size_t n_gpu_dev = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                const auto dt = ggml_backend_dev_type(dev);
                if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
                size_t fb = 0, tb = 0;
                ggml_backend_dev_memory(dev, &fb, &tb);
                ++n_gpu_dev;
                double f = (double) fb;
                if (opts.vram_budget_gib > 0.0) f = std::min(f, opts.vram_budget_gib * 1073741824.0 - ((double) tb - (double) fb));
                const double above = (f > headroom_b) ? (f - headroom_b) : 0.0;
                usable += above;
                if (above < min_gpu_above) min_gpu_above = above;
            }
            if (n_gpu_dev > 1 && std::isfinite(min_gpu_above)) {
                usable = std::min(usable, min_gpu_above * (double) n_gpu_dev);
            }
            const double per_layer = (double) est_model_size_bytes / (double) std::max<int32_t>(1, nl);
            const int32_t extra = (int32_t) std::floor(0.80 * usable / std::max(1.0, per_layer));
            printf("[llama-amp-cal] placement: %d/%d layers on GPU after load; measured free VRAM above %.1f GiB headroom: %.2f GiB over %zu GPU(s) (~%.2f GiB per layer) -> room for %d more layer(s)\n",
                   (int) std::min(eff_ngl, nl), (int) nl, rebal_headroom_gib, usable / 1073741824.0, n_gpu_dev, per_layer / 1073741824.0, (int) std::max(0, extra));
            if (extra >= 1) {
                const int32_t new_ngl = std::min<int32_t>(nl, eff_ngl + extra);
                llama_model_free(model);
                mparams.n_gpu_layers = new_ngl;
                model = amp_load_model_with_sources(model_src, mparams);
                if (!model) {
                    printf("[llama-amp-cal] placement: reload with %d GPU layers failed; going back to %d\n", (int) new_ngl, (int) eff_ngl);
                    mparams.n_gpu_layers = eff_ngl;
                    model = amp_load_model_with_sources(model_src, mparams);
                    if (!model) { sum.error_msg = "llama_model_load failed for '" + opts.model_path + "' (placement fallback)"; return sum; }
                } else {
                    printf("[llama-amp-cal] placement: reloaded with %d/%d layers on GPU (was %d)\n", (int) new_ngl, (int) nl, (int) std::min(eff_ngl, nl));
                    eff_ngl = new_ngl;
                    sum.ngl_used = new_ngl;
                }
            }
        }
        if (eff_ngl < nl && !opts.cpu_only) {
            const AmpCpuInfo ci = amp_cpu_info();
            const double idle_phys = (ci.loadavg1 >= 0.0) ? (double) ci.physical_system - ci.loadavg1 : 0.0;
            if (ci.physical_in_mask < ci.physical_system && idle_phys >= (double) ci.physical_in_mask + 2.0) {
                printf("[llama-amp-cal] WARNING *** %d of %d layers run on the CPU but this process may use only %d physical core(s) (%d logical in the CPU affinity mask) "
                       "while ~%.0f of the machine's %d physical cores are idle (load avg %.1f). The CPU layers will be the bottleneck and the GPUs will idle: "
                       "start the job with a wider core set (a 2-card job needs both cards' cores). ***\n",
                       (int) (nl - std::min(eff_ngl, nl)), (int) nl, ci.physical_in_mask, ci.logical_in_mask, idle_phys, ci.physical_system, ci.loadavg1);
                fflush(stdout);
            }
        }
    }

    char arch_buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        meta.arch = arch_buf;
    } else {
        meta.arch = "unknown";
    }
    meta.n_layers = (uint32_t) std::max<int32_t>(0, llama_model_n_layer(model));
    if (resuming && ck_in.arch != meta.arch) {
        llama_model_free(model);
        sum.error_msg = "checkpoint '" + resume_src + "' was made for architecture '" + ck_in.arch + "', this model is '" + meta.arch + "'; refusing to resume";
        return sum;
    }
    // Most llama.cpp graphs crop the last layer's FFN to the output rows (inp_out_ids), so with strided outputs the last MoE layer sees
    // only a fraction of the calibration tokens (routing counts, gate mass, Hessians) and the routed-coverage check below aborts the run.
    // Any model with routed experts gets an output row for every token; any other with --cal-all-outputs.
    const bool has_routed = amp_model_has_routed_experts(model);
    bool cal_all_out = opts.cal_all_outputs || has_routed;
    // On resume, adopt the saved cal_all_out value (unless the user explicitly forced --cal-all-outputs)
    // so auto-probed cal_all_out=0 runs resume cleanly instead of tripping the plan mismatch guard.
    if (resuming && has_routed && !opts.cal_all_outputs) {
        if (ck_in.plan.find(";cal_all_out=0") != std::string::npos) {
            cal_all_out = false;
        } else if (ck_in.plan.find(";cal_all_out=1") != std::string::npos) {
            cal_all_out = true;
        }
    }
    if (cal_all_out && !opts.cal_all_outputs) {
        printf("[llama-amp-cal] routed experts detected: will probe MoE layers in Pass 0 to avoid unnecessary lm_head compute on all tokens\n");
    } else if (cal_all_out) {
        printf("[llama-amp-cal] output rows requested for EVERY calibration token (--cal-all-outputs)\n");
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_threads_eff = (opts.n_threads > 0) ? opts.n_threads : (opts.legacy_resources ? std::max(1, (int) std::thread::hardware_concurrency() / 2) : amp_default_threads("llama-amp-cal"));
    if (opts.n_threads > 0) printf("[llama-amp-cal] threads: %d (explicit -t)\n", n_threads_eff);

    // Optional Pass 0A: Built-in --self-gen on-policy token generation directly from target model!
    std::vector<std::vector<llama_token>> self_gen_seqs;
    if (opts.self_gen && opts.self_gen_tokens > 0) {
        (void) run_self_gen_on_model(
            model, vocab, opts.self_gen_tokens, n_threads_eff,
            opts.self_gen_out_path, opts.self_gen_allow_reuse, opts.verbose, opts.progress_cb,
            self_gen_seqs, sum.self_gen_tokens_generated);
    }

    // Tokenize calibration documents into short/medium sequences + deep continuous sequences + disjoint probe pool.
    const bool mixed_probe = opts.run_probe && !opts.tmask && !(depth_on && opts.depth_probe) &&
        opts.probe_long_frac > 0.0 && opts.probe_long_ctx > opts.probe_chunk;
    std::vector<std::vector<llama_token>> short_docs;
    std::vector<std::vector<llama_token>> deep_docs;
    std::vector<std::vector<uint8_t>>     deep_docs_tgt; // EXTREV-LONGCAL x MTOKLOSS: token flags of deep_docs (depth + tmask only)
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
    std::vector<uint8_t> tokens_tgt; // EXTREV-MTOKLOSS: token-level model-written flags for `tokens` (only when opts.tmask)
    if (!opts.calib_text_path.empty()) {
        std::vector<std::vector<llama_token>> split_toks;
        std::vector<std::vector<uint8_t>>     split_tgt; // tmask only
        std::vector<llama_token> file_flat_toks;
        if (opts.tmask) {
            AmpTmaskCorpus tc;
            std::string terr;
            if (!amp_tmask_tokenize_corpus_vocab(vocab, calib_text, tc, &terr)) {
                llama_model_free(model);
                sum.error_msg = terr;
                return sum;
            }
            const AmpTmaskStats ts = amp_tmask_stats(tc);
            printf("[llama-amp-cal] TMASK ENGAGED: %llu session(s), %llu tokens, %llu model-written (%.1f%%), %llu span(s); "
                   "probe scores model-written positions only, Pass-1 Hessians use all tokens\n",
                   (unsigned long long) ts.n_docs, (unsigned long long) ts.n_tokens, (unsigned long long) ts.n_target,
                   100.0 * ts.target_frac, (unsigned long long) ts.n_spans);
            fflush(stdout);
            split_toks = std::move(tc.docs);
            if (depth_on) split_tgt = std::move(tc.docs_tgt);
            file_flat_toks = std::move(tc.flat);
            tokens_tgt = std::move(tc.flat_tgt);
        } else {
            const std::vector<AmpCalibDocSplit> doc_splits = amp_split_calib_text_docs_with_delims(calib_text, /*split_paragraphs=*/true);
            amp_tokenize_calib_docs_preserving_controls(vocab, doc_splits, split_toks, file_flat_toks);
        }
        tokens.insert(tokens.end(), file_flat_toks.begin(), file_flat_toks.end());

        // EXTREV-LONGCAL: with a depth schedule only docs that reach the band (+1 window) are deep docs.
        const int32_t deep_doc_thresh = depth_on
            ? (int32_t) std::min<int64_t>(INT32_MAX, (int64_t) opts.depth_sched.min_pos + (int64_t) std::max<int32_t>(1, opts.depth_win))
            : std::min<int32_t>(std::max<int32_t>(4096, opts.deep_ctx_len / 6), 16384);
        for (size_t si = 0; si < split_toks.size(); ++si) {
            auto & ft = split_toks[si];
            if (want_deep && (int32_t) ft.size() >= deep_doc_thresh) {
                if (si < split_tgt.size()) deep_docs_tgt.push_back(std::move(split_tgt[si]));
                deep_docs.push_back(std::move(ft));
            } else {
                short_docs.push_back(std::move(ft));
            }
        }
        // If custom file had only shorter documents, compose coherent deep-context sequences without wrapping/repeating.
        // (Not with a depth schedule: packed unrelated docs are not a coherent deep session.)
        if (want_deep && !depth_on && deep_docs.empty() && !short_docs.empty() && tokens.size() >= 32768u) {
            fprintf(stderr, "[llama-amp-cal] WARNING: custom calibration file contains no documents >= %d tokens; falling back to stitched short chunks (pools_share_source=1). Include real long documents for full long-context calibration.\n", deep_doc_thresh);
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
        // Default balanced 80/20 calibration mix: when using an external raw-text corpus on a chat-templated model,
        // interleave ~20% generic model-native chat/tool-calling turns rendered via the model's OWN chat_template
        // (zero benchmark prompts; AMP_CAL_NO_CHAT_MIX=1 disables, AMP_CAL_FORCE_CHAT_MIX=1 forces even if --file
        // already contains chat markers).
        const char * no_chat_env    = std::getenv("AMP_CAL_NO_CHAT_MIX");
        const char * force_chat_env = std::getenv("AMP_CAL_FORCE_CHAT_MIX");
        const bool no_chat_flag     = (no_chat_env && std::strcmp(no_chat_env, "1") == 0);
        const bool force_chat_flag  = (force_chat_env && std::strcmp(force_chat_env, "1") == 0);
        const std::string chat_marker_str = (!no_chat_flag && !force_chat_flag)
            ? amp_detect_chat_template_text(calib_text, chat_tmpl)
            : std::string();
        if (!chat_marker_str.empty()) {
            printf("[llama-amp-cal] Chat-template markers detected in --file ('%s'); skipping built-in synthetic chat-mix (set AMP_CAL_FORCE_CHAT_MIX=1 to override)\n",
                   chat_marker_str.c_str());
            fflush(stdout);
        }
        const bool want_builtin_chat = !opts.tmask && !opts.legacy_mix && opts.n_tokens >= 16384 &&
                                       chat_tmpl && chat_tmpl[0] &&
                                       !no_chat_flag && (force_chat_flag || chat_marker_str.empty());
        if (want_builtin_chat && !short_docs.empty()) {
            const bool is_moe_chat = amp_model_has_routed_experts(model);
            const int64_t chat_tok_cap = is_moe_chat ? 524288 : 262144; // 20% share: up to 262,144 dense / 524,288 MoE
            const int64_t chat_tok_budget = std::min<int64_t>(std::max<int64_t>(4096, opts.n_tokens / 5), chat_tok_cap);
            AmpCalibMixRecipe chat_rec;
            chat_rec.frac_deep_100k = 0.0;
            const auto chat_segs = build_calibration_segments((size_t) chat_tok_budget * 5u, chat_rec);
            std::vector<std::vector<llama_token>> native_chat_docs;
            int64_t chat_toks_added = 0;
            for (const auto & seg : chat_segs) {
                if (chat_toks_added >= chat_tok_budget) break;
                bool used_tmpl = false;
                auto ct = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, &used_tmpl);
                if (used_tmpl && ct.size() >= 64u) {
                    chat_toks_added += (int64_t) ct.size();
                    // P1-2: keep synthetic chat docs out of the raw `tokens` tail so Pass-2 probes score user held-out text
                    native_chat_docs.push_back(std::move(ct));
                }
            }
            if (!native_chat_docs.empty()) {
                std::vector<std::vector<llama_token>> interleaved;
                interleaved.reserve(short_docs.size() + native_chat_docs.size());
                size_t ci = 0;
                for (size_t si = 0; si < short_docs.size(); ++si) {
                    interleaved.push_back(std::move(short_docs[si]));
                    if ((si % 4u) == 3u && ci < native_chat_docs.size()) {
                        interleaved.push_back(std::move(native_chat_docs[ci++]));
                    }
                }
                while (ci < native_chat_docs.size()) {
                    interleaved.push_back(std::move(native_chat_docs[ci++]));
                }
                short_docs = std::move(interleaved);
                printf("[llama-amp-cal] Built-in native-chat mix: +%zu templated docs (+%lld tokens, target ~20%% chat/reasoning, cap %lld [%s]; kept off Pass-2 probe tail; AMP_CAL_NO_CHAT_MIX=1 disables)\n",
                       ci, (long long) chat_toks_added, (long long) chat_tok_cap, is_moe_chat ? "moe" : "dense");
                fflush(stdout);
            }
        }
        if ((int64_t) tokens.size() < 64) {
            llama_model_free(model);
            sum.error_msg = "calibration text tokenized to too few tokens (" + std::to_string(tokens.size()) + ")";
            return sum;
        }
        printf("[llama-amp-cal] Custom corpus split into %zu short + %zu deep doc(s), %zu tokens (parse_special=true, controls preserved)\n",
               short_docs.size(), deep_docs.size(), tokens.size());
        fflush(stdout);
        // Fail fast: check BOTH total corpus tokens AND per-pool (short vs deep) capacity against targets.
        // Checking total tokens alone missed corpora with enough deep docs but too few short tokens, causing
        // hours of repeated Pass-1A tokens and checkpoint writes before failing at the end-of-run check.
        if (!opts.legacy_mix && opts.reuse_hess_path.empty()) {
            const int64_t est_deep_target = (want_deep && !deep_docs.empty())
                ? (int64_t) std::llround((double) opts.n_tokens * recipe.frac_deep_100k)
                : 0LL;
            const int64_t est_short_target = std::max<int64_t>(0, opts.n_tokens - est_deep_target);
            int64_t short_toks = 0;
            for (const auto & sd : short_docs) short_toks += (int64_t) sd.size();
            int64_t deep_toks_avail = 0;
            for (const auto & dd : deep_docs) deep_toks_avail += (int64_t) dd.size();
            std::string why;
            if ((int64_t) tokens.size() < opts.n_tokens) {
                why = "requested --tokens " + std::to_string((long long) opts.n_tokens) +
                      " but the calibration corpus holds only " + std::to_string(tokens.size()) +
                      " tokens in this model's tokenizer: the run would contain repeats of the same text";
            } else if (!pools_share_source && est_short_target > 0 && short_toks < est_short_target) {
                why = "Pass-1A short/medium pool has only " + std::to_string((long long) short_toks) +
                      " tokens across " + std::to_string(short_docs.size()) +
                      " doc(s) for target " + std::to_string((long long) est_short_target) +
                      " tokens (total corpus=" + std::to_string(tokens.size()) +
                      ", deep_docs=" + std::to_string(deep_docs.size()) +
                      " / " + std::to_string((long long) deep_toks_avail) +
                      " toks): Pass-1A would repeat short docs before failing at end-of-run";
            } else if (!pools_share_source && est_deep_target > 0 && deep_toks_avail < est_deep_target) {
                why = "Pass-1B deep pool has only " + std::to_string((long long) deep_toks_avail) +
                      " tokens across " + std::to_string(deep_docs.size()) +
                      " doc(s) for target " + std::to_string((long long) est_deep_target) +
                      " tokens: Pass-1B would repeat deep docs";
            }
            if (!why.empty()) {
                if (opts.allow_degraded_cal) {
                    printf("[llama-amp-cal] WARNING --allow-degraded-cal: %s\n", why.c_str());
                } else {
                    llama_model_free(model);
                    sum.error_msg = why + " (lower --tokens, fix document delimiters, or pass --allow-degraded-cal)";
                    return sum;
                }
            }
        }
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
    std::vector<std::vector<llama_token>> probe_file_docs;
    std::vector<std::vector<uint8_t>>     probe_file_docs_tgt; // their token flags (deep probe + tmask only)
    std::vector<uint8_t> probe_file_tgt; // EXTREV-MTOKLOSS (only when opts.tmask)
    if (opts.run_probe && !opts.probe_text_path.empty() && opts.tmask) {
        AmpTmaskCorpus pc;
        std::string terr;
        if (!amp_tmask_tokenize_corpus_vocab(vocab, probe_text, pc, &terr)) {
            llama_model_free(model);
            sum.error_msg = "--probe-file: " + terr;
            return sum;
        }
        if (depth_on && opts.depth_probe) {
            // EXTREV-LONGCAL x MTOKLOSS: deep probe docs keep their per-token target flags.
            probe_file_docs     = pc.docs;
            probe_file_docs_tgt = pc.docs_tgt;
        }
        probe_file_tokens = std::move(pc.flat);
        probe_file_tgt = std::move(pc.flat_tgt);
        probe_text.clear();
        probe_text.shrink_to_fit();
    } else if (opts.run_probe && !opts.probe_text_path.empty()) {
        if ((depth_on && opts.depth_probe) || mixed_probe) {
            std::vector<llama_token> pflat_unused;
            amp_tokenize_calib_docs_preserving_controls(
                vocab, amp_split_calib_text_docs_with_delims(probe_text, /*split_paragraphs=*/true), probe_file_docs, pflat_unused);
        }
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
    if (opts.tmask) {
        amp_tmask_repeat_to(tokens, tokens_tgt, (size_t) std::max<int64_t>(0, min_needed));
    } else if ((int64_t) tokens.size() < min_needed) {
        const std::vector<llama_token> base_toks = tokens;
        const size_t base_n = base_toks.size();
        tokens.reserve((size_t) min_needed);
        while ((int64_t) tokens.size() < min_needed) {
            const size_t copy_n = std::min(base_n, (size_t) min_needed - tokens.size());
            tokens.insert(tokens.end(), base_toks.begin(), base_toks.begin() + (ptrdiff_t) copy_n);
        }
    }

    std::array<uint8_t, 32> corpus_sha{};
    {   // Pass 1 reads only short_docs / deep_docs: the same bytes in the same order give the same batches, so a checkpoint can be continued
        Sha256 sh;
        sh.update_str("amp-cal-corpus-v1");
        const auto feed = [&](const std::vector<std::vector<llama_token>> & docs) {
            const uint64_t nd = docs.size();
            sh.update_pod(nd);
            for (const auto & d : docs) {
                const uint64_t n = d.size();
                sh.update_pod(n);
                if (n) sh.update(d.data(), (size_t) n * sizeof(llama_token));
            }
        };
        feed(short_docs);
        feed(deep_docs);
        corpus_sha = sh.finish();
    }
    if (resuming && ck_in.corpus_sha != corpus_sha) {
        llama_model_free(model);
        sum.error_msg = "checkpoint '" + resume_src + "' was made from a different calibration corpus (token streams differ: another -f file, tokenizer, "
                        "--self-gen output without a cached --self-gen-out, or built-in corpus version); refusing to resume. Move it aside to start from scratch.";
        return sum;
    }

    CalCallbackContext cb_ctx;
    cb_ctx.n_threads = n_threads_eff;
    bool evidence_degraded_override = false;
    std::string degraded_fail_msg;   // set when the evidence is degraded and --allow-degraded-cal is off: the file is then written as <out>.degraded and the run fails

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
    plan_string = [&]() {
        const char * sy = std::getenv("AMP_CAL_SYRK");
        const bool pedantic_mm = amp_cal_pedantic_math_env();
        const bool host_acc_mm = amp_cal_host_acc_env();
        char b[384];
        std::snprintf(b, sizeof(b), "cuda=%d;gram=%s;cublas_math=%s;gpu_acc=%d;cpu_only=%d;cpu_moe=%d;cal_all_out=%d;arch=%s;ub_policy=%s",
                      (int) cb_ctx.use_cuda, (sy && std::strcmp(sy, "syrk") == 0) ? "syrk" : "gemm",
                      pedantic_mm ? "pedantic" : "tf32",
                      (cb_ctx.use_cuda && !host_acc_mm) ? 1 : 0,
                      (int) opts.cpu_only, (int) opts.cpu_moe, (int) cal_all_out, meta.arch.c_str(), dyn_ub ? "dynamic" : "fixed");
        std::string r(b);
        // execution switches that change Nano's graph (indexer cache type, expert cache / onegraph paths) and the real device layout
        for (const char * ev : { "LLAMA_NC_IDX_TYPE", "LLAMA_MOE_ONEGRAPH", "LLAMA_MOE_CACHE_MODE", "LLAMA_UBDEFAULT", "LLAMA_DEEPCTX_LADDER",
                                 "LLAMA_M5_GDP_FUSED", "LLAMA_M5_SMQA", "LLAMA_M5_MOE_FUSED", "LLAMA_M5_RES_FUSED", "LLAMA_MOE_CACHE_RELEASE_PROMPT",
                                 "LLAMA_M5_GDN_PLAIN", "LLAMA_SJKVARN_Q8_STAGING", "LLAMA_SJ_KVARN_SEAL_ITERS", "LLAMA_SJKVARN_NOSEAL", "GGML_SJKVARN_FUSED_ROT",
                                 "LLAMA_MOE_F16_ACT_GUARD", "GGML_CUDA_GDN_TC", "GGML_CUDA_GDN_TC_PRECISION", "GGML_CUDA_GDN_MMA", "GGML_CUDA_M5_RES_FMA",
                                 "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "GGML_CUDA_FA_SPARSE_MIN_KV",
                                 "GGML_CUDA_FA_SPARSE_G16", "GGML_CUDA_FA_SPARSE_G16_MINQ", "LLAMA_MOE_SMALL_REDUCE", "GGML_CUDA_WSTABLE" }) {
            const char * v = std::getenv(ev);
            r += std::string(";") + ev + "=" + (v ? v : "-");
        }
        {   // where every layer really lives after the load (device index in the loader's order, "cpu" = host)
            std::string lp; const int32_t nl2 = model ? llama_model_n_layer(model) : 0;
            std::vector<ggml_backend_dev_t> devs;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) devs.push_back(ggml_backend_dev_get(i));
            int run = 0; std::string cur;
            const auto flush_run = [&]() { if (run > 0) { lp += (lp.empty() ? "" : ",") + cur + "x" + std::to_string(run); } run = 0; };
            for (int32_t il = 0; il < nl2; ++il) {
                ggml_backend_dev_t d = llama_model_dev_layer(model, il);
                std::string nm = "cpu";
                for (size_t i = 0; d && i < devs.size(); ++i) if (devs[i] == d) { nm = "d" + std::to_string(i); break; }
                if (run > 0 && nm == cur) ++run; else { flush_run(); cur = nm; run = 1; }
            }
            flush_run();
            r += ";layers=" + lp;
        }
        r += std::string(";extra_bufts=") + (mparams.use_extra_bufts ? "1" : "0") + ";recipe=6;threads=" + std::to_string((int) n_threads_eff);   // numerical recipe version: bump whenever the meaning of a saved accumulator changes
        {   // pin the executable: size + SHA-256 of its first and last MiB (a rebuilt binary differs); waived for the comparison by AMP_CAL_ALLOW_EXE_CHANGE=1
            std::string ex = "waived";
            const char * waive = std::getenv("AMP_CAL_ALLOW_EXE_CHANGE");
            if (!(waive && std::strcmp(waive, "1") == 0)) {
                std::error_code ecx; const auto sl = amp::amp_self_executable_path(ecx);
                ex = "unknown";
                if (!ecx) {
                    const auto esz = (uint64_t) std::filesystem::file_size(sl, ecx);
                    if (!ecx) {
                        Sha256 eh; std::ifstream ef(sl, std::ios::binary); std::vector<char> buf((size_t) 4 << 20);
                        bool rd_ok = ef.is_open(); uint64_t got = 0;
                        while (rd_ok && got < esz) {   // the FULL executable, exact reads
                            ef.read(buf.data(), (std::streamsize) std::min<uint64_t>(buf.size(), esz - got));
                            const size_t g = (size_t) ef.gcount();
                            if (g == 0 || ef.bad()) { rd_ok = false; break; }
                            eh.update(buf.data(), g); got += g;
                        }
                        rd_ok = rd_ok && got == esz;
                        if (rd_ok) ex = std::to_string((unsigned long long) esz) + ":" + Sha256::to_hex(eh.finish()).substr(0, 32);
                    }
                }
            }
            r += ";exe=" + ex;
        }
        r += ";devs=" + dev_str + ";tsplit=" + tsplit_str;
        return r;
    };
    std::string plan_cached = plan_string();   // computed ONCE while the model is alive (it dereferences the model); every later use is this string
    const auto strip_exe = [](std::string x) { const size_t k = x.find(";exe="); if (k != std::string::npos) { const size_t e = x.find(';', k + 1); x.erase(k, e == std::string::npos ? std::string::npos : e - k); } return x; };
    const bool exe_waived = [] { const char * w = std::getenv("AMP_CAL_ALLOW_EXE_CHANGE"); return w && std::strcmp(w, "1") == 0; }();
    if (opts.ckpt_strict && !exe_waived && plan_cached.find(";exe=unknown") != std::string::npos) {
        llama_model_free(model);
        sum.error_msg = "--ckpt-strict: the executable identity could not be read; a checkpoint could not be tied to this build";
        return sum;
    }
    if (resuming && (exe_waived ? strip_exe(ck_in.plan) != strip_exe(plan_cached) : ck_in.plan != plan_cached)) {
        const std::string msg_plan = plan_cached;
        llama_model_free(model);
        sum.error_msg = "checkpoint '" + resume_src + "' was made with another numerical backend; refusing to resume:\n      checkpoint: " + ck_in.plan + "\n      this run:   " + msg_plan +
                        "\n  (CUDA availability, AMP_CAL_SYRK / AMP_CAL_CUBLAS_MATH, --cpu-moe and --cpu-only must match the saved run)";
        return sum;
    }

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
    std::map<uint32_t, std::vector<double>> expert_diag_probe;   // per-expert [E*K] diagonals of MOE_PER_EXPERT_FULL groups (they have no diag_f64 of their own): the probe's column tilt
    bool reuse_src_degraded = false;   // the --reuse-hess source carries the degraded flag: the result inherits it
    uint64_t total_toks = 0;

    if (reuse_hess) {
        std::string rerr;
        if (!reuse_reader.open(opts.reuse_hess_path, &rerr)) {
            llama_model_free(model);
            sum.error_msg = "failed opening --reuse-hess '" + opts.reuse_hess_path + "': " + rerr;
            return sum;
        }
        if (reuse_reader.has_subset_groups()) {
            llama_model_free(model);
            sum.error_msg = "--reuse-hess cannot use a HESSDOWN overlay as a main calibration";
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
        reuse_src_degraded = reuse_reader.meta().degraded || opts.source_degraded;   // --source-degraded: a legacy source file whose header predates the flag but is known degraded
        if (reuse_src_degraded && !opts.allow_degraded_cal) {
            llama_model_free(model);
            sum.error_msg = "--reuse-hess source '" + opts.reuse_hess_path + "' is flagged degraded (it was written by a run whose end-of-run checks failed); pass --allow-degraded-cal to build on it knowingly (the result stays flagged)";
            return sum;
        }
        meta.topology     = reuse_reader.meta().topology;
        meta.n_tokens_cal = reuse_reader.meta().n_tokens_cal;
        meta.n_chunks     = reuse_reader.meta().n_chunks;
        meta.n_layers     = reuse_reader.meta().n_layers;
        total_toks        = meta.n_tokens_cal;
        uint32_t max_gid = 0;
        for (auto & tr : meta.topology.tensors) {
            if (tr.ne[0] > 1 && tr.ne[1] > 1 && amp_is_small_tensor(tr.ne[0], tr.ne[1], tr.ne[2]) && amp_is_attention_projection(tr.name)) {
                tr.role_flags &= ~AMP_ROLE_STRUCTURAL;
            }
            if (tr.hess_group_id != UINT32_MAX && tr.hess_group_id >= max_gid) max_gid = tr.hess_group_id + 1u;
        }
        cb_ctx.groups.resize(max_gid);
        for (const auto & te : reuse_reader.meta().hess_toc) {
            AmpHessGroupData hg;
            std::string lerr;
            if (te.group_id >= cb_ctx.groups.size() || !reuse_reader.load_hess_group(te.group_id, hg, &lerr)) {
                llama_model_free(model);
                sum.error_msg = "--reuse-hess: Hessian group " + std::to_string(te.group_id) + " ('" + te.rep_name + "') of '" + opts.reuse_hess_path + "' could not be loaded (" + lerr + "); refusing to probe without it";
                return sum;
            }
            if (hg.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
                auto dg = amp_expert_diag_from_packed_triu_f32(hg.expert_triu_f32.data(), hg.K, hg.n_experts);
                bool fin = !dg.empty(); for (double v : dg) if (!std::isfinite(v) || v < 0.0) { fin = false; break; }
                if (!fin) { llama_model_free(model); sum.error_msg = "--reuse-hess: group " + std::to_string(te.group_id) + " ('" + te.rep_name + "') has an unusable per-expert Hessian (no finite non-negative diagonals)"; return sum; }
                expert_diag_probe[te.group_id] = std::move(dg);
            }
            {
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
        for (const auto & tr : meta.topology.tensors) {   // every group the topology needs must be present in the source
            if (tr.hess_group_id == UINT32_MAX) continue;
            if (tr.hess_group_id >= cb_ctx.groups.size() || cb_ctx.groups[tr.hess_group_id].kind == AMP_HESS_NONE) {
                llama_model_free(model);
                sum.error_msg = "--reuse-hess: the topology needs Hessian group " + std::to_string(tr.hess_group_id) + " (tensor '" + tr.name + "') but '" + opts.reuse_hess_path + "' does not provide it";
                return sum;
            }
        }
        printf("[llama-amp-cal] Reusing exact Pass-1 Hessians from '%s' (%llu tokens, %zu groups); running Pass-2 probe only\n",
               opts.reuse_hess_path.c_str(), (unsigned long long) total_toks, reuse_reader.meta().hess_toc.size());
        fflush(stdout);
    }

    // ---------------------------------------------------------------------------------------------
    // Pass 0: Fast 32-token Graph Topology Discovery
    // op_offload=false + moe_cache_size=SIZE_MAX + WEIGHTS buffer + GGUF tensor allowlist!
    // ---------------------------------------------------------------------------------------------
    if (!reuse_hess) {
    {
        llama_context_params dparams = llama_context_default_params();
        dparams.n_ctx             = 64;
        dparams.n_batch           = 64;
        dparams.n_ubatch          = 64;
        dparams.n_threads         = cb_ctx.n_threads;
        dparams.n_threads_batch   = cb_ctx.n_threads;
        dparams.op_offload        = false;    // no scheduler temporary weight copies
        dparams.moe_cache_size    = SIZE_MAX; // disable auto MoE expert cache banks!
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

        // Task 3: Dynamically detect whether this MoE architecture actually crops the last MoE layer to inp_out_ids.
        // Architectures that do NOT crop the last MoE layer (e.g. granite-moe, lfm2moe, inkling2, deepseek4, kimi-k3,
        // nemotron-h-moe, phimoe) do not need cal_all_out=true, saving ~16x lm_head FLOPs and logits VRAM!
        if (!resuming && has_routed && !opts.cal_all_outputs && disc_n >= 8) {
            cb_ctx.probe_moe_min_ntok.clear();
            cb_ctx.phase = CalCallbackContext::PHASE_PROBE_CROP;
            llama_memory_clear(llama_get_memory(lctx_disc), true);
            disc_batch.clear();
            for (int32_t k = 0; k < disc_n; ++k) {
                const llama_token tk = apply_sink_if_needed(k, tokens[(size_t) k]);
                disc_batch.add(tk, k, 0, /*output=*/(k == 0 || k + 1 == disc_n));
            }
            if (llama_process(lctx_disc, LLAMA_PROCESS_TYPE_DECODE, disc_batch.get()) == 0 && !cb_ctx.probe_moe_min_ntok.empty()) {
                llama_synchronize(lctx_disc);
                bool all_uncropped = true;
                int worst_layer = -1;
                int64_t worst_ntok = disc_n;
                for (const auto & kv : cb_ctx.probe_moe_min_ntok) {
                    if (kv.second < disc_n) {
                        all_uncropped = false;
                        if (kv.second < worst_ntok || worst_layer < 0) {
                            worst_layer = kv.first;
                            worst_ntok  = kv.second;
                        }
                    }
                }
                if (all_uncropped) {
                    cal_all_out = false;
                    const size_t pos_cao = plan_cached.find("cal_all_out=1");
                    if (pos_cao != std::string::npos) {
                        plan_cached.replace(pos_cao, 13, "cal_all_out=0");
                    }
                    printf("[llama-amp-cal] Pass 0 crop probe: all %zu MoE layer(s) see all %d/%d tokens even with 2 outputs -> disabling cal_all_out (lm_head strided to <=256/ubatch)\n",
                           cb_ctx.probe_moe_min_ntok.size(), (int) disc_n, (int) disc_n);
                } else {
                    printf("[llama-amp-cal] Pass 0 crop probe: MoE layer blk.%d cropped to %lld/%d tokens -> keeping cal_all_out=1\n",
                           worst_layer, (long long) worst_ntok, (int) disc_n);
                }
            }
            cb_ctx.phase = CalCallbackContext::PHASE_OFF;
        }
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
        if (hessdown) {
            const int32_t gl = group_layer_idx[gid];
            auto hit = hd_by.find(gl);
            if (is_moe_group && g.n_experts > 1 && hd_is_down_weight(tr.name) && hit != hd_by.end()) {
                if (g.K <= 0 || g.K > AMPCAL_MAX_K || g.n_experts > AMPCAL_MAX_EXPS || hit->second.size() > (size_t) g.n_experts) {
                    llama_model_free(model);
                    sum.error_msg = "invalid HESSDOWN dimensions for '" + g.rep_name + "'";
                    return sum;
                }
                g.kind = AMP_HESS_MOE_SUBSET_FULL;
                g.subset_ids = hit->second;
                g.subset_buf_rows = opts.hessdown_buf_rows;
                const char * hd_fp32_env = std::getenv("AMP_HESSDOWN_FP32");
                g.subset_use_f64 = !(hd_fp32_env && std::strcmp(hd_fp32_env, "1") == 0);
                const uint64_t bytes = subset_acc_bytes(g);
                if (bytes > SIZE_MAX - total_acc_bytes) {
                    llama_model_free(model);
                    sum.error_msg = "HESSDOWN accumulator size overflow, use --hessdown-shard";
                    return sum;
                }
                total_acc_bytes += (size_t) bytes;
                cb_ctx.rep_name_to_group[g.rep_name] = gid;
            } else {
                g.kind = AMP_HESS_NONE;
            }
            continue;
        }
        if (opts.moe_pool_aligned && is_moe_group && g.n_experts > 1) {
            if (is_unaligned || g.K > opts.max_full_k) {
                // Private intermediate expert inputs (ffn_down_exps) MUST stay strictly separate (never pooled off-diagonals).
                g.kind = AMP_HESS_DIAG_ONLY;
            } else {
                // Aligned pre-FFN LayerNorm inputs (ffn_up_exps / ffn_gate_exps): layer-pooled shared covariance + per-expert diag!
                g.kind = AMP_HESS_MOE_SHARED_PLUS_DIAG;
            }
        } else if (opts.compact_cal || g.K > opts.max_full_k) {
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

    if (opts.moe_pool_aligned && !hessdown) {
        size_t n_pooled = 0, n_priv_diag = 0;
        double saved_gib = 0.0;
        for (const auto & g : cb_ctx.groups) {
            if (g.n_experts <= 1) continue;
            if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
                ++n_pooled;
                const double tri_b = (double) g.K * (double) (g.K + 1) * 0.5 * 4.0;
                saved_gib += tri_b * (double) (g.n_experts - 1) / 1073741824.0;
            } else if (g.kind == AMP_HESS_DIAG_ONLY && amp_is_unaligned_moe_name(g.rep_name)) {
                ++n_priv_diag;
            }
        }
        printf("[llama-amp-cal] MOE-POOL-ALIGNED: %zu aligned MoE group(s) use layer-pooled shared H + per-expert diag "
               "(saving ~%.2f GiB vs per-expert full H); %zu private ffn_down_exps group(s) kept strictly separate (DIAG_ONLY)\n",
               n_pooled, saved_gib, n_priv_diag);
    }

    if (hessdown) {
        std::set<int32_t> got;
        for (const auto & g : cb_ctx.groups) {
            if (g.kind != AMP_HESS_MOE_SUBSET_FULL) continue;
            got.insert(amp_parse_layer_idx(g.rep_name));
            if (!g.subset_ids.empty() && g.subset_ids.back() >= g.n_experts) {
                llama_model_free(model);
                sum.error_msg = "--hessdown-select: expert " + std::to_string(g.subset_ids.back()) + " out of range for '" + g.rep_name + "' (" + std::to_string(g.n_experts) + " experts)";
                return sum;
            }
            if (g.K != hd_sel.K) {
                llama_model_free(model);
                sum.error_msg = "--hessdown-select was ranked for K=" + std::to_string(hd_sel.K) + " but '" + g.rep_name + "' has K=" + std::to_string(g.K);
                return sum;
            }
        }
        for (const auto & kv : hd_by) {
            if (!got.count(kv.first)) {
                llama_model_free(model);
                sum.error_msg = "--hessdown-select names layer " + std::to_string(kv.first) + " but the model has no routed ffn_down_exps group there";
                return sum;
            }
        }
        printf("[llama-amp-cal] HESSDOWN: %zu ffn_down_exps groups, full fp32 Gram accumulators + row buffers %.2f GiB\n", got.size(), (double) total_acc_bytes / 1073741824.0);
    }

    if (resuming) {
        // The saved run planned its own group kinds (the RAM-budget downgrade depends on free RAM at the time): the checkpoint's kinds win.
        const auto & rg = ck_in.groups;
        std::string why;
        if (rg.size() != cb_ctx.groups.size()) {
            why = "group count " + std::to_string(rg.size()) + " vs " + std::to_string(cb_ctx.groups.size());
        } else {
            for (size_t i = 0; i < rg.size() && why.empty(); ++i) {
                auto & g = cb_ctx.groups[i];
                if (rg[i].gid != (uint32_t) i) { why = "group record " + std::to_string(i) + " carries id " + std::to_string(rg[i].gid); break; }
                if ((rg[i].kind == AMP_HESS_NONE) != (g.kind == AMP_HESS_NONE)) { why = "group " + std::to_string(i) + " is accumulated in one run only"; break; }
                if (g.kind == AMP_HESS_NONE) continue;
                if (rg[i].rep_name != g.rep_name || rg[i].K != g.K || rg[i].n_experts != g.n_experts) { why = "group " + std::to_string(i) + " ('" + g.rep_name + "') has another shape"; break; }
                if (rg[i].kind != (uint32_t) g.kind) {
                    if (rg[i].kind == AMP_HESS_MOE_SUBSET_FULL || g.kind == AMP_HESS_MOE_SUBSET_FULL) {
                        why = "group " + std::to_string(i) + " has a different HESSDOWN mode";
                        break;
                    }
                    printf("[llama-amp-cal] resume: group %zu '%s' keeps the checkpoint's accumulator kind %u (this run's RAM plan chose %u)\n", i, g.rep_name.c_str(), (unsigned) rg[i].kind, (unsigned) g.kind);
                    g.kind = (AmpHessKind) rg[i].kind;
                }
            }
        }
        if (!why.empty()) {
            llama_model_free(model);
            sum.error_msg = "checkpoint '" + resume_src + "' does not fit this model's graph (" + why + "); refusing to resume";
            return sum;
        }
        // The restored plan is what will be allocated: recount it, then the explicit --max-acc-ram and the 85%-of-available-RAM guards below
        // judge THAT size (no automatic downgrade on resume: it would change the saved numbers' meaning).
        total_acc_bytes = 0;
        for (const auto & g : cb_ctx.groups) total_acc_bytes += group_acc_bytes(g);
        printf("[llama-amp-cal] resume: restored accumulator plan needs %.2f GiB\n", (double) total_acc_bytes / 1073741824.0);
    }


    const uint64_t avail_ram = get_available_host_ram_bytes();
    uint64_t ram_budget = 8ULL << 30;
    if (opts.max_acc_ram_gib > 0.0) {
        ram_budget = (uint64_t) (opts.max_acc_ram_gib * 1024.0 * 1024.0 * 1024.0);
    } else if (avail_ram > 0) {
        // Allow up to 96 GiB (bounded to 65% of available host RAM) so 27B+ dense triangles stay full-H on high-RAM hosts.
        ram_budget = std::clamp<uint64_t>((avail_ram * 60u) / 100u, 4ULL << 30, 96ULL << 30);
        ram_budget = std::min<uint64_t>(ram_budget, (avail_ram * 65u) / 100u);
    }

    struct DemotionEntry {
        std::string rep_name;
        int64_t     K = 0;
        int64_t     n_experts = 1;
        AmpHessKind old_kind = AMP_HESS_NONE;
        AmpHessKind new_kind = AMP_HESS_NONE;
        size_t      old_bytes = 0;
        size_t      new_bytes = 0;
    };
    std::vector<DemotionEntry> demotions;
    uint32_t n_downgraded = 0;
    while (!resuming && total_acc_bytes > (size_t) ram_budget) {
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
        const AmpHessKind old_kind = g.kind;
        const size_t old_b = group_acc_bytes(g);
        g.kind = next_kind;
        const size_t new_b = group_acc_bytes(g);
        total_acc_bytes = (total_acc_bytes >= old_b) ? (total_acc_bytes - old_b + new_b) : new_b;
        demotions.push_back({ g.rep_name, g.K, g.n_experts, old_kind, next_kind, old_b, new_b });
        ++n_downgraded;
    }

    if (n_downgraded > 0) {
        auto hkind_short = [](AmpHessKind k) -> const char * {
            switch (k) {
                case AMP_HESS_DIAG_ONLY:            return "DIAG_ONLY";
                case AMP_HESS_FULL_TRIU:            return "FULL_TRIU";
                case AMP_HESS_MOE_SHARED_PLUS_DIAG: return "MOE_SHARED+DIAG";
                case AMP_HESS_MOE_PER_EXPERT_FULL:  return "MOE_PER_EXP_FULL";
                default:                            return "NONE";
            }
        };
        printf("[llama-amp-cal] RAM budget %.2f GiB: auto-downgraded %u largest-K Hessian group(s) -> %.2f GiB\n",
               (double) ram_budget / (1024.0 * 1024.0 * 1024.0),
               n_downgraded,
               (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0));
        const size_t show_n = std::min<size_t>(demotions.size(), 24u);
        for (size_t di = 0; di < show_n; ++di) {
            const auto & d = demotions[di];
            printf("  demoted %-40s K=%5lld E=%4lld  %s -> %s (%.1f -> %.1f MiB)\n",
                   d.rep_name.c_str(), (long long) d.K, (long long) d.n_experts,
                   hkind_short(d.old_kind), hkind_short(d.new_kind),
                   (double) d.old_bytes / (1024.0 * 1024.0),
                   (double) d.new_bytes / (1024.0 * 1024.0));
        }
        if (demotions.size() > show_n) {
            printf("  ... (%zu additional demoted group(s) omitted; raise --max-acc-ram to keep full Hessians)\n",
                   demotions.size() - show_n);
        }
        printf("[llama-amp-cal] TIP: full-model FP64 Hessians exceeded host RAM budget (%.2f GiB). "
               "Re-run with --stream-layers for single-pass 100%% GPU-resident calibration with zero demotions!\n",
               (double) ram_budget / (1024.0 * 1024.0 * 1024.0));
    }

    // HESSDOWN FP64->FP32 fallback if FP64 subset accumulators exceed host RAM budget (or on resume of an FP32 ckpt).
    if (hessdown && resuming) {
        size_t f64_cnt = 0, f32_cnt = 0;
        for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {
            auto & g = cb_ctx.groups[gi];
            if (g.kind != AMP_HESS_MOE_SUBSET_FULL) continue;
            const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
            const uint64_t f32_elems = (uint64_t) g.subset_ids.size() * (uint64_t) n_tri;
            if (ck_in.groups[gi].n_etriu == f32_elems) {
                g.subset_use_f64 = false;
                ++f32_cnt;
            } else if (ck_in.groups[gi].n_etriu == f32_elems * 2ull) {
                g.subset_use_f64 = true;
                ++f64_cnt;
            }
        }
        total_acc_bytes = 0;
        for (const auto & g : cb_ctx.groups) total_acc_bytes += group_acc_bytes(g);
        if (f32_cnt > 0 || f64_cnt > 0) {
            printf("[llama-amp-cal] HESSDOWN resume precision: %zu FP64 group(s), %zu FP32 group(s)\n", f64_cnt, f32_cnt);
        }
    } else if (hessdown && total_acc_bytes > (size_t) ram_budget) {
        size_t downgraded_hd = 0;
        for (auto & g : cb_ctx.groups) {
            if (g.kind != AMP_HESS_MOE_SUBSET_FULL || !g.subset_use_f64) continue;
            const size_t old_b = (size_t) subset_acc_bytes(g, true);
            const size_t new_b = (size_t) subset_acc_bytes(g, false);
            g.subset_use_f64 = false;
            total_acc_bytes = (total_acc_bytes >= old_b) ? (total_acc_bytes - old_b + new_b) : new_b;
            ++downgraded_hd;
        }
        if (downgraded_hd > 0) {
            printf("[llama-amp-cal] WARNING: HESSDOWN FP64 accumulators exceeded RAM budget (%.2f GiB); fell back to FP32 on %zu group(s) -> %.2f GiB\n",
                   (double) ram_budget / (1024.0 * 1024.0 * 1024.0), downgraded_hd, (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    } else if (hessdown) {
        size_t f64_cnt = 0;
        for (const auto & g : cb_ctx.groups) if (g.kind == AMP_HESS_MOE_SUBSET_FULL && g.subset_use_f64) ++f64_cnt;
        if (f64_cnt > 0) {
            printf("[llama-amp-cal] HESSDOWN accumulator precision: exact FP64 on %zu group(s) (%.2f GiB / budget %.2f GiB; AMP_HESSDOWN_FP32=1 reverts to FP32)\n",
                   f64_cnt, (double) total_acc_bytes / (1024.0 * 1024.0 * 1024.0), (double) ram_budget / (1024.0 * 1024.0 * 1024.0));
        }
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
        } else if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
            g.expert_counts.assign((size_t) g.n_experts, 0u);
            g.subset_slot_of.assign((size_t) g.n_experts, -1);
            for (size_t si = 0; si < g.subset_ids.size(); ++si) g.subset_slot_of[(size_t) g.subset_ids[si]] = (int32_t) si;
            if (g.subset_use_f64) {
                g.subset_triu_f64.assign(g.subset_ids.size() * n_tri, 0.0);
                g.subset_triu_f32.clear();
            } else {
                g.subset_triu_f32.assign(g.subset_ids.size() * n_tri, 0.0f);
                g.subset_triu_f64.clear();
            }
            g.subset_buf.assign(g.subset_ids.size() * (size_t) g.subset_buf_rows * (size_t) g.K, 0.0f);
            g.subset_buf_n.assign(g.subset_ids.size(), 0);
        }
    }

    // The six arrays of every group, then the router gate-mass layers: the one order ckpt_write and ckpt_read_payload both use.
    const auto ckpt_spans = [&]() {
        std::vector<CkptSpanMut> sp;
        for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {
            auto & g = cb_ctx.groups[gi];
            if (g.kind == AMP_HESS_NONE) continue;
            std::vector<double> * w  = (gi < cb_ctx.group_expert_w_sums.size())  ? &cb_ctx.group_expert_w_sums[gi]  : nullptr;
            std::vector<double> * w2 = (gi < cb_ctx.group_expert_w2_sums.size()) ? &cb_ctx.group_expert_w2_sums[gi] : nullptr;
            if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
                // HESSDOWN: the pending row buffers ride in the triu / diag slots (fp32 rows, int64 fill counts), so a checkpoint never
                // flushes them early and the fp32 summation order is the same with or without checkpoints / resume
                sp.push_back({ g.subset_buf.data(),   g.subset_buf.size()   * 4ull });
                sp.push_back({ g.subset_buf_n.data(), g.subset_buf_n.size() * 8ull });
            } else {
                sp.push_back({ g.shared_triu_f64.data(),  g.shared_triu_f64.size()  * 8ull });
                sp.push_back({ g.diag_f64.data(),         g.diag_f64.size()         * 8ull });
            }
            sp.push_back({ g.expert_counts.data(),    g.expert_counts.size()    * 8ull });
            if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
                if (g.subset_use_f64) sp.push_back({ g.subset_triu_f64.data(), g.subset_triu_f64.size() * 8ull }); // stored as 2x f32 count in CkptHeader
                else                  sp.push_back({ g.subset_triu_f32.data(), g.subset_triu_f32.size() * 4ull });
            } else {
                sp.push_back({ g.expert_triu_f64.data(), g.expert_triu_f64.size() * 8ull });
            }
            sp.push_back({ w  ? w->data()  : nullptr, w  ? w->size()  * 8ull : 0ull });
            sp.push_back({ w2 ? w2->data() : nullptr, w2 ? w2->size() * 8ull : 0ull });
        }
        for (auto & kv : cb_ctx.gate_layers) {
            sp.push_back({ kv.second.hits.data(), kv.second.hits.size() * 8ull });
            sp.push_back({ kv.second.sum.data(),  kv.second.sum.size()  * 8ull });
            sp.push_back({ kv.second.sq.data(),   kv.second.sq.size()   * 8ull });
        }
        return sp;
    };
    if (resuming) {
        std::string why;
        for (size_t gi = 0; gi < cb_ctx.groups.size() && why.empty(); ++gi) {
            const auto & g = cb_ctx.groups[gi];
            if (g.kind == AMP_HESS_NONE) continue;
            const auto & c = ck_in.groups[gi];
            const size_t nw  = (gi < cb_ctx.group_expert_w_sums.size())  ? cb_ctx.group_expert_w_sums[gi].size()  : 0u;
            const size_t nw2 = (gi < cb_ctx.group_expert_w2_sums.size()) ? cb_ctx.group_expert_w2_sums[gi].size() : 0u;
            const bool k5 = g.kind == AMP_HESS_MOE_SUBSET_FULL;
            const uint64_t exp_etriu = k5 ? (g.subset_use_f64 ? g.subset_triu_f64.size() * 2ull : g.subset_triu_f32.size()) : g.expert_triu_f64.size();
            if (c.n_triu != (k5 ? g.subset_buf.size() : g.shared_triu_f64.size()) || c.n_diag != (k5 ? g.subset_buf_n.size() : g.diag_f64.size()) || c.n_counts != g.expert_counts.size() ||
                c.n_etriu != exp_etriu || c.n_w != nw || c.n_w2 != nw2) why = "group " + std::to_string(gi) + " ('" + g.rep_name + "') array sizes differ";
        }
        if (why.empty()) {
            // gate layers are created empty here and sized from the checkpoint; the payload loader then fills them
            for (const auto & gt : ck_in.gates) {
                GateLayerAcc & ga = cb_ctx.gate_layers[gt.layer];
                ga.n_expert = gt.n_expert; ga.events = gt.events;
                ga.hits.assign((size_t) gt.n_expert, 0u); ga.sum.assign((size_t) gt.n_expert, 0.0); ga.sq.assign((size_t) gt.n_expert, 0.0);
            }
            const auto t_ld = std::chrono::steady_clock::now();
            std::string e;
            const bool loaded = ck_reader.read_payload(ck_in, ckpt_spans(), &e);
            ck_reader.close();   // release the old inode NOW: a handle held to the end would pin generation A on disk and turn the 2P peak into 3P
            if (!loaded) why = e;
            for (const auto & g : cb_ctx.groups) {   // HESSDOWN: restored fill counts must address the restored buffers
                if (!loaded || g.kind != AMP_HESS_MOE_SUBSET_FULL) continue;
                for (size_t s = 0; s < g.subset_ids.size(); ++s) {
                    const uint64_t pending = g.expert_counts[(size_t) g.subset_ids[s]] % (uint64_t) g.subset_buf_rows;
                    if (g.subset_buf_n[s] != (int64_t) pending) {
                        why = "HESSDOWN row-buffer count disagrees with routing hits in '" + g.rep_name + "'";
                        break;
                    }
                }
            }
            if (loaded && why.empty()) printf("[llama-amp-cal] resume: loaded %.2f GiB of accumulator state in %.1f s\n", (double) ck_in.payload_bytes() / (1024.0 * 1024.0 * 1024.0),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld).count());
        }
        if (!why.empty()) {
            llama_model_free(model);
            sum.error_msg = "cannot resume from '" + resume_src + "': " + why + " (the checkpoint file was not modified)";
            return sum;
        }
        for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) if (cb_ctx.groups[gi].kind != AMP_HESS_NONE) cb_ctx.groups[gi].shared_ntok = ck_in.groups[gi].shared_ntok;
        cb_ctx.unmatched_weight_ops = ck_in.unmatched_weight_ops;
        cb_ctx.gate_unmatched       = ck_in.gate_unmatched;
        cb_ctx.gate_nonfinite       = ck_in.gate_nonfinite;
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
    if (opts.ckpt_enable && !reuse_hess) {   // preflight: does the disk hold the PEAK (old generation + temp replacement), not just one checkpoint?
        uint64_t P = 0;
        for (const auto & m : ckpt_spans()) P += m.bytes;
        std::error_code ecx;
        const bool have_old = std::filesystem::exists(ckpt_path, ecx);
        const bool terminal_resume = resuming && ck_in.phase == 3;   // nothing more will be written but the final output (and maybe one terminal replacement skipped by dedup)
        const uint64_t peak = terminal_resume ? (P / 2u + std::max<uint64_t>((uint64_t) 1 << 30, P / 50u)) : ((have_old ? P : 2ull * P) + std::max<uint64_t>((uint64_t) 1 << 30, P / 50u));
        const uint64_t fb = ckpt_free_bytes(ckpt_path);
        printf("[llama-amp-cal] checkpoint budget: one checkpoint = %.2f GiB; peak on disk next to '%s' = %.2f GiB (%.2f GiB free)\n",
               (double) P / 1073741824.0, ckpt_path.c_str(), (double) peak / 1073741824.0, (double) fb / 1073741824.0);
        if (fb == 0 && opts.ckpt_strict) {
            llama_model_free(model);
            sum.error_msg = "--ckpt-strict: the free disk space next to '" + ckpt_path + "' could not be determined (or is zero); refusing to start";
            return sum;
        }
        if (fb != 0 && fb < peak) {
            printf("[llama-amp-cal] WARNING *** NOT ENOUGH FREE DISK for the checkpoint peak: need %.2f GiB, have %.2f GiB. Checkpoints will fail and the run would be UNPROTECTED. Free space now%s ***\n",
                   (double) peak / 1073741824.0, (double) fb / 1073741824.0, opts.ckpt_strict ? "." : " (or add --ckpt-strict to refuse to start like this).");
            fflush(stdout);
            if (opts.ckpt_strict) {
                llama_model_free(model);
                sum.error_msg = "--ckpt-strict: " + std::to_string(fb / 1073741824ull) + " GiB free next to the output, " + std::to_string(peak / 1073741824ull) + " GiB needed for checkpoints; refusing to start";
                return sum;
            }
        }
    }
    const auto t_cal0 = std::chrono::steady_clock::now();
    total_toks = 0;
    uint64_t deep_toks  = 0;
    uint32_t chunks_done = 0;

    const int64_t deep_target = (want_deep && !deep_docs.empty())
        ? (int64_t) std::llround((double) opts.n_tokens * recipe.frac_deep_100k)
        : 0LL;
    const int64_t short_target = std::max<int64_t>(0, opts.n_tokens - deep_target);
    if (opts.require_deep && !(deep_target > 0 && !deep_docs.empty() && want_deep)) {
        llama_model_free(model);
        sum.error_msg = "--require-deep: this configuration has no deep-context slice (needs --tokens >= 32768, the v2 mix, --deep-frac > 0 and documents long enough, or packable, for a deep context)";
        return sum;
    }
    if (depth_on && deep_target <= 0) {
        // Never fall back to a silent shallow run when depth sampling was asked for.
        llama_model_free(model);
        sum.error_msg = !want_deep
            ? "--depth-sample needs --tokens >= 32768 and --deep-frac > 0"
            : "--depth-sample " + amp_depth_schedule_str(opts.depth_sched) +
              ": no calibration document reaches the band (need docs >= MIN + --depth-win tokens)";
        return sum;
    }

    // 1A: Short & Medium Multi-Domain Documents (dynamic ub=4096, SJ-KVaRN 4/4 KV, strided output logits)
    std::vector<size_t> short_doc_offs(short_docs.size(), 0u);
    std::vector<uint64_t> short_doc_fed(short_docs.size(), 0u);   // tokens fed from each short doc so far (item 10: actual reuse, not pool size)
    uint64_t short_repeated_toks = 0;
    size_t short_doc_idx = 0;
    int32_t  cur_phase = 0;                  // checkpoint phase tag: 0 short/medium pass, 1 deep pass, 2 top-up short pass, 3 Pass 1 finished
    uint32_t resume_phase = 0;
    uint64_t resume_deep_seq = 0, session_base_toks = 0;
    int32_t  max_depth_seen = 0;
    double   elapsed_prev_sec = 0.0;
    if (resuming) {
        if (ck_in.short_doc_offs.size() != short_docs.size() || ck_in.short_doc_fed.size() != short_docs.size()) {
            llama_model_free(model);
            sum.error_msg = "checkpoint '" + resume_src + "' tracks " + std::to_string(ck_in.short_doc_offs.size()) + " short documents, this corpus has " + std::to_string(short_docs.size());
            return sum;
        }
        {   // progress invariants (a corrupt-but-checksummed or foreign header must not steer the loops)
            std::string bad;
            if (ck_in.phase > 3) bad = "phase " + std::to_string(ck_in.phase);
            else if (ck_in.deep_toks > ck_in.total_toks) bad = "more deep tokens than tokens";
            else if (ck_in.total_toks > (uint64_t) opts.n_tokens + (uint64_t) 4096) bad = "more tokens than --tokens";
            else if (ck_in.phase == 3 && ck_in.total_toks != (uint64_t) opts.n_tokens) bad = "phase 3 (Pass 1 finished) at " + std::to_string((unsigned long long) ck_in.total_toks) + " of " + std::to_string((long long) opts.n_tokens) + " tokens";
            else if (ck_in.phase == 0 && ck_in.deep_toks != 0) bad = "deep tokens recorded in the short phase";
            for (size_t i = 0; bad.empty() && i < short_docs.size(); ++i) if (!short_docs[i].empty() && ck_in.short_doc_offs[i] >= short_docs[i].size()) bad = "short document offset out of range";
            for (const auto & gt : ck_in.gates) if (bad.empty() && gt.layer < 0) bad = "negative gate layer";
            if (!bad.empty()) {
                llama_model_free(model);
                sum.error_msg = "checkpoint '" + resume_src + "' has inconsistent progress (" + bad + "); refusing to resume";
                return sum;
            }
        }
        total_toks          = ck_in.total_toks;
        deep_toks           = ck_in.deep_toks;
        chunks_done         = (uint32_t) ck_in.chunks_done;
        short_doc_idx       = (size_t) ck_in.short_doc_idx;
        short_doc_offs.assign(ck_in.short_doc_offs.begin(), ck_in.short_doc_offs.end());
        short_doc_fed       = ck_in.short_doc_fed;
        short_repeated_toks = ck_in.short_repeated_toks;
        sum.deep_unique_tokens   = ck_in.deep_unique;
        sum.deep_repeated_tokens = ck_in.deep_repeated;
        resume_phase        = ck_in.phase;
        resume_deep_seq     = ck_in.deep_next_seq;
        max_depth_seen      = ck_in.max_depth;
        elapsed_prev_sec    = ck_in.elapsed_prev_sec;
        session_base_toks   = total_toks;
        sum.resumed         = true;
        sum.resumed_at_tokens = total_toks;
        if (resume_phase >= 2) sum.deep_ctx_achieved = max_depth_seen;
    }

    // ---- periodic checkpoint: wall-clock --ckpt-every-min (default 30 min, auto-floored to 20x last write duration
    // so huge checkpoints stay <=5% I/O overhead) and optional explicit --ckpt-every-tokens (default 0 = off), at a document boundary
    // (the KV cache is cleared there, so the saved state is exactly "between two independent contexts"). A failed or impossible write
    // only warns (unless --ckpt-strict); it never ends the run.
    // Effective context plan of each pass (0 = not created yet). A resume must rebuild EXACTLY this plan or refuse: a different context length would
    // repack the deep sequences and repeat/skip tokens, a different ubatch changes the output stride and the per-batch structural weights.
    int32_t ex_short_ub = resuming ? ck_in.short_ub : 0, ex_short_ctx = resuming ? ck_in.short_ctx : 0, ex_short_kv = resuming ? ck_in.short_kv : 0;
    int32_t ex_deep_ub  = resuming ? ck_in.deep_ub  : 0, ex_deep_ctx  = resuming ? ck_in.deep_ctx  : 0, ex_deep_kv  = resuming ? ck_in.deep_kv  : 0;
    bool    ckpt_fatal = false;   // --ckpt-strict: a checkpoint that could not be written stops the run safely (sum.error_msg set)
    const bool    ckpt_on        = opts.ckpt_enable && !reuse_hess;
    const int64_t ckpt_tok_every = opts.ckpt_every_tokens > 0 ? opts.ckpt_every_tokens : 0;
    uint64_t      last_ckpt_toks = total_toks;
    // what the newest checkpoint on disk says besides the token count: a changed phase, deep cursor or deep plan is new information too
    int64_t       last_sig_phase = resuming ? (int64_t) ck_in.phase : -1, last_sig_seq = resuming ? (int64_t) ck_in.deep_next_seq : -1, last_sig_dctx = resuming ? (int64_t) ck_in.deep_ctx : -1;
    auto          last_ckpt_t    = std::chrono::steady_clock::now();
    double        last_ckpt_dur  = 0.0;
    int           die_after      = 0;
    if (const char * de = std::getenv("AMP_CAL_TEST_DIE_AFTER_CKPT")) die_after = std::atoi(de);   // test hook: _Exit(137) after the Nth checkpoint, like a kill
    AmpAsyncCkptWriter async_ckpt;
    const auto record_ckpt_done = [&](const AmpAsyncCkptResult & r) {
        if (!r.ok) {
            printf("[llama-amp-cal] WARNING *** CHECKPOINT WRITE FAILED (%s); the run continues, the previous checkpoint (if any) is untouched ***\n", r.err.c_str());
            fflush(stdout);
            if (opts.ckpt_strict) {
                ckpt_fatal = true;
                sum.error_msg = "--ckpt-strict: checkpoint write failed (" + r.err + "); stopped safely, the previous checkpoint is kept";
            }
            return;
        }
        ckpt_owned = true;
        if (!r.err.empty()) {
            printf("[llama-amp-cal] WARNING *** %s ***\n", r.err.c_str());
            if (opts.ckpt_strict) { ckpt_fatal = true; sum.error_msg = "--ckpt-strict: " + r.err; return; }
        }
        ++sum.n_ckpts_written;
        sum.ckpt_total_sec += r.write_sec;
        sum.ckpt_last_bytes = r.bytes;
        last_ckpt_dur  = r.write_sec;
        last_ckpt_toks = r.total_toks;
        last_sig_phase = (int64_t) r.phase;
        last_sig_seq   = (int64_t) r.deep_next_seq;
        last_sig_dctx  = (int64_t) r.deep_ctx;
        printf("[llama-amp-cal] checkpoint #%u (%s): %.2f GiB in %.1f s (%.0f MB/s%s) at %llu/%lld tok, phase %u -> %s\n",
               sum.n_ckpts_written, r.submitted_async ? "async" : "sync",
               (double) r.bytes / 1073741824.0, r.write_sec,
               r.write_sec > 0 ? (double) r.bytes / 1e6 / r.write_sec : 0.0,
               r.submitted_async ? (", snap " + std::to_string(r.copy_sec) + "s").c_str() : "",
               (unsigned long long) r.total_toks, (long long) opts.n_tokens, (unsigned) r.phase, r.path.c_str());
        fflush(stdout);
        if (die_after > 0 && (int) sum.n_ckpts_written >= die_after) { fflush(stdout); std::_Exit(137); }
    };
    struct AsyncCkptFlushGuard {
        AmpAsyncCkptWriter & w;
        const std::function<void(const AmpAsyncCkptResult &)> & fn;
        ~AsyncCkptFlushGuard() {
            if (w.has_pending()) {
                AmpAsyncCkptResult r;
                w.flush(&r);
                fn(r);
            }
        }
    };
    std::function<void(const AmpAsyncCkptResult &)> record_ckpt_fn = record_ckpt_done;
    AsyncCkptFlushGuard async_ckpt_guard{ async_ckpt, record_ckpt_fn };
    const auto flush_and_check_gpu_acc = [&](bool release, const char * where) -> bool {
#ifdef GGML_USE_CUDA
        if (!cb_ctx.use_cuda || !cb_ctx.cuda_ctx || !cb_ctx.cuda_ctx->is_ready()) return true;
        bool nonfinite = false;
        uint64_t gate_nf = 0, diag_bad = 0;
        if (!cb_ctx.cuda_ctx->flush_gpu_acc(release, &nonfinite, &gate_nf, &diag_bad)) {
            cb_ctx.had_error = true;
            cb_ctx.error_msg = std::string("GPU Hessian accumulator flush failed at ") + where;
            sum.error_msg = cb_ctx.error_msg;
            return false;
        }
        cb_ctx.gpu_acc_dirty_groups = false;
        if (diag_bad > 0) {
            const uint64_t bad_limit = std::max<uint64_t>(64u, std::max<uint64_t>(1u, total_toks) / 100u);
            fprintf(stderr, "[llama-amp-cal] WARN: skipped %llu non-finite activation row(s) on GPU before %s\n",
                    (unsigned long long) diag_bad, where);
            if (diag_bad > bad_limit) {
                cb_ctx.had_error = true;
                cb_ctx.error_msg = "non-finite activation rows on GPU (" + std::to_string((unsigned long long) diag_bad) + ") exceeded threshold before " + where;
                sum.error_msg = cb_ctx.error_msg;
                return false;
            }
        }
        if (nonfinite) {
            cb_ctx.had_error = true;
            cb_ctx.error_msg = std::string("non-finite Hessian value detected on GPU before ") + where;
            sum.error_msg = cb_ctx.error_msg;
            return false;
        }
        for (const auto & g : cb_ctx.groups) {
            if (g.kind == AMP_HESS_NONE) continue;
            if (g.kind == AMP_HESS_DIAG_ONLY && g.n_experts == 1 && !g.expert_counts.empty() && total_toks > 0 && diag_bad > 0 && g.expert_counts[0] == 0u) {
                cb_ctx.had_error = true;
                cb_ctx.error_msg = "all activation rows were non-finite on dense diag-only group '" + g.rep_name + "' before " + where;
                sum.error_msg = cb_ctx.error_msg;
                return false;
            }
            for (double dv : g.diag_f64) {
                if (!std::isfinite(dv)) {
                    cb_ctx.had_error = true;
                    cb_ctx.error_msg = "non-finite Hessian diagonal detected on '" + g.rep_name + "' before " + where;
                    sum.error_msg = cb_ctx.error_msg;
                    return false;
                }
            }
            if (g.kind == AMP_HESS_FULL_TRIU || g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG || g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
                const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
                auto chk = [&](const double * t) {
                    size_t pos = 0;
                    for (int64_t r = 0; r < g.K; ++r) {
                        if (!std::isfinite(t[pos])) return false;
                        pos += (size_t) (g.K - r);
                    }
                    return true;
                };
                if (!g.shared_triu_f64.empty() && !chk(g.shared_triu_f64.data())) {
                    cb_ctx.had_error = true;
                    cb_ctx.error_msg = "non-finite shared Hessian diagonal detected on '" + g.rep_name + "' before " + where;
                    sum.error_msg = cb_ctx.error_msg;
                    return false;
                }
                if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL && !g.expert_triu_f64.empty()) {
                    for (int64_t ex = 0; ex < g.n_experts; ++ex) {
                        if (!chk(g.expert_triu_f64.data() + (size_t) ex * n_tri)) {
                            cb_ctx.had_error = true;
                            cb_ctx.error_msg = "non-finite MoE expert Hessian diagonal detected on '" + g.rep_name + "' expert " + std::to_string((long long) ex);
                            sum.error_msg = cb_ctx.error_msg;
                            return false;
                        }
                    }
                }
            }
        }
#else
        (void) release; (void) where;
#endif
        return true;
    };

    const auto ckpt_maybe = [&](uint32_t phase, uint64_t next_seq, bool force, uint64_t upcoming = 0) {
        if (!ckpt_on || ckpt_fatal) return;
        if (phase == 3 && (int64_t) total_toks != opts.n_tokens) {   // Pass 1 ended with the wrong token count: never save it as a finished Pass 1
            ckpt_fatal = true;
            sum.error_msg = "internal accounting error: Pass 1 finished with " + std::to_string((unsigned long long) total_toks) + " of " + std::to_string((long long) opts.n_tokens) + " tokens; the terminal checkpoint was NOT written";
            return;
        }
        if (!force && total_toks == last_ckpt_toks) return;   // periodic writes need new tokens (a zero-token checkpoint saves nothing)
        if (total_toks == last_ckpt_toks && last_sig_phase == (int64_t) phase && last_sig_seq == (int64_t) next_seq && last_sig_dctx == (int64_t) ex_deep_ctx) return;
        const auto   now   = std::chrono::steady_clock::now();
        const double since = std::chrono::duration<double>(now - last_ckpt_t).count();
        // `upcoming` = tokens of the context about to start: when explicit --ckpt-every-tokens is set, checkpoint BEFORE it if it would pass the budget.
        const bool   due   = force || amp_ckpt_is_due(
            total_toks - last_ckpt_toks, upcoming, since, last_ckpt_dur,
            ckpt_tok_every, opts.ckpt_every_sec, opts.ckpt_every_sec_explicit);
        if (!due) return;
        // Flush GPU-resident FP64 Hessian & gate-mass accumulators D2H before snapshotting checkpoint state!
        if (!flush_and_check_gpu_acc(/*release=*/false, "checkpoint")) {
            ckpt_fatal = true;
            return;
        }
        // Drain any earlier background write first so free-disk, ownership, and error state are exact.
        if (async_ckpt.has_pending()) {
            AmpAsyncCkptResult prev;
            async_ckpt.wait_pending(&prev);
            record_ckpt_done(prev);
            if (ckpt_fatal) return;
        }
        CkptHeader h;
        h.model_sha = meta.model_sha256; h.model_size = meta.model_file_size; h.ple_sha = meta.ple_sha256; h.ple_size = meta.ple_file_size;
        h.corpus_sha = corpus_sha; h.cfg = cfg_string(); h.arch = meta.arch; h.plan = plan_cached; h.ngl = eff_ngl;
        h.short_ub = ex_short_ub; h.short_ctx = ex_short_ctx; h.short_kv = ex_short_kv; h.deep_ub = ex_deep_ub; h.deep_ctx = ex_deep_ctx; h.deep_kv = ex_deep_kv;
        h.phase = phase; h.total_toks = total_toks; h.deep_toks = deep_toks; h.chunks_done = chunks_done; h.short_doc_idx = (uint64_t) short_doc_idx;
        h.short_repeated_toks = short_repeated_toks; h.deep_unique = sum.deep_unique_tokens; h.deep_repeated = sum.deep_repeated_tokens;
        h.deep_next_seq = next_seq; h.max_depth = max_depth_seen;
        h.elapsed_prev_sec = elapsed_prev_sec + std::chrono::duration<double>(now - t_cal0).count();
        h.short_doc_offs.assign(short_doc_offs.begin(), short_doc_offs.end()); h.short_doc_fed = short_doc_fed;
        h.unmatched_weight_ops = cb_ctx.unmatched_weight_ops; h.gate_unmatched = cb_ctx.gate_unmatched; h.gate_nonfinite = cb_ctx.gate_nonfinite;
        bool shape_ok = true;
        for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {
            const auto & g = cb_ctx.groups[gi];
            CkptGroup c;
            c.gid = (uint32_t) gi; c.kind = (uint32_t) g.kind; c.K = g.K; c.n_experts = g.n_experts; c.rep_name = g.rep_name; c.shared_ntok = g.shared_ntok;
            if (g.kind != AMP_HESS_NONE) {
                const bool k5 = g.kind == AMP_HESS_MOE_SUBSET_FULL;
                c.n_triu = k5 ? g.subset_buf.size() : g.shared_triu_f64.size(); c.n_diag = k5 ? g.subset_buf_n.size() : g.diag_f64.size(); c.n_counts = g.expert_counts.size();
                c.n_etriu = (g.kind == AMP_HESS_MOE_SUBSET_FULL) ? (g.subset_use_f64 ? g.subset_triu_f64.size() * 2ull : g.subset_triu_f32.size()) : g.expert_triu_f64.size();
                c.n_w  = (gi < cb_ctx.group_expert_w_sums.size())  ? cb_ctx.group_expert_w_sums[gi].size()  : 0u;
                c.n_w2 = (gi < cb_ctx.group_expert_w2_sums.size()) ? cb_ctx.group_expert_w2_sums[gi].size() : 0u;
            }
            h.groups.push_back(std::move(c));
        }
        for (const auto & kv : cb_ctx.gate_layers) {
            if (kv.second.hits.size() != kv.second.sum.size() || kv.second.sum.size() != kv.second.sq.size()) { shape_ok = false; break; }
            h.gates.push_back({ kv.first, (int64_t) kv.second.hits.size(), kv.second.events });
        }
        if (!shape_ok) { printf("[llama-amp-cal] WARNING: checkpoint skipped (inconsistent gate-mass state); the run continues\n"); last_ckpt_t = now;
                         if (opts.ckpt_strict) { ckpt_fatal = true; sum.error_msg = "--ckpt-strict: checkpoint skipped (inconsistent gate-mass state)"; } return; }
        const uint64_t est  = h.payload_bytes() + ((uint64_t) 1 << 20);
        const uint64_t need = est + std::max<uint64_t>((uint64_t) 1 << 30, est / 100);   // the previous checkpoint stays until the new one is whole
        const uint64_t free_b = ckpt_free_bytes(ckpt_path);
        if (free_b == 0 && opts.ckpt_strict) { ckpt_fatal = true; sum.error_msg = "--ckpt-strict: free disk space could not be determined (or is zero) at the checkpoint at " + std::to_string((unsigned long long) total_toks) + " tokens; stopped safely, the last checkpoint is kept"; return; }
        if (free_b != 0 && free_b < need) {
            printf("[llama-amp-cal] WARNING *** CHECKPOINT NOT WRITTEN: %.2f GiB free next to '%s', %.2f GiB needed (the previous checkpoint is kept until the new one is complete). "
                   "The run continues WITHOUT a fresh checkpoint at %llu tokens: free disk space now. ***\n",
                   (double) free_b / 1073741824.0, ckpt_path.c_str(), (double) need / 1073741824.0, (unsigned long long) total_toks);
            fflush(stdout);
            last_ckpt_t = now;
            if (opts.ckpt_strict) { ckpt_fatal = true; sum.error_msg = "--ckpt-strict: not enough free disk for a checkpoint (" + std::to_string(free_b / 1073741824ull) + " GiB free, " + std::to_string(need / 1073741824ull) + " GiB needed); stopped safely at " + std::to_string((unsigned long long) total_toks) + " tokens; the last checkpoint is kept"; }
            return;
        }
        if (!ckpt_owned) {   // never replace a generation this run neither wrote nor resumed from: confirmed absence is required
            std::error_code eo; const bool ex = std::filesystem::exists(ckpt_path, eo);
            if (eo || ex) {
                printf("[llama-amp-cal] WARNING *** CHECKPOINT NOT WRITTEN: '%s' %s and is not owned by this run ***\n", ckpt_path.c_str(), eo ? ("cannot be examined: " + eo.message()).c_str() : "exists");
                if (opts.ckpt_strict) { ckpt_fatal = true; sum.error_msg = "--ckpt-strict: refusing to replace a checkpoint this run does not own ('" + ckpt_path + "')"; }
                last_ckpt_t = std::chrono::steady_clock::now();
                return;
            }
        }
        std::vector<CkptSpan> sp;
        for (const auto & m : ckpt_spans()) sp.push_back({ m.p, m.bytes });
        const char * async_env = std::getenv("AMP_CAL_ASYNC_CKPT"); // 1 = written by a thread of its own; off until measured
        const bool allow_async = async_env && std::strcmp(async_env, "1") == 0 && (phase < 3u) && (die_after == 0);
        AmpAsyncCkptResult r_prev, r_sync;
        const bool ok = async_ckpt.submit(ckpt_path, h, sp, /*no_replace=*/!ckpt_owned, allow_async, &r_prev, &r_sync);
        if (r_prev.submitted_async) {
            record_ckpt_done(r_prev);
            if (ckpt_fatal) return;
        }
        if (!r_sync.submitted_async) {
            record_ckpt_done(r_sync);
            last_ckpt_t = std::chrono::steady_clock::now();
            if (!ok) return;
        } else {
            // Update cursor immediately so we do not re-trigger while the background write is flushing.
            last_ckpt_toks = total_toks;
            last_sig_phase = (int64_t) phase; last_sig_seq = (int64_t) next_seq; last_sig_dctx = (int64_t) ex_deep_ctx;
            last_ckpt_t    = std::chrono::steady_clock::now();
            printf("[llama-amp-cal] checkpoint async snap: %.2f GiB in %.2f s at %llu/%lld tok, phase %u -> %s\n",
                   (double) r_sync.bytes / 1073741824.0, r_sync.copy_sec,
                   (unsigned long long) total_toks, (long long) opts.n_tokens, (unsigned) phase, ckpt_path.c_str());
            fflush(stdout);
        }
    };

    const uint64_t cb_ns0 = g_cb_ns_total;
    const auto split_str = [&]() {   // where the wall time goes: host accumulation in the callback vs graph compute (GPU + CPU-resident layers)
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
        const double cb   = (double) (g_cb_ns_total - cb_ns0) * 1e-9;
        char b[200];
        std::snprintf(b, sizeof(b), " | time split: host-accumulate %.0f s (%.0f%%), graph-compute+sync %.0f s (%.0f%%) | layers on GPU %d/%u, threads %d",
                      cb, wall > 0 ? 100.0 * cb / wall : 0.0, std::max(0.0, wall - cb), wall > 0 ? 100.0 * std::max(0.0, wall - cb) / wall : 0.0,
                      (int) std::min<int64_t>(sum.ngl_used, (int64_t) meta.n_layers), (unsigned) meta.n_layers, (int) cb_ctx.n_threads);
        return std::string(b);
    };
    auto run_short_pass = [&](int64_t stop_total_toks, const char * phase_label) -> bool {
        if ((int64_t) total_toks >= stop_total_toks || short_docs.empty()) return true;
        const int32_t model_ctx_train = llama_model_n_ctx_train(model);
        const int32_t raw_short_want  = opts.legacy_mix ? std::max<int32_t>(512, chunk_sz) : std::max<int32_t>(8192, chunk_sz);
        const int32_t short_ctx_want  = (model_ctx_train > 0) ? std::min<int32_t>(raw_short_want, model_ctx_train) : raw_short_want;
        int32_t eff_ub = 0, eff_ctx = 0;
        bool used_sjkvarn4 = false;
        llama_context * lctx_cal = init_cal_context_dynamic_ub(
            model, short_ctx_want, chunk_sz, cb_ctx.n_threads, !opts.cpu_only, &cb_ctx, eff_ub, eff_ctx, used_sjkvarn4,
            resuming ? ck_in.short_ub : 0, resuming ? ck_in.short_ctx : 0, resuming && ck_in.short_ub > 0 ? ck_in.short_kv : -1);
        if (!lctx_cal) {
            llama_model_free(model);
            sum.error_msg = std::string("llama_init_from_model failed for Pass 1 ") + phase_label;
            return false;
        }
        if (resuming && ck_in.short_ub != 0 && (ck_in.short_ub != eff_ub || ck_in.short_ctx != eff_ctx || ck_in.short_kv != (used_sjkvarn4 ? 1 : 0))) {
            llama_free(lctx_cal);
            llama_model_free(model);
            sum.error_msg = "resume refused: the saved run used ub=" + std::to_string(ck_in.short_ub) + " n_ctx=" + std::to_string(ck_in.short_ctx) + " KV=" + (ck_in.short_kv ? "SJ-KVaRN-4/4" : "default") +
                            " for the short pass, this run's context ladder gave ub=" + std::to_string(eff_ub) + " n_ctx=" + std::to_string(eff_ctx) + " KV=" + (used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default") +
                            " (free VRAM differs). A different plan changes the output stride and per-batch weights; free the same VRAM and retry.";
            return false;
        }
        ex_short_ub = eff_ub; ex_short_ctx = eff_ctx; ex_short_kv = used_sjkvarn4 ? 1 : 0;
        if (sum.ub_used == 0) sum.ub_used = eff_ub;
        printf("[llama-amp-cal] Pass 1A %s: target=%lld tokens (cur=%llu) | ub=%d | n_ctx=%d | KV=%s\n",
               phase_label, (long long) stop_total_toks, (unsigned long long) total_toks,
               eff_ub, eff_ctx, used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default");
        fflush(stdout);

        common_batch cal_batch(lctx_cal);
        cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;

        const bool multi_docs = (short_docs.size() > 1);
        while ((int64_t) total_toks < stop_total_toks) {
            {   // tokens of the context about to start (actual document length, not the maximum context)
                const size_t d0 = short_doc_idx % short_docs.size();
                const uint64_t dl = short_docs[d0].empty() ? 0u : ((multi_docs && short_docs[d0].size() <= (size_t) eff_ctx) ? (uint64_t) short_docs[d0].size() : (uint64_t) eff_ctx);
                ckpt_maybe((uint32_t) cur_phase, 0u, false, std::min<uint64_t>(dl, (uint64_t) std::max<int64_t>(0, stop_total_toks - (int64_t) total_toks)));
            }
            if (ckpt_fatal) { llama_free(lctx_cal); llama_model_free(model); return false; }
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
                    // Fail after the FIRST chunk, not after hours: flush GPU accumulators first so counts & gate capture are exact!
                    if (!flush_and_check_gpu_acc(/*release=*/false, "first-chunk check")) {
                        llama_free(lctx_cal);
                        llama_model_free(model);
                        return false;
                    }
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
                           dt > 0.0 ? ((double) (total_toks - session_base_toks) / dt) : 0.0, eff_ub);
                    printf("[llama-amp-cal]   %s\n", split_str().c_str() + 3);
                    fflush(stdout);
                }
            }
            ++short_doc_idx;
        }
        // Flush and release GPU accumulator pool before freeing lctx_cal so deep-context KV cache sees full free VRAM.
        if (!flush_and_check_gpu_acc(/*release=*/true, "end of short pass")) {
            llama_free(lctx_cal);
            llama_model_free(model);
            return false;
        }
        llama_free(lctx_cal);
        return true;
    };

    if (short_target > 0 && resume_phase == 0) {
        cur_phase = 0;
        if (!run_short_pass(short_target, "short/medium streaming")) return sum;
    }

    if (deep_target > 0 && !deep_docs.empty() && resume_phase == 0) {   // short pass complete: save BEFORE the deep context is allocated
        ckpt_maybe(1u, 0u, true);
        if (ckpt_fatal) { llama_model_free(model); return sum; }
    }
    // 1B: Genuine Continuous Deep-Context Calibration Slice (distinct docs packed without repeating!)
    if (deep_target > 0 && !deep_docs.empty() && resume_phase <= 1) {
        const int32_t raw_train = llama_model_n_ctx_train(model);
        const int32_t model_ctx_train = (raw_train > 0) ? raw_train : opts.deep_ctx_len;
        // With depth sampling, the context must reach the band end, whatever the sampled-token budget is.
        const int32_t want_deep_ctx = depth_on
            ? std::min<int32_t>({ std::max<int32_t>(opts.deep_ctx_len, opts.depth_sched.max_pos), model_ctx_train, 131072 })
            : std::min<int32_t>(
                std::min<int32_t>(opts.deep_ctx_len, model_ctx_train),
                (int32_t) std::min<int64_t>(deep_target, 131072LL));
        // Cap Pass 1B deep-context microbatch <= 1024 on GPU so large-context recurrent/GDN chunk-prep
        // scratch buffers do not OOM during Phase 1 (override via AMP_CAL_DEEP_UB).
        int32_t deep_ub_cap = chunk_sz;
        if (!opts.cpu_only && want_deep_ctx >= 16384) {
            deep_ub_cap = std::min<int32_t>(deep_ub_cap, 1024);
        }
        if (const char * ev_dub = std::getenv("AMP_CAL_DEEP_UB")) {
            const int v = std::atoi(ev_dub);
            if (v >= 64 && v <= 4096) deep_ub_cap = std::min<int32_t>(chunk_sz, v);
        }
        int32_t deep_ub = 0, deep_ctx = 0;
        bool deep_used_sjkvarn4 = false;
        llama_context * lctx_deep = init_cal_context_dynamic_ub(
            model, want_deep_ctx, deep_ub_cap, cb_ctx.n_threads, !opts.cpu_only, &cb_ctx, deep_ub, deep_ctx, deep_used_sjkvarn4,
            resuming ? ck_in.deep_ub : 0, resuming ? ck_in.deep_ctx : 0, resuming && ck_in.deep_ub > 0 ? ck_in.deep_kv : -1);
        if (!lctx_deep && opts.require_deep) {
            llama_model_free(model);
            sum.error_msg = "--require-deep: the deep-context pass (context " + std::to_string(want_deep_ctx) + ") could not be allocated; NOT substituting short samples. The completed short-pass checkpoint '" + ckpt_path + "' is kept: free VRAM and rerun the same command";
            return sum;
        }
        if (!lctx_deep && resuming && resume_phase == 1) {   // never swap an interrupted deep pass for short samples
            llama_model_free(model);
            sum.error_msg = "resume refused: the deep-context pass of the checkpoint cannot be recreated (llama_init_from_model failed; free VRAM like the saved run had) - not substituting short samples for deep evidence";
            return sum;
        }
        if (lctx_deep && resuming && ck_in.deep_ub != 0 && (ck_in.deep_ub != deep_ub || ck_in.deep_ctx != deep_ctx || ck_in.deep_kv != (deep_used_sjkvarn4 ? 1 : 0))) {
            llama_free(lctx_deep);
            llama_model_free(model);
            sum.error_msg = "resume refused: the saved run used ub=" + std::to_string(ck_in.deep_ub) + " ctx=" + std::to_string(ck_in.deep_ctx) + " KV=" + (ck_in.deep_kv ? "SJ-KVaRN-4/4" : "default") +
                            " for the deep pass, this run got ub=" + std::to_string(deep_ub) + " ctx=" + std::to_string(deep_ctx) + " KV=" + (deep_used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default") +
                            ": a different context length repacks the deep sequences and would repeat or skip tokens. Free the same VRAM and retry.";
            return sum;
        }
        if (lctx_deep) {
            ex_deep_ub = deep_ub; ex_deep_ctx = deep_ctx; ex_deep_kv = deep_used_sjkvarn4 ? 1 : 0;
            if (sum.ub_used == 0) sum.ub_used = deep_ub;
            const llama_token eos_sep = llama_vocab_eos(vocab);
            auto is_ctrl_fn = [&](llama_token tk) { return llama_vocab_is_control(vocab, tk); };
            // EXTREV-LONGCAL: with a depth schedule each deep doc runs alone (unpacked, truncated to the context) and
            // only the planned in-band windows feed the Hessians; the rest of the doc is a forward-only prefill.
            std::vector<std::vector<uint8_t>> depth_masks;
            const std::vector<std::vector<llama_token>> deep_seqs = depth_on
                ? [&]() {
                    std::vector<size_t> lens;
                    lens.reserve(deep_docs.size());
                    for (const auto & d : deep_docs) lens.push_back(std::min<size_t>(d.size(), (size_t) deep_ctx));
                    const int32_t dwin = std::max<int32_t>(16, opts.depth_win);
                    const std::vector<AmpDepthPlanEntry> plan = amp_plan_depth_windows(lens, dwin, opts.depth_sched, deep_target);
                    std::vector<std::vector<llama_token>> out;
                    for (const auto & e : plan) {
                        depth_masks.push_back(amp_depth_doc_mask(e, dwin));
                        const auto & src = deep_docs[e.doc];
                        out.emplace_back(src.begin(), src.begin() + (ptrdiff_t) depth_masks.back().size());
                    }
                    printf("[llama-amp-cal] DEPTH-SAMPLE Pass 1B: band=%s win=%d ctx=%d | %zu/%zu deep docs reach the band | "
                           "planned %lld sampled tokens (budget %lld)\n",
                           amp_depth_schedule_str(opts.depth_sched).c_str(), dwin, deep_ctx, plan.size(), deep_docs.size(),
                           (long long) amp_depth_plan_tokens(plan, dwin), (long long) deep_target);
                    if (amp_depth_plan_tokens(plan, dwin) < deep_target) {
                        printf("[llama-amp-cal] DEPTH-SAMPLE WARNING: band capacity %lld < deep budget %lld; the rest is topped up "
                               "from SHORT docs (add longer sessions or lower --tokens for a pure-depth run)\n",
                               (long long) amp_depth_plan_tokens(plan, dwin), (long long) deep_target);
                    }
                    if (opts.depth_sched.max_pos > deep_ctx) {
                        printf("[llama-amp-cal] DEPTH-SAMPLE WARNING: context %d < band end %d (VRAM/n_ctx_train cap); band truncated\n",
                               deep_ctx, opts.depth_sched.max_pos);
                    }
                    return out;
                }()
                : amp_pack_deep_context_sequences(deep_docs, (size_t) deep_ctx, eos_sep, is_ctrl_fn, 0u);
            if (depth_on && deep_seqs.empty()) {
                llama_free(lctx_deep);
                llama_model_free(model);
                sum.error_msg = "--depth-sample " + amp_depth_schedule_str(opts.depth_sched) +
                                ": no calibration document reaches the band (need docs >= MIN + --depth-win tokens and --deep-ctx >= MAX)";
                return sum;
            }
            sum.depth_docs_used = depth_on ? (uint32_t) deep_seqs.size() : 0u;
            printf("[llama-amp-cal] Pass 1B deep-context streaming: target=%lld tokens | ctx_cap=%d | seqs=%zu | ub=%d | KV=%s\n",
                   (long long) deep_target, deep_ctx, deep_seqs.size(), deep_ub, deep_used_sjkvarn4 ? "SJ-KVaRN-4/4" : "default");
            fflush(stdout);
            const auto deep_consume = [&](size_t upto, uint64_t & tot, int32_t & best) {   // exactly what the execution loop below consumes: remaining-token cap per sequence
                tot = 0; best = 0;
                for (size_t i = 0; i < upto && i < deep_seqs.size(); ++i) {
                    if (deep_seqs[i].empty()) continue;
                    const int64_t cap = std::min<int64_t>({ (int64_t) deep_ctx, (int64_t) deep_seqs[i].size(), deep_target - (int64_t) tot });
                    if (cap <= 0) break;
                    tot += (uint64_t) cap; best = std::max<int32_t>(best, (int32_t) cap);
                }
            };
            if (opts.require_deep) {   // refuse an inadequate plan NOW, while the completed short-pass checkpoint is still the newest generation
                uint64_t cap_sum = 0; int32_t best = 0;
                deep_consume(deep_seqs.size(), cap_sum, best);
                if (best < std::max<int32_t>(1, opts.deep_ctx_len / 2) || (int64_t) cap_sum < deep_target) {
                    llama_free(lctx_deep);
                    llama_model_free(model);
                    sum.error_msg = "--require-deep: the selected deep plan (context " + std::to_string(deep_ctx) + ", " + std::to_string(deep_seqs.size()) + " packed sequence(s), deepest " + std::to_string(best) + " tokens, " +
                                    std::to_string((unsigned long long) cap_sum) + " tokens consumable) cannot deliver " + std::to_string((long long) deep_target) + " deep tokens at depth >= " + std::to_string(opts.deep_ctx_len / 2) +
                                    ". Nothing was replaced: the completed short-pass checkpoint '" + ckpt_path + "' is intact. Free VRAM (or lower --deep-ctx) and rerun the same command.";
                    return sum;
                }
            }
            if (resuming && resume_phase == 1) {   // the saved cursor must be exactly the completed packed prefix
                uint64_t t = 0; int32_t best_unused = 0;
                const bool bad = resume_deep_seq > deep_seqs.size();
                if (!bad) deep_consume((size_t) resume_deep_seq, t, best_unused);
                if (bad || t != deep_toks) {
                    llama_free(lctx_deep);
                    llama_model_free(model);
                    sum.error_msg = "resume refused: the deep cursor (" + std::to_string((unsigned long long) resume_deep_seq) + " sequences, " + std::to_string((unsigned long long) deep_toks) +
                                    " tokens) does not match the packed sequences of this run (" + std::to_string((unsigned long long) t) + " tokens in that prefix)";
                    return sum;
                }
            }

            common_batch deep_batch(lctx_deep);
            cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;

            cur_phase = 1;
            ckpt_maybe(1u, resume_phase == 1 ? resume_deep_seq : 0u, true);   // short pass done: save before the deep slice starts
            if (ckpt_fatal) { llama_free(lctx_deep); llama_model_free(model); return sum; }   // strict: not one deep token without the plan on disk
            for (size_t dseq_idx = (resume_phase == 1 ? (size_t) resume_deep_seq : 0u); dseq_idx < deep_seqs.size() && (int64_t) deep_toks < deep_target; ++dseq_idx) {
                const auto & seq = deep_seqs[dseq_idx];
                if (seq.empty()) continue;

                // Clear KV ONCE per unique deep sequence, then stream linearly without ever wrapping!
                llama_memory_clear(llama_get_memory(lctx_deep), true);
                int32_t pos = 0;
                const std::vector<uint8_t> * dmask = depth_on ? &depth_masks[dseq_idx] : nullptr;
                const int32_t seq_cap = dmask ? (int32_t) dmask->size() : (int32_t) std::min<int64_t>({
                    (int64_t) deep_ctx,
                    (int64_t) seq.size(),
                    deep_target - (int64_t) deep_toks
                });
                max_depth_seen = std::max(max_depth_seen, seq_cap);

                while (pos < seq_cap) {
                    int32_t step_n = std::min<int32_t>(deep_ub, seq_cap - pos);
                    if (dmask) {
                        // Split ubatches at band-window edges: every ubatch is either fully sampled or fully prefill.
                        const uint8_t v0 = (*dmask)[(size_t) pos];
                        int32_t run = 1;
                        while (run < step_n && (*dmask)[(size_t) (pos + run)] == v0) ++run;
                        step_n = run;
                        if (!v0) {
                            // Forward-only prefill to reach the band: no Hessian callbacks, one output row.
                            cb_ctx.phase = CalCallbackContext::PHASE_OFF;
                            deep_batch.clear();
                            for (int32_t k = 0; k < step_n; ++k) {
                                const llama_token raw_tk = seq[(size_t) pos + (size_t) k];
                                const llama_token tk = (pos == 0) ? apply_sink_if_needed(k, raw_tk) : raw_tk;
                                deep_batch.add(tk, pos + k, 0, k + 1 == step_n);
                            }
                            const int prc = llama_process(lctx_deep, LLAMA_PROCESS_TYPE_DECODE, deep_batch.get());
                            cb_ctx.phase = CalCallbackContext::PHASE_COLLECT;
                            if (prc != 0 || cb_ctx.had_error) {
                                sum.error_msg = cb_ctx.had_error ? cb_ctx.error_msg : "depth prefill failed at pos " + std::to_string(pos);
                                llama_free(lctx_deep);
                                llama_model_free(model);
                                return sum;
                            }
                            pos += step_n;
                            sum.depth_prefill_tokens += (uint64_t) step_n;
                            continue;
                        }
                    }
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
                    if (dmask) sum.depth_sampled_tokens += (uint64_t) step_n;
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
                               (long long) opts.n_tokens, dt > 0.0 ? ((double) (total_toks - session_base_toks) / dt) : 0.0);
                        printf("[llama-amp-cal]   %s\n", split_str().c_str() + 3);
                        fflush(stdout);
                    }
                }
                ckpt_maybe(1u, (uint64_t) dseq_idx + 1u, dseq_idx + 1 < deep_seqs.size() && (int64_t) deep_toks < deep_target,   // every non-final deep boundary: at most ONE deep sequence is ever unsaved

                           dseq_idx + 1 < deep_seqs.size() ? (uint64_t) std::min<size_t>(deep_seqs[dseq_idx + 1].size(), (size_t) deep_ctx) : 0u);
                if (ckpt_fatal) { llama_free(lctx_deep); llama_model_free(model); return sum; }
            }
            sum.deep_ctx_achieved = max_depth_seen;
            // Release GPU accumulator pool before freeing lctx_deep / entering short top-up so lctx_cal sees full VRAM.
            if (!flush_and_check_gpu_acc(/*release=*/true, "end of deep pass")) {
                llama_free(lctx_deep);
                llama_model_free(model);
                return sum;
            }
            llama_free(lctx_deep);
            printf("[llama-amp-cal] Pass 1B deep summary: unique=%llu repeated=%llu max_depth=%d\n",
                   (unsigned long long) sum.deep_unique_tokens,
                   (unsigned long long) sum.deep_repeated_tokens,
                   sum.deep_ctx_achieved);
            if (depth_on) {
                printf("[llama-amp-cal] DEPTH-SAMPLE ENGAGED: band=%s docs=%u sampled=%llu prefill=%llu (Hessian tokens only from the band)\n",
                       amp_depth_schedule_str(opts.depth_sched).c_str(), sum.depth_docs_used,
                       (unsigned long long) sum.depth_sampled_tokens, (unsigned long long) sum.depth_prefill_tokens);
            }
            fflush(stdout);
            if ((int64_t) total_toks < opts.n_tokens && !short_docs.empty()) {
                printf("[llama-amp-cal] Unique deep sequences exhausted at %llu/%lld tokens; topping up via short/medium pass\n",
                       (unsigned long long) total_toks, (long long) opts.n_tokens);
                cur_phase = 2;
                if (!run_short_pass(opts.n_tokens, "short top-up after unique deep docs")) return sum;
            }
        } else if (depth_on) {
            // EXTREV-LONGCAL: never turn a depth-sampled run into a silent shallow one.
            llama_model_free(model);
            sum.error_msg = "--depth-sample: deep-context init failed (VRAM tight); lower -ngl / --vram-budget or the band end";
            return sum;
        } else {
            printf("[llama-amp-cal] WARNING: deep-context context init failed (VRAM tight); recovering missing tokens via short/medium pass\n");
            cur_phase = 2;
            if ((int64_t) total_toks < opts.n_tokens && !run_short_pass(opts.n_tokens, "fallback short top-up")) {
                return sum;
            }
        }
    } else if (resume_phase == 2 && (int64_t) total_toks < opts.n_tokens && !short_docs.empty()) {
        cur_phase = 2;   // resumed inside the top-up pass that follows the deep slice
        if (!run_short_pass(opts.n_tokens, "short top-up (resumed)")) return sum;
    }
    const double cal_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();
    sum.deep_tokens_processed = deep_toks;
    sum.cal_tokens_per_sec    = (cal_elapsed > 0.0) ? ((double) (total_toks - session_base_toks) / cal_elapsed) : 0.0;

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
        // Floor is half of the *achievable* deep context (capped by n_ctx_train and deep_wanted),
        // not half of an unreachable requested --deep-ctx (e.g., 100K on a 40K model or small token run).
        const int32_t raw_ctx_train = llama_model_n_ctx_train(model);
        const int32_t eff_ctx_train = (raw_ctx_train > 0) ? raw_ctx_train : opts.deep_ctx_len;
        const int32_t max_achievable_deep = std::max<int32_t>(1, (int32_t) std::min<int64_t>({
            (int64_t) opts.deep_ctx_len,
            (int64_t) eff_ctx_train,
            deep_wanted > 0 ? deep_wanted : (int64_t) opts.deep_ctx_len,
            131072LL }));
        const int32_t deep_depth_floor = std::max<int32_t>(1, max_achievable_deep / 2);
        if (want_deep && deep_wanted > 0 && !depth_on && sum.deep_ctx_achieved < deep_depth_floor)
            deg += "  - achieved deep-context depth " + std::to_string(sum.deep_ctx_achieved) + " is below required floor " + std::to_string(deep_depth_floor) + " (half of achievable " + std::to_string(max_achievable_deep) + ")\n";
        std::string hard;   // never authorised by --allow-degraded-cal: repeated evidence and missing deep evidence are different things
        if (opts.require_deep && deep_wanted > 0 && ((int64_t) deep_toks < deep_wanted || sum.deep_ctx_achieved < std::max<int32_t>(1, opts.deep_ctx_len / 2)))
            hard += "  - --require-deep: deep slice " + std::to_string((unsigned long long) deep_toks) + "/" + std::to_string((long long) deep_wanted) + " tokens at achieved depth " + std::to_string(sum.deep_ctx_achieved) + " (needs >= " + std::to_string(std::max<int32_t>(1, opts.deep_ctx_len / 2)) + ")\n";
        if (sum.self_gen_shortfall_tokens > 0)
            deg += "  - --self-gen produced " + std::to_string((unsigned long long) sum.self_gen_tokens_generated) + " of " + std::to_string((long long) opts.self_gen_tokens) + " requested tokens\n";
        if (!hard.empty()) { deg += hard; }
        if (!deg.empty()) {
            if (opts.allow_degraded_cal && hard.empty()) {
                evidence_degraded_override = true;   // publication is authorised, but the result stays FLAGGED degraded in its header
                printf("[llama-amp-cal] WARNING *** --allow-degraded-cal: calibration evidence is degraded (the output will carry the degraded flag) ***\n%s", deg.c_str());
            } else {
                // Do not throw the accumulated evidence away (hours of work): finish, write it as <out>.degraded, then fail.
                printf("[llama-amp-cal] ERROR: calibration evidence is degraded; the result will be written to '%s.degraded' and the run will fail:\n%s", opts.out_path.c_str(), deg.c_str());
                degraded_fail_msg = deg;
            }
        }
    }

    if (cb_ctx.weighting_active && cb_ctx.unmatched_weight_ops > 0) {
        printf("[llama-amp-cal] NOTE: %llu auxiliary op(s) had non-batch row counts and used uniform weighting\n",
               (unsigned long long) cb_ctx.unmatched_weight_ops);
    }

    // Flush and release all GPU-resident Hessian & gate-mass accumulators before terminal checkpoint & normalization.
    if (!flush_and_check_gpu_acc(/*release=*/true, "end of Pass 1")) {
        llama_model_free(model);
        return sum;
    }

    {
        const double since_last = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_ckpt_t).count();
        const bool need_terminal_ckpt = opts.run_probe || opts.ckpt_keep || !degraded_fail_msg.empty() ||
                                        sum.n_ckpts_written > 0 || ckpt_tok_every > 0 ||
                                        (opts.ckpt_every_sec > 0.0 && since_last >= opts.ckpt_every_sec);
        if (need_terminal_ckpt) {
            ckpt_maybe(3u, 0u, true);   // Pass 1 complete: save before normalisation and the probe (or degraded failure)
            if (ckpt_fatal) { llama_model_free(model); return sum; }
        }
    }

    if (!subset_flush_all(cb_ctx.groups, cb_ctx.n_threads)) {
        sum.error_msg = "HESSDOWN: rank-k update failed in the final flush";
        return sum;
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
        } else if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
            const size_t n_tri = (size_t) g.K * (size_t) (g.K + 1) / 2u;
            for (size_t si = 0; si < g.subset_ids.size(); ++si) {
                const double denom = expert_denom(g.subset_ids[si]);
                if (denom <= 0.0) continue;   // never routed: stays zero, counts say 0, readers refuse it
                if (g.subset_use_f64) {
                    const double inv = 1.0 / denom;
                    double * et = g.subset_triu_f64.data() + si * n_tri;
                    for (size_t i = 0; i < n_tri; ++i) et[i] *= inv;
                } else {
                    const float inv = (float) (1.0 / denom);
                    float * et = g.subset_triu_f32.data() + si * n_tri;
                    for (size_t i = 0; i < n_tri; ++i) et[i] *= inv;
                }
            }
            g.subset_buf.clear(); g.subset_buf.shrink_to_fit();
        }
        // Preserve raw unweighted routing hit counts separately from Kish effective sample counts n_eff!
        g.raw_expert_counts = g.expert_counts;
        // Store Kish effective sample count n_eff = (sum w)^2 / sum w^2 so weighted rare hits don't over-confidently bypass shrinkage!
        // Also persist exact sum(w) and sum(w^2) (v5 optional tail) for MoE groups so weighted token-slice merges stay exact.
        if (have_w_sums && have_w2_sums && !g.expert_counts.empty()) {
            if (g.kind != AMP_HESS_FULL_TRIU && g.kind != AMP_HESS_NONE &&
                cb_ctx.group_expert_w_sums[gi].size() == (size_t) g.n_experts &&
                cb_ctx.group_expert_w2_sums[gi].size() == (size_t) g.n_experts) {
                g.has_weight_sums = 1;
                g.expert_w_sum    = cb_ctx.group_expert_w_sums[gi];
                g.expert_w2_sum   = cb_ctx.group_expert_w2_sums[gi];
            }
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
    if (!reuse_hess) {
        for (const auto & g : cb_ctx.groups) {
            if (g.kind != AMP_HESS_MOE_PER_EXPERT_FULL || g.expert_triu_f64.empty()) continue;
            auto dg = expert_diag_from_triu_f64(g.expert_triu_f64.data(), g.K, g.n_experts);
            if (!dg.empty()) expert_diag_probe[g.group_id] = std::move(dg);
        }
    }
    bool probe_incomplete = false, probe_io_fatal = false, probe_journal_used = false;   // an incomplete probe table is never silent (see below)
    std::string probe_incomplete_why, probe_fatal_msg;
    struct QFlipSidecarRow { std::string name; int32_t layer_idx = -1; double q_flip = 0.0; };
    std::vector<QFlipSidecarRow> qflip_sidecar_rows;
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
        const int64_t req_pos_cap = std::clamp<int64_t>(opts.probe_max_positions, 1LL, 16384LL);
        const int64_t ram_pos_cap = (avail_probe_ram > 0)
            ? (int64_t) ((avail_probe_ram / 4u) / per_pos_bytes)
            : req_pos_cap;
        const int64_t max_probe_pos = std::min<int64_t>(req_pos_cap, ram_pos_cap);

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
        const bool deep_probe_on = depth_on && opts.depth_probe;
        const std::vector<llama_token> * long_doc = nullptr;
        if (mixed_probe && opts.probe_long_ctx <= llama_model_n_ctx_train(model)) {
            if (!probe_file_tokens.empty()) {
                for (auto it = probe_file_docs.rbegin(); it != probe_file_docs.rend(); ++it) {
                    if (it->size() >= (size_t) opts.probe_long_ctx) {
                        long_doc = &(*it);
                        break;
                    }
                }
            } else {
                // Prefer held-out deep_docs (tail first) or the end of short_docs rather than docs[0]
                // so the long probe window avoids overlapping Pass-1's primary prefix pool.
                for (auto it = deep_docs.rbegin(); it != deep_docs.rend(); ++it) {
                    if (it->size() >= (size_t) opts.probe_long_ctx) {
                        long_doc = &(*it);
                        break;
                    }
                }
                if (!long_doc) {
                    for (auto it = short_docs.rbegin(); it != short_docs.rend(); ++it) {
                        if (it->size() >= (size_t) opts.probe_long_ctx) {
                            long_doc = &(*it);
                            break;
                        }
                    }
                }
            }
        }
        AmpProbeSchedule probe_sched;
        if (opts.tmask) {
            // With --tmask: only chunks that hold model-written positions, and only those positions are scored.
            const std::vector<uint8_t> pool_lmask = amp_tmask_logit_mask(probe_file_tokens.empty() ? tokens_tgt : probe_file_tgt);
            candidate_starts = amp_tmask_probe_chunk_starts(probe_pool_off, probe_pool_len, p_chunk, p_chunks, pool_lmask);
            probe_sched = amp_plan_probe_schedule_masked(
                candidate_starts, p_chunk, ppool_end, std::max<int32_t>(1, opts.probe_stride), max_probe_pos, pool_lmask);
            printf("[llama-amp-cal] TMASK probe: %zu chunk(s), %lld model-written position(s) scored (pool %zu tokens, %llu targets)\n",
                   probe_sched.chunk_starts.size(), (long long) probe_sched.total_positions, probe_pool_len,
                   (unsigned long long) amp_tmask_count(pool_lmask, probe_pool_off, probe_pool_len));
            fflush(stdout);
        } else {
            probe_sched = amp_plan_probe_schedule(
                candidate_starts, p_chunk, ppool_end, std::max<int32_t>(1, opts.probe_stride), max_probe_pos,
                long_doc ? opts.probe_long_ctx : 0, opts.probe_long_frac);
        }
        const int32_t long_len = probe_sched.long_positions.empty() ? 0 : opts.probe_long_ctx;
        if (mixed_probe) {
            printf("[llama-amp-cal] probe context: %zu/%lld positions at T=%d, short T=%d%s\n",
                   probe_sched.long_positions.size(), (long long) probe_sched.total_positions, long_len, p_chunk,
                   long_len ? "" : " (short only)");
        }
        if (opts.tmask && !deep_probe_on && max_probe_pos >= 1 && probe_sched.total_positions <= 0) {
            llama_model_free(model);
            sum.error_msg = "--tmask: the probe pool has no model-written positions in any probe chunk";
            return sum;
        }
        if (!deep_probe_on && (max_probe_pos < 1 || probe_sched.total_positions <= 0)) {
            llama_model_free(model);
            sum.error_msg = "Pass-2 probe schedule is empty (RAM-derived position budget=" +
                            std::to_string((long long) max_probe_pos) + "; pass --no-probe to calibrate without probes)";
            return sum;
        }

        ProbeResolveCtx probe_res;
        probe_res.allowed_names = &gguf_tensor_names;
        probe_res.model         = model;

        // Deep probe: contiguous scored spans placed inside the depth band of long docs. Each doc is
        // prefilled once with clean weights and its state is snapshotted; every probe pass restores the snapshot and
        // runs only the scored span, so the perturbed tensor acts at real depth (prefix KV/state stays clean).
        const std::vector<std::vector<llama_token>> & dprobe_src = (deep_probe_on && !probe_file_docs.empty()) ? probe_file_docs : deep_docs;
        // With --tmask the deep probe scores only model-written positions of its docs.
        const std::vector<std::vector<uint8_t>> & dprobe_tgt = (&dprobe_src == &probe_file_docs) ? probe_file_docs_tgt : deep_docs_tgt;
        if (deep_probe_on && opts.tmask && dprobe_tgt.size() != dprobe_src.size()) {
            llama_model_free(model);
            sum.error_msg = "--depth-sample with --tmask: deep probe docs have no target flags";
            return sum;
        }
        std::vector<AmpDepthPlanEntry> dprobe_plan;
        int32_t dprobe_stride = std::max<int32_t>(1, opts.probe_stride);
        int32_t dprobe_ctx    = p_chunk;
        if (deep_probe_on) {
            const int32_t ctx_train = llama_model_n_ctx_train(model);
            const int64_t len_cap   = std::min<int64_t>(131072, ctx_train > 0 ? (int64_t) ctx_train : 131072);
            std::vector<size_t> lens;
            for (const auto & d : dprobe_src) lens.push_back((size_t) std::min<int64_t>((int64_t) d.size(), len_cap));
            const int32_t n_docs_cap = std::max<int32_t>(1, opts.depth_probe_docs);
            const int64_t budget = std::min<int64_t>(opts.probe_tokens, (int64_t) n_docs_cap * (int64_t) std::max<int32_t>(p_chunk, opts.depth_probe_span));
            dprobe_plan = amp_plan_depth_windows(lens, p_chunk, opts.depth_sched, budget, /*contiguous=*/true, (size_t) n_docs_cap);
            if (max_probe_pos < 1) {
                llama_model_free(model);
                sum.error_msg = "--depth-sample probe: no room for any probe position (host RAM too low); use --depth-no-probe";
                return sum;
            }
            // Each doc scores ceil(span_doc / stride) positions (apos == span_beg always scores): keep the total <= max_probe_pos.
            if ((int64_t) dprobe_plan.size() > (int64_t) max_probe_pos) dprobe_plan.resize((size_t) max_probe_pos);
            auto scored_positions = [&](int32_t stride) -> int64_t {
                int64_t n = 0;
                for (const auto & e : dprobe_plan) {
                    const int64_t sp = (int64_t) e.starts.size() * p_chunk;
                    n += (sp + stride - 1) / stride;
                }
                return n;
            };
            const int64_t span_toks = amp_depth_plan_tokens(dprobe_plan, p_chunk);
            int32_t max_doc_span = 1;
            for (const auto & e : dprobe_plan) max_doc_span = std::max<int32_t>(max_doc_span, (int32_t) e.starts.size() * p_chunk);
            // At stride == max_doc_span every doc scores exactly 1 position, and docs <= max_probe_pos: the loop ends.
            while (dprobe_stride < max_doc_span && scored_positions(dprobe_stride) > (int64_t) max_probe_pos) ++dprobe_stride;
            for (const auto & e : dprobe_plan) dprobe_ctx = std::max<int32_t>(dprobe_ctx, e.starts.back() + p_chunk + 1);
            printf("[llama-amp-cal] DEPTH-PROBE plan: band=%s source=%s | docs=%zu span=%lld tok stride=%d ctx=%d\n",
                   amp_depth_schedule_str(opts.depth_sched).c_str(),
                   (&dprobe_src == &probe_file_docs) ? "--probe-file docs" : "calibration deep docs (in-sample; pass --probe-file for held-out)",
                   dprobe_plan.size(), (long long) span_toks, dprobe_stride, dprobe_ctx);
            if (dprobe_plan.empty()) {
                llama_model_free(model);
                sum.error_msg = "--depth-sample probe: no probe document reaches the band (use --depth-no-probe or longer --probe-file docs)";
                return sum;
            }
        }

        // Pack up to 16 probe chunks per ubatch on GPU when not using deep_probe_on (1 chunk/ubatch on CPU or AMP_CAL_PROBE_PACK=1),
        // with restore-guarded op_offload (weights are restored by RAII guards; moe_cache_mode=OFF avoids stale copies).
        int32_t probe_pack = 1;
        if (!deep_probe_on && !opts.cpu_only) {
            const char * env_pack = std::getenv("AMP_CAL_PROBE_PACK");
            // Recurrent/hybrid models (delta-net/SSM layers) evaluate a 16-sequence pack far slower than 16 single
            // sequences (27B hybrid: one packed baseline evaluation > 7 min, unpacked ~10 s), so they stay unpacked.
            const bool recurrent = llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
            if ((!env_pack || std::strcmp(env_pack, "1") != 0) && (!recurrent || (env_pack && std::strcmp(env_pack, "force") == 0))) {
                const int32_t max_by_ub = std::max<int32_t>(1, 4096 / std::max<int32_t>(1, p_chunk));
                probe_pack = std::clamp<int32_t>((int32_t) probe_sched.chunk_starts.size(), 1, std::min(16, max_by_ub));
            }
        }
        const bool probe_op_offload = !deep_probe_on && !opts.cpu_only && (std::getenv("AMP_CAL_PROBE_NO_OP_OFFLOAD") == nullptr);
        auto make_probe_ctx = [&](int32_t pack) -> llama_context * {
            llama_context_params pparams = llama_context_default_params();
            pparams.n_seq_max         = (uint32_t) std::max<int32_t>(1, pack);
            pparams.n_ctx             = (uint32_t) (deep_probe_on ? dprobe_ctx : (p_chunk * std::max<int32_t>(1, pack)));
            if (long_len > 0) {
                pparams.kv_unified = pack > 1;
                pparams.n_ctx = std::max(pparams.n_ctx, (uint32_t) long_len);
            }
            pparams.n_batch           = (uint32_t) (p_chunk * std::max<int32_t>(1, pack));
            pparams.n_ubatch          = (uint32_t) (p_chunk * std::max<int32_t>(1, pack));
            pparams.n_threads         = cb_ctx.n_threads;
            pparams.n_threads_batch   = cb_ctx.n_threads;
            pparams.op_offload        = probe_op_offload;
            pparams.moe_cache_size    = SIZE_MAX;
            pparams.moe_cache_mode    = LLAMA_MOE_CACHE_MODE_OFF;
            pparams.cb_eval           = probe_resolve_callback;
            pparams.cb_eval_user_data = &probe_res;
            return llama_init_from_model(model, pparams);
        };

        llama_context * lctx_probe = make_probe_ctx(probe_pack);
        if (!lctx_probe && probe_pack > 1) {
            probe_pack = 1;
            lctx_probe = make_probe_ctx(1);
        }
        if (!lctx_probe) {
            llama_model_free(model);
            sum.error_msg = deep_probe_on
                ? "--depth-sample probe: llama_init_from_model failed for n_ctx=" + std::to_string(dprobe_ctx) +
                  " (lower the band end, -ngl, or use --depth-no-probe)"
                : "llama_init_from_model failed for Pass-2 probe context (pass --no-probe to calibrate without probes)";
            return sum;
        }
        {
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
                std::vector<double>  pos_q_flips;
                if ((kld_out || diag_out) && refs_in) {
                    pos_klds.reserve(refs_in->size());
                    pos_weights.reserve(refs_in->size());
                }
                if (diag_out && refs_in) {
                    pos_p_top.reserve(refs_in->size());
                    pos_same_top.reserve(refs_in->size());
                    pos_q_flips.reserve(refs_in->size());
                }
                size_t ref_idx = 0;
                size_t ci = 0;
                int32_t long_off = 0;
                size_t next_long = 0;
                while (ci < probe_sched.chunk_starts.size() || long_off < long_len) {
                    const bool continuous = ci == probe_sched.chunk_starts.size();
                    if (!continuous || long_off == 0) llama_memory_clear(llama_get_memory(lctx_probe), true);
                    pbatch.clear();
                    std::vector<std::pair<int32_t, llama_token>> scored_pos;
                    int32_t seq_in_pack = 0;
                    int32_t batch_tok_idx = 0;
                    while (ci < probe_sched.chunk_starts.size() && seq_in_pack < probe_pack) {
                        const size_t start = probe_sched.chunk_starts[ci];
                        const std::vector<int32_t> & cpos = probe_sched.chunk_positions[ci];
                        ++ci;
                        const int32_t cur_len = (int32_t) std::min<size_t>((size_t) p_chunk, (ppool_end > start) ? (ppool_end - start) : 0u);
                        if (cur_len < 4 || cpos.empty()) continue;
                        size_t cpos_idx = 0;
                        for (int32_t k = 0; k < cur_len; ++k) {
                            bool score = false;
                            if (cpos_idx < cpos.size() && cpos[cpos_idx] == k) {
                                score = true;
                                ++cpos_idx;
                            }
                            const llama_token tk = apply_sink_if_needed(k, ppool[start + (size_t) k]);
                            pbatch.add(tk, k, seq_in_pack, /*output=*/score);
                            if (score) {
                                const llama_token target_tk = (k + 1 < cur_len)
                                    ? ppool[start + (size_t) (k + 1)]
                                    : ((start + (size_t) cur_len < ppool_end) ? ppool[start + (size_t) cur_len] : -1);
                                scored_pos.push_back({ batch_tok_idx, target_tk });
                            }
                            ++batch_tok_idx;
                        }
                        ++seq_in_pack;
                    }
                    if (continuous) {
                        // Replay the prefix with the perturbed weights so cached keys and values also carry the perturbation.
                        const int32_t end = long_off + std::min(p_chunk, long_len - long_off);
                        const size_t start = long_doc->size() - long_len;
                        for (int32_t k = long_off; k < end; ++k) {
                            const bool score = next_long < probe_sched.long_positions.size() && probe_sched.long_positions[next_long] == k;
                            pbatch.add(apply_sink_if_needed(k, (*long_doc)[start + k]), k, 0, score);
                            if (score) {
                                scored_pos.push_back({ k - long_off, k + 1 < long_len ? (*long_doc)[start + k + 1] : -1 });
                                ++next_long;
                            }
                        }
                        long_off = end;
                    } else if (scored_pos.empty()) continue;
                    if (llama_process(lctx_probe, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()) != 0) return false;
                    const bool need_ent = (probe_ent_w > 1.0 + 1e-6);
                    for (const auto & sp_entry : scored_pos) {
                        const float * logits = llama_get_logits_ith(lctx_probe, sp_entry.first);
                        if (!logits) return false;
                        for (int vi = 0; vi < n_vocab; ++vi) if (!std::isfinite(logits[vi])) return false;   // a broken forward is a failed pass, never a measurement
                        if (refs_out) {
                            ProbePosExact ref;
                            build_exact_ref(logits, n_vocab, opts.probe_metric, probe_sp, ref, need_ent,
                                            opts.compute_q_flip, &opts.flip_margin_gate);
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
                                if (opts.compute_q_flip) {
                                    pos_q_flips.push_back(amp_eval_probe_q_flip(logits, (int32_t) n_vocab, (*refs_in)[ref_idx].flip_ref));
                                }
                            }
                        }
                        ++ref_idx;
                    }
                }
                if (refs_in && ref_idx != refs_in->size()) return false;   // every scored position of the reference must have been evaluated
                if (refs_out && refs_out->empty()) return false;
                if (kld_out) {
                    if (opts.probe_raw_mean || opts.probe_metric == AMP_PROBE_KL_P999) {
                        *kld_out = (w_sum > 0.0) ? (kld_sum / w_sum) : 0.0;
                    } else {
                        *kld_out = amp_weighted_winsorized_mean(pos_klds, pos_weights, 0.99);
                    }
                }
                if (diag_out && refs_in) {
                    *diag_out = amp_compute_kld_diag(pos_klds, pos_p_top, pos_same_top,
                                                     opts.compute_q_flip ? &pos_q_flips : nullptr);
                }
                return true;
            };

            // EXTREV-LONGCAL: clean-weight state snapshot at the first scored position of each planned doc.
            std::vector<std::vector<uint8_t>> dprobe_snaps;
            if (deep_probe_on) {
                uint64_t snap_bytes = 0;
                const uint64_t snap_cap = get_available_host_ram_bytes() / 4u;
                for (size_t di = 0; di < dprobe_plan.size(); ++di) {
                    const auto & doc = dprobe_src[dprobe_plan[di].doc];
                    const int32_t first = dprobe_plan[di].starts.front();
                    llama_memory_clear(llama_get_memory(lctx_probe), true);
                    bool ok = true;
                    for (int32_t pos = 0; pos < first && ok; pos += p_chunk) {
                        const int32_t cur = std::min<int32_t>(p_chunk, first - pos);
                        pbatch.clear();
                        for (int32_t k = 0; k < cur; ++k) {
                            const llama_token tk = (pos == 0) ? apply_sink_if_needed(k, doc[(size_t) (pos + k)]) : doc[(size_t) (pos + k)];
                            pbatch.add(tk, pos + k, 0, k + 1 == cur);
                        }
                        ok = (llama_process(lctx_probe, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()) == 0);
                    }
                    std::vector<uint8_t> snap;
                    const size_t snap_sz = ok ? llama_state_seq_get_size(lctx_probe, 0) : 0;
                    if (ok && snap_cap > 0 && snap_bytes + snap_sz > snap_cap) {
                        printf("[llama-amp-cal] DEPTH-PROBE WARNING: state snapshots would exceed 25%% of free RAM (%.2f GiB); "
                               "using %zu of %zu docs\n", (double) snap_cap / 1073741824.0, di, dprobe_plan.size());
                        dprobe_plan.resize(di);
                        break;
                    }
                    if (ok) {
                        snap.resize(snap_sz);
                        ok = !snap.empty() && llama_state_seq_get_data(lctx_probe, snap.data(), snap.size(), 0) == snap.size();
                    }
                    if (!ok) {
                        llama_free(lctx_probe);
                        llama_model_free(model);
                        sum.error_msg = "--depth-sample probe: prefill/snapshot failed for probe doc " + std::to_string(di);
                        return sum;
                    }
                    snap_bytes += snap.size();
                    dprobe_snaps.push_back(std::move(snap));
                }
                if (dprobe_snaps.empty()) {
                    llama_free(lctx_probe);
                    llama_model_free(model);
                    sum.error_msg = "--depth-sample probe: not enough host RAM for even one deep state snapshot";
                    return sum;
                }
                printf("[llama-amp-cal] DEPTH-PROBE ENGAGED: %zu doc snapshot(s), %.2f GiB host RAM, first scored depth %d\n",
                       dprobe_snaps.size(), (double) snap_bytes / 1073741824.0, dprobe_plan.front().starts.front());
                fflush(stdout);
            }

            // Same scoring as run_probe_pass, on the deep spans (old lambda untouched so the OFF path is unchanged).
            auto run_probe_pass_deep = [&](std::vector<ProbePosExact> * refs_out,
                                           const std::vector<ProbePosExact> * refs_in,
                                           double * kld_out,
                                           AmpProbeDiagMetrics * diag_out = nullptr) -> bool {
                double kld_sum = 0.0;
                double w_sum   = 0.0;
                std::vector<double>  pos_klds;
                std::vector<double>  pos_weights;
                std::vector<float>   pos_p_top;
                std::vector<uint8_t> pos_same_top;
                std::vector<double>  pos_q_flips;
                size_t ref_idx = 0;
                const bool need_ent = (probe_ent_w > 1.0 + 1e-6);
                for (size_t di = 0; di < dprobe_snaps.size(); ++di) {
                    const auto & e   = dprobe_plan[di];
                    const auto & doc = dprobe_src[e.doc];
                    llama_memory_clear(llama_get_memory(lctx_probe), true);
                    const auto & snap = dprobe_snaps[di];
                    if (llama_state_seq_set_data(lctx_probe, snap.data(), snap.size(), 0) != snap.size()) return false;
                    const int32_t span_beg = e.starts.front();
                    const int32_t span_end = e.starts.back() + p_chunk;
                    const std::vector<uint8_t> * dtgt = opts.tmask ? &dprobe_tgt[e.doc] : nullptr;
                    int64_t last_scored = INT64_MIN / 2;
                    for (int32_t cpos = span_beg; cpos < span_end; cpos += p_chunk) {
                        const int32_t cur = std::min<int32_t>(p_chunk, span_end - cpos);
                        pbatch.clear();
                        std::vector<std::pair<int32_t, llama_token>> scored_pos;
                        for (int32_t k = 0; k < cur; ++k) {
                            const int32_t apos = cpos + k;
                            // tmask: logits at apos score only if token apos+1 is model-written, thinned to >= stride apart.
                            const bool score = dtgt
                                ? ((size_t) apos + 1 < dtgt->size() && (*dtgt)[(size_t) apos + 1] != 0 &&
                                   (int64_t) apos - last_scored >= dprobe_stride)
                                : (((apos - span_beg) % dprobe_stride) == 0);
                            if (score) last_scored = apos;
                            const llama_token tk = (apos == 0) ? apply_sink_if_needed(0, doc[0]) : doc[(size_t) apos];
                            pbatch.add(tk, apos, 0, score);
                            if (score) {
                                const llama_token target_tk = ((size_t) apos + 1 < doc.size()) ? doc[(size_t) apos + 1] : -1;
                                scored_pos.push_back({ k, target_tk });
                            }
                        }
                        if (llama_process(lctx_probe, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()) != 0) return false;
                        for (const auto & sp_entry : scored_pos) {
                            const float * logits = llama_get_logits_ith(lctx_probe, sp_entry.first);
                            if (!logits) return false;
                            if (refs_out) {
                                ProbePosExact ref;
                                build_exact_ref(logits, n_vocab, opts.probe_metric, probe_sp, ref, need_ent,
                                                opts.compute_q_flip, &opts.flip_margin_gate);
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
                                pos_klds.push_back(mval);
                                pos_weights.push_back(pw);
                                if (diag_out) {
                                    pos_p_top.push_back((*refs_in)[ref_idx].base_p_top);
                                    pos_same_top.push_back(q_top == (*refs_in)[ref_idx].base_top ? 1u : 0u);
                                    if (opts.compute_q_flip) {
                                        pos_q_flips.push_back(amp_eval_probe_q_flip(logits, (int32_t) n_vocab, (*refs_in)[ref_idx].flip_ref));
                                    }
                                }
                            }
                            ++ref_idx;
                        }
                    }
                }
                if (refs_out) sum.depth_probe_positions = refs_out->size();
                if (kld_out) {
                    // P1-3: match run_probe_pass 99% winsorization estimator parity
                    if (opts.probe_raw_mean || opts.probe_metric == AMP_PROBE_KL_P999) {
                        *kld_out = (w_sum > 0.0) ? (kld_sum / w_sum) : 0.0;
                    } else {
                        *kld_out = amp_weighted_winsorized_mean(pos_klds, pos_weights, 0.99);
                    }
                }
                if (diag_out && refs_in) {
                    *diag_out = amp_compute_kld_diag(pos_klds, pos_p_top, pos_same_top,
                                                     opts.compute_q_flip ? &pos_q_flips : nullptr);
                }
                return true;
            };
            auto run_probe_dispatch = [&](std::vector<ProbePosExact> * refs_out,
                                          const std::vector<ProbePosExact> * refs_in,
                                          double * kld_out,
                                          AmpProbeDiagMetrics * diag_out = nullptr) -> bool {
                return deep_probe_on ? run_probe_pass_deep(refs_out, refs_in, kld_out, diag_out)
                                     : run_probe_pass(refs_out, refs_in, kld_out, diag_out);
            };

            std::vector<ProbePosExact> base_refs;
            double unpert_kld = 0.0;
            bool repeat_ok = true;
            AmpProbeDiagMetrics base_diag;
            // Re-resolve live weight pointers from Pass 2's own lctx_probe during baseline pass
            probe_res.active = true;
            const bool base_ok = run_probe_dispatch(&base_refs, nullptr, nullptr) && !base_refs.empty();
            probe_res.active = false;
            if (!base_ok) {
                llama_free(lctx_probe);
                llama_model_free(model);
                sum.error_msg = "Pass-2 baseline probe forward pass failed (pass --no-probe to calibrate without probes)";
                return sum;
            }
            {
                // Measure unperturbed repeatability noise floor (rejects noisy probes indistinguishable from floor).
                if (!run_probe_dispatch(nullptr, &base_refs, &unpert_kld, &base_diag) || !std::isfinite(unpert_kld) || std::getenv("AMP_CAL_TEST_FAIL_REPEAT")) {
                    repeat_ok = false;
                    unpert_kld = 0.0;
                    probe_incomplete = true; probe_incomplete_why = "the repeatability (noise floor) measurement failed: no valid baseline";
                }
                if (repeat_ok && (int64_t) base_refs.size() != probe_sched.total_positions) {   // the reference must cover exactly the planned positions
                    repeat_ok = false; probe_incomplete = true;
                    probe_incomplete_why = "the reference holds " + std::to_string(base_refs.size()) + " positions, the schedule planned " + std::to_string((long long) probe_sched.total_positions);
                }
                double noise_floor = (unpert_kld > 1e-9) ? (3.0 * unpert_kld) : 0.0;

                // Select candidate non-embedding, non-structural calibratable weights backed by Pass-2 WEIGHTS buffers
                // (supports BF16, F16, F32, Q8_0, NVFP4, MXFP4, and any type with to_float + from_float_ref).
                const auto & live_map = probe_res.live_weights;
                std::vector<size_t> cand_indices;
                size_t expected_cands = 0; std::vector<std::string> expected_names;
                for (size_t ti = 0; ti < meta.topology.tensors.size(); ++ti) {
                    const auto & tr = meta.topology.tensors[ti];
                    if (tr.role_flags & (AMP_ROLE_EMBED | AMP_ROLE_STRUCTURAL)) continue;
                    if (opts.cal_layer_min >= 0) {
                        const bool in_range = (tr.layer_idx >= 0)
                            ? (tr.layer_idx >= opts.cal_layer_min && tr.layer_idx <= opts.cal_layer_max)
                            : (opts.cal_layer_min == 0);
                        if (!in_range) continue;
                    }
                    if (amp_type_is_calibratable_weight((int32_t) tr.ggml_type)) { ++expected_cands; expected_names.push_back(tr.name); }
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
                std::unordered_set<size_t> stratified_keep;
                size_t step = 1;
                size_t n_planned_probes = total_cands;
                if (opts.probe_stratified && opts.probe_max_count > 0 && total_cands > (size_t) opts.probe_max_count) {
                    const std::vector<size_t> picked = amp_select_stratified_probe_indices(
                        meta.topology.tensors, cand_indices, opts.probe_bands, opts.probe_max_count);
                    stratified_keep.insert(picked.begin(), picked.end());
                    n_planned_probes = stratified_keep.size();
                } else {
                    step = (opts.probe_max_count > 0 && total_cands > (size_t) opts.probe_max_count)
                        ? std::max<size_t>(1, (total_cands + (size_t) opts.probe_max_count - 1) / (size_t) opts.probe_max_count) // ceiling: 100 candidates, max 60 -> stride 2, never above the cap
                        : 1;
                    n_planned_probes = (total_cands + step - 1) / step;
                }
                auto cand_is_selected = [&](size_t idx) -> bool {
                    if (!stratified_keep.empty()) return stratified_keep.count(cand_indices[idx]) != 0u;
                    return (idx % step) == 0;
                };

                if (probe_res.n_via_copy > 0) {
                    printf("[llama-amp-cal] probe: %zu host-resident weight(s) run on the GPU through per-evaluation copies; they are probed on the host weight\n", probe_res.n_via_copy);
                }
                printf("[llama-amp-cal] Probing sensitivity (metric=%s%s) on %zu/%zu tensors (%zu positions, %llu p90, "
                       "rel_mse=%.4f, noise_floor=%.2e, base_trim1=%.2e)...\n",
                       probe_metric_name(opts.probe_metric),
                       !stratified_keep.empty() ? ", stratified" : "",
                       n_planned_probes, total_cands, base_refs.size(),
                       (unsigned long long) base_diag.n_p90,
                       opts.probe_rel_mse, noise_floor, base_diag.trim1_kld);

                std::vector<uint8_t> clean_bytes, noisy_bytes;
                ProbeJournal pj;
                size_t resumed_probes = 0, n_sched = 0, n_failed = 0, n_repacked = 0;
                if (!repeat_ok) cand_indices.clear();   // no valid baseline: nothing is measured, the journal is neither opened nor changed
                if (opts.ckpt_enable && repeat_ok) {
                    // identity of everything that determines what is measured (see ProbeJournal): streamed SHA-256
                    Sha256 jk;
                    jk.update_str("probe-journal-v5"); jk.update(meta.model_sha256.data(), 32); jk.update(meta.ple_sha256.data(), 32);
                    {   // the plan minus the free-VRAM split fractions (they move with other jobs; the actual layer placement stays in the plan)
                        std::string pj_plan = plan_cached; const size_t ts = pj_plan.find(";tsplit="); if (ts != std::string::npos) pj_plan.erase(ts);
                        jk.update_str(pj_plan);
                    }
                    jk.update_str(cfg_string());
                    jk.update_pod(opts.probe_long_ctx);
                    jk.update_pod(opts.probe_long_frac);
                    jk.update_pod(long_len);
                    // P1-4: include deep-probe settings & plan in ProbeJournal identity hash
                    const uint8_t dp_on_b = deep_probe_on ? 1u : 0u;
                    const uint8_t ds_en_b = opts.depth_sched.enabled ? 1u : 0u;
                    jk.update_pod(dp_on_b);
                    jk.update_pod(ds_en_b);
                    jk.update_pod(opts.depth_sched.min_pos);
                    jk.update_pod(opts.depth_sched.max_pos);
                    if (deep_probe_on) {
                        jk.update_pod(dprobe_stride);
                        for (const auto & dp_e : dprobe_plan) {
                            const uint64_t doc_u = (uint64_t) dp_e.doc;
                            jk.update_pod(doc_u);
                            const uint64_t ns_u = (uint64_t) dp_e.starts.size();
                            jk.update_pod(ns_u);
                            if (!dp_e.starts.empty()) jk.update(dp_e.starts.data(), dp_e.starts.size() * sizeof(int32_t));
                        }
                    }
                    if (long_len > 0) {
                        jk.update(long_doc->data() + long_doc->size() - long_len, long_len * sizeof(llama_token));
                        jk.update(probe_sched.long_positions.data(), probe_sched.long_positions.size() * sizeof(int32_t));
                    }
                    jk.update(corpus_sha.data(), 32);
                    {   // every setting that changes what a probe measures (strength, metric, mean mode, sampler, weights, schedule size), length-prefixed text
                        char kb[640];
                        std::snprintf(kb, sizeof(kb), "metric=%d;rel_mse=%.17g;tokens=%lld;chunk=%d;stride=%d;max=%d;raw_mean=%d;sampler=%d,%.17g,%.17g,%.17g;sw=%.17g;ew=%.17g,%.17g;pos=%lld;refs=%zu;probefile=%d;vocab=%d;extra_bufts=%d",
                                      (int) opts.probe_metric, opts.probe_rel_mse, (long long) opts.probe_tokens, (int) opts.probe_chunk, (int) opts.probe_stride, (int) opts.probe_max_count, (int) opts.probe_raw_mean,
                                      (int) opts.sampler_top_k, opts.sampler_temp, opts.sampler_top_p, opts.sampler_min_p, opts.structural_token_weight, opts.high_entropy_weight, opts.high_entropy_nats,
                                      (long long) probe_sched.total_positions, base_refs.size(), (int) !opts.probe_text_path.empty(), n_vocab, (int) mparams.use_extra_bufts);
                        const uint64_t kl = std::strlen(kb); jk.update(&kl, sizeof(kl)); jk.update_str(kb);
                        if (opts.probe_diff_mult > 1.0) {
                            char db[64]; std::snprintf(db, sizeof(db), "diff_mult=%.17g", opts.probe_diff_mult);
                            const uint64_t dl = std::strlen(db); jk.update(&dl, sizeof(dl)); jk.update_str(db);
                        }
                    }
                    for (size_t ci = 0; ci < probe_sched.chunk_starts.size(); ++ci) {   // the actual probe tokens and scored positions of every chunk
                        const size_t st = probe_sched.chunk_starts[ci];
                        const size_t en = std::min(ppool.size(), st + (size_t) p_chunk);
                        const uint64_t hdr[2] = { (uint64_t) st, (uint64_t) probe_sched.chunk_positions[ci].size() }; jk.update(hdr, sizeof(hdr));
                        if (en > st) jk.update(ppool.data() + st, (en - st) * sizeof(llama_token));
                        if (!probe_sched.chunk_positions[ci].empty()) jk.update(probe_sched.chunk_positions[ci].data(), probe_sched.chunk_positions[ci].size() * sizeof(int32_t));
                    }
                    for (size_t gi = 0; gi < cb_ctx.groups.size(); ++gi) {   // group identity and the ordinary Hessian diagonals that drive the perturbations
                        const auto & g = cb_ctx.groups[gi];
                        const uint64_t gh[5] = { (uint64_t) gi, (uint64_t) g.kind, (uint64_t) g.K, (uint64_t) g.n_experts, (uint64_t) g.diag_f64.size() }; jk.update(gh, sizeof(gh));
                        if (!g.diag_f64.empty()) jk.update(g.diag_f64.data(), g.diag_f64.size() * sizeof(double));
                    }
                    {   // the reference distributions every measurement is a divergence AGAINST, for EVERY metric (no waiver: a different reference is different evidence)
                        Sha256 rh;
                        for (const auto & r : base_refs) {
                            if (!r.logp_f32.empty()) rh.update(r.logp_f32.data(), r.logp_f32.size() * sizeof(float));
                            if (!r.p999_ids.empty()) rh.update(r.p999_ids.data(), r.p999_ids.size() * sizeof(int32_t));
                            if (!r.p999_probs.empty()) rh.update(r.p999_probs.data(), r.p999_probs.size() * sizeof(float));
                            rh.update(&r.top50.n, sizeof(int)); if (r.top50.n > 0) { rh.update(r.top50.id, (size_t) r.top50.n * sizeof(int)); rh.update(r.top50.lp, (size_t) r.top50.n * sizeof(float)); }
                            rh.update(&r.top100.n, sizeof(int)); if (r.top100.n > 0) { rh.update(r.top100.id, (size_t) r.top100.n * sizeof(int)); rh.update(r.top100.lp, (size_t) r.top100.n * sizeof(float)); }
                            rh.update(&r.sdist.n, sizeof(int)); if (r.sdist.n > 0) { rh.update(r.sdist.id, (size_t) r.sdist.n * sizeof(int)); rh.update(r.sdist.p, (size_t) r.sdist.n * sizeof(double)); }
                            rh.update(&r.p999_tail, sizeof(double)); rh.update(&r.entropy, sizeof(double)); rh.update(&r.base_top, sizeof(int32_t)); rh.update(&r.base_p_top, sizeof(float));
                        }
                        const auto rd = rh.finish(); jk.update(rd.data(), rd.size());
                    }
                    for (const auto & kv : expert_diag_probe) { const uint64_t gid = kv.first; jk.update(&gid, sizeof(gid)); jk.update(kv.second.data(), kv.second.size() * sizeof(double)); }   // per-expert diagonals
                    for (size_t ci = 0; ci < probe_sched.chunk_starts.size(); ++ci) {   // the TARGET token of every scored position (also the one just beyond the chunk): it decides structural weights
                        const size_t st = probe_sched.chunk_starts[ci];
                        const int32_t cl = (int32_t) std::min<size_t>((size_t) p_chunk, (ppool_end > st) ? (ppool_end - st) : 0u);
                        for (int32_t k : probe_sched.chunk_positions[ci]) {
                            const int32_t tk = (k + 1 < cl) ? (int32_t) ppool[st + (size_t) (k + 1)] : ((st + (size_t) cl < ppool_end) ? (int32_t) ppool[st + (size_t) cl] : -1);
                            jk.update(&tk, sizeof(tk));
                        }
                    }
                    if (reuse_hess) jk.update(reuse_reader.meta_toc_sha256().data(), 32);   // the source calibration
                    if (std::getenv("AMP_CAL_PROBE_NO_TILT") != nullptr) jk.update_str("probe-no-tilt-v1");
                    if (opts.compute_q_flip) {
                        jk.update_str("qflip-v1:");
                        jk.update(&opts.flip_margin_gate.sigma0, sizeof(opts.flip_margin_gate.sigma0));
                        jk.update(&opts.flip_margin_gate.nu, sizeof(opts.flip_margin_gate.nu));
                        jk.update(&opts.flip_margin_gate.p_lo, sizeof(opts.flip_margin_gate.p_lo));
                        jk.update(&opts.flip_margin_gate.p_hi, sizeof(opts.flip_margin_gate.p_hi));
                        jk.update(&opts.flip_margin_gate.top_k, sizeof(opts.flip_margin_gate.top_k));
                        jk.update(&opts.flip_margin_gate.m_cut_mult, sizeof(opts.flip_margin_gate.m_cut_mult));
                    }
                    for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                        if (cand_is_selected(ci)) jk.update_str(meta.topology.tensors[cand_indices[ci]].name + "\n");
                    }
                    const std::string key = Sha256::to_hex(jk.finish());
                    std::unordered_map<std::string, int32_t> cand_layers;
                    for (size_t ci = 0; ci < cand_indices.size(); ++ci) {
                        if (cand_is_selected(ci)) cand_layers[meta.topology.tensors[cand_indices[ci]].name] = meta.topology.tensors[cand_indices[ci]].layer_idx;
                    }
                    if (!pj.open(opts.out_path + ".probes", key, (uint64_t) base_refs.size(), cand_layers)) {
                        printf("[llama-amp-cal] WARNING *** probe journal unavailable (%s): this probe is NOT resumable ***\n", pj.err.c_str());
                        if (opts.ckpt_strict) { probe_io_fatal = true; probe_fatal_msg = "--ckpt-strict: probe journal unavailable (" + pj.err + ")"; }
                    } else {
                        probe_journal_used = true;
                        if (pj.have_baseline) {   // ONE baseline for the whole journal: the first session's
                            if (std::fabs(pj.base_unpert - unpert_kld) > 0.5 * std::max(1e-12, pj.base_unpert)) {   // material drift: appending would mix two noise regimes
                                printf("[llama-amp-cal] WARNING *** this session's unperturbed repeatability %.3e differs materially from the journal's baseline %.3e: NOT appending to this journal (it is left untouched) ***\n", unpert_kld, pj.base_unpert);
                                probe_incomplete = true; probe_incomplete_why = "repeatability drifted from the journal's baseline";
                                cand_indices.clear();
                            }
                            unpert_kld = pj.base_unpert;
                            noise_floor = (unpert_kld > 1e-9) ? (3.0 * unpert_kld) : 0.0;
                        } else if (!pj.set_baseline(unpert_kld, (uint64_t) base_refs.size())) {
                            printf("[llama-amp-cal] WARNING *** probe journal baseline write failed (%s) ***\n", pj.err.c_str());
                            if (opts.ckpt_strict) { probe_io_fatal = true; probe_fatal_msg = "--ckpt-strict: probe journal write failed (" + pj.err + ")"; }
                        }
                        if (!pj.done.empty()) printf("[llama-amp-cal] probe journal: %zu tensor measurement(s) from earlier session(s) will be reused (baseline %.3e, noise floor %.3e)\n", pj.done.size(), unpert_kld, noise_floor);
                    }
                }
                size_t done_probes = 0;
                size_t skipped_floor = 0;
                size_t skipped_ram = 0;
                size_t skipped_stride = 0;
                double max_probe_trim1 = 0.0;
                double max_probe_flip_p90 = 0.0;
                bool   any_probe_p90 = false;

                auto push_probe_status = [&](const AmpTensorRecord & tr_rec, AmpProbeStatus st, double dk_val) {
                    AmpProbeRecord pr;
                    pr.tensor_name   = tr_rec.name;
                    pr.probe_rel_mse = opts.probe_rel_mse;
                    pr.delta_kld     = dk_val;
                    pr.probe_tokens  = (uint64_t) base_refs.size();
                    pr.layer_idx     = tr_rec.layer_idx;
                    pr.is_measured   = (uint8_t) st;
                    meta.probes.push_back(std::move(pr));
                };

                // A differenced slope is extrapolated to the reference strength, so its noise is the floor divided by the strength gap.
                // Records without a gap (older journals) use the nominal one.
                auto below_floor = [&](double dk, double lever) {
                    if (!(opts.probe_diff_mult > 1.0)) return dk <= noise_floor;
                    return dk - unpert_kld <= amp_probe_slope_floor(noise_floor, lever > 0.0 ? lever : opts.probe_diff_mult - 1.0);
                };

                // Write one reason-coded record per candidate tensor so downstream allocators distinguish
                // below_floor / skipped_stride / skipped_ram / perturb_fail from completely missing probes.
                for (size_t idx = 0; idx < cand_indices.size(); ++idx) {
                    if (probe_io_fatal) break;
                    const auto & tr = meta.topology.tensors[cand_indices[idx]];
                    if (!cand_is_selected(idx)) {
                        ++skipped_stride;
                        push_probe_status(tr, AMP_PROBE_SKIPPED_STRIDE, 0.0);
                        continue;
                    }
                    ++n_sched;
                    auto lit = live_map.find(tr.name);
                    if (lit == live_map.end() || !lit->second) {
                        ++n_failed;
                        push_probe_status(tr, AMP_PROBE_PERTURB_FAIL, 0.0);
                        continue;
                    }
                    {   // measured in an earlier session: reuse the RAW measurement under this journal's baseline and floor
                        auto jit = pj.done.find(tr.name);
                        if (jit != pj.done.end()) {
                            ++resumed_probes;
                            if (opts.compute_q_flip && jit->second.has_q_flip &&
                                std::isfinite(jit->second.q_flip) && jit->second.q_flip >= 0.0) {
                                qflip_sidecar_rows.push_back({ tr.name, tr.layer_idx, jit->second.q_flip });
                            }
                            const double dk = jit->second.delta;
                            if (below_floor(dk, jit->second.lever)) {
                                ++skipped_floor;
                                push_probe_status(tr, AMP_PROBE_BELOW_FLOOR, std::max(1e-9, dk - unpert_kld));
                                continue;
                            }
                            max_probe_trim1 = std::max(max_probe_trim1, jit->second.trim1);
                            if (jit->second.has_p90) { max_probe_flip_p90 = std::max(max_probe_flip_p90, jit->second.flip); any_probe_p90 = true; }
                            push_probe_status(tr, AMP_PROBE_MEASURED, std::max(1e-9, dk - unpert_kld));
                            ++done_probes;
                            continue;
                        }
                    }
                    auto * w = const_cast<ggml_tensor *>(lit->second);
                    const size_t nb = ggml_nbytes(w);
                    if (w->buffer) {   // repacked/interleaved storage cannot be read back or restored as canonical bytes (its get_tensor is absent)
                        const char * bn = ggml_backend_buffer_name(w->buffer);
                        if (bn && (std::strstr(bn, "REPACK") || std::strstr(bn, "repack"))) {
                            ++n_failed; ++n_repacked;
                            if (n_repacked <= 3) printf("[llama-amp-cal] WARNING: '%s' lives in %s: not canonical bytes, cannot be probed (load without extra buffer types: a --reuse-hess probe job does this)\n", tr.name.c_str(), bn);
                            push_probe_status(tr, AMP_PROBE_PERTURB_FAIL, 0.0);
                            continue;
                        }
                    }
                    if (nb == 0 || !w->buffer ||
                        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        ++n_failed;
                        push_probe_status(tr, AMP_PROBE_PERTURB_FAIL, 0.0);
                        continue;
                    }

                    // Budget transient probe copies (clean + noisy = 2 * nb) against available host RAM
                    const uint64_t avail_now = get_available_host_ram_bytes();
                    if (avail_now > 0 && (uint64_t) nb > avail_now / 4u) {
                        ++skipped_ram; ++n_failed;
                        if (opts.verbose) {
                            printf("[llama-amp-cal]   skip probe '%s' (2 x %.2f GiB exceeds 50%% available RAM %.2f GiB)\n",
                                   tr.name.c_str(),
                                   (double) nb / (1024.0 * 1024.0 * 1024.0),
                                   (double) avail_now / (1024.0 * 1024.0 * 1024.0));
                        }
                        push_probe_status(tr, AMP_PROBE_SKIPPED_RAM, 0.0);
                        continue;
                    }

                    clean_bytes.resize(nb);
                    ggml_backend_tensor_get(w, clean_bytes.data(), 0, nb);

                    const std::vector<double> * h_diag_ptr = nullptr;
                    {
                        const auto edit = expert_diag_probe.find(tr.hess_group_id);
                        if (edit != expert_diag_probe.end()) h_diag_ptr = &edit->second;
                        else if (tr.hess_group_id < cb_ctx.groups.size() && !cb_ctx.groups[tr.hess_group_id].diag_f64.empty()) h_diag_ptr = &cb_ctx.groups[tr.hess_group_id].diag_f64;
                    }

                    double realized_lo = 0.0;
                    if (!perturb_tensor_bytes(w, clean_bytes, h_diag_ptr, opts.probe_rel_mse, noisy_bytes, cb_ctx.n_threads, realized_lo)) {
                        ++n_failed;
                        push_probe_status(tr, AMP_PROBE_PERTURB_FAIL, 0.0);
                        continue;
                    }

                    double delta_kld = 0.0;
                    AmpProbeDiagMetrics pdiag;
                    bool probe_ok = false;
                    const bool is_host = ggml_backend_buffer_is_host(w->buffer);
                    auto run_noisy = [&](double * dk, AmpProbeDiagMetrics * dg) -> bool {
                        if (!is_host) {
                            // GPU-resident tensor: RAII guard guarantees exact restoration even on failure!
                            DevDataRestoreGuard restore_guard(w, clean_bytes.data(), nb);
                            ggml_backend_tensor_set(w, noisy_bytes.data(), 0, nb);
                            return run_probe_dispatch(nullptr, &base_refs, dk, dg);
                        }
                        // Host tensor (potentially read-only mmap): RAII guard guarantees pointer restoration!
                        HostDataSwapGuard swap_guard(w, noisy_bytes.data());
                        return run_probe_dispatch(nullptr, &base_refs, dk, dg);
                    };
                    probe_ok = run_noisy(&delta_kld, &pdiag);
                    double lever = 0.0;
                    double eff_qflip = opts.compute_q_flip ? std::max(0.0, pdiag.q_flip - base_diag.q_flip) : 0.0;
                    if (probe_ok && std::isfinite(delta_kld) && opts.probe_diff_mult > 1.0) {
                        const double delta_lo = delta_kld;
                        auto measure_slope = [&](double strength) {
                            double delta_hi = 0.0, realized_hi = 0.0;
                            AmpProbeDiagMetrics pdiag_hi;
                            if (!perturb_tensor_bytes(w, clean_bytes, h_diag_ptr, strength, noisy_bytes, cb_ctx.n_threads, realized_hi) ||
                                !run_noisy(&delta_hi, opts.compute_q_flip ? &pdiag_hi : nullptr) || !std::isfinite(delta_hi)) return false;
                            const double slope = amp_probe_slope(delta_lo, delta_hi, realized_lo, realized_hi, opts.probe_rel_mse);
                            if (!std::isfinite(slope)) return false;
                            if (opts.verbose) {
                                printf("[llama-amp-cal]   diff probe %-38s realized=(%.6g,%.6g) delta=(%.6g,%.6g) slope=%.6g\n",
                                       tr.name.c_str(), realized_lo, realized_hi, delta_lo, delta_hi, slope);
                            }
                            delta_kld = unpert_kld + std::max(0.0, slope);
                            lever = std::max(0.0, realized_hi - realized_lo) / opts.probe_rel_mse;
                            if (opts.compute_q_flip) {
                                const double qf_slope = amp_probe_slope(pdiag.q_flip, pdiag_hi.q_flip, realized_lo, realized_hi, opts.probe_rel_mse);
                                if (std::isfinite(qf_slope)) {
                                    eff_qflip = std::max(0.0, qf_slope);
                                }
                            }
                            return true;
                        };
                        const double high = opts.probe_rel_mse * opts.probe_diff_mult;
                        probe_ok = measure_slope(high);
                        const double retry = probe_ok ? amp_probe_retry_strength(delta_kld - unpert_kld, amp_probe_slope_floor(noise_floor, lever), high) : 0.0;
                        if (retry > 0.0) {
                            // a failed retry keeps the first slope
                            const double first_delta = delta_kld, first_lever = lever, first_qflip = eff_qflip;
                            if (!measure_slope(retry)) {
                                delta_kld = first_delta;
                                lever = first_lever;
                                eff_qflip = first_qflip;
                            }
                        }
                    }

                    if (!(probe_ok && std::isfinite(delta_kld))) {
                        ++n_failed;
                        push_probe_status(tr, AMP_PROBE_PERTURB_FAIL, 0.0);
                    } else {
                        if (opts.compute_q_flip && std::isfinite(eff_qflip) && eff_qflip >= 0.0) {
                            qflip_sidecar_rows.push_back({ tr.name, tr.layer_idx, eff_qflip });
                        }
                        if (pj.f && !pj.add(tr.name, delta_kld, tr.layer_idx, (uint64_t) base_refs.size(),
                                            pdiag.trim1_kld, pdiag.flip_p90_rate, pdiag.n_p90 > 0, lever,
                                            opts.compute_q_flip, eff_qflip)) {
                            printf("[llama-amp-cal] WARNING *** probe journal write failed (%s) ***\n", pj.err.c_str());
                            if (opts.ckpt_strict) { probe_io_fatal = true; probe_fatal_msg = "--ckpt-strict: probe journal write failed (" + pj.err + ")"; }
                        }
                        if (below_floor(delta_kld, lever)) {
                            ++skipped_floor;
                            push_probe_status(tr, AMP_PROBE_BELOW_FLOOR, std::max(1e-9, delta_kld - unpert_kld));
                            continue;
                        }
                        const double eff_kld = std::max(1e-9, delta_kld - unpert_kld);
                        max_probe_trim1 = std::max(max_probe_trim1, pdiag.trim1_kld);
                        if (pdiag.n_p90 > 0) {
                            max_probe_flip_p90 = std::max(max_probe_flip_p90, pdiag.flip_p90_rate);
                            any_probe_p90 = true;
                        }
                        push_probe_status(tr, AMP_PROBE_MEASURED, eff_kld);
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
                if (skipped_stride > 0) {
                    printf("[llama-amp-cal] Probe stride recorded %zu skipped_stride candidate(s)\n", skipped_stride);
                }
                if (probe_journal_used && !pj.finish()) {
                    printf("[llama-amp-cal] WARNING *** %s ***\n", pj.err.c_str());
                    if (opts.ckpt_strict) { probe_io_fatal = true; probe_fatal_msg = "--ckpt-strict: " + pj.err; }
                }
                sum.probes_reused = (uint32_t) resumed_probes;
                sum.probes_measured = (uint32_t) (done_probes + skipped_floor - std::min<size_t>(resumed_probes, done_probes + skipped_floor));
                if (resumed_probes > 0) printf("[llama-amp-cal] probe journal: %zu of %zu tensor measurements were reused, not re-measured\n", resumed_probes, n_planned_probes);
                printf("[llama-amp-cal] Probe status breakdown: measured=%zu below_floor=%zu skipped_stride=%zu skipped_ram=%zu failed=%zu (total_cands=%zu)\n",
                       done_probes, skipped_floor, skipped_stride, skipped_ram, n_failed, total_cands);
                if (repeat_ok && n_sched == 0) { probe_incomplete = true; probe_incomplete_why = "no probe candidates at all (zero scheduled)"; }
                if (repeat_ok && cand_indices.size() < expected_cands) {   // eligible by topology but not resolvable as a live weight: not silently dropped
                    std::string miss; size_t shown = 0;
                    for (const auto & nm : expected_names) { bool have = false; for (size_t ci : cand_indices) if (meta.topology.tensors[ci].name == nm) { have = true; break; } if (!have && shown++ < 5) miss += (miss.empty() ? "" : ", ") + nm; }
                    probe_incomplete = true; probe_incomplete_why = std::to_string(expected_cands - cand_indices.size()) + " eligible tensor(s) have no live weight to probe (e.g. " + miss + ")";
                }
                if (n_sched != done_probes + skipped_floor || n_failed != 0 || probe_io_fatal) {
                    probe_incomplete = true;
                    probe_incomplete_why = (probe_incomplete_why.empty() ? std::string() : probe_incomplete_why + "; ") + std::to_string(n_sched) + " tensors scheduled, " + std::to_string(done_probes) + " measured, " + std::to_string(skipped_floor) + " below the noise floor, " + std::to_string(n_failed) + " failed/skipped (RAM skips " + std::to_string(skipped_ram) + ")";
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

    if (probe_io_fatal) { sum.error_msg = probe_fatal_msg + "; stopped safely, the end-of-Pass-1 checkpoint and the probe journal are kept"; return sum; }
    if (opts.run_probe && opts.probe_tokens > 0 && probe_incomplete) {
        printf("[llama-amp-cal] WARNING *** PROBE INCOMPLETE: %s. The sensitivity table is partial. ***\n", probe_incomplete_why.c_str());
        if (opts.ckpt_strict) degraded_fail_msg += "  - probe incomplete: " + probe_incomplete_why + " (rerun the same command to finish it from the journal, or with --no-probe to publish without a probe table)\n";
        else evidence_degraded_override = true;   // published, but flagged
    }

    {   // item 1/5: every routed tensor needs a group, positive route mass and a consistent gate-mass block before anything is published
        bool fail = false;
        routed_guard(/*structural_only=*/false, cb_ctx.groups, meta, reuse_hess ? nullptr : &cb_ctx.gate_layers, fail);
        if (fail) {
            // Never discard hours of evidence on an end-of-run check: write it flagged degraded as <out>.degraded, keep the checkpoint, then fail.
            printf("[llama-amp-cal] ERROR: end-of-run routed-expert coverage check failed; the result will be written to '%s.degraded' (flagged degraded) and the run will fail:\n%s\n",
                   opts.out_path.c_str(), sum.error_msg.c_str());
            degraded_fail_msg += "  - " + sum.error_msg + "\n";
            sum.error_msg.clear();
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Pass 3: Stream All Normalized Hessian Groups + Metadata Atomically to `.ampcal`
    // ---------------------------------------------------------------------------------------------
    // (output lock '<out>.lock' is held since the start of the run, see above)
    AmpCalWriter writer;
    std::string io_err;
    const std::string out_eff = degraded_fail_msg.empty() ? opts.out_path : (opts.out_path + ".degraded");
    meta.degraded = !degraded_fail_msg.empty() || reuse_src_degraded || evidence_degraded_override || routed_override_used;
    if (!writer.open(out_eff, meta, &io_err)) {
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
        out_g.has_weight_sums   = g.has_weight_sums;
        out_g.expert_w_sum      = std::move(g.expert_w_sum);
        out_g.expert_w2_sum     = std::move(g.expert_w2_sum);
        if (!g.expert_triu_f64.empty()) {
            out_g.expert_triu_f32.resize(g.expert_triu_f64.size());
            for (size_t i = 0; i < g.expert_triu_f64.size(); ++i) {
                out_g.expert_triu_f32[i] = (float) g.expert_triu_f64[i];
            }
        }
        if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
            out_g.subset_ids = g.subset_ids;
            if (g.subset_use_f64) {
                out_g.expert_triu_f32.resize(g.subset_triu_f64.size());
                for (size_t i = 0; i < g.subset_triu_f64.size(); ++i) {
                    out_g.expert_triu_f32[i] = (float) g.subset_triu_f64[i];
                }
                g.subset_triu_f64.clear(); g.subset_triu_f64.shrink_to_fit();
            } else {
                out_g.expert_triu_f32 = std::move(g.subset_triu_f32);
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
    bool qflip_sidecar_ok = true;
    if (opts.compute_q_flip && !qflip_sidecar_rows.empty()) {
        // Persist durable Mode-A Q_flip sidecar next to the finalized .ampcal before temporary .probes journal cleanup.
        const std::filesystem::path qf_dst(out_eff + ".qflip.tsv");
        const std::filesystem::path qf_tmp = make_unique_tmp_path(qf_dst);
        std::ofstream qofs(qf_tmp, std::ios::binary | std::ios::trunc);
        if (!qofs) {
            qflip_sidecar_ok = false;
            fprintf(stderr, "[llama-amp-cal] ERROR: cannot open temp Mode-A Q_flip sidecar '%s'\n", qf_tmp.string().c_str());
        } else {
            char gbuf[256];
            std::snprintf(gbuf, sizeof(gbuf), "%.17g,%.17g,%.17g,%.17g,%d,%.17g",
                          opts.flip_margin_gate.sigma0, opts.flip_margin_gate.nu,
                          opts.flip_margin_gate.p_lo, opts.flip_margin_gate.p_hi,
                          (int) opts.flip_margin_gate.top_k, opts.flip_margin_gate.m_cut_mult);
            qofs << "# model_sha=" << Sha256::to_hex(meta.model_sha256) << "\n";
            qofs << "# gate=" << gbuf << "\n";
            qofs << "tensor_name\tlayer\tq_flip\n";
            char rbuf[64];
            for (const auto & row : qflip_sidecar_rows) {
                std::snprintf(rbuf, sizeof(rbuf), "%.17g", row.q_flip);
                qofs << row.name << "\t" << row.layer_idx << "\t" << rbuf << "\n";
            }
            qofs.flush();
            const bool q_ok = qofs.good();
            qofs.close();
            if (q_ok && atomic_replace_file(qf_tmp, qf_dst)) {
                printf("[llama-amp-cal] Mode-A Q_flip sidecar (%zu tensors) -> %s\n",
                       qflip_sidecar_rows.size(), qf_dst.string().c_str());
            } else {
                qflip_sidecar_ok = false;
                std::error_code ecq;
                std::filesystem::remove(qf_tmp, ecq);
                fprintf(stderr, "[llama-amp-cal] ERROR: failed writing Mode-A Q_flip sidecar '%s'\n", qf_dst.string().c_str());
            }
        }
    }
    if (!degraded_fail_msg.empty()) {
        sum.wrote_degraded = true;
        sum.error_msg = "calibration is degraded (evidence: --allow-degraded-cal accepts it knowingly; routed coverage: --allow-incomplete-routed-cal):\n" + degraded_fail_msg +
                        "  the calibration WAS written to '" + out_eff + "' (flagged degraded in its header; re-run with the matching --allow-* flag, or rename it, to use it knowingly)\n" +
                        (opts.ckpt_enable && !reuse_hess && std::filesystem::exists(ckpt_path) ? "  the Pass 1 checkpoint '" + ckpt_path + "' was kept\n" : std::string());
        return sum;
    }
    if (!qflip_sidecar_ok) {
        sum.error_msg = "failed writing Mode-A Q_flip sidecar '" + out_eff + ".qflip.tsv'; keeping '" + opts.out_path + ".probes' journal to preserve Q_flip evidence";
        return sum;
    }
    if (!opts.ckpt_keep && probe_journal_used) { std::error_code ecj; std::filesystem::remove(opts.out_path + ".probes", ecj); }
    if (!reuse_hess && ckpt_owned && opts.ckpt_enable && !opts.ckpt_keep) {
        std::error_code ec;
        if (std::filesystem::remove(ckpt_path, ec)) printf("[llama-amp-cal] final calibration written; checkpoint '%s' removed\n", ckpt_path.c_str());
    }
    if (sum.n_ckpts_written > 0) {
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[llama-amp-cal] checkpoints: %u written, %.1f s total = %.2f%% of this session's wall time (%.1f s), last %.2f GiB\n",
               sum.n_ckpts_written, sum.ckpt_total_sec, wall > 0 ? 100.0 * sum.ckpt_total_sec / wall : 0.0, wall, (double) sum.ckpt_last_bytes / 1073741824.0);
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

bool amp_merge_token_slices(
        const std::vector<std::string> & in_paths,
        const std::string & out_path,
        std::string * err) {
    auto fail = [&](const std::string & msg) { if (err) *err = msg; return false; };
    if (in_paths.size() < 2 || out_path.empty()) return fail("amp_merge_token_slices requires at least 2 input files and a non-empty output path");
    std::vector<std::unique_ptr<AmpCalReader>> rd;
    for (const auto & p : in_paths) {
        auto r = std::make_unique<AmpCalReader>();
        std::string e;
        if (!r->open(p, &e)) return fail("failed opening '" + p + "': " + e);
        if (r->has_subset_groups()) return fail("cannot merge HESSDOWN overlay '" + p + "', pass each file via --hess-down-full");
        rd.push_back(std::move(r));
    }
    const AmpCalMetadata & ref = rd[0]->meta();
    for (size_t i = 0; i < rd.size(); ++i)
        for (size_t j = i + 1; j < rd.size(); ++j)
            if (rd[i]->meta_toc_sha256() == rd[j]->meta_toc_sha256()) return fail("'" + in_paths[i] + "' and '" + in_paths[j] + "' are identical calibrations: merging a slice with itself would double its evidence");
    for (size_t i = 1; i < rd.size(); ++i) {
        const AmpCalMetadata & m = rd[i]->meta();
        if (m.model_sha256 != ref.model_sha256 || m.model_file_size != ref.model_file_size) return fail("model fingerprint mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        if (m.ple_sha256 != ref.ple_sha256 || m.ple_file_size != ref.ple_file_size) return fail("external PLE fingerprint mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        if (m.arch != ref.arch || m.n_layers != ref.n_layers) return fail("model arch/n_layers mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        if (m.topology.tensors.size() != ref.topology.tensors.size()) return fail("topology tensor count mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
        for (size_t ti = 0; ti < ref.topology.tensors.size(); ++ti) {
            if (m.topology.tensors[ti].name != ref.topology.tensors[ti].name || m.topology.tensors[ti].hess_group_id != ref.topology.tensors[ti].hess_group_id)
                return fail("topology mismatch at tensor index " + std::to_string(ti));
        }
        if (m.hess_toc.size() != ref.hess_toc.size()) return fail("slice '" + in_paths[i] + "' holds " + std::to_string(m.hess_toc.size()) + " Hessian groups, '" + in_paths[0] + "' holds " + std::to_string(ref.hess_toc.size()) + " (same layer range required)");
        for (size_t gi = 0; gi < ref.hess_toc.size(); ++gi) {
            if (m.hess_toc[gi].group_id != ref.hess_toc[gi].group_id || m.hess_toc[gi].kind != ref.hess_toc[gi].kind || m.hess_toc[gi].K != ref.hess_toc[gi].K || m.hess_toc[gi].n_experts != ref.hess_toc[gi].n_experts)
                return fail("group " + std::to_string(ref.hess_toc[gi].group_id) + " ('" + ref.hess_toc[gi].rep_name + "') differs in kind/shape between '" + in_paths[0] + "' and '" + in_paths[i] +
                            "' (a RAM-budget downgrade differed between slices: re-run both slices with the same --max-acc-ram / budget)");
            if (m.hess_toc[gi].group_sha256 == ref.hess_toc[gi].group_sha256)
                return fail("group " + std::to_string(ref.hess_toc[gi].group_id) + " ('" + ref.hess_toc[gi].rep_name + "') has identical group_sha256 in '" + in_paths[0] + "' and '" + in_paths[i] + "' (duplicate corpus slice would double evidence)");
        }
    }
    fprintf(stderr, "[llama-amp-cal] NOTE: .ampcal header does not record corpus SHA or runtime cfg; ensure slices came from disjoint corpora with identical calibration settings.\n");
    AmpCalMetadata mm = ref;
    mm.n_tokens_cal = 0; mm.n_chunks = 0; mm.degraded = false;
    mm.hess_toc.clear();
    for (const auto & r : rd) { mm.n_tokens_cal += r->meta().n_tokens_cal; mm.n_chunks += r->meta().n_chunks; mm.degraded = mm.degraded || r->meta().degraded; }
    mm.probes.clear();
    for (const auto & r : rd) if (!r->meta().probes.empty()) { mm.probes = r->meta().probes; break; }

    FileLock out_lock;
    if (!out_lock.try_lock(std::filesystem::path(out_path + ".lock"))) return fail("another process holds lock on '" + out_path + ".lock'");
    AmpCalWriter writer;
    std::string io_err;
    if (!writer.open(out_path, mm, &io_err)) return fail(io_err);

    for (const auto & te : ref.hess_toc) {
        std::vector<AmpHessGroupData> gs(rd.size());
        for (size_t i = 0; i < rd.size(); ++i) {
            if (!rd[i]->load_hess_group(te.group_id, gs[i], &io_err)) return fail("failed reading group " + std::to_string(te.group_id) + " from '" + in_paths[i] + "': " + io_err);
        }
        const int64_t K = gs[0].K, E = std::max<int64_t>(1, gs[0].n_experts);
        const size_t tri = (size_t) K * (size_t) (K + 1) / 2u;
        AmpHessGroupData out = gs[0];
        out.shared_ntok = 0.0;
        for (const auto & g : gs) out.shared_ntok += g.shared_ntok;
        // token-weighted mean of float32 / float64 arrays with one weight per slice
        const auto wmean_f = [&](std::vector<float> AmpHessGroupData::* mem) {
            auto & o = out.*mem;
            if (o.empty()) return;
            std::vector<double> acc(o.size(), 0.0);
            double wt = 0.0;
            for (const auto & g : gs) { const double w = g.shared_ntok; if (w <= 0.0 || (g.*mem).size() != o.size()) continue; wt += w; for (size_t k = 0; k < o.size(); ++k) acc[k] += w * (double) (g.*mem)[k]; }
            if (wt > 0.0) for (size_t k = 0; k < o.size(); ++k) o[k] = (float) (acc[k] / wt);
        };
        for (size_t i = 1; i < gs.size(); ++i) {
            if (gs[i].has_weight_sums != out.has_weight_sums) {
                return fail("group " + std::to_string(te.group_id) + ": weight-sum block (v5) present in some slices only");
            }
        }
        const bool use_exact_wsums = (te.kind != AMP_HESS_FULL_TRIU && te.kind != AMP_HESS_NONE && out.has_weight_sums != 0u);
        if (use_exact_wsums) {
            for (size_t i = 0; i < gs.size(); ++i) {
                if (gs[i].expert_w_sum.size() != (size_t) E || gs[i].expert_w2_sum.size() != (size_t) E) {
                    return fail("group " + std::to_string(te.group_id) + ": weight-sum vector size mismatch in slice " + std::to_string(i));
                }
            }
        } else if (te.kind != AMP_HESS_FULL_TRIU && te.kind != AMP_HESS_NONE) {
            bool looks_weighted = false;
            for (const auto & g : gs) {
                if (g.raw_counts_substituted) continue;
                for (size_t e = 0; e < g.expert_counts.size() && e < g.raw_expert_counts.size(); ++e) {
                    if (g.expert_counts[e] != g.raw_expert_counts[e]) { looks_weighted = true; break; }
                }
                if (looks_weighted) break;
            }
            if (looks_weighted) {
                fprintf(stderr, "[llama-amp-cal] WARNING: amp_merge_token_slices: legacy v4 group '%s' appears weighted (Kish n_eff != raw_count) without stored sum(w)/sum(w^2); using approximate Kish-count weighting\n",
                        te.rep_name.c_str());
            }
        }
        // per-expert weighted mean: exact sum(w) when all slices carry v5 weight sums, else legacy Kish expert_counts
        const auto expert_w = [&](const AmpHessGroupData & g, int64_t e) -> double {
            if (use_exact_wsums && (size_t) e < g.expert_w_sum.size()) return g.expert_w_sum[(size_t) e];
            if ((size_t) e < g.expert_counts.size()) return (double) g.expert_counts[(size_t) e];
            return 0.0;
        };
        const auto wmean_experts_f = [&](std::vector<float> AmpHessGroupData::* mem, size_t block) {
            auto & o = out.*mem;
            if (o.size() != block * (size_t) E) return;
            std::vector<double> acc(block);
            for (int64_t e = 0; e < E; ++e) {
                std::fill(acc.begin(), acc.end(), 0.0);
                double wt = 0.0;
                for (const auto & g : gs) { const double w = expert_w(g, e); if (w <= 0.0 || (g.*mem).size() != o.size()) continue; wt += w; for (size_t k = 0; k < block; ++k) acc[k] += w * (double) (g.*mem)[(size_t) e * block + k]; }
                if (wt > 0.0) for (size_t k = 0; k < block; ++k) o[(size_t) e * block + k] = (float) (acc[k] / wt);
            }
        };
        const auto wmean_experts_d = [&](std::vector<double> AmpHessGroupData::* mem, size_t block) {
            auto & o = out.*mem;
            if (o.size() != block * (size_t) E) return;
            std::vector<double> acc(block);
            for (int64_t e = 0; e < E; ++e) {
                std::fill(acc.begin(), acc.end(), 0.0);
                double wt = 0.0;
                for (const auto & g : gs) { const double w = expert_w(g, e); if (w <= 0.0 || (g.*mem).size() != o.size()) continue; wt += w; for (size_t k = 0; k < block; ++k) acc[k] += w * (g.*mem)[(size_t) e * block + k]; }
                if (wt > 0.0) for (size_t k = 0; k < block; ++k) o[(size_t) e * block + k] = acc[k] / wt;
            }
        };
        switch (te.kind) {
            case AMP_HESS_FULL_TRIU: {
                wmean_f(&AmpHessGroupData::shared_triu_f32);
                if (!out.diag_f64.empty()) {   // [K] weighted by tokens
                    std::vector<double> acc(out.diag_f64.size(), 0.0); double wt = 0.0;
                    for (const auto & g : gs) { if (g.shared_ntok <= 0.0 || g.diag_f64.size() != acc.size()) continue; wt += g.shared_ntok; for (size_t k = 0; k < acc.size(); ++k) acc[k] += g.shared_ntok * g.diag_f64[k]; }
                    if (wt > 0.0) for (size_t k = 0; k < acc.size(); ++k) out.diag_f64[k] = acc[k] / wt;
                }
                break;
            }
            case AMP_HESS_MOE_SHARED_PLUS_DIAG:
                wmean_f(&AmpHessGroupData::shared_triu_f32);
                wmean_experts_d(&AmpHessGroupData::diag_f64, (size_t) K);
                break;
            case AMP_HESS_MOE_PER_EXPERT_FULL:
                wmean_f(&AmpHessGroupData::shared_triu_f32);
                wmean_experts_f(&AmpHessGroupData::expert_triu_f32, tri);
                break;
            case AMP_HESS_DIAG_ONLY:
                wmean_experts_d(&AmpHessGroupData::diag_f64, (size_t) K);
                break;
            default: break;
        }
        // additive evidence
        for (size_t i = 1; i < gs.size(); ++i) {
            for (size_t e = 0; e < out.raw_expert_counts.size() && e < gs[i].raw_expert_counts.size(); ++e) out.raw_expert_counts[e] += gs[i].raw_expert_counts[e];
            if (use_exact_wsums) {
                for (size_t e = 0; e < out.expert_w_sum.size(); ++e) {
                    out.expert_w_sum[e]  += gs[i].expert_w_sum[e];
                    out.expert_w2_sum[e] += gs[i].expert_w2_sum[e];
                }
            } else {
                for (size_t e = 0; e < out.expert_counts.size() && e < gs[i].expert_counts.size(); ++e) out.expert_counts[e] += gs[i].expert_counts[e];
            }
            if (gs[i].has_gate_mass != out.has_gate_mass) return fail("group " + std::to_string(te.group_id) + ": gate-mass block present in some slices only");
            for (size_t e = 0; e < out.gate_sum.size() && e < gs[i].gate_sum.size(); ++e) { out.gate_sum[e] += gs[i].gate_sum[e]; out.gate_sq[e] += gs[i].gate_sq[e]; }
            out.raw_counts_substituted = (uint8_t) (out.raw_counts_substituted || gs[i].raw_counts_substituted);
        }
        if (use_exact_wsums) {
            out.expert_counts.resize((size_t) E, 0u);
            for (size_t e = 0; e < (size_t) E; ++e) {
                const double w1 = out.expert_w_sum[e];
                const double w2 = out.expert_w2_sum[e];
                if (w1 > 0.0 && w2 > 0.0) {
                    const double n_eff = (w1 * w1) / w2;
                    if (std::isfinite(n_eff) && n_eff >= 1.0) {
                        out.expert_counts[e] = (uint64_t) std::llround(n_eff);
                    } else {
                        out.expert_counts[e] = (e < out.raw_expert_counts.size() && out.raw_expert_counts[e] > 0u) ? 1u : 0u;
                    }
                } else {
                    out.expert_counts[e] = (e < out.raw_expert_counts.size()) ? out.raw_expert_counts[e] : 0u;
                }
            }
        }
        if (!writer.write_hess_group(out, &io_err)) return fail("failed writing group " + std::to_string(te.group_id) + ": " + io_err);
    }
    if (!writer.finalize(mm, &io_err)) return fail(io_err);
    printf("[llama-amp-cal] MERGED %zu token slices -> %s (%zu groups, %llu tokens total%s)\n", in_paths.size(), out_path.c_str(), ref.hess_toc.size(),
           (unsigned long long) mm.n_tokens_cal, mm.degraded ? ", flagged degraded" : "");
    return true;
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
        if (r->has_subset_groups()) return fail("cannot merge HESSDOWN overlay '" + p + "', pass each file via --hess-down-full");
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
        if (m.n_chunks != ref.n_chunks || m.degraded != ref.degraded) {
            return fail("calibration chunk/degraded flag mismatch between '" + in_paths[0] + "' and '" + in_paths[i] + "'");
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
    for (const auto & r : readers) merged_meta.degraded = merged_meta.degraded || r->meta().degraded;   // any degraded input degrades the merge
    merged_meta.hess_toc.clear();
    merged_meta.probes.clear();
    // P1-5: weighted-average duplicate measured probes instead of silently keeping only the first slice
    std::unordered_map<std::string, size_t> probe_idx;
    std::unordered_map<std::string, uint64_t> probe_cnt;
    for (size_t ri = 0; ri < readers.size(); ++ri) {
        for (const auto & pr : readers[ri]->meta().probes) {
            auto pit = probe_idx.find(pr.tensor_name);
            if (pit == probe_idx.end()) {
                probe_idx[pr.tensor_name] = merged_meta.probes.size();
                probe_cnt[pr.tensor_name] = 1u;
                merged_meta.probes.push_back(pr);
            } else {
                auto & dst_pr = merged_meta.probes[pit->second];
                const uint64_t n = probe_cnt[pr.tensor_name];
                if (dst_pr.is_measured_ok() && pr.is_measured_ok() && std::isfinite(pr.delta_kld)) {
                    dst_pr.delta_kld = (dst_pr.delta_kld * (double) n + pr.delta_kld) / (double) (n + 1u);
                    probe_cnt[pr.tensor_name] = n + 1u;
                } else if (!dst_pr.is_measured_ok() && pr.is_measured_ok()) {
                    dst_pr = pr;
                    probe_cnt[pr.tensor_name] = 1u;
                }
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

double amp_smoothstep(double lo, double hi, double x) {
    if (!std::isfinite(x)) return 0.0;
    if (hi <= lo) return (x >= hi) ? 1.0 : 0.0;
    const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Thread-safe FP64 Lanczos approximation to ln Gamma(z) for z > 0 (accurate to < 1e-14, no global signgam).
static double amp_lgamma_pos_ts(double z) {
    static constexpr double kCoeffs[9] = {
         0.99999999999980993,
       676.5203681218851,
     -1259.1392167224028,
       771.32342877765313,
      -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
         9.9843695780195716e-6,
         1.5056327351493116e-7
    };
    constexpr double kHalfLog2Pi = 0.91893853320467274178; // 0.5 * ln(2 * pi)
    if (z < 0.5) {
        constexpr double kPi = 3.14159265358979323846;
        return std::log(kPi / std::sin(kPi * z)) - amp_lgamma_pos_ts(1.0 - z);
    }
    const double zm1 = z - 1.0;
    double x = kCoeffs[0];
    for (int i = 1; i < 9; ++i) x += kCoeffs[i] / (zm1 + (double) i);
    const double t = zm1 + 7.5;
    return kHalfLog2Pi + (zm1 + 0.5) * std::log(t) - t + std::log(x);
}

double amp_student_t_pdf(double x, double nu) {
    if (!std::isfinite(x)) return 0.0;
    constexpr double kPi = 3.14159265358979323846;
    if (!std::isfinite(nu) || nu >= 1e5) {
        return std::exp(-0.5 * x * x) / std::sqrt(2.0 * kPi);
    }
    if (!(nu > 0.0)) return 0.0;
    const double log_c = amp_lgamma_pos_ts(0.5 * (nu + 1.0)) - amp_lgamma_pos_ts(0.5 * nu) - 0.5 * std::log(nu * kPi);
    return std::exp(log_c - 0.5 * (nu + 1.0) * std::log1p((x * x) / nu));
}

double amp_margin_gate_weight(double p1, double margin, const AmpMarginGate & gate) {
    if (!std::isfinite(p1) || !std::isfinite(margin) || !(margin > 0.0)) return 0.0;
    if (!std::isfinite(gate.sigma0) || !(gate.sigma0 > 1e-12)) return 0.0;
    const double c = amp_smoothstep(gate.p_lo, gate.p_hi, p1);
    if (!(c > 0.0)) return 0.0;
    if (std::isfinite(gate.m_cut_mult) && gate.m_cut_mult > 0.0 && margin > gate.m_cut_mult * gate.sigma0) {
        return 0.0;
    }
    const double x = margin / gate.sigma0;
    const double f = amp_student_t_pdf(x, gate.nu);
    const double w = c * (x / (gate.sigma0 * gate.sigma0)) * f;
    return (std::isfinite(w) && w > 0.0) ? w : 0.0;
}

void amp_build_probe_flip_ref(const float * teacher_logits, int32_t n_vocab, const AmpMarginGate & gate, AmpProbeFlipRef & out) {
    out = {};
    if (!teacher_logits || n_vocab < 2 || !std::isfinite(gate.sigma0) || !(gate.sigma0 > 1e-12)) return;
    const int32_t k_rivals = std::clamp<int32_t>(gate.top_k, 1, std::min<int32_t>(AMP_MARGIN_GATE_MAX_K, n_vocab - 1));
    const int32_t k_total  = k_rivals + 1;

    int32_t top_id[AMP_MARGIN_GATE_MAX_K + 1];
    float   top_z[AMP_MARGIN_GATE_MAX_K + 1];
    int32_t n_keep = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float z = teacher_logits[v];
        if (!std::isfinite(z)) return;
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
    if (n_keep < 2) return;

    double se = 0.0;
    const double z0 = (double) top_z[0];
    for (int32_t v = 0; v < n_vocab; ++v) {
        se += std::exp((double) teacher_logits[v] - z0);
    }
    const double p1 = 1.0 / std::max(se, 1.0);
    out.top1_id = top_id[0];
    const double c = amp_smoothstep(gate.p_lo, gate.p_hi, p1);
    if (!(c > 0.0)) return;

    double raw_a[AMP_MARGIN_GATE_MAX_K]{};
    double sum_a = 0.0;
    const int32_t nr = n_keep - 1;
    for (int32_t j = 0; j < nr; ++j) {
        const double m = z0 - (double) top_z[j + 1];
        out.rival_ids[j]    = top_id[j + 1];
        out.base_margins[j] = m;
        raw_a[j]            = amp_margin_gate_weight(p1, m, gate);
        sum_a              += raw_a[j];
    }
    const double cap_lim = 2.0 * raw_a[0];
    const double scale   = (sum_a > cap_lim && sum_a > 0.0) ? (cap_lim / sum_a) : 1.0;
    out.n_rivals = nr;
    out.gate_sum = sum_a * scale;
    for (int32_t j = 0; j < nr; ++j) {
        out.a_weights[j] = (float) (raw_a[j] * scale);
    }
}

double amp_eval_probe_q_flip(const float * student_logits, int32_t n_vocab, const AmpProbeFlipRef & ref) {
    if (!student_logits || n_vocab < 2 || ref.n_rivals <= 0 || !(ref.gate_sum > 0.0)) return 0.0;
    if (ref.top1_id < 0 || ref.top1_id >= n_vocab) return 0.0;
    const float z1 = student_logits[ref.top1_id];
    if (!std::isfinite(z1)) return 0.0;
    double q = 0.0;
    for (int32_t j = 0; j < ref.n_rivals; ++j) {
        const int32_t vid = ref.rival_ids[j];
        if (vid < 0 || vid >= n_vocab) continue;
        const float zv = student_logits[vid];
        if (!std::isfinite(zv)) continue;
        const double dm = ((double) z1 - (double) zv) - (double) ref.base_margins[j];
        q += 0.5 * (double) ref.a_weights[j] * dm * dm;
    }
    return std::isfinite(q) ? q : 0.0;
}

bool amp_cal_read_probe_qflip_file(
        const std::string & path,
        std::unordered_map<std::string, double> & out_qflip,
        std::string * err,
        const std::array<uint8_t, 32> * expect_model_sha,
        const AmpMarginGate * expect_gate) {
    out_qflip.clear();
    if (path.empty()) {
        if (err) *err = "empty Q_flip probe file path";
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "cannot open Q_flip probe file '" + path + "'";
        return false;
    }
    std::string line;
    bool first = true;
    bool is_journal = false;
    int  qflip_col  = -1; // auto-detected from header or column count
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (first) {
            first = false;
            if (line.rfind("AMPPROBES2 ", 0) == 0) {
                is_journal = true;
                continue;
            }
        }
        if (is_journal) {
            const size_t lt = line.rfind('\t');
            if (lt == std::string::npos) continue;
            const std::string payload = line.substr(0, lt);
            char crc[24];
            std::snprintf(crc, sizeof(crc), "%016llx", (unsigned long long) ProbeJournal::fnv(payload));
            if (line.substr(lt + 1) != crc) continue;
            const auto cols = ProbeJournal::split(payload);
            double qf = 0.0;
            if (cols.size() == 10 && cols[0] == "R" && ProbeJournal::num(cols[9], qf) && qf >= 0.0) {
                out_qflip[cols[1]] = qf;
            }
        } else {
            if (line[0] == '#') {
                // Validate optional provenance headers (# model_sha=<64-hex>, # gate=sigma0,nu,p_lo,p_hi,top_k,m_cut)
                size_t pos = 1;
                while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
                const std::string body = line.substr(pos);
                if (expect_model_sha && body.rfind("model_sha=", 0) == 0) {
                    const std::string got_sha = body.substr(10);
                    const std::string want_sha = Sha256::to_hex(*expect_model_sha);
                    if (got_sha != want_sha) {
                        if (err) *err = "Q_flip sidecar model_sha mismatch (got '" + got_sha + "', expected '" + want_sha + "')";
                        return false;
                    }
                } else if (expect_gate && body.rfind("gate=", 0) == 0) {
                    const std::string gstr = body.substr(5);
                    std::vector<std::string> parts;
                    size_t p = 0;
                    while (p <= gstr.size()) {
                        const size_t cm = gstr.find(',', p);
                        parts.push_back(cm == std::string::npos ? gstr.substr(p) : gstr.substr(p, cm - p));
                        if (cm == std::string::npos) break;
                        p = cm + 1;
                    }
                    double g_sig = 0.0, g_nu = 0.0, g_plo = 0.0, g_phi = 0.0, g_tk = 0.0, g_mc = 0.0;
                    if (parts.size() != 6 ||
                        !ProbeJournal::num(parts[0], g_sig) || !ProbeJournal::num(parts[1], g_nu) ||
                        !ProbeJournal::num(parts[2], g_plo) || !ProbeJournal::num(parts[3], g_phi) ||
                        !ProbeJournal::num(parts[4], g_tk)  || !ProbeJournal::num(parts[5], g_mc)) {
                        if (err) *err = "malformed # gate= header in Q_flip sidecar '" + path + "'";
                        return false;
                    }
                    auto close = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); };
                    if (!close(g_sig, expect_gate->sigma0) || !close(g_nu, expect_gate->nu) ||
                        !close(g_plo, expect_gate->p_lo) || !close(g_phi, expect_gate->p_hi) ||
                        std::llround(g_tk) != (long long) expect_gate->top_k ||
                        !close(g_mc, expect_gate->m_cut_mult)) {
                        if (err) *err = "Q_flip sidecar margin gate mismatch with .ampyaqa v6 gate (" + gstr + ")";
                        return false;
                    }
                }
                continue;
            }
            const auto cols = ProbeJournal::split(line);
            if (cols.size() < 2) continue;
            if (cols[0] == "tensor_name" || cols[0] == "unit_id" || cols[0] == "name") {
                for (size_t ci = 1; ci < cols.size(); ++ci) {
                    if (cols[ci] == "q_flip" || cols[ci] == "qflip") { qflip_col = (int) ci; break; }
                }
                if (qflip_col < 0) qflip_col = (cols.size() >= 3 && cols[1] == "layer") ? 2 : 1;
                continue;
            }
            const int use_col = (qflip_col >= 0) ? qflip_col : ((cols.size() >= 3) ? 2 : 1);
            if ((size_t) use_col >= cols.size()) {
                if (err) *err = "too few columns on Q_flip line for '" + cols[0] + "'";
                return false;
            }
            double qf = 0.0;
            if (!ProbeJournal::num(cols[(size_t) use_col], qf) || qf < 0.0) {
                if (err) *err = "invalid Q_flip value on line for '" + cols[0] + "'";
                return false;
            }
            out_qflip[cols[0]] = qf;
        }
    }
    if (out_qflip.empty()) {
        if (err) *err = "no valid Q_flip probe records found in '" + path + "'";
        return false;
    }
    return true;
}

AmpProbeDiagMetrics amp_compute_kld_diag(
        const std::vector<double> & klds,
        const std::vector<float> & base_p_top,
        const std::vector<uint8_t> & same_top,
        const std::vector<double> * q_flips) {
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
    if (q_flips && !q_flips->empty()) {
        double q_sum = 0.0;
        size_t q_cnt = 0;
        const size_t qn = std::min(n, q_flips->size());
        for (size_t i = 0; i < qn; ++i) {
            const double qv = (*q_flips)[i];
            if (std::isfinite(qv) && qv >= 0.0) {
                q_sum += qv;
                ++q_cnt;
            }
        }
        if (q_cnt > 0u) out.q_flip = q_sum / (double) q_cnt;
    }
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

#include "amp_cal_stream.inl"

} // namespace amp
