#include "server-context.h"
#include "host-prof.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-eval-cache.h"
#include "server-numerics-probe.h"
#include "server-prefix-borrow.h"
#include "server-loop-guard.h"
#include "server-warm-stagger.h"
#include "server-chunkstall.h"
#include "server-park.h"
#include "server-par-sample.h"
#include "server-bookkeep-clock.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-heat-gate.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-stream.h"
#include "server-setup.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include <functional>
#include "llama.h"
#include "llama-cpp.h"
#include "ggml-cpp.h"
#include "ggml-defaults.h"
#include "ggml-mtp-draft-ahead.h"
#include "ggml-nano-q8mv.h"
#include "gguf.h"
#include "src/llama-ext.h"
#include "log.h"
#include "loop-passes.h"
#include "ngram-cache.h"
#include "sampling.h"
#include "speculative-cohort.h"
#include "reasoning-budget.h"
#include "speculative.h"
#include "spec-defaults.h"
#include "visspec.h"
#include "speculative-copy.h"
#include "speculative-copy-ctl.h"
#include "speculative-copy-snap.h"
#include "speculative-hybrid-ngram.h"
#include "speculative-lookconf.h"
#include "speculative-cost-depth.h"
#include "speculative-xbyte.h"
#include "preset.h"
#include "arch-defaults.h"
#include "prompt-cache-admission.h"
#include "server-prompt-cache-evict.h"
#include "spec-tree.h"
#include "spec-tree1seq.h"
#include "spec-tree-light.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-internal.h"

// INKSPEC_LOG=<path>: per verify round of a DSpark draft (needs LLAMA_DSPARK_IDS=0 so the drafter logits reach the host),
// for every draft position j: drafted id, target p(d) under top_k 20 / top_p 0.95 / temp 1, target top-1 p, drafter
// top-1 q (temp 1), and sum_x min(p(x), q(x)) for sampled drafting with q = softmax(l/T) over the full vocab
// (T = 0.5, 0.7, 1.0) and over the drafter's top 20 (T = 0.7, 1.0). Pure logging: reads logits only.
static void inkspec_log_round(llama_context * ctx, const std::vector<int32_t> & idxs, const llama_tokens & draft,
                              size_t n_accepted) {
    static FILE * f = [] { const char * e = getenv("INKSPEC_LOG"); return e ? fopen(e, "a") : (FILE *) nullptr; }();
    if (!f || draft.empty() || common_inkspec_dft_logits().size() < draft.size()) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    fprintf(f, "R %zu %zu", draft.size(), n_accepted - 1);
    std::vector<int32_t> ord;
    for (size_t j = 0; j < draft.size(); ++j) {
        const float * lt = llama_get_logits_ith(ctx, idxs[j]);
        const auto & ld = common_inkspec_dft_logits()[j];
        // the captured row must be this draft's: same length and the same first-maximum token
        if (!lt || (int) ld.size() != n_vocab || (llama_token) (std::max_element(ld.begin(), ld.end()) - ld.begin()) != draft[j]) {
            break;
        }
        // target p: top 20, softmax, top_p 0.95 (smallest prefix reaching 0.95), renormalised
        ord.resize(n_vocab);
        for (int k = 0; k < n_vocab; ++k) ord[k] = k;
        std::partial_sort(ord.begin(), ord.begin() + 20, ord.end(), [lt](int a, int b) { return lt[a] > lt[b]; });
        std::vector<std::pair<int, double>> p;
        double z = 0;
        for (int k = 0; k < 20; ++k) { const double e = std::exp((double) lt[ord[k]] - lt[ord[0]]); p.push_back({ord[k], e}); z += e; }
        double cum = 0; size_t keep = 0;
        for (; keep < p.size(); ++keep) { cum += p[keep].second / z; if (cum >= 0.95) { ++keep; break; } }
        p.resize(std::min(keep, p.size()));
        z = 0; for (auto & e : p) z += e.second;
        for (auto & e : p) e.second /= z;
        double pd = 0; for (auto & e : p) if (e.first == draft[j]) pd = e.second;
        // drafter q
        const float lmax = *std::max_element(ld.begin(), ld.end());
        const double Ts[3] = {0.5, 0.7, 1.0};
        double lse[3] = {0, 0, 0};
        for (int k = 0; k < n_vocab; ++k) for (int t = 0; t < 3; ++t) lse[t] += std::exp((ld[k] - lmax) / Ts[t]);
        double S[3];
        for (int t = 0; t < 3; ++t) { S[t] = 0; for (auto & e : p) S[t] += std::min(e.second, std::exp((ld[e.first] - lmax) / Ts[t]) / lse[t]); }
        for (int k = 0; k < n_vocab; ++k) ord[k] = k;
        std::partial_sort(ord.begin(), ord.begin() + 20, ord.end(), [&ld](int a, int b) { return ld[a] > ld[b]; });
        double SK[2]; const double TK[2] = {0.7, 1.0};
        for (int t = 0; t < 2; ++t) {
            double zk = 0; for (int k = 0; k < 20; ++k) zk += std::exp((ld[ord[k]] - lmax) / TK[t]);
            SK[t] = 0;
            for (auto & e : p) {
                if (std::find(ord.begin(), ord.begin() + 20, e.first) != ord.begin() + 20) {
                    SK[t] += std::min(e.second, std::exp((ld[e.first] - lmax) / TK[t]) / zk);
                }
            }
        }
        fprintf(f, " | %d %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f", draft[j], pd, p[0].second, 1.0 / lse[2],
                S[0], S[1], S[2], SK[0], SK[1]);
    }
    fprintf(f, "\n");
    fflush(f);
    common_inkspec_dft_logits().clear();
}
#include "../../src/llama-ext.h"

extern "C" {
#include "hash/sha256/sha256.h"
}
#include "base64.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <system_error>
#include <atomic>
#include <memory>
#include <limits>
#include <filesystem>
#include <random>
#include <thread>
#include <utility>
#include <chrono>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// LLAMA_SERVER_PREFILL_CANCEL=1: a prompt-only decode whose requests were all cancelled (client gone) stops before
// its next ubatch instead of running to the end of the batch. Unset or 0 = off (default)
static bool server_prefill_cancel() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SERVER_PREFILL_CANCEL");
        return e != nullptr && atoi(e) != 0;
    }();
    return v;
}

// LLAMA_DRAFT_HOT_LIVE=0 disables live rolling OOV promotion during generation (default ON when n_hot > 0).
static bool server_draft_vocab_hot_live_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_DRAFT_HOT_LIVE");
        return e == nullptr || atoi(e) != 0;
    }();
    return v;
}

// thinking-loop guard: LLAMA_SERVER_THINK_LOOP_CLOSE=N closes an open think block after N repeats of one token
// (256 is the intended value). Unset or 0 = off (default)
// non-streaming keep-alive: LLAMA_SERVER_JSON_KEEPALIVE=S sends a space every S seconds while a non-streaming reply
// is not ready yet (after the first S seconds). Unset or 0 = off (default)
static int32_t server_json_keepalive_s() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SERVER_JSON_KEEPALIVE");
        return e ? std::max(0, atoi(e)) : 0;
    }();
    return v;
}

static int32_t server_think_loop_close() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SERVER_THINK_LOOP_CLOSE");
        return e ? std::max(0, atoi(e)) : 256; // default ON at 256 (THINKGUARD 11-24), LLAMA_SERVER_THINK_LOOP_CLOSE=0 turns it off
    }();
    return v;
}

// thinking-loop guard for short periods: LLAMA_SERVER_THINK_LOOP_PERIOD=R closes an open think block once a span of
// 2..16 tokens repeats back to back R times (and the repeated stretch is at least 128 tokens). Unset or 0 = off (default)
constexpr int THINK_LOOP_PERIOD_MAX     = 16;
constexpr int THINK_LOOP_PERIOD_MIN_RUN = 128;
static int32_t server_think_loop_period() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SERVER_THINK_LOOP_PERIOD");
        return e ? std::max(0, atoi(e)) : 0;
    }();
    return v;
}

//
// Contributed by xr1140 (PR #14)
// live MoE routing statistics (GET /experts, enabled with --expert-stats)
//
// A scheduler eval callback watches the router's top-k tensor of every MoE
// layer ("ffn_moe_topk-<il>", i32 [n_expert_used, n_tokens]) and keeps, per
// layer, the newest routings plus a sliding histogram of expert hits.
//

struct expert_stats_state {
    static constexpr size_t WINDOW = 256; // tokens kept for the recent histogram
    static constexpr size_t TAIL   = 16;  // newest routings returned verbatim

    struct layer_stats {
        std::deque<std::vector<int32_t>> ring; // last WINDOW routings, oldest first
        std::vector<uint32_t> recent;          // hits per expert inside the ring
        std::vector<uint64_t> total;           // lifetime hits per expert
        uint64_t n_tokens = 0;
    };

    std::mutex mutex;
    int32_t  n_expert      = 0;
    int32_t  n_expert_used = 0;
    uint64_t n_tokens      = 0; // max over layers
    int32_t  n_expert_model = 0; // expert_count of the model (0 until it is loaded)
    std::vector<layer_stats> layers;

    void ensure_expert(int32_t e) {
        if (e < n_expert) {
            return;
        }
        n_expert = e + 1;
        for (auto & L : layers) {
            L.recent.resize(n_expert, 0);
            L.total.resize(n_expert, 0);
        }
    }
};

static expert_stats_state g_expert_stats;

static bool expert_stats_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    // exact name "ffn_moe_topk-<il>": derived nodes ("... (cont)", "... (reshaped)") of the expert-cache and hot-bank paths
    // carry the same prefix and would count every routing again
    int il = -1;
    int parsed = 0;
    const bool match = sscanf(t->name, "ffn_moe_topk-%d%n", &il, &parsed) == 1 && parsed > 0 && t->name[parsed] == '\0' &&
        il >= 0 && il < 4096 && t->type == GGML_TYPE_I32 && t->ne[0] > 0 && t->ne[2] == 1 && t->ne[3] == 1 &&
        t->nb[0] == sizeof(int32_t) &&
        // a split-bank (EXPMIX) layer passes its bank-slot ids (an I32 cast, llama_expmix_bank_ids) into build_moe_ffn,
        // which names them ffn_moe_topk too: the router's top-k is never a cast
        t->op != GGML_OP_CPY;
    if (ask) {
        return match;
    }
    if (!match) {
        return true;
    }
    const int64_t n_used = t->ne[0];
    const int64_t n_tok  = t->ne[1];
    {
        std::lock_guard<std::mutex> lock(g_expert_stats.mutex);
        // the router's top-k has n_expert_used ids per token
        if (g_expert_stats.n_expert_used > 0 && n_used != g_expert_stats.n_expert_used) {
            return true;
        }
    }
    std::vector<int32_t> buf((size_t) (n_used * n_tok));
    ggml_backend_tensor_get_2d(t, buf.data(), 0, (size_t) n_used * sizeof(int32_t), n_tok, t->nb[1], (size_t) n_used * sizeof(int32_t));

    std::lock_guard<std::mutex> lock(g_expert_stats.mutex);
    auto & st = g_expert_stats;
    if ((size_t) il >= st.layers.size()) {
        st.layers.resize(il + 1);
        for (auto & L : st.layers) {
            L.recent.resize(st.n_expert, 0);
            L.total.resize(st.n_expert, 0);
        }
    }
    if (st.n_expert_used == 0) {
        st.n_expert_used = (int32_t) n_used;
    }
    auto & L = st.layers[il];
    for (int64_t j = 0; j < n_tok; ++j) {
        std::vector<int32_t> ids((size_t) n_used);
        for (int64_t i = 0; i < n_used; ++i) {
            int32_t e = buf[(size_t) (j*n_used + i)];
            // ids past the model's expert count (known after load) are not expert ids: dropped
            if (e < 0 || (st.n_expert_model > 0 && e >= st.n_expert_model)) {
                e = -1;
            }
            ids[(size_t) i] = e;
            if (e >= 0) {
                st.ensure_expert(e);
                L.recent[e]++;
                L.total[e]++;
            }
        }
        L.ring.push_back(std::move(ids));
        if (L.ring.size() > expert_stats_state::WINDOW) {
            for (int32_t e : L.ring.front()) {
                if (e >= 0 && e < st.n_expert && L.recent[e] > 0) {
                    L.recent[e]--;
                }
            }
            L.ring.pop_front();
        }
        L.n_tokens++;
    }
    st.n_tokens = std::max(st.n_tokens, L.n_tokens);
    return true; // returning false would abort the graph
}

static json expert_stats_to_json(bool with_total) {
    std::lock_guard<std::mutex> lock(g_expert_stats.mutex);
    const auto & st = g_expert_stats;
    json layers = json::array();
    for (size_t il = 0; il < st.layers.size(); ++il) {
        const auto & L = st.layers[il];
        if (L.n_tokens == 0) {
            continue;
        }
        json tail = json::array();
        const size_t start = L.ring.size() > expert_stats_state::TAIL ? L.ring.size() - expert_stats_state::TAIL : 0;
        for (size_t k = start; k < L.ring.size(); ++k) {
            tail.push_back(L.ring[k]);
        }
        json j = {
            {"il",       il},
            {"n_tokens", L.n_tokens},
            {"tokens",   tail},
            {"recent",   L.recent},
        };
        if (with_total) {
            j["total"] = L.total;
        }
        layers.push_back(std::move(j));
    }
    return json {
        {"n_expert",      st.n_expert},
        {"n_expert_used", st.n_expert_used},
        {"n_tokens",      st.n_tokens},
        {"window",        expert_stats_state::WINDOW},
        {"tail",          expert_stats_state::TAIL},
        {"layers",        layers},
    };
}

// GPU verification of MTP/draft tokens (argmax or the full sampler chain on the backend, only token ids
// downloaded) is opt-in, via LLAMA_MTP_GPU_VERIFY:
//
//   unset, "0"  off - every draft is verified on the CPU, as before
//   "greedy"    the greedy path only (one argmax over the verification rows)
//   "1"         the greedy path and the sampled path (the whole chain over the row block)
//
// The sampled path holds a [n_vocab, n_rows] working set per sequence, which is too much memory to take by
// default at long context, so it stays behind "1". Any other value is treated as off.
// DSPINE-FU S4 probe: LLAMA_SPEC_ROUND_LOG=<file> appends one line per generation step of every slot:
//   "R <task> <n_gen before the step> <draft width, 0 = plain step> <tokens committed> <us since the previous step, -1 = first>"
// so two runs that generate the same text can be aligned by generated-token index. Unset (default): no file, no cost.
static FILE * server_spec_round_log() {
    static FILE * f = [] {
        const char * p = getenv("LLAMA_SPEC_ROUND_LOG");
        return p && *p ? fopen(p, "a") : nullptr;
    }();
    return f;
}

// MTPPUNCT LLAMA_SPEC_TOKLOG=<file>: one line per first verify of a speculative round (not the replay pass), for
// acceptance-by-token-class analysis. Pure logging, default off (unset = no file, no work):
//   "R <slot> <task> <n_gen> <n_past> <t_us> <prev> <n_draft> <n_acc> <first_rescue> <path> |"
//   then per draft position j: " <d_j>,<q(d_j)>,<q top-1>,<q entropy nats>,<|q|>,<p top-1>,<p(d_j)>,<sum min(p,q)>"
//   then " | <committed ids>". prev = the token the draft follows, n_acc = drafts kept (mode bias included),
//   first_rescue = first mode-biased rescue (-1 none), path p = p/q rows, s = synth probs, i = id match.
//   q fields are -1 when the row has no draft distribution; p fields are -1 where the verifier did not expose them.
static FILE * server_spec_toklog() {
    static FILE * f = []() -> FILE * {
        const char * p = getenv("LLAMA_SPEC_TOKLOG");
        if (!p || !*p) {
            return nullptr;
        }
        FILE * fp = fopen(p, "a");
        if (!fp) {
            LOG_ERR("srv  spec_toklog: failed to open '%s' (errno=%d)\n", p, errno);
            return nullptr;
        }
        LOG_INF("srv  spec_toklog: logging speculative rounds to '%s'\n", p);
        return fp;
    }();
    return f;
}

// DSPINE-FU S4 forced probe: LLAMA_SPEC_FORCE_TOKENS=<file of whitespace-separated token ids> makes the committed
// tokens follow the file (one cursor across requests; LLAMA_SPEC_FORCE_SKIP_TASKS=<n> leaves the first n tasks
// unforced, e.g. a warm request). Drafts are still verified by the real rule: that count feeds the depth controllers
// and the round log, only the committed text is replaced. Unset (default): no effect.
struct server_spec_force {
    std::vector<llama_token> toks;
    int skip = 0, n_tasks = 0, task = -1;
    size_t base = 0, end = 0;
    static server_spec_force & get() {
        static server_spec_force f = [] {
            server_spec_force r;
            if (const char * p = getenv("LLAMA_SPEC_FORCE_TOKENS"); p && *p) {
                FILE * fp = fopen(p, "r");
                GGML_ASSERT(fp && "LLAMA_SPEC_FORCE_TOKENS");
                for (int t; fscanf(fp, "%d", &t) == 1;) { r.toks.push_back(t); }
                fclose(fp);
                const char * k = getenv("LLAMA_SPEC_FORCE_SKIP_TASKS");
                r.skip = k ? atoi(k) : 0;
                fprintf(stderr, "spec force: %zu tokens, skip %d tasks\n", r.toks.size(), r.skip);
            }
            return r;
        }();
        return f;
    }
    // rewrite ids (the accepted draft prefix + the target token) to follow the file; false = this task is not forced
    bool apply(int task_id, int n_gen, const llama_tokens & draft, llama_tokens & ids) {
        if (toks.empty()) { return false; }
        if (task_id != task) { task = task_id; n_tasks++; base = end; }
        if (n_tasks <= skip || base + n_gen >= toks.size()) { return false; }
        llama_tokens out;
        for (size_t i = 0; base + n_gen + i < toks.size(); ++i) {
            out.push_back(toks[base + n_gen + i]);
            if (i >= draft.size() || draft[i] != out.back()) { break; }
        }
        ids = std::move(out);
        end = base + n_gen + ids.size();
        return true;
    }
};

static void server_spec_toklog_round(FILE * f, int slot_id, int task_id, int n_gen, int n_past, llama_token prev,
        const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, char path,
        const llama_tokens & committed, int first_rescue, const std::vector<float> & top1, const std::vector<float> & pq) {
    fprintf(f, "R %d %d %d %d %lld %d %zu %zu %d %c |", slot_id, task_id, n_gen, n_past, (long long) ggml_time_us(), prev,
            draft.size(), committed.empty() ? (size_t) 0 : committed.size() - 1, first_rescue, path);
    for (size_t j = 0; j < draft.size(); ++j) {
        double qd = -1, q1 = -1, qh = -1;
        int qn = -1;
        if (j < draft_q.size() && !draft_q[j].empty()) {
            double z = 0;
            for (const auto & c : draft_q[j]) z += c.p;
            qd = 0; q1 = 0; qh = 0; qn = (int) draft_q[j].size();
            for (const auto & c : draft_q[j]) {
                const double pc = z > 0 ? c.p / z : 0.0;
                if (c.id == draft[j]) qd = pc;
                q1 = std::max(q1, pc);
                if (pc > 0) qh -= pc * std::log(pc);
            }
        }
        const float p1 = j < top1.size() ? top1[j] : -1.0f;
        const float pd = 2 * j + 1 < pq.size() ? pq[2 * j] : -1.0f;
        const float sm = 2 * j + 1 < pq.size() ? pq[2 * j + 1] : -1.0f;
        fprintf(f, " %d,%.4f,%.4f,%.4f,%d,%.4f,%.4f,%.4f", draft[j], qd, q1, qh, qn, p1, pd, sm);
    }
    fprintf(f, " |");
    for (const auto id : committed) fprintf(f, " %d", id);
    fprintf(f, "\n");
    fflush(f);
}

// LLAMA_SERVER_PIT=1: allow the served-distribution calibration gate (request field "pit": true). Off by default; with it
// off a request's "pit" only gets an explanatory note back and nothing is computed.
static bool server_pit_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SERVER_PIT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static bool server_mtp_gpu_verify_enabled() {
    const char * gpu_verify = std::getenv("LLAMA_MTP_GPU_VERIFY");
    return gpu_verify != nullptr &&
        (std::strcmp(gpu_verify, "greedy") == 0 || std::strcmp(gpu_verify, "1") == 0);
}

// [MBFIX] Default to beat's kept count under strict mode-biased (--spec-mb-kappa=3.0);
// LLAMA_SPEC_MB_CTRL=exact restores feeding the exact-rule count to the adaptive depth controller.
static bool server_mb_ctrl_exact() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SPEC_MB_CTRL");
        return e != nullptr && std::strcmp(e, "exact") == 0;
    }();
    return on;
}

// Top-K candidate download for CPU p/q verification (works with mb-MTP): the card sends the K best logits of each
// verification row instead of the whole 248K-wide row. On by default; LLAMA_MTP_TOPK_VERIFY=0 turns it off.
// [HOSTGAP08] K is the chain's top-k (20 in the presets), which the card's tiled / split top-k takes in one pass, so the
// radix select (GGML_CUDA_TOPK_SELECT, which also changes other top-k ops of the process) is no longer switched on here.
static bool server_mtp_topk_verify_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_MTP_TOPK_VERIFY");
        return e == nullptr || std::atoi(e) != 0; // [HOSTGAP08] default on
    }();
    return on;
}

static bool server_parse_mode_flag(const char * e) {
    if (!e || e[0] == '\0') {
        return false;
    }
    if (std::strcmp(e, "check") == 0 ||
            std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0 ||
            std::strcmp(e, "on") == 0 || std::strcmp(e, "ON") == 0 ||
            std::strcmp(e, "yes") == 0 || std::strcmp(e, "YES") == 0) {
        return true;
    }
    if (std::strcmp(e, "0") == 0 ||
            std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
            std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0 ||
            std::strcmp(e, "no") == 0 || std::strcmp(e, "NO") == 0) {
        return false;
    }
    return std::atoi(e) != 0;
}

// [Q4S-WIN] LLAMA_Q4S_WIN / GGML_CUDA_Q4S_WIN (default off): whole-window single-graph capture & zero-sync verify/decode.
static bool server_q4s_win_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_Q4S_WIN");
        if (!e || e[0] == '\0') {
            e = std::getenv("GGML_CUDA_Q4S_WIN");
        }
        return server_parse_mode_flag(e);
    }();
    return on;
}

// [TOPK-PLAIN] LLAMA_TOPK_PLAIN=1 (default off, or on when LLAMA_Q4S_WIN=1 and unset): a slot that does not speculate
// also takes the top-K candidate download, so a plain step copies K logits per slot from the card instead of the whole
// vocabulary row. Same eligibility as the verify download (chain starts with [bans,] top-k <= 64, temp > 0, no grammar
// / n_probs / mirostat), else unchanged.
static bool server_topk_plain_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_TOPK_PLAIN");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) == 1;
        }
        return server_q4s_win_enabled();
    }();
    return on;
}

// [Q4S-WIN] Re-arm GPU top-K candidate download once a closed think block reaches REASONING_BUDGET_DONE
// with only single-token -INFINITY start-tag bans (LLAMA_Q4S_WIN_TOPK_REARM=0 disables; default follows Q4S_WIN).
static bool server_q4s_win_topk_rearm_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_Q4S_WIN_TOPK_REARM");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return server_q4s_win_enabled();
    }();
    return on;
}

// [SELFCOMMIT] LLAMA_SELFCOMMIT=1 / GGML_CUDA_SELFCOMMIT=1 (default off): hold ctx_tgt synchronization across
// post_decode() after decode()'s sync on plain generation steps so sampling skips the redundant 2nd stream sync.
static bool server_selfcommit_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SELFCOMMIT");
        if (!e || e[0] == '\0') {
            e = std::getenv("GGML_CUDA_SELFCOMMIT");
        }
        return server_parse_mode_flag(e);
    }();
    return on;
}

static bool server_mtp_gpu_verify_sampled_enabled() {
    const char * gpu_verify = std::getenv("LLAMA_MTP_GPU_VERIFY");
    return gpu_verify != nullptr && std::strcmp(gpu_verify, "1") == 0;
}

// copy mode rollback knobs (read once; they only act when --spec-copy-tail > 0)
//   LLAMA_SPEC_COPY_INPLACE    1 (default): a draft longer than n_rs_seq whose reject is <= n_rs_seq deep is rolled
//                              back in place; 0: every partial accept of such a draft restores its checkpoint
//   LLAMA_SPEC_COPY_CKPT_STALE tokens a wide-round checkpoint may lag behind the round that reuses it (default 128;
//                              0: checkpoint every wide round). A restore from a reused checkpoint re-decodes the gap.
//   LLAMA_SPEC_COPY_TAIL_CAP   -1 (default): cap the tail at n_rs_seq on a recurrent/hybrid target; 0: no cap;
//                              N > 0: cap at N
// [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1 (default off): see llama_gdn_fold_ahead (the library reads the same env)
static bool server_gdn_fold_ahead() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_GDN_FOLD_AHEAD");
        return e != nullptr && strcmp(e, "0") != 0 && strcmp(e, "") != 0;
    }();
    return v;
}

static bool server_copy_inplace() {
    static const bool v = common_speculative_copy_params::env_int("LLAMA_SPEC_COPY_INPLACE", 1, 0, 1) != 0;
    return v;
}

// LLAMA_SERVER_RESERVE_NO_REOPEN (default on, =0 turns it off): after the answer reserve closes the think block it stays closed.
static bool server_reserve_no_reopen() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SERVER_RESERVE_NO_REOPEN");
        return e == nullptr || atoi(e) > 0;
    }();
    return v;
}

// NaN guard (LLAMA_SERVER_NAN_GUARD=0 turns it off).
// A NaN or +inf logit on the sampled row means the forward pass produced garbage; sampling from it
// gives junk tokens and the slot's cached state would poison later turns. O(1) per token: only the sampled candidate
// is read (a NaN hidden state makes every logit NaN). -inf is legal (masked tokens) and is not flagged.
// LLAMA_SERVER_NAN_GUARD_INJECT=<n> (test only) trips the guard from the n-th generated token of every request.
static bool server_nan_guard_on() {
    static const bool v = common_speculative_copy_params::env_int("LLAMA_SERVER_NAN_GUARD", 1, 0, 1) != 0;
    return v;
}

static int32_t server_nan_guard_inject() {
    static const int32_t v = common_speculative_copy_params::env_int("LLAMA_SERVER_NAN_GUARD_INJECT", 0, 0, 1 << 30);
    return v;
}

static bool server_sampled_logit_bad(common_sampler * smpl, int32_t n_gen_next) {
    if (!server_nan_guard_on()) {
        return false;
    }
    if (server_nan_guard_inject() > 0 && n_gen_next >= server_nan_guard_inject()) {
        return true;
    }
    const llama_token_data_array * cur_p = common_sampler_get_candidates(smpl, false);
    if (cur_p == nullptr || cur_p->data == nullptr || cur_p->selected < 0 || (size_t) cur_p->selected >= cur_p->size) {
        return false; // compact backend greedy output: no candidates to check
    }
    const float logit = cur_p->data[cur_p->selected].logit;
    return std::isnan(logit) || logit == INFINITY;
}

static int32_t server_copy_ckpt_stale() {
    static const int32_t v = common_speculative_copy_params::env_int("LLAMA_SPEC_COPY_CKPT_STALE", 128, 0, 1024);
    return v;
}

static int32_t server_copy_tail_cap() {
    static const int32_t v = common_speculative_copy_params::env_int("LLAMA_SPEC_COPY_TAIL_CAP", -1, -1, 64);
    return v;
}

//   LLAMA_SPEC_COPY_ROWS       verify rows a copy round may use, block + tail + the sampled token (default 8: the
//                              dense kernels switch path at 9 rows and a 9-row verify costs ~2x an 8-row one); 0: no cap
static int32_t server_copy_rows() {
    static const int32_t v = common_speculative_copy_params::env_int("LLAMA_SPEC_COPY_ROWS", 8, 0, 64);
    return v;
}

// with keep-base on, a copy round never passes the widest batch that keeps its pre-round plane, so every wide copy
// round takes the keep-base branch (no round falls back to a checkpoint)
static int32_t server_copy_rows_kb() {
    const int32_t rows = server_copy_rows();
    const int32_t kb   = (int32_t) llama_n_rs_keep_base();
    if (kb <= 0) {
        return rows;
    }
    return rows > 0 ? std::min(rows, kb) : kb;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    // Account for draft modes enabled by convenience flags before their types are added.
    int32_t n_max = common_speculative_n_max(&params.speculative);
    if (params.speculative.draft.dflash || params.speculative.draft.eagle3) {
        n_max = std::max(n_max, params.speculative.draft.n_max);
    }
    // copy mode: a wide round verifies the drafter's block plus the lookup tail
    n_max += common_speculative_copy_tail(&params.speculative);
    // copy-first: a span round verifies up to copy_first tokens instead of the block
    n_max = std::max(n_max, params.speculative.copy_first);
    // hybrid 4-gram relay: size verify output rows for AIMD span width on 1u; on multi-user stay within the drafter's own width
    const int32_t hm_max = common_speculative_hybrid_ngram_max(&params.speculative);
    if (hm_max > 0 && params.n_parallel <= 1) {
        n_max = std::max(n_max, hm_max);
    }

    auto result = common_speculative_get_output_limits(common_context_n_batch(params), params.n_parallel, n_max);

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
[[maybe_unused]] static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

struct server_shared_draft_device_config {
    bool prepared = false;
    size_t n_weight_devices = 0;
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> tensor_split;
};

static std::vector<ggml_backend_dev_t> server_configured_devices(const common_params & params) {
    std::vector<ggml_backend_dev_t> result;
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t device : params.devices) {
            if (device == nullptr) {
                break;
            }
            result.push_back(device);
        }
        return result;
    }

    std::vector<ggml_backend_dev_t> rpc_devices;
    std::vector<ggml_backend_dev_t> gpu_devices;
    ggml_backend_dev_t igpu_device = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
        if (type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (igpu_device == nullptr) {
                igpu_device = device;
            }
            continue;
        }
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        if (reg && std::string(ggml_backend_reg_name(reg)) == "RPC") {
            rpc_devices.push_back(device);
            continue;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(device, &props);
        const bool duplicate = std::any_of(gpu_devices.begin(), gpu_devices.end(), [&](ggml_backend_dev_t existing) {
            ggml_backend_dev_props existing_props;
            ggml_backend_dev_get_props(existing, &existing_props);
            return props.device_id && existing_props.device_id &&
                   std::string(props.device_id) == existing_props.device_id;
        });
        if (!duplicate) {
            gpu_devices.push_back(device);
        }
    }

    result.insert(result.end(), rpc_devices.begin(), rpc_devices.end());
    result.insert(result.end(), gpu_devices.begin(), gpu_devices.end());
    if (gpu_devices.empty() && igpu_device != nullptr) {
        result.push_back(igpu_device);
    }
    return result;
}

static std::vector<ggml_backend_dev_t> server_target_fit_devices(const common_params & params) {
    std::vector<ggml_backend_dev_t> devices = server_configured_devices(params);
    if (params.split_mode != LLAMA_SPLIT_MODE_NONE) {
        return devices;
    }
    if (params.main_gpu < 0 || (size_t) params.main_gpu >= devices.size()) {
        return {};
    }
    return { devices[params.main_gpu] };
}

static server_shared_draft_device_config server_prepare_shared_draft_devices(const common_params & params) {
    server_shared_draft_device_config result;
    const auto & types = params.speculative.types;
    const bool has_shared_draft =
        std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != types.end() ||
        std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != types.end();
    if (!has_shared_draft) {
        return result;
    }

    const std::vector<ggml_backend_dev_t> target_devices =
        params.speculative.auto_qwen4_dflash2 ? server_target_fit_devices(params) : server_configured_devices(params);

    const auto & draft_devices = params.speculative.draft.devices;
    const bool automatic = draft_devices.empty();
    const bool cpu_only = !automatic && draft_devices.front() == nullptr;

    std::vector<ggml_backend_dev_t> weight_devices;
    if (!automatic && !cpu_only) {
        for (ggml_backend_dev_t device : draft_devices) {
            if (device == nullptr) {
                break;
            }
            if (std::find(weight_devices.begin(), weight_devices.end(), device) == weight_devices.end()) {
                weight_devices.push_back(device);
            }
        }
    }

    if (automatic) {
        if (target_devices.empty()) {
            return result;
        }

        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            const char * env_dev = std::getenv("GGML_TS_DRAFT_ONE_CARD");
            if (env_dev != nullptr && env_dev[0] != '\0') {
                if (std::strcmp(env_dev, "off") == 0 || std::strcmp(env_dev, "-1") == 0) {
                    return result;
                }
                char * end = nullptr;
                const long idx = std::strtol(env_dev, &end, 10);
                if (end == env_dev || *end != '\0' || idx < 0 || (size_t) idx >= target_devices.size()) {
                    return result;
                }
                weight_devices.push_back(target_devices[(size_t) idx]);
            }
        }

        if (weight_devices.empty()) {
            const bool is_dspark = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != types.end();
            const char * split_env = std::getenv("LLAMA_DSPARK_LAYER_SPLIT");
            const bool allow_layer_split = split_env == nullptr || std::strcmp(split_env, "0") != 0;
            uint64_t draft_bytes = 0;
            if (is_dspark && params.split_mode == LLAMA_SPLIT_MODE_TENSOR && target_devices.size() > 1 &&
                    allow_layer_split && !params.speculative.draft.mparams.path.empty()) {
                std::error_code ec;
                draft_bytes = std::filesystem::file_size(std::filesystem::u8path(params.speculative.draft.mparams.path), ec);
                if (ec) {
                    draft_bytes = 0;
                }
            }
            if (draft_bytes >= (2ull << 30)) {
                // Large multi-layer DSpark (>= 2 GiB, e.g. DeepSeek-V4.1 4.6 GiB 3-layer DSpark):
                // splitting across target GPUs under -sm layer avoids a 6 GiB single-card VRAM cliff
                // that would starve BOTH cards' symmetric EP2 MoE expert cache.
                weight_devices = target_devices;
                SRV_INF("[spec] auto-splitting large DSpark drafter (%.2f GiB) across %zu GPUs (-sm layer) to preserve EP2 expert cache\n",
                        (double) draft_bytes / (1024.0 * 1024.0 * 1024.0), weight_devices.size());
            } else {
                ggml_backend_dev_t target_primary = nullptr;
                if (params.main_gpu >= 0) {
                    if (!params.devices.empty() && (size_t) params.main_gpu < params.devices.size()) {
                        target_primary = params.devices[params.main_gpu];
                    } else if (params.devices.empty() && (size_t) params.main_gpu < target_devices.size()) {
                        target_primary = target_devices[params.main_gpu];
                    }
                }

                ggml_backend_dev_t draft_primary = nullptr;
                size_t draft_free = 0;
                for (ggml_backend_dev_t device : target_devices) {
                    if (target_devices.size() > 1 && device == target_primary) {
                        continue;
                    }
                    size_t free = 0;
                    size_t total = 0;
                    ggml_backend_dev_memory(device, &free, &total);
                    if (draft_primary == nullptr || free > draft_free) {
                        draft_primary = device;
                        draft_free = free;
                    }
                }

                GGML_ASSERT(draft_primary != nullptr);
                weight_devices.push_back(draft_primary);
                SRV_INF("[spec] auto-selected %s as the primary draft device\n", ggml_backend_dev_name(draft_primary));
            }
        }
    }

    result.devices = weight_devices;
    size_t n_added = 0;
    const bool skip_extra_target_devs = params.split_mode == LLAMA_SPLIT_MODE_TENSOR &&
            weight_devices.size() == 1 &&
            std::find(target_devices.begin(), target_devices.end(), weight_devices[0]) != target_devices.end();
    if (!skip_extra_target_devs) {
        for (ggml_backend_dev_t device : target_devices) {
            if (std::find(result.devices.begin(), result.devices.end(), device) == result.devices.end()) {
                result.devices.push_back(device);
                n_added++;
            }
        }
    }
    result.devices.push_back(nullptr);

    result.prepared = true;
    result.n_weight_devices = weight_devices.size();
    result.tensor_split.resize(result.n_weight_devices, 0.0f);
    if (result.n_weight_devices == 1) {
        result.tensor_split[0] = 1.0f;
    } else if (result.n_weight_devices > 1) {
        bool has_user_split = false;
        for (size_t i = 0; i < result.n_weight_devices; i++) {
            result.tensor_split[i] = params.tensor_split[i];
            has_user_split = has_user_split || result.tensor_split[i] != 0.0f;
        }
        if (!has_user_split) {
            std::vector<size_t> free_vec(result.n_weight_devices, 0);
            for (size_t i = 0; i < result.n_weight_devices; i++) {
                size_t free = 0;
                size_t total = 0;
                ggml_backend_dev_memory(weight_devices[i], &free, &total);
                free_vec[i] = free;
                result.tensor_split[i] = std::max(1.0f, (float) (free / (1024 * 1024)));
            }
            // On asymmetric 2-GPU systems (e.g. headed GPU 0 with >= 512 MiB less free VRAM than headless GPU 1),
            // bias a 3-layer DSpark split to 1 layer on the tighter card + 2 layers + output on the roomier card
            // so both cards retain maximum symmetric EP2 MoE expert cache headroom.
            if (result.n_weight_devices == 2) {
                const size_t asym = 512ull << 20;
                if (free_vec[0] + asym < free_vec[1]) {
                    result.tensor_split[0] = 0.24f;
                    result.tensor_split[1] = 0.76f;
                } else if (free_vec[1] + asym < free_vec[0]) {
                    result.tensor_split[0] = 0.76f;
                    result.tensor_split[1] = 0.24f;
                }
            }
        }
    }

    if (cpu_only && n_added > 0) {
        SRV_INF("[spec] added %zu target device(s) to the CPU draft scheduler for shared tensors\n", n_added);
    } else if (!automatic && n_added > 0) {
        SRV_INF("[spec] added %zu target device(s) to the draft scheduler for shared tensors\n", n_added);
    }
    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

static const char * slot_state_name(int state) {
    switch (state) {
        case SLOT_STATE_IDLE:              return "idle";
        case SLOT_STATE_WAIT_OTHER:        return "wait_other";
        case SLOT_STATE_STARTED:           return "started";
        case SLOT_STATE_PROCESSING_PROMPT: return "processing_prompt";
        case SLOT_STATE_DONE_PROMPT:       return "done_prompt";
        case SLOT_STATE_GENERATING:        return "generating";
    }
    return "unknown";
}

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t decision_order = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
        llama_seq_id seq = -1; // UZU-1T: sequence of a tree verify row (-1 = the slot's own)
        bool tree_hidden = false; // TREE1SEQ: an extra tree column (the slot's sequence for the target, hidden from the drafter)
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    // in-call checkpoints: the slot whose prompt crosses these checkpoint spots without ending the batch there; the
    // decode copies the state at each spot and the checkpoints are made after it. No other slot joins such a batch.
    int32_t                   ckpt_slot = -1;
    std::vector<llama_pos>    ckpt_spots;
    std::vector<bool>         ckpt_branch;
    std::vector<bool>         ckpt_pinned;
    std::vector<const char *> ckpt_reason;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // TREE1SEQ: after the target decode of the view [off, off + view.size()), the extra tree columns move to a sequence
    // the drafter skips (it takes the target rows of its own sequences only; the winning branch goes to it at commit)
    void tree1seq_hide(int32_t off, llama_seq_id seq_hidden) {
        for (int32_t i = 0; i < view.size() && off + i < size(); ++i) {
            if (tokens[off + i].tree_hidden) {
                view.tokens[i].seq_id = seq_hidden;
            }
        }
    }

    // UZU-1T: a tree verify row of slot id_slot on its own sequence
    bool add_tree(int32_t id_slot, llama_seq_id seq, llama_token token, llama_pos pos, bool output) {
        if (!add(id_slot, token, pos, output, false)) {
            return false;
        }
        tokens.back().seq = seq;
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
        ckpt_slot         = -1;
        ckpt_spots.clear();
        ckpt_branch.clear();
        ckpt_pinned.clear();
        ckpt_reason.clear();
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_decision_order(int32_t idx, int32_t order) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_order = order;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.seq >= 0 ? t.seq : t.id_slot, t.output);
            }
            view.tokens.back().decision_order = t.decision_order;
        }
    }
};

// [D56] Depth-mix diagnostic (opt-in: LLAMA_SPEC_DEPTH_MIX=4:5): every round draws its draft depth uniformly from the
// list (each capped by the drafter's n_max; RNG seed LLAMA_SPEC_DEPTH_MIX_SEED, default 1). Several depths then share
// one text and one mix of round starts, so their per-position acceptance can be compared without text-to-text spread.
// Exact p/q verification keeps the output distribution for any per-round depth; with LLAMA_TRACE=1 the
// "accepted k/n draft tokens" lines carry each round's depth n.
struct spec_depth_mix {
    std::vector<int> depths;
    std::mt19937     rng;

    static spec_depth_mix & get() {
        static spec_depth_mix m = [] {
            spec_depth_mix r;
            if (const char * e = getenv("LLAMA_SPEC_DEPTH_MIX")) {
                // any non-digit separates entries (4,5 or 4:5 or 4/5/6)
                int d = 0;
                for (const char * c = e; ; ++c) {
                    if (*c >= '0' && *c <= '9') {
                        d = d * 10 + (*c - '0');
                        continue;
                    }
                    if (d > 0) {
                        r.depths.push_back(d);
                    }
                    d = 0;
                    if (*c == '\0') {
                        break;
                    }
                }
            }
            const char * se = getenv("LLAMA_SPEC_DEPTH_MIX_SEED");
            r.rng.seed(se ? (uint32_t) strtoul(se, nullptr, 10) : 1u);
            return r;
        }();
        return m;
    }

    int pick() {
        if (depths.empty()) {
            return 0;
        }
        std::uniform_int_distribution<size_t> u(0, depths.size() - 1);
        return depths[u(rng)];
    }
};

// BL6a: expected-throughput draft depth controller (opt-in: LLAMA_SPEC_ADAPT_COST=1).
// Keeps EWMAs of the conditional acceptance at each draft position and of the wall cost of a
// speculative round per draft width (draft + verify + sampling), then picks the depth d that
// maximises expected committed tokens per unit time, (1 + sum_{k<=d} prod_{i<=k} p_i) / t(d).
// The chosen depth is applied through the per-slot draft params n_max, so the drafter's own
// ceiling stays the upper bound. Past-round statistics only: the sampled output distribution is
// unchanged. Tunables: LLAMA_SPEC_ADAPT_FLOOR (2), LLAMA_SPEC_ADAPT_ALPHA (0.05),
// LLAMA_SPEC_ADAPT_EXPLORE (refresh a neighbouring width every N rounds, 64; 0 = off),
// LLAMA_SPEC_ADAPT_HYST (relative score gain needed to switch, 0.02).
struct spec_adapt_ctrl {
    static bool   enabled()       { static const bool   v = [] { const char * s = getenv("LLAMA_SPEC_ADAPT_COST");    return s && s[0] == '1'; }(); return v; }
    static int    floor_depth()   { static const int    v = [] { const char * s = getenv("LLAMA_SPEC_ADAPT_FLOOR");   return s ? std::max(1, atoi(s)) : 2; }(); return v; }
    static double alpha()         { static const double v = [] { const char * s = getenv("LLAMA_SPEC_ADAPT_ALPHA");   return s ? atof(s) : 0.05; }(); return v; }
    static int    explore_every() { static const int    v = [] { const char * s = getenv("LLAMA_SPEC_ADAPT_EXPLORE"); return s ? std::max(0, atoi(s)) : 64; }(); return v; }
    static double hysteresis()    { static const double v = [] { const char * s = getenv("LLAMA_SPEC_ADAPT_HYST");    return s ? atof(s) : 0.02; }(); return v; }

    std::vector<double> p;    // [n_max]     conditional acceptance EWMA at draft position k
    std::vector<double> t_us; // [n_max + 1] round cost EWMA by draft width
    std::vector<int>    t_n;  // [n_max + 1] samples per width
    int cur         = 0;      // depth chosen for the next draft
    int rounds      = 0;
    int n_switch    = 0;
    int explore_dir = 1;

    bool active() const { return !p.empty(); }

    void reset(int n_max) {
        p.assign(n_max, 0.85);
        t_us.assign(n_max + 1, 0.0);
        t_n.assign(n_max + 1, 0);
        cur = n_max; // warm start at the ceiling (BL6b); the controller descends if it pays
        rounds = 0; n_switch = 0; explore_dir = 1;
    }

    // one verification result: n_draft drafted, n_accepted accepted, round_us wall time since the previous accept
    void observe(int n_draft, int n_accepted, int64_t round_us) {
        if (!active() || n_draft <= 0) {
            return;
        }
        const double a = alpha();
        for (int k = 0; k < n_accepted && k < (int) p.size(); ++k) {
            p[k] += a * (1.0 - p[k]);
        }
        if (n_accepted < n_draft && n_accepted < (int) p.size()) {
            p[n_accepted] += a * (0.0 - p[n_accepted]);
        }
        if (round_us > 0 && n_draft < (int) t_us.size()) {
            // skip the first timed round of each width (may record a CUDA graph)
            if (t_n[n_draft] == 1) {
                t_us[n_draft] = (double) round_us;
            } else if (t_n[n_draft] >= 2) {
                const double clamped = std::min((double) round_us, 2.0 * t_us[n_draft]);
                t_us[n_draft] += a * (clamped - t_us[n_draft]);
            }
            t_n[n_draft]++;
        }
        rounds++;
    }

    double expected_tokens(int d) const {
        double e = 1.0, prod = 1.0;
        for (int k = 0; k < d && k < (int) p.size(); ++k) {
            prod *= p[k];
            e += prod;
        }
        return e;
    }

    // depth for the next draft
    int pick() {
        const int n_max = (int) p.size();
        if (n_max <= 0) {
            return 0;
        }
        const int lo = std::min(floor_depth(), n_max);
        cur = std::max(lo, std::min(cur, n_max));

        // bootstrap: an unmeasured width next to the current one is tried before any comparison
        for (int d : { cur - 1, cur + 1 }) {
            if (d >= lo && d <= n_max && t_n[d] < 2 && t_n[cur] >= 5) {
                return d;
            }
        }
        // periodic refresh of a neighbouring width so a stale cost estimate cannot pin the depth
        const int ex = explore_every();
        if (ex > 0 && rounds > 0 && rounds % ex == 0) {
            int cand = cur + explore_dir;
            explore_dir = -explore_dir;
            if (cand < lo || cand > n_max) {
                cand = cur - (cand - cur);
            }
            if (cand >= lo && cand <= n_max && cand != cur) {
                return cand;
            }
        }
        const double cur_score = t_n[cur] >= 2 && t_us[cur] > 0.0 ? expected_tokens(cur) / t_us[cur] : 0.0;
        int    best       = cur;
        double best_score = cur_score;
        for (int d = lo; d <= n_max; ++d) {
            if (d == cur || t_n[d] < 2 || t_us[d] <= 0.0) {
                continue;
            }
            const double sc = expected_tokens(d) / t_us[d];
            if (sc > best_score * (1.0 + hysteresis())) {
                best = d; best_score = sc;
            }
        }
        if (best != cur) {
            n_switch++;
            cur = best;
        }
        return cur;
    }

    std::string summary() const {
        std::string out = string_format("depth=%d switches=%d rounds=%d p=(", cur, n_switch, rounds);
        for (size_t k = 0; k < p.size(); ++k) {
            out += string_format("%s%.3f", k ? " " : "", p[k]);
        }
        out += ") t_us=(";
        for (size_t w = 1; w < t_us.size(); ++w) {
            out += string_format("%sw%zu:%.0f/%d", w > 1 ? " " : "", w, t_us[w], t_n[w]);
        }
        out += ")";
        return out;
    }
};

// LLAMA_RTB_REQDEPTH=1 (default off, 24DENSE-RAG): the cost-model depth in per-request mode: the ceiling of the MTP
// streak window is picked per request from that request's measured acceptance (speculative-cost-depth.h)
static bool server_rtb_reqdepth() {
    static const bool v = rtb::env_on("LLAMA_RTB_REQDEPTH") && !spec_adapt_ctrl::enabled();
    return v;
}

// LLAMA_RTB_COSTDEPTH=1: cost-model draft depth (speculative-cost-depth.h); default off. LLAMA_RTB_REQDEPTH=1 runs the
// same controller per request.
static bool server_rtb_costdepth() {
    static const bool v = [] {
        const bool on = (rtb::env_on("LLAMA_RTB_COSTDEPTH") || server_rtb_reqdepth()) && !spec_adapt_ctrl::enabled();
        if (on) {
            LOG_INF("%s: cost-model draft depth enabled (LLAMA_RTB_COSTDEPTH=1 or LLAMA_RTB_REQDEPTH=1)\n", "server_rtb_costdepth");
        }
        return on;
    }();
    return v;
}

// LLAMA_RTB_CKPTGAP=1 (default off): prompt checkpoints spread over the whole checkpoint budget. Along a long prompt
// the spacing is n_prompt / (budget - 3) (3 kept for the end spots), floored at LLAMA_RTB_CKPTGAP_MIN (1024) and capped
// at --checkpoint-min-step, so an edit in the middle of a long prompt resumes near it. A full list drops the
// checkpoint whose removal leaves the shortest uncovered gap (never the newest-position one), not the oldest.
// Prefill batching is unchanged (checkpoints go at batch starts), so a cold prompt computes as before.
static bool server_rtb_ckptgap() {
    static const bool v = [] {
        const bool on = rtb::env_on("LLAMA_RTB_CKPTGAP");
        if (on) {
            LOG_INF("%s: checkpoint gap control enabled (LLAMA_RTB_CKPTGAP=1)\n", "server_rtb_ckptgap");
        }
        return on;
    }();
    return v;
}

static int64_t server_rtb_ckptgap_min() {
    static const int64_t lo = (int64_t) rtb::env_num("LLAMA_RTB_CKPTGAP_MIN", 1024, 1, 1 << 30);
    return lo;
}

static int64_t server_rtb_ckptgap_step(int64_t n_prompt, int32_t n_ckpt, int32_t min_step) {
    if (min_step <= 0) {
        return min_step; // no minimum spacing configured: as before
    }
    const int64_t step = n_prompt / std::max<int32_t>(1, n_ckpt - 3);
    return std::min<int64_t>(min_step, std::max<int64_t>(server_rtb_ckptgap_min(), step));
}

static bool server_bookkeep_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_BOOKKEEP_SERVER");
        return !e || atoi(e) != 0;  // default on (owner 2026-10-22); 0 turns it off
    }();
    return on;
}

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    // target data of the last erased context checkpoint, reused by the next one (see update_tgt), freed on release
    std::vector<uint8_t> ckpt_spare;

    void ckpt_recycle(common_prompt_checkpoint & c) {
        if (c.data_tgt.size() > ckpt_spare.size()) {
            auto spare = c.data_tgt.take_unique();
            if (!spare.empty()) {
                ckpt_spare = std::move(spare);
            }
        }
    }

    // fork: a fresh checkpoint buffer costs page faults and zero fill on the main thread while the GPU idles (~75 ms
    // for 195 MiB on the test host), so during a prompt the buffer for the next checkpoint is faulted in on a helper thread
    // while the GPU runs the batch before it. Opt-in (port, default off): LLAMA_CKPT_PREFAULT_NEXT=1.
    size_t ckpt_size_last = 0;
    size_t ckpt_size_prev = 0;
    std::future<std::vector<uint8_t>> ckpt_pf_next;

    // the size the next checkpoint likely needs: the last one plus its last growth (early ones grow with the window)
    size_t ckpt_size_next() const {
        const size_t grow = ckpt_size_last > ckpt_size_prev ? ckpt_size_last - ckpt_size_prev : 0;
        return ckpt_size_last + std::min(grow, ckpt_size_last / 16);
    }

    // update_tgt's rule for taking a spare: no growth and at most 1/8 waste
    static bool ckpt_fits(const std::vector<uint8_t> & buf, size_t need) {
        return need > 0 && buf.size() >= need && buf.size() - need <= need / 8;
    }

    // list_full: the next checkpoint erases an old one, whose buffer becomes the spare
    void ckpt_prefault_start(bool list_full) {
        static const bool on = [] { const char * e = getenv("LLAMA_CKPT_PREFAULT_NEXT"); return e != nullptr && atoi(e) != 0; }();
        const size_t need = ckpt_size_next();
        if (!on || list_full || need == 0 || need > (1ull << 31) || ckpt_pf_next.valid() || ckpt_fits(ckpt_spare, need)) {
            return;
        }
        const size_t size = need + need / 64;
        try {
            ckpt_pf_next = std::async(std::launch::async, [size] { std::vector<uint8_t> buf; common_buf_resize(buf, size); return buf; });
        } catch (const std::system_error &) {
            // no helper thread: update_tgt allocates as before
        }
    }

    // before a checkpoint: a prefaulted buffer becomes the spare unless the spare already fits
    bool ckpt_prefault_take(size_t * pf_bytes = nullptr, int64_t * pf_wait_us = nullptr) {
        const size_t need = ckpt_size_next();
        if (!ckpt_pf_next.valid() || ckpt_fits(ckpt_spare, need)) {
            return false;
        }
        const int64_t t0 = ggml_time_us();
        try {
            std::vector<uint8_t> buf = ckpt_pf_next.get();
            if (ckpt_fits(buf, need) || ckpt_spare.empty()) {
                if (pf_bytes) {
                    *pf_bytes = buf.size();
                }
                if (pf_wait_us) {
                    *pf_wait_us = ggml_time_us() - t0;
                }
                ckpt_spare = std::move(buf);
                return true;
            }
        } catch (const std::exception &) {
            // allocation failed on the helper: update_tgt allocates as before
        }
        return false;
    }

    // end of a prompt (keep) or of the task: a pending buffer becomes the spare when there is none, or is freed off the
    // main thread (dropping a std::async future waits for the helper)
    void ckpt_prefault_end(bool keep) {
        if (!ckpt_pf_next.valid()) {
            return;
        }
        if (keep && ckpt_spare.empty() && ckpt_pf_next.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            try {
                ckpt_spare = ckpt_pf_next.get();
            } catch (const std::exception &) {
            }
            return;
        }
        try {
            std::thread([f = std::move(ckpt_pf_next)]() mutable {
                try {
                    f.get();
                } catch (const std::exception &) {
                }
            }).detach();
        } catch (const std::system_error &) {
            // no cleanup thread: the moved future waits and drops the buffer inline
        }
    }

    llama_tokens spec_draft;
    // per-position draft distributions for exact p/q verification (empty: id-match), aligned with spec_draft
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    // copy mode: where spec_ckpt.data_tgt was taken. spec_ckpt's own position fields follow the current round
    // (update_pos), the target state may be older: a wide round reuses a recent checkpoint instead of saving a
    // new one, and a restore from it replays the committed tokens in between (spec_replay_prefix).
    int64_t   spec_ckpt_tgt_n_tokens = -1; // -1 = no valid target checkpoint
    llama_pos spec_ckpt_tgt_pos_max  = -1;
    llama_tokens spec_replay_prefix;       // committed tokens to re-decode ahead of the replayed draft (no output)
    // UZU-1T (LLAMA_SPEC_TREE): the extra verify paths of this round (own sequences, removed after the verify)
    std::vector<common_spec_tree_path> spec_tree;
    llama_pos spec_tree_pos0   = -1; // position of the anchor row
    uint64_t  spec_tree_rounds = 0;  // rounds verified with extra paths
    uint64_t  spec_tree_won    = 0;  // rounds an extra path extended
    uint64_t  spec_tree_tokens = 0;  // tokens those extensions committed
    // TREE1SEQ (LLAMA_TREE1SEQ): this round's tree in the slot's own sequence (empty = none), batch index of column 0,
    // and the columns the walk accepted past the chain
    common_tree1seq      spec_tree1;
    int32_t              spec_tree1_b0 = -1;
    std::vector<int32_t> spec_tree1_cols;

    // Q4S-TREE (LLAMA_Q4S_TREE=1): MTP 1-seq multi-leaf tree plan, independent leaf RNG, and per-request stats
    bool                 spec_q4s_tree_on         = false;
    common_q4s_tree_plan spec_q4s_tree;
    std::mt19937         spec_q4s_tree_rng;
    bool                 spec_q4s_tree_rng_seeded = false;
    uint64_t             spec_q4s_rounds          = 0;
    uint64_t             spec_q4s_tree_rounds     = 0;
    uint64_t             spec_q4s_tokens          = 0;
    uint64_t             spec_q4s_leaf_accepts    = 0;
    uint64_t             spec_q4s_rows            = 0;

    // TREELITE-b (LLAMA_SPEC_TREE_LIGHT, common/spec-tree-light.h): this round's leaf, the alternative to
    // spec_draft[spec_leaf.depth], verified as the last row of the chain's own sequence (the spec_tree_* counters
    // above count its rounds too)
    common_spec_tree_leaf spec_leaf;
    size_t                spec_leaf_n_draft       = 0;     // the draft length the leaf was picked for
    int32_t               spec_leaf_row           = -1;    // its batch row, -1 = no leaf in the batch
    bool                  spec_leaf_armed         = false; // llama_spec_leaf_set is pending on ctx_tgt
    uint64_t              spec_leaf_nonfinite     = 0;     // in-use leaf rows discarded for non-finite logits
    int32_t               spec_leaf_batch_rows    = 0;     // verify rows added for this slot in the current batch
    // LLAMA_SPEC_TREE_LIGHT_CHECK=1/2/3: saved logits and comparison stats for leaf or noise-floor check rows
    std::vector<float>    spec_leaf_chk;
    int32_t               spec_leaf_chk_row       = -1;
    int32_t               spec_leaf_chk_ub0       = -1;    // noise-floor check: ubatch size of saved chain row
    int32_t               spec_leaf_chk_ub1       = -1;    // noise-floor check: ubatch size of re-decoded chain row
    uint64_t              spec_leaf_chk_n         = 0;
    uint64_t              spec_leaf_chk_bad       = 0;     // re-decodes whose argmax differs from the compared row's
    uint64_t              spec_leaf_chk_nonfinite = 0;     // non-finite entries counted across compared rows
    float                 spec_leaf_chk_max       = 0.0f;  // largest logit difference seen
    double                spec_leaf_chk_kld       = 0.0;   // sum of KL(chain row || compared row) over compared rows
    double                spec_leaf_chk_kld_max   = 0.0;

    // drops a leaf that never reached its verify (the context must not keep it armed for a later decode)
    void spec_leaf_drop() {
        if (spec_leaf_armed && ctx_tgt) {
            llama_spec_leaf_end(ctx_tgt);
        }
        spec_leaf_armed = false;
        spec_leaf_row   = -1;
        spec_leaf       = common_spec_tree_leaf();
    }
    bool spec_is_replay = false;
    uint64_t spec_verify_token = 0; // Blocker #5: explicit MoE verify transaction generation token (0 = none)
    int32_t spec_n_draft_req = 0; // this round's requested draft depth (adaptive / cost pick); 0 = none set
    bool spec_round_kb  = false; // copy mode: this wide round keeps its pre-round state plane on the card (no checkpoint)
    common_sampler_ptr spec_smpl_after_verify;
    llama_token spec_replay_token = LLAMA_TOKEN_NULL;
    // [#250] PARSAMPLE (LLAMA_SERVER_PAR_SAMPLE): this pass's sampler result, made by the pool before the slot loops
    int                par_kind = 0; // 0 = none, 1 = one plain token (par_id), 2 = draft verify (par_accepted)
    llama_token        par_id   = LLAMA_TOKEN_NULL;
    llama_tokens       par_accepted;
    common_sampler_ptr par_smpl_save; // kind 2: the sampler before the verify (the loop's smpl_save)
    int64_t            par_t0_us = 0;
    int64_t            par_t1_us = 0;
    std::exception_ptr par_err;
    size_t spec_verify_width = 0;
    bool spec_forced = false;          // DSPINE-FU S4: this round's committed tokens came from LLAMA_SPEC_FORCE_TOKENS
    bool spec_round_restored = false;  // DSPINE-FU S4: this round needed a checkpoint restore + replay pass
    size_t spec_n_nat = 0;             // DSPINE-FU S4: tokens the real rule committed (= ids.size() when not forced)
    // Invalid while a decode or speculative transaction is unresolved.
    llama_pos sj_kvarn_accepted_end = -1;
    bool sj_kvarn_idle_pending = false;
    // end of the last prompt: idle compression leaves the turn generated after it unsealed, since the next
    // request typically re-renders that turn (e.g. strips its reasoning)
    llama_pos sj_kvarn_keep_from = -1;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // when the current task was given to this slot (short-first prompt order, LLAMA_SERVER_SHORT_FIRST)
    int64_t t_admit_us = 0;
    int64_t t_fill_us  = 0; // last time this slot's prompt added rows to a call (short-first aging)
    // fork (ELASTICMEM): time this slot's KV became non-empty (0 while empty; kept across multi-turn reuse)
    int64_t t_kv_nonempty_us = 0;
    int32_t n_prompt_prev    = 0; // fork (ELASTICMEM): prior prompt length before reply (continuation threshold)

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_ctx_cap = 0; // --slot-ctx: n_ctx is a reserved cap (prompt-cache loads stay under it); 0 = unset
    bool    ctx_shared = false; // --slot-ctx 0: n_ctx follows the shared budget (set by slot_ctx_share_update)
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    // fork NOCUTOFF: think-block tracker (outside the sampler chain) and the answer reserve, sized at the first token
    llama_sampler_ptr think_tracker;
    int32_t answer_reserve = -1;
    // [Q4S-WIN] Track GPU top-K backend sampler across think-block close -> REASONING_BUDGET_DONE re-arm
    bool spec_topk_rearm_eligible      = false;
    bool spec_topk_dropped_for_think   = false;
    bool spec_topk_rearmed_for_rbudget = false;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    // true once this request's output was folded into the adaptive draft-vocabulary tail
    bool draft_vocab_observed = false;

    // [#134 VOCABDEF] --spec-draft-vocab-bypass: this slot's text is outside the draft shortlist (another language),
    // so the drafter scores the full head. Decided on the prompt's tail, then on every window of generated tokens.
    static constexpr size_t DRAFT_VOCAB_BYPASS_WINDOW = 64;
    static constexpr size_t DRAFT_VOCAB_BYPASS_PROMPT = 1024;
    bool         draft_vocab_bypass = false;
    llama_tokens draft_vocab_recent;

    // one decision over `toks`: on above `thr`, off again under half of it (hysteresis; with thr 0 it never turns
    // off within a request); returns true on a change. Every change is logged: tests read the bypass state there.
    bool draft_vocab_bypass_decide(const llama_token * toks, size_t n, float thr) {
        if (ctx_dft == nullptr || thr < 0.0f || n == 0) {
            return false;
        }
        const float cov = llama_draft_vocab_coverage(ctx_dft, toks, n);
        if (cov < 0.0f) {
            return false; // no shortlist on the draft context
        }
        const float miss = 1.0f - cov;
        const bool  next = draft_vocab_bypass ? !(miss < 0.5f * thr) : miss > thr;
        if (next == draft_vocab_bypass) {
            return false;
        }
        draft_vocab_bypass = next;
        SLT_INF(*this, "draft vocab bypass: %.1f%% of the last %zu tokens outside the shortlist -> %s\n",
                100.0f * miss, n, next ? "full head" : "shortlist");
        return true;
    }

    // a generated token: one decision per full window
    void draft_vocab_bypass_note(llama_token id, float thr) {
        if (ctx_dft == nullptr || thr < 0.0f) {
            return;
        }
        draft_vocab_recent.push_back(id);
        if (draft_vocab_recent.size() >= DRAFT_VOCAB_BYPASS_WINDOW) {
            draft_vocab_bypass_decide(draft_vocab_recent.data(), draft_vocab_recent.size(), thr);
            draft_vocab_recent.clear();
        }
    }

    std::vector<completion_token_output> generated_token_probs;

    // served-distribution calibration gate (task_params::pit, common/pit.h)
    bool pit_on     = false;          // the request asked for it: the final response carries a "pit" object
    bool pit_active = false;          // computed for this request (server env on, chain replayable, full-logits path)
    std::string pit_note;
    common_sampler_ptr pit_smpl;      // shadow of the request's sampler chain, used only to read the distribution
    std::mt19937_64 pit_rng;          // the randomization v, independent of every sampler stream
    std::vector<llama_token> pit_ids; // scratch
    std::vector<double>      pit_w;   // scratch
    std::vector<llama_token_data> pit_cur; // scratch
    bool pit_forced = false;          // a forced think-block close happened: every later token is excluded (stopping time)
    uint64_t pit_rows_full = 0;       // verify rows read as full-vocabulary rows
    uint64_t pit_rows_topk = 0;       // verify rows read as GPU top-K candidate rows
    std::vector<common_pit_value> pit_log; // one entry per generated token, in order

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;
    // A restored checkpoint leaves a short prompt suffix to evaluate. Keep that
    // suffix out of mixed decode batches; the CUDA path is not stable when it is
    // evaluated concurrently with other active slots.
    bool prompt_checkpoint_restored = false;
    // [CKPLAN] id of the task whose checkpoint plan was logged
    int ckpt_plan_logged_task = -1;
    // [CKREPLY] n_tokens of the prompt-end / reply-end checkpoints the last task left (-1 = none); the next task's
    // common prefix is compared against them (hit / miss log). Kept across tasks, not cleared by reset().
    int64_t ckreply_pend_n = -1;
    int64_t ckreply_end_n  = -1;
    // [EVALFLAG] the slot holds an eval-cache entry restored for the current task: its full state is exactly the
    // state a cold prefill has at that token, so it continues from there without a context checkpoint
    bool eval_cache_restored = false;
    bool live_prefix_reused = false;

    // id of the last task this slot finished (used to reject stale warm-prefill tasks)
    int id_last_task = -1;

    // bumped whenever this slot's prompt is cleared, restored, erased or replaced (read only when stagger is on)
    uint64_t prompt_state = 0;
    // prompt_state at the moment id_last_task finished (read only when stagger is on)
    uint64_t prompt_state_last_task = 0;

    // fork (ELASTICMEM): sync t_kv_nonempty_us with whether this slot's KV is currently non-empty
    void note_kv_state(int64_t now_us = 0) {
        if (ctx_tgt == nullptr || id < 0) { return; }
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), id) < 0) {
            t_kv_nonempty_us = 0;
        } else if (t_kv_nonempty_us == 0) {
            t_kv_nonempty_us = now_us > 0 ? now_us : ggml_time_us();
        }
    }

    void bump_prompt_state() {
        prompt_state = server_warm_stagger::next_slot_state(prompt_state);
        note_kv_state();
    }

    stop_type stop;
    server_loop_guard loop_guard;
    int32_t loop_passes = 1; // active loop-adapter pass count held in this slot's KV/recurrent cache

    // thinking-loop guard (LLAMA_SERVER_THINK_LOOP_CLOSE): run of one repeated token inside the think block
    llama_token think_run_tok = LLAMA_TOKEN_NULL;
    int32_t     think_run_n   = 0;
    // period guard (LLAMA_SERVER_THINK_LOOP_PERIOD): last think tokens and, per period p, the run of tok[i] == tok[i-p]
    std::array<llama_token, THINK_LOOP_PERIOD_MAX> think_hist = {};
    std::array<int32_t, THINK_LOOP_PERIOD_MAX + 1> think_match = {};
    int32_t think_hist_n = 0;

    void think_loop_reset() {
        think_run_tok = LLAMA_TOKEN_NULL;
        think_run_n   = 0;
        think_match.fill(0);
        think_hist_n  = 0;
    }

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    // Set once a context reports that it cannot serialize its KV cache, so the failure is
    // logged one time instead of on every request.
    mutable bool state_save_unsupported = false;

    // hand_over_ckpts [#187]: the cache entry takes this slot's checkpoints by move (no multi-GiB copy on the
    // request's critical path); the caller then runs prompt_reclaim_checkpoints once prompt_load has decided
    // callback when this slot saves its prompt into RAM cache (multi-replica prefix tracking)
    std::function<void(const llama_tokens &)> callback_on_save;

    server_prompt_cache_state * prompt_save(server_prompt_cache & prompt_cache, bool hand_over_ckpts = false) {
        if (prompt.tokens.size() == 0 || state_save_unsupported || spec_media) { // [VISSPEC] no valid draft state
            return nullptr;
        }

        prompt.lora_scales.clear();
        for (const auto & la : lora) {
            prompt.lora_scales.push_back(la.scale);
        }
        prompt.loop_passes = loop_passes;

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        // A context that cannot serialize its KV cache (block KV streaming, for one) reports
        // size zero. Saving an empty entry would spend a cache slot on something prompt_load
        // can never restore, and would repeat the failure on every request.
        if (cur_size_tgt == 0) {
            SRV_WRN("%s", "prompt cache disabled: this context cannot save KV cache state\n");
            state_save_unsupported = true;
            return nullptr;
        }

        const size_t spec_bytes = common_speculative_get_state_size(spec, id);
        if (prompt_cache.admit) {
            // 08:#9 entry admission: decided before reserve_ram() (auto --cache-ram) and alloc(), so a refused save
            // evicts, erases and copies nothing. The blob's presence comes from its serialized size (SIZE_MAX =
            // unsupported, which the rule refuses from the live size regardless).
            const bool spec_blob = spec_bytes != SIZE_MAX && spec_bytes > 0;
            const pc_admit::reason r = prompt_cache.admit(prompt, cur_size_tgt, cur_size_dft, spec_blob, id, spec);
            if (r != pc_admit::reason::ok) {
                prompt_cache.n_admit_refused++;
                SLT_INF(*this, "cache admission: not storing prompt with %d tokens: %s\n", (int) prompt.tokens.size(), pc_admit::reason_str(r));
                return nullptr;
            }
        }
        if (prompt_cache.fit_ram && (spec_bytes == SIZE_MAX || !prompt_cache.reserve_ram(spec_bytes))) {
            SRV_WRN("%s", "prompt cache save skipped before speculative state copy to leave 5 GiB free\n");
            return nullptr;
        }
        std::vector<uint8_t> spec_state;
        common_speculative_get_state(spec, id, spec_state);
        if (prompt_cache.fit_ram && spec_state.size() != spec_bytes) {
            SRV_WRN("%s", "prompt cache save skipped: speculative state size changed\n");
            return nullptr;
        }
        if (cur_size_tgt > SIZE_MAX - cur_size_dft || spec_state.size() > SIZE_MAX - cur_size_tgt - cur_size_dft) {
            return nullptr;
        }
        const size_t cur_size = cur_size_tgt + cur_size_dft + spec_state.size();

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        const int64_t t_start = ggml_time_us();

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft, hand_over_ckpts ? &prompt.checkpoints : nullptr, std::move(spec_state));
        if (cur == nullptr) {
            return nullptr;
        }

        const int64_t t_alloc = ggml_time_us();

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            // upstream #30498: never keep an entry that cannot be restored
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            if (hand_over_ckpts) {
                // the entry took the slot's checkpoints by move: give them back
                prompt.checkpoints = std::move(cur->prompt.checkpoints);
            }
            if (cur == &prompt_cache.staging) {
                prompt_cache.staging_pending = false;
                prompt_cache.staging.prompt.clear();
                prompt_cache.staging.data.main.clear();
                prompt_cache.staging.data.drft.clear();
                prompt_cache.staging.data.spec.clear();
            } else if (!prompt_cache.states.empty() && cur == &prompt_cache.states.back()) {
                prompt_cache.recycle(cur->data.main);
                prompt_cache.recycle(cur->data.drft);
                prompt_cache.states.pop_back();
            }
            return nullptr;
        }

        cur->t_kv_nonempty_us = t_kv_nonempty_us; // fork (ELASTICMEM): carry conversation age in RAM cache entry
        cur->n_prompt_prev    = n_prompt_prev;

        // [#187] the save is on the request's critical path (the next prompt waits for it)
        SRV_INF(" - saved prompt with %d tokens to the prompt cache: %.3f MiB (target %.3f, draft %.3f, %zu checkpoints %.3f) in %.2f ms (alloc + checkpoint copy %.2f ms, state %.2f ms)\n",
                (int) prompt.tokens.size(), cur->size() / (1024.0 * 1024.0), cur_size_tgt / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0),
                cur->prompt.checkpoints.size(), (cur->size() - cur_size) / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
                (t_alloc - t_start) / 1000.0, (ggml_time_us() - t_alloc) / 1000.0);

        if (callback_on_save) {
            callback_on_save(cur->prompt.tokens.get_text_tokens());
        }

        return cur;
    }

    // [#187] after prompt_save(.., true) + prompt_load: when the slot kept its own prompt (no better cache entry),
    // copy back only the handed-over checkpoints the next prompt can still use (pos_max within the common prefix;
    // the rest would be erased as invalidated anyway). A replaced prompt brought its own checkpoints.
    void prompt_reclaim_checkpoints(const server_prompt_cache & prompt_cache, const server_prompt_cache_state * saved,
            const server_tokens & tokens_next) {
        if (saved == nullptr || !prompt.checkpoints.empty() || !prompt_cache.holds(saved) ||
                saved->prompt.tokens.size() != prompt.tokens.size() ||
                (size_t) saved->prompt.tokens.get_common_prefix(prompt.tokens) != prompt.tokens.size()) {
            return;
        }
        const bool   all = prompt.tokens.has_mtmd || tokens_next.has_mtmd; // positions != token indices
        const size_t lcp = prompt.tokens.get_common_prefix(tokens_next);
        size_t n = 0;
        for (const auto & ckpt : saved->prompt.checkpoints) {
            if (all || (lcp > 0 && (size_t) ckpt.pos_max <= lcp)) {
                prompt.checkpoints.push_back(ckpt);
                ++n;
            }
        }
        SLT_INF(*this, "kept %zu of %zu checkpoints for the next prompt (common prefix %zu tokens)\n",
                n, saved->prompt.checkpoints.size(), lcp);
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, int32_t required_loop_passes = 0) {
        loop_guard = {};
        bool res = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id, spec, n_ctx_cap, &t_kv_nonempty_us, &n_prompt_prev, required_loop_passes);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }
        bump_prompt_state();

        return res;
    }

    // [PARK] MEGAK3-PARK (LLAMA_SERVER_PARK_MIB, server-park.h): this slot's whole state into the pinned pool, the
    // least recently used entries leaving to the RAM prompt cache to make room. The slot keeps its state (the caller
    // clears or overwrites it). Returns the parked entry's uid, 0 when nothing was parked (the caller falls back to
    // prompt_save); *covered = an entry that already holds this whole prompt (no new copy needed, no fallback).
    // move_ckpts = false: the slot keeps its state AND its checkpoints (the entry takes copies), for a slot not cleared after
    uint64_t park_save(server_park_pool & pool, server_prompt_cache * cache, const char * why, bool * covered = nullptr,
            bool move_ckpts = true) {
        if (covered) {
            *covered = false;
        }
        if (!pool.enabled() || prompt.tokens.size() == 0 || state_save_unsupported || spec_media) {
            return 0;
        }

        prompt.lora_scales.clear();
        for (const auto & la : lora) {
            prompt.lora_scales.push_back(la.scale);
        }
        prompt.loop_passes = loop_passes;

        // an entry holding this whole prompt already: nothing to copy (same rule as the RAM cache)
        for (const auto & e : pool.entries) {
            if ((size_t) e.prompt.tokens.get_common_prefix(prompt.tokens) == prompt.tokens.size() &&
                    (e.prompt.loop_passes <= 0 || prompt.loop_passes <= 0 || e.prompt.loop_passes == prompt.loop_passes)) {
                if (covered) {
                    *covered = true;
                }
                return 0;
            }
        }

        const size_t n_tgt = llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt == 0 || n_tgt > SIZE_MAX - n_dft || n_tgt + n_dft > pool.capacity()) {
            pool.n_fallback++;
            return 0;
        }
        const size_t spec_bytes = common_speculative_get_state_size(spec, id);
        if (spec_bytes == SIZE_MAX) {
            pool.n_fallback++;
            return 0;
        }
        if (cache != nullptr && cache->admit) {
            const pc_admit::reason r = cache->admit(prompt, n_tgt, n_dft, spec_bytes > 0, id, spec);
            if (r != pc_admit::reason::ok) {
                SLT_INF(*this, "park: not parking %d tokens: %s\n", (int) prompt.tokens.size(), pc_admit::reason_str(r));
                return 0;
            }
        }

        const int64_t t0 = ggml_time_us();

        // entries this prompt fully contains are obsolete (as the RAM cache drops them)
        for (auto it = pool.entries.begin(); it != pool.entries.end();) {
            if (it->uid != pool.protect_uid && it->prompt.loop_passes == prompt.loop_passes &&
                    (size_t) it->prompt.tokens.get_common_prefix(prompt.tokens) == it->prompt.tokens.size()) {
                it = pool.erase(it);
            } else {
                ++it;
            }
        }

        // the checkpoints move with the entry (host vectors): older entries leave while their budget is exceeded
        size_t n_ckpt = 0;
        for (const auto & ckpt : prompt.checkpoints) {
            n_ckpt += ckpt.size();
        }
        while (pool.ckpt_bytes + n_ckpt > pool.ckpt_cap && pool.evict_front(cache)) {
        }

        size_t off = 0;
        while (!pool.take(n_tgt + n_dft, off)) {
            if (!pool.evict_front(cache)) {
                pool.n_fallback++;
                return 0; // fragmentation with an empty pool cannot happen; only an over-capacity state gets here
            }
        }
        const int64_t t_room = ggml_time_us();

        const size_t w_tgt = llama_state_seq_get_data_ext(ctx_tgt, pool.at(off), n_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t w_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, pool.at(off + n_tgt), n_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (w_tgt != n_tgt || w_dft != n_dft) {
            server_park_entry tmp;
            tmp.off = off; tmp.n_tgt = n_tgt; tmp.n_dft = n_dft;
            pool.give(tmp);
            SLT_ERR(*this, "%s", "park: failed to save the complete state, not parked\n");
            pool.n_fallback++;
            return 0;
        }
        std::vector<uint8_t> spec_state;
        common_speculative_get_state(spec, id, spec_state);

        server_park_entry e;
        e.prompt.tokens      = prompt.tokens.clone_placeholders();
        if (move_ckpts) {
            e.prompt.checkpoints = std::move(prompt.checkpoints); // [#187] by move; park_reclaim_checkpoints gives back what the next prompt can use
            prompt.checkpoints.clear();
        } else {
            e.prompt.checkpoints = prompt.checkpoints;
        }
        e.prompt.lora_scales = prompt.lora_scales;
        e.prompt.loop_passes = prompt.loop_passes;
        e.spec               = std::move(spec_state);
        e.off                = off;
        e.n_tgt              = n_tgt;
        e.n_dft              = n_dft;
        e.t_kv_nonempty_us   = t_kv_nonempty_us;
        e.n_prompt_prev      = n_prompt_prev;
        e.t_parked_us        = ggml_time_us();
        e.uid                = ++pool.next_uid;
        e.n_ckpt             = n_ckpt;
        pool.push(std::move(e));

        const double ms = (ggml_time_us() - t0) / 1000.0;
        pool.n_park++;
        pool.ms_park_total += ms;
        SLT_INF(*this, "park: parked %d tokens (%.3f MiB: target %.3f, draft %.3f; %zu checkpoints) in %.2f ms (make room %.2f ms, state %.2f ms), %s, pool %.0f / %.0f MiB in %zu entries%s\n",
                (int) pool.entries.back().prompt.tokens.size(), (n_tgt + n_dft) / (1024.0 * 1024.0), n_tgt / (1024.0 * 1024.0),
                n_dft / (1024.0 * 1024.0), pool.entries.back().prompt.checkpoints.size(), ms, (t_room - t0) / 1000.0,
                (ggml_time_us() - t_room) / 1000.0, why, pool.arena.used() / (1024.0 * 1024.0), pool.capacity() / (1024.0 * 1024.0),
                pool.entries.size(), pool.pinned ? "" : " (NOT pinned)");

        if (callback_on_save) {
            callback_on_save(pool.entries.back().prompt.tokens.get_text_tokens());
        }
        return pool.entries.back().uid;
    }

    // [PARK] the parked conversation that best matches `tokens` (the RAM cache's rule: f_keep >= 0.25 and better
    // than the slot's own state on both f_keep and f_sim) back into this slot. 1 = restored, 0 = no pick,
    // -1 = a restore failed (the entry is gone; the caller clears the slot).
    // make_room(n_tokens): called with the pick's length before the restore writes any cell (the server parks idle slots
    // of a unified KV pool there until the pick fits)
    int park_load(server_park_pool & pool, server_prompt_cache * cache, const server_tokens & tokens_new, int32_t required_loop_passes,
            const std::function<void(size_t)> & make_room = nullptr) {
        if (!pool.enabled() || pool.entries.empty() || tokens_new.size() == 0) {
            return 0;
        }
        const auto loop_mismatch = [required_loop_passes](int32_t p) {
            return required_loop_passes > 0 && p > 0 && p != required_loop_passes;
        };
        const bool slot_bad = loop_mismatch(prompt.loop_passes);
        const int lcp_slot = slot_bad ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);
        float f_keep_best = (!slot_bad && prompt.tokens.size() > 0) ? float(lcp_slot) / prompt.tokens.size() : -1.0f;
        float f_sim_best  = slot_bad ? -1.0f : float(lcp_slot) / tokens_new.size();

        auto best = pool.entries.end();
        int  lcp_best = -1;
        for (auto it = pool.entries.begin(); it != pool.entries.end(); ++it) {
            if (loop_mismatch(it->prompt.loop_passes) || it->prompt.tokens.size() == 0) {
                continue;
            }
            if (n_ctx_cap > 0 && it->prompt.tokens.size() > (size_t) n_ctx_cap) {
                continue; // --slot-ctx: more cells than this slot owns
            }
            const int lcp = (int) it->prompt.tokens.get_common_prefix(tokens_new);
            const float f_keep = float(lcp) / it->prompt.tokens.size();
            const float f_sim  = float(lcp) / tokens_new.size();
            if (f_keep < 0.25f) {
                continue;
            }
            if (f_keep_best < f_keep && f_sim_best < f_sim) {
                if (cache != nullptr && cache->admit &&
                        cache->admit(it->prompt, it->n_tgt, it->n_dft, !it->spec.empty(), id, spec) != pc_admit::reason::ok) {
                    continue;
                }
                f_keep_best = f_keep;
                f_sim_best  = f_sim;
                lcp_best    = lcp;
                best = it;
            }
        }
        if (cache != nullptr && best == pool.entries.end()) {
            // [CKSYS] a parked conversation that shares only its pinned system-end checkpoint with the new chat
            // (f_keep < 0.25): the RAM path owns that load (copy the checkpoint, keep the entry), so it moves there
            static const int64_t pin_min = [] {
                const char * e = getenv("LLAMA_CKPT_PIN_HIT_MIN");
                return (int64_t) (e && *e ? std::max(0LL, atoll(e)) : 2048LL);
            }();
            for (auto it = pool.entries.begin(); pin_min > 0 && it != pool.entries.end(); ++it) {
                if (loop_mismatch(it->prompt.loop_passes)) {
                    continue;
                }
                const int64_t lcp = (int64_t) it->prompt.tokens.get_common_prefix(tokens_new);
                bool pin_hit = false;
                for (const auto & cp : it->prompt.checkpoints) {
                    pin_hit |= cp.pinned && cp.n_tokens >= pin_min && cp.n_tokens <= lcp && !cp.empty();
                }
                if (pin_hit) {
                    SLT_INF(*this, "park: conversation with %d tokens shares a pinned checkpoint: handed to the RAM prompt cache\n", it->prompt.n_tokens());
                    pool.evict(cache, it);
                    break;
                }
            }
        }
        if (best == pool.entries.end()) {
            return 0;
        }
        if (cache != nullptr && f_sim_best < 1.0f) {
            // a RAM entry (e.g. a longer turn demoted from the pool) that shares more with the new prompt wins: prompt_load takes it
            for (const auto & st : cache->states) {
                if (loop_mismatch(st.prompt.loop_passes)) {
                    continue;
                }
                const size_t lcp = st.prompt.tokens.get_common_prefix(tokens_new);
                if ((int) lcp > lcp_best && 4 * lcp >= st.prompt.tokens.size()) {
                    return 0;
                }
            }
        }

        if (make_room) {
            const uint64_t uid = best->uid;
            pool.protect_uid = uid;
            make_room(best->prompt.tokens.size()); // parks other slots; the pick is protected from eviction meanwhile
            pool.protect_uid = 0;
            best = std::find_if(pool.entries.begin(), pool.entries.end(), [uid](const server_park_entry & e) { return e.uid == uid; });
            if (best == pool.entries.end()) {
                return 0;
            }
        }

        loop_guard = {};
        const int64_t t0 = ggml_time_us();
        bool ok = common_speculative_restore_state(spec, id, best->spec);
        ok = ok && llama_state_seq_set_data_ext(ctx_tgt, pool.at(best->off), best->n_tgt, id, 0) == best->n_tgt;
        if (ok && best->n_dft > 0) {
            ok = ctx_dft != nullptr &&
                 llama_state_seq_set_data_ext(ctx_dft, pool.at(best->off + best->n_tgt), best->n_dft, id, 0) == best->n_dft;
        }
        if (!ok) {
            // GH #245: never offer a partly consumed entry again
            SLT_ERR(*this, "park: failed to restore a parked conversation (%d tokens), dropping it\n", best->prompt.n_tokens());
            pool.erase(best);
            pool.n_drop++;
            bump_prompt_state();
            return -1;
        }
        const double ms = (ggml_time_us() - t0) / 1000.0;

        const int    n_tok   = best->prompt.n_tokens();
        const size_t n_bytes = best->n_span();
        const double idle_s  = (ggml_time_us() - best->t_parked_us) / 1e6;
        prompt           = std::move(best->prompt);
        t_kv_nonempty_us = best->t_kv_nonempty_us;
        n_prompt_prev    = best->n_prompt_prev;
        pool.erase(best);

        pool.n_unpark++;
        pool.ms_unpark_total += ms;
        SLT_INF(*this, "park: restored %d tokens (%.3f MiB) from the park pool with f_keep = %.3f, f_sim = %.3f in %.2f ms (parked %.1f s)%s\n",
                n_tok, n_bytes / (1024.0 * 1024.0), f_keep_best, f_sim_best, ms, idle_s, pool.pinned ? "" : " (NOT pinned)");
        bump_prompt_state();
        return 1;
    }

    // [PARK] as prompt_reclaim_checkpoints, for an entry park_save just took the checkpoints of: when the slot kept its
    // own prompt (no better pick), copy back the checkpoints inside the common prefix with the next prompt
    void park_reclaim_checkpoints(const server_park_pool & pool, uint64_t uid, const server_tokens & tokens_next) {
        if (uid == 0 || !prompt.checkpoints.empty()) {
            return;
        }
        for (const auto & e : pool.entries) {
            if (e.uid != uid) {
                continue;
            }
            if (e.prompt.tokens.size() != prompt.tokens.size() ||
                    (size_t) e.prompt.tokens.get_common_prefix(prompt.tokens) != prompt.tokens.size()) {
                return;
            }
            const bool   all = prompt.tokens.has_mtmd || tokens_next.has_mtmd;
            const size_t lcp = prompt.tokens.get_common_prefix(tokens_next);
            size_t n = 0;
            for (const auto & ckpt : e.prompt.checkpoints) {
                if (all || (lcp > 0 && (size_t) ckpt.pos_max <= lcp)) {
                    prompt.checkpoints.push_back(ckpt);
                    ++n;
                }
            }
            SLT_INF(*this, "park: kept %zu of %zu checkpoints for the next prompt (common prefix %zu tokens)\n",
                    n, e.prompt.checkpoints.size(), lcp);
            return;
        }
    }

    // [RADIX] LLAMA_CACHE_RADIX_SHARE=1: a copy of a RAM cache entry's state into this slot (the entry stays cached)
    bool prompt_share(server_prompt_cache & prompt_cache, const server_prompt_cache_state * entry, llama_pos pos_end = 0) {
        loop_guard = {};
        const bool res = prompt_cache.share_restore(entry, ctx_tgt, ctx_dft, id, spec, pos_end);
        note_kv_state();
        return res;
    }

    void prompt_clear() {
        live_prefix_reused = false;
        sj_kvarn_accepted_end = -1;
        sj_kvarn_idle_pending = false;
        sj_kvarn_keep_from = -1;
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] land any pending copy before checkpoints are freed
        prompt.clear();
        t_kv_nonempty_us = 0; // fork (ELASTICMEM): KV emptied
        n_prompt_prev    = 0;
        bump_prompt_state();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    // cost of a speculative round by draft width (index = number of draft tokens verified in that round):
    // wall time between consecutive accept events, rounds, and committed tokens (accepted + bonus).
    // Committed tokens per ms by width is the objective an adaptive draft depth has to maximise;
    // logged with the acceptance summary. Not in server_slot_stats for the same reason as above.
    int64_t               t_spec_round_last = 0;
    std::vector<uint64_t> spec_round_us_by_w;
    std::vector<uint64_t> spec_rounds_by_w;
    std::vector<uint64_t> spec_committed_by_w;
    // per-round split of that wall time: the draft call and the verify decode (llama_decode + sync) of the
    // update_slots pass that committed the round; the remainder is sampling, checkpointing and host work.
    // Under concurrency the draft and decode are shared by every slot in the batch, so each slot is charged
    // the full (critical-path) time.
    int64_t               spec_draft_us_pending = 0;
    std::vector<uint64_t> spec_draft_us_by_w;
    std::vector<uint64_t> spec_verify_us_by_w;
    server_bookkeep_clock spec_clock; // fork HOSTCPU-2 (LLAMA_BOOKKEEP_TIMING=1)
    // LLAMA_SPEC_OTHER_SPLIT=1: splits "other" into the sampler call, the bookkeeping up to the accounting line,
    // and the rest (token emit, slot loop, next batch build); the sum of the first two is printed per round
    uint64_t              spec_sample_us = 0;
    uint64_t              spec_pre_us = 0;
    int64_t               spec_sample_end_us = 0;
    // rounds that ended in a checkpoint restore (partial acceptance the context cannot roll back in place):
    // their verify decode, the state load and the replay decode of the accepted tokens are not bucketed
    // above, they land in the next bucketed round's "other". Counted here so that cost stays visible.
    uint64_t              spec_restore_rounds   = 0;
    uint64_t              spec_restore_us       = 0;   // state load + seq_rm + sampler copy only
    // checkpoint path split (copy mode rollback): saves made / reused before verify, wide drafts rolled back in
    // place, committed tokens re-decoded after a restore from a reused checkpoint
    uint64_t              spec_save_rounds      = 0;
    uint64_t              spec_save_us          = 0;
    uint64_t              spec_save_reused      = 0;
    uint64_t              spec_inplace_rounds   = 0;
    uint64_t              spec_wide_rounds      = 0; // rounds whose draft is longer than n_rs_seq (hybrid target)
    uint64_t              spec_kb_rounds        = 0; // of those, rounds that kept the pre-round plane (no checkpoint)
    uint64_t              spec_replay_prefix_n  = 0;

    std::vector<double> verify_budget_accept;
    spec_adapt_ctrl       spec_adapt; // BL6a controller (inactive unless LLAMA_SPEC_ADAPT_COST=1)
    rtb::cost_depth       rtb_depth;  // cost-model depth (inactive unless LLAMA_RTB_COSTDEPTH=1)

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_n_draft_req = 0;
        spec_smpl_after_verify.reset();
        spec_replay_token = LLAMA_TOKEN_NULL;
        spec_verify_width = 0;
        spec_ckpt_tgt_n_tokens = -1;
        spec_ckpt_tgt_pos_max  = -1;
        spec_replay_prefix.clear();

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        prompt_checkpoint_restored = false;
        stop           = STOP_TYPE_NONE;
        loop_guard     = {};
        think_loop_reset();
        stopping_word  = "";
        n_sent_text    = 0;

        settle_moe_verify(0);
        if (can_speculate()) {
            spec_draft.clear();
            spec_draft_q.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        if (!spec_tree.empty()) {
            for (const auto & p : spec_tree) {
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), p.seq, -1, -1);
            }
            spec_tree.clear();
        }
        if (spec_tree1_b0 >= 0) {
            // TREE1SEQ: a round dropped before its commit: free the extra columns (decoded or not), keep the chain
            std::vector<int32_t> chain = { 0 };
            while (chain.size() < spec_tree1.size() && spec_tree1.parent[chain.size()] == (int32_t) chain.size() - 1) {
                chain.push_back((int32_t) chain.size());
            }
            if (!llama_tree1seq_commit(ctx_tgt, id, chain.data(), (int32_t) chain.size())) {
                llama_tree1seq_set(ctx_tgt, id, nullptr, 0);
            }
        }
        spec_tree1 = common_tree1seq();
        spec_q4s_tree = common_q4s_tree_plan();
        spec_q4s_tree_rng_seeded = false;
        spec_q4s_rounds = spec_q4s_tree_rounds = spec_q4s_tokens = spec_q4s_leaf_accepts = spec_q4s_rows = 0;
        spec_tree1_b0 = -1;
        spec_tree1_cols.clear();
        if (ctx_tgt && (common_tree1seq_on() || common_q4s_tree_on())) {
            llama_tree1seq_set(ctx_tgt, id, nullptr, 0);
        }
        if (common_spec_tree_any()) {
            spec_replay_prefix.clear();
        }
        spec_leaf_drop();
        spec_leaf_nonfinite     = 0;
        spec_leaf_batch_rows    = 0;
        spec_leaf_chk.clear();
        spec_leaf_chk_row       = -1;
        spec_leaf_chk_ub0       = -1;
        spec_leaf_chk_ub1       = -1;
        spec_leaf_chk_n = spec_leaf_chk_bad = spec_leaf_chk_nonfinite = 0;
        spec_leaf_chk_max = 0.0f;
        spec_leaf_chk_kld = spec_leaf_chk_kld_max = 0.0;
        spec_tree_rounds = spec_tree_won = spec_tree_tokens = 0;
        generated_tokens.clear();
        generated_token_probs.clear();
        pit_on = pit_active = pit_forced = false;
        pit_rows_full = pit_rows_topk = 0;
        pit_note.clear();
        pit_smpl.reset();
        std::vector<common_pit_value>().swap(pit_log);
        std::vector<llama_token>().swap(pit_ids);
        std::vector<double>().swap(pit_w);
        std::vector<llama_token_data>().swap(pit_cur);
        draft_vocab_observed = false;
        draft_vocab_bypass = false;
        draft_vocab_recent.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();
        t_spec_round_last = 0;
        spec_round_us_by_w.clear();
        spec_rounds_by_w.clear();
        spec_committed_by_w.clear();
        spec_draft_us_pending = 0;
        spec_draft_us_by_w.clear();
        spec_verify_us_by_w.clear();
        spec_clock = {};
        spec_sample_us = 0;
        spec_pre_us = 0;
        spec_sample_end_us = 0;
        spec_restore_rounds = 0;
        spec_restore_us = 0;
        spec_save_rounds = 0;
        spec_save_us = 0;
        spec_save_reused = 0;
        spec_inplace_rounds = 0;
        spec_wide_rounds = 0;
        spec_kb_rounds = 0;
        spec_replay_prefix_n = 0;
        spec_adapt = {};
        if (server_rtb_reqdepth()) {
            rtb_depth.begin_request(rtb::env_num("LLAMA_RTB_REQDEPTH_CARRY", 0.25, 0.0, 1.0));
        } else {
            rtb_depth = {}; // COSTDEPTH: each request starts its own fit (inactive struct when the flag is off)
        }
        verify_budget_accept.clear();

        n_predict_max = -1;
        think_tracker.reset();
        answer_reserve = -1;
        spec_topk_rearm_eligible      = false;
        spec_topk_dropped_for_think   = false;
        spec_topk_rearmed_for_rbudget = false;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.order.empty() || !other_slot.task->decision.order.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora)
            && loop_passes == other_slot.loop_passes;
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    // [VISSPEC] this request's prompt has media and the drafter cannot hold it (M-RoPE target): no speculation
    bool spec_media = false;

    bool can_speculate() const {
        return !!spec && !spec_media;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;
        if (common_spec_tree_any()) {
            n_draft_max -= (int) spec_replay_prefix.size(); // UZU-1T: tree tokens still to re-decode
        }

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // VERIFY-PRESTAGE: the first n draft rows of this round's verify batch were placeholders that the target decode
    // replaced with spec_draft[0..n): write them to the batch rows and to the token history (its last spec_draft.size()
    // entries are this round's draft, see handle_last_sampled_token)
    void spec_prestage_fix(server_batch & batch, int32_t n) {
        const size_t k = spec_draft.size();
        if (n <= 0 || (size_t) n > k || prompt.tokens.has_mtmd || prompt.tokens.size() < k || spec_i_batch.size() != k + 1) {
            SLT_WRN(*this, "verify prestage: cannot mirror %d replaced draft tokens (draft %zu, rows %zu)\n", (int) n, k, spec_i_batch.size());
            return;
        }
        const size_t base = prompt.tokens.size() - k;
        for (int32_t i = 0; i < n; ++i) {
            prompt.tokens.set_token((llama_pos) (base + i), spec_draft[i]);
            const int32_t row = spec_i_batch[i + 1];
            if (row >= 0 && row < (int32_t) batch.tokens.size()) {
                batch.tokens[row].token = spec_draft[i];
            }
        }
    }

    void settle_moe_verify(int32_t accepted) {
        const uint64_t token = std::exchange(spec_verify_token, uint64_t(0));
        if (token && !llama_moe_verify_commit_v2(ctx_tgt, id, token, accepted) && accepted > 0) {
            SLT_WRN(*this, "MoE cache rejected verification token %llu for %d accepted rows\n",
                    (unsigned long long) token, accepted);
            // An incomplete split batch can still own an arm.
            llama_moe_verify_commit_v2(ctx_tgt, id, token, 0);
        }
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_leaf_armed) {
            // TREELITE-b: a leaf whose round never reached its verify
            llama_spec_leaf_end(ctx_tgt);
            spec_leaf_armed = false;
        }
        spec_leaf_row        = -1;
        spec_leaf_chk_row    = -1;
        spec_leaf_chk_ub1    = -1;
        spec_leaf_batch_rows = 0;
        if (spec_draft.empty() && !spec_smpl_after_verify) {
            // no speculative decoding
            // UZU-1T: tokens a tree path committed last round and that no draft round re-decoded yet (the drafter
            // holds their rows from the commit; the decode below injects them again)
            spec_leaf_chk.clear(); // TREELITE-b check: this decode gives the re-decoded token no output row
            spec_leaf_chk_ub0 = -1;
            if (!spec_replay_prefix.empty() && ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id, prompt.tokens.pos_next(), -1);
            }
            const int32_t n_replay_pfx = (int32_t) spec_replay_prefix.size();
            for (auto token : spec_replay_prefix) {
                add_ok &= batch.add(this->id, token, prompt.tokens.pos_next(), false, false);
                prompt.tokens.push_back(token);
            }
            spec_replay_prefix.clear();

            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
                if (n_replay_pfx > 0) {
                    // Blocker #6: skip already-accounted replay prefix rows [0..n_replay_pfx); credit ONLY the 1 new row
                    spec_verify_token = llama_moe_verify_begin_ex(ctx_tgt, id, n_replay_pfx, 1, n_replay_pfx + 1, /*is_replay=*/true);
                }
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());
            const int32_t leaf_batch_beg = batch.size();

            // copy mode: a restore from a reused (older) checkpoint first re-decodes the committed tokens between
            // the checkpoint and this round, in the same pass as the replayed draft and without output rows
            const llama_tokens tree_prefix = spec_tree.empty() ? llama_tokens() : spec_replay_prefix;
            const llama_pos    tree_pos_pre = prompt.tokens.pos_next();
            const int32_t      n_replay_pfx = (int32_t) spec_replay_prefix.size();
            for (size_t i = 0; i < spec_replay_prefix.size(); ++i) {
                const llama_token token = spec_replay_prefix[i];
                // TREELITE-b check: the token a leaf row verified last round gets an output row for the comparison
                const bool chk = !spec_leaf_chk.empty() && i + 1 == spec_replay_prefix.size();
                if (chk) {
                    spec_leaf_chk_row = batch.size();
                }
                add_ok &= batch.add(this->id, token, prompt.tokens.pos_next(), chk, false);
                prompt.tokens.push_back(token);
            }
            spec_replay_prefix_n += spec_replay_prefix.size();
            spec_replay_prefix.clear();

            if (!spec_leaf_chk.empty() && spec_leaf_chk_row < 0) {
                spec_leaf_chk_row = batch.size(); // TREELITE-b shadow check: the leaf's token is this round's anchor
            }
            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            spec_tree_pos0 = pos0;
            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }

            // TREE1SEQ: the tree's extra columns follow the chain (columns 0..L) in the slot's own sequence at
            // position anchor + depth; the library masks every node to its ancestors
            // (armed first: a refused arm verifies the chain alone, with no extra column in the batch)
            if (spec_tree1.size() > spec_draft.size() + 1 &&
                    !llama_tree1seq_set(ctx_tgt, id, spec_tree1.parent.data(), (int32_t) spec_tree1.size())) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true)) {
                    SLT_WRN(*this, "%s", "[TREE1SEQ] declined: the context refused the tree, verifying the chain\n");
                }
                spec_tree1 = common_tree1seq();
                spec_q4s_tree = common_q4s_tree_plan();
            }
            if (spec_tree1.size() > spec_draft.size() + 1) {
                const int32_t b0     = spec_i_batch[0];
                const int32_t n_cols = (int32_t) spec_tree1.size();
                const int32_t n_ub   = (int32_t) llama_n_ubatch(ctx_tgt);
                const int32_t n_b    = (int32_t) llama_n_batch(ctx_tgt);
                if (b0 + n_cols <= batch.n_tokens_alloc &&
                        n_ub > 0 && b0 / n_ub == (b0 + n_cols - 1) / n_ub &&
                        n_b  > 0 && b0 / n_b  == (b0 + n_cols - 1) / n_b) {
                    spec_tree1_b0 = b0;
                    for (size_t c = spec_draft.size() + 1; c < spec_tree1.size(); ++c) {
                        add_ok &= batch.add(id, spec_tree1.tok[c], spec_tree_pos0 + spec_tree1.depth[c], true, false);
                        batch.tokens.back().tree_hidden = true;
                    }
                    GGML_ASSERT(llama_tree1seq_set(ctx_tgt, id, spec_tree1.parent.data(), n_cols));
                } else {
                    llama_tree1seq_set(ctx_tgt, id, nullptr, 0);
                    spec_tree1 = common_tree1seq();
                    spec_q4s_tree = common_q4s_tree_plan();
                    spec_tree1_b0 = -1;
                }
            }

            // TREELITE-b: the leaf is the last row of the same sequence, stored after the chain (the commit's
            // seq_rm removes it with the rejected drafts) and computed as the child of the row before
            // spec_draft[depth] (llama_spec_leaf_set). It is not a prompt token.
            if (spec_leaf.depth >= 0) {
                const int32_t n_skip = (int32_t) spec_draft.size() - spec_leaf.depth;
                if (spec_leaf_n_draft == spec_draft.size() && n_skip >= 1 && spec_tree.empty() &&
                        llama_spec_leaf_set(ctx_tgt, pos0, n_skip)) {
                    spec_leaf_armed = true;
                    spec_leaf_row   = batch.size();
                    add_ok &= batch.add(this->id, spec_leaf.token, pos0, true, false);
                    spec_tree_rounds += 1;
                } else {
                    spec_leaf = common_spec_tree_leaf();
                }
            }

            // UZU-1T: every extra path repeats the pending prefix and the anchor on its own sequence (equal length,
            // so the verify stays one ubatch), then its own tokens
            if (spec_i_batch[0] == leaf_batch_beg + n_replay_pfx && spec_tree1_b0 < 0 && !spec_leaf_armed && spec_tree.empty()) {
                // fork (NANO-EXACT-PF B5/S2/Blocker #5/#6): explicit verify / checkpoint-replay metadata carrying
                // generation token and already-accounted replay prefix count (inert when verify is off).
                const int32_t n_new_rows = 1 + (int32_t) spec_draft.size();
                if (spec_is_replay) {
                    if (n_replay_pfx > 0 || n_new_rows >= 2) {
                        spec_verify_token = llama_moe_verify_begin_ex(ctx_tgt, id, n_replay_pfx, n_new_rows, n_replay_pfx + n_new_rows, /*is_replay=*/true);
                    }
                } else if (!spec_draft.empty()) {
                    spec_verify_token = llama_moe_verify_begin_ex(ctx_tgt, id, n_replay_pfx, 1, n_replay_pfx + n_new_rows, /*is_replay=*/false);
                }
            }
            for (auto & p : spec_tree) {
                llama_pos pos = tree_pos_pre;
                for (auto token : tree_prefix) {
                    add_ok &= batch.add_tree(id, p.seq, token, pos++, false);
                }
                p.rows.clear();
                p.rows.push_back(batch.size());
                add_ok &= batch.add_tree(id, p.seq, sampled, pos++, true);
                for (auto token : p.tokens) {
                    p.rows.push_back(batch.size());
                    add_ok &= batch.add_tree(id, p.seq, token, pos++, true);
                }
            }

            spec_leaf_batch_rows = batch.size() - leaf_batch_beg;
            if (spec_leaf_chk_row >= 0 && !spec_leaf_chk.empty()) {
                spec_leaf_chk_ub1 = spec_leaf_batch_rows;
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    // adaptive draft-vocabulary tail: fold this request's output into the hot statistics.
    // generated_tokens is only filled when the task asked for its tokens back, so take the generated
    // tail of the slot's own sequence instead. The refresh happens at the next request's prompt.
    // [REPEAT] by default the next request resets the tail first when no other slot is busy, so this
    // only reaches a request that starts while another slot is mid-request (or with HOT_CARRY=1).
    void draft_vocab_observe_generated() {
        if (ctx_dft == nullptr || draft_vocab_observed || stats.n_gen <= 0) {
            return;
        }
        draft_vocab_observed = true;
        if (llama_draft_vocab_n_hot(ctx_dft) <= 0) {
            return;
        }
        if (!prompt.tokens.has_mtmd) {
            const auto & toks = prompt.tokens.get_tokens();
            const size_t n    = std::min((size_t) stats.n_gen, toks.size());
            llama_draft_vocab_observe(ctx_dft, toks.data() + (toks.size() - n), n);
        } else {
            // get_tokens() asserts with an mmproj loaded; the generated tail is text, copy it by index
            const size_t nt = prompt.tokens.size();
            const size_t n  = std::min((size_t) stats.n_gen, nt);
            llama_tokens tail;
            tail.reserve(n);
            for (size_t i = nt - n; i < nt; ++i) {
                if (prompt.tokens[i] != LLAMA_TOKEN_NULL) {
                    tail.push_back(prompt.tokens[i]);
                }
            }
            llama_draft_vocab_observe(ctx_dft, tail.data(), tail.size());
        }
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            draft_vocab_observe_generated();
            common_speculative_dgate_flush(spec, id);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            sj_kvarn_idle_pending = sj_kvarn_accepted_end >= 0 && !task->is_child();
            state = SLOT_STATE_IDLE;

            llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] land any pending copy before ckpt_spare is freed
            ckpt_spare = {};
            ckpt_prefault_end(false);

            id_last_task = task->id;
            prompt_state_last_task = prompt_state;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        llama_moe_cache_request_end(ctx_tgt); // fork (INKCACHEUX): no-op unless LLAMA_MOE_CACHE_REQ_STATS / _HEAT

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (spec_q4s_tree_on) {
            SLT_INF(*this, "[Q4S-TREE] stats: rounds=%" PRIu64 " tok/round=%.3f leaf_accepts=%" PRIu64 " rows/round=%.2f (tree_rounds=%" PRIu64 ")\n",
                    spec_q4s_rounds,
                    spec_q4s_rounds > 0 ? (double) spec_q4s_tokens / (double) spec_q4s_rounds : 0.0,
                    spec_q4s_leaf_accepts,
                    spec_q4s_rounds > 0 ? (double) spec_q4s_rows / (double) spec_q4s_rounds : 0.0,
                    spec_q4s_tree_rounds);
        }

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            if (spec_tree_rounds > 0 || spec_leaf_nonfinite > 0) {
                SLT_INF(*this, "tree verify: %" PRIu64 " / %d rounds with extra paths, %" PRIu64 " extended, %" PRIu64 " tokens from extra paths%s\n",
                        spec_tree_rounds, n_draft_verif_steps, spec_tree_won, spec_tree_tokens,
                        spec_leaf_nonfinite > 0 ? string_format(", %" PRIu64 " discarded (non-finite)", spec_leaf_nonfinite).c_str() : "");
            }
            if (spec_leaf_chk_n > 0) {
                SLT_INF(*this, "[TREELITE-CHECK] total: %" PRIu64 " rows compared, %" PRIu64 " argmax differ, max logit diff %.6f, mean kld %.3e, max kld %.3e, nonfinite %" PRIu64 "\n",
                        spec_leaf_chk_n, spec_leaf_chk_bad, spec_leaf_chk_max, spec_leaf_chk_kld / (double) spec_leaf_chk_n, spec_leaf_chk_kld_max, spec_leaf_chk_nonfinite);
            }
            // [D56] LLAMA_SPEC_ACCPOS=1 prints the per-position acceptance at info level (no -lv 4 needed)
            static const bool accpos_inf = getenv("LLAMA_SPEC_ACCPOS") != nullptr && strcmp(getenv("LLAMA_SPEC_ACCPOS"), "0") != 0;
            if (accpos_inf) {
                SLT_INF(*this, "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
            } else {
                SLT_TRC(*this, "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
            }

            if (!spec_rounds_by_w.empty()) {
                std::string per_width;
                for (size_t w = 0; w < spec_rounds_by_w.size(); ++w) {
                    if (spec_rounds_by_w[w] == 0) {
                        continue;
                    }
                    const double rounds = (double) spec_rounds_by_w[w];
                    const double ms     = (double) spec_round_us_by_w[w] / 1000.0;
                    const double tok    = (double) spec_committed_by_w[w];
                    const double ms_d   = w < spec_draft_us_by_w.size()  ? (double) spec_draft_us_by_w[w]  / 1000.0 : 0.0;
                    const double ms_v   = w < spec_verify_us_by_w.size() ? (double) spec_verify_us_by_w[w] / 1000.0 : 0.0;
                    if (!per_width.empty()) {
                        per_width += "; ";
                    }
                    per_width += string_format("w%zu: %" PRIu64 " rounds, %.2f tok/round, %.2f ms/round (draft %.2f, verify %.2f, other %.2f), %.1f tok/s",
                            w, spec_rounds_by_w[w], tok / rounds, ms / rounds, ms_d / rounds, ms_v / rounds, (ms - ms_d - ms_v) / rounds,
                            ms > 0.0 ? tok * 1000.0 / ms : 0.0);
                }
                SLT_INF(*this,
                        " round cost by draft width = (%s)\n", per_width.c_str());
                if (server_bookkeep_clock::enabled()) {
                    uint64_t rounds_all = 0;
                    for (size_t w = 0; w < spec_clock.by_width.size() && w < spec_rounds_by_w.size(); ++w) {
                        const uint64_t r = spec_rounds_by_w[w];
                        rounds_all += r;
                        if (r == 0) {
                            continue;
                        }
                        for (size_t c = 0; c < spec_clock.contexts.size(); ++c) {
                            if (!spec_clock.contexts[c]) {
                                continue;
                            }
                            const char * who = c == 0 ? "target" : "draft";
                            SLT_INF(*this, " bookkeeping w%zu %s outside draft/verify: %s\n", w, who, spec_clock.context_summary(w, c, r).c_str());
                            SLT_INF(*this, " bookkeeping detail w%zu %s outside draft/verify: %s\n", w, who, spec_clock.context_detail_summary(w, c, r).c_str());
                        }
                    }
                    if (spec_clock.draft_shared) {
                        SLT_INF(*this, "%s", " bookkeeping draft: no separate row (the drafter is not an MTP context, so its counters are in the target row)\n");
                    }
                    rounds_all = std::max<uint64_t>(rounds_all, 1);
                    for (const auto & p : llama_perf_sampler_children(common_sampler_get(smpl.get()))) {
                        SLT_INF(*this, " sampler detail %s: %" PRIu64 " calls, %.3f ms total, %.4f ms/round\n",
                                p.name, p.calls, p.time_us / 1000.0, p.time_us / (1000.0 * rounds_all));
                    }
                    const auto prep = common_sampler_get_prep_perf(smpl.get());
                    SLT_INF(*this, " sampler detail candidate-prepare(inclusive): %" PRIu64 " calls, %.3f ms total, %.4f ms/round\n",
                            prep.prepare_calls, prep.prepare_us / 1000.0, prep.prepare_us / (1000.0 * rounds_all));
                    SLT_INF(*this, " sampler detail fused-topk-select(nested): %" PRIu64 " calls, %.3f ms total, %.4f ms/round\n",
                            prep.fused_topk_calls, prep.fused_topk_us / 1000.0, prep.fused_topk_us / (1000.0 * rounds_all));
                }
                static const bool other_split = getenv("LLAMA_SPEC_OTHER_SPLIT") != nullptr && strcmp(getenv("LLAMA_SPEC_OTHER_SPLIT"), "0") != 0;
                uint64_t n_rounds = 0;
                uint64_t us_round = 0, us_draft = 0, us_verify = 0;
                for (size_t w = 0; w < spec_rounds_by_w.size(); ++w) {
                    n_rounds += spec_rounds_by_w[w];
                    us_round += spec_round_us_by_w[w];
                    us_draft += w < spec_draft_us_by_w.size() ? spec_draft_us_by_w[w] : 0;
                    us_verify += w < spec_verify_us_by_w.size() ? spec_verify_us_by_w[w] : 0;
                }
                if (other_split && n_rounds > 0) {
                    const double n = (double) n_rounds;
                    const double other = (double) (us_round - us_draft - us_verify) / 1000.0 / n;
                    const double sample = (double) spec_sample_us / 1000.0 / n;
                    const double pre = (double) spec_pre_us / 1000.0 / n;
                    SLT_INF(*this, " round other split = (other %.3f ms/round: sampler %.3f, bookkeeping to accounting %.3f, emit+loop+batch %.3f)\n",
                            other, sample, pre, other - sample - pre);
                }
            }
            if (spec_restore_rounds > 0) {
                SLT_INF(*this,
                        " checkpoint restores = %" PRIu64 " rounds (%.2f ms/restore state load; their verify + replay decode is folded into the next round's other)\n",
                        spec_restore_rounds, (double) spec_restore_us / 1000.0 / (double) spec_restore_rounds);
            }
            if (spec_save_rounds + spec_save_reused + spec_inplace_rounds > 0) {
                SLT_INF(*this,
                        " checkpoint saves = %" PRIu64 " (%.2f ms/save), reused = %" PRIu64 ", wide in-place rollbacks = %" PRIu64
                        ", replayed committed tokens = %" PRIu64 "\n",
                        spec_save_rounds, spec_save_rounds > 0 ? (double) spec_save_us / 1000.0 / (double) spec_save_rounds : 0.0,
                        spec_save_reused, spec_inplace_rounds, spec_replay_prefix_n);
            }
            if (spec_wide_rounds > 0) {
                // the fused GDN snapshot write needs min(n, K) rows; a keep-base round writes K - 1 (by the code, not a runtime probe)
                SLT_INF(*this, " keep-base rounds = %lu / wide rounds = %lu, keep-base memory = %s, fused snapshot write = %s\n",
                        spec_kb_rounds, spec_wide_rounds, llama_n_rs_keep_base() > 0 ? "on" : "off",
                        spec_kb_rounds > 0 ? "no (keep-base rounds)" : "yes");
            }
            if (spec_adapt.active()) {
                SLT_INF(*this, " adaptive depth (BL6a) = %s\n", spec_adapt.summary().c_str());
            }
            if (rtb_depth.active()) {
                SLT_INF(*this, " cost-model depth = %s\n", rtb_depth.summary().c_str());
            }
            if (smpl) {
                const auto & pq = common_sampler_get_pq_stats(smpl.get());
                if (pq.n_pos > 0) {
                    SLT_INF(*this,
                            "spec pq: n=%zu match=%zu extra=%zu rej=%zu mb_kept=%zu mean_p_d=%.4f mean_summin=%.4f\n",
                            pq.n_pos, pq.n_match, pq.n_extra, pq.n_rej, pq.n_lossy, pq.sum_p_d / pq.n_pos, pq.sum_min / pq.n_pos);
                    const auto & ptask = task ? task : task_prev;
                    const auto * sp = ptask ? &ptask->params.sampling : nullptr;
                    if (pq.n_mb_weighted > 0 || pq.n_mb_no_consec > 0 ||
                            (sp && sp->spec_lossy && (sp->spec_mb_kappa > 1.0f || sp->spec_mb_alpha != 1.0f || sp->spec_mb_no_consec))) {
                        SLT_INF(*this,
                                "spec pq mb: weighted=%zu no_consec_skip=%zu kappa=%.4g alpha=%.4g pos_weight=%d no_consec=%d\n",
                                pq.n_mb_weighted, pq.n_mb_no_consec,
                                sp ? (double) sp->spec_mb_kappa : 0.0,
                                sp ? (double) sp->spec_mb_alpha : 1.0,
                                sp && sp->spec_mb_pos_weight ? 1 : 0,
                                sp && sp->spec_mb_no_consec ? 1 : 0);
                    }
                    if (pq.n_rbudget_pos > 0) {
                        SLT_INF(*this, "[Q4S-DQ] rbudget p/q verified positions=%zu of %zu\n",
                                pq.n_rbudget_pos, pq.n_pos);
                    }
                }
            }
        }

        common_speculative_print_stats(spec);
        llama_d1_log_counters(ctx_tgt, string_format("slot %d task %d", id, task ? task->id : -1).c_str()); // [D0]
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] checkpoint bytes must land before cloning
        other.prompt = prompt.clone();
        // fork (ELASTICMEM): only n>1 children with their own prompt come here (shared prefix): they take the parent's age
        other.t_kv_nonempty_us = t_kv_nonempty_us; other.n_prompt_prev = 0;
        other.bump_prompt_state();
    }

    void copy_state_to(server_slot & other, bool finish_memory = false) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] checkpoint bytes must land before cloning
        auto child_prompt = prompt.clone();
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);
        if (finish_memory && !llama_memory_update(ctx_tgt)) {
            throw std::runtime_error("cannot finish the KV fork");
        }

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = std::move(child_prompt);
        // fork (ELASTICMEM): an n>1 child continues its parent's conversation, so it takes the parent's age
        other.t_kv_nonempty_us = t_kv_nonempty_us; other.n_prompt_prev = n_prompt_prev;
        other.bump_prompt_state();
        other.draft_vocab_bypass = draft_vocab_bypass;
        other.draft_vocab_recent.clear();
        other.init_sampler();
    }
};

// Build the mtmd batch starting at idx, batching as many consecutive compatible media chunks as possible.
static void build_mtmd_batch(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, mtmd_context * batch_ctx) {
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(batch_ctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);
}

// Lets the caller lend the LLM's VRAM to the vision encoder for the duration of
// one encode. acquire(batch) receives the exact batch to be encoded and returns
// a GPU-resident mmproj context, or nullptr to encode on the host as before;
// release() gives the context - and with it the VRAM - straight back.
// See llama_sched_release(), llama_vram_borrow_begin(), and mtmd_batch_set_ctx().
struct mtmd_vram_swap {
    std::function<mtmd_context *(const mtmd_batch *)> acquire;
    std::function<void(mtmd_context *)>               release;
};

// Encode one media chunk, borrowing the LLM's idle/loanable VRAM for the
// encode when the caller offered a swap. The batch is built first on the
// persistent context so acquire() knows the exact image resolution and count,
// and re-pointed back at the persistent projector before the borrowed context
// - and with it the VRAM - is given back.
static int encode_mtmd_chunk_swapped(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx,
        const mtmd_vram_swap * swap) {
    struct borrowed_ctx {
        const mtmd_vram_swap * swap   = nullptr;
        mtmd_context *         ctx    = nullptr;
        mtmd::batch_ptr *      mbatch = nullptr;
        mtmd_context *         host   = nullptr;

        void give_back() noexcept {
            if (ctx != nullptr) {
                try {
                    if (mbatch != nullptr && *mbatch != nullptr && host != nullptr) {
                        mtmd_batch_set_ctx(mbatch->get(), host);
                    }
                    swap->release(ctx);
                } catch (...) {
                }
                ctx = nullptr;
            }
        }

        ~borrowed_ctx() noexcept { give_back(); }
    } gpu;

    build_mtmd_batch(slot, mbatch, idx, slot.mctx);

    if (swap != nullptr && swap->acquire && swap->release) {
        gpu.swap   = swap;
        gpu.mbatch = &mbatch;
        gpu.host   = slot.mctx;
        gpu.ctx    = swap->acquire(mbatch.get());
        if (gpu.ctx != nullptr) {
            mtmd_batch_set_ctx(mbatch.get(), gpu.ctx);
        }
    }

    int32_t res = mtmd_batch_encode(mbatch.get());
    const bool was_swapped = gpu.ctx != nullptr;
    gpu.give_back();

    if (res != 0 && was_swapped) {
        SLT_WRN(slot, "swapped/dynamic GPU mtmd encode failed for chunk idx = %zu (res = %d), falling back to host\n",
                idx, res);
        mtmd_batch_set_ctx(mbatch.get(), slot.mctx);
        res = mtmd_batch_encode(mbatch.get());
    }

    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out,
        const mtmd_vram_swap * swap) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec_media ? nullptr : slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk_swapped(slot, mbatch, idx, swap) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // LLAMA_SERVER_PREFILL_CANCEL: task ids of the prompt-only view being decoded, and whether the decode stopped
    std::vector<int> prefill_cancel_ids;
    bool prefill_cancel_stopped = false;

    // called by the target context before each ubatch after the first: stop once every request in the view is cancelled
    static bool prefill_cancel_cb(void * user) {
        auto * self = static_cast<server_context_impl *>(user);
        for (const int id_task : self->prefill_cancel_ids) {
            if (!self->queue_tasks.cancel_posted(id_task)) {
                return false;
            }
        }
        return !self->prefill_cancel_ids.empty();
    }

    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // Hooks for --mmproj-vram-swap. The projector is kept on the host, where it
    // costs only RAM; for the duration of one encode we hand the LLM's
    // per-ubatch compute buffers back (idle at that moment, and gigabytes at a
    // large context) and load a GPU-resident projector into that space. No
    // weights move between devices: the transient context reads the same mmproj
    // file, which is in the page cache after the first request.
    mtmd_vram_swap mmproj_vram_swap_hooks() {
        mtmd_vram_swap swap;

        swap.acquire = [this](const mtmd_batch *) -> mtmd_context * {
            if (params_base.mmproj.path.empty() || params_base.mmproj_use_gpu) {
                return nullptr; // nothing to swap, or already resident
            }

            const int64_t t_start = ggml_time_us();

            selfcommit_sync_release();
            llama_sched_release(ctx_tgt);
            if (ctx_dft) {
                llama_sched_release(ctx_dft);
            }

            mtmd_context_params mp = mtmd_context_params_default();
            mp.use_gpu          = true;
            mp.device           = params_base.mmproj_device;
            mp.print_timings    = false;
            mp.warmup           = false; // one-shot: a warmup encode would double the cost
            mp.n_threads        = params_base.cpuparams.n_threads;
            mp.flash_attn_type  = params_base.flash_attn_type;
            mp.image_min_tokens = params_base.image_min_tokens;
            mp.image_max_tokens = params_base.image_max_tokens;
            mp.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mp.media_marker     = get_media_marker();

            mtmd_context * gpu = mtmd_init_from_file(params_base.mmproj.path.c_str(), model_tgt, mp);
            if (gpu == nullptr) {
                SRV_WRN("%s", "mmproj vram swap: could not place the projector on the GPU, encoding on the host\n");
                return nullptr;
            }

            SRV_INF("mmproj vram swap: projector on GPU after %.0f ms\n",
                    (ggml_time_us() - t_start) / 1000.0);
            return gpu;
        };

        swap.release = [](mtmd_context * gpu) {
            const int64_t t_start = ggml_time_us();
            mtmd_free(gpu);
            SRV_DBG("mmproj vram swap: projector released after %.0f ms\n",
                    (ggml_time_us() - t_start) / 1000.0);
        };

        return swap;
    }

    // fork (VISROT, --mmproj-rotate, default off; LLAMA_MMPROJ_ROTATE=0 kill switch). The projector is counted in the
    // memory fit and loaded on the GPU at start, as with plain offload, but it does not hold that memory for good:
    //  - mctx (every slot's persistent context) is a host copy, used for tokenizing and as the encode fallback;
    //  - mctx_gpu is the GPU copy. It stays on the card while nothing else wants the memory;
    //  - the target context's prompt ubatch ladder evicts it (llama_set_vram_reclaim) when a prompt chunk fits
    //    neither in free memory nor in the KV loan, before it steps down; the ladder then measures again;
    //  - the next image encode loads it back (the LLM's idle compute buffers are released first, as with
    //    --mmproj-vram-swap, so the reload never competes with a large prompt reserve) and it stays resident again.
    // The batch is re-pointed at the host copy after each encode, so freeing mctx_gpu never leaves a dangling user.
    mtmd_context *      mctx_gpu              = nullptr;
    bool                mmproj_rotate_on      = false;
    mtmd_context_params mmproj_rotate_params  = mtmd_context_params_default();
    size_t              mmproj_rotate_bytes   = 0; // device bytes of the GPU copy (estimate from the fit probe)
    int                 mmproj_rotate_reloads = 0;
    int                 mmproj_rotate_evicts  = 0;
    int                 mmproj_rotate_skips   = 0;  // [GH172] prompts too short to evict for
    int64_t             mmproj_rotate_prompt_left = -1; // prompt tokens left incl. the decode in flight (-1 = unknown)
    int64_t             mmproj_rotate_prompt_seq  = 0;  // counts prompts: one skip log line per prompt
    int64_t             mmproj_rotate_skip_seq    = -1;

    static size_t mmproj_gpu_free_mib() {
        size_t sum = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                sum += free;
            }
        }
        return sum >> 20;
    }

    // llama_vram_reclaim_cb: called by the target context's ub ladder on the decode thread
    static size_t mmproj_rotate_reclaim(void * user_data, bool evict) {
        auto * self = static_cast<server_context_impl *>(user_data);
        if (self->mctx_gpu == nullptr) {
            return 0;
        }
        if (!evict) {
            return std::max<size_t>(self->mmproj_rotate_bytes, 1);
        }
        // [GH172] a short prompt does not gain enough from 2048-row chunks to pay the next image's reload: keep it.
        // mmproj_rotate_prompt_left is set by update_slots() just before each prompt decode (this call's rows plus every
        // slot's unread prompt); -1 = not a prompt decode, evict as before.
        const int64_t min_tokens = self->params_base.mmproj_rotate_min_tokens;
        const int64_t left       = self->mmproj_rotate_prompt_left;
        if (min_tokens > 0 && left >= 0 && left < min_tokens) {
            if (self->mmproj_rotate_skip_seq != self->mmproj_rotate_prompt_seq) {
                self->mmproj_rotate_skip_seq = self->mmproj_rotate_prompt_seq;
                self->mmproj_rotate_skips++;
                SRV_INF("[VISROT] image projector kept on the card: %lld prompt tokens still to read < %lld "
                        "(--mmproj-rotate-min-tokens; skips %d)\n", (long long) left, (long long) min_tokens,
                        self->mmproj_rotate_skips);
            }
            return 0;
        }
        const int64_t t_start  = ggml_time_us();
        const size_t  free_pre = mmproj_gpu_free_mib();
        mtmd_free(self->mctx_gpu);
        self->mctx_gpu = nullptr;
        self->mmproj_rotate_evicts++;
        const size_t free_post = mmproj_gpu_free_mib();
        SRV_INF("[VISROT] image projector evicted for the prompt ubatch ladder in %.0f ms: GPU free %zu -> %zu MiB "
                "(evictions %d, reloads %d)\n", (ggml_time_us() - t_start) / 1000.0, free_pre, free_post,
                self->mmproj_rotate_evicts, self->mmproj_rotate_reloads);
        return free_post > free_pre ? (free_post - free_pre) << 20 : 0;
    }

    mtmd_vram_swap mmproj_rotate_hooks() {
        mtmd_vram_swap swap;

        swap.acquire = [this](const mtmd_batch *) -> mtmd_context * {
            if (mctx_gpu != nullptr) {
                SRV_DBG("%s", "[VISROT] image projector resident, encoding on the GPU\n");
                return mctx_gpu;
            }
            const int64_t t_start = ggml_time_us();
            // the ladder may hold a large prompt reserve where the projector lived: hand the idle compute back first
            selfcommit_sync_release();
            llama_sched_release(ctx_tgt);
            if (ctx_dft) {
                llama_sched_release(ctx_dft);
            }
            const size_t free_pre = mmproj_gpu_free_mib();
            mctx_gpu = mtmd_init_from_file(params_base.mmproj.path.c_str(), model_tgt, mmproj_rotate_params);
            if (mctx_gpu == nullptr) {
                SRV_WRN("%s", "[VISROT] could not put the image projector back on the GPU, encoding on the host\n");
                return nullptr;
            }
            mmproj_rotate_reloads++;
            SRV_INF("[VISROT] image projector resident again after %.0f ms (GPU free %zu -> %zu MiB; reloads %d, evictions %d)\n",
                    (ggml_time_us() - t_start) / 1000.0, free_pre, mmproj_gpu_free_mib(), mmproj_rotate_reloads,
                    mmproj_rotate_evicts);
            return mctx_gpu;
        };

        // stays resident: the ub ladder evicts it when a prompt chunk needs the memory
        swap.release = [](mtmd_context *) {};

        return swap;
    }

    // fork (VISDYN, --mmproj-dynamic / LLAMA_VISION_DYNAMIC, default on; --no-mmproj-dynamic / =0 forces off):
    // 0 MiB idle GPU vision VRAM on text turns (weights off-GPU, 0 MiB vision workspace).
    // On image arrival: measure target-device weights + batch compute workspace (0 GPU alloc),
    // cooperatively borrow strictly reversible VRAM from the LLM without dropping active prompt KV,
    // encode on GPU, immediately free GPU vision workspace/weights and return borrowed VRAM (or fall back to CPU).
    bool                       mmproj_dynamic_on            = false;
    mtmd_context_params        mmproj_dynamic_params        = mtmd_context_params_default();
    ggml_backend_dev_t         mmproj_dynamic_dev           = nullptr;
    size_t                     mmproj_dynamic_weights_bytes    = 0;
    size_t                     mmproj_dynamic_compute_bytes    = 0;
    size_t                     mmproj_dynamic_max_tensor_bytes = 0;
    size_t                     mmproj_dynamic_saved_bytes      = 0;
    enum llama_flash_attn_type mmproj_dynamic_flash_attn    = LLAMA_FLASH_ATTN_TYPE_AUTO;
    int                        mmproj_dynamic_attempts      = 0;
    int                        mmproj_dynamic_fallbacks     = 0;

    static std::string mmproj_physical_device_key(ggml_backend_dev_t dev) {
        if (dev == nullptr) {
            return "default";
        }
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        if (props.device_id != nullptr && props.device_id[0] != '\0') {
            std::string key(props.device_id);
            // Strip virtual CUDA suffix "-v<digits>" (ggml-cuda virtual devices sharing one physical GPU)
            const size_t pos = key.rfind("-v");
            if (pos != std::string::npos && pos + 2 < key.size()) {
                bool all_digits = true;
                for (size_t i = pos + 2; i < key.size(); ++i) {
                    if (key[i] < '0' || key[i] > '9') {
                        all_digits = false;
                        break;
                    }
                }
                if (all_digits) {
                    key.resize(pos);
                }
            }
            return key;
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "dev-%p", (const void *) dev);
        return std::string(buf);
    }

    static std::mutex & mmproj_dynamic_device_mutex(ggml_backend_dev_t dev) {
        static std::mutex map_mtx;
        static std::map<std::string, std::unique_ptr<std::mutex>> dev_mtxs;
        const std::string key = mmproj_physical_device_key(dev);
        std::lock_guard<std::mutex> g(map_mtx);
        auto & ptr = dev_mtxs[key];
        if (!ptr) {
            ptr = std::make_unique<std::mutex>();
        }
        return *ptr;
    }

    static size_t mmproj_dev_free_bytes(ggml_backend_dev_t dev) {
        if (dev != nullptr) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            return free;
        }
        return mmproj_gpu_free_mib() << 20;
    }

    static size_t mmproj_dynamic_margin_bytes() {
        constexpr unsigned long long k_default_mib = 128ull;
        constexpr unsigned long long k_min_mib     = 32ull;
        const unsigned long long k_max_mib         = (SIZE_MAX >> 20) / 2;
        const char * e = getenv("LLAMA_VISION_DYNAMIC_MARGIN_MIB");
        if (!e || !e[0]) {
            return (size_t) k_default_mib << 20;
        }
        errno = 0;
        char * end = nullptr;
        const unsigned long long parsed = std::strtoull(e, &end, 10);
        if (errno != 0 || end == e || *end != '\0' || e[0] == '-') {
            return (size_t) k_default_mib << 20;
        }
        const unsigned long long clamped = std::min(k_max_mib, std::max(k_min_mib, parsed));
        return (size_t) clamped << 20;
    }

    mtmd_vram_swap mmproj_dynamic_hooks() {
        struct visdyn_tx {
            std::unique_lock<std::mutex> dev_lock;
            uint64_t                     tok_dft = 0;
            uint64_t                     tok_tgt = 0;
        };
        auto tx = std::make_shared<visdyn_tx>();

        mtmd_vram_swap swap;

        swap.acquire = [this, tx](const mtmd_batch * batch) -> mtmd_context * {
            if (!mmproj_dynamic_on || params_base.mmproj.path.empty()) {
                return nullptr;
            }
            const int64_t t_start = ggml_time_us();

            size_t est_weights = 0;
            size_t est_compute = 0;
            const int32_t est_rc = batch != nullptr
                ? mtmd_batch_estimate_vram(batch, mmproj_dynamic_dev, mmproj_dynamic_flash_attn, &est_weights, &est_compute)
                : 1;
            if (est_rc != 0 || est_compute == 0) {
                mmproj_dynamic_fallbacks++;
                SRV_WRN("[VISDYN] batch VRAM estimate failed (rc=%d, workspace=%zu); falling back to CPU (fallbacks %d)\n",
                        est_rc, est_compute, mmproj_dynamic_fallbacks);
                return nullptr;
            }

            const size_t weights_need = est_weights > 0 ? est_weights : mmproj_dynamic_weights_bytes;
            const size_t compute_need = est_compute;
            const size_t conv_pad     = mmproj_dynamic_max_tensor_bytes;
            const size_t scratch_pad  = std::max(compute_need / 4, size_t(128) << 20);
            const size_t margin_bytes = mmproj_dynamic_margin_bytes();

            const size_t need_bytes  = mtmd_vision_dynamic_need_bytes(weights_need, compute_need, conv_pad);
            const size_t target_free = (need_bytes > SIZE_MAX - margin_bytes) ? SIZE_MAX : (need_bytes + margin_bytes);

            // Serialize dynamic vision borrow/load/encode/return per GPU device across replicas/threads
            tx->dev_lock = std::unique_lock<std::mutex>(mmproj_dynamic_device_mutex(mmproj_dynamic_dev));
            tx->tok_dft  = 0;
            tx->tok_tgt  = 0;

            struct acquire_rollback_guard {
                llama_context *          tgt;
                llama_context *          dft;
                std::shared_ptr<visdyn_tx> tx_ptr;
                bool                     committed = false;
                ~acquire_rollback_guard() noexcept {
                    if (!committed && tx_ptr) {
                        if (tx_ptr->tok_tgt != 0 && tgt != nullptr) {
                            (void) llama_vram_borrow_end(tgt, tx_ptr->tok_tgt);
                            tx_ptr->tok_tgt = 0;
                        }
                        if (tx_ptr->tok_dft != 0 && dft != nullptr) {
                            (void) llama_vram_borrow_end(dft, tx_ptr->tok_dft);
                            tx_ptr->tok_dft = 0;
                        }
                        if (tx_ptr->dev_lock.owns_lock()) {
                            tx_ptr->dev_lock.unlock();
                        }
                    }
                }
            } rb_guard { ctx_tgt, ctx_dft, tx, false };

            selfcommit_sync_release();

            const size_t free_before = mmproj_dev_free_bytes(mmproj_dynamic_dev);
            size_t free_after_borrow = free_before;

            if (free_after_borrow < target_free) {
                if (ctx_dft != nullptr) {
                    const auto br_dft = llama_vram_borrow_begin(ctx_dft, mmproj_dynamic_dev, need_bytes, margin_bytes);
                    tx->tok_dft = br_dft.token;
                    free_after_borrow = mmproj_dev_free_bytes(mmproj_dynamic_dev);
                }
                if (free_after_borrow < target_free && ctx_tgt != nullptr) {
                    const auto br_tgt = llama_vram_borrow_begin(ctx_tgt, mmproj_dynamic_dev, need_bytes, margin_bytes);
                    tx->tok_tgt = br_tgt.token;
                    free_after_borrow = mmproj_dev_free_bytes(mmproj_dynamic_dev);
                }
            }

            const size_t borrowed_bytes = free_after_borrow > free_before ? free_after_borrow - free_before : 0;
            if (free_after_borrow < target_free) {
                mmproj_dynamic_fallbacks++;
                SRV_WRN("[VISDYN] insufficient GPU VRAM for vision encode (need %.1f MiB: weights %.1f + batch workspace %.1f "
                        "+ conv %.1f + scratch %.1f + margin %.1f; GPU free %.1f -> %.1f MiB, borrowed %.1f MiB); returning borrowed VRAM, "
                        "falling back to CPU (fallbacks %d)\n",
                        need_bytes / 1048576.0, weights_need / 1048576.0, compute_need / 1048576.0,
                        conv_pad / 1048576.0, scratch_pad / 1048576.0, margin_bytes / 1048576.0,
                        free_before / 1048576.0, free_after_borrow / 1048576.0, borrowed_bytes / 1048576.0,
                        mmproj_dynamic_fallbacks);
                return nullptr; // rb_guard rolls back owned tokens and unlocks dev_lock
            }

            mtmd_context * gpu = mtmd_init_from_file(params_base.mmproj.path.c_str(), model_tgt, mmproj_dynamic_params);
            if (gpu == nullptr) {
                mmproj_dynamic_fallbacks++;
                SRV_WRN("[VISDYN] could not load GPU vision projector (need %.1f MiB, free %.1f MiB); returning borrowed VRAM, "
                        "falling back to CPU (fallbacks %d)\n",
                        need_bytes / 1048576.0, free_after_borrow / 1048576.0, mmproj_dynamic_fallbacks);
                return nullptr; // rb_guard rolls back owned tokens and unlocks dev_lock
            }

            rb_guard.committed = true;
            mmproj_dynamic_attempts++;
            const size_t free_post_load = mmproj_dev_free_bytes(mmproj_dynamic_dev);
            SRV_INF("[VISDYN] acquired GPU vision in %.0f ms: est need %.1f MiB (weights %.1f + batch workspace %.1f), "
                    "borrowed %.1f MiB, GPU free %.1f -> %.1f -> %.1f MiB (acquires %d)\n",
                    (ggml_time_us() - t_start) / 1000.0,
                    need_bytes / 1048576.0, weights_need / 1048576.0, compute_need / 1048576.0,
                    borrowed_bytes / 1048576.0,
                    free_before / 1048576.0, free_after_borrow / 1048576.0, free_post_load / 1048576.0,
                    mmproj_dynamic_attempts);
            return gpu;
        };

        swap.release = [this, tx](mtmd_context * gpu) {
            const int64_t t_start = ggml_time_us();
            const size_t free_pre = mmproj_dev_free_bytes(mmproj_dynamic_dev);
            mtmd_free(gpu);
            const size_t free_after_free = mmproj_dev_free_bytes(mmproj_dynamic_dev);
            size_t restored = 0;
            if (tx->tok_tgt != 0 && ctx_tgt != nullptr) {
                restored += llama_vram_borrow_end(ctx_tgt, tx->tok_tgt);
                tx->tok_tgt = 0;
            }
            if (tx->tok_dft != 0 && ctx_dft != nullptr) {
                restored += llama_vram_borrow_end(ctx_dft, tx->tok_dft);
                tx->tok_dft = 0;
            }
            const size_t free_post = mmproj_dev_free_bytes(mmproj_dynamic_dev);
            if (tx->dev_lock.owns_lock()) {
                tx->dev_lock.unlock();
            }
            const size_t freed_vision = free_after_free > free_pre ? free_after_free - free_pre : 0;
            SRV_INF("[VISDYN] returned GPU vision in %.0f ms: freed %.1f MiB vision VRAM (0 MiB idle), "
                    "restored %.1f MiB LLM caches (GPU free %.1f -> %.1f -> %.1f MiB)\n",
                    (ggml_time_us() - t_start) / 1000.0,
                    freed_vision / 1048576.0, restored / 1048576.0,
                    free_pre / 1048576.0, free_after_free / 1048576.0, free_post / 1048576.0);
        };

        return swap;
    }

    // the swap hooks the encode borrows through, or nullptr for the plain path
    bool mmproj_swap_hooks(mtmd_vram_swap & swap) {
        if (mmproj_dynamic_on) {
            swap = mmproj_dynamic_hooks();
            return true;
        }
        if (mmproj_rotate_on) {
            swap = mmproj_rotate_hooks();
            return true;
        }
        if (params_base.mmproj_vram_swap) {
            swap = mmproj_vram_swap_hooks();
            return true;
        }
        return false;
    }
    common_grammar_draft_vocab_ptr grammar_draft_vocab; // --spec-grammar-forced lookups, dropped when a model loads

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    int replica_id     = -1; // >= 0 in multi-replica mode
    int slot_id_offset = 0;

    server_state_callback_t         callback_state      = [](server_state, json) -> void {};
    server_slot_state_callback_t    callback_slot_state;
    server_slot_contexts_callback_t callback_slot_contexts;
    server_ram_cache_callback_t     callback_ram_cache;

    void emit_slot_contexts() const {
        if (!callback_slot_contexts) {
            return;
        }
        std::vector<int32_t> ctxs;
        ctxs.reserve(slots.size());
        for (const auto & s : slots) {
            ctxs.push_back(s.n_ctx);
        }
        callback_slot_contexts(replica_id, ctxs);
    }

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        stall_watch_stop();

        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // cost-model depth for the slot's next draft (LLAMA_RTB_COSTDEPTH / LLAMA_RTB_REQDEPTH); 0 = no pick
    int rtb_depth_pick(server_slot & slot) {
        if (!slot.rtb_depth.active()) {
            slot.rtb_depth.reset(common_speculative_n_max(spec.get()));
            slot.rtb_depth.decay = server_rtb_reqdepth()
                    ? rtb::env_num("LLAMA_RTB_REQDEPTH_DECAY", 0.995, 0.5, 1.0)
                    : rtb::env_num("LLAMA_RTB_COSTDEPTH_DECAY", 0.97, 0.5, 1.0);
            // REQDEPTH caps the streak window [n_min_adaptive, n_max] from above, so its floor is
            // the window floor (LLAMA_RTB_REQDEPTH_FLOOR overrides); COSTDEPTH keeps floor 1
            slot.rtb_depth.floor_d = server_rtb_reqdepth()
                    ? (int) rtb::env_num("LLAMA_RTB_REQDEPTH_FLOOR",
                            std::max(1, params_base.speculative.draft.n_min_adaptive), 1, 64)
                    : (int) rtb::env_num("LLAMA_RTB_COSTDEPTH_FLOOR", 1, 1, 64);
            slot.rtb_depth.hyst = server_rtb_reqdepth() ? rtb::env_num("LLAMA_RTB_REQDEPTH_HYST", 0.02, 0.0, 1.0) : 0.0;
            slot.rtb_depth.prior_flat = server_rtb_reqdepth();
        }
        const int d = slot.rtb_depth.pick((double) slot.prompt.tokens.pos_next());
        if (server_rtb_reqdepth()) {
            slot.rtb_depth.note_pick(d);
        }
        return d;
    }

    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;
    common_params params_load;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;
    size_t verify_budget_next = 0;
    bool verify_budget_logged = false;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    // [SPLITOVL] chain-ahead verify (LLAMA_SPLIT_OVERLAP=1, default off): with one slot under -sm layer on two cards
    // the drafter drafts 2n+1 tokens instead of n (LLAMA_SPLIT_OVERLAP_DEPTH=N picks the depth; the DSpark block
    // caps it), and the verify runs as two windows: the first n+1 rows (what the plain round would verify) and the
    // chained rest. The pipeline-parallel scheduler starts the second window on card A while card B finishes the
    // first, and the row reads wait per window. Acceptance, rollback and the drafter see one ordinary wide round.
    int32_t  split_ovl_window    = 0;  // rows of the first window, 0 = off
    int32_t  split_ovl_depth_off = -1; // the draft depth before the raise
    uint64_t n_split_ovl_rounds  = 0;

    static bool server_view_one_seq(const common_batch & view) {
        return view.size() > 0 && std::all_of(view.tokens.begin(), view.tokens.end(), [&](const auto & t) {
            return t.seq_ids_extra.empty() && t.seq_id == view.tokens.front().seq_id;
        });
    }

    // before the contexts are made: the deeper draft has to size the outputs and the recurrent rollback ring
    void server_split_overlap_plan(common_params & p) {
        split_ovl_window    = 0;
        split_ovl_depth_off = -1;
        const char * e = getenv("LLAMA_SPLIT_OVERLAP");
        const int flag = e ? atoi(e) : 0;
        if (flag != 1 && flag != 2) {
            return;
        }
        const char * why = nullptr;
        if (p.n_parallel != 1) {
            why = "needs one slot (-np 1)";
        } else if (p.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            why = "not with -sm tensor";
        } else if (common_speculative_n_max(&p.speculative) <= 0 || p.speculative.draft.n_max <= 0) {
            why = "needs a drafter (draft model, MTP or DSpark)";
        } else if (p.speculative.has_synth()) {
            why = "not with synthetic acceptance";
        }
        if (why) {
            SRV_WRN("split overlap chain-ahead off: %s\n", why);
            return;
        }
        const int32_t n = p.speculative.draft.n_max;
        int32_t depth = 2 * n + 1;
        if (const char * d = getenv("LLAMA_SPLIT_OVERLAP_DEPTH"); d && atoi(d) > n) {
            depth = atoi(d);
        }
        split_ovl_depth_off           = n;
        split_ovl_window              = n + 1;
        p.speculative.draft.n_max     = depth;
        SRV_INF("split overlap chain-ahead: draft depth %d -> %d, verify windows of %d + rest rows\n", n, depth, n + 1);
    }

    // after the target context is made: the context decides (two cards, layer split, pipeline parallel)
    void server_split_overlap_attach(common_params & p) {
        if (split_ovl_window <= 0) {
            return;
        }
        if (llama_n_rs_seq(ctx_tgt) >= (uint32_t) split_ovl_window) {
            // recurrent/hybrid memory: the rollback ring needs the verify tail (n_rs_seq rows) in one ubatch, so the
            // verify cannot be cut into windows inside one decode
            SRV_WRN("split overlap chain-ahead off: recurrent rollback depth %u >= window %d; draft depth back to %d\n",
                    llama_n_rs_seq(ctx_tgt), split_ovl_window, split_ovl_depth_off);
            p.speculative.draft.n_max = split_ovl_depth_off;
            split_ovl_window = 0;
            return;
        }
        if (!llama_split_overlap_init(ctx_tgt)) {
            SRV_WRN("split overlap chain-ahead off: the context refused it; draft depth back to %d\n", split_ovl_depth_off);
            p.speculative.draft.n_max = split_ovl_depth_off;
            split_ovl_window = 0;
        }
    }

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    int32_t spec_tree_n = 0; // UZU-1T: extra verify paths per round (LLAMA_SPEC_TREE, after the config checks)
    bool spec_tree1seq = false; // TREE1SEQ (LLAMA_TREE1SEQ=1): those paths verify in the slot's own sequence
    bool spec_q4s_tree = false; // Q4S-TREE (LLAMA_Q4S_TREE=1): MTP 1-seq multi-leaf tree verify
    int32_t spec_hybrid_ngram_max     = 0;    // cached max hybrid 4-gram span from load_model() (0 = off)
    bool    spec_hybrid_ngram_rs_wide = true; // cached LLAMA_SPEC_HYBRID_NGRAM_RS_WIDE from load_model()
    bool    spec_leaf_on = false; // TREELITE-b: one leaf per round in the chain's sequence (LLAMA_SPEC_TREE_LIGHT, after the config checks)
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;
    const bool spec_xbyte = common_spec_xbyte_cfg::get().on;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;
    std::unique_ptr<server_park_pool>    park_pool; // [PARK] MEGAK3-PARK (LLAMA_SERVER_PARK_MIB), null = off

    // LLAMA_SERVER_WARM_STAGGER (default off): staggered warm prefill, see server-warm-stagger.h
    struct warm_parked_task {
        server_task task;
        uint64_t    slot_state = 0;
    };
    server_warm_stagger           warm_stagger = server_warm_stagger::from_env();
    // SWP-CHUNKSTALL (LLAMA_SERVER_CHUNKSTALL=1, default off): cap prompt work per round while writers wait, see header
    server_chunkstall             chunkstall = server_chunkstall::from_env();
    int32_t                       chunkstall_round_writer_rows = 0; // this round's writer rows (set by pre_decode)
    int32_t                       chunkstall_round_prompt_rows = 0; // this round's prompt rows (set by pre_decode)
    bool                          chunkstall_round_ok          = true; // false: the round was cut short (cancel / error)
    int64_t                       chunkstall_round_wait_us     = 0;    // heat-gate waits inside the round (not prompt cost)
    std::vector<warm_parked_task> warm_parked; // warm tasks waiting for their turn, at most one per slot

    // --keep-warm N (opt-in, default 0 = off): keep GPU clocks boosted between requests via optional CUDA hooks
    using keep_warm_start_fn = bool (*)(int, double);
    using keep_warm_stop_fn  = void (*)(void);
    keep_warm_start_fn keep_warm_start_proc = nullptr;
    keep_warm_stop_fn  keep_warm_stop_proc  = nullptr;
    int                keep_warm_device     = -1;
    bool               keep_warm_pending    = false;
    bool               keep_warm_logged     = false;
    bool               keep_warm_engaged    = false; // [KEEPWARM] ENGAGED line printed once

    void keep_warm_init() {
        keep_warm_start_proc = nullptr;
        keep_warm_stop_proc  = nullptr;
        keep_warm_device     = -1;
        keep_warm_pending    = false;

        if (!(params_base.keep_warm_seconds > 0.0)) {
            return;
        }

        if (!keep_warm_logged) {
            keep_warm_logged = true;
            // WARN, not INF: ggml/server INFO maps to trace in common/log.cpp
            SRV_WRN("[KEEPWARM] requested: %g s after each request\n", params_base.keep_warm_seconds);
        }

        if (replica_id >= 0) {
            // one process-wide warm state: replicas would stop each other's warming
            SRV_WRN("%s", "[KEEPWARM] not supported in multi-replica mode (one shared warm state); keep-warm disabled\n");
            return;
        }

        ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
        if (cuda_reg == nullptr) {
            SRV_WRN("%s", "[KEEPWARM] CUDA backend not available; keep-warm disabled\n");
            return;
        }

        auto start_fn = reinterpret_cast<keep_warm_start_fn>(
            ggml_backend_reg_get_proc_address(cuda_reg, "ggml_backend_cuda_keep_warm_start"));
        auto stop_fn = reinterpret_cast<keep_warm_stop_fn>(
            ggml_backend_reg_get_proc_address(cuda_reg, "ggml_backend_cuda_keep_warm_stop"));
        if (start_fn == nullptr || stop_fn == nullptr) {
            SRV_WRN("%s", "[KEEPWARM] CUDA backend does not export keep-warm hooks; keep-warm disabled\n");
            return;
        }

        const size_t n_cuda = ggml_backend_reg_dev_count(cuda_reg);
        const std::vector<ggml_backend_dev_t> target_devs = server_target_fit_devices(params_base);
        auto find_cuda_idx = [&](ggml_backend_dev_t dev) -> int {
            if (dev == nullptr || ggml_backend_dev_backend_reg(dev) != cuda_reg) {
                return -1;
            }
            for (size_t i = 0; i < n_cuda; ++i) {
                if (ggml_backend_reg_dev_get(cuda_reg, i) == dev) {
                    return (int) i;
                }
            }
            return -1;
        };

        int target_dev = -1;
        if (params_base.main_gpu >= 0 && (size_t) params_base.main_gpu < target_devs.size()) {
            target_dev = find_cuda_idx(target_devs[params_base.main_gpu]);
        }
        if (target_dev < 0) {
            for (ggml_backend_dev_t dev : target_devs) {
                target_dev = find_cuda_idx(dev);
                if (target_dev >= 0) {
                    break;
                }
            }
        }
        if (target_dev < 0) {
            SRV_WRN("%s", "[KEEPWARM] no target CUDA device selected; keep-warm disabled\n");
            return;
        }

        keep_warm_start_proc = start_fn;
        keep_warm_stop_proc  = stop_fn;
        keep_warm_device     = target_dev;
    }

    void keep_warm_stop() {
        if (keep_warm_stop_proc != nullptr) {
            keep_warm_stop_proc();
        }
    }

    void keep_warm_start() {
        if (keep_warm_start_proc != nullptr && keep_warm_device >= 0 && params_base.keep_warm_seconds > 0.0) {
            const bool started = keep_warm_start_proc(keep_warm_device, params_base.keep_warm_seconds);
            if (started && !keep_warm_engaged) {
                keep_warm_engaged = true;
                SRV_WRN("[KEEPWARM] ENGAGED: device %d warm for %g s after each request (stops on the next request)\n",
                        keep_warm_device, params_base.keep_warm_seconds);
            }
        }
    }

    // --eval-cache [EVALFLAG]
    std::unique_ptr<server_eval_cache> eval_cache;
    uint64_t n_eval_cache_hits   = 0;
    uint64_t n_eval_cache_tokens = 0;

    // dynamic loop-adapter pass scaling (Issue #182)
    common_loop_effort_map loop_effort_map;
    int32_t loop_passes_min     = 1;
    int32_t loop_passes_default = 1;
    int32_t loop_passes_max     = 1;

    int32_t resolve_task_loop_passes(const task_params & tp) const {
        return loop_effort_map.resolve(tp.loop_passes, tp.reasoning_effort,
                loop_passes_min, loop_passes_default, loop_passes_max);
    }

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;
    uint64_t skipped_spec_state_rounds = 0;

    int64_t t_last_load_progress_ms = 0;

    // stall detector (--slot-stall-timeout): the main loop records the progress of each busy slot around
    // update_slots(), a watchdog thread reports the slots that made no progress for the timeout. a decode that
    // does not return blocks the main loop, so it shows up as no progress on every busy slot
    struct slot_progress {
        int     id_task    = -1; // -1 = the slot is not watched
        int     state      = SLOT_STATE_IDLE;
        int32_t n_tokens   = 0;  // tokens in the slot (prompt + generated)
        int32_t n_gen      = 0;  // generated tokens
        int64_t t_last_ms  = 0;  // last time n_tokens or n_gen changed
        bool    reported   = false;
    };

    std::mutex                 stall_mutex;
    std::condition_variable    stall_cv;
    std::vector<slot_progress> stall_progress;
    int64_t                    stall_t_any_ms = 0; // last time any watched slot made progress
    std::thread                stall_thread;
    bool                       stall_stop = false;

    // main thread only
    void stall_watch_update() {
        if (params_base.slot_stall_timeout <= 0) {
            return;
        }

        const int64_t t_now = ggml_time_ms();

        std::lock_guard<std::mutex> lock(stall_mutex);
        stall_progress.resize(slots.size());
        for (size_t i = 0; i < slots.size(); i++) {
            const server_slot & slot = slots[i];
            slot_progress & p = stall_progress[i];

            // a child slot waits for the prompt of its parent, the parent slot is watched instead
            if (!slot.is_processing() || slot.state == SLOT_STATE_WAIT_OTHER) {
                p.id_task = -1;
                continue;
            }

            const int32_t n_tokens = slot.prompt.n_tokens();
            const int32_t n_gen    = slot.stats.n_gen;
            if (p.id_task != slot.task->id || p.n_tokens != n_tokens || p.n_gen != n_gen) {
                if (p.reported && p.id_task == slot.task->id) {
                    SLT_WRN(slot, "progress resumed after %.1f s without progress\n", (t_now - p.t_last_ms) / 1000.0);
                }
                p.id_task   = slot.task->id;
                p.n_tokens  = n_tokens;
                p.n_gen     = n_gen;
                p.t_last_ms = t_now;
                p.reported  = false;
                stall_t_any_ms = t_now;
            }
            p.state = slot.state;
        }
    }

    void stall_watch_start() {
        if (params_base.slot_stall_timeout <= 0) {
            return;
        }

        SRV_INF("slot stall detector enabled: timeout = %d s, cancel = %s\n",
                params_base.slot_stall_timeout, params_base.slot_stall_cancel ? "true" : "false");

        stall_thread = std::thread([this]() {
            stall_watch_loop();
        });
    }

    // watchdog thread
    void stall_watch_loop() {
        const int64_t timeout_ms = (int64_t) params_base.slot_stall_timeout * 1000;

        std::unique_lock<std::mutex> lock(stall_mutex);
        while (!stall_cv.wait_for(lock, std::chrono::seconds(1), [this]() { return stall_stop; })) {
            const int64_t t_now = ggml_time_ms();
            for (size_t i = 0; i < stall_progress.size(); i++) {
                slot_progress & p = stall_progress[i];
                // a slot is stalled only while no slot makes progress: a slot that waits for batch space while
                // another slot's prompt fills every batch is not stalled
                if (p.id_task < 0 || p.reported || t_now - p.t_last_ms < timeout_ms || t_now - stall_t_any_ms < timeout_ms) {
                    continue;
                }
                p.reported = true;

                SRV_WRN("slot %zu, task %d: no progress for %.1f s (state = %s, n_tokens = %d, n_gen = %d)\n",
                        i, p.id_task, (t_now - p.t_last_ms) / 1000.0, slot_state_name(p.state), p.n_tokens, p.n_gen);

                if (params_base.slot_stall_cancel) {
                    // release the client: the HTTP side receives the error and posts a cancel for the task,
                    // which frees the slot as soon as the main loop processes tasks again
                    send_error(p.id_task, string_format("slot stalled: no progress for %d seconds", params_base.slot_stall_timeout));
                }
            }
        }
    }

    void stall_watch_stop() {
        if (!stall_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(stall_mutex);
            stall_stop = true;
        }
        stall_cv.notify_all();
        stall_thread.join();
    }

    // everything that decides whether a serialized slot state can be restored into this server: the model
    // (and drafter) weights, the KV / recurrent-state layout of the trunk and the drafter, and the knobs that
    // change what the stored values mean. A disk entry with any other key is never restored.
    // portable [EVALFLAG]: the eval-cache key, which leaves out the build and the context / slot counts (a stored
    // sequence state does not depend on them), so one folder serves any --ctx-size and --parallel
    std::string prompt_cache_key(bool portable = false) const {
        std::string k;

        auto add = [&](const char * name, const std::string & v) {
            k += name;
            k += '=';
            k += v;
            k += ';';
        };
        auto add_type = [&](const char * name, ggml_type t) {
            add(name, t == GGML_TYPE_COUNT ? std::string("unset") : std::string(ggml_type_name(t)));
        };
        bool any_sj_active = false;
        auto add_kv = [&](const char * pfx, const common_params & p) {
            const std::string s(pfx);
            const bool sj_on = p.sj_kvarn_bits_k > 0 || p.sj_kvarn_bits_v > 0;
            any_sj_active = any_sj_active || sj_on;
            add_type((s + "ctk").c_str(), p.cache_type_k);
            add_type((s + "ctv").c_str(), p.cache_type_v);
            add_type((s + "cts").c_str(), p.cache_type_s);
            // When SJ-KVaRN is disabled, emit the legacy inactive defaults (preserving 0 on inactive drafts) so ordinary non-SJ caches keep identical keys
            const uint32_t  eff_tail_max = sj_on ? p.sj_kvarn_tail_max     : (p.sj_kvarn_tail_max == 0 ? 0u : 8192u);
            const ggml_type eff_staging  = sj_on ? p.sj_kvarn_staging_type : GGML_TYPE_TQ6_0;
            const ggml_type eff_sink     = sj_on ? p.sj_kvarn_sink_type    : GGML_TYPE_F16;
            add((s + "sjkvarn").c_str(), string_format("%u/%u,tail=%u,sink=%u,tailmax=%u,edge=%u:%u/%u,flush=%u",
                    p.sj_kvarn_bits_k, p.sj_kvarn_bits_v, p.sj_kvarn_tail, p.sj_kvarn_sink, eff_tail_max,
                    p.sj_kvarn_edge_layers, p.sj_kvarn_edge_bits_k, p.sj_kvarn_edge_bits_v, p.sj_kvarn_flush_chunk));
            add_type((s + "sjstage").c_str(), eff_staging);
            add_type((s + "sjsink").c_str(),  eff_sink);
            add_type((s + "sjbody").c_str(),  p.sj_kvarn_body_type);
        };

        if (portable) {
            add("fmt", string_format("llamampere-eval-cache-v%d", EVAL_CACHE_FORMAT_VERSION));
            add("state", string_format("%08x-%d-layout1", LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION));
        } else {
            add("fmt", "llamampere-prompt-cache");
            add("build", string_format("%d-%s", llama_build_number(), llama_commit()));
        }

        auto model_identity = [](const std::string & path, const llama_model * model) {
            char count[16] = {0};
            const int n = llama_model_meta_val_str(model, "split.count", count, sizeof(count));
            return server_prompt_cache_file_identity(path, n < 0 ? 1 : std::max(1, std::stoi(count)));
        };
        {
            char desc[256] = {0};
            llama_model_desc(model_tgt, desc, sizeof(desc));
            add("model", model_identity(params_base.model.path, model_tgt));
            add("model_desc", string_format("%s,n_params=%" PRIu64 ",size=%" PRIu64, desc,
                    llama_model_n_params(model_tgt), llama_model_size(model_tgt)));
        }
        if (model_dft) {
            add("draft_model", model_identity(params_base.speculative.draft.mparams.path, model_dft));
        }
        for (const auto & la : params_base.lora_adapters) {
            add("lora", server_prompt_cache_file_identity(la.path) + string_format("@%g", la.scale));
        }
        for (const auto & cv : params_base.control_vectors) {
            add("cvec", server_prompt_cache_file_identity(cv.fname) + string_format("@%g", cv.strength));
        }
        if (!params_base.control_vectors.empty() && params_base.control_vector_mode != LLAMA_CVEC_MODE_ADD) {
            add("cvec_mode", std::to_string((int) params_base.control_vector_mode));
        }
        if (!params_base.decensor_spec.empty() && params_base.control_vectors.empty()) {
            add("decensor", params_base.decensor_spec + string_format("@%g", params_base.decensor_strength));
        }

        add_kv("", params_base);
        add("kv_stream_arena", std::to_string(params_base.kv_stream_arena_mib));
        add("fa", std::to_string((int) params_base.flash_attn_type));
        if (!portable) {
            add("n_ctx", std::to_string(llama_n_ctx(ctx_tgt)));
            add("n_seq", std::to_string(llama_n_seq_max(ctx_tgt)));
        }
        if (!portable) {
            // a single sequence's state loads into any stream layout (llama_kv_cache::state_read_sinfo)
            add("kv_unified", std::to_string(params_base.kv_unified));
        }
        add("swa_full", std::to_string(params_base.swa_full));
        add("n_rs_seq", std::to_string(params_base.speculative.need_n_rs_seq()));
        {
            // the replay setting in effect: tensor split runs snapshot rollback (llama_context), a different state layout
            const char * env_rp = getenv("LLAMA_GDN_REPLAY");
            const bool env_forces = env_rp != nullptr && std::string(env_rp) != "0";
            const char * env_sm = getenv("LLAMA_SM_TENSOR_GDN_REPLAY");
            const bool sm_veto = params_base.split_mode == LLAMA_SPLIT_MODE_TENSOR && !(env_sm && env_sm[0] == '1');
            add("gdn_replay", std::to_string((params_base.gdn_replay || env_forces) && !sm_veto));
        }
        add("rope", string_format("%g,%g,%g,%g,%g,%g,%d,%d", params_base.rope_freq_base, params_base.rope_freq_scale,
                params_base.yarn_ext_factor, params_base.yarn_attn_factor, params_base.yarn_beta_fast, params_base.yarn_beta_slow,
                params_base.yarn_orig_ctx, (int) params_base.rope_scaling_type));

        if (ctx_dft) {
            // the drafter's KV types as actually resolved (inherited from the trunk unless set)
            const common_params p_dft = common_base_params_to_speculative(params_base);
            add_kv("dft_", p_dft);
            if (!portable) {
                add("dft_n_ctx", std::to_string(llama_n_ctx(ctx_dft)));
                add("dft_n_seq", std::to_string(llama_n_seq_max(ctx_dft)));
            }
            add("dft_window", string_format("%d,%d", params_base.speculative.draft.attn_window, params_base.speculative.draft.attn_sink));
            if (params_base.speculative.draft.attn_window_max != 0) {
                // fork (WIN0LOAN): a drafter state saved with a movable window holds more cells than a fixed ring's
                add("dft_window_max", std::to_string(params_base.speculative.draft.attn_window_max));
            }
            if (params_base.speculative.draft.dspark_window > 0) {
                // fork (DSPARKWIN): a ringed DSpark drafter state is not interchangeable with a full-context one
                add("dft_dspark_window", string_format("%d,%d", params_base.speculative.draft.dspark_window,
                        params_base.speculative.draft.dspark_window_sink >= 0 ? params_base.speculative.draft.dspark_window_sink : 128));
            }
            add("dft_sj", std::to_string(params_base.speculative.draft.sj_kvarn));
            add("dft_depth", string_format("%d,%d", params_base.speculative.draft.n_max, params_base.speculative.draft.n_min_adaptive));
            std::string types;
            for (auto t : params_base.speculative.types) {
                types += std::to_string((int) t) + ",";
            }
            add("spec_types", types);
        } else {
            add("dft", "none");
        }

        k += server_prompt_cache_routing_key(params_base.moe_cache);

        // environment knobs that change the stored values or their layout
        static const char * env_names[] = {
            "TURBO_INNERQ", "TURBO_INNERQ_STRENGTH", "TURBO_LAYER_ADAPTIVE", "TURBO_AUTO_ASYMMETRIC",
            "LLAMA_ATTN_ROT_K_OVERRIDE", "LLAMA_ATTN_ROT_V_OVERRIDE", "LLAMA_ATTN_ROT_K_NROT", "LLAMA_ATTN_ROT_DISABLE", "LLAMA_ATTN_ROT_DEFAULT",
            "GGML_TQ_NATIVE", "GGML_TQ_ROTCACHE", "LLAMA_GDN_REPLAY", "LLAMA_RS_RING", "LLAMA_RS_RING_ROWS",
            "LLAMA_MTP_UPDATE_KV_ONLY", "LLAMA_DRAFT_VOCAB_COMPACT", "LLAMA_DRAFT_VOCAB_COMPACT_TYPE",
            "LLAMA_SPEC_CHAIN", "LLAMA_SPEC_CHAIN_SUB", "LLAMA_SPEC_ADAPTIVE_CARRY", "LLAMA_SPEC_PQ", "LLAMA_SPEC_CHAIN_SAMPLED",
            "LLAMA_MTP_CHAIN_MERGE", // [V08-M] merged catch-up + first chain row: the draft KV can differ by rounding
            "GGML_SJKVARN_TRELLIS_WORDS", "GGML_SJKVARN_TRELLIS_CB", "GGML_SJKVARN_TRELLIS_CB2",
            "GGML_SJKVARN_TRELLIS_CB3", "GGML_SJKVARN_TRELLIS_CB4",
            // SJ-KVaRN record encoding: trellis payload axis, fused write rotation, refit and scalar range clip
            "GGML_SJKVARN_TRELLIS_TOKENS", "GGML_SJKVARN_FUSED_ROT", "GGML_SJKVARN_TRELLIS_REFIT", "GGML_SJKVARN_SCALAR_CLIP",
        };
        for (const char * name : env_names) {
            if (const char * v = getenv(name)) {
                add(name, v);
            }
        }
        // NANO-CLIMB unit A: single-token Q8_0 x q8_1 mat-vec changes activation rounding;
        // simultaneous LLAMA_NANO_Q8MV + GGML_CUDA_Q8P is rejected by ggml_nano_q8mv_eval_env.
        // Emit normalized active state, physical ubatch width, independent competing arithmetic
        // routes, and backend/device routing only when active so the off (or Q8P-blocked) state
        // preserves existing prompt-cache keys byte-for-byte.
        k += server_prompt_cache_nano_q8mv_key(
                params_base,
                ctx_tgt ? (int32_t) llama_n_ubatch(ctx_tgt) : params_base.n_ubatch,
                ctx_tgt ? (int32_t) llama_n_batch(ctx_tgt)  : params_base.n_batch,
                ctx_dft ? (int32_t) llama_n_ubatch(ctx_dft) : 0,
                model_tgt,
                model_dft);
        // Effective SJ-KVaRN sealer iterations: emit only when SJ-KVaRN is active and != legacy 16
        if (any_sj_active) {
            int seal_iters = 4;
            if (const char * e = getenv("LLAMA_SJ_KVARN_SEAL_ITERS"); e && e[0] != '\0') {
                char * end = nullptr;
                const long v = strtol(e, &end, 10);
                if (end != e && *end == '\0' && v >= 1 && v <= 64) {
                    seal_iters = (int) v;
                }
            }
            if (seal_iters != 16) {
                add("sj_kvarn_seal_iters", std::to_string(seal_iters));
            }
        }
        if (llama_model_nano_hc_tail_enabled(model_tgt) || llama_model_nano_hc_tail_enabled(model_dft)) {
            add("LLAMA_NANO_FUSE_TAIL", "1");
            if (const char * rv = getenv("GGML_CUDA_RMS_NORM_VEC"); rv != nullptr && atoi(rv) != 0) {
                add("GGML_CUDA_RMS_NORM_VEC", "1");
            }
        }
        if (getenv("TURBO_INNERQ")) {
            // InnerQ calibrates a per-process scale: states written by another process are not comparable
            add("innerq_process", std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        }

        return k;
    }

    // save the idle slots' prompts into the cache and write the whole RAM tier to disk, so that a
    // restarted (or woken) server finds them
    void prompt_cache_flush() {
        if (!prompt_cache || !prompt_cache->disk_enabled() || ctx_tgt == nullptr) {
            return;
        }

        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                slot.prompt_save(*prompt_cache);
            }
        }
        if (park_pool) {
            park_pool->demote_all(prompt_cache.get()); // [PARK] parked conversations reach the disk tier too
        }

        prompt_cache->flush_to_disk();
    }

    void destroy() {
        keep_warm_stop();
        keep_warm_pending = false;

        warm_parked.clear();
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        // fork (VISROT): the GPU copy reads the text model; free it (and unhook the ladder) before the model goes
        if (ctx_tgt && mmproj_rotate_on) {
            llama_set_vram_reclaim(ctx_tgt, nullptr, nullptr);
        }
        if (mctx_gpu) {
            mtmd_free(mctx_gpu);
            mctx_gpu = nullptr;
        }
        mmproj_rotate_on = false;
        mmproj_dynamic_on               = false;
        mmproj_dynamic_dev              = nullptr;
        mmproj_dynamic_weights_bytes    = 0;
        mmproj_dynamic_compute_bytes    = 0;
        mmproj_dynamic_max_tensor_bytes = 0;
        mmproj_dynamic_saved_bytes      = 0;
        mmproj_dynamic_flash_attn       = LLAMA_FLASH_ATTN_TYPE_AUTO;

        park_pool.reset(); // [PARK] parked states belong to these contexts

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            keep_warm_stop();
            keep_warm_pending = false;
            prompt_cache_flush();
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // rounds whose draft may be wider than the recurrent snapshots: copy mode (the lookup tail) and, with
    // LLAMA_RTB_GDNSNAP, copy-first spans. They share the keep-base plane and the in-place tail rollback.
    bool spec_copy_wide() const {
        return params_base.speculative.copy_tail > 0 || params_base.speculative.copy_snap;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        // Apply card preset and per-arch env defaults before copy-first / snapshot resolution
        // (common_card_preset_apply_env is idempotent; common_arch_defaults_apply runs once).
        if (!params.card_preset.empty()) {
            try {
                common_card_preset_apply_env(params);
            } catch (const std::exception & e) {
                SRV_ERR("failed to apply card preset env: %s\n", e.what());
                return false;
            }
        }
        common_arch_defaults_apply(params);
        common_arch_defaults_sync_spec(params);

        common_speculative_resolve_copy(params, /*log=*/true);
        const char * cow = std::getenv("LLAMA_Q4_KV_COW");
        if (cow && std::atoi(cow) != 0 && std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                [](common_speculative_type type) { return type != COMMON_SPECULATIVE_TYPE_NONE; })) {
            SRV_ERR("%s: experimental Qwen4 KV sharing requires --spec-type none\n", __func__);
            return false;
        }
        const bool spec_mtp_init = std::find(params.speculative.types.begin(),
                                             params.speculative.types.end(),
                                             COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                                   std::find(params.speculative.types.begin(),
                                             params.speculative.types.end(),
                                             COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
        // UZU-1T (LLAMA_SPEC_TREE=P): P extra verify paths per round from the drafter's per-depth candidates. v1: one
        // slot with a block drafter (-md, the Inkling DSpark markov head; other drafters keep the chain every round),
        // text only, no tensor split, no synthetic acceptance. Copy mode and copy-first are off with it.
        spec_tree_n = 0;
        spec_tree1seq = false;
        params.n_seq_tree = 0;
        if (common_spec_tree_paths() > 0) {
            const char * why = nullptr;
            if (params.n_parallel != 1 && !common_tree1seq_on()) { // TREE1SEQ needs no extra sequences
                why = "needs --parallel 1";
            } else if (!params.speculative.has_dft() || spec_mtp_init) {
                why = "needs a block drafter (-md DSpark), not MTP";
            } else if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
                why = "not with -sm tensor";
            } else if (!params.mmproj.path.empty()) {
                why = "not with a multimodal projector";
            } else if (params.speculative.has_synth()) {
                why = "not with synthetic acceptance";
            }
            if (why) {
                SRV_WRN("tree verify (LLAMA_SPEC_TREE=%d) refused: %s; drafts stay chains\n", common_spec_tree_paths(), why);
            } else {
                spec_tree_n = common_spec_tree_paths();
                params.n_seq_tree = spec_tree_n;
                if (common_tree1seq_on()) {
                    // TREE1SEQ: the paths become columns of each slot's own sequence (the memory check follows the
                    // context creation)
                    spec_tree1seq = true;
                    params.n_seq_tree = 0;
                    SRV_INF("[TREE1SEQ] requested: tree verify in one sequence, max %d columns per round\n", common_tree1seq_cols());
                }
                params.speculative.copy_tail    = 0;
                params.speculative.copy_first   = 0;
                params.speculative.hybrid_ngram = 0;
                SRV_INF("tree verify: on, %d extra paths per round, max %d children per node (copy mode, copy-first and hybrid-ngram off)\n",
                        spec_tree_n, common_spec_tree_branch());
            }
        }
        // TREELITE-b (LLAMA_SPEC_TREE_LIGHT=1, ignored with LLAMA_SPEC_TREE): the chain plus one leaf in the same
        // sequence. The same configuration limits as the tree verify; no sequence is reserved.
        spec_leaf_on = false;
        if (common_spec_tree_light()) {
            const char * why = nullptr;
            if (params.n_parallel != 1) {
                why = "needs --parallel 1";
            } else if (!params.speculative.has_dft() || spec_mtp_init) {
                why = "needs a block drafter (-md DSpark), not MTP";
            } else if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
                why = "not with -sm tensor";
            } else if (!params.mmproj.path.empty()) {
                why = "not with a multimodal projector";
            } else if (params.speculative.has_synth()) {
                why = "not with synthetic acceptance";
            }
            if (why) {
                SRV_WRN("light tree verify (LLAMA_SPEC_TREE_LIGHT=1) refused: %s; drafts stay chains\n", why);
            } else {
                spec_leaf_on = true;
                params.speculative.copy_tail    = 0;
                params.speculative.copy_first   = 0;
                params.speculative.hybrid_ngram = 0;
                if (common_spec_tree_light_check() == 3) {
                    SRV_INF("%s", "light tree verify: on, noise-floor check mode (chain row re-decoded across ubatch widths; copy mode, copy-first and hybrid-ngram off)\n");
                } else {
                    SRV_INF("light tree verify: on, one leaf per round, at most %d verify rows, min gain %.3f (copy mode, copy-first and hybrid-ngram off)\n",
                            common_spec_tree_light_rows(), common_spec_tree_light_min());
                }
            }
        }
        // Q4S-TREE (LLAMA_Q4S_TREE=1) / NANO-HYBRID-TREE (LLAMA_NANO_HYBRID_TREE=1), default off
        spec_q4s_tree = false;
        if (common_q4s_tree_on() || common_nano_hybrid_tree_on()) {
            const char * why = nullptr;
            if (spec_tree_n > 0 || spec_leaf_on) {
                why = "conflicts with LLAMA_SPEC_TREE / LLAMA_SPEC_TREE_LIGHT";
            } else if (!spec_mtp_init) {
                why = "needs MTP drafter (--spec-type draft-mtp / draft-mtp-adaptive)";
            } else if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
                why = "not with -sm tensor";
            } else if (!params.mmproj.path.empty()) {
                why = "not with a multimodal projector";
            } else if (params.speculative.has_synth()) {
                why = "not with synthetic acceptance";
            }
            if (why) {
                SRV_WRN("[%s] refused: %s; drafts stay chains\n",
                        common_nano_hybrid_tree_on() ? "NANO-HT" : "Q4S-TREE", why);
            } else {
                spec_q4s_tree = true;
                if (common_nano_hybrid_tree_on()) {
                    SRV_INF("[NANO-HT] confidence-gated hybrid tree enabled (LLAMA_NANO_HT_LO=%.2f, LLAMA_NANO_HT_HI=%.2f)\n",
                            common_nano_hybrid_tree_lo(), common_nano_hybrid_tree_hi());
                }
            }
        }

        {
            // LLAMA_RTB_COPYCTL_WSTABLE (COPYFIX item 3, default off): with copy-first on, verify widths 9..64 (the
            // copy rounds; drafter rounds are <= 8 rows) run as width-stable slices, so a copy verify gives the same
            // logits as a drafter-width one. 1 = the full mask of the model's family (WST256): Inkling (inkling2,
            // inkling2_loop) 511 = bits 1..256 (256 = grouped products + their graph order, 128 = graph form, 64 = AI+
            // dense); every other architecture 127 = bits 1..64 (24dense W-WSTABLE-AI PASS, mask 127). Any other number
            // = the GGML_CUDA_WSTABLE mask as given. A set GGML_CUDA_WSTABLE wins. The architecture is read from the
            // GGUF header (no model load yet); unreadable = 127. The mask is read at the first CUDA op, after this point.
            const char * ws = std::getenv("LLAMA_RTB_COPYCTL_WSTABLE");
            if (params.speculative.copy_first > 0 && ws != nullptr && ws[0] != '\0' && std::strcmp(ws, "0") != 0) {
                const char * cur = std::getenv("GGML_CUDA_WSTABLE");
                char * end = nullptr;
                std::string ws_arch;
                if (std::strcmp(ws, "1") == 0 && !params.model.path.empty()) {
                    gguf_context_ptr g(llama_model_load_metadata(params.model.path.c_str()));
                    const int64_t id = g ? gguf_find_key(g.get(), "general.architecture") : -1;
                    if (id >= 0 && gguf_get_kv_type(g.get(), id) == GGUF_TYPE_STRING) {
                        ws_arch = gguf_get_val_str(g.get(), id);
                    }
                }
                const bool ws_ink = ws_arch == "inkling2" || ws_arch == "inkling2_loop";
                const unsigned long m = std::strcmp(ws, "1") == 0 ? (ws_ink ? 511ul : 127ul) : std::strtoul(ws, &end, 0);
                if (std::strcmp(ws, "1") == 0) {
                    SRV_INF("copy-first: LLAMA_RTB_COPYCTL_WSTABLE=1 -> mask %lu (architecture '%s')\n", m, ws_arch.c_str());
                }
                if (std::strcmp(ws, "1") != 0 && (end == ws || *end != '\0' || m == 0)) {
                    SRV_WRN("copy-first: LLAMA_RTB_COPYCTL_WSTABLE=%s is not 1 or a nonzero mask; width-stable verify stays off\n", ws);
                } else if (cur == nullptr || cur[0] == '\0') {
                    const std::string mask = std::to_string(m);
                    common_set_env("GGML_CUDA_WSTABLE", mask);
                    SRV_INF("copy-first: width-stable verify on (GGML_CUDA_WSTABLE=%s, verify widths 9..64; all batches of 9..64 rows, "
                            "prompt tails included)\n", mask.c_str());
                    if (params.speculative.copy_first > 63) {
                        SRV_WRN("copy-first: max span %d verifies %d rows, over the 64 rows width-stable verify covers; "
                                "spans over 63 are not width-stable\n", params.speculative.copy_first, params.speculative.copy_first + 1);
                    }
                } else {
                    SRV_INF("copy-first: GGML_CUDA_WSTABLE=%s already set, LLAMA_RTB_COPYCTL_WSTABLE ignored\n", cur);
                }
            }
        }
#if !defined(_WIN32)
        // copy mode: a wide verify batch keeps its pre-round recurrent plane, so a block miss needs no checkpoint
        // (LLAMA_RS_KEEP_BASE=0 in the environment keeps the per-round checkpoint)
        // Set only when every wide round of this server can take the keep-base branch (one slot, in-place rollback
        // on): the memory must not keep a base plane while the server also saves checkpoints.
        if (params.speculative.copy_tail > 0 && server_copy_inplace() && params.n_parallel == 1) {
            setenv("LLAMA_RS_KEEP_BASE", "1", 0);
        }
#endif
        // snapshot-form copy-first: the pre-span snapshot is that same kept plane (an explicit LLAMA_RS_KEEP_BASE wins)
        if (params.speculative.copy_snap && server_copy_inplace() && std::getenv("LLAMA_RS_KEEP_BASE") == nullptr) {
            common_set_env("LLAMA_RS_KEEP_BASE", "1");
        }
        const bool is_resume = sleeping;
        if (!is_resume) {
            params_load = params;
        }

        params_base = params_load;
        spec_hybrid_ngram_max     = common_speculative_hybrid_ngram_max(&params_base.speculative);
        spec_hybrid_ngram_rs_wide = common_spec_hybrid_ngram_params::rs_wide_enabled();
        server_split_overlap_plan(params_base);
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;
        if (params_base.n_seq_tree > 0) {
            // UZU-1T: every extra path has the chain's output rows
            params_base.n_outputs_max = std::min<int32_t>(common_context_n_batch(params_base),
                    output_limits.per_seq * (1 + params_base.n_seq_tree));
        }
        if (spec_tree1seq) {
            // TREE1SEQ: every tree column is an output row of its slot
            params_base.n_outputs_max_per_seq = std::max<int32_t>(output_limits.per_seq, common_tree1seq_cols());
            params_base.n_outputs_max = std::min<int32_t>(common_context_n_batch(params_base),
                    std::max<int32_t>(output_limits.total, params_base.n_outputs_max_per_seq * params_base.n_parallel));
        }
        if (spec_leaf_on) {
            // TREELITE-b: reserve output rows for replay check + anchor + draft + leaf up front
            const int32_t light_out = std::min<int32_t>(common_context_n_batch(params_base),
                    std::max<int32_t>(output_limits.per_seq, common_spec_tree_light_rows()));
            params_base.n_outputs_max         = std::max<int32_t>(params_base.n_outputs_max, light_out);
            params_base.n_outputs_max_per_seq = std::max<int32_t>(params_base.n_outputs_max_per_seq, light_out);
        }
        if (spec_q4s_tree) {
            // Q4S-TREE: reserve output rows for anchor + chain + leaves (up to 3)
            const int32_t q4s_out = std::min<int32_t>(common_context_n_batch(params_base),
                    std::min<int32_t>(64, output_limits.per_seq + common_q4s_tree_leaves()));
            params_base.n_outputs_max_per_seq = std::max<int32_t>(params_base.n_outputs_max_per_seq, q4s_out);
            params_base.n_outputs_max = std::min<int32_t>(common_context_n_batch(params_base),
                    std::max<int32_t>(params_base.n_outputs_max, params_base.n_outputs_max_per_seq * params_base.n_parallel));
        }

        const bool has_mmproj = !params_base.mmproj.path.empty();
        if (params_base.speculative.has_dft()) {
            // a draft file (-md) is only used by the draft-model speculative types; with none of them
            // (e.g. --spec-type none, or n-gram types only) it would be loaded and never used. An MTP head file
            // also cannot run as a standalone draft model: it borrows the target's embeddings and output head,
            // so building its graph without them crashed at startup. Skip the unused file; refuse an MTP head
            // under a type that would run it standalone.
            bool uses_draft_model = false;
            for (const auto type : params_base.speculative.types) {
                switch (type) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
                    case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
                    case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
                    case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        uses_draft_model = true;
                        break;
                    default:
                        break;
                }
            }
            const std::string & dft_path = params_base.speculative.draft.mparams.path;
            if (!uses_draft_model) {
                SRV_WRN("draft model '%s' is not loaded: the speculative type (--spec-type) uses no draft model\n",
                        dft_path.c_str());
                params_base.speculative.draft.mparams = {};
            } else if (!spec_mtp_init && !dft_path.empty()) {
                const auto types_gguf = common_speculative_types_from_gguf(dft_path);
                if (std::find(types_gguf.begin(), types_gguf.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types_gguf.end()) {
                    SRV_ERR("draft model '%s' is an MTP head; it runs only with --spec-type draft-mtp or "
                            "draft-mtp-adaptive\n", dft_path.c_str());
                    return false;
                }
            }
        }
        const bool has_spec_init = params_base.speculative.has_dft() || spec_mtp_init;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec_init) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.host_weights     = params_base.mmproj_host_weights;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // fork (VISDYN): decide --mmproj-dynamic before fit/auto-cache accounting so idle vision holds 0 MiB VRAM
        mmproj_dynamic_on               = false;
        mmproj_dynamic_dev              = nullptr;
        mmproj_dynamic_weights_bytes    = 0;
        mmproj_dynamic_compute_bytes    = 0;
        mmproj_dynamic_max_tensor_bytes = 0;
        mmproj_dynamic_saved_bytes      = 0;
        mmproj_dynamic_flash_attn       = params_base.flash_attn_type;
        if (has_mmproj) {
            bool want = params_base.mmproj_dynamic;
            // common/arg.cpp binds LLAMA_VISION_DYNAMIC for normal enablement (preserving --no-mmproj-dynamic precedence);
            // LLAMA_VISION_DYNAMIC=0 additionally acts as an unconditional kill switch.
            const char * dyn_env = getenv("LLAMA_VISION_DYNAMIC");
            if (dyn_env && dyn_env[0] == '0') {
                if (want) {
                    SRV_INF("%s", "[VISDYN] LLAMA_VISION_DYNAMIC=0: --mmproj-dynamic is off\n");
                }
                want = false;
            }
            if (want && (!params_base.mmproj_use_gpu || params_base.mmproj_host_weights || params_base.n_gpu_layers == 0)) {
                SRV_INF("%s", "[VISDYN] --mmproj-dynamic needs the projector and model on the GPU "
                        "(not with --no-mmproj-offload / --mmproj-host-weights / -ngl 0), disabled\n");
                want = false;
            }
            if (want) {
                const mtmd_caps caps = mtmd_get_cap_from_file(mmproj_path.c_str());
                if (!caps.inp_vision || caps.inp_audio || caps.gen_audio) {
                    SRV_INF("%s", "[VISDYN] --mmproj-dynamic is for vision-only projectors (this projector has audio "
                            "input/output or no vision), disabled\n");
                    want = false;
                }
            }
            mmproj_dynamic_on = want;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mtmd_context_params mparams_probe = mparams;
            if (mmproj_dynamic_on) {
                mparams_probe.warmup = true; // resolve GPU flash-attn + estimate aligned weights and workspace
            }
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams_probe, /* allocation_free */ mmproj_dynamic_on);
            mmproj_usage_t_us = ggml_time_us() - t_start;
            if (mmproj_dynamic_on) {
                mmproj_dynamic_max_tensor_bytes = mmproj_usage.max_weight_tensor_bytes;
                for (const auto & [dev, size] : mmproj_usage.backend_mem_usage) {
                    if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        if (mmproj_dynamic_dev == nullptr) {
                            mmproj_dynamic_dev = dev;
                        }
                        mmproj_dynamic_saved_bytes += size;
                    }
                }
                for (const auto & [dev, size] : mmproj_usage.backend_mem_weights) {
                    if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        mmproj_dynamic_weights_bytes += size;
                    }
                }
                for (const auto & [dev, size] : mmproj_usage.backend_mem_compute) {
                    if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        mmproj_dynamic_compute_bytes += size;
                    }
                }
                mmproj_dynamic_flash_attn = mmproj_usage.flash_attn_enabled
                    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                    : LLAMA_FLASH_ATTN_TYPE_DISABLED;
                if (mmproj_dynamic_dev == nullptr || mmproj_dynamic_saved_bytes == 0) {
                    SRV_WRN("%s", "[VISDYN] --mmproj-dynamic found no GPU device memory usage for projector, disabling\n");
                    mmproj_dynamic_on = false;
                    mmproj_dynamic_dev = nullptr;
                    mmproj_dynamic_saved_bytes = 0;
                    mmproj_dynamic_weights_bytes = 0;
                    mmproj_dynamic_compute_bytes = 0;
                    mmproj_dynamic_max_tensor_bytes = 0;
                    // Repeat resident memory accounting against the original mparams.
                    t_start = ggml_time_us();
                    mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams, /* allocation_free */ false);
                    mmproj_usage_t_us = ggml_time_us() - t_start;
                }
            }
        }

        // fork (INKVIS): an auto-sized MoE expert cache (small-card presets) takes the free VRAM left after the target
        // context, and the mmproj loads after it: keep the mmproj's device memory (weights + warmup compute) out of it
        // (skipped under --mmproj-dynamic, where idle vision holds 0 MiB VRAM)
        if (has_mmproj && mmproj_dynamic_on) {
            common_set_env("LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB", "0");
            SRV_INF("[VISDYN] fit accounting: 0 MiB reserved for idle vision projector (saving %.1f MiB VRAM for context/KV/experts)\n",
                    mmproj_dynamic_saved_bytes / 1048576.0);
        } else if (has_mmproj && mparams.use_gpu && params_base.moe_cache_size == 0) {
            size_t mm_dev = 0;
            for (const auto & [dev, size] : mmproj_usage.backend_mem_usage) {
                if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    mm_dev += size;
                }
            }
            if (mm_dev > 0) {
                common_set_env("LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB", std::to_string((mm_dev >> 20) + 1));
            }
        }

        // optionally fit mmproj memory usage (skipped under --mmproj-dynamic: 0 MiB idle vision VRAM;
        // params_base is always copied fresh from pristine params_load on both initial load and every resume,
        // so resident mmproj accounting applies consistently on every resident load/resume)
        if (has_mmproj && params_base.fit_params && !mmproj_dynamic_on) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                const std::vector<ggml_backend_dev_t> target_fit_devices = server_target_fit_devices(params_base);
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < target_fit_devices.size(); i++) {
                        if (target_fit_devices[i] == dev) {
                            GGML_ASSERT(i < params_base.fit_params_target.size());
                            SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                            params_base.fit_params_target[i] += size;
                            params_base.fit_params_mmproj[i] += size;
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        if (params_base.endpoint_experts) {
            params_base.cb_eval           = expert_stats_cb;
            params_base.cb_eval_user_data = nullptr;
            SRV_INF("%s", "expert routing statistics enabled (GET /experts); MoE graphs will sync at every router\n");
        }

        if (params_base.speculative.draft.devices.empty()) {
            const server_shared_draft_device_config pre_draft_devices = server_prepare_shared_draft_devices(params_base);
            if (pre_draft_devices.prepared && pre_draft_devices.n_weight_devices > 0) {
                params_base.speculative.draft.devices.assign(
                    pre_draft_devices.devices.begin(),
                    pre_draft_devices.devices.begin() + pre_draft_devices.n_weight_devices);
                params_base.speculative.draft.devices.push_back(nullptr);
            }
        }

        const bool had_auto_dflash2 = params_base.speculative.auto_qwen4_dflash2;
        try {
            llama_init = common_init_from_params(params_base);
        } catch (const std::exception & e) {
            // e.g. a hard fit error: report it as a load failure instead of aborting on an uncaught exception
            SRV_ERR("failed to load model, '%s': %s\n", params_base.model.path.c_str(), e.what());
            return false;
        }
        if (had_auto_dflash2 && !params_base.speculative.auto_qwen4_dflash2 && !is_resume) {
            params_load.speculative           = params_base.speculative;
            params_load.n_outputs_max         = params_base.n_outputs_max;
            params_load.n_outputs_max_per_seq = params_base.n_outputs_max_per_seq;
        }
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end() ||
                              std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params_base.speculative.types.end();
        const bool has_draft = params_base.speculative.has_dft();
        const bool has_spec  = has_draft || spec_mtp;
        const server_shared_draft_device_config shared_draft_devices = server_prepare_shared_draft_devices(params_base);

        auto make_params_dft = [&]() {
            common_params params_dft = common_base_params_to_speculative(params_base);
            if (shared_draft_devices.prepared) {
                params_dft.devices = shared_draft_devices.devices;
                params_dft.main_gpu = 0;
                params_dft.split_mode = LLAMA_SPLIT_MODE_LAYER;
                std::fill(std::begin(params_dft.tensor_split), std::end(params_dft.tensor_split), 0.0f);
                std::copy(shared_draft_devices.tensor_split.begin(), shared_draft_devices.tensor_split.end(),
                          std::begin(params_dft.tensor_split));
                if (shared_draft_devices.n_weight_devices == 0) {
                    params_dft.n_gpu_layers = 0;
                }
            }
            return params_dft;
        };

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }
        server_split_overlap_attach(params_base);

        vocab = llama_model_get_vocab(model_tgt);
        grammar_draft_vocab.reset();

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        if (params_base.endpoint_experts) {
            char arch[128] = {0};
            if (llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) > 0) {
                char val[64] = {0};
                std::lock_guard<std::mutex> lock(g_expert_stats.mutex);
                if (llama_model_meta_val_str(model_tgt, (std::string(arch) + ".expert_count").c_str(), val, sizeof(val)) > 0) {
                    g_expert_stats.n_expert_model = atoi(val);
                    g_expert_stats.ensure_expert(atoi(val) - 1);
                }
                if (llama_model_meta_val_str(model_tgt, (std::string(arch) + ".expert_used_count").c_str(), val, sizeof(val)) > 0) {
                    g_expert_stats.n_expert_used = atoi(val);
                }
            }
        }

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = make_params_dft();

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                bool draft_ok = false;
                try {
                    spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                    if (spec_init) {
                        model_dft = spec_init->model();
                        ctx_dft   = spec_init->context();
                        draft_ok  = (!has_draft || model_dft != nullptr) && ctx_dft != nullptr;
                    }
                } catch (const std::exception & e) {
                    SRV_WRN("speculative draft init failed (%s)\n", e.what());
                    draft_ok = false;
                }

                if (!draft_ok && params_base.speculative.auto_qwen4_dflash2) {
                    SRV_WRN("%s", "speculative: Qwen4 DFlash 2 companion failed to load after target load; falling back cleanly to built-in MTP\n");
                    spec_init.reset();
                    model_dft = nullptr;
                    ctx_dft   = nullptr;
                    common_speculative_fallback_qwen4_mtp(params_base);
                    if (!is_resume) {
                        params_load.speculative           = params_base.speculative;
                        params_load.n_outputs_max         = params_base.n_outputs_max;
                        params_load.n_outputs_max_per_seq = params_base.n_outputs_max_per_seq;
                    }
                    const bool fb_mtp = std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end() ||
                            std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                            COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params_base.speculative.types.end();
                    const bool fb_draft = params_base.speculative.has_dft();
                    if (fb_draft || fb_mtp) {
                        common_params params_fb = common_base_params_to_speculative(params_base);
                        params_fb.load_progress_callback           = load_progress_callback;
                        params_fb.load_progress_callback_user_data = &load_progress_spec;
                        spec_init = common_speculative_init_from_params(params_fb, model_tgt, ctx_tgt);
                        model_dft = spec_init ? spec_init->model() : nullptr;
                        ctx_dft   = spec_init ? spec_init->context() : nullptr;
                        if ((fb_draft && model_dft == nullptr) || ctx_dft == nullptr) {
                            SRV_ERR("%s", "failed to create fallback MTP context\n");
                            return false;
                        }
                        params_base.speculative.draft.ctx_tgt = ctx_tgt;
                        params_base.speculative.draft.ctx_dft = ctx_dft;
                        params_base.speculative.draft.sj_kvarn = params_fb.speculative.draft.sj_kvarn;
                    } else {
                        params_base.speculative.draft.ctx_tgt = nullptr;
                        params_base.speculative.draft.ctx_dft = nullptr;
                    }
                } else {
                    if (has_draft && model_dft == nullptr) {
                        SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                        return false;
                    }

                    if (ctx_dft == nullptr) {
                        SRV_ERR("%s", "failed to create MTP context\n");
                        return false;
                    }

                    params_base.speculative.draft.ctx_tgt = ctx_tgt;
                    params_base.speculative.draft.ctx_dft = ctx_dft;
                    // fork: checkpoint reachability and cache identity need the effective DSJ mode.
                    params_base.speculative.draft.sj_kvarn = params_dft.speculative.draft.sj_kvarn;
                }
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            // fork (VISROT): --mmproj-rotate; LLAMA_MMPROJ_ROTATE=0 forces it off (kill switch), =1 forces it on
            mmproj_rotate_on = false;
            if (mmproj_dynamic_on) {
                const char * rot_env = getenv("LLAMA_MMPROJ_ROTATE");
                if (params_base.mmproj_rotate || (rot_env && rot_env[0] == '1')) {
                    SRV_WRN("%s", "[VISDYN] --mmproj-dynamic supersedes --mmproj-rotate / LLAMA_MMPROJ_ROTATE=1 (pass --no-mmproj-dynamic or LLAMA_VISION_DYNAMIC=0 to use --mmproj-rotate)\n");
                }
                if (params_base.mmproj_vram_swap) {
                    SRV_WRN("%s", "[VISDYN] --mmproj-dynamic supersedes --mmproj-vram-swap (pass --no-mmproj-dynamic or LLAMA_VISION_DYNAMIC=0 to use --mmproj-vram-swap)\n");
                    params_base.mmproj_vram_swap = false;
                }
            } else {
                bool want = params_base.mmproj_rotate;
                const char * rot_env = getenv("LLAMA_MMPROJ_ROTATE");
                if (rot_env && rot_env[0] == '0') {
                    if (want) {
                        SRV_INF("%s", "[VISROT] LLAMA_MMPROJ_ROTATE=0: --mmproj-rotate is off\n");
                    }
                    want = false;
                } else if (rot_env && rot_env[0] == '1') {
                    want = true;
                }
                if (want && (!params_base.mmproj_use_gpu || params_base.mmproj_host_weights || params_base.n_gpu_layers == 0)) {
                    SRV_WRN("%s", "[VISROT] --mmproj-rotate needs the projector and the model on the GPU "
                            "(not with --no-mmproj-offload / --mmproj-host-weights / -ngl 0), it will be disabled\n");
                    want = false;
                }
                mmproj_rotate_on = want;
            }

            if (mmproj_dynamic_on) {
                mmproj_dynamic_params = mparams;
                mmproj_dynamic_params.device                      = mmproj_dynamic_dev;
                mmproj_dynamic_params.warmup                      = false; // exact batch-sized workspace allocated on image arrival
                mmproj_dynamic_params.flash_attn_type             = mmproj_dynamic_flash_attn;
                mmproj_dynamic_params.progress_callback           = nullptr;
                mmproj_dynamic_params.progress_callback_user_data = nullptr;

                // Persistent context stays strictly off-GPU (0 MiB idle vision VRAM; used for tokenizing and safe CPU fallback)
                mtmd_context_params mp_host = mparams;
                mp_host.use_gpu = false;
                mp_host.warmup  = false;
                const size_t free_pre = mmproj_dev_free_bytes(mmproj_dynamic_dev);
                mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mp_host);
                if (mctx == nullptr) {
                    SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                    return false;
                }
                const size_t free_post = mmproj_dev_free_bytes(mmproj_dynamic_dev);
                SRV_INF("[VISDYN] --mmproj-dynamic on: 0 MiB idle vision VRAM on text turns "
                        "(saved %.1f MiB vs always-resident GPU projector: weights %.1f MiB + worst-case workspace %.1f MiB; "
                        "device %s, GPU free %.1f -> %.1f MiB, margin %.0f MiB; LLAMA_VISION_DYNAMIC=0 turns it off)\n",
                        mmproj_dynamic_saved_bytes / 1048576.0,
                        mmproj_dynamic_weights_bytes / 1048576.0,
                        mmproj_dynamic_compute_bytes / 1048576.0,
                        mmproj_dynamic_dev ? ggml_backend_dev_name(mmproj_dynamic_dev) : "GPU",
                        free_pre / 1048576.0, free_post / 1048576.0,
                        mmproj_dynamic_margin_bytes() / 1048576.0);
            } else if (mmproj_rotate_on) {
                // the GPU copy: same parameters as a plain offloaded projector (warmup resolves flash attention the
                // same way), without the load progress callback; reloads reuse them
                mmproj_rotate_params = mparams;
                mmproj_rotate_params.progress_callback           = nullptr;
                mmproj_rotate_params.progress_callback_user_data = nullptr;
                mmproj_rotate_bytes = 0;
                for (const auto & [dev, size] : mmproj_usage.backend_mem_usage) {
                    if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        mmproj_rotate_bytes += size;
                    }
                }
                // the persistent context: a host copy (tokenizing, and the encode fallback if a reload fails)
                mtmd_context_params mp_host = mparams;
                mp_host.use_gpu = false;
                mp_host.warmup  = false; // a host graph reserve is not needed for tokenizing; a fallback encode reserves itself
                mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mp_host);
                if (mctx == nullptr) {
                    SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                    return false;
                }
                if (mtmd_support_audio(mctx) || !mtmd_support_vision(mctx) ||
                        mtmd_gen_audio_get_info(mctx).type != MTMD_GEN_AUDIO_TYPE_NONE) {
                    // audio input, TTS and streaming paths use the persistent context: under rotation they would run on
                    // the host, so rotation is for vision-only projectors
                    SRV_WRN("%s", "[VISROT] --mmproj-rotate is for vision-only projectors (this one has audio input or "
                            "output), it will be disabled\n");
                    mtmd_free(mctx);
                    mctx = nullptr;
                    mmproj_rotate_on = false;
                }
            }
            if (mmproj_dynamic_on) {
                // already loaded host-only persistent context above
            } else if (mmproj_rotate_on) {
                const size_t free_pre = mmproj_gpu_free_mib();
                mctx_gpu = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mmproj_rotate_params);
                if (mctx_gpu == nullptr) {
                    SRV_WRN("%s", "[VISROT] could not place the image projector on the GPU at start; it loads on the first image\n");
                }
                llama_set_vram_reclaim(ctx_tgt, &server_context_impl::mmproj_rotate_reclaim, this);
                SRV_INF("[VISROT] --mmproj-rotate on: image projector %s (estimate %zu MiB, GPU free %zu -> %zu MiB), host copy kept; "
                        "the prompt ubatch ladder evicts it when a larger prompt chunk needs the memory and at least %d prompt tokens "
                        "are still to be read (--mmproj-rotate-min-tokens), the next image reloads it "
                        "(LLAMA_MMPROJ_ROTATE=0 turns it off)\n", mctx_gpu ? "resident" : "evicted", mmproj_rotate_bytes >> 20,
                        free_pre, mmproj_gpu_free_mib(), (int) params_base.mmproj_rotate_min_tokens);
            } else {
                // the fit counted pinned weights as host memory: a pin failure now must not fall back to device memory
                mctx = mtmd_init_from_file_impl(mmproj_path.c_str(), model_tgt, mparams, params_base.fit_params);
            }
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());
            // [GH172] the projector's weights on the card come out of the free memory the dynamic ub ladder grows the
            // prompt chunk into; name the switches that give it back (log only, no behaviour change)
            if (params_base.mmproj_use_gpu && !params_base.mmproj_host_weights && !mmproj_rotate_on && !params_base.mmproj_rotate && !mmproj_dynamic_on) {
                // same rule as llama_context (UBDEFAULT): ladder on unless LLAMA_DEEPCTX_LADDER=0; LLAMA_UBDEFAULT=0 makes it opt-in
                const char * ladder = getenv("LLAMA_DEEPCTX_LADDER");
                const char * ubdef  = getenv("LLAMA_UBDEFAULT");
                const bool ladder_on = !(ubdef && ubdef[0] == '0')
                        ? (!ladder || !ladder[0] || strcmp(ladder, "0") != 0)
                        : (ladder && strcmp(ladder, "1") == 0);
                if (ladder_on && params_base.n_gpu_layers != 0) {
                    SRV_INF("%s\n", "the image projector stays on the card: if the log shows 'ub_fit_rows: -ub N not honored', "
                            "--mmproj-rotate (projector leaves the card when a prompt chunk needs it), "
                            "--no-mmproj-offload --mmproj-vram-swap (projector off the card between images) or "
                            "--mmproj-host-weights frees that memory for full-size prompt chunks");
                }
            }

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }

            if (params_base.mmproj_vram_swap && params_base.mmproj_use_gpu) {
                params_base.mmproj_vram_swap = false;
                SRV_WRN("%s\n", "--mmproj-vram-swap is redundant when the projector is offloaded, it will be disabled");
            }
        }

        if (!has_mmproj && params_base.mmproj_vram_swap) {
            params_base.mmproj_vram_swap = false;
            SRV_WRN("%s\n", "--mmproj-vram-swap needs a projector, it will be disabled");
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            if (!params_base.slot_ctx.empty()) {
                // --slot-ctx: each slot reserves its cap in the one unified pool; sum(caps) <= pool means no slot can
                // take another slot's cells (unified cells are addressed one by one, so there is no fragmentation)
                if (!params_base.kv_unified || params_base.kv_unified_per_slot > 0 ||
                        (int) params_base.slot_ctx.size() != params_base.n_parallel) {
                    SRV_ERR("%s", "--slot-ctx needs --kv-unified, one value per slot and no --kv-unified-per-slot\n");
                    return false;
                }
                int64_t sum = 0;
                int32_t n_shared = 0;
                for (const int32_t n : params_base.slot_ctx) {
                    sum += n;
                    n_shared += n == 0;
                }
                if (n_shared > 0) {
                    // D-share: the shared slots split what the reserved slots leave, minus a fixed per-slot margin for
                    // one decode step (draft + verify rows) and one partly filled record group per stream
                    const int64_t budget = (int64_t) n_ctx_seq - sum - (int64_t) n_shared * SLOT_CTX_SHARE_MARGIN;
                    if (budget < SLOT_CTX_SHARE_MARGIN) {
                        SRV_ERR("--slot-ctx: the reserved caps (%lld) leave no room for %d shared slots in the KV pool (%d); raise -c\n",
                                (long long) sum, n_shared, n_ctx_seq);
                        return false;
                    }
                    slot_ctx_share_budget = (int32_t) budget;
                    SRV_INF("--slot-ctx: %d shared slots split %d cells (pool %d - reserved %lld - margin %d x %d)\n",
                            n_shared, slot_ctx_share_budget, n_ctx_seq, (long long) sum, SLOT_CTX_SHARE_MARGIN, n_shared);
                }
                if (sum > n_ctx_seq) {
                    SRV_ERR("--slot-ctx: the caps sum to %lld, more than the KV pool (%d); raise -c or lower the caps\n",
                            (long long) sum, n_ctx_seq);
                    return false;
                }
                if (sum < n_ctx_seq && n_shared == 0) {
                    SRV_WRN("--slot-ctx: the caps sum to %lld, the KV pool holds %d; %lld cells are never used\n",
                            (long long) sum, n_ctx_seq, (long long) (n_ctx_seq - sum));
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - using rope scaling to extend\n",
                        n_ctx_capped, n_ctx_train);
                // note: not capped - the caller has configured rope scaling (--rope-scale / --rope-scaling yarn)
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (spec_tree1seq) {
            const char * why = split_ovl_window > 0 ? "split overlap chain-ahead (LLAMA_SPLIT_OVERLAP)" : llama_tree1seq_unsupported(ctx_tgt);
            if (why) {
                SRV_WRN("[TREE1SEQ] refused: %s; drafts stay chains\n", why);
                spec_tree1seq = false;
                spec_tree_n   = 0;
            } else {
                SRV_INF("[TREE1SEQ] on: %d extra paths per round as columns of the slot's sequence, max %d columns\n",
                        spec_tree_n, common_tree1seq_cols());
            }
        }
        if (spec_q4s_tree) {
            const char * why = split_ovl_window > 0 ? "split overlap chain-ahead (LLAMA_SPLIT_OVERLAP)"
                : (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL)
                    ? "target context requires full checkpoints for rollback"
                    : llama_tree1seq_unsupported(ctx_tgt);
            if (why) {
                SRV_WRN("[Q4S-TREE] refused: %s; drafts stay chains\n", why);
                spec_q4s_tree = false;
            }
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        if (server_prefix_xfer_ckpts() > 0) { // [XFER]
            SRV_INF("checkpoint transfer: ON (LLAMA_CACHE_XFER_CKPTS=%zu further checkpoints move with a borrowed or shared prefix)\n",
                    server_prefix_xfer_ckpts());
        }
        if (server_prefix_radix_enabled()) { // [RADIX]
            SRV_INF("prompt cache radix: ON (LLAMA_CACHE_RADIX=1, verify %s, cross-chat share %s, min gain %zu tokens%s)\n",
                    server_prefix_radix_verify() ? "yes" : "no",
                    !server_prefix_radix_share() ? "no" : params_base.slot_ctx.empty() ? "yes" : "inactive (--slot-ctx)", server_prefix_radix_share_min(),
                    server_prefix_radix_share_prefix() ? ", prefix-only restore" : "");
        }
        if (server_prefix_borrow_enabled()) { // [S2-BORROW]
            const char * why = borrow_prefix_blocked();
            if (why) {
                SRV_WRN("prefix borrow: LLAMA_CACHE_BORROW=1 but inactive: %s\n", why);
            } else {
                SRV_INF("prefix borrow: sub-flags swa %s, part %s, route %s\n", server_prefix_borrow_swa() ? "on" : "off",
                        server_prefix_borrow_part() ? "on" : "off", server_prefix_borrow_route() ? "on" : "off");
                if (server_prefix_borrow_fork_tail() > 0) { // [PFX-FORK]
                    SRV_INF("prefix fork: ON (LLAMA_CACHE_BORROW_FORK=%zu: a request that would cut that many tokens off a similar idle slot goes to an empty slot)\n",
                            server_prefix_borrow_fork_tail());
                }
                SRV_INF("prefix borrow: ON (LLAMA_CACHE_BORROW=1, min gain %zu tokens, busy donors %s, started donors %s, copy-only reserve skip %s)\n",
                        server_prefix_borrow_min_gain(), server_prefix_borrow_busy_donor() ? "yes" : "no",
                        server_prefix_borrow_started_donor() ? "yes" : "no",
                        getenv("LLAMA_MEMCP_NORESERVE") && getenv("LLAMA_MEMCP_NORESERVE")[0] == '1' ? "on" : "off");
            }
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");
        if (server_rtb_ckptgap()) {
            SRV_INF("checkpoint gap spread: on (LLAMA_RTB_CKPTGAP, budget = %d, min_step = %d, floor = %" PRId64 ")\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step, server_rtb_ckptgap_min());
        }

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // Initialize speculative decoding only when a type or convenience flag is set.
        const bool is_speculative_enabled =
            params_base.speculative.draft.dflash ||
            params_base.speculative.draft.eagle3 ||
            std::any_of(
                params_base.speculative.types.begin(),
                params_base.speculative.types.end(),
                [](auto t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
        if (is_speculative_enabled) {
            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                SRV_WRN("%s", "speculative decoding not supported by this context\n");
            }

            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
                SRV_TRC("%s", "speculative decoding will use checkpoints\n");
            }

            if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                if (std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                            COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) != params_base.speculative.types.end() ||
                    !params_base.speculative.ngram_cache.lookup_cache_static.empty() ||
                    !params_base.speculative.ngram_cache.lookup_cache_dynamic.empty()) {
                    // identity of the target vocab, so that a lookup cache file built for another model is refused
                    const auto vocab_id = common_ngram_cache_get_vocab_id(vocab);
                    params_base.speculative.ngram_cache.vocab_n_tokens = vocab_id.n_tokens;
                    params_base.speculative.ngram_cache.vocab_hash     = vocab_id.hash;
                    const bool fit_ram = params_base.fit_params || params_base.fit_ram_only;
                    uint64_t total_ram = 0, available_ram = 0;
                    if (fit_ram) {
                        common_host_memory(total_ram, available_ram);
                    }
                    auto & cache_params = params_base.speculative.ngram_cache;
                    common_fit_ngram_cache_load_limits(available_ram, fit_ram, cache_params, params_base.n_parallel);
                    if (fit_ram) {
                        SRV_INF("%s", available_ram <= (5ull << 30) ?
                            "available RAM is low or unknown; automatic lookup caches cannot add entries to retain system headroom\n" :
                            "automatic lookup caches share RAM count limits across files and slots; files over the limits are skipped\n");
                        if (cache_params.max_ngrams_dynamic_explicit && !cache_params.lookup_cache_dynamic.empty()) {
                            SRV_WRN("%s", "explicit dynamic lookup size bypasses RAM load fitting; the 5 GiB floor cannot be guaranteed\n");
                        }
                    }
                }

                // Probe draft context seq_rm capability BEFORE common_speculative_init() mutates ctx_dft
                // (attaching per-slot backend top-k samplers on -np >= 2, embeddings_nextn_masked, ctx_state_src),
                // matching examples/speculative-simple/speculative-simple.cpp.
                if (ctx_dft) {
                    ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
                }

                try {
                    spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
                } catch (const std::exception & e) {
                    SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                    if (params_base.speculative.has_synth()) {
                        return false;
                    }
                }
            }
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft             = nullptr;
            model_dft           = nullptr;
            ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        if (spec_q4s_tree) {
            if (!spec || !common_speculative_supports_process_range(spec.get())) {
                SRV_WRN("%s", "[Q4S-TREE] refused: initialized drafter is not MTP; drafts stay chains\n");
                spec_q4s_tree = false;
            } else {
                SRV_INF("[Q4S-TREE] engaged: stage=3 (MTP 1-seq tree verify, leaves=%d, exact multi-cand p/q, chain-only mb-mtp)\n",
                        common_q4s_tree_leaves());
            }
        }

        loop_passes_min     = llama_model_loop_passes_min(model_tgt);
        loop_passes_default = llama_model_loop_passes_default(model_tgt);
        loop_passes_max     = llama_model_loop_passes_max(model_tgt);
        loop_effort_map     = common_loop_effort_map::parse(params_base.loop_effort_map);
        if (loop_passes_max > loop_passes_min) {
            SRV_INF("dynamic loop-adapter scaling ready: passes range %d..%d (default %d%s)\n",
                    loop_passes_min, loop_passes_max, loop_passes_default,
                    params_base.loop_effort_map.empty() ? "" : (", map=" + params_base.loop_effort_map).c_str());
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id          = i;
            slot.loop_passes = loop_passes_default;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.spec_q4s_tree_on = spec_q4s_tree;
            slot.n_ctx   = params_base.slot_ctx.empty() ? n_ctx_slot() : std::min(params_base.slot_ctx[i], n_ctx_slot());
            if (!params_base.slot_ctx.empty() && params_base.slot_ctx[i] == 0) {
                slot.ctx_shared = true;
                slot.n_ctx      = std::min(slot_ctx_share_budget, n_ctx_slot());
                slot.n_ctx_cap  = slot.n_ctx;
                SLT_INF(slot, "--slot-ctx: shared slot, up to %d of the %d shared cells\n", slot.n_ctx, slot_ctx_share_budget);
            } else if (!params_base.slot_ctx.empty()) {
                slot.n_ctx_cap = slot.n_ctx;
                SLT_INF(slot, "--slot-ctx: reserved context %d\n", slot.n_ctx);
            }

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                if (slot_ctx_share_budget > 0) {
                    slot_ctx_share_update();
                }
                if (callback_slot_state) {
                    if (server_slot * s = get_slot_by_id(id_slot)) {
                        const llama_tokens toks = s->prompt.tokens.get_text_tokens();
                        callback_slot_state(replica_id, s->id, false, &toks, s->t_last_used);
                    }
                }
                queue_tasks.pop_deferred_task(id_slot, !params_base.slot_ctx.empty());
            };

            slot.callback_on_save = [this](const llama_tokens & toks) {
                if (callback_ram_cache) {
                    callback_ram_cache(replica_id, toks);
                }
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        if (params_base.heat_gate_high > 0) { // --heat-gate (#236); off = NVML is never loaded
            // --heat-gate-device N = the N-th GPU the server sees (CUDA order, after CUDA_VISIBLE_DEVICES), matched to
            // NVML by its PCI bus id; NVML's own index N only when the backend reports no bus id
            std::string err;
            std::string bus_id;
            std::string dev_name = "?";
            for (size_t i = 0, n_gpu = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                if ((int) n_gpu++ == params_base.heat_gate_device) {
                    ggml_backend_dev_props props;
                    ggml_backend_dev_get_props(dev, &props);
                    bus_id   = props.device_id ? props.device_id : "";
                    dev_name = ggml_backend_dev_name(dev);
                    break;
                }
            }
            if (heat_nvml.open(params_base.heat_gate_device, bus_id, err)) {
                heat_cfg.high_c = params_base.heat_gate_high;
                heat_cfg.low_c  = params_base.heat_gate_low;
                heat_cfg.device = params_base.heat_gate_device;
                SRV_INF("heat gate on: pause prompt chunks at >= %d C until <= %d C (GPU %d %s, PCI %s, now %d C)\n",
                        heat_cfg.high_c, heat_cfg.low_c, heat_cfg.device, dev_name.c_str(),
                        bus_id.empty() ? "unknown: NVML index" : bus_id.c_str(), heat_nvml.read());
            } else {
                SRV_WRN("heat gate disabled: %s\n", err.c_str());
            }
        }

        if (params_base.kv_stream_arena_mib > 0 && params_base.cache_ram_mib != 0) {
            // a block-streamed KV cache cannot be serialized (llama_kv_cache::state_write refuses it)
            SRV_INF("%s", "prompt cache is disabled: block KV streaming (--kv-stream-arena-mib) state cannot be saved\n");
            params_base.cache_ram_mib = 0;
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        // Drop the old RAM tier before the wake-up snapshot and size it afresh.
        prompt_cache.reset();
        // [PARK] MEGAK3-PARK: the pinned park pool is allocated before the RAM tier is sized, so an auto-sized
        // --cache-ram sees the pinned bytes as taken (off unless LLAMA_SERVER_PARK_MIB > 0)
        park_pool.reset();
        {
            const int32_t park_mib = params_base.park_mib >= 0 ? params_base.park_mib : server_park_env_mib();
            if (park_mib > 0 && params_base.cache_ram_mib != 0) {
                auto pool = std::make_unique<server_park_pool>();
                const int64_t t0 = ggml_time_us();
                pool->ckpt_cap = (size_t) server_park_ckpt_env_mib(park_mib) << 20;
                if (pool->init((size_t) park_mib << 20)) {
                    SRV_INF("park pool ENGAGED: %.0f MiB of %s host memory (%s) in %.1f ms; checkpoint budget %zu MiB; idle-slot parking under KV pressure %s (LLAMA_SERVER_PARK_IDLE)\n",
                            pool->capacity() / (1024.0 * 1024.0), pool->pinned ? "pinned" : "PAGEABLE (no GPU host buffer type)",
                            pool->buft_name.c_str(), (ggml_time_us() - t0) / 1000.0, pool->ckpt_cap >> 20, server_park_idle_enabled() ? "on" : "off");
                    park_pool = std::move(pool);
                } else {
                    SRV_WRN("park pool: could not allocate %d MiB of host memory, parking is off\n", park_mib);
                }
            } else if (park_mib > 0) {
                SRV_WRN("%s", "park pool: off, it needs the RAM prompt cache (--cache-ram is 0)\n");
            }
        }
        const uint64_t unpinned_host = llama_model_moe_unpinned_size(model_tgt);
        const uint64_t kv_tier_deferred_init = llama_kv_tier_planned_host_bytes(ctx_tgt);
        int32_t cache_ram_mib = params_base.cache_ram_mib;
        if (cache_ram_mib != 0) {
            // Snapshot after the target/draft contexts, speculative state and batch
            // have loaded. Existing bank/staging RAM is already debited here.
            uint64_t total_host = 0, avail_host = 0;
            common_host_memory(total_host, avail_host);
            const bool have_avail_host = avail_host > 0;
            // fork (GH-135): MemAvailable counts the page cache, including the expert file pages a model left
            // unpinned (experts=file-pages). An auto-sized tier must not take that RAM: filling it would evict
            // expert pages and send decode back to disk. Explicit --cache-ram N is left as asked.
            // Also reserve deferred Stage 1 KV-TIER cold tier host bytes so checkpoints never starve Stage 2 cutover.
            std::string unpinned_why;
            if (unpinned_host > 0 && cache_ram_mib == COMMON_CACHE_RAM_AUTO) {
                avail_host -= std::min(avail_host, unpinned_host);
                unpinned_why = ", " + std::to_string(unpinned_host >> 20) + " MiB unpinned expert pages not counted as free";
            }
            if (kv_tier_deferred_init > 0 && cache_ram_mib == COMMON_CACHE_RAM_AUTO) {
                avail_host -= std::min(avail_host, kv_tier_deferred_init);
                unpinned_why += ", " + std::to_string(kv_tier_deferred_init >> 20) + " MiB deferred KV cold tier reserved";
            }
            size_t explicit_free = 0, explicit_total = 0;
            if (cache_ram_mib < 0 && cache_ram_mib != COMMON_CACHE_RAM_AUTO) {
                if (auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
                    ggml_backend_dev_memory(cpu_dev, &explicit_free, &explicit_total);
                }
            }
            const bool fit_ram = params_base.fit_params || params_base.fit_ram_only;
            std::string why;
            if (have_avail_host && avail_host == 0 && !fit_ram && cache_ram_mib == COMMON_CACHE_RAM_AUTO) {
                // Never pass 0 as "unknown" to common_prompt_cache_ram_auto_mib() (which would skip the
                // half-of-available clamp and jump to the full 8-12 GiB tier!).
                cache_ram_mib = 0;
                why = "no free host RAM left after reserving expert/KV budgets";
            } else {
                cache_ram_mib = common_fit_prompt_cache_ram_mib(total_host, avail_host,
                        cache_ram_mib, fit_ram, why, explicit_free);
            }
            if (!fit_ram && params_base.cache_ram_mib == COMMON_CACHE_RAM_AUTO &&
                    (llama_model_moe_arena_size(model_tgt) > 0 || llama_model_moe_unpinned_size(model_tgt) > 0)) {
                const uint64_t reserve = 11ull << 30;
                const uint64_t spare = avail_host > reserve ? avail_host - reserve : 0;
                cache_ram_mib = (int32_t) std::min<uint64_t>(cache_ram_mib, spare >> 20);
                why += ", expert arena keeps 11 GiB host headroom";
            }
            why += unpinned_why;
            SRV_INF("prompt cache RAM tier: %d MiB (%s; set --cache-ram N to override, 0 disables it)\n",
                    cache_ram_mib, why.c_str());
        }

        // server_prompt_cache(0) means unlimited internally, so never construct
        // it when RAM fit disables this optional cache.
        server_prompt_cache::configure(prompt_cache, cache_ram_mib, n_ctx,
                (params_base.fit_params || params_base.fit_ram_only) && params_base.cache_ram_mib == COMMON_CACHE_RAM_AUTO);
        if (park_pool && !prompt_cache) {
            SRV_WRN("%s", "park pool: off, the RAM prompt cache was sized to 0 (it holds what the pool evicts)\n");
            park_pool.reset();
        }
        if (prompt_cache && params_base.cache_evict_value) {
            prompt_cache->evict_value = true;
            SRV_INF("%s", "prompt cache: --cache-evict value\n");
            const char * ep = getenv("LLAMA_SERVER_CACHE_EVICT_PENDING");
            prompt_cache->evict_pending = ep && atoi(ep) != 0;
            if (prompt_cache->evict_pending) {
                SRV_INF("%s", "prompt cache: value eviction protects the entry the pending request loads (LLAMA_SERVER_CACHE_EVICT_PENDING=1)\n");
            }
            const char * pb = getenv("LLAMA_SERVER_CACHE_EVICT_PROTECT_BACK");
            prompt_cache->evict_protect_back_room = !(pb && *pb && atoi(pb) == 0);
            if (!prompt_cache->evict_protect_back_room) {
                SRV_INF("%s", "prompt cache: value eviction does not protect the previous save while making room (LLAMA_SERVER_CACHE_EVICT_PROTECT_BACK=0)\n");
            }
        }
        const char * entry_adm = getenv("LLAMA_SERVER_ENTRY_ADMISSION");
        if (prompt_cache && entry_adm && atoi(entry_adm) != 0) {
            prompt_cache->admit = [this](const server_prompt & entry, uint64_t bytes_tgt, uint64_t bytes_dft, bool spec_blob,
                    int32_t id_slot, common_speculative * slot_spec) {
                return prompt_entry_admission(entry, bytes_tgt, bytes_dft, spec_blob, id_slot, slot_spec);
            };
            SRV_INF("%s", "prompt cache: entry admission (LLAMA_SERVER_ENTRY_ADMISSION=1) checks RAM, staged and disk entries and saves\n");
        }
        if (prompt_cache && prompt_cache->fit_ram && (unpinned_host > 0 || kv_tier_deferred_init > 0)) {
            // Keep the runtime host RAM floor consistent with startup: do not count unpinned expert file pages
            // or deferred Stage 1 KV cold tier bytes (automatically 0 once Stage 2 pins them) as free.
            prompt_cache->available_ram = [this, unpinned_host]() -> uint64_t {
                uint64_t total = 0, available = 0;
                if (!common_host_memory(total, available)) {
                    return 0;
                }
                const uint64_t kv_def = ctx_tgt ? llama_kv_tier_planned_host_bytes(ctx_tgt) : 0;
                const uint64_t reserve = (kv_def > UINT64_MAX - unpinned_host) ? UINT64_MAX : (unpinned_host + kv_def);
                return available > reserve ? available - reserve : 0;
            };
        }
        std::string disk_cache_key, eval_cache_key;
        bool disk_cache_enabled = params_base.cache_disk && params_base.cache_disk_mib != 0;
        if (!prompt_cache && disk_cache_enabled) {
            SRV_WRN("%s", "prompt cache disk tier disabled because RAM tier is 0 MiB (--cache-ram 0 or insufficient free RAM); set a positive --cache-ram N (e.g. --cache-ram 512) to enable disk prompt caching\n");
        }
        if (prompt_cache && disk_cache_enabled) {
            try {
                disk_cache_key = prompt_cache_key();
                if (!params_base.mmproj.path.empty()) {
                    // the KV of media chunks depends on the projector; the eval cache stores no media and leaves it out
                    disk_cache_key += "mmproj=" + server_prompt_cache_file_identity(params_base.mmproj.path) + ";";
                }
                if (server_numerics_probe_enabled()) {
                    // [TF233] LLAMA_PROMPT_CACHE_NUMERICS_PROBE=1: key the disk tier on the numbers this build makes
                    std::string part, perr;
                    if (params_base.embedding) {
                        perr = "embedding context";
                        SRV_WRN("prompt cache numerics probe skipped: %s\n", perr.c_str());
                        part = "skipped:" + perr;
                    } else if (server_numerics_probe(ctx_tgt, part, perr)) {
                        SRV_INF("prompt cache numerics probe: %s\n", part.c_str());
                    } else {
                        SRV_WRN("prompt cache numerics probe skipped: %s\n", perr.c_str());
                        part = "skipped:" + perr;
                    }
                    disk_cache_key += "numerics=" + part + ";";
                    if (!params_base.embedding && ctx_dft && llama_get_memory(ctx_dft)) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1); // a target decode may also feed the drafter
                    }
                }
            } catch (const std::exception & e) {
                SRV_WRN("prompt cache disk tier disabled, running RAM-only: %s\n", e.what());
                disk_cache_enabled = false;
            }
        }
        try {
            if (!params_base.eval_cache_path.empty()) {
                eval_cache_key = prompt_cache_key(true);
            }
        } catch (const std::exception & e) {
            SRV_ERR("eval cache: refusing to start: fingerprint failed: %s\n", e.what());
            return false;
        }
        if (prompt_cache) {

            prompt_cache->ram_ckpt_keep = (size_t) params_base.cache_ram_ckpt;
            if (params_base.cache_ram_ckpt > 0) {
                SRV_INF("prompt cache RAM entries keep the newest %d context checkpoints + one per doubling of the distance from the end\n",
                        params_base.cache_ram_ckpt);
            }

            if (disk_cache_enabled) {
                std::string dir = params_base.cache_disk_path;
                if (dir.empty()) {
                    dir = common_prompt_cache_default_dir().string();
                }

                const size_t limit = params_base.cache_disk_mib < 0 ? 0 : 1024ull*1024ull*(size_t) params_base.cache_disk_mib;

                if (params_base.cache_disk_min_free_pct >= 0.0f) {
                    prompt_cache->disk.guard_frac = params_base.cache_disk_min_free_pct / 100.0;
                    prompt_cache->disk.guard_abs  = 0;
                    prompt_cache->disk.guard_cap  = 0;
                } else if (params_base.cache_disk_min_free_mib >= 0) {
                    prompt_cache->disk.guard_frac = 0.0;
                    prompt_cache->disk.guard_abs  = 1024ull*1024ull*(uint64_t) params_base.cache_disk_min_free_mib;
                    prompt_cache->disk.guard_cap  = 0;
                }

                prompt_cache->disk.max_age_s = 86400ll * params_base.cache_disk_max_age_days;

                std::string err;
                if (dir.empty() || !prompt_cache->disk_open(dir, disk_cache_key, limit, err)) {
                    SRV_WRN("prompt cache disk tier disabled, running RAM-only: %s\n",
                            dir.empty() ? "no cache directory could be determined" : err.c_str());
                }
            } else {
                SRV_INF("%s", "prompt cache disk tier is disabled\n");
            }
        } else {
            SRV_INF("%s", "prompt cache is disabled (explicit setting or RAM fit)\n");
        }

        // [EVALFLAG] eval cache: a folder of pre-built prompt states; a folder built for other settings is refused
        if (!params_base.eval_cache_path.empty()) {
            eval_cache = std::make_unique<server_eval_cache>();
            std::string err;
            const bool fit_ram = params_base.fit_params || params_base.fit_ram_only;
            uint64_t total_ram = 0, available_ram = 0;
            if (fit_ram) {
                common_host_memory(total_ram, available_ram);
            }
            const uint64_t index_budget = common_fit_eval_cache_ram_bytes(available_ram, fit_ram);
            if (!eval_cache->open(params_base.eval_cache_path, eval_cache_key, params_base.eval_cache_build, err, index_budget)) {
                SRV_ERR("eval cache: refusing to start: %s\n", err.c_str());
                eval_cache.reset();
                return false;
            }
            SRV_INF("eval cache: %s, %zu entries (%.3f GiB)%s%s\n", eval_cache->dir.c_str(), eval_cache->entries.size(),
                    eval_cache->total_bytes() / (1024.0*1024.0*1024.0),
                    eval_cache->n_skipped > 0 ? string_format(", %zu unusable entries skipped", eval_cache->n_skipped).c_str() : "",
                    eval_cache->writable ? ", build mode (requests with eval_cache_save_at add entries)" : "");
        } else if (params_base.eval_cache_build) {
            SRV_ERR("%s", "--eval-cache-build needs --eval-cache DIR\n");
            return false;
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // Startup ranking must see the real free memory after target, draft/MTP, multimedia,
        // speculative helpers, and slot state have all been fitted and allocated. Restore the
        // draft's response scratch first, then let only the target prefill its expert cache.
        if (const char * profile = getenv("GGML_MOE_CACHE_PROFILE_LOAD"); profile && profile[0]) {
            SRV_INF("%s", "all model and context allocations ready; loading expert usage profile\n");
            try {
                if (ctx_dft) {
                    llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_GENERATION);
                }
                llama_set_decode_phase(ctx_tgt, LLAMA_DECODE_PHASE_GENERATION);
                if (ctx_dft) {
                    llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_AUTOMATIC);
                }
                llama_set_decode_phase(ctx_tgt, LLAMA_DECODE_PHASE_AUTOMATIC);
            } catch (const std::exception & e) {
                SRV_ERR("failed to prepare startup expert cache: %s\n", e.what());
                return false;
            }
        }
        server_setup_report(params_base, ctx_tgt, ctx_dft);

        keep_warm_init();

        // propagate new defaults back to the initial caller
        if (!is_resume) {
            params = params_base;
        }

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            stall_watch_update();
            update_slots();
            stall_watch_update();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        stall_watch_start();

        if (params_base.cache_idle_slots) {
            if (!prompt_cache) {
                SRV_WRN("%s", "idle-slot prompt saves are off while the prompt RAM cache is disabled\n");
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    // --slot-ctx routing: which slots may take a task that names no slot. Empty = no filter (flag unset, or no slot
    // is large enough, in which case the usual "exceeds the context" error follows). A task that fits a smaller slot
    // never takes a largest-cap slot, so the long slot stays free for long requests.
    std::vector<char> slot_ctx_allowed(const server_task & task, const int exclude_id_slot = -1) const {
        std::vector<char> allowed;
        if (params_base.slot_ctx.empty()) {
            return allowed;
        }
        int cap_max = 0;
        for (const auto & slot : slots) {
            cap_max = std::max(cap_max, slot.n_ctx);
        }
        // the long class: a reserved (not shared) slot with the largest cap
        const auto is_long = [&](const server_slot & s) { return !s.ctx_shared && s.n_ctx == cap_max; };
        // fixed 64-token headroom (not n_predict: clients that always send a large max_tokens would skip the short
        // slots); a prompt that fits the largest cap is always routed to a slot that holds it
        const int64_t n_tok = (int64_t) task.tokens.size();
        const int64_t need  = n_tok < cap_max ? std::min<int64_t>(n_tok + 64, cap_max) : n_tok + 64;
        bool fits_smaller = false;
        bool fits_any     = false;
        for (const auto & slot : slots) {
            if (slot.id != exclude_id_slot && slot.n_ctx >= need) {
                fits_any = true;
                fits_smaller = fits_smaller || !is_long(slot);
            }
        }
        // D-share: a request that fits the shared budget waits for shared room (all-zero filter = defer); it never
        // takes a reserved slot, whose cells hold that user's conversation
        const bool share_fit = slot_ctx_share_budget > 0 && need <= std::min(slot_ctx_share_budget, n_ctx_slot());
        if (share_fit) {
            allowed.assign(slots.size(), 0);
            for (const auto & slot : slots) {
                allowed[slot.id] = slot.id != exclude_id_slot && slot.ctx_shared && slot.n_ctx >= need;
            }
            return allowed;
        }
        if (!fits_any) {
            return allowed;
        }
        allowed.assign(slots.size(), 0);
        for (const auto & slot : slots) {
            allowed[slot.id] = slot.id != exclude_id_slot && slot.n_ctx >= need && !(fits_smaller && is_long(slot)) &&
                !(slot_ctx_share_budget > 0 && slot.ctx_shared); // D-share: larger than the shared budget -> reserved only
        }
        return allowed;
    }

    // --slot-ctx cap swap: a conversation that outgrows its reserved cap takes the cap of an idle reserved slot that
    // holds more; the unified pool addresses cells one by one, so a cap is accounting only and no cell moves. The
    // other slot keeps its cached tokens, which must fit the smaller cap with 64 tokens to spare. Not for tasks pinned with
    // id_slot; /props keeps the boot caps, /slots shows the live ones. LLAMA_SLOT_CTX_SWAP=0 turns it off.
    static bool slot_ctx_swap_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_SLOT_CTX_SWAP");
            return !(e && *e && (std::string(e) == "0" || std::string(e) == "off" || std::string(e) == "false"));
        }();
        return on;
    }

    bool slot_ctx_cap_grow(server_slot & own, int64_t need) {
        if (params_base.slot_ctx.empty() || own.ctx_shared || need <= own.n_ctx || !slot_ctx_swap_on()) {
            return false;
        }
        server_slot * big = nullptr;
        for (auto & s : slots) {
            if (&s == &own || s.is_processing() || s.ctx_shared || s.n_ctx < need || s.prompt.n_tokens() + 64 > own.n_ctx) {
                continue;
            }
            if (big == nullptr || s.n_ctx < big->n_ctx) {
                big = &s;
            }
        }
        if (big == nullptr) {
            return false;
        }
        SLT_INF(own, "--slot-ctx: cap swap with idle slot %d: cap %d -> %d (%d tokens here, %d there; LLAMA_SLOT_CTX_SWAP=0 = off)\n",
                big->id, own.n_ctx, big->n_ctx, own.prompt.n_tokens(), big->prompt.n_tokens());
        std::swap(own.n_ctx, big->n_ctx);
        std::swap(own.n_ctx_cap, big->n_ctx_cap);
        emit_slot_contexts();
        return true;
    }

    // before routing: the idle reserved slot that holds this conversation (longest prefix, at least half its cache)
    // grows its cap when the request no longer fits, so the next turn reuses its cells instead of a full re-read
    void slot_ctx_cap_grow_for(const server_task & task) {
        if (params_base.slot_ctx.empty() || task.id_slot != -1 || !slot_ctx_swap_on()) {
            return;
        }
        server_slot * own = nullptr;
        size_t best = 0;
        for (auto & s : slots) {
            if (s.is_processing() || s.ctx_shared || s.prompt.tokens.empty()) {
                continue;
            }
            const size_t lcp = s.prompt.tokens.get_common_prefix(task.tokens);
            if (lcp > best && 2*lcp >= s.prompt.tokens.size()) {
                best = lcp;
                own  = &s;
            }
        }
        if (own != nullptr) {
            slot_ctx_cap_grow(*own, (int64_t) task.tokens.size() + 64);
        }
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        slot_ctx_share_update();

        slot_ctx_cap_grow_for(task);

        // --slot-ctx: one size filter for both the LCP and the LRU pick (a pinned id_slot is not filtered)
        const std::vector<char> allowed = task.id_slot == -1 ? slot_ctx_allowed(task) : std::vector<char>();

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                // a busy slot is returned untouched, the caller defers the task
                if (ret->is_processing()) {
                    return ret;
                }

                if (ret->ctx_shared) {
                    // D-share: the other shared users hold the room right now; wait for it (it frees when they finish)
                    const int64_t need = (int64_t) task.tokens.size() + 64;
                    if (need > ret->n_ctx && need <= std::min(slot_ctx_share_budget, n_ctx_slot())) {
                        SLT_INF(*ret, "--slot-ctx: shared room %d < %lld tokens, defer\n", ret->n_ctx, (long long) need);
                        return nullptr;
                    }
                }

                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                if (!allowed.empty() && !allowed[slot.id]) {
                    SLT_TRC(slot, " - skipping, --slot-ctx size class (n_ctx = %d)\n", slot.n_ctx);
                    continue;
                }

                // skip slots whose cached KV/recurrent state used a different loop pass count
                const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
                if (slot.loop_passes != req_loop_passes) {
                    SLT_TRC(slot, " - skipping, loop_passes mismatch (%d != %d)\n", slot.loop_passes, req_loop_passes);
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = &slot;
                }
            }

            // a slot named by id_slot may be empty: f_keep is then 0 (not 0/0 = NaN, which skipped the prompt cache and
            // re-processed a cached prompt); a named slot that is busy is left alone, the task is deferred
            if (ret != nullptr && !ret->is_processing()) {
                const float f_keep = ret->prompt.tokens.empty() ? 0.0f : (f_sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            f_sim_best, slot_prompt_similarity, f_keep);
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f || ret->loop_passes != resolve_task_loop_passes(task.params)) {
                    update_cache = true;
                }
            }
        }

        // [S2-BORROW] LLAMA_CACHE_BORROW_ROUTE=1 (default off): the LCP pick would cut a slot (a sub-agent forking from
        // its parent): take an empty idle slot instead and let the borrow copy the shared prefix from that slot
        if (ret != nullptr && task.id_slot == -1 && server_prefix_borrow_enabled() && server_prefix_borrow_route() &&
                !ret->is_processing() && borrow_prefix_blocked() == nullptr && task.type == SERVER_TASK_TYPE_COMPLETION &&
                task.params.cache_prompt && !task.is_child() && !task.tokens.has_mtmd &&
                borrow_route_wanted(*ret, task)) {
            for (server_slot * s : get_free_slots(slots.size(), ret->id)) {
                if (s->prompt.n_tokens() == 0 && (allowed.empty() || allowed[s->id])) {
                    SLT_INF(*s, "prefix borrow route: slot %d holds %d tokens the request would cut; empty slot taken instead\n",
                            ret->id, ret->prompt.n_tokens());
                    ret = s;
                    update_cache = false;
                    break;
                }
            }
        }

        // [PFX-FORK] the similar slot would lose its tail: fork into an empty slot and leave it whole (default off)
        if (ret != nullptr && task.id_slot == -1 && !ret->is_processing() && server_prefix_borrow_enabled() &&
                server_prefix_borrow_fork_tail() > 0) {
            server_slot * fork = borrow_fork_slot(*ret, task);
            if (fork != nullptr) {
                ret          = fork;
                update_cache = false; // the fork slot was empty: nothing to save, and its borrowed prefix must stay
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == nullptr) {
            auto free_slots = get_free_slots(allowed.empty() ? 1 : slots.size(), -1);
            if (!allowed.empty()) {
                // --slot-ctx: the smallest fitting idle slot, LRU within a size; none idle = defer (nullptr)
                free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(),
                    [&](const server_slot * s) { return !allowed[s->id]; }), free_slots.end());
                std::stable_sort(free_slots.begin(), free_slots.end(),
                    [](const server_slot * a, const server_slot * b) { return a->n_ctx < b->n_ctx; });
            }

            if (!free_slots.empty()) {
                ret = free_slots[0];

                SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt.n_tokens(), ret->t_last_used);

                update_cache = true;
            }
        }

        if (ret) {
            if (ret->ctx_shared && !ret->is_processing()) {
                // D-share: make the room this task needs before a prompt-cache load writes into the slot
                slot_ctx_share_update(ret, (int64_t) task.tokens.size() + 64);
            }

            update_cache = update_cache && prompt_cache;

            // cache prompts only for the tasks that reuse them
            update_cache = update_cache && !task.is_stateless();

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                // [PARK] MEGAK3-PARK: the slot's conversation goes to the pinned park pool (policy A); the RAM cache
                // save runs only when the pool did not take it (too big for the pool, cannot serialize)
                uint64_t parked_uid = 0;
                bool     park_covered = false;
                if (park_pool) {
                    parked_uid = ret->park_save(*park_pool, prompt_cache.get(), "slot taken by a new request", &park_covered);
                }
                const server_prompt_cache_state * saved = nullptr;
                if (parked_uid == 0 && !park_covered) {
                    if (prompt_cache->evict_pending) {
                        prompt_cache->pending_tokens = &task.tokens;
                        prompt_cache->pending_base   = &ret->prompt.tokens;
                    }
                    saved = ret->prompt_save(*prompt_cache, true);
                    prompt_cache->pending_tokens = prompt_cache->pending_base = nullptr;
                }

                // [PARK] a parked conversation needs free cells of a unified KV pool before it can come back: the least
                // recently used idle slots park (and clear) until it fits. Flag off, a RAM cache restore into a full pool
                // fails with "failed to find N available cells" and the conversation is read again.
                const auto park_make_room = [&](size_t need) {
                    if (!params_base.kv_unified || !params_base.slot_ctx.empty()) {
                        return;
                    }
                    const size_t n_ctx_all = llama_n_ctx(ctx_tgt);
                    for (;;) {
                        size_t used = 0;
                        server_slot * pick = nullptr;
                        for (auto & o : slots) {
                            if (&o == ret) {
                                continue;
                            }
                            used += o.prompt.n_tokens();
                            if (!o.is_processing() && o.prompt.n_tokens() > 0 && (pick == nullptr || o.t_last_used < pick->t_last_used)) {
                                pick = &o;
                            }
                        }
                        if (used + need <= n_ctx_all || pick == nullptr) {
                            return;
                        }
                        bool covered = false;
                        if (pick->park_save(*park_pool, prompt_cache.get(), "idle slot, to make room for a restore", &covered) == 0 && !covered) {
                            // the pool cannot take it next to the protected pick: the RAM prompt cache keeps it instead
                            if (pick->prompt_save(*prompt_cache, true) == nullptr) {
                                return; // nowhere to keep it: never clear the only copy
                            }
                            prompt_cache->update(); // a staged (disk-tier) save is spilled before the next one
                        }
                        park_pool->n_idle_park++;
                        pick->prompt_clear();
                    }
                };

                const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
                // [PARK] the pool is searched before the RAM cache (1 = restored, 0 = no pick, -1 = failed)
                const int park_res = park_pool ? ret->park_load(*park_pool, prompt_cache.get(), task.tokens, req_loop_passes, park_make_room) : 0;
                if (park_res < 0 || (park_res == 0 && !ret->prompt_load(*prompt_cache, task.tokens, req_loop_passes))) {
                    ret->prompt_clear();
                } else {
                    if (parked_uid != 0) {
                        ret->park_reclaim_checkpoints(*park_pool, parked_uid, task.tokens);
                    } else {
                        ret->prompt_reclaim_checkpoints(*prompt_cache, saved, task.tokens);
                    }

                    // a restored prompt brings the adapter scales it was computed with, so the lora check in
                    // launch_slot_with_task compares the request against the KV state and not the slot's last task
                    // (an empty or mismatched list leaves slot.lora as is; launch_slot_with_task always fills it
                    // with the full adapter list, so the comparison there still holds)
                    const auto & scales = ret->prompt.lora_scales;
                    if (!scales.empty() && scales.size() == params_base.lora_adapters.size()) {
                        ret->lora = params_base.lora_adapters;
                        for (size_t i = 0; i < scales.size(); ++i) {
                            ret->lora[i].scale = scales[i];
                        }
                    }
                    if (ret->prompt.loop_passes > 0) {
                        ret->loop_passes = ret->prompt.loop_passes;
                    }
                }

                // [RADIX] a cached chat with the same start holds more of this prompt than the slot does (default off)
                if (server_prefix_radix_share()) {
                    radix_share_prefix(*ret, task);
                }

                // (the TheTom merge left `if (saved || loaded)` here with no `loaded`; update unconditionally as before)
                prompt_cache->update();

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }

            // [EVALFLAG] a stored eval prompt that covers more of this prompt than the slot can reuse
            if (eval_cache && !ret->is_processing() && task.type == SERVER_TASK_TYPE_COMPLETION && task.params.cache_prompt &&
                    task.params.eval_cache_save_at == 0 && !task.tokens.has_mtmd && !task.is_child() &&
                    resolve_task_loop_passes(task.params) == loop_passes_default) {
                eval_cache_load(*ret, task);
            }

            if (!ret->is_processing()) {
                reuse_live_prefix(*ret, task);
            }

            // [S2-BORROW] another live slot holds more of this prompt than the chosen one (default off)
            if (server_prefix_borrow_enabled() && !ret->is_processing()) {
                borrow_prompt_prefix(*ret, task);
            }
        }

        return ret;
    }

    void reuse_live_prefix(server_slot & receiver, const server_task & task) {
        static const bool enabled = common_get_env("LLAMA_Q4_REUSE_LIVE_PREFIX") == "1";
        if (!enabled || receiver.ctx_shared || n_swa != 0 || params_base.ctx_shift ||
                spec || ctx_dft || !llama_kv_cow_enabled(ctx_tgt) || task.type != SERVER_TASK_TYPE_COMPLETION ||
                !task.params.cache_prompt || task.params.eval_cache_save_at != 0 || task.is_child() ||
                task.is_stateless() || task.tokens.has_mtmd || !receiver.prompt.tokens.empty() ||
                task.tokens.size() >= (size_t) receiver.n_ctx || !task.params.lora.empty() || !params_base.lora_adapters.empty()) {
            return;
        }

        const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
        auto * memory = llama_get_memory(ctx_tgt);
        server_slot * donor = nullptr;
        size_t best = 0;
        for (auto & candidate : slots) {
            const size_t prefix = candidate.prompt.tokens.size();
            if (candidate.id == receiver.id || candidate.is_processing() ||
                    candidate.loop_passes != req_loop_passes ||
                    candidate.prompt.tokens.has_mtmd || !candidate.lora.empty() || prefix <= best || prefix >= task.tokens.size() ||
                    llama_memory_seq_pos_max(memory, candidate.id) != (llama_pos) prefix - 1 ||
                    candidate.prompt.tokens.get_common_prefix(task.tokens) != prefix) {
                continue;
            }
            donor = &candidate;
            best = prefix;
        }
        if (!donor) {
            return;
        }

        try {
            llama_state_seq_flush(ctx_tgt);
            auto prefix = donor->prompt.clone();
            donor->mem.seq_cp(donor->id, receiver.id, -1, -1);
            if (!llama_memory_update(ctx_tgt) ||
                    llama_memory_seq_pos_max(memory, receiver.id) != (llama_pos) best - 1) {
                throw std::runtime_error("cannot finish live prefix copy");
            }
            receiver.prompt = std::move(prefix);
            receiver.loop_passes = donor->loop_passes;
            receiver.live_prefix_reused = true;
            SLT_INF(receiver, "reused %zu live prefix tokens from slot %d\n", best, donor->id);
        } catch (const std::exception & err) {
            SLT_WRN(receiver, "live prefix copy failed: %s; reading the full prompt\n", err.what());
            receiver.prompt_clear();
        }
    }

    // [S2-BORROW] why no request can borrow on this server (nullptr = it can). Fixed after load.
    // [S2-BORROW] LLAMA_CACHE_BORROW_ROUTE=1: route away from `donor` only when (a) the LCP pick would cut >= min_gain of
    // its tokens, (b) the cut reaches into the prompt of its last task (a cut that only drops its last reply is the same
    // conversation's next turn, e.g. a reasoning template that drops the thinking: old pick), and (c) the borrow would
    // engage from it for an empty receiver (adapters, media, a restorable checkpoint / a cut both caches take). Not
    // pre-checked: the host RAM reserve of the checkpoint copy (the borrow may still skip there: cold prompt read).
    bool borrow_route_wanted(const server_slot & donor, const server_task & task) const {
        const size_t n_slot   = (size_t) donor.prompt.n_tokens();
        const size_t lcp      = donor.prompt.tokens.get_common_prefix(task.tokens);
        const size_t min_gain = server_prefix_borrow_min_gain();
        if (!server_prefix_borrow_route_away(n_slot, lcp, min_gain) || donor.prompt.tokens.has_mtmd) {
            return false;
        }
        if (donor.task_prev && lcp >= (size_t) donor.task_prev->n_tokens()) {
            return false;
        }
        const auto requested_lora = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
        if (!are_lora_equal(donor.lora, requested_lora) || donor.loop_passes != resolve_task_loop_passes(task.params)) {
            return false;
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            std::vector<uint8_t> spec_state;
            if (spec && common_speculative_get_state(spec.get(), donor.id, spec_state)) {
                return false; // the PART borrow refuses a drafter with per-sequence state
            }
            const size_t n = server_prefix_borrow_part_len(n_slot, lcp, task.tokens.size(), 0, min_gain);
            return n > 0 && (size_t) sj_kvarn_rm_floor(donor.id, (llama_pos) n) >= min_gain;
        }
        // Ensure any in-flight async checkpoints (LLAMA_CKPT_ASYNC=1) have landed in c.data_tgt before inspecting them.
        llama_state_seq_flush(ctx_tgt);
        std::vector<server_prefix_borrow_ckpt> cand;
        for (const auto & c : donor.prompt.checkpoints) {
            server_prefix_borrow_ckpt v;
            v.n_tokens   = c.n_tokens;
            v.pos_min    = c.pos_min;
            v.pos_max    = c.pos_max;
            v.restorable = c.n_tokens > 1 && (size_t) c.n_tokens <= lcp && !c.data_tgt.empty() &&
                    (!ckpt_needs_dft() || !c.data_dft.empty()) &&
                    llama_sj_kvarn_ckpt_sealed_end(c.data_tgt.data(), c.data_tgt.size(), nullptr) < 0 &&
                    sj_kvarn_ckpt_reachable(donor.id, c);
            cand.push_back(v);
        }
        return server_prefix_borrow_pick(cand, n_slot, lcp, 0, min_gain) >= 0;
    }

    const char * borrow_prefix_blocked() const {
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && !server_prefix_borrow_part()) {
            return "the model's memory can be cut at any position (no prompt checkpoints to borrow; LLAMA_CACHE_BORROW_PART=1 copies and cuts)";
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            return "the context has no sequence removal";
        }
        if (params_base.n_parallel < 2) {
            return "one slot";
        }
        if ((n_swa > 0 || (ctx_dft && llama_model_n_swa(llama_get_model(ctx_dft)) > 0)) && !server_prefix_borrow_swa()) {
            return "sliding-window attention (LLAMA_CACHE_BORROW_SWA=1 borrows with the window rows of the checkpoint)";
        }
        if (params_base.kv_stream_arena_mib > 0) {
            return "--kv-stream-arena";
        }
        if (!params_base.slot_ctx.empty()) {
            return "--slot-ctx (per-slot context sizes)";
        }
        if (sj_exact_ckpt()) {
            return "LLAMA_SJKVARN_EXACT_CKPT=1";
        }
        return nullptr;
    }

    // [S2-BORROW] LLAMA_CACHE_BORROW=1 (default off). `receiver` is the idle slot picked for `task`. When another
    // live slot (idle, reading its prompt or generating) with the same adapters holds a prompt checkpoint inside the
    // common prefix that covers more tokens than `receiver` can reuse, copy that slot's memory (cross-stream seq_cp of
    // target and drafter, finished here so the donor may move on) and hand `receiver` the prefix tokens plus a copy
    // of that one checkpoint. STARTED then takes its normal path: restore the checkpoint (the copied recurrent
    // state is ahead of the prefix), cut the tail, read the rest of the prompt. The donor is not changed.
    // Any failure leaves `receiver` empty: it reads the full prompt, as without the flag.
    void borrow_prompt_prefix(server_slot & receiver, const server_task & task) {
        if (borrow_prefix_blocked() != nullptr || task.type != SERVER_TASK_TYPE_COMPLETION ||
                !task.params.cache_prompt || task.is_child() || task.is_stateless() || task.tokens.has_mtmd ||
                receiver.prompt.tokens.has_mtmd) {
            return;
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            borrow_prompt_prefix_part(receiver, task); // LLAMA_CACHE_BORROW_PART=1 (borrow_prefix_blocked() checked it)
            return;
        }
        const auto requested_lora = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
        const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
        const size_t have     = eval_cache_slot_reuse(receiver, task.tokens);
        const size_t min_gain = server_prefix_borrow_min_gain();
        // [CKPTASYNC] checkpoint bytes of an async save must have landed before they are read or copied
        llama_state_seq_flush(ctx_tgt);
        if (ctx_dft) {
            llama_state_seq_flush(ctx_dft);
        }
        server_slot * donor = nullptr;
        const common_prompt_checkpoint * checkpoint = nullptr;
        size_t best = have;
        std::vector<server_prefix_borrow_ckpt> cand;
        std::vector<const common_prompt_checkpoint *> cand_ptr;
        for (auto & other : slots) {
            // LLAMA_CACHE_BORROW_STARTED=1: a slot handed a task earlier in this queue pass still holds the tokens,
            // checkpoints and memory its last task left (launch changes none of them; its own restore and cut run
            // in the next update_slots). launch_slot_with_task may have swapped its adapter list for the new task
            // without clearing the prompt (aLoRA), so this case is taken only on a server without adapters.
            const bool started_ok = other.state == SLOT_STATE_STARTED && server_prefix_borrow_started_donor() &&
                    params_base.lora_adapters.empty() && task.params.lora.empty() && other.task && !other.task->is_child();
            if (&other == &receiver || other.prompt.tokens.has_mtmd || other.prompt.tokens.empty() ||
                    (other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_GENERATING &&
                     other.state != SLOT_STATE_PROCESSING_PROMPT && !started_ok) ||
                    (other.state != SLOT_STATE_IDLE && !server_prefix_borrow_busy_donor()) ||
                    other.loop_passes != req_loop_passes ||
                    !are_lora_equal(other.lora, requested_lora)) {
                continue;
            }
            // [HYDRA] skip cross-card donors: DP-layer mirrored caches are owned by card (seq_id & 1)
            if (const char * hy = getenv("LLAMA_TSPLIT_HYDRA"); hy != nullptr && *hy && strcmp(hy, "0") != 0 && strcmp(hy, "off") != 0 &&
                    (other.id & 1) != (receiver.id & 1)) {
                continue;
            }
            const size_t lcp = other.prompt.tokens.get_common_prefix(task.tokens);
            if (lcp <= best) {
                continue;
            }
            cand.clear();
            cand_ptr.clear();
            for (const auto & c : other.prompt.checkpoints) {
                server_prefix_borrow_ckpt v;
                v.n_tokens = c.n_tokens;
                v.pos_min  = c.pos_min;
                v.pos_max  = c.pos_max;
                // Only plain checkpoints: a deferred cross-stream KV copy must never overwrite the staging rows of
                // an exact SJ snapshot. The cheap range test first, the device-side reachability test last.
                v.restorable = c.n_tokens > 1 && (size_t) c.n_tokens > best && (size_t) c.n_tokens <= lcp &&
                        !c.data_tgt.empty() && (!ckpt_needs_dft() || !c.data_dft.empty()) &&
                        llama_sj_kvarn_ckpt_sealed_end(c.data_tgt.data(), c.data_tgt.size(), nullptr) < 0 &&
                        sj_kvarn_ckpt_reachable(other.id, c);
                cand.push_back(v);
                cand_ptr.push_back(&c);
            }
            const int pick = server_prefix_borrow_pick(cand, (size_t) other.prompt.n_tokens(), lcp, best,
                    best == have ? min_gain : 1);
            if (pick >= 0) {
                best       = (size_t) cand[pick].n_tokens;
                donor      = &other;
                checkpoint = cand_ptr[pick];
            }
        }
        if (!donor) {
            return;
        }
        auto & counts = server_prefix_borrow_stats();
        // Allocate before touching receiver state; leave the donor and its checkpoints alone.
        size_t need = 0;
        if (!server_prefix_borrow_bytes(checkpoint->size(), sizeof(common_prompt_checkpoint) + 2 * sizeof(void *),
                    best, sizeof(llama_token), need) || (prompt_cache && !prompt_cache->reserve_ram(need))) {
            SLT_INF(receiver, "prefix borrow skipped: no host RAM for the checkpoint copy (%zu tokens in slot %d)\n", best, donor->id);
            return;
        }
        // [XFER] further checkpoints of the donor's conversation, when asked for and when their copies fit too
        size_t xfer_bytes = 0;
        auto xfer = xfer_checkpoints(donor->prompt.checkpoints, checkpoint, donor->id, xfer_bytes);
        if (!xfer.empty() && (xfer_bytes > SIZE_MAX - need || (prompt_cache && !prompt_cache->reserve_ram(need + xfer_bytes)))) {
            xfer.clear();
        }
        const int64_t t_start = ggml_time_us();
        try {
            server_prompt borrowed;
            llama_tokens prefix;
            prefix.reserve(best);
            for (size_t i = 0; i < best; ++i) {
                prefix.push_back(donor->prompt.tokens[i]);
            }
            borrowed.tokens = server_tokens(std::move(prefix), false);
            for (const auto * c : xfer) { // [XFER] earlier rollback points first, as in the donor's list
                borrowed.checkpoints.push_back(*c);
            }
            borrowed.checkpoints.push_back(*checkpoint);
            // A borrowed checkpoint replaces any full eval-cache state. STARTED
            // must restore it before trimming the donor's live recurrent tail.
            receiver.eval_cache_restored = false;
            receiver.prompt_clear();
            donor->mem.seq_cp(donor->id, receiver.id, -1, -1);
            // seq_cp defers cross-stream KV bytes until a memory update. Finish
            // both copies before another queued request can change the donor.
            const bool target_copied = llama_memory_update(ctx_tgt);
            const bool draft_copied  = !ctx_dft || llama_memory_update(ctx_dft);
            if (!target_copied || !draft_copied) {
                throw std::runtime_error("cannot finish borrowed KV copy");
            }
            if (!common_speculative_restore_state(spec.get(), receiver.id, checkpoint->data_spec)) {
                throw std::runtime_error("cannot restore borrowed speculative state");
            }
            receiver.prompt = std::move(borrowed);
            receiver.note_kv_state();
            receiver.lora   = requested_lora;
            if (!xfer.empty()) {
                xfer_reserve_held(receiver, need + xfer_bytes,
                        xfer_bytes + checkpoint->size() + sizeof(common_prompt_checkpoint) + 2 * sizeof(void *));
            }
            counts.engaged += 1;
            counts.tokens  += best;
            SLT_INF(receiver, "prefix borrow ENGAGED: borrowed prefix of %zu tokens from slot %d (%s; slot had %zu; %.1f ms; total %llu borrows, %llu tokens, %llu failed)\n",
                    best, donor->id, slot_state_name(donor->state), have, (ggml_time_us() - t_start) / 1000.0,
                    (unsigned long long) counts.engaged, (unsigned long long) counts.tokens, (unsigned long long) counts.failed);
            if (!xfer.empty()) {
                SLT_INF(receiver, "checkpoint transfer ENGAGED: %zu further checkpoints (%.1f MiB, at tokens [%s]) came with the borrowed prefix of slot %d\n",
                        xfer.size(), xfer_bytes / (1024.0 * 1024.0), ckpt_tokens_str(xfer).c_str(), donor->id);
            }
        } catch (const std::exception & err) {
            counts.failed += 1;
            SLT_WRN(receiver, "prefix borrow failed: %s; reading the full prompt\n", err.what());
            // A draft seq_cp may throw after the target copy was queued.
            llama_memory_update(ctx_tgt);
            if (ctx_dft) { llama_memory_update(ctx_dft); }
            receiver.prompt_clear();
        }
    }

    // [S2-BORROW] LLAMA_CACHE_BORROW_PART=1 (default off): memory that can be cut at any position keeps no prompt
    // checkpoints, so the borrow copies the donor's streams whole and cuts the copy at the common prefix (at most the
    // prompt minus one token). Donor rules as in borrow_prompt_prefix. A drafter with per-sequence state is left alone
    // (no checkpoint carries it). Any failure leaves `receiver` empty: it reads the full prompt.
    void borrow_prompt_prefix_part(server_slot & receiver, const server_task & task) {
        const auto requested_lora = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
        const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
        const size_t have     = eval_cache_slot_reuse(receiver, task.tokens);
        const size_t min_gain = server_prefix_borrow_min_gain();
        server_slot * donor = nullptr;
        size_t best = 0;
        for (auto & other : slots) {
            const bool started_ok = other.state == SLOT_STATE_STARTED && server_prefix_borrow_started_donor() &&
                    params_base.lora_adapters.empty() && task.params.lora.empty() && other.task && !other.task->is_child();
            if (&other == &receiver || other.prompt.tokens.has_mtmd || other.prompt.tokens.empty() ||
                    (other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_GENERATING &&
                     other.state != SLOT_STATE_PROCESSING_PROMPT && !started_ok) ||
                    (other.state != SLOT_STATE_IDLE && !server_prefix_borrow_busy_donor()) ||
                    other.loop_passes != req_loop_passes ||
                    !are_lora_equal(other.lora, requested_lora)) {
                continue;
            }
            // [HYDRA] skip cross-card donors: DP-layer mirrored caches are owned by card (seq_id & 1)
            if (const char * hy = getenv("LLAMA_TSPLIT_HYDRA"); hy != nullptr && *hy && strcmp(hy, "0") != 0 && strcmp(hy, "off") != 0 &&
                    (other.id & 1) != (receiver.id & 1)) {
                continue;
            }
            const size_t lcp = other.prompt.tokens.get_common_prefix(task.tokens);
            const size_t n   = server_prefix_borrow_part_len((size_t) other.prompt.n_tokens(), lcp, task.tokens.size(),
                    std::max(have, best), best == 0 ? min_gain : 1);
            if (n > 0) {
                best  = n;
                donor = &other;
            }
        }
        if (!donor) {
            return;
        }
        std::vector<uint8_t> spec_state;
        if (spec && common_speculative_get_state(spec.get(), donor->id, spec_state)) {
            return; // the drafter keeps per-sequence state that no checkpoint holds here
        }
        // SJ-KVaRN: a cut inside a sealed body is refused, so round down to a cut both caches take (as STARTED does). The
        // copy has the donor's layout, so the floor is taken on the donor first: a floor below the gain leaves the
        // receiver's own prefix alone.
        const llama_pos cut = sj_kvarn_rm_floor(donor->id, (llama_pos) best);
        if (cut <= 0 || (size_t) cut <= have || (size_t) cut < min_gain) {
            return;
        }
        auto & counts = server_prefix_borrow_stats();
        const int64_t t_start = ggml_time_us();
        try {
            receiver.eval_cache_restored = false;
            receiver.prompt_clear();
            donor->mem.seq_cp(donor->id, receiver.id, -1, -1);
            const bool target_copied = llama_memory_update(ctx_tgt);
            const bool draft_copied  = !ctx_dft || llama_memory_update(ctx_dft);
            if (!target_copied || !draft_copied) {
                throw std::runtime_error("cannot finish borrowed KV copy");
            }
            // The caches are cut directly (not common_memory::seq_rm, which aborts on a refusal): a refused cut (e.g. a
            // drafter memory that cannot be cut partially) throws and the receiver reads the full prompt.
            if (sj_kvarn_rm_floor(receiver.id, cut) != cut) {
                throw std::runtime_error("cut floor of the borrowed copy differs from the donor's");
            }
            if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), receiver.id, cut, -1) ||
                    (ctx_dft && !llama_memory_seq_rm(llama_get_memory(ctx_dft), receiver.id, cut, -1))) {
                throw std::runtime_error("cut of the borrowed copy refused");
            }
            if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), receiver.id) != cut - 1) {
                throw std::runtime_error("cut of the borrowed copy left other positions");
            }
            best = (size_t) cut;
            llama_tokens prefix;
            prefix.reserve(best);
            for (size_t i = 0; i < best; ++i) {
                prefix.push_back(donor->prompt.tokens[i]);
            }
            receiver.prompt.tokens = server_tokens(std::move(prefix), false);
            receiver.note_kv_state();
            receiver.lora = requested_lora;
            counts.engaged += 1;
            counts.tokens  += best;
            SLT_INF(receiver, "prefix borrow ENGAGED (part): borrowed prefix of %zu tokens from slot %d (%s; slot had %zu; %.1f ms; total %llu borrows, %llu tokens, %llu failed)\n",
                    best, donor->id, slot_state_name(donor->state), have, (ggml_time_us() - t_start) / 1000.0,
                    (unsigned long long) counts.engaged, (unsigned long long) counts.tokens, (unsigned long long) counts.failed);
        } catch (const std::exception & err) {
            counts.failed += 1;
            SLT_WRN(receiver, "prefix borrow failed: %s; reading the full prompt\n", err.what());
            llama_memory_update(ctx_tgt);
            if (ctx_dft) { llama_memory_update(ctx_dft); }
            receiver.prompt_clear();
        }
    }

    // [XFER] LLAMA_CACHE_XFER_CKPTS=N (default off): the further checkpoints of `list` that move with a prefix resumed at
    // `picked` (list order), and the host bytes their copies need. donor_seq = the live slot that owns the list (its
    // checkpoints must be plain and reachable in its stream, as for the borrowed one), or -1 for a cache entry.
    std::vector<const common_prompt_checkpoint *> xfer_checkpoints(const std::list<common_prompt_checkpoint> & list,
            const common_prompt_checkpoint * picked, llama_seq_id donor_seq, size_t & bytes) const {
        std::vector<const common_prompt_checkpoint *> res;
        bytes = 0;
        if (server_prefix_xfer_ckpts() == 0 || picked == nullptr) {
            return res;
        }
        std::vector<server_prefix_borrow_ckpt>         cand;
        std::vector<const common_prompt_checkpoint *> cand_ptr;
        int i_picked = -1;
        for (const auto & c : list) {
            server_prefix_borrow_ckpt v;
            v.n_tokens   = c.n_tokens;
            v.pos_min    = c.pos_min;
            v.pos_max    = c.pos_max;
            // the cheap range test first (only checkpoints below the resume point can move), the device-side
            // reachability test last, as in the borrow
            v.restorable = c.n_tokens > 1 && c.n_tokens < picked->n_tokens && c.pos_max <= picked->pos_max &&
                    !c.data_tgt.empty() && (!ckpt_needs_dft() || !c.data_dft.empty()) &&
                    (donor_seq < 0 || (llama_sj_kvarn_ckpt_sealed_end(c.data_tgt.data(), c.data_tgt.size(), nullptr) < 0 &&
                                       sj_kvarn_ckpt_reachable(donor_seq, c)));
            if (&c == picked) {
                i_picked = (int) cand.size();
            }
            cand.push_back(v);
            cand_ptr.push_back(&c);
        }
        for (const int i : server_prefix_xfer_pick(cand, i_picked, server_prefix_xfer_ckpts())) {
            const size_t n = cand_ptr[i]->size() + sizeof(common_prompt_checkpoint) + 2 * sizeof(void *);
            if (n > SIZE_MAX - bytes) {
                break;
            }
            bytes += n;
            res.push_back(cand_ptr[i]);
        }
        return res;
    }

    // [XFER] the reservation was sized from the sources' size(); the cache counts what the slot's copies really hold
    // (capacity + list node under fit_ram). Make room for the difference, so --cache-ram sees the same number.
    void xfer_reserve_held(const server_slot & receiver, size_t reserved, size_t reserved_ckpts) {
        if (!prompt_cache) {
            return;
        }
        const size_t held = prompt_cache->checkpoints_ram(receiver.prompt.checkpoints);
        if (held > reserved_ckpts && held - reserved_ckpts <= SIZE_MAX - reserved) {
            const bool ok = prompt_cache->reserve_ram(reserved + (held - reserved_ckpts));
            SLT_DBG(receiver, "checkpoint transfer: copies hold %zu bytes, %zu reserved; room for the difference %s\n",
                    held, reserved_ckpts, ok ? "made" : "not found");
        }
    }

    // "a,b,c": the token counts of checkpoints, for the engage lines (a gate reads them to prove which one was used)
    static std::string ckpt_tokens_str(const std::vector<const common_prompt_checkpoint *> & list) {
        std::string res;
        for (const auto * c : list) {
            res += (res.empty() ? "" : ",") + std::to_string(c->n_tokens);
        }
        return res;
    }

    // [PFX-FORK] LLAMA_CACHE_BORROW_FORK=N (default off, needs LLAMA_CACHE_BORROW=1). `similar` is the idle slot the
    // LCP rule picked for `task`. When the task would cut at least N tokens off it, try an empty idle slot instead:
    // borrow the shared prefix there (the usual borrow, any live donor) and return that slot. nullptr = keep `similar`:
    // no empty slot, no borrow, or a borrow that resumes earlier than `similar` itself could (then it is undone).
    server_slot * borrow_fork_slot(server_slot & similar, const server_task & task) {
        const size_t n_have = similar.prompt.tokens.size();
        const size_t lcp    = similar.prompt.tokens.get_common_prefix(task.tokens);
        if (borrow_prefix_blocked() != nullptr || lcp > n_have || n_have - lcp < server_prefix_borrow_fork_tail()) {
            return nullptr;
        }
        server_slot * fresh = nullptr;
        for (auto & s : slots) {
            if (&s != &similar && !s.is_processing() && !s.ctx_shared && s.prompt.tokens.empty() &&
                    (fresh == nullptr || s.t_last_used < fresh->t_last_used)) {
                fresh = &s;
            }
        }
        if (fresh == nullptr) {
            return nullptr;
        }
        const uint64_t n_before = server_prefix_borrow_stats().engaged;
        borrow_prompt_prefix(*fresh, task);
        if (server_prefix_borrow_stats().engaged == n_before) {
            return nullptr; // nothing borrowed (the slot is still empty)
        }
        const size_t n_own = eval_cache_slot_reuse(similar, task.tokens);
        if (fresh->prompt.tokens.size() < n_own) {
            SLT_INF(*fresh, "prefix fork undone: the borrow resumes at %zu tokens, slot %d itself at %zu\n",
                    fresh->prompt.tokens.size(), similar.id, n_own);
            fresh->prompt_clear();
            return nullptr;
        }
        std::vector<const common_prompt_checkpoint *> below; // what slot `similar` could hand over next (same line with and without the transfer)
        for (const auto & c : similar.prompt.checkpoints) {
            if (c.n_tokens > 1 && (size_t) c.n_tokens < fresh->prompt.tokens.size()) {
                below.push_back(&c);
            }
        }
        SLT_INF(*fresh, "prefix fork ENGAGED: took the request instead of slot %d, which keeps its %zu tokens (%zu after the shared prefix); its checkpoints below the borrowed %zu tokens: [%s]\n",
                similar.id, n_have, n_have - lcp, fresh->prompt.tokens.size(), ckpt_tokens_str(below).c_str());
        return fresh;
    }

    // [RADIX] LLAMA_CACHE_RADIX_SHARE=1 (default off, needs LLAMA_CACHE_RADIX=1). `receiver` is the idle slot picked for
    // `task`; its previous content has just been offered to the prompt cache. When a text-only RAM entry computed with
    // the same adapter scales lets the slot resume deeper into the prompt than its own content does, restore a COPY
    // of that entry (state, tokens, the one checkpoint to resume at). The slot is then in the state an ordinary cache
    // load of an entry with a thinned checkpoint list leaves, and STARTED takes its normal path: restore the checkpoint,
    // cut the tail, read the rest. The entry is not consumed. Any failure leaves `receiver` empty (full read).
    void radix_share_prefix(server_slot & receiver, const server_task & task) {
        if (!prompt_cache || receiver.is_processing() || task.type != SERVER_TASK_TYPE_COMPLETION || !task.params.cache_prompt ||
                task.is_child() || task.is_stateless() || task.tokens.has_media() ||
                ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO ||
                !params_base.slot_ctx.empty()) { // --slot-ctx: a slot's room is sized to its task, not to a whole cached chat (as the borrow)
            return;
        }
        const bool   cut_anywhere = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && n_swa == 0;
        const size_t have         = eval_cache_slot_reuse(receiver, task.tokens);
        // [CKPTASYNC] checkpoint bytes of an async save must have landed before they are copied
        llama_state_seq_flush(ctx_tgt);
        if (ctx_dft) {
            llama_state_seq_flush(ctx_dft);
        }
        const common_prompt_checkpoint * checkpoint = nullptr;
        size_t depth = 0;
        const server_prompt_cache_state * entry = prompt_cache->share_pick(task.tokens, have, server_prefix_radix_share_min(),
                cut_anywhere, ckpt_needs_dft(), receiver.n_ctx_cap, checkpoint, depth, resolve_task_loop_passes(task.params));
        if (entry == nullptr) {
            return;
        }
        if (params_base.sj_kvarn_bits_k > 0 || params_base.sj_kvarn_bits_v > 0 || params_base.speculative.draft.sj_kvarn) {
            // [W-REC-5 F2] SJ-KVaRN: a cut further below the entry's end than the staging ring still holds reopens only
            // what the ring has, so the re-prefill would not be bit-identical to a cold one (identink KLD 0.001-0.005).
            // This holds with or without a checkpoint: on hybrid / iSWA models (Inkling) share_pick always returns one,
            // but it carries only the recurrent / SWA state and the SJ-KVaRN attention cache is still cut to `depth`.
            // Whether a cut below the end is still exact depends on the ring cap, group size, adaptive tail and each
            // context's n_ubatch (kv-cache side), which the server cannot see, and a picked checkpoint does not say
            // whether it is an exact one, so any cut below the entry end is skipped.
            // Skipping is lossless: the slot reads the prompt from its own content instead.
            const size_t allow = 0;
            const size_t n_ent = entry->prompt.tokens.size();
            const size_t dist  = n_ent > depth ? n_ent - depth : 0;
            if (dist > allow) {
                SLT_INF(receiver, "prefix share skipped: SJ-KVaRN cut %zu tokens below the entry end (> %zu allowed), not exact\n",
                        dist, allow);
                return;
            }
        }
        const auto requested_lora = task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
        const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
        const auto & scales = entry->prompt.lora_scales;
        bool lora_ok = scales.size() == requested_lora.size();
        for (size_t i = 0; lora_ok && i < scales.size(); ++i) {
            lora_ok = scales[i] == requested_lora[i].scale;
        }
        const bool loop_ok = entry->prompt.loop_passes <= 0 || entry->prompt.loop_passes == req_loop_passes;
        size_t need = 0;
        if (!lora_ok || !loop_ok || !server_prefix_borrow_bytes(checkpoint ? checkpoint->size() : 0, sizeof(common_prompt_checkpoint) + 2 * sizeof(void *),
                    entry->prompt.tokens.size(), sizeof(llama_token), need) ||
                !prompt_cache->reserve_ram(need) || !prompt_cache->holds(entry)) {
            SLT_INF(receiver, "prefix share skipped: %s (%zu tokens in a cache entry)\n",
                    !lora_ok ? "the entry was computed with other adapter scales" :
                    !loop_ok ? "the entry was computed with a different loop pass count" :
                               "no host RAM for the copy", depth);
            return;
        }
        // [XFER] further checkpoints of the cached conversation, when asked for and when their copies fit too
        size_t xfer_bytes = 0;
        auto xfer = xfer_checkpoints(entry->prompt.checkpoints, checkpoint, -1, xfer_bytes);
        if (!xfer.empty() && (xfer_bytes > SIZE_MAX - need || !prompt_cache->reserve_ram(need + xfer_bytes))) {
            xfer.clear();
        }
        if (!prompt_cache->holds(entry)) {
            return; // making room evicted the entry itself
        }
        auto & counts = server_prefix_radix_stats();
        const int64_t t_start  = ggml_time_us();
        const size_t  n_entry  = entry->prompt.tokens.size();
        const size_t  n_bytes  = entry->data.size();
        const bool    has_dft  = !entry->data.drft.empty();
        try {
            server_prompt shared;
            shared.tokens      = entry->prompt.tokens.clone();
            shared.lora_scales = scales;
            shared.loop_passes = entry->prompt.loop_passes > 0 ? entry->prompt.loop_passes : req_loop_passes;
            for (const auto * c : xfer) { // [XFER]
                shared.checkpoints.push_back(*c);
            }
            if (checkpoint) {
                shared.checkpoints.push_back(*checkpoint);
            }
            // [RADIX-PFX] LLAMA_CACHE_RADIX_SHARE_PREFIX=1: a share that resumes by a cut places only the cells below
            // the resume point. The slot keeps the entry's whole token list unless BOTH contexts really stopped there
            // (an SJ-KVaRN, recurrent or mirrored cache restores whole; then the usual cut follows, as without the flag)
            const llama_pos pos_end = server_prefix_radix_share_prefix() && checkpoint == nullptr && depth < n_entry ? (llama_pos) depth : 0;
            receiver.eval_cache_restored = false;
            receiver.prompt_clear();
            if (!receiver.prompt_share(*prompt_cache, entry, pos_end)) {
                throw std::runtime_error("cannot restore the cached state");
            }
            receiver.prompt = std::move(shared);
            receiver.lora   = requested_lora;
            receiver.loop_passes = receiver.prompt.loop_passes;
            // the transfer line is built before the top-up below: that may evict the entry the listed checkpoints live in
            const std::string xfer_at = xfer.empty() ? std::string() : ckpt_tokens_str(xfer);
            if (!xfer.empty()) {
                xfer_reserve_held(receiver, need + xfer_bytes,
                        xfer_bytes + (checkpoint ? checkpoint->size() + sizeof(common_prompt_checkpoint) + 2 * sizeof(void *) : 0));
            }
            if (pos_end > 0) {
                const bool lim_tgt = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), receiver.id) < pos_end;
                const bool lim_dft = (ctx_dft && has_dft) ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), receiver.id) < pos_end : lim_tgt;
                if (lim_tgt != lim_dft) {
                    // the slot's tokens would no longer describe both contexts: give up (full read)
                    throw std::runtime_error("only one context stopped at the resume point");
                }
                if (lim_tgt) {
                    receiver.prompt.tokens.keep_first(depth);
                    SLT_INF(receiver, "prefix share prefix-only restore ENGAGED: %zu of %zu cached tokens placed\n", depth, n_entry);
                }
            }
            counts.engaged += 1;
            counts.tokens  += depth;
            SLT_INF(receiver, "prefix share ENGAGED: resume at %zu tokens from a cached prompt of %zu tokens (%s; slot had %zu; state copy %.1f MiB in %.1f ms; total %llu shares, %llu tokens, %llu failed)\n",
                    depth, n_entry, checkpoint ? "checkpoint" : "cut", have, n_bytes / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
                    (unsigned long long) counts.engaged, (unsigned long long) counts.tokens, (unsigned long long) counts.failed);
            if (!xfer.empty()) {
                SLT_INF(receiver, "checkpoint transfer ENGAGED: %zu further checkpoints (%.1f MiB, at tokens [%s]) came with the shared prefix of a cached prompt\n",
                        xfer.size(), xfer_bytes / (1024.0 * 1024.0), xfer_at.c_str());
            }
        } catch (const std::exception & err) {
            counts.failed += 1;
            SLT_WRN(receiver, "prefix share failed: %s; reading the full prompt\n", err.what());
            receiver.prompt_clear();
        }
    }

    // [EVALFLAG] the number of prompt tokens the slot can keep for `tokens` without the eval cache: the common
    // prefix when the prompt continues the slot's content, else (memory that cannot be cut, e.g. recurrent state)
    // the newest checkpoint inside the common prefix
    size_t eval_cache_slot_reuse(const server_slot & slot, const server_tokens & tokens) const {
        const size_t lcp = slot.prompt.tokens.get_common_prefix(tokens);
        if (lcp == 0 || lcp == (size_t) slot.prompt.n_tokens() || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            return lcp;
        }
        size_t best = 0;
        for (const auto & c : slot.prompt.checkpoints) {
            if (c.pos_max < (llama_pos) lcp) {
                best = std::max(best, (size_t) c.n_tokens);
            }
        }
        return best;
    }

    // [EVALFLAG] restore the longest eval-cache entry that is a prefix of the task's prompt into the slot, when it
    // covers more than the slot can already reuse. The slot's previous content goes to the prompt cache first.
    void eval_cache_load(server_slot & slot, const server_task & task) {
        const size_t have = eval_cache_slot_reuse(slot, task.tokens);
        const bool fit_ram = params_base.fit_params || params_base.fit_ram_only;
        uint64_t total_ram = 0, available_ram = 0;
        if (fit_ram) {
            common_host_memory(total_ram, available_ram);
        }
        const uint64_t record_budget = common_fit_eval_cache_load_bytes(available_ram, fit_ram, task.tokens.size());
        if (record_budget == 0) {
            SRV_WRN("slot %d: eval cache: restore token buffer exceeds the current RAM fit budget; using fresh prefill\n", slot.id);
            return;
        }
        const llama_tokens & tokens = task.tokens.get_tokens();
        const size_t n_prompt_tokens = tokens.size() - std::count(tokens.begin(), tokens.end(), LLAMA_TOKEN_NULL);
        const int idx = eval_cache->find(tokens, have);
        if (idx < 0) {
            return;
        }
        const server_eval_cache_entry & e = eval_cache->entries[idx];
        if (slot.n_ctx_cap > 0 && e.tokens.size() > (size_t) slot.n_ctx_cap) {
            return; // --slot-ctx: larger than this slot's reserved context
        }

        const int64_t t_start = ggml_time_us();

        server_eval_cache_record rec;
        std::string err;
        if (!eval_cache->read_header(e.id, rec, err, record_budget)) {
            SRV_WRN("slot %d: eval cache: entry %s unusable: %s\n", slot.id, e.id.c_str(), err.c_str());
            return;
        }
        if (rec.tokens != e.tokens || rec.has_dft != e.has_dft || e.has_dft != (ctx_dft != nullptr)) {
            SRV_WRN("slot %d: eval cache: entry %s does not match its index record, skipped\n", slot.id, e.id.c_str());
            return;
        }

        if (prompt_cache && !slot.prompt.tokens.empty()) {
            slot.prompt_save(*prompt_cache);
            prompt_cache->update();
        }
        slot.prompt_clear();

        auto load_file = [&](llama_context * ctx, const std::string & path) {
            llama_tokens tmp(e.tokens.size());
            size_t n = 0;
            const size_t nread = llama_state_seq_load_file_ext(ctx, path.c_str(), slot.id, tmp.data(), tmp.size(), &n,
                    LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT);
            return nread > 0 && n == e.tokens.size() && tmp == e.tokens;
        };

        bool ok = load_file(ctx_tgt, eval_cache->path_tgt(e.id));
        if (ok && e.has_dft) {
            ok = ctx_dft != nullptr && load_file(ctx_dft, eval_cache->path_dft(e.id));
        }
        if (ok) {
            ok = common_speculative_restore_state(spec.get(), slot.id, rec.spec);
        }
        if (!ok) {
            SRV_ERR("slot %d: eval cache: failed to restore entry %s, processing the prompt without it\n", slot.id, e.id.c_str());
            slot.prompt_clear();
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            }
            return;
        }

        // the slot's projector flag, as at slot init: a later image request pushes media chunks onto these tokens
        slot.prompt.tokens = server_tokens(std::move(rec.tokens), slot.mctx != nullptr);
        slot.note_kv_state();
        slot.eval_cache_restored = true;
        slot.loop_passes = loop_passes_default;
        slot.prompt.loop_passes = loop_passes_default;
        slot.loop_guard = {};
        slot.prompt.checkpoints = std::move(rec.checkpoints);
        // the restored checkpoints belong to this prompt: treat them like checkpoints this task created
        for (auto & c : slot.prompt.checkpoints) {
            c.id_task = task.id;
        }

        n_eval_cache_hits++;
        n_eval_cache_tokens += e.tokens.size();

        SRV_INF("slot %d: eval cache: restored entry %s, %zu of %zu prompt tokens (slot could reuse %zu), %.3f MiB in %.2f ms\n",
                slot.id, e.id.c_str(), e.tokens.size(), n_prompt_tokens, have, e.bytes / (1024.0*1024.0), (ggml_time_us() - t_start) / 1000.0);
    }

    // [EVALFLAG] builder: store the slot's state (the first n_tokens prompt tokens, already decoded) as an entry
    bool eval_cache_save(server_slot & slot, int64_t n_tokens) {
        const int64_t t_start = ggml_time_us();

        const size_t spec_bytes = common_speculative_get_state_size(spec.get(), slot.id);
        const bool fit_ram = params_base.fit_params || params_base.fit_ram_only;
        uint64_t total_ram = 0, available_ram = 0;
        if (fit_ram) {
            common_host_memory(total_ram, available_ram);
        }
        if (n_tokens < 0 || uint64_t(n_tokens) > slot.prompt.tokens.size() || spec_bytes == SIZE_MAX ||
                !common_fit_eval_cache_save_fits(available_ram, fit_ram, uint64_t(n_tokens), spec_bytes)) {
            SLT_ERR(slot, "%s", "eval cache: entry was not saved because its temporary copies exceed the current RAM fit budget or its size is invalid\n");
            return false;
        }

        llama_tokens tokens = slot.prompt.tokens.get_text_tokens(size_t(n_tokens));
        if (uint64_t(n_tokens) > tokens.size()) {
            SLT_ERR(slot, "%s", "eval cache: entry has fewer text tokens than requested\n");
            return false;
        }
        tokens.resize(n_tokens);

        static const bool lean = common_get_env("LLAMA_EVAL_CACHE_LEAN") == "1";
        const std::list<common_prompt_checkpoint> empty_checkpoints;
        const auto & checkpoints = lean ? empty_checkpoints : slot.prompt.checkpoints;
        const size_t n_checkpoints = std::count_if(checkpoints.begin(), checkpoints.end(),
                [n_tokens](const common_prompt_checkpoint & c) { return c.n_tokens <= n_tokens; });
        std::vector<uint8_t> spec_state;
        common_speculative_get_state(spec.get(), slot.id, spec_state);
        if (spec_state.size() != spec_bytes) {
            SLT_ERR(slot, "%s", "eval cache: speculative state size changed during save\n");
            return false;
        }
        if (fit_ram) {
            common_host_memory(total_ram, available_ram);
        }
        const uint64_t index_budget = common_fit_eval_cache_ram_bytes(available_ram, fit_ram);
        std::string err;
        if (!eval_cache->can_add(tokens, checkpoints, spec_state.size(), err, n_tokens, index_budget)) {
            SLT_ERR(slot, "eval cache: failed to add entry: %s\n", err.c_str());
            return false;
        }

        const std::string id   = server_eval_cache::entry_id(tokens);
        const std::string ptgt = eval_cache->path_tgt(id);
        const std::string pdft = eval_cache->path_dft(id);

        // the state files go to temp names first; the header written by add() makes the entry visible
        if (llama_state_seq_save_file_ext(ctx_tgt, (ptgt + ".tmp").c_str(), slot.id, tokens.data(), tokens.size(),
                    LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == 0) {
            SLT_ERR(slot, "eval cache: failed to write %s\n", ptgt.c_str());
            return false;
        }
        const bool has_dft = ctx_dft != nullptr;
        if (has_dft && llama_state_seq_save_file_ext(ctx_dft, (pdft + ".tmp").c_str(), slot.id, tokens.data(), tokens.size(),
                    LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) == 0) {
            SLT_ERR(slot, "eval cache: failed to write %s\n", pdft.c_str());
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(ptgt + ".tmp", ptgt, ec);
        if (!ec && has_dft) {
            std::filesystem::rename(pdft + ".tmp", pdft, ec);
        }
        if (ec) {
            SLT_ERR(slot, "eval cache: cannot rename state files: %s\n", ec.message().c_str());
            return false;
        }

        std::string out_id;
        if (!eval_cache->add(tokens, checkpoints, spec_state, has_dft, out_id, err, n_tokens, index_budget)) {
            SLT_ERR(slot, "eval cache: failed to add entry: %s\n", err.c_str());
            return false;
        }

        uint64_t bytes = 0;
        for (const auto & e : eval_cache->entries) {
            if (e.id == out_id) {
                bytes = e.bytes;
            }
        }
        SLT_INF(slot, "eval cache: stored entry %s, %" PRId64 " tokens, %zu checkpoints, %.3f MiB in %.2f ms\n",
                out_id.c_str(), n_tokens, n_checkpoints, bytes / (1024.0*1024.0), (ggml_time_us() - t_start) / 1000.0);
        return true;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        // [PARK] MEGAK3-PARK policy B: under KV pool pressure the least recently used idle slot parks its
        // conversation in the pinned pool before it is cleared (flag off: the purge below, unchanged)
        if (park_pool && server_park_idle_enabled()) {
            server_slot * pick = nullptr;
            for (auto & slot : slots) {
                if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                    continue;
                }
                if (!params_base.slot_ctx.empty() && !slot.ctx_shared &&
                        (slot_ctx_share_budget > 0 || (slot.n_ctx == n_ctx_slot() && n_ctx_slot_min() < n_ctx_slot()))) {
                    continue; // --slot-ctx reserved slot: never cleared (as below)
                }
                if (pick == nullptr || slot.t_last_used < pick->t_last_used) {
                    pick = &slot;
                }
            }
            if (pick != nullptr) {
                bool covered = false;
                const uint64_t uid = pick->park_save(*park_pool, prompt_cache.get(), "idle slot under KV pool pressure", &covered);
                if (uid != 0 || covered) {
                    park_pool->n_idle_park++;
                    SRV_WRN("parked idle slot %d (%zu tokens) to make KV room\n", pick->id, pick->prompt.tokens.size());
                    pick->prompt_clear();
                    return true;
                }
            }
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                if (!params_base.slot_ctx.empty() && !slot.ctx_shared &&
                        (slot_ctx_share_budget > 0 || (slot.n_ctx == n_ctx_slot() && n_ctx_slot_min() < n_ctx_slot()))) {
                    // --slot-ctx: the largest-cap slot holds the long conversation; never purge it to make room
                    SRV_WRN("--slot-ctx: KV pool full, NOT purging reserved slot %d (cap %d, %zu tokens)\n",
                            slot.id, slot.n_ctx, slot.prompt.tokens.size());
                    continue;
                }
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        keep_warm_stop();

        // fork (ELASTICMEM): N7 admission plugs in here (LLAMA_ADMIT_WAIT_MS -> 503); N7's /slots capacity hint
        // (SERVER_TASK_TYPE_SLOT_GET) must report guar_i - held_i per slot so a retrying client knows what fits (B3).
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.clear();
                    slot.n_prompt_prev = 0; // fork (ELASTICMEM): LoRA change invalidates prior conversation
                    slot.bump_prompt_state();
                } else {
                    SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        // Resolve per-request dynamic loop-adapter pass count (Issue #182).
        // Changing loop pass count invalidates any KV/recurrent state computed at another pass depth.
        {
            const int32_t req_loop_passes = resolve_task_loop_passes(task.params);
            task.params.loop_passes = req_loop_passes;
            if (slot.loop_passes != req_loop_passes) {
                if (!slot.prompt.tokens.empty()) {
                    SLT_INF(slot, "clearing slot cache for loop_passes change (%d -> %d)\n",
                            slot.loop_passes, req_loop_passes);
                    slot.prompt_clear();
                    slot.n_prompt_prev = 0;
                    slot.bump_prompt_state();
                }
                slot.loop_passes = req_loop_passes;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            if (slot.tts.ctx.set_input(task.tts_inp.get()) != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            // served-distribution calibration gate: reads the verify row the sampler used, full or GPU top-K candidates, so it
            // changes no verify path; a row the host never sees (backend-drawn token, GPU greedy verify) is counted as no_logits
            slot.pit_on = task.params.pit;
            slot.pit_active = false;
            slot.pit_note.clear();
            slot.pit_smpl.reset();
            slot.pit_log.clear();
            slot.pit_forced = false;
            slot.pit_rows_full = slot.pit_rows_topk = 0;
            if (slot.pit_on) {
                if (!server_pit_enabled()) {
                    slot.pit_note = "not computed: the server was not started with LLAMA_SERVER_PIT=1";
                } else if (task.params.sampling.temp <= 0.0f) {
                    slot.pit_note = "not computed: temperature 0 is greedy, there is no distribution draw to test";
                } else {
                    try {
                        common_params_sampling shadow_params = task.params.sampling;
                        slot.pit_smpl.reset(common_sampler_init(model_tgt, shadow_params));
                    } catch (std::exception & e) {
                        slot.pit_note = std::string("not computed: could not build the sampler chain: ") + e.what();
                    }
                    std::string why;
                    if (slot.pit_smpl && !common_sampler_pit_supported(slot.pit_smpl.get(), &why)) {
                        slot.pit_note = "not computed: " + why;
                        slot.pit_smpl.reset();
                    }
                    if (slot.pit_smpl) {
                        slot.pit_active = true;
                        const uint32_t pit_seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                            ? std::random_device{}() : task.params.sampling.seed;
                        slot.pit_rng.seed(((uint64_t) pit_seed << 32) ^ 0x7069745f76616c75ULL);
                        slot.pit_note = "distribution = softmax of the logits of the candidates that survive the request's sampler chain "
                            "(" + common_sampler_print(slot.pit_smpl.get()) + "), taken from the target model's own verify row at the "
                            "position the token was emitted from; token order = probability descending, ties by lower token id; "
                            "u = C + v*p with v ~ U(0,1). LIMIT: the reference is the server's own verify row (same logits the sampler used), so "
                            "this tests the sampling / acceptance pipeline given the rows; it cannot see a wrong row (a numerics or kernel bug in the "
                            "verify batch). Tokens after a forced think-block close are excluded (status 6).";
                    }
                }
            }
            const bool need_pre_sample_logits = (task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs);

            bool use_backend_sampling = true;

            use_backend_sampling &= task.params.sampling.backend_sampling;

            llama_sampler * speculative_sampler = nullptr;
            bool speculative_sampled = false;
            const bool tool_gpu = llama_sampler_tool_gpu_enabled();
            const bool pen_linear_ok = !spec_tree1seq && !spec_q4s_tree && !common_speculative_verify_prestage_enabled();
            const bool slot_has_pen = task.params.sampling.penalty_last_n != 0 &&
                    (task.params.sampling.penalty_repeat != 1.0f ||
                     task.params.sampling.penalty_freq   != 0.0f ||
                     task.params.sampling.penalty_present != 0.0f);
            // Auto-guard table-enabled LLAMA_MTP_GPU_VERIFY when auto-fit expands context past 160K
            // or on <24 GB cards (user-explicit LLAMA_MTP_GPU_VERIFY=1/greedy still overrides).
            bool gpu_verify_ok = server_mtp_gpu_verify_enabled();
            if (gpu_verify_ok && !common_arch_defaults_env_is_user("LLAMA_MTP_GPU_VERIFY")) {
                const uint32_t n_ctx_cur = ctx_tgt ? llama_n_ctx(ctx_tgt) : 0;
                const size_t min_mib = common_arch_min_gpu_total_mib(params_base);
                if (n_ctx_cur > 163840 || (min_mib > 0 && min_mib < 23552)) {
                    gpu_verify_ok = false;
                    static std::atomic<bool> logged_gv_guard{false};
                    if (!logged_gv_guard.exchange(true)) {
                        SRV_INF("auto LLAMA_MTP_GPU_VERIFY skipped for n_ctx=%u / min_gpu=%zu MiB (set LLAMA_MTP_GPU_VERIFY=1 explicitly to override)\n",
                                n_ctx_cur, min_mib);
                    }
                }
            }
            // Multi-row backend verify exports post-truncation target probabilities (sampled_backend_has_probs),
            // so both exact and mode-biased (spec_lossy / --spec-mb-mtp) p/q verification run on CPU while
            // supplying GPU verify IDs and distributions to LLAMA_MTP_DRAFT_AHEAD.
            if (slot.can_speculate() && (!slot_has_pen || pen_linear_ok) &&
                    (gpu_verify_ok || (tool_gpu && server_mtp_topk_verify_enabled()))) {
                speculative_sampler = common_sampler_get_greedy_backend(slot.smpl.get(), model_tgt);
                if (!speculative_sampler && gpu_verify_ok && server_mtp_gpu_verify_sampled_enabled()) {
                    speculative_sampler = common_sampler_get_backend_verify(slot.smpl.get());
                    speculative_sampled  = speculative_sampler != nullptr;
                }
                if (!speculative_sampler && gpu_verify_ok) {
                    SLT_INF(slot, "%s", "GPU verification ineligible for sampler settings; using CPU verification\n");
                }
            }
            bool speculative_topk = false;
            if (slot.can_speculate() && !speculative_sampler && server_mtp_topk_verify_enabled() &&
                    (!slot_has_pen || pen_linear_ok)) {
                speculative_sampler = common_sampler_get_topk_backend(slot.smpl.get(), model_tgt);
                speculative_topk = speculative_sampler != nullptr;
            }
            // [TOPK-PLAIN] + [V082-TOOLSAMP]: no draft -> card-side greedy / top-K candidate download for plain steps
            // when LLAMA_TOPK_PLAIN=1 OR when tool-GPU features (grammar / rbudget / penalties) or multi-user are active.
            if (!slot.can_speculate() && !use_backend_sampling && !need_pre_sample_logits &&
                    (server_topk_plain_enabled() ||
                     (tool_gpu && (common_sampler_has_tool_gpu_features(slot.smpl.get()) || params_base.n_parallel > 1)))) {
                if (tool_gpu) {
                    speculative_sampler = common_sampler_get_greedy_backend(slot.smpl.get(), model_tgt);
                }
                if (!speculative_sampler) {
                    speculative_sampler = common_sampler_get_topk_backend(slot.smpl.get(), model_tgt);
                    speculative_topk = speculative_sampler != nullptr;
                }
            }
            use_backend_sampling &= !slot.can_speculate();
            use_backend_sampling |= speculative_sampler != nullptr;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // LLAMA_RTB_HASHSAMPLE=1 (test mode): every target token comes from the CPU chain's keyed draw, verified by
            // id match, so spec on and off emit the same ids
            if (common_sampler_rtb_hash_enabled()) {
                speculative_sampler  = nullptr;
                use_backend_sampling = false;
            }

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            slot.spec_topk_rearm_eligible      = false;
            slot.spec_topk_dropped_for_think   = false;
            slot.spec_topk_rearmed_for_rbudget = false;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                bool enabled = llama_set_sampler(ctx_tgt, slot.id,
                        speculative_sampler ? speculative_sampler : common_sampler_get(slot.smpl.get()));
                const bool rows_ready = !speculative_sampler ? true : (speculative_topk
                        ? common_sampler_topk_backend_ready(slot.smpl.get())
                        : speculative_sampled
                        ? common_sampler_backend_verify_ready(slot.smpl.get())
                        : common_sampler_greedy_backend_ready(slot.smpl.get()));
                if (enabled && !rows_ready) {
                    // part of the chain cannot run on this backend: a verification row block would come back
                    // unsampled, so fall back to CPU verification with a chain that was never offloaded
                    llama_set_sampler(ctx_tgt, slot.id, nullptr);
                    slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
                    enabled = false;
                }
                // [Q4S-WIN] Guard against tearing down [moe-cache]: mid-request llama_set_sampler() sets
                // sched_need_reserve=true and destroys active MoE cache tables (missjoin final).
                slot.spec_topk_rearm_eligible = enabled && speculative_topk && (llama_moe_cache_decode_capacity(ctx_tgt) == 0);
                if (speculative_sampler) {
                    if (!slot.can_speculate()) {
                        SLT_INF(slot, "TOPK-PLAIN: top-K candidate download %s\n", enabled ? "enabled" : "unavailable; using full rows");
                    } else
                    SLT_INF(slot, "GPU %s verification %s\n", speculative_topk ? "top-K candidate" : speculative_sampled ? "sampled" : "greedy",
                            enabled ? "enabled" : "unavailable; using CPU verification");
                }
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.loop_guard = {};
        slot.think_loop_reset();
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;
        slot.answer_reserve = -1;
        slot.think_tracker.reset(slot.smpl
                ? common_reasoning_tracker_init(model_tgt, task.params.sampling, server_think_loop_period() > 0)
                : nullptr);

        slot.sj_kvarn_accepted_end = -1;
        slot.sj_kvarn_idle_pending = false;
        slot.task = std::make_unique<const server_task>(std::move(task));
        if (!slot.task->params.warm) {
            slot.bump_prompt_state();
        }
        slot.t_admit_us = ggml_time_us();
        slot.t_fill_us  = slot.t_admit_us;
        // fork (ELASTICMEM): keep conversation age only when the new prompt extends the cached conversation, not a shared prefix
        const size_t min_cont = std::min<size_t>((size_t) std::max(0, slot.n_prompt_prev), (size_t) slot.prompt.n_tokens());
        const bool keep_kv_age = slot.t_kv_nonempty_us > 0 && min_cont > 0 &&
                slot.task->params.cache_prompt && !slot.task->is_stateless() && !slot.task->is_child() &&
                (slot.task->params.warm || [&]() {
                    const size_t lcp = slot.prompt.tokens.get_common_prefix(slot.task->tokens);
                    return lcp >= min_cont && lcp < slot.task->tokens.size();
                }());
        if (!keep_kv_age) { slot.t_kv_nonempty_us = 0; slot.n_prompt_prev = 0; }
        llama_ple_refresh_prefetch_budget(model_tgt);

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }
        mmproj_rotate_prompt_seq++; // [GH172] one skip log line per launched task

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;
        keep_warm_pending = true;

        if (callback_slot_state && !slot.task->is_child() && !slot.task->is_stateless()) {
            const llama_tokens prompt_toks = slot.task->tokens.get_text_tokens();
            callback_slot_state(replica_id, slot.id, true, &prompt_toks, slot.t_last_used);
        } else if (callback_slot_state) {
            callback_slot_state(replica_id, slot.id, true, nullptr, slot.t_last_used);
        }

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot, bool last_in_group = true) {
        // fork NOCUTOFF: end of generation inside an open think block (no answer yet, no limit hit): emit the end tag
        // instead and let the answer follow. Only the last token of a group is not yet decoded, so only it is swapped
        if (last_in_group && slot.smpl && slot.task->params.sampling.reasoning_answer_reserve != 0 &&
                llama_vocab_is_eog(vocab, result.tok)) {
            llama_sampler * tracker = slot.think_tracker.release();
            if (tracker && common_reasoning_budget_get_state(tracker) == REASONING_BUDGET_COUNTING) {
                llama_set_sampler(slot.ctx_tgt, slot.id, nullptr); // the tracker moves into the chain
                slot.spec_topk_rearmed_for_rbudget = false;
                if (slot.spec_topk_rearm_eligible) {
                    slot.spec_topk_dropped_for_think = true;
                }
            }
            const llama_token tok = common_sampler_reasoning_rescue_eog(slot.smpl.get(), &tracker);
            slot.think_tracker.reset(tracker);
            if (tok != LLAMA_TOKEN_NULL) {
                SLT_INF(slot, "answer reserve: end of generation inside the think block, closing it, n_gen = %d\n", (int) slot.stats.n_gen);
                result.tok          = tok;
                const bool special = params_base.special || slot.task->params.sampling.preserved_tokens.count(tok) > 0;
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, tok, special);
                result.probs.clear();
                // result.pit stays: the end-of-generation token was drawn from the chain, this entry is its value
            }
        }

        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        // Keep token bytes apart from text buffered for UTF-8 and stop strings.
        slot.add_token(result);
        if (slot.pit_active) {
            slot.pit_log.push_back(result.pit);
        }
        slot.sampled = result.tok;
        if (slot.think_tracker) {
            llama_sampler_accept(slot.think_tracker.get(), result.tok);
        }

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.receipt) {
            slot.stats.receipt_add(result.tok);
        }
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        const auto & tp = slot.task->params;
        bool looped = tp.loop_guard && slot.loop_guard.accept(result.tok, tp.loop_guard_reps, params_base.loop_guard_span);

        // thinking-loop guard (LLAMA_SERVER_THINK_LOOP_CLOSE=N, default 256, 0 = off): N repeats of one token
        // inside an open think block close the block (the end tag is forced) so the answer still gets written,
        // instead of the loop burning the budget or the repeat stop ending the reply with no answer. While it is
        // on, the repeat stop above ignores a one-token run inside the think block and leaves it to this guard.
        // LLAMA_SERVER_THINK_LOOP_PERIOD=R (unset or 0 = off) does the same for a span of 2..16 tokens repeated R times
        // back to back (stretch >= max(R * period, 128) tokens); while it is on, the repeat stop leaves runs of those
        // periods inside the think block to it.
        const int32_t think_loop_n = server_think_loop_close();
        const int32_t think_loop_r = server_think_loop_period();
        if ((think_loop_n > 0 || think_loop_r > 0) && slot.smpl) {
            const bool in_think = common_sampler_reasoning_in_think(slot.smpl.get(), slot.think_tracker.get());
            if (!in_think) {
                slot.think_loop_reset();
            } else {
                bool    fire   = false;
                int32_t period = 0;
                slot.think_run_n   = result.tok == slot.think_run_tok ? slot.think_run_n + 1 : 1;
                slot.think_run_tok = result.tok;
                if (think_loop_n > 0) {
                    if (looped && slot.loop_guard.period == 1) {
                        looped = false;
                    }
                    if (slot.think_run_n >= think_loop_n) {
                        fire = true; period = 1;
                    }
                }
                if (think_loop_r > 0) {
                    const int32_t n = slot.think_hist_n;
                    for (int p = 2; p <= THINK_LOOP_PERIOD_MAX; ++p) {
                        auto & m = slot.think_match[p];
                        m = n >= p && result.tok == slot.think_hist[(n - p) % THINK_LOOP_PERIOD_MAX] ? m + 1 : 0;
                        // a constant run has primitive period 1 and is left to LLAMA_SERVER_THINK_LOOP_CLOSE
                        if (!fire && slot.think_run_n < p &&
                                int64_t(m) + p >= std::max<int64_t>(int64_t(think_loop_r) * p, THINK_LOOP_PERIOD_MIN_RUN)) {
                            fire = true; period = p;
                        }
                    }
                    slot.think_hist[n % THINK_LOOP_PERIOD_MAX] = result.tok;
                    slot.think_hist_n = n + 1 == 2 * THINK_LOOP_PERIOD_MAX * 1024 ? THINK_LOOP_PERIOD_MAX : n + 1;
                    if (looped && slot.loop_guard.period >= 2 && slot.loop_guard.period <= THINK_LOOP_PERIOD_MAX) {
                        looped = false;
                    }
                }
                // only the last token of a group is not yet decoded, so the block is closed only there
                if (last_in_group && fire) {
                    llama_sampler * tracker = slot.think_tracker.release();
                    if (tracker && common_reasoning_budget_get_state(tracker) == REASONING_BUDGET_COUNTING) {
                        // the tracker moves into the chain: sampling continues on the CPU from here
                        llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                        slot.spec_topk_rearmed_for_rbudget = false;
                        if (slot.spec_topk_rearm_eligible) {
                            slot.spec_topk_dropped_for_think = true;
                        }
                    }
                    if (common_sampler_reasoning_close(slot.smpl.get(), &tracker)) {
                        SLT_INF(slot, "think loop guard: period %d loop (token %d) in the think block, closing it, n_gen = %d\n",
                                period, result.tok, (int) slot.stats.n_gen);
                        slot.stats.think_loop_closed = true;
                        slot.stats.think_loop_period = period;
                        // period-guard close (period >= 2) always resets loop_guard. The default CLOSE (period 1) path resets it only with
                        // LLAMA_THINK_LOOP_GUARD_RESET=1 (think-loop-guard fix, opt-in until its gate TW-THINKLOOP-GUARD is exercised).
                        static const bool think_close_guard_reset = [] {
                            const char * v = getenv("LLAMA_THINK_LOOP_GUARD_RESET");
                            return v != nullptr && atoi(v) != 0;
                        }();
                        if (period >= 2 || think_close_guard_reset) {
                            slot.loop_guard = {};
                        }
                    }
                    slot.think_tracker.reset(tracker);
                    slot.think_loop_reset();
                }
            }
        }
        if (looped) {
            // Flush pending text on a loop stop without an incomplete UTF-8 suffix.
            slot.generated.truncate(validate_utf8(slot.generated.text));
        }
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (!looped && slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
            } else {
                result.text_to_send = "";
            }

            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            // Send the token ID now; its text waits for a complete character.
            if (slot.task->params.stream) {
                result.text_to_send.clear();
                send_partial_response(slot, result, false);
            }
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        // Accepted groups are already in the prompt; deliver the whole group before checking its final capacity.
        if (last_in_group && !params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx &&
                !slot_ctx_cap_grow(slot, (int64_t) slot.n_ctx + 1)) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // fork NOCUTOFF: close the think block while the answer still has room before max_tokens or a full context
        // (LLAMA_ARG_REASONING_ANSWER_RESERVE / --reasoning-answer-reserve 0 turns it off)
        if (last_in_group && slot.has_next_token && slot.smpl && tp.sampling.reasoning_answer_reserve != 0) {
            int32_t left = slot.n_remaining();
            if (!params_base.ctx_shift) {
                const int32_t ctx_left = slot.n_ctx - slot.prompt.n_tokens() - 1;
                left = left < 0 ? ctx_left : std::min(left, ctx_left);
            }
            if (left >= 0) {
                if (slot.answer_reserve < 0) {
                    slot.answer_reserve = common_answer_reserve(left + slot.stats.n_gen, tp.sampling.reasoning_answer_reserve);
                }
                const int32_t n_forced = (int32_t) tp.sampling.reasoning_budget_forced.size();
                // --slot-ctx cap swap: when the slot cap (not max_tokens) runs out, grow the cap before closing the think block
                if (!params_base.ctx_shift && left <= slot.answer_reserve + n_forced &&
                        (slot.n_remaining() < 0 || slot.n_remaining() > left) && slot_ctx_cap_grow(slot, (int64_t) slot.n_ctx + 1)) {
                    const int32_t ctx_left = slot.n_ctx - slot.prompt.n_tokens() - 1;
                    left = slot.n_remaining() < 0 ? ctx_left : std::min(slot.n_remaining(), ctx_left);
                    slot.answer_reserve = common_answer_reserve(left + slot.stats.n_gen, tp.sampling.reasoning_answer_reserve);
                }
                if (left <= slot.answer_reserve + n_forced) {
                    llama_sampler * tracker = slot.think_tracker.release();
                    if (tracker && common_reasoning_budget_get_state(tracker) == REASONING_BUDGET_COUNTING) {
                        // the tracker moves into the chain: sampling continues on the CPU from here
                        llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                        slot.spec_topk_rearmed_for_rbudget = false;
                        if (slot.spec_topk_rearm_eligible) {
                            slot.spec_topk_dropped_for_think = true;
                        }
                    }
                    if (common_sampler_reasoning_close(slot.smpl.get(), &tracker)) {
                        SLT_INF(slot, "answer reserve: closing the think block, n_gen = %d, left = %d, reserve = %d\n",
                                (int) slot.stats.n_gen, left, slot.answer_reserve);
                        // LLAMA_SERVER_RESERVE_NO_REOPEN (default on): a model that re-opens the think block right
                        // after this close gets closed again and again (open/close loop, then the repeat stop ends
                        // the reply with no answer). Ban the start tag from here so the answer gets written
                        if (server_reserve_no_reopen() && common_sampler_reasoning_block_reopen(slot.smpl.get())) {
                            SLT_INF(slot, "%s", "answer reserve: think block stays closed (no re-open)\n");
                            if (slot.spec_topk_rearm_eligible && !slot.spec_topk_rearmed_for_rbudget) {
                                slot.spec_topk_dropped_for_think = true;
                            }
                        }
                    }
                    slot.think_tracker.reset(tracker);
                }
            }
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        if (looped && slot.stop != STOP_TYPE_WORD && slot.stop != STOP_TYPE_EOS) {
            slot.stop = STOP_TYPE_LOOP;
            slot.has_next_token = false;
            slot.stats.stopped_loop = true;
            slot.stats.loop_period = slot.loop_guard.period;
            slot.stats.loop_repeats = slot.loop_guard.repeats;
            SLT_INF(slot, "stopped loop: period = %d, repeats = %.2f, n_gen = %d\n",
                    slot.loop_guard.period, slot.loop_guard.repeats, (int) slot.stats.n_gen);
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        if (last_in_group && slot.has_next_token && slot.smpl && slot.spec_topk_rearm_eligible && server_q4s_win_topk_rearm_enabled()) {
            std::vector<llama_token> done_bans;
            if (slot.spec_topk_rearmed_for_rbudget) {
                if (!common_sampler_reasoning_done_bans(slot.smpl.get(), done_bans)) {
                    llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                    slot.spec_topk_rearmed_for_rbudget = false;
                    slot.spec_topk_dropped_for_think   = slot.spec_topk_rearm_eligible;
                }
            } else if (slot.spec_topk_dropped_for_think &&
                    common_sampler_reasoning_done_bans(slot.smpl.get(), done_bans)) {
                llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                llama_sampler * topk = common_sampler_rearm_topk_backend(slot.smpl.get(), model_tgt);
                if (topk != nullptr) {
                    const bool enabled = llama_set_sampler(slot.ctx_tgt, slot.id, topk);
                    if (enabled && common_sampler_topk_backend_ready(slot.smpl.get())) {
                        slot.spec_topk_dropped_for_think   = false;
                        slot.spec_topk_rearmed_for_rbudget = true;
                        SLT_INF(slot, "[Q4S-WIN] re-armed GPU top-K backend sampler after think-block close (n_gen = %d, bans = %zu)\n",
                                (int) slot.stats.n_gen, done_bans.size());
                    } else {
                        llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                        slot.spec_topk_dropped_for_think = false;
                    }
                } else {
                    slot.spec_topk_dropped_for_think = false;
                }
            }
        }

        return slot.has_next_token; // continue
    }

    // served-distribution calibration gate: the randomized PIT value of result.tok from the target's verify row `row`.
    // Must run while that row's logits still exist (before the next decode), like populate_token_probs(pre-sampling).
    void populate_pit(server_slot & slot, completion_token_output & result, int row) {
        result.pit = common_pit_value();
        if (!slot.pit_active) {
            return;
        }
        // after a forced think-block close the production sampler carries a reasoning budget: its law is "forced token", not the
        // chain's. The close is decided from history only, so excluding every later token is a stopping time and keeps the rest uniform.
        if (slot.pit_forced || common_sampler_has_rbudget(slot.smpl.get())) {
            slot.pit_forced = true;
            result.pit.status = COMMON_PIT_FORCED;
            return;
        }
        // a token the backend already drew has no distribution on the host
        if (llama_get_sampled_token_ith(slot.ctx_tgt, row) != LLAMA_TOKEN_NULL) {
            result.pit.status = COMMON_PIT_NO_LOGITS;
            return;
        }
        std::string why;
        bool ok;
        int32_t path;
        // llama_get_sampled_candidates_ith never returns null (it falls back to the full-vocab id list), so the row kind is
        // decided by the candidate count: > 0 only when the backend really produced a top-K candidate row for this position
        if (llama_get_sampled_candidates_count_ith(slot.ctx_tgt, row) > 0) {
            const llama_token * cand = llama_get_sampled_candidates_ith(slot.ctx_tgt, row);
            // GPU top-K candidate row: ids + logits as the card returned them; the chain is replayed from the production split point
            const float * sl = llama_get_sampled_logits_ith(slot.ctx_tgt, row);
            const int32_t n = (int32_t) llama_get_sampled_logits_count_ith(slot.ctx_tgt, row);
            if (sl == nullptr || llama_get_sampled_probs_ith(slot.ctx_tgt, row) != nullptr) {
                result.pit.status = COMMON_PIT_NO_LOGITS;
                return;
            }
            ok = common_sampler_pit_dist_topk(slot.pit_smpl.get(), cand, sl, n, slot.pit_ids, slot.pit_w, &why, &slot.pit_cur);
            path = 2;
        } else {
            const float * lg = llama_get_logits_ith(slot.ctx_tgt, row);
            if (lg == nullptr) {
                result.pit.status = COMMON_PIT_NO_LOGITS;
                return;
            }
            ok = common_sampler_pit_dist(slot.pit_smpl.get(), lg, llama_vocab_n_tokens(vocab), slot.pit_ids, slot.pit_w, &why, &slot.pit_cur);
            path = 1;
        }
        if (!ok) {
            result.pit.status = COMMON_PIT_UNSUPPORTED;
            return;
        }
        (path == 1 ? slot.pit_rows_full : slot.pit_rows_topk) += 1;
        const auto it = std::find(slot.pit_ids.begin(), slot.pit_ids.end(), result.tok);
        if (it == slot.pit_ids.end()) {
            result.pit.status = COMMON_PIT_OUT_OF_SUPPORT;
            result.pit.path = path;
            return;
        }
        const double v = std::uniform_real_distribution<double>(0.0, 1.0)(slot.pit_rng);
        result.pit = common_pit_from_cands(slot.pit_w.data(), slot.pit_ids.data(), slot.pit_w.size(), (size_t) (it - slot.pit_ids.begin()), v);
        result.pit.path = path;
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
            const bool special = params_base.special ||
                slot.task->params.sampling.preserved_tokens.count(tkn.tok) != 0;
            res->prob_output.text_to_send = common_token_to_piece(slot.ctx_tgt, tkn.tok, special);
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        slot.draft_vocab_observe_generated();

        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = replica_id >= 0 ? (slot_id_offset + slot.id) : slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->stats.receipt   = slot.task->params.receipt;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        if (slot.pit_on) {
            res->pit_on     = true;
            res->pit_active = slot.pit_active;
            res->pit_note = slot.pit_note;
            res->pit_log  = std::move(slot.pit_log);
            slot.pit_log.clear();
            res->pit_rows_full = slot.pit_rows_full;
            res->pit_rows_topk = slot.pit_rows_topk;
            res->pit_mb_on     = slot.task->params.sampling.spec_lossy;
            if (slot.smpl) {
                // the sampler's own direct counts of mode-biased acceptance (draft kept although the exact test rejected it)
                const auto & pq = common_sampler_get_pq_stats(slot.smpl.get());
                res->pit_pq_pos     = pq.n_pos;
                res->pit_pq_mb_kept = pq.n_lossy;
                res->pit_pq_extra   = pq.n_extra;
            }
        }

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        if (callback_slot_state) {
            if (!slot.task->is_child() && !slot.task->is_stateless()) {
                const llama_tokens prompt_toks = slot.prompt.tokens.get_text_tokens();
                callback_slot_state(replica_id, slot.id, false, &prompt_toks, ggml_time_us());
            } else {
                callback_slot_state(replica_id, slot.id, false, nullptr, ggml_time_us());
            }
        }

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_batch);
            if (logits == nullptr) {
                send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                return;
            }
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            for (const llama_token label : decision.labels) {
                GGML_ASSERT(label >= 0 && label < n_vocab);
                res->scores.push_back(logits[label]);
            }
            if (!decision.label_groups.empty()) {
                std::vector<float> scores;
                size_t i = 0;
                for (const int32_t n : decision.label_groups) {
                    GGML_ASSERT(n > 0 && i + n <= res->scores.size());
                    scores.push_back(*std::max_element(res->scores.begin() + i, res->scores.begin() + i + n));
                    i += n;
                }
                res->scores = std::move(scores);
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): the scores are the first rows
            for (int32_t i = 0; i < decision.n_scores; i++) {
                const float * embd = i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
        }

        std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            return a->t_last_used < b->t_last_used;
        });

        free_slots.resize(std::min(free_slots.size(), n_slots_needed));

        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    static bool state_file_digest(const std::string & filepath, std::array<uint8_t, SHA256_DIGEST_SIZE> & digest) {
        FILE * f = fopen(filepath.c_str(), "rb");
        if (f == nullptr) {
            return false;
        }
        sha256_t hash;
        sha256_init(&hash);
        uint8_t buffer[64*1024];
        size_t n;
        while ((n = fread(buffer, 1, sizeof(buffer), f)) > 0) {
            sha256_update(&hash, buffer, n);
        }
        const bool ok = !ferror(f);
        fclose(f);
        if (ok) {
            sha256_final(&hash, digest.data());
        }
        return ok;
    }

    static uint64_t checkpoint_state_limit(llama_context * ctx) {
        if (ctx == nullptr) {
            return 0;
        }
        uint64_t size = 64*1024 + (uint64_t) llama_n_ctx(ctx)*(32 + 4ull*llama_n_seq_max(ctx));
        for (const auto & entry : llama_get_memory_breakdown(ctx)) {
            size += entry.second.context;
        }
        return size;
    }

    // context checkpoints exist only in process memory and are not part of the
    // llama_state_seq file format. persist them in a sidecar file so that
    // action=restore in a fresh process can roll back mid-prompt (e.g. after a
    // BPE boundary re-tokenization of the prompt tail) instead of re-prefilling.
    static bool checkpoints_save_sidecar(const std::list<common_prompt_checkpoint> & checkpoints,
            const std::vector<uint8_t> & spec, const std::string & filepath,
            const std::array<uint8_t, SHA256_DIGEST_SIZE> & digest,
            const std::array<uint8_t, SHA256_DIGEST_SIZE> & draft_digest) {
        FILE * f = fopen(filepath.c_str(), "wb");
        if (f == nullptr) {
            return false;
        }

        const uint32_t magic   = 0x4C434B50; // "PKCL"
        const uint32_t version = 4; // fork: v2 payload bound to the target and .dft files (v3 used another layout)
        const uint32_t count   = (uint32_t) checkpoints.size();
        bool ok = fwrite(&magic,   sizeof(magic),   1, f) == 1 &&
                  fwrite(&version, sizeof(version), 1, f) == 1 &&
                  fwrite(&count,   sizeof(count),   1, f) == 1 &&
                  fwrite(digest.data(), 1, digest.size(), f) == digest.size() &&
                  fwrite(draft_digest.data(), 1, draft_digest.size(), f) == draft_digest.size();

        auto blob = [&](const std::vector<uint8_t> & data) {
            const uint64_t size = data.size();
            return fwrite(&size, sizeof(size), 1, f) == 1 &&
                   (size == 0 || fwrite(data.data(), 1, size, f) == size);
        };
        for (const auto & cur : checkpoints) {
            const int64_t n_tokens = cur.n_tokens;
            ok = ok && fwrite(&n_tokens,   sizeof(n_tokens),   1, f) == 1;
            ok = ok && fwrite(&cur.pos_min, sizeof(cur.pos_min), 1, f) == 1;
            ok = ok && fwrite(&cur.pos_max, sizeof(cur.pos_max), 1, f) == 1;
            ok = ok && blob(cur.data_tgt.read()) && blob(cur.data_dft.read()) && blob(cur.data_spec);
        }
        ok = ok && blob(spec);
        return fclose(f) == 0 && ok;
    }

    static bool checkpoints_load_sidecar(std::list<common_prompt_checkpoint> & checkpoints,
            std::vector<uint8_t> & spec, const std::string & filepath,
            const std::array<uint8_t, SHA256_DIGEST_SIZE> & digest,
            const std::array<uint8_t, SHA256_DIGEST_SIZE> & draft_digest,
            bool require_bound, const std::array<uint64_t, 3> & limits, uint32_t max_checkpoints, size_t max_tokens) {
        FILE * f = fopen(filepath.c_str(), "rb");
        if (f == nullptr) {
            return false;
        }

        uint32_t magic = 0, version = 0, count = 0;
        bool ok = fread(&magic,   sizeof(magic),   1, f) == 1 &&
                  fread(&version, sizeof(version), 1, f) == 1 &&
                  fread(&count,   sizeof(count),   1, f) == 1 &&
                  magic == 0x4C434B50 && (version == 4 || (version == 2 && !require_bound)) && count <= max_checkpoints;

        if (ok && version == 4) {
            std::array<uint8_t, SHA256_DIGEST_SIZE> saved_digest, saved_draft_digest;
            ok = fread(saved_digest.data(), 1, saved_digest.size(), f) == saved_digest.size() && saved_digest == digest &&
                 fread(saved_draft_digest.data(), 1, saved_draft_digest.size(), f) == saved_draft_digest.size() && saved_draft_digest == draft_digest;
        }

        // Bound allocations by the file itself, including truncated sidecars.
        std::error_code ec;
        const uint64_t file_size = std::filesystem::file_size(filepath, ec);
        const size_t header_size = 3*sizeof(uint32_t) + (version == 4 ? 2*SHA256_DIGEST_SIZE : 0);
        ok = ok && !ec && file_size >= header_size;
        uint64_t remaining = ok ? file_size - header_size : 0;
        auto blob = [&](std::vector<uint8_t> & data, uint64_t limit) {
            uint64_t size = 0;
            if (remaining < sizeof(size) || fread(&size, sizeof(size), 1, f) != 1) {
                return false;
            }
            remaining -= sizeof(size);
            if (size > remaining || size > limit) {
                return false;
            }
            data.resize(size);
            remaining -= size;
            return size == 0 || fread(data.data(), 1, size, f) == size;
        };

        std::list<common_prompt_checkpoint> loaded;
        std::vector<uint8_t> loaded_spec;
        try {
            for (uint32_t i = 0; ok && i < count; ++i) {
                auto & cur = loaded.emplace_back();
                const size_t metadata_size = sizeof(cur.n_tokens) + sizeof(cur.pos_min) + sizeof(cur.pos_max);
                ok = remaining >= metadata_size && fread(&cur.n_tokens, sizeof(cur.n_tokens), 1, f) == 1 &&
                     fread(&cur.pos_min,  sizeof(cur.pos_min),  1, f) == 1 &&
                     fread(&cur.pos_max,  sizeof(cur.pos_max),  1, f) == 1 &&
                     cur.n_tokens >= 0 && (uint64_t) cur.n_tokens <= max_tokens &&
                     cur.pos_min >= 0 && cur.pos_max >= cur.pos_min &&
                     cur.pos_max < std::numeric_limits<llama_pos>::max();
                if (ok) {
                    remaining -= metadata_size;
                    ok = blob(cur.data_tgt.overwrite(), limits[0]) && blob(cur.data_dft.overwrite(), limits[1]) && blob(cur.data_spec, limits[2]);
                }
            }
            ok = ok && blob(loaded_spec, limits[2]) && remaining == 0 && fgetc(f) == EOF && !ferror(f);
        } catch (const std::exception &) {
            ok = false;
        }
        fclose(f);
        if (!ok) {
            return false;
        }

        checkpoints = std::move(loaded);
        spec = std::move(loaded_spec);
        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // SJ-KVaRN: largest position <= p that seq_rm can cut both caches back to (p unless p lies in a sealed body)
    llama_pos sj_kvarn_rm_floor(llama_seq_id seq_id, llama_pos p) const {
        if (params_base.sj_kvarn_bits_k == 0 && !params_base.speculative.draft.sj_kvarn) {
            return p;
        }
        llama_pos f = p;
        bool settled = false;
        for (int i = 0; i < 4; ++i) { // the two caches share sink/group, so this settles after one round
            const llama_pos g = ctx_dft ? llama_sj_kvarn_rm_floor(ctx_dft, seq_id, llama_sj_kvarn_rm_floor(ctx_tgt, seq_id, f))
                                        : llama_sj_kvarn_rm_floor(ctx_tgt, seq_id, f);
            if (g == f) {
                settled = true;
                break;
            }
            f = g;
        }
        if (!settled && ctx_dft && !dft_windowed() && common_speculative_prompt_skip_enabled(spec.get())) {
            // fork (Q4ARCH-G4): an offset draft SJ-KVaRN grid from prompt skip can fail to converge in 4 rounds;
            // cutting at or below the draft sequence's non-zero start resets the draft cleanly to empty
            const llama_pos p0_dft = llama_memory_seq_pos_min(llama_get_memory(ctx_dft), seq_id);
            if (p0_dft > 0) {
                f = llama_sj_kvarn_rm_floor(ctx_tgt, seq_id, std::min(f, p0_dft));
            }
        }
        return f;
    }

    // a prompt checkpoint restores the state at max(pos_min + 1, pos_max); it is usable only if seq_rm can reach it
    bool sj_kvarn_ckpt_reachable(llama_seq_id seq_id, const common_prompt_checkpoint & cur) const {
        llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] the header bytes of an async checkpoint must have landed
        const llama_pos p = std::max(cur.pos_min + 1, cur.pos_max);
        // [#240] an exact checkpoint brings its own seal state and open rows: it needs the live cache to still hold
        // the sealed records below its sealed end (seal ends only grow until a cut, and a cut erases the checkpoints
        // above it, so this nearly always holds)
        const int32_t b_tgt = llama_sj_kvarn_ckpt_sealed_end(cur.data_tgt.data(), cur.data_tgt.size(), nullptr);
        if (b_tgt >= 0) {
            if (llama_sj_kvarn_seq_sealed_end(ctx_tgt, seq_id) < b_tgt) {
                return false;
            }
            if (!ctx_dft || !params_base.speculative.draft.sj_kvarn) {
                return true;
            }
            const int32_t b_dft = llama_sj_kvarn_ckpt_sealed_end(cur.data_dft.data(), cur.data_dft.size(), nullptr);
            if (b_dft >= 0) {
                return llama_sj_kvarn_seq_sealed_end(ctx_dft, seq_id) >= b_dft;
            }
            // a drafter cache that is not in the checkpoint is cut back live
            return llama_sj_kvarn_rm_floor(ctx_dft, seq_id, p) == p;
        }
        // SHIP0753: the restore brings back the sliding-window half of an iSWA cache, so only the full-attention
        // body limits the cut (sj_kvarn_rm_floor also checks the live window and dropped every grid checkpoint
        // below it: Gemma 4 SJ re-processed the whole prompt on each chat turn)
        if (params_base.sj_kvarn_bits_k == 0 && !params_base.speculative.draft.sj_kvarn) {
            return true;
        }
        const llama_pos f = llama_sj_kvarn_ckpt_rm_floor(ctx_tgt, seq_id, p);
        return f == p && (!ctx_dft || llama_sj_kvarn_ckpt_rm_floor(ctx_dft, seq_id, p) == p);
    }

    // [#240] LLAMA_SJKVARN_EXACT_CKPT=1: SJ-KVaRN prompt checkpoints carry the seal state and the open staging rows
    // (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) and go where the f16 cache puts them (4 and 4 + n_ubatch tokens before the
    // end), on top of the plain grid checkpoints (kept for rollbacks into the middle of a long prompt). A repeated
    // prompt then resumes 4 tokens before its end and computes bit-identically to the first run; a different follow-up prompt resumed there computes like an f16
    // cache resumed at that spot (not bit-identical to a cold prefill of it). Off (default): the grid rules of #197.
    bool sj_exact_ckpt() const {
        static const bool on = [] { const char * e = getenv("LLAMA_SJKVARN_EXACT_CKPT"); return e && e[0] == '1'; }();
        return on && (params_base.sj_kvarn_bits_k > 0 || params_base.speculative.draft.sj_kvarn);
    }

    llama_state_seq_flags ckpt_flags() const {
        return LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | (sj_exact_ckpt() ? LLAMA_STATE_SEQ_FLAGS_SJ_EXACT : 0);
    }

    bool sj_exact_ckpt_for_prompt(int64_t n_tokens, int32_t n_ubatch) const {
        // fork: short prompts have no grid checkpoint; long prompts keep the fast grid path.
        const char * limit = getenv("LLAMA_SJKVARN_EXACT_MAX_TOKENS");
        const int64_t max_tokens = limit ? std::max<int64_t>(0, atoll(limit)) : n_ubatch;
        return sj_exact_ckpt() && n_tokens <= max_tokens;
    }

    // SJ-KVaRN group boundary at or below n (n when SJ-KVaRN is off)
    llama_pos sj_kvarn_group_floor(llama_pos n) const {
        if (params_base.sj_kvarn_bits_k == 0 && !params_base.speculative.draft.sj_kvarn) {
            return n;
        }
        llama_pos f = llama_sj_kvarn_group_floor(ctx_tgt, n);
        if (ctx_dft) {
            f = std::min(f, llama_sj_kvarn_group_floor(ctx_dft, f));
        }
        return f;
    }

    // Whether a context checkpoint carries the drafter's memory. A drafter whose cache can cut a sequence at any
    // position (a plain KV cache: the MTP head of the Qwen3.5/3.8 family, COMMON_CONTEXT_SEQ_RM_TYPE_PART) does not
    // need it: PARTIAL_ONLY does not apply to a KV cache, so the blob would be the drafter's whole KV of the
    // sequence, while the live drafter cache already holds every position below the checkpoint and a restore trims
    // the rest (slot.mem.seq_rm / the MTP process() trim). Only a drafter with recurrent state saves its part.
    // A windowed drafter (--spec-draft-window: its KV is a ring) does not hold every position below the checkpoint: the
    // ring has already evicted the oldest ones the drafter saw there, so a trim leaves fewer cells than a cold run has
    // at that position and the drafts differ (8 GB 3/3t restore drift: 2145 vs 2304 drafter cells at 65280). It keeps
    // its ring in every checkpoint too.
    // LLAMA_CKPT_DFT_KV=1 keeps the drafter KV in every checkpoint (the earlier behaviour, for A/B).
    // 08:#9 --cache-admission, prompt-cache entries (full sequence state, resumed at its end). The cand restores the
    // speculative blob with common_speculative_restore_state (set, then read back and compare): there is no decoder that
    // validates a blob without applying it, so "valid" here means present; a live implementation that holds state
    // refuses an entry without a blob (restore_state would fail), SIZE_MAX = not serializable. The SJ-KVaRN cut check applies to checkpoints only (a full state carries its body).
    pc_admit::reason prompt_entry_admission(const server_prompt & entry, uint64_t bytes_tgt, uint64_t bytes_dft, bool spec_blob,
            int32_t id_slot, common_speculative * slot_spec) const {
        pc_admit::admission_input in;
        in.kind          = pc_admit::entry_kind::prompt_state;
        in.multimodal    = entry.tokens.has_media();
        in.n_tokens      = entry.n_tokens();
        in.resume        = in.n_tokens;
        in.bytes_tgt     = bytes_tgt;
        in.bytes_dft     = bytes_dft;
        in.has_draft_ctx = ctx_dft != nullptr;
        const size_t live_spec = slot_spec ? common_speculative_get_state_size(slot_spec, id_slot) : 0;
        if (live_spec == SIZE_MAX) {
            in.spec = pc_admit::spec_kind::unsupported;
        } else if (live_spec > 0 || spec_blob) {
            in.spec               = pc_admit::spec_kind::impl_state;
            in.spec_state_present = spec_blob;
            in.spec_state_valid   = in.spec_state_present; // restore_state still verifies it after the set
        } else {
            in.spec = ctx_dft != nullptr ? pc_admit::spec_kind::draft_kv_only : pc_admit::spec_kind::none;
        }
        return pc_admit::check(in);
    }

    bool ckpt_needs_dft() const {
        static const bool force = [] { const char * s = getenv("LLAMA_CKPT_DFT_KV"); return s && s[0] == '1'; }();
        return ctx_dft != nullptr && (force || ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART || dft_windowed());
    }

    // the MTP drafter KV is a ring (--spec-draft-window), or the DSpark drafter's full-attention KV is (DSPARKWIN,
    // --spec-dspark-window)
    // [#134 VOCABDEF] the draft context is shared by the slots: it bypasses its shortlist while any running slot
    // asks for it. Called between decodes on the main loop (request start, before each draft round).
    void draft_vocab_bypass_apply() {
        if (ctx_dft == nullptr || params_base.speculative.draft.vocab_bypass < 0.0f) {
            return;
        }
        bool any = false;
        for (const auto & s : slots) {
            any = any || (s.is_processing() && s.draft_vocab_bypass);
        }
        if (llama_draft_vocab_set_bypass(ctx_dft, any)) {
            if (spec) {
                common_speculative_draft_ahead_invalidate(spec.get(), GGML_MTP_AHEAD_MISS_VOCAB_CHANGE);
            }
            SRV_INF("draft vocab bypass: draft context now scores %s\n", any ? "the full head" : "the shortlist");
        }
    }

    bool dft_windowed() const {
        return ctx_dft != nullptr && (params_base.speculative.draft.attn_window > 0 || dft_dspark_ring());
    }

    // DSPARKWIN: the ring exists only where common_speculative_init_result applies the window (draft-dspark without
    // MTP) and the drafter keeps a plain cache (an SJ-KVaRN drafter ignores the window)
    bool dft_dspark_ring() const {
        if (ctx_dft == nullptr || params_base.speculative.draft.dspark_window <= 0) {
            return false;
        }
        static const bool ring = [this] {
            const auto & t = params_base.speculative.types;
            const auto has = [&](common_speculative_type x) { return std::find(t.begin(), t.end(), x) != t.end(); };
            return has(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) && !has(COMMON_SPECULATIVE_TYPE_DRAFT_MTP) &&
                   !has(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) &&
                   !common_base_params_to_speculative(params_base).speculative.draft.sj_kvarn;
        }();
        return ring;
    }

    // flags of the drafter part of a context checkpoint: a ring keeps its cell layout ([EVALFLAG] KEEP_LAYOUT: masked
    // cells and each cell's index come back, so the drafter attends over the same cells in the same order as cold)
    llama_state_seq_flags ckpt_dft_flags(llama_state_seq_flags flags) const {
        if (ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
            return flags;
        }
        return dft_windowed() ? (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_KEEP_LAYOUT) : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    }

    // In-call checkpoints: on with B1 (LLAMA_B1=1, layer-major prefill) or INKB1 (LLAMA_INK_B1=1), unless LLAMA_B1_CKPT=0. A prompt checkpoint
    // spot on the SJ-KVaRN grid then no longer ends the batch: the decode copies the recurrent state when the ubatch
    // that ends there has run (llama_state_seq_capture_arm), and the checkpoint is made from the copy after the call.
    // A B1 call that ended at the spot would pay another pass over the streamed experts for the tokens after it.
    bool ckpt_in_call_enabled() const {
        static const bool b1_or_ib = [] {
            const char * b1 = getenv("LLAMA_B1");
            const char * ib = getenv("LLAMA_INK_B1"); // [INKB1] layer-major prompt groups on the expert streamer
            return (b1 && atoi(b1) != 0) || (ib && atoi(ib) != 0);
        }();
        static const bool ck_off = [] {
            const char * ck = getenv("LLAMA_B1_CKPT");
            return ck && atoi(ck) == 0;
        }();
        if (ck_off) {
            return false;
        }
        const bool nano_b1_on = ctx_tgt != nullptr && llama_context_nano_b1_eligible(ctx_tgt);
        return b1_or_ib || nano_b1_on;
    }

    // LLAMA_B1_CKPT_IN_PASS (default ON; =0 or LLAMA_DEFAULTS=legacy disables): capture the near-end
    // prompt checkpoint (n_tokens - n_ubatch - 4) inside the single B1 layer-major prefill pass
    // instead of splitting the batch there and streaming all offloaded experts a second time.
    static bool ckpt_in_pass_enabled() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_B1_CKPT_IN_PASS");
            if (e != nullptr && *e != '\0') {
                return atoi(e) != 0;
            }
            return !ggml_defaults_legacy();
        }();
        return on;
    }

    // [#197] prompt-checkpoint boundary at or below n: on the seal grid (n_ubatch) as well as a group boundary, so cold
    // and restored prefills break into the same ubatches (n when SJ-KVaRN is off)
    llama_pos sj_kvarn_ckpt_floor(llama_pos n) const {
        if (params_base.sj_kvarn_bits_k == 0 && !params_base.speculative.draft.sj_kvarn) {
            return n;
        }
        llama_pos f = llama_sj_kvarn_ckpt_floor(ctx_tgt, n);
        if (ctx_dft) {
            f = std::min(f, llama_sj_kvarn_ckpt_floor(ctx_dft, f));
        }
        return f;
    }

    // [CKPTDYN] LLAMA_SERVER_CKPT_BRANCH=1 (default off): prompt checkpoints also go where agent conversations branch,
    // i.e. at message boundaries (the start of each message = the end of the one before), and a full checkpoint list
    // gives up the interior grid checkpoint whose loss leaves the smallest gap for its distance from the tail instead
    // of the oldest one; message-boundary checkpoints go last. Which boundaries: the end of the system prompt (where
    // sub-agents fork), the last two message starts (an edit or a regenerated reply), and any other message start at
    // least LLAMA_SERVER_CKPT_BRANCH_MIN tokens (default 512) past the previous one taken. SJ-KVaRN targets the seal
    // grid boundary at or below each spot, as for the other prompt checkpoints.
    static bool ckpt_branch_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_SERVER_CKPT_BRANCH");
            return e != nullptr && *e != '\0' && strcmp(e, "0") != 0;
        }();
        return on;
    }

    static int64_t ckpt_branch_min() {
        static const int64_t v = [] {
            const char * e = getenv("LLAMA_SERVER_CKPT_BRANCH_MIN");
            const long long n = e && *e ? atoll(e) : 512;
            return (int64_t) std::max(1LL, n);
        }();
        return v;
    }

    // the message-boundary spots of a prompt of n_task tokens (ascending, inside (0, n_task))
    static std::vector<int64_t> ckpt_branch_spots(const common_chat_msg_spans & spans, int64_t n_task) {
        std::vector<int64_t> starts;
        int64_t sys_end = -1;
        for (size_t i = 0; i < spans.spans.size(); ++i) {
            const auto & sp = spans.spans[i];
            const int64_t p = (int64_t) sp.pos;
            if (p > 0 && p < n_task) {
                starts.push_back(p);
                if (sys_end < 0 && i > 0 && spans.spans[i - 1].role == COMMON_CHAT_ROLE_SYSTEM && sp.role != COMMON_CHAT_ROLE_SYSTEM) {
                    sys_end = p;
                }
            }
        }
        std::sort(starts.begin(), starts.end());
        starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
        std::vector<int64_t> out;
        int64_t last = -ckpt_branch_min();
        for (size_t i = 0; i < starts.size(); ++i) {
            const int64_t p = starts[i];
            if (p == sys_end || i + 2 >= starts.size() || p >= last + ckpt_branch_min()) {
                out.push_back(p);
                last = p;
            }
        }
        return out;
    }

    // [CKPTDYN] full list: index of the checkpoint to give up. Grid (non-branch) checkpoints first; among a class, the
    // one whose removal leaves the smallest gap (next - previous) relative to its distance from the tail n_tail; the
    // newest checkpoint is never picked while another one exists
    static size_t ckpt_branch_victim(const std::list<common_prompt_checkpoint> & ckpts, int64_t n_tail) {
        std::vector<const common_prompt_checkpoint *> v;
        for (const auto & c : ckpts) {
            v.push_back(&c);
        }
        int64_t newest = -1;
        for (const auto * c : v) {
            newest = std::max(newest, c->n_tokens);
        }
        size_t best = 0;
        double best_score = 0.0;
        int best_cls = 2;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v.size() > 1 && v[i]->n_tokens == newest) {
                continue;
            }
            int64_t prev = 0, next = n_tail;
            for (size_t j = 0; j < v.size(); ++j) {
                if (j == i) {
                    continue;
                }
                if (v[j]->n_tokens <= v[i]->n_tokens) {
                    prev = std::max(prev, v[j]->n_tokens);
                } else {
                    next = std::min(next, v[j]->n_tokens);
                }
            }
            const int cls = v[i]->branch ? 1 : 0;
            const double dist  = (double) std::max<int64_t>(1, n_tail - v[i]->n_tokens);
            const double score = (double) (next - prev) / dist;
            if (cls < best_cls || (cls == best_cls && score < best_score)) {
                best = i;
                best_cls = cls;
                best_score = score;
            }
        }
        return best;
    }

    // [CKMSG] LLAMA_CKPT_MSG (default ON; =0 disables): exact state checkpoints at chat message starts
    // (spaced by LLAMA_CKPT_MSG_MIN, default 256) plus always at the last user & last assistant message starts,
    // a pinned checkpoint at the end of the first system message, periodic checkpoints every LLAMA_CKPT_MSG_STEP
    // (default --checkpoint-min-step), and gap-based eviction keeping pinned & message-start checkpoints first.
    static bool ckpt_msg_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_CKPT_MSG");
            if (e != nullptr && *e != '\0') {
                return atoi(e) != 0;
            }
            // Respect explicit legacy opt-in overrides when LLAMA_CKPT_MSG is unset
            return !ckpt_branch_on() && !server_rtb_ckptgap();
        }();
        return on;
    }

    static int64_t ckpt_msg_min() {
        static const int64_t v = [] {
            const char * e = getenv("LLAMA_CKPT_MSG_MIN");
            const long long n = e && *e ? atoll(e) : 256;
            return (int64_t) std::clamp<long long>(n, 1LL, 1LL << 24);
        }();
        return v;
    }

    int64_t ckpt_msg_step() const {
        static const int64_t env_v = [] {
            const char * e = getenv("LLAMA_CKPT_MSG_STEP");
            if (e == nullptr || *e == '\0') {
                return (int64_t) -1;
            }
            return (int64_t) std::clamp<long long>(atoll(e), 1LL, 1LL << 24);
        }();
        // #143/#168: without LLAMA_CKPT_MSG_STEP the periodic step is at least 16384 tokens, because every checkpoint
        // inside one prompt read ends the prompt batch there and copies the whole state to host memory
        if (env_v > 0) {
            return env_v;
        }
        if (params_base.checkpoint_min_step < 16384) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                SRV_INF("[CKMSG] periodic checkpoint step %d -> 16384 tokens with message-start checkpoints (LLAMA_CKPT_MSG_STEP=N sets it)\n",
                        params_base.checkpoint_min_step);
            }
        }
        return std::clamp<int64_t>(std::max<int64_t>(params_base.checkpoint_min_step, 16384), 1, 1LL << 24);
    }

    // [CKMSG] LLAMA_CKPT_MSG_TAIL (default 3): plain message-start checkpoints ("msg") in one prompt read go only at the
    // last N message starts; the system-end pin, the last user and the last assistant start are kept as before.
    // A 50K-token agent transcript had 32 of them in one prompt read, -17% prompt speed (GH #143) and the RAM (GH #168).
    static size_t ckpt_msg_tail() {
        static const size_t v = [] {
            const char * e = getenv("LLAMA_CKPT_MSG_TAIL");
            const long long n = e && *e ? atoll(e) : 3;
            return (size_t) std::clamp<long long>(n, 0LL, 1LL << 20);
        }();
        return v;
    }

    // [CKMSG] LLAMA_CKPT_MSG_MAX_MIB (default 4096, 0 = no cap): host memory cap for one slot's checkpoints; older
    // unpinned checkpoints are evicted first (same order as the count cap)
    static size_t ckpt_msg_max_bytes() {
        static const size_t v = [] {
            const char * e = getenv("LLAMA_CKPT_MSG_MAX_MIB");
            const long long n = e && *e ? atoll(e) : 4096;
            return (size_t) std::clamp<long long>(n, 0LL, 1LL << 30) * 1024 * 1024;
        }();
        return v;
    }

    // [CKREPLY] LLAMA_CKPT_REPLY=1 (default off; needs LLAMA_CKPT_MSG, the default): a checkpoint at the prompt end
    // (taken once the last prompt batch has run, before the first reply token is decoded: the next agent turn
    // resumes there when its template re-renders the reply), one at the reply end (taken after the final response
    // when the memory ends exactly at the slot's tokens), and a logits-tail rung 4 tokens before the prompt end
    // (an exact resend resumes there). LLAMA_CKPT_TAIL=1 (default off): rungs LLAMA_CKPT_TAIL_TOKENS (default 64;
    // at most two, comma separated) tokens before the prompt end. Under SJ-KVaRN all of them are exact checkpoints
    // (open rows in the checkpoint), as the message-start ones, so no grid snap is needed. Neither kind is pinned or
    // a message boundary: the existing count / byte eviction drops them first.
    static bool ckpt_reply_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_CKPT_REPLY");
            return e != nullptr && *e != '\0' && atoi(e) != 0;
        }();
        return on;
    }

    static const std::vector<int64_t> & ckpt_tail_offsets() {
        static const std::vector<int64_t> v = [] {
            std::vector<int64_t> r;
            const char * t = getenv("LLAMA_CKPT_TAIL");
            if (t != nullptr && *t != '\0' && atoi(t) != 0) {
                const char * e = getenv("LLAMA_CKPT_TAIL_TOKENS");
                std::string list = e && *e ? e : "64";
                size_t start = 0;
                while (start <= list.size() && r.size() < 2) {
                    const size_t comma = list.find(',', start);
                    const long long n = atoll(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start).c_str());
                    if (n > 0) {
                        r.push_back((int64_t) std::min<long long>(n, 1LL << 24));
                    }
                    if (comma == std::string::npos) {
                        break;
                    }
                    start = comma + 1;
                }
            }
            if (ckpt_reply_on()) {
                r.push_back(4); // logits tail of the prompt-end checkpoint
            }
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
            if (!r.empty()) {
                std::string txt;
                for (int64_t q : r) {
                    txt += (txt.empty() ? "" : ",") + std::to_string(q);
                }
                LOG_INF("[CKREPLY] tail checkpoint rungs configured at prompt end minus %s tokens (LLAMA_CKPT_TAIL / LLAMA_CKPT_REPLY)\n", txt.c_str());
            }
            return r;
        }();
        return v;
    }

    // [CKREPLY] a checkpoint of the slot's whole token list (prompt end or reply end), when the memory ends exactly there
    bool ckreply_take(server_slot & slot, const char * kind) {
        const char * why = nullptr;
        const int64_t n = slot.prompt.n_tokens();
        const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (params_base.n_ctx_checkpoints <= 0 || !ckpt_msg_on()) {
            why = "checkpoints or LLAMA_CKPT_MSG off";
        } else if (!slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION || slot.task->is_child() ||
                slot.task->is_stateless() || slot.task->params.warm) {
            why = "task kind";
        } else if (!(ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS || n_swa > 0)) {
            why = "memory can be cut anywhere";
        } else if (slot.prompt.tokens.has_media()) {
            why = "media prompt";
        } else if (!slot.spec_replay_prefix.empty()) {
            why = "drafter ahead of the target (replay pending)";
        } else if (n < ckpt_msg_min()) {
            why = "shorter than LLAMA_CKPT_MSG_MIN";
        } else if (n <= 0 || pos_min < 0 || pos_max + 1 != slot.prompt.tokens.pos_next()) {
            why = "memory does not end at the slot's tokens";
        } else {
            for (const auto & cp : slot.prompt.checkpoints) {
                if (cp.n_tokens == n && !cp.empty()) {
                    why = "already checkpointed";
                    break;
                }
            }
        }
        if (why != nullptr) {
            SLT_INF(slot, "[CKREPLY] no %s checkpoint at n_tokens = %" PRId64 ": %s\n", kind, n, why);
            return false;
        }
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            SRV_WRN("[CKREPLY] reply checkpoints ENGAGED: first %s checkpoint at n_tokens = %" PRId64 " (LLAMA_CKPT_REPLY)\n", kind, n);
        }
        const bool sj_active = params_base.sj_kvarn_bits_k > 0 || params_base.speculative.draft.sj_kvarn;
        create_checkpoint_at(slot, n, pos_min, pos_max, /*exact=*/ true, /*force_sj_exact=*/ sj_active);
        const bool ok = !slot.prompt.checkpoints.empty() && slot.prompt.checkpoints.back().n_tokens == n;
        SLT_INF(slot, "[CKREPLY] %s checkpoint at n_tokens = %" PRId64 " %s (total = %zu/%d)\n", kind, n,
                ok ? "created" : "dropped (empty state)", slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints);
        return ok;
    }

    // [CKREPLY] outcome of the prompt-end and reply-end checkpoints for the next prompt of the same slot: HIT = the
    // resume restored that checkpoint; LIVE = the live state was reused (no checkpoint needed); UNUSABLE = the common
    // prefix covers it but another checkpoint (or none) was used (e.g. an exact resend: one token must be evaluated);
    // MISS = the common prefix ends before it (the template re-rendered the reply / prompt end)
    size_t ckreply_n_hit[2]      = {0, 0};
    size_t ckreply_n_live[2]     = {0, 0};
    size_t ckreply_n_unusable[2] = {0, 0};
    size_t ckreply_n_miss[2]     = {0, 0};

    void ckreply_note_prefix(server_slot & slot, int64_t n_prefix, bool searched, int64_t used) {
        const int64_t ns[2] = {slot.ckreply_pend_n, slot.ckreply_end_n};
        static const char * const names[2] = {"prompt-end", "reply-end"};
        for (int k = 0; k < 2; ++k) {
            if (ns[k] <= 0) {
                continue;
            }
            bool present = false;
            for (const auto & cp : slot.prompt.checkpoints) {
                present = present || (cp.n_tokens == ns[k] && !cp.empty());
            }
            if (!present && used != ns[k]) {
                SLT_INF(slot, "[CKREPLY] %s checkpoint at %" PRId64 " no longer in the slot (evicted or slot reloaded), not counted\n",
                        names[k], ns[k]);
                continue;
            }
            const char * res;
            if (used == ns[k]) {
                res = "HIT";
                ckreply_n_hit[k]++;
            } else if (n_prefix < ns[k]) {
                res = "MISS";
                ckreply_n_miss[k]++;
            } else if (!searched && n_prefix > 0) {
                res = "LIVE";
                ckreply_n_live[k]++;
            } else {
                res = "UNUSABLE";
                ckreply_n_unusable[k]++;
            }
            SLT_INF(slot, "[CKREPLY] %s checkpoint at %" PRId64 " %s: common prefix %" PRId64 " of %d prompt tokens, resumed from %" PRId64 " "
                    "(%s so far: %zu hit, %zu live, %zu unusable, %zu miss)\n", names[k], ns[k], res, n_prefix,
                    slot.task ? slot.task->n_tokens() : -1, used, names[k],
                    ckreply_n_hit[k], ckreply_n_live[k], ckreply_n_unusable[k], ckreply_n_miss[k]);
        }
        slot.ckreply_pend_n = -1;
        slot.ckreply_end_n  = -1;
    }

    // [CKPLAN] LLAMA_CKPT_PLAN (default ON; =0 restores the per-position rules): with message-start checkpoints on and a
    // plain KV cache (not SJ-KVaRN), the checkpoints of one prompt read are planned before the read: the system-end pin,
    // the last user and last assistant starts, the last LLAMA_CKPT_MSG_TAIL other message starts, and one per step
    // (16K) in longer gaps. Each one is taken at the ubatch boundary at or before its target, so no ubatch is cut
    // short; a resume from it re-reads less than one ubatch more than a checkpoint at the exact message start (GH #143).
    static bool ckpt_sys_first_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_CKPT_SYS_FIRST");
            return e == nullptr || *e == '\0' || atoi(e) != 0;
        }();
        return on;
    }

    static bool ckpt_plan_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_CKPT_PLAN");
            return e == nullptr || *e == '\0' || atoi(e) != 0;
        }();
        return on;
    }

    // [#240] exact = false: a plain grid checkpoint even when LLAMA_SJKVARN_EXACT_CKPT=1 (the long-prompt grid that keeps
    // rollbacks into the middle of a prompt reachable). force_sj_exact = true: always include LLAMA_STATE_SEQ_FLAGS_SJ_EXACT
    // when SJ-KVaRN is active (used for exact chat message-start checkpoints under LLAMA_CKPT_MSG).
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max,
            bool exact = true, bool force_sj_exact = false) {
        create_checkpoint_at(slot, slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max, exact, force_sj_exact);
    }

    // a checkpoint of the first n_tokens_new tokens of the slot's prompt, from the live memory (or from an in-call
    // capture selected with llama_state_seq_capture_select)
    void create_checkpoint_at(server_slot & slot, const int64_t n_tokens_new, llama_pos pos_min, llama_pos pos_max,
            bool exact = true, bool force_sj_exact = false) {
        // Slot restore can synthesize a checkpoint without an active inference task.
        const int id_task = slot.task ? slot.task->id : -1;

        // [CKPTASYNC] a pending async copy lands before any checkpoint is evicted or recycled
        llama_state_seq_flush(ctx_tgt);

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        bool superseded_pinned = false;
        bool superseded_branch = false;
        if (!server_rtb_ckptgap() && !ckpt_msg_on()) {
            int64_t last = -1;
            for (auto it = slot.prompt.checkpoints.begin();
                    slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                    it != slot.prompt.checkpoints.end(); ) {
                const auto & cur = *it;
                if (cur.id_task != id_task && last >= 0 && cur.n_tokens <= last + params_base.checkpoint_min_step &&
                        !(ckpt_branch_on() && cur.branch)) {
                    SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    slot.ckpt_recycle(*it);
                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                last = cur.n_tokens;
                ++it;
            }
        } else {
            // supersede any existing checkpoint at n_tokens_new before shortest-gap eviction
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if (it->n_tokens == n_tokens_new) {
                    superseded_pinned = superseded_pinned || it->pinned;
                    superseded_branch = superseded_branch || it->branch;
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", it->n_tokens);
                    slot.ckpt_recycle(*it);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        // BC-65 LLAMA_SERVER_CKPT_EVICT_VALUE=1 (default off; port of 9f62fe068): make room by dropping the checkpoint that
        // saves the fewest re-read tokens per resident byte (marginal tokens over the next checkpoint below it; one
        // SJ-KVaRN seq_rm cannot reach saves nothing). The current task's checkpoints go only when nothing else is left.
        // LLAMA_RTB_CKPTGAP, LLAMA_SERVER_CKPT_BRANCH, or LLAMA_CKPT_MSG keep their own eviction.
        static const bool ckpt_evict_value = [] { const char * s = getenv("LLAMA_SERVER_CKPT_EVICT_VALUE"); return s && atoi(s) != 0; }();
        while (ckpt_evict_value && !server_rtb_ckptgap() && !ckpt_branch_on() && !ckpt_msg_on() &&
                slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints && !slot.prompt.checkpoints.empty()) {
            auto & cps = slot.prompt.checkpoints;
            std::vector<int64_t> n_tok;
            for (const auto & cur : cps) {
                n_tok.push_back(cur.n_tokens);
            }
            const auto marginal = pc_evict::checkpoint_marginal_tokens(n_tok);
            std::vector<pc_evict::evict_item> items;
            uint64_t age = cps.size();
            size_t i = 0;
            for (const auto & cur : cps) {
                pc_evict::evict_item item;
                item.recompute = sj_kvarn_ckpt_reachable(slot.id, cur) ? (double) marginal[i] : 0.0;
                item.bytes     = cur.size();
                item.in_use    = cur.id_task == id_task;
                item.age       = age--;
                items.push_back(item);
                ++i;
            }
            const int64_t pick = pc_evict::evict_pick(items);
            auto it = cps.begin();
            std::advance(it, pick);
            // ENGAGED only when the pick differs from the base rule (the oldest checkpoint, list front)
            SLT_INF(slot, "ckpt evict by value%s: n_tokens = %" PRId64 " saves %" PRId64 " tokens, %.3f MiB, %.3g tokens per MiB%s\n",
                    pick != 0 ? " ENGAGED" : " (same pick as oldest-first)",
                    it->n_tokens, marginal[pick], (float) it->size() / 1024 / 1024, pc_evict::evict_score(items[pick]) * 1024.0 * 1024.0,
                    items[pick].in_use ? " (current task's, last resort)" : "");
            slot.ckpt_recycle(*it);
            cps.erase(it);
        }

        // LLAMA_RTB_CKPTGAP and LLAMA_SERVER_CKPT_BRANCH both set: the CKPTDYN eviction below wins (it keeps the
        // message-boundary checkpoints); the CKPTGAP spacing (ckpt_step at prefill) still applies
        if (!ckpt_msg_on() && server_rtb_ckptgap() && ckpt_branch_on()) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                SRV_INF("%s", "LLAMA_RTB_CKPTGAP + LLAMA_SERVER_CKPT_BRANCH: checkpoint eviction by LLAMA_SERVER_CKPT_BRANCH (message-boundary thinning); CKPTGAP spacing kept\n");
            }
        }

        while (server_rtb_ckptgap() && !ckpt_branch_on() && !ckpt_msg_on() && slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints &&
                slot.prompt.checkpoints.size() >= 2) {
            // LLAMA_RTB_CKPTGAP: drop the checkpoint whose removal leaves the shortest gap between its neighbours
            // (positions sorted; the new checkpoint counts as a neighbour), never the one at the highest position
            auto & cps = slot.prompt.checkpoints;
            using cp_it = std::remove_reference_t<decltype(cps)>::iterator;
            std::vector<cp_it> ord;
            for (auto it = cps.begin(); it != cps.end(); ++it) {
                ord.push_back(it);
            }
            std::stable_sort(ord.begin(), ord.end(), [](const cp_it & a, const cp_it & b) { return a->n_tokens < b->n_tokens; });
            // protect the current task's end spots (near prompt end) in pass 0; mid-prompt checkpoints compete by gap
            const int64_t end_guard = slot.task
                    ? slot.task->n_tokens() - std::max<int64_t>((int64_t) params_base.n_ubatch + 8, 16)
                    : INT64_MAX;
            size_t  victim = ord.size();
            int64_t best_gap = INT64_MAX;
            for (int pass = 0; pass < 2 && victim >= ord.size(); ++pass)
            for (size_t k = 0; k + 1 < ord.size(); ++k) {
                if (pass == 0 && ord[k]->id_task == id_task && ord[k]->n_tokens >= end_guard) {
                    continue;
                }
                int64_t prev = k > 0 ? ord[k - 1]->n_tokens : 0;
                int64_t next = ord[k + 1]->n_tokens;
                const int64_t self = ord[k]->n_tokens;
                if (n_tokens_new > prev && n_tokens_new < self) {
                    prev = n_tokens_new;
                }
                if (n_tokens_new > self && n_tokens_new < next) {
                    next = n_tokens_new;
                }
                const int64_t gap = next - prev;
                if (gap < best_gap) {
                    best_gap = gap;
                    victim   = k;
                }
            }
            if (victim >= ord.size()) {
                break;
            }
            SLT_INF(slot, "erasing context checkpoint at n_tokens = %" PRId64 " (shortest gap left: %" PRId64 ", LLAMA_RTB_CKPTGAP)\n",
                    ord[victim]->n_tokens, best_gap);
            slot.ckpt_recycle(*ord[victim]);
            cps.erase(ord[victim]);
        }

        while (ckpt_branch_on() && !ckpt_msg_on() && slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // [CKPTDYN] the grid checkpoint whose loss costs least for its distance from the tail
            auto it = slot.prompt.checkpoints.begin();
            std::advance(it, ckpt_branch_victim(slot.prompt.checkpoints, std::max<int64_t>(n_tokens_new, slot.prompt.n_tokens())));
            SLT_INF(slot, "erasing context checkpoint at n_tokens = %" PRId64 "%s (thinning, %.3f MiB)\n",
                    it->n_tokens, it->branch ? " (message boundary)" : "", (float) it->size() / 1024 / 1024);
            slot.ckpt_recycle(*it);
            slot.prompt.checkpoints.erase(it);
        }

        // the new checkpoint is assumed to be as large as the newest one (state size barely depends on position)
        auto ckpt_msg_over_ram = [&]() -> bool {
            const size_t cap = ckpt_msg_max_bytes();
            if (cap == 0 || slot.prompt.checkpoints.size() < 2) {
                return false;
            }
            size_t total = 0;
            for (const auto & cp : slot.prompt.checkpoints) {
                total += cp.size();
            }
            return total + slot.prompt.checkpoints.back().size() > cap;
        };
        while (ckpt_msg_on() && params_base.n_ctx_checkpoints > 0 && !slot.prompt.checkpoints.empty() &&
                (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints || ckpt_msg_over_ram())) {
            // [CKMSG] drop unpinned periodic checkpoints first, then unpinned message-start checkpoints (never the newest),
            // picking the candidate whose removal leaves the smallest gap between its neighbours; pinned entries go only
            // when no unpinned candidate remains.
            auto & cps = slot.prompt.checkpoints;
            using cp_it = std::remove_reference_t<decltype(cps)>::iterator;
            std::vector<cp_it> ord;
            ord.reserve(cps.size());
            for (auto it = cps.begin(); it != cps.end(); ++it) {
                ord.push_back(it);
            }
            std::stable_sort(ord.begin(), ord.end(), [](const cp_it & a, const cp_it & b) {
                return a->n_tokens < b->n_tokens;
            });

            size_t  victim   = ord.size();
            int64_t best_gap = INT64_MAX;
            for (int pass = 0; pass < 2 && victim >= ord.size(); ++pass) {
                for (size_t k = 0; k + 1 < ord.size(); ++k) {
                    if (ord[k]->pinned) {
                        continue;
                    }
                    if (pass == 0 && ord[k]->branch) {
                        continue;
                    }
                    int64_t prev = k > 0 ? ord[k - 1]->n_tokens : 0;
                    int64_t next = ord[k + 1]->n_tokens;
                    const int64_t self = ord[k]->n_tokens;
                    if (n_tokens_new > prev && n_tokens_new < self) {
                        prev = n_tokens_new;
                    }
                    if (n_tokens_new > self && n_tokens_new < next) {
                        next = n_tokens_new;
                    }
                    const int64_t gap = next - prev;
                    if (gap < best_gap) {
                        best_gap = gap;
                        victim   = k;
                    }
                }
            }
            if (victim >= ord.size() && !ord.back()->pinned) {
                victim   = ord.size() - 1;
                best_gap = -1;
            }
            if (victim >= ord.size()) {
                victim   = ord.size() >= 3 ? ord.size() - 2 : ord.size() - 1;
                best_gap = -1;
            }

            SLT_DBG(slot, "[CKMSG] evicting checkpoint at n_tokens = %" PRId64 " (branch = %d, pinned = %d, gap = %" PRId64 ", remaining = %zu/%d)\n",
                    ord[victim]->n_tokens, (int) ord[victim]->branch, (int) ord[victim]->pinned, best_gap, cps.size() - 1, params_base.n_ctx_checkpoints);
            slot.ckpt_recycle(*ord[victim]);
            cps.erase(ord[victim]);
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.ckpt_recycle(slot.prompt.checkpoints.front());
            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if (it->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", it->n_tokens);
                    slot.ckpt_recycle(*it);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto & cur = slot.prompt.checkpoints.emplace_back();

        cur.id_task = id_task;
        if (ckpt_msg_on()) {
            if (superseded_pinned) { cur.pinned = true; }
            if (superseded_branch) { cur.branch = true; }
        }

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(n_tokens_new, pos_min, pos_max);

        static const bool ckpt_async_on = [] {
            const char * e = getenv("LLAMA_CKPT_ASYNC");
            return e == nullptr || atoi(e) != 0;
        }();
        if (!ckpt_async_on) {
            llama_synchronize(ctx_tgt); // (update_tgt syncs anyway) keep the previous batch's compute out of the copy time
        }
        const int64_t t_ckpt_us = ggml_time_us();
        size_t  pf_bytes   = 0;
        int64_t pf_wait_us = 0;
        const bool pf_taken = slot.ckpt_prefault_take(&pf_bytes, &pf_wait_us);
        const bool had_spare = !slot.ckpt_spare.empty();
        const bool sj_active = params_base.sj_kvarn_bits_k > 0 || params_base.speculative.draft.sj_kvarn;
        const llama_state_seq_flags flags = (force_sj_exact && sj_active)
                ? (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT)
                : (exact ? ckpt_flags() : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // IDX_TAIL [GH171]: the raw indexer keys a later cut back to this checkpoint needs (qwen4exp indexer ring only)
        cur.update_tgt(ctx_tgt, slot.id, flags | LLAMA_STATE_SEQ_FLAGS_ASYNC | LLAMA_STATE_SEQ_FLAGS_IDX_TAIL, &slot.ckpt_spare); // ASYNC: only with LLAMA_CKPT_ASYNC=1
        const bool reused = had_spare && slot.ckpt_spare.empty();
        if (pf_taken) {
            SLT_INF(slot, "[CKPT_PF_NEXT] prefaulted %.3f MiB (wait %.2f ms, %s for %.3f MiB)\n",
                    (double) pf_bytes / (1024.0 * 1024.0), pf_wait_us / 1000.0,
                    reused ? "reused" : "missed", (double) cur.data_tgt.size() / (1024.0 * 1024.0));
        }
        slot.ckpt_size_prev = slot.ckpt_size_last;
        slot.ckpt_size_last = cur.data_tgt.size();
        if (ckpt_needs_dft()) {
            // [#240] the exact section rides on a hybrid drafter's recurrent state; a plain-KV drafter checkpoint
            // (LLAMA_CKPT_DFT_KV=1) keeps the whole cache as before
            cur.update_dft(ctx_dft, slot.id, ckpt_dft_flags(flags));
        } else if (force_sj_exact && ctx_dft && params_base.speculative.draft.sj_kvarn) {
            // [CKMSG] plain-KV SJ-KVaRN drafter (e.g. 1-layer MTP on 24dense): save only the tiny exact SJ-KVaRN
            // open-row suffix when past the sink (n >= sealed_end), so off-grid exact message checkpoints restore cleanly.
            const int32_t dft_sealed = llama_sj_kvarn_seq_sealed_end(ctx_dft, slot.id);
            if (dft_sealed >= 0 && n_tokens_new >= (int64_t) dft_sealed) {
                cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT);
                // the draft cache holds no image rows, so after an image its sealed end can lie past its cells; keep the suffix only if the restore will take it as exact
                if (llama_sj_kvarn_ckpt_sealed_end(cur.data_dft.data(), cur.data_dft.size(), nullptr) < 0) {
                    cur.data_dft.clear();
                }
            }
        }
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        // a context that cannot serialize its KV state reports size zero; keeping the
        // metadata-only entry would let a later restore skip the data load while
        // proceeding on pos/n_tokens bookkeeping. drop it instead.
        if (cur.empty()) {
            SLT_WRN(slot, "dropping empty context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ") - context cannot serialize KV state\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens);
            slot.prompt.checkpoints.pop_back();
            return;
        }

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB, %.2f ms%s)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024, (ggml_time_us() - t_ckpt_us) / 1000.0, reused ? ", reused buffer" : "");
    }

    // --warm-prefill: release every slot that is running a background warm task. The tokens
    // it already processed stay in the slot's cache (prompt tokens and memory agree at every
    // batch boundary), so a following request that extends them reuses them as usual.
    void stop_warm_slots(const char * reason, server_warm_stagger::stop_reason why, int id_slot_action = -1) {
        // a slot save / restore / erase also forgets what is parked for that slot (all slots if it is unknown)
        if (why != server_warm_stagger::STOP_NEW_REQUEST && !warm_parked.empty()) {
            std::vector<warm_parked_task> kept;
            for (auto & parked : warm_parked) {
                int  id   = parked.task.id_slot;
                bool keep = false;
                server_warm_stagger::drop_parked_for(&id, &keep, 1, id_slot_action);
                if (keep) {
                    kept.push_back(std::move(parked));
                } else {
                    SRV_INF("warm prefill: parked task for slot %d dropped (%s)\n", id, reason);
                }
            }
            warm_parked = std::move(kept);
        }
        for (auto & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.warm) {
                SLT_INF(slot, "warm prefill stopped (%s) at n_tokens = %d of %d\n", reason, slot.prompt.n_tokens(), slot.task->n_tokens());
                if (warm_stagger.park_on_stop(why)) {
                    // staggered, stopped by a new request: keep the rest for later, launch_warm_task() drops it if
                    // the slot moves on or its prompt state changes
                    server_task rest(slot.task->type);
                    rest.id      = slot.task->id;
                    rest.index   = slot.task->index;
                    rest.params  = slot.task->params;
                    rest.tokens  = slot.task->tokens.clone();
                    rest.id_slot = slot.id;
                    const int id_last = slot.id_last_task;
                    const uint64_t ps_last = slot.prompt_state_last_task;
                    slot.release();
                    slot.id_last_task = id_last; // the stopped warm task is not a new turn of the conversation
                    slot.prompt_state_last_task = ps_last;
                    slot.i_batch = -1;
                    park_warm_task(std::move(rest), slot.prompt_state);
                    continue;
                }
                slot.release();
                slot.i_batch = -1;
            }
        }
    }

    // LLAMA_SERVER_WARM_STAGGER: a newer warm task for the same slot replaces the parked one
    void park_warm_task(server_task && task, uint64_t slot_state) {
        for (auto & parked : warm_parked) {
            if (parked.task.id_slot == task.id_slot) {
                parked.task       = std::move(task);
                parked.slot_state = slot_state;
                return;
            }
        }
        warm_parked.push_back(warm_parked_task{ std::move(task), slot_state });
    }

    // LLAMA_SERVER_WARM_STAGGER: offer the parked warm tasks again (start of every round)
    void retry_parked_warm() {
        if (warm_parked.empty()) {
            return;
        }
        std::vector<warm_parked_task> parked = std::move(warm_parked);
        warm_parked.clear();
        for (auto & entry : parked) {
            launch_warm_task(std::move(entry.task), true, entry.slot_state);
        }
    }

    void launch_warm_task(server_task && task, bool is_parked = false, uint64_t parked_state = 0) {
        server_slot * slot = task.id_slot >= 0 ? get_slot_by_id(task.id_slot) : nullptr;
        if (slot == nullptr) {
            SRV_INF("warm prefill dropped: no slot %d\n", task.id_slot);
            return;
        }
        if (warm_stagger.on()) {
            // staggered: the slot itself must be free; writers on other slots are fine, a prompt still being
            // read is not (the task waits parked until that prompt is done)
            if (slot->is_processing()) {
                SLT_INF(*slot, "%s", "warm prefill dropped: slot busy\n");
                return;
            }
            int n_other_prompt = 0, n_other_writers = 0;
            for (auto & other : slots) {
                if (other.is_processing()) {
                    (other.state == SLOT_STATE_GENERATING ? n_other_writers : n_other_prompt)++;
                }
            }
            const uint64_t expected_state = is_parked ? parked_state : slot->prompt_state_last_task;
            const auto act = warm_stagger.relaunch_rule(expected_state, slot->prompt_state, n_other_prompt, n_other_writers);
            if (act == server_warm_stagger::DROP) {
                SLT_INF(*slot, "warm prefill dropped: slot prompt changed %s (expected %llu, slot %llu)\n",
                        is_parked ? "after park" : "before warm launch",
                        (unsigned long long) expected_state, (unsigned long long) slot->prompt_state);
                return;
            }
            if (slot->id_last_task == task.params.warm_src_task && act == server_warm_stagger::WAIT) {
                park_warm_task(std::move(task), expected_state);
                return;
            }
        } else
        // run only when the whole server is idle: warm work must never compete with a request
        for (auto & other : slots) {
            if (other.is_processing()) {
                SLT_INF(*slot, "%s", "warm prefill dropped: server busy\n");
                return;
            }
        }
        // the slot must still hold the conversation whose reply we are warming
        if (slot->id_last_task != task.params.warm_src_task) {
            SLT_INF(*slot, "warm prefill dropped: slot moved on (last task %d, warm source %d)\n", slot->id_last_task, task.params.warm_src_task);
            return;
        }
        const size_t n_common = slot->prompt.tokens.get_common_prefix(task.tokens);
        if (n_common >= task.tokens.size()) {
            SLT_INF(*slot, "%s", "warm prefill dropped: already cached\n");
            return;
        }
        SLT_INF(*slot, "warm prefill: %zu tokens, %zu already cached\n", task.tokens.size(), n_common);
        if (!launch_slot_with_task(*slot, std::move(task))) {
            SLT_WRN(*slot, "%s", "warm prefill: failed to launch\n");
        }
    }

    // fork: upstream's in-file checkpoint/draft appendix (save/load_slot_checkpoints, save/load_slot_draft, #26004/#30574)
    // is not used; our slot save writes the .ckpt (checkpoints + speculative state) and .dft (drafter) sidecars instead

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    if (task.params.warm) {
                        launch_warm_task(std::move(task));
                        break;
                    }

                    // LLAMA_SERVER_WARM_STAGGER: a request pinned to a slot busy with a foreground task is deferred
                    // without stopping warm slots (it could not start anyway)
                    if (warm_stagger.on() && task.id_slot >= 0) {
                        server_slot * pinned = get_slot_by_id(task.id_slot);
                        if (warm_stagger.defer_pinned_keep_warm(pinned != nullptr, pinned && pinned->is_processing(),
                                                                pinned && pinned->task && pinned->task->params.warm)) {
                            SRV_DBG("pinned slot %d busy, defer task, warm slots kept, id_task = %d\n", task.id_slot, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // any foreground request stops background warm prefill first, so it never waits
                    // for more than the ubatch that is already in flight
                    stop_warm_slots("new request", server_warm_stagger::STOP_NEW_REQUEST);

                    // stop any idle GPU keep-warm kernel before slot selection / cache loads touch the GPU
                    keep_warm_stop();

                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        // fork (CONCFIX): say at the default log level that requests are waiting for a slot (at most once a
                        // minute; deferred tasks come back here on every retry), with the flag that adds slots
                        {
                            static std::atomic<int64_t> t_busy_log_us{0};
                            const int64_t t_now_us  = ggml_time_us();
                            int64_t       t_last_us = t_busy_log_us.load();
                            if ((t_last_us == 0 || t_now_us - t_last_us > 60 * 1000 * 1000) &&
                                    t_busy_log_us.compare_exchange_strong(t_last_us, t_now_us)) {
                                SRV_INF("all %d slot(s) busy: request %d waits for a free slot (%zu queued)%s%s\n",
                                        params_base.n_parallel, id_task, queue_tasks.queue_tasks_deferred_size() + 1,
                                        params_base.n_parallel == 1 ? "; " : "",
                                        params_base.n_parallel == 1 ?
                                            common_card_preset_multiuser_hint(params_base.card_preset).c_str() : "");
                            }
                        }
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (!params_base.slot_ctx.empty()) {
                            // --slot-ctx: children take slots whose cap fits the parent prompt; error if too few exist
                            const std::vector<char> allowed = slot_ctx_allowed(task, slot->id);
                            bool any_size = allowed.empty(); // true: any slot whose cap holds the prompt (long slot too)
                            const auto fits = [&](const server_slot & s) {
                                return any_size ? s.n_ctx >= (int) task.tokens.size() : (bool) allowed[s.id];
                            };
                            const auto count_fit = [&]() {
                                size_t n = 0;
                                for (const auto & s : slots) {
                                    n += s.id != slot->id && fits(s);
                                }
                                return n;
                            };
                            size_t n_fit = count_fit();
                            if (n_fit < n_child_tasks && !any_size) {
                                any_size = true; // too few short slots: the long slot is the fallback
                                n_fit = count_fit();
                            }
                            if (n_fit < n_child_tasks) {
                                send_error(task, string_format("--slot-ctx: %zu child tasks need slots that fit %zu tokens, only %zu exist",
                                        n_child_tasks, task.tokens.size(), n_fit), ERROR_TYPE_INVALID_REQUEST);
                                break;
                            }
                            child_slots = get_free_slots(slots.size(), slot->id);
                            child_slots.erase(std::remove_if(child_slots.begin(), child_slots.end(),
                                [&](const server_slot * s) { return !fits(*s); }), child_slots.end());
                            child_slots.resize(std::min(child_slots.size(), n_child_tasks));
                        }
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (params_base.cache_idle_slots && prompt_cache) {
                        for (auto & slot : slots) {
                            if (!slot.is_processing()) {
                                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                                // [PARK] MEGAK3-PARK: an idle slot parks in the pinned pool (the RAM cache only when the
                                // pool does not take it); checkpoints move only when the slot is cleared right after
                                const bool clears = params_base.kv_unified && params_base.slot_ctx.empty();
                                bool parked = false;
                                if (park_pool && slot.prompt.n_tokens() > 0) {
                                    bool covered = false;
                                    parked = slot.park_save(*park_pool, prompt_cache.get(), "idle slot (cache-idle-slots)", &covered, clears) != 0 || covered;
                                }
                                const bool saved = parked || slot.prompt_save(*prompt_cache);
                                if (saved) {
                                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                                    prompt_cache->update();
                                }

                                if (params_base.kv_unified && saved && params_base.slot_ctx.empty()) {
                                    // [TAG_IDLE_SLOT_CLEAR] (--slot-ctx: off, every slot owns its reserved cells)
                                    // only clear when the state actually made it into the
                                    // prompt cache - a failed save means the cache cannot
                                    // hold it, and clearing would destroy the only copy
                                    slot.prompt_clear();
                                }
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    queue_tasks.cancel_handled(task.id_target);
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (prompt_cache && prompt_cache->disk_enabled()) {
                        const auto & disk = prompt_cache->disk;
                        const auto   si   = disk.space_check();
                        res->disk_enabled          = true;
                        res->disk_guard_active     = disk.guard_active;
                        res->disk_guard_skips      = disk.n_guard_skips;
                        res->disk_guard_skip_bytes = disk.bytes_guard_skips;
                        if (si.state != server_prompt_disk_tier::SPACE_UNKNOWN) {
                            res->disk_free_bytes  = (double) si.available;
                            res->disk_floor_bytes = (double) si.reserve;
                        }
                    }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        // fork (ELASTICMEM): N7 admission /slots capacity hint must report guar_i - held_i per slot
                        // so a client retrying after a 503 knows what fits (B3).
                        json slot_json = slot.to_json(slots_debug == 0);
                        if (replica_id >= 0) {
                            slot_json["id"]       = slot_id_offset + slot.id;
                            slot_json["local_id"] = slot.id;
                            slot_json["replica"]  = replica_id;
                        }
                        slots_data.push_back(std::move(slot_json));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    stop_warm_slots("slot save", server_warm_stagger::STOP_SLOT_SAVE, task.slot_action.id_slot);
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    slot->bump_prompt_state();
                    keep_warm_stop();

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    // the drafter's memory goes to its own sidecar: context checkpoints no longer carry a
                    // plain-KV drafter unless it is a ring (ckpt_needs_dft), and the state file holds the target only
                    if (ctx_dft) {
                        if (llama_state_seq_save_file(ctx_dft, (filepath + ".dft").c_str(), slot->id, nullptr, 0) == 0) {
                            send_error(task, "Unable to save drafter sidecar", ERROR_TYPE_SERVER);
                            break;
                        }
                    }

                    // Both rollback checkpoints and the tip need the MTP carry and adaptive-depth state.
                    std::vector<uint8_t> spec_state;
                    common_speculative_get_state(spec.get(), slot->id, spec_state);
                    std::array<uint8_t, SHA256_DIGEST_SIZE> digest, draft_digest = {};
                    if (!state_file_digest(filepath, digest) ||
                            (ctx_dft && !state_file_digest(filepath + ".dft", draft_digest)) ||
                            !checkpoints_save_sidecar(slot->prompt.checkpoints, spec_state, filepath + ".ckpt", digest, draft_digest)) {
                        send_error(task, "Unable to save checkpoint sidecar", ERROR_TYPE_SERVER);
                        break;
                    }
                    SLT_INF(*slot, "saved %zu context checkpoints and speculative state to sidecar\n", slot->prompt.checkpoints.size());

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = replica_id >= 0 ? (slot_id_offset + id_slot) : id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite;
                    res->t_ms     = (ggml_time_us() - t_start) / 1000.0;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    stop_warm_slots("slot restore", server_warm_stagger::STOP_SLOT_RESTORE, task.slot_action.id_slot);
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    keep_warm_stop();

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            // fork: the serialized text envelope also occupies token-sized words.
                            const size_t text_overhead = server_tokens(llama_tokens{}, false).serialize().size() / sizeof(llama_token);
                            if (mctx == nullptr && n_packed > (size_t) slot->n_ctx + text_overhead) {
                                throw std::runtime_error("Restored prompt does not fit in the slot context");
                            }
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                        slot->t_kv_nonempty_us = 0; slot->n_prompt_prev = 0; // fork (ELASTICMEM): file restore starts fresh age
                        slot->bump_prompt_state();
                        slot->loop_guard = {};
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    std::vector<uint8_t> spec_state;
                    std::vector<uint8_t> spec_current;
                    std::array<uint8_t, SHA256_DIGEST_SIZE> digest, draft_digest = {};
                    const uint64_t n_embd = std::max(llama_model_n_embd_nextn(llama_get_model(ctx_tgt)), ctx_dft ? llama_model_n_embd_nextn(llama_get_model(ctx_dft)) : 0);
                    const uint64_t n_batch = std::max(llama_n_batch(ctx_tgt), ctx_dft ? llama_n_batch(ctx_dft) : 0);
                    const std::array<uint64_t, 3> limits = {
                        checkpoint_state_limit(ctx_tgt), checkpoint_state_limit(ctx_dft),
                        (n_embd*sizeof(float) + 8)*(n_batch + 1) + 64*1024,
                    };
                    const bool has_sidecar = state_file_digest(filepath, digest) &&
                            (!ctx_dft || state_file_digest(filepath + ".dft", draft_digest)) &&
                            checkpoints_load_sidecar(slot->prompt.checkpoints, spec_state, filepath + ".ckpt", digest, draft_digest, ctx_dft != nullptr, limits, std::max(0, params_base.n_ctx_checkpoints), slot->prompt.n_tokens());
                    bool has_dft_state = ctx_dft == nullptr;
                    if (ctx_dft && has_sidecar) {
                        const std::string path_dft = filepath + ".dft";
                        size_t n_tok_dft = 0;
                        // A non-null token buffer loads the state instead of only probing its token count.
                        llama_token tok_dft_dummy = 0;
                        has_dft_state = llama_state_seq_load_file(ctx_dft, path_dft.c_str(), slot->id, &tok_dft_dummy, 1, &n_tok_dft) > 0;
                        if (has_dft_state && slot->n_ctx_cap > 0 && n_tok_dft > (size_t) slot->n_ctx_cap) {
                            // --slot-ctx: the drafter state is larger than the slot's cap; the error path below clears
                            // the target and drafter memory of the slot
                            SLT_WRN(*slot, "drafter state has %zu tokens, more than the slot cap %d\n", n_tok_dft, slot->n_ctx_cap);
                            has_dft_state = false;
                        }
                        if (has_dft_state) {
                            SLT_INF(*slot, "restored the drafter state from %s\n", path_dft.c_str());
                        } else {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot->id, -1, -1);
                            SLT_WRN(*slot, "no drafter sidecar %s: drafter memory of the slot cleared\n", path_dft.c_str());
                        }
                    }

                    const bool spec_ok = common_speculative_restore_state(spec.get(), slot->id, spec_state);
                    const bool needs_spec = common_speculative_get_state(spec.get(), slot->id, spec_current);
                    if (!spec_ok || (ctx_dft && (!has_sidecar || !has_dft_state)) || (needs_spec && !has_sidecar)) {
                        slot->prompt_clear();
                        if (ctx_dft) {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot->id, -1, -1);
                        }
                        send_error(task, "Unable to restore speculative state: save the slot again with this server version", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (has_sidecar) {
                        SLT_INF(*slot, "restored %zu context checkpoints and speculative state from sidecar\n", slot->prompt.checkpoints.size());
                    } else if (params_base.n_ctx_checkpoints > 0 && slot->prompt.tokens.size() > 0) {
                        // Legacy non-speculative saves can still supply a tip checkpoint for exact continuations.
                        const llama_pos p_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot->id);
                        const llama_pos p_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot->id);
                        if (p_min >= 0 && p_max >= p_min) {
                            create_checkpoint(*slot, 0, p_min, p_max);
                        }
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = replica_id >= 0 ? (slot_id_offset + id_slot) : id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    if (callback_slot_state) {
                        const llama_tokens restored_toks = slot->prompt.tokens.get_text_tokens();
                        callback_slot_state(replica_id, slot->id, false, &restored_toks, slot->t_last_used);
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    stop_warm_slots("slot erase", server_warm_stagger::STOP_SLOT_ERASE, task.slot_action.id_slot);
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    keep_warm_stop();
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    if (callback_slot_state) {
                        const llama_tokens empty_toks;
                        callback_slot_state(replica_id, slot->id, false, &empty_toks, slot->t_last_used);
                    }

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = replica_id >= 0 ? (slot_id_offset + id_slot) : id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    // LLAMA_SERVER_SHORT_FIRST=<tokens> (default 4096; 0 = off, slots fill a call in id order as before): when the
    // prompt part of a call is built, a prompt with at most that many tokens still to read goes before longer ones,
    // in arrival order within each group, so a short chat beside a long agent read gets the next call instead of
    // waiting for the whole read. A prompt that has waited LLAMA_SERVER_SHORT_FIRST_AGING_S (default 30) since it was
    // given to its slot counts as short, so a long read is never held back for good. Only the order in which slots
    // fill a call changes, never what is read. Children still come after all parents (as iterate() does).
    static int64_t short_first_tokens() {
        static const int64_t v = [] {
            const char * e = getenv("LLAMA_SERVER_SHORT_FIRST");
            return e ? std::max<int64_t>(0, atoll(e)) : (int64_t) 4096;
        }();
        return v;
    }

    static int64_t short_first_aging_us() {
        static const int64_t v = [] {
            const char * e = getenv("LLAMA_SERVER_SHORT_FIRST_AGING_S");
            return (int64_t) ((e ? std::max(0.0, atof(e)) : 30.0) * 1e6);
        }();
        return v;
    }

    // prompt tokens this slot still has to read (STARTED: an estimate from the slot's own cached prefix)
    static int64_t prompt_tokens_left(server_slot & slot) {
        const int64_t n = slot.task->n_tokens();
        if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
            return std::max<int64_t>(0, n - slot.prompt.n_tokens());
        }
        const int64_t keep = slot.task->params.cache_prompt && !slot.task->is_stateless()
            ? (int64_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0;
        return std::max<int64_t>(0, n - keep);
    }

    // order of the prompt-batching pass: (short or aged, arrival time); slots not reading a prompt keep id order after
    // them. Returns false when short-first is off (the caller then uses iterate()).
    bool prompt_order(std::vector<server_slot> & slots, int pass, std::vector<server_slot *> & out) {
        out.clear();
        const int64_t thr = short_first_tokens();
        if (thr <= 0) {
            return false;
        }
        const int64_t now = ggml_time_us();
        struct item { int cls; int64_t t; int id; server_slot * s; };
        std::vector<item> items;
        for (auto & slot : slots) {
            const bool is_child = slot.is_processing() && slot.task->is_child();
            if (is_child != (pass == 1)) {
                continue;
            }
            item it = { 2, 0, slot.id, &slot };
            if (slot.task && (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT)) {
                // aging counts time without progress, not read time: a long read that keeps filling the rest of
                // each call is not starved and must not jump ahead of new short prompts
                const bool aged = now - std::max(slot.t_admit_us, slot.t_fill_us) >= short_first_aging_us();
                it.cls = (aged || prompt_tokens_left(slot) <= thr) ? 0 : 1;
                it.t   = slot.t_admit_us;
            }
            items.push_back(it);
        }
        std::stable_sort(items.begin(), items.end(), [](const item & a, const item & b) {
            return a.cls != b.cls ? a.cls < b.cls : (a.t != b.t ? a.t < b.t : a.id < b.id);
        });
        for (const auto & it : items) {
            out.push_back(it.s);
        }
        return true;
    }

    // iterate() for the prompt-batching pass, in prompt_order()
    void iterate_prompts(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        std::vector<server_slot *> order;
        if (!prompt_order(slots, 0, order)) {
            iterate(slots, callback);
            return;
        }
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                prompt_order(slots, 1, order);
            }
            iterate(order, callback);
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    // NaN guard: end the request with an error and drop the slot's cached state (target and draft), so the next
    // request re-reads its prompt from token 0
    void nan_guard_abort(server_slot & slot) {
        SLT_ERR(slot, "non-finite logits at generated token %d: ending the request, dropping %d cached tokens\n",
                (int) slot.stats.n_gen + 1, slot.prompt.n_tokens());
        send_error(slot, "the model produced non-finite logits (NaN/inf); the request was stopped and its cache dropped",
                ERROR_TYPE_SERVER);
        slot.prompt_clear();
        if (slot.ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, -1, -1);
        }
        slot.release();
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    // --heat-gate (#236)
    server_heat_gate_cfg   heat_cfg;
    server_heat_gate_nvml  heat_nvml;
    server_heat_gate_stats heat_stats;
    int64_t t_decode_pass = 0; // llama_decode + sync wall time (us) of the current update_slots pass, for the per-round split
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
    bool selfcommit_sync_held = false;
    bool spec_ovl_win_active  = false;
    void selfcommit_sync_release() {
        if (selfcommit_sync_held) {
            llama_synchronize_hold(ctx_tgt, false);
            selfcommit_sync_held = false;
        }
    }
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    // [#257] PFXDEDUP (LLAMA_SLOT_CTX_SHARE_DEDUP=1, default off): when D-share must clear an idle shared slot, clear
    // first the one whose content another idle slot already holds. covered(A) = the most tokens of A's content that
    // some other idle slot B could hand a request for A's content without a re-read (the common prefix when B can cut
    // there, else B's newest checkpoint inside it: the same rule as eval_cache_slot_reuse). Victim = the idle shared
    // slot with the fewest unique tokens (n_tokens - covered); ties go to the least recently used, so with no overlap
    // between slots the pick is the plain LRU one. Reserved slots are never cleared, and cannot cover a shared slot
    // because slot_ctx_allowed never routes shared-size requests to reserved slots.
    static bool slot_ctx_share_dedup_on() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_SLOT_CTX_SHARE_DEDUP");
            return e != nullptr && *e != '\0' && strcmp(e, "0") != 0;
        }();
        return on;
    }

    int64_t slot_ctx_share_dedup_unique = -1; // unique tokens of the last pick (0 = fully held elsewhere)

    template <typename BusyOf>
    server_slot * slot_ctx_share_dedup_pick(const BusyOf & busy_of) {
        server_slot * best = nullptr;
        int64_t best_unique = 0;
        int64_t best_cov    = 0;
        for (auto & a : slots) {
            if (!a.ctx_shared || busy_of(a) || a.prompt.n_tokens() <= 0) {
                continue;
            }
            int64_t cov = 0;
            for (const auto & b : slots) {
                if (b.id == a.id || !b.ctx_shared || busy_of(b) || b.prompt.n_tokens() <= 0 || !are_lora_equal(a.lora, b.lora)) {
                    continue;
                }
                cov = std::max<int64_t>(cov, (int64_t) eval_cache_slot_reuse(b, a.prompt.tokens));
            }
            cov = std::min<int64_t>(cov, a.prompt.n_tokens());
            const int64_t unique = a.prompt.n_tokens() - cov;
            if (!best || unique < best_unique || (unique == best_unique && a.t_last_used < best->t_last_used)) {
                best        = &a;
                best_unique = unique;
                best_cov    = cov;
            }
        }
        slot_ctx_share_dedup_unique = best ? best_unique : -1;
        if (best && best_cov > 0) {
            SRV_INF("--slot-ctx: idle shared slot %d is a redundant prefix holder (%" PRId64 " of %d tokens held by another idle slot), cleared first (LLAMA_SLOT_CTX_SHARE_DEDUP)\n",
                    best->id, best_cov, best->prompt.n_tokens());
        }
        return best;
    }

    // D-share (--slot-ctx with 0 entries): the shared slots' caps follow what the other shared users hold.
    // A busy shared slot claims its task's prompt while it starts (the old cache tail past the common prefix is trimmed
    // before any new cell is written; admission checks the same number + 64) and the cells it holds once generating.
    // An idle shared slot's cells are reclaimable: saved to the prompt cache (if on) and cleared, LRU first, only when
    // the busy shared users need them. Reserved slots are never touched. `incoming` = an idle shared slot about to take
    // a task needing `incoming_need` cells: it counts as busy, and its cap also leaves out the idle cells still held,
    // so a prompt-cache load into it stays inside the shared room.
    void slot_ctx_share_update(server_slot * incoming = nullptr, int64_t incoming_need = 0) {
        if (slot_ctx_share_budget <= 0) {
            return;
        }
        const auto busy_of = [&](const server_slot & s) { return &s == incoming || s.is_processing(); };
        const auto claim = [&](const server_slot & s) -> int64_t {
            if (&s == incoming) {
                return incoming_need;
            }
            if (s.task && (s.state == SLOT_STATE_STARTED || s.state == SLOT_STATE_PROCESSING_PROMPT)) {
                return s.task->n_tokens();
            }
            return s.prompt.n_tokens();
        };
        int64_t busy = 0;
        int64_t idle = 0;
        for (const auto & s : slots) {
            if (s.ctx_shared) {
                (busy_of(s) ? busy : idle) += busy_of(s) ? claim(s) : s.prompt.n_tokens();
            }
        }
        while (busy + idle > slot_ctx_share_budget) {
            server_slot * lru = nullptr;
            if (slot_ctx_share_dedup_on()) {
                lru = slot_ctx_share_dedup_pick(busy_of);
            } else
            for (auto & s : slots) {
                if (s.ctx_shared && !busy_of(s) && s.prompt.n_tokens() > 0 && (!lru || s.t_last_used < lru->t_last_used)) {
                    lru = &s;
                }
            }
            if (!lru) {
                break;
            }
            SRV_WRN("--slot-ctx: clearing idle shared slot %d (%d tokens) for the busy shared users\n", lru->id, lru->prompt.n_tokens());
            idle -= lru->prompt.n_tokens();
            if (prompt_cache && slot_ctx_share_dedup_on() && slot_ctx_share_dedup_unique == 0) {
                // [#257] every token is held by another idle slot (its checkpoints included): no prompt-cache copy
                SRV_INF("--slot-ctx: slot %d not saved to the prompt cache (content held by another idle slot)\n", lru->id);
            } else if (prompt_cache) {
                lru->prompt_save(*prompt_cache);
                prompt_cache->update();
            }
            lru->prompt_clear();
        }
        bool ctx_changed = false;
        for (auto & s : slots) {
            if (!s.ctx_shared) {
                continue;
            }
            int64_t others = 0;
            for (const auto & t : slots) {
                if (t.ctx_shared && t.id != s.id && busy_of(t)) {
                    others += claim(t);
                }
            }
            if (&s == incoming) {
                others += std::max<int64_t>(idle, 0);
            }
            const int64_t cap = std::clamp<int64_t>(slot_ctx_share_budget - others, 0, n_ctx_slot());
            if (s.n_ctx != (int32_t) cap) {
                ctx_changed = true;
            }
            s.n_ctx     = (int32_t) cap;
            s.n_ctx_cap = (int32_t) cap;
        }
        if (ctx_changed) {
            emit_slot_contexts();
        }
    }

    void update_slots() {
        LLAMA_HOSTPROF_SCOPE("srv.update_slots");
        retry_parked_warm(); // no-op unless LLAMA_SERVER_WARM_STAGGER parked a task
        slot_ctx_share_update();

        llama_set_decode_phase(ctx_tgt, LLAMA_DECODE_PHASE_AUTOMATIC);
        if (ctx_dft) {
            llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_AUTOMATIC);
        }

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // SJ-KVaRN idle compression, per slot: every sequence has its own stream, so an idle slot seals its
        // adaptive tail even while other slots keep generating
        if (params_base.sj_kvarn_bits_k > 0 && params_base.sj_kvarn_tail_max > 0) {
            for (auto & slot : slots) {
                if (slot.is_processing() || !slot.sj_kvarn_idle_pending) {
                    continue;
                }
                slot.sj_kvarn_idle_pending = false;
                const llama_pos end = slot.sj_kvarn_accepted_end;
                if (end >= 0 && slot.spec_ckpt.empty() &&
                        end == slot.prompt.tokens.pos_next() &&
                        end == llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1) {
                    // The last turn (from the end of its prompt) stays unsealed: the next request usually
                    // re-renders it, and an edit there must not reach sealed rows. Checkpoints stay valid
                    // when they sit at or above the new sealed end or on a group boundary (whole sealed
                    // groups can be dropped by seq_rm); the server creates them on boundaries.
                    const int64_t start = ggml_time_us();
                    keep_warm_stop();
                    const int32_t result = llama_sj_kvarn_compress_idle_keep(ctx_tgt, slot.id, end, slot.sj_kvarn_keep_from);
                    if (result < 0) {
                        SLT_WRN(slot, "%s", "SJ-KVaRN idle compression failed\n");
                    } else if (result > 0) {
                        SLT_INF(slot, "SJ-KVaRN idle compression: end=%d, sealed end=%d (keep from %d), %.3f ms\n", end,
                                llama_sj_kvarn_seq_sealed_end(ctx_tgt, slot.id), slot.sj_kvarn_keep_from,
                                (ggml_time_us() - start) / 1000.0);
                    }
                    size_t n_dropped = 0;
                    for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                        if (!sj_kvarn_ckpt_reachable(slot.id, *it)) {
                            slot.ckpt_recycle(*it);
                            it = slot.prompt.checkpoints.erase(it);
                            ++n_dropped;
                        } else {
                            ++it;
                        }
                    }
                    if (n_dropped > 0) {
                        SLT_DBG(slot, "dropped %zu prompt checkpoints behind the sealed SJ-KVaRN end\n", n_dropped);
                    }
                }
            }
        }

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle       = true;
            bool any_processing = false;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    any_processing = true;
                    if (!slot.audio_wait) {
                        all_idle = false;
                        break;
                    }
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                if (!any_processing && keep_warm_pending) {
                    keep_warm_pending = false;
                    keep_warm_start();
                }

                return; // skip further processing

            } else {
                keep_warm_stop();
                keep_warm_pending = true;

                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        const int64_t chunkstall_t0 = chunkstall.on ? ggml_time_us() : 0;
        chunkstall_round_writer_rows = 0;
        chunkstall_round_prompt_rows = 0;
        chunkstall_round_ok          = true;
        chunkstall_round_wait_us     = 0;

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
            llama_set_loop_passes(ctx_tgt, slot_batched->loop_passes);
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        t_decode_pass = 0;
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = tree1seq_view_len(off, std::min(n_batch, batch.size() - off));

            // --heat-gate (#236): before a chunk that carries prompt tokens, wait while the GPU is too hot
            // (outside the decode timer; nothing computed changes, only when the chunk runs)
            if (heat_cfg.enabled()) {
                bool has_prompt = false;
                for (int32_t i = off; i < off + n_tokens && !has_prompt; i++) {
                    has_prompt = batch.tokens[i].is_prompt;
                }
                if (has_prompt) {
                    const int64_t t_wait0 = ggml_time_us();
                    const int64_t waited = server_heat_gate_wait(heat_cfg, [this]() { return heat_nvml.read(); }, heat_stats);
                    chunkstall_round_wait_us += ggml_time_us() - t_wait0;
                    if (waited > 0) {
                        SRV_INF("heat gate: waited %" PRId64 " ms before a prompt chunk (now %d C, gate %d/%d C; pauses %" PRIu64 ", timeouts %" PRIu64 ")\n",
                                waited, heat_stats.last_c, heat_cfg.high_c, heat_cfg.low_c, heat_stats.n_pauses, heat_stats.n_timeout);
                    }
                }
            }

            struct selfcommit_sync_guard {
                server_context_impl * self;
                ~selfcommit_sync_guard() { self->selfcommit_sync_release(); }
            } selfcommit_guard{this};

            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
                if (prefill_cancel_stopped) {
                    // every request in this batch was cancelled and its slot released: nothing left to process
                    prefill_cancel_stopped = false;
                    chunkstall_round_ok = false;
                    break;
                }
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                chunkstall_round_ok = false;
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                chunkstall_round_ok = false;
                break; // stop any further processing
            }
        }

        if (chunkstall.on && chunkstall_round_ok && batch.size() > 0) {
            chunkstall.observe(chunkstall_round_writer_rows, chunkstall_round_prompt_rows,
                    (ggml_time_us() - chunkstall_t0 - chunkstall_round_wait_us) / 1000.0);
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.n_predict_max > 0 ? slot.n_predict_max : 512;
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                slot.sj_kvarn_accepted_end = -1;
                slot.sj_kvarn_idle_pending = false;
            }
        }
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (slot.ctx_shared && !params_base.ctx_shift) {
                    // D-share: the other shared users grew since this slot last checked its cap; stop it like a full
                    // context (finish_reason length), never an error and never a purge of another slot
                    slot.truncated      = true;
                    slot.stop           = STOP_TYPE_LIMIT;
                    slot.has_next_token = false;
                    SLT_INF(slot, "--slot-ctx: shared room %d reached at %d tokens, stop\n", slot.n_ctx, slot.prompt.n_tokens());
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();
                    return;
                }
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);
                slot.spec_ckpt_tgt_n_tokens = -1; // positions moved: a reused speculative checkpoint is void

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                    slot.bump_prompt_state();
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // LLAMA_SERVER_WARM_STAGGER (off: warm_hold false, warm_piece = one ubatch): while writers are active the
        // warm slots add one piece every K-th round and sit the other rounds out
        const bool warm_writers = warm_stagger.on() && std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.state == SLOT_STATE_GENERATING;
        });
        const bool warm_hold = warm_stagger.hold(warm_writers);

        const bool has_checkpoint_restored_prompt = std::any_of(slots.begin(), slots.end(), [&](const server_slot & slot) {
            if (warm_hold && slot.task && slot.task->params.warm) {
                return false; // a held warm slot adds nothing this round, the writers need not sit out for it
            }
            return slot.prompt_checkpoint_restored && slot.state == SLOT_STATE_PROCESSING_PROMPT;
        });

        // SWP-CHUNKSTALL: writers waiting this round (state only; whether they join the batch is decided below)
        const bool chunkstall_writers_waiting = chunkstall.on && std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.state == SLOT_STATE_GENERATING && slot.task &&
                   slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME;
        });
        // a checkpoint-restored prompt never shares a batch with writers; with CHUNKSTALL the rounds alternate (one
        // capped chunk of the prompt alone, then one writer step alone) instead of the writers sitting out the whole read
        const bool chunkstall_restored_writers = chunkstall_writers_waiting && chunkstall.restored &&
                has_checkpoint_restored_prompt && chunkstall.restored_round_is_writers();

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (has_checkpoint_restored_prompt && !chunkstall_restored_writers) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);
        });

        std::vector<int32_t> draft_budget(slots.size(), -1);
        const char * budget_env = std::getenv("LLAMA_MOE_CACHE_DECODE_CHUNKS");
        const int32_t verify_capacity = generating.size() > 1 && (!budget_env || budget_env[0] != '0')
            ? llama_moe_cache_decode_capacity(ctx_tgt) : 0;
        if (verify_capacity > 0) {
            std::vector<int32_t> requested, retained;
            std::vector<std::vector<double>> acceptance;
            for (auto * slot : generating) {
                int wish = std::max(0, std::min(slot->get_n_draft_max(), common_speculative_n_max(spec.get())));
                if (slot->spec_draft.empty() && wish > 0) {
                    if (spec_adapt_ctrl::enabled()) {
                        if (!slot->spec_adapt.active()) {
                            slot->spec_adapt.reset(common_speculative_n_max(spec.get()));
                        }
                        wish = std::min(wish, slot->spec_adapt.pick());
                    } else if (server_rtb_costdepth()) {
                        const int d = rtb_depth_pick(*slot);
                        if (d > 0) {
                            wish = std::min(wish, d);
                        }
                    }
                    if (const int dm = spec_depth_mix::get().pick(); dm > 0) {
                        wish = std::min(wish, dm);
                    }
                }
                requested.push_back(wish);
                slot->verify_budget_accept.resize(common_speculative_n_max(spec.get()), 0.85);
                acceptance.push_back(slot->spec_adapt.active() ? slot->spec_adapt.p : slot->verify_budget_accept);
                retained.push_back(slot->spec_draft.empty() ? -1 : (int32_t) slot->spec_draft.size());
            }
            const auto budget = common_speculative_row_budget(requested, retained, verify_capacity, verify_budget_next, acceptance);
            verify_budget_next = (verify_budget_next + 1) % generating.size();
            std::vector<server_slot *> admitted;
            for (size_t i = 0; i < generating.size(); ++i) {
                if (spec) {
                    common_speculative_get_draft_params(spec.get(), generating[i]->id).drafting = false;
                }
                if (budget[i] >= 0) {
                    draft_budget[generating[i]->id] = budget[i];
                    admitted.push_back(generating[i]);
                }
            }
            generating = std::move(admitted);
            if (!verify_budget_logged) {
                SRV_INF("cached concurrent row budget: capacity = %d, slots = %zu\n", verify_capacity, generating.size());
                verify_budget_logged = true;
            }
        }

        iterate(generating, [&](server_slot & slot) {
            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int n_draft_max = slot.get_n_draft_max();
                if (draft_budget[slot.id] >= 0) {
                    n_draft_max = std::min(n_draft_max, draft_budget[slot.id]);
                }
                // [XBYTE] cost-aware depth (LLAMA_SPEC_XBYTE=1): 0 = this round is a plain step (no draft, no verify rows)
                if (spec_xbyte && draft_budget[slot.id] < 0 && slot.can_speculate()) {
                    const bool fresh = slot.spec_draft.empty() && !slot.spec_smpl_after_verify && slot.spec_replay_prefix.empty();
                    const int32_t xb = common_speculative_xbyte_plan(spec.get(), slot.id, fresh ? std::max(0, n_draft_max) : -1);
                    if (fresh && xb >= 0) {
                        n_draft_max = xb;
                    }
                }

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    if (!slot.spec_draft.empty() || slot.spec_smpl_after_verify) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        slot.spec_draft_q.clear();
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        // Opt-in skip of unused speculative state snapshot (default on under LLAMA_Q4S_WIN=1;
                        // LLAMA_SPEC_SKIP_UNUSED_STATE=0 disables). Skipping avoids a synchronous GPU->CPU
                        // h_nextn_dev readback inside common_speculative_get_state() on every round when no
                        // checkpoint rollback can read slot.spec_ckpt.data_spec.
                        static const bool skip_unused_spec_state = [] {
                            const char * e = getenv("LLAMA_SPEC_SKIP_UNUSED_STATE");
                            if (e && *e) {
                                return atoi(e) != 0;
                            }
                            return server_q4s_win_enabled();
                        }();
                        const int32_t spec_n_max = common_speculative_n_max(spec.get());
                        const int32_t eff_draft_max = (server_q4s_win_enabled() && spec_n_max > 0 &&
                                params_base.speculative.copy_tail <= 0 &&
                                !params_base.speculative.grammar_forced)
                            ? std::min(n_draft_max, std::max(spec_n_max, params_base.speculative.copy_first))
                            : n_draft_max;
                        const bool need_spec_state = !skip_unused_spec_state || use_ckpt_tgt || use_ckpt_dft ||
                            (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && (uint32_t) std::max(0, eff_draft_max) > llama_n_rs_seq(ctx_tgt)) ||
                            (ctx_dft && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && (uint32_t) std::max(0, eff_draft_max) > llama_n_rs_seq(ctx_dft));
                        slot.spec_ckpt.data_spec.clear();
                        if (need_spec_state) {
                            common_speculative_get_state(spec.get(), slot.id, slot.spec_ckpt.data_spec);
                        } else if (server_q4s_win_enabled()) {
                            ++skipped_spec_state_rounds;
                            if (skipped_spec_state_rounds == 1 || (skipped_spec_state_rounds % 2000) == 0) {
                                SRV_WRN("[Q4S-WIN] skipped unused per-round speculative state snapshot (count=%" PRIu64 ", eff_draft_max=%d, n_rs_seq=%u; LLAMA_SPEC_SKIP_UNUSED_STATE=0 disables)\n",
                                        skipped_spec_state_rounds, eff_draft_max, llama_n_rs_seq(ctx_tgt));
                            }
                        }
                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        // fork: pure text already has the contiguous prompt the drafter needs.
                        const llama_tokens * spec_prompt;
                        if (server_bookkeep_enabled() && !slot.prompt.tokens.has_mtmd) {
                            spec_prompt = &slot.prompt.tokens.get_tokens();
                        } else {
                            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                            spec_prompt = &slot.spec_prompt;
                        }

                        int n_draft_req = n_draft_max;
                        if (draft_budget[slot.id] < 0 && spec_adapt_ctrl::enabled()) {
                            if (!slot.spec_adapt.active()) {
                                slot.spec_adapt.reset(common_speculative_n_max(spec.get()));
                            }
                            const int d = slot.spec_adapt.pick();
                            if (d > 0) {
                                n_draft_req = std::min(n_draft_req, d);
                            }
                        }
                        else if (draft_budget[slot.id] < 0 && server_rtb_costdepth()) {
                            const int d = rtb_depth_pick(slot);
                            if (d > 0) {
                                n_draft_req = std::min(n_draft_req, d);
                            }
                        }
                        if (const int dm = draft_budget[slot.id] < 0 ? spec_depth_mix::get().pick() : 0; dm > 0) {
                            n_draft_req = std::min(n_draft_req, dm);
                        }
                        // On hybrid/recurrent targets with in-place rollback snapshots (RS), cap ngram-mod drafts
                        // to min(n_rs_seq, 7) (unless --spec-n-rs-seq overrides) so misses roll back in-place (zero
                        // 100 ms/round GDN checkpoint stalls) and verify stays within the <=8-row MMVQ fast path.
                        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                                params_base.speculative.n_rs_seq_override < 0 &&
                                std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_NGRAM_MOD) != params_base.speculative.types.end()) {
                            const int rs_cap = std::min((int) llama_n_rs_seq(ctx_tgt), 7);
                            if (rs_cap > 0) {
                                n_draft_req = std::min(n_draft_req, rs_cap);
                            }
                        }

                        slot.spec_n_draft_req = n_draft_req;
                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_req,
                            /* .pos0     = */ slot.prompt.tokens.pos_next() + (llama_pos) ((spec_tree_n > 0 || spec_leaf_on) ? slot.spec_replay_prefix.size() : 0),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .sampling = */ &slot.task->params.sampling,
                            /* .result_q = */ &slot.spec_draft_q,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };
                        // VERIFY-PRESTAGE (LLAMA_SPEC_VERIFY_PRESTAGE=1, default off): one text-only slot whose verify batch is
                        // exactly [sampled, draft...]: the drafter may return placeholders that the verify decode replaces
                        common_speculative_get_draft_params(spec.get(), slot.id).prestage =
                            common_speculative_verify_prestage_enabled() && slots.size() == 1 && draft_budget[slot.id] < 0 &&
                            spec_tree_n == 0 && !spec_q4s_tree && slot.spec_replay_prefix.empty() && !slot.prompt.tokens.has_mtmd &&
                            params_base.speculative.copy_tail <= 0 &&
                            !params_base.speculative.draft.sj_kvarn; // plain drafter KV: its seq_rm during the draft is bookkeeping only
                        if (draft_budget[slot.id] >= 0) {
                            common_speculative_get_draft_params(spec.get(), slot.id).n_min =
                                std::min(params_base.speculative.draft.n_min, n_draft_req);
                        } else {
                            // copy mode: the lookup tail may use what the context and the request still allow;
                            // no tail under a shared verify budget (the rows are already rationed)
                            common_speculative_get_draft_params(spec.get(), slot.id).n_max_total =
                                params_base.speculative.copy_tail > 0
                                    ? common_speculative_copy_total_cap(n_draft_max, server_copy_rows_kb())
                                    : n_draft_max;
                            // a tail no longer than the recurrent snapshots: a miss inside it rolls back in place
                            int32_t tail_cap = server_copy_tail_cap();
                            if (tail_cap < 0) {
                                tail_cap = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && server_copy_inplace()
                                    ? (int32_t) llama_n_rs_seq(ctx_tgt) : -1;
                            } else if (tail_cap == 0) {
                                tail_cap = -1;
                            }
                            common_speculative_get_draft_params(spec.get(), slot.id).n_tail_max = tail_cap;
                            // copy-first: a span up to what the context and the request allow (none under a shared budget)
                            // and, on a recurrent/hybrid target, at its snapshots: every span miss rolls back in place
                            const int32_t out_per_slot = generating.size() > 1
                                ? params_base.n_outputs_max / (int32_t) generating.size()
                                : params_base.n_outputs_max_per_seq;
                            int32_t first_cap = std::min(n_draft_max, params_base.speculative.copy_first);
                            first_cap = std::min(first_cap, std::max(0, out_per_slot - 1));
                            if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                                // (snapshot form: up to the batch that keeps its pre-span plane, see spec_copy_wide())
                                first_cap = std::min(first_cap, !params_base.speculative.copy_snap
                                        ? (int32_t) llama_n_rs_seq(ctx_tgt)
                                        : rtb::copy_snap::round_cap(llama_n_rs_seq(ctx_tgt),
                                                server_copy_inplace() ? llama_n_rs_keep_base() : 0, rtb::copy_snap::span_env()));
                            } else if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
                                first_cap = 0; // a target that restores a checkpoint per miss: no spans
                            }
                            common_speculative_get_draft_params(spec.get(), slot.id).n_first_max = first_cap;
                            // copy-first source: the request prompt (the reply so far only with LLAMA_SPEC_COPY_FIRST_SRC=all)
                            common_speculative_get_draft_params(spec.get(), slot.id).n_first_src =
                                    (int32_t) std::min<size_t>(spec_prompt->size(), (size_t) std::max(0, (int) slot.task->n_tokens()));
                        }

                        // hybrid 4-gram prompt-lookup relay: works for both single-user and multi-user,
                        // respecting context/request/output/budget caps and RS rollback limits
                        {
                            int32_t hm_cap = 0;
                            int32_t hm_rs_cap = -1;
                            if (spec_hybrid_ngram_max > 0) {
                                const int32_t out_per_slot = generating.size() > 1
                                    ? std::min(params_base.n_outputs_max_per_seq,
                                            params_base.n_outputs_max / (int32_t) generating.size())
                                    : params_base.n_outputs_max_per_seq;
                                hm_cap = std::min(n_draft_max, spec_hybrid_ngram_max);
                                hm_cap = std::min(hm_cap, std::max(0, out_per_slot - 1));
                                if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                                    hm_rs_cap = (int32_t) llama_n_rs_seq(ctx_tgt);
                                    // Keep multi-user RS batches strictly in-place (no replay stalls on peer slots)
                                    // and also cap when RS wide streak is disabled or draft context is recurrent.
                                    if (generating.size() > 1 ||
                                            !spec_hybrid_ngram_rs_wide ||
                                            (ctx_dft && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS)) {
                                        hm_cap = std::min(hm_cap, hm_rs_cap);
                                    }
                                } else if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART) {
                                    hm_cap = 0;
                                }
                            }
                            auto & dp_hm = common_speculative_get_draft_params(spec.get(), slot.id);
                            dp_hm.n_hybrid_ngram_max    = hm_cap;
                            dp_hm.n_hybrid_ngram_rs_cap = hm_rs_cap;
                        }

                        drafting.push_back(&slot);
                    }
                }
            }
        });


        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            // [#134 VOCABDEF] between rounds: the draft context follows the slots' bypass decisions
            draft_vocab_bypass_apply();
            for (auto & s : slots) { s.spec_clock.exclude_begin(); }
            // [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1: fold each drafting slot's accepted GDN prefix into its checkpoint on a
            // side stream while the drafter runs (no-op otherwise); the next target decode waits for it
            if (server_gdn_fold_ahead()) {
                std::vector<llama_seq_id> fold_seqs;
                fold_seqs.reserve(drafting.size());
                for (const server_slot * s : drafting) {
                    fold_seqs.push_back(s->id);
                }
                llama_gdn_fold_ahead(ctx_tgt, fold_seqs.data(), (int32_t) fold_seqs.size());
            }
            const int64_t t_draft_start = ggml_time_us();
            LLAMA_HOSTPROF_SCOPE("srv.draft");
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
            for (auto & s : slots) { s.spec_clock.exclude_end(); }
            const int64_t t_draft = ggml_time_us() - t_draft_start;
            for (server_slot * s : drafting) {
                s->spec_draft_us_pending = t_draft;
            }

            // --spec-grammar-forced (default off): cut drafts at the first grammar-rejected token and fill up with
            // grammar-forced tokens. Replay rounds keep their draft as it is.
            if (params_base.speculative.grammar_forced) {
                const int32_t n_spec_max = common_speculative_n_max(spec.get());
                for (server_slot * s : drafting) {
                    if (s->spec_is_replay) {
                        continue;
                    }
                    int32_t n_max = std::min(n_spec_max, s->get_n_draft_max());
                    if (draft_budget[s->id] >= 0) {
                        n_max = std::min(n_max, draft_budget[s->id]);
                    }
                    // the round's depth pick (adaptive / cost controllers) caps the fill like it caps the drafter
                    if (s->spec_n_draft_req > 0) {
                        n_max = std::min(n_max, s->spec_n_draft_req);
                    }
                    // recurrent / hybrid target or drafter: a fill past the snapshots would force a checkpoint per round
                    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                        n_max = std::min(n_max, (int32_t) llama_n_rs_seq(ctx_tgt));
                    }
                    if (ctx_dft && ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                        n_max = std::min(n_max, (int32_t) llama_n_rs_seq(ctx_dft));
                    }
                    const bool first_grammar = s->stats.t_grammar_us == 0;
                    const auto gs = common_sampler_grammar_draft(s->smpl.get(), vocab, s->spec_draft, s->spec_draft_q, n_max, grammar_draft_vocab);
                    s->stats.n_grammar_cut    += gs.n_cut;
                    s->stats.n_grammar_forced += gs.n_forced;
                    s->stats.t_grammar_us     += gs.t_us;
                    if (gs.t_us > 0 && first_grammar) {
                        SLT_WRN(*s, "spec grammar forced: engaged (cut %d, forced %d this round)\n", gs.n_cut, gs.n_forced);
                    }
                }
            }

            // fixed-width multi-user draft cohort (LLAMA_SPEC_COHORT=1, default off): one shared verify width per round
            spec_cohort_apply(generating, drafting);
        }


        // make checkpoints if needed
        {
            LLAMA_HOSTPROF_SCOPE("srv.ckpt");
            iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    common_speculative_set_state(spec.get(), slot.id, ckpt.data_spec);
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                // copy mode: a recent checkpoint of this request is reused instead of saving one every wide round.
                // It is only needed when the reject is deeper than the snapshots (a miss inside the block), and the
                // restore then re-decodes the committed tokens since the checkpoint. Text-only sequences, no KV
                // sealing (SJ-KVaRN rows cannot be re-decoded in place), single-context drafters.
                const int64_t ckpt_lag = slot.spec_ckpt_tgt_n_tokens >= 0 ? ckpt.n_tokens - slot.spec_ckpt_tgt_n_tokens : -1;
                const bool reuse_ckpt_tgt = use_ckpt_tgt &&
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                    params_base.speculative.copy_tail > 0 && server_copy_inplace() && server_copy_ckpt_stale() > 0 &&
                    !ckpt.data_tgt.empty() && ckpt_lag >= 0 && ckpt_lag <= server_copy_ckpt_stale() &&
                    ctx_dft == nullptr && !slot.prompt.tokens.has_mtmd &&
                    params_base.sj_kvarn_bits_k == 0 && !params_base.speculative.draft.sj_kvarn;

                // copy mode: the memory keeps the pre-round plane of this verify batch (one slot, draft + sampled token
                // in one ubatch), so a reject deeper than the tail rolls the whole batch back in place and replays
                const bool keep_base = use_ckpt_tgt && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                    spec_copy_wide() && server_copy_inplace() &&
                    slot.spec_replay_prefix.empty() &&
                    draft.size() + 1 <= llama_n_rs_keep_base();
                // A draft context (MTP) keeps its own handling: its checkpoint below when it needs one, load_dft on
                // the restore path, and the seq_rm above at the next round.
                slot.spec_round_kb = keep_base;
                if (use_ckpt_tgt && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                    slot.spec_wide_rounds += 1;
                    slot.spec_kb_rounds   += keep_base ? 1 : 0;
                }

                if ((use_ckpt_tgt || use_ckpt_dft) && ckpt.data_spec.empty()) {
                    common_speculative_get_state(spec.get(), slot.id, ckpt.data_spec);
                }

                if (keep_base) {
                    llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] a pending copy may still target it
                    ckpt.clear_tgt();
                    slot.spec_ckpt_tgt_n_tokens = -1;
                } else if (reuse_ckpt_tgt) {
                    slot.spec_save_reused += 1;
                } else if (use_ckpt_tgt) {
                    const int64_t t_save0 = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    slot.spec_ckpt_tgt_n_tokens = ckpt.n_tokens;
                    slot.spec_ckpt_tgt_pos_max  = ckpt.pos_max;

                    slot.spec_save_rounds += 1;
                    slot.spec_save_us     += (uint64_t) (ggml_time_us() - t_save0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            if (spec_tree_n > 0 && !(spec_tree1seq && verify_capacity > 0 && generating.size() > 1)) {
                spec_tree_prepare(slot);
            }
            if (spec_q4s_tree) {
                const bool has_prompt_slot = std::any_of(slots.begin(), slots.end(), [](const server_slot & s) {
                    return s.state == SLOT_STATE_PROCESSING_PROMPT || s.state == SLOT_STATE_STARTED;
                });
                spec_q4s_tree_prepare(slot, generating.size() == 1 && !has_prompt_slot);
            }
            if (spec_leaf_on) {
                spec_leaf_prepare(slot);
            }
            });
        }

        // update the batch with the sampled/drafted tokens
        {
            LLAMA_HOSTPROF_SCOPE("srv.batch_fill");
            iterate(generating, [&](server_slot & slot) {
                slot.handle_last_sampled_token(batch);
            });
        }

        if (verify_capacity > 0 && batch.size() > verify_capacity && generating.size() > 1) {
            SRV_ERR("concurrent verify row budget exceeded: %d > %d\n", batch.size(), verify_capacity);
            GGML_ASSERT(batch.size() <= verify_capacity);
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);
        const int32_t warm_piece = warm_stagger.piece_tokens(warm_writers, n_ubatch); // off: one ubatch, as before

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // LLAMA_SERVER_MIX_PROMPT_UBATCHES=N (default 0 = off): while another slot is writing, prompts add at most
        // N ubatches in total to one call, so a writer waits for at most N ubatches of prompt work per round; the rest
        // of the prompt follows in the next calls. Off (or no writer): unchanged.
        static const int32_t mix_prompt_ubatches = [] {
            const char * e = getenv("LLAMA_SERVER_MIX_PROMPT_UBATCHES");
            return e ? std::max(0, atoi(e)) : 0;
        }();
        int32_t mix_prompt_cap = -1; // prompt tokens this call may still take; -1 = no cap
        const int32_t mix_batch0 = batch.size();
        // only when writer rows are in this batch: a round where the writers sit out (checkpoint-restored prompt,
        // non-batched GENERATING slots) gives the prompt its full batch, as without the knob
        if (mix_prompt_ubatches > 0 && !generating.empty() && mix_batch0 > 0) {
            mix_prompt_cap = mix_prompt_ubatches * n_ubatch;
        }
        // SWP-CHUNKSTALL: while writers wait (in this batch, or sitting out for a checkpoint-restored prompt), the call
        // holds at most one chunk of rows in total; the writers' rows count against it, as they do against n_batch
        bool chunkstall_capped_round = false;
        const bool chunkstall_restored_on = has_checkpoint_restored_prompt && chunkstall.restored;
        if (chunkstall_writers_waiting && (mix_batch0 > 0 || chunkstall_restored_on)) {
            const int32_t chunk = chunkstall.pick(n_ubatch, n_batch);
            const int32_t cap   = server_chunkstall::prompt_cap(chunk, mix_batch0);
            mix_prompt_cap = mix_prompt_cap >= 0 ? std::min(mix_prompt_cap, cap) : cap;
            chunkstall_capped_round = true;
        }
        auto mix_capped = [&]() {
            return mix_prompt_cap >= 0 && batch.size() - mix_batch0 >= mix_prompt_cap;
        };

        // next, batch any pending prompts without exceeding n_batch (short prompts first, LLAMA_SERVER_SHORT_FIRST)
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate_prompts(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch || mix_capped()) {
                    return; // batch is full, skip remaining slots
                }

                // a batch with in-call checkpoints holds that slot's prompt only (the copies need its ubatches alone)
                if (batch.ckpt_slot >= 0) {
                    return;
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // staggered warm prefill: not this round
                if (warm_hold && slot.task->params.warm) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        // [MTPPROMPT] the MTP drafter may limit its prompt catch-up to the tail (LLAMA_MTP_PROMPT_KEEP)
                        // fork (Q4ARCH-G4): use pos_next() so M-RoPE media chunks count positions, not raw tokens
                        common_speculative_set_prompt_len(slot.spec, slot.id, (int32_t) input_tokens.pos_next());

                        // [VISSPEC] an M-RoPE target's image leaves a gap the draft cache cannot hold (find_slot fails on
                        // the text after it): run a prompt with media without the drafter and drop the slot's draft
                        // sequence. Leaving that mode, the next prompt is processed from scratch so both caches match.
                        if (slot.spec && ctx_dft) {
                            const auto rt = llama_model_rope_type(llama_get_model(ctx_tgt));
                            bool media = false;
                            if (input_tokens.has_mtmd && (rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE)) {
                                for (size_t i = 0; i < input_tokens.size() && !media; ++i) {
                                    media = input_tokens[i] == LLAMA_TOKEN_NULL;
                                }
                            }
                            // VISSPEC-DRAFT (LLAMA_VISSPEC_DRAFT=1, default off; common/visspec.h): a block drafter
                            // whose cache takes the position jump keeps running; the draft cache gets no image rows
                            // (an MTP-only slot: its SJ-KVaRN draft cache takes the jump)
                            const bool block_sjkvarn = params_base.speculative.draft.sj_kvarn && !common_speculative_supports_process_range(slot.spec);
                            if (common_visspec_keep_drafter(common_visspec_draft_enabled(), media,
                                        common_speculative_media_jump_ok(slot.spec), block_sjkvarn)) {
                                SLT_INF(slot, "%s", "VISSPEC-DRAFT engaged: prompt has media, drafter stays on (image rows not in the draft cache)\n");
                                media = false;
                            }
                            if (media || slot.spec_media) {
                                if (!media) {
                                    slot.prompt_clear();
                                }
                                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                                SLT_INF(slot, "prompt %s media: drafter %s for this request\n", media ? "has" : "has no",
                                        media ? "off" : "back on, caches rebuilt");
                            }
                            slot.spec_media = media;
                            common_speculative_set_seq_muted(slot.spec, slot.id, media);
                        }

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;
                            // [CKREPLY] what the resume below used: a checkpoint search ran / the n_tokens restored
                            bool    ckreply_searched = false;
                            int64_t ckreply_used     = -1;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
                            // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
                            const llama_pos pos_eval = pos_next - (has_new_tokens ? 0 : 1);

                            // a state or a checkpoint is useful when its pos_min is below this threshold
                            // (upstream n_swa_reuse) a recurrent state holds one position only: with one (Inkling is
                            // hybrid iSWA + recurrent) the live state is usable only at its own end, so the SWA slack
                            // must not apply. With it, a warm turn that extends the cache by a token looked for a
                            // checkpoint ending > n_swa before its end and fell back to an old grid one (11-22 gate:
                            // 1,684 / 8-48K tokens re-read). LLAMA_SERVER_REUSE_SWA_HYBRID=1 = the old rule.
                            static const bool reuse_swa_hybrid = [] {
                                const char * e = getenv("LLAMA_SERVER_REUSE_SWA_HYBRID");
                                return e && atoi(e) != 0;
                            }();
                            const int32_t n_swa_reuse = !reuse_swa_hybrid && (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt)) ? 0 : n_swa;
                            const auto pos_min_thold = std::max(0, n_swa_reuse > 0 ? pos_eval - n_swa_reuse + 2 : pos_eval);
                            // the SWA threshold of the old rule: the [EVALFLAG] branch keys on it (an eval-cache entry restored
                            // at its end is continued as a restored state, which keeps its own batch, on hybrids too)
                            const auto pos_min_thold_swa = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    // GH #245: the slot lists cached tokens but its KV memory holds no positions (a restore that
                                    // failed half way, or cells taken back from an idle slot). Aborting the server loses every
                                    // other request: drop the slot's cached state and read the prompt from token 0 instead.
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d: KV memory is empty, dropping the cached prompt and re-reading it from token 0\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    slot.prompt_clear();
                                    n_past   = 0;
                                    pos_next = 0;
                                } else {
                                    // when the prompt prefix does not match, print the tokens around the mismatch
                                    // this is useful for debugging prompt caching
                                    if (slots_debug) {
                                        const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                        const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                        std::stringstream ss0;
                                        std::stringstream ss1;

                                        std::stringstream st0;
                                        std::stringstream st1;

                                        ss0 << "old: ... ";
                                        ss1 << "new: ... ";

                                        for (int i = np0; i < np1; i++) {
                                            if (i == n_past) {
                                                ss0 << " | ";
                                                ss1 << " | ";
                                            }

                                            {
                                                const auto token = slot.prompt.tokens[i];
                                                const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                                ss0 << piece;
                                                st0 << std::setw(8) << token;
                                            }

                                            {
                                                const auto token = slot.task->tokens[i];
                                                const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                                ss1 << piece;
                                                st1 << std::setw(8) << token;
                                            }
                                        }

                                        SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                        SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                        SLT_WRN(slot, "%s\n", st0.str().c_str());
                                        SLT_WRN(slot, "%s\n", st1.str().c_str());
                                    }

                                    // [EVALFLAG] an eval-cache entry is a full snapshot taken at a batch boundary of a cold
                                    // prefill: SWA layers hold exactly the window that prefill had and the recurrent state
                                    // ends at the entry's last token, so continuing at n_past == entry length is the cold
                                    // computation. The checkpoint search below would otherwise fall back to an early
                                    // checkpoint (or a full re-prefill) on SWA and hybrid models.
                                    const bool eval_cache_exact = slot.eval_cache_restored && has_new_tokens &&
                                                                  n_past == (int) slot.prompt.n_tokens();
                                    // the live state of a hybrid is reused only when the target memory ends right before
                                    // pos_next (the invariant the n_swa_reuse rule relies on); otherwise search a checkpoint
                                    const bool live_ok = n_swa_reuse == n_swa ||
                                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == pos_next;
                                    if (!live_ok) {
                                        SLT_WRN(slot, "live state ends at %d, not before pos_next = %d: searching a checkpoint\n",
                                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id), pos_next);
                                    }
                                    const bool live_prefix_exact = slot.live_prefix_reused && has_new_tokens &&
                                        n_past == slot.prompt.n_tokens() &&
                                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == pos_next;
                                    if (live_prefix_exact || (eval_cache_exact && pos_min >= pos_min_thold_swa)) {
                                        slot.prompt_checkpoint_restored = true;
                                        slot.loop_guard = {};
                                        SLT_INF(slot, "%s: continuing from the restored entry at n_past = %d (pos_min = %d)\n",
                                                live_prefix_exact ? "live prefix" : "eval cache", n_past, pos_min);
                                    } else if (pos_min >= pos_min_thold || !live_ok) {
                                        // --cache-admission (default off): count the position-eligible checkpoints refused
                                        size_t n_ckpt_refused = 0;
                                        ckreply_searched = true;
                                        // search for a context checkpoint
                                        const auto it = std::find_if(
                                            slot.prompt.checkpoints.rbegin(),
                                            slot.prompt.checkpoints.rend(),
                                            [&](const auto & ckpt) {
                                                const auto & cur = ckpt;
                                                // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                                SLT_TRC(slot, "checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
                                                // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
                                                if (cur.pos_max > pos_next) {
                                                    return false;
                                                }
                                                // made before the drafter part was kept (older sidecar / cache entry): try an earlier one
                                                if (ckpt_needs_dft() && cur.data_dft.empty()) {
                                                    return false;
                                                }
                                                // SJ-KVaRN: seq_rm can only cut the sealed body at a group boundary
                                                if (!sj_kvarn_ckpt_reachable(slot.id, cur)) {
                                                    return false;
                                                }
                                                const bool eligible = cur.pos_min < pos_min_thold || cur.pos_min == 0;
                                                if (eligible && params_base.cache_admission) {
                                                    // the rule only ever refuses: a refused checkpoint falls back to an
                                                    // earlier one or to a full re-process, as a missing one does
                                                    pc_admit::admission_input in;
                                                    in.kind             = pc_admit::entry_kind::checkpoint;
                                                    in.multimodal       = slot.prompt.tokens.has_media();
                                                    in.single_recurrent = llama_model_is_hybrid(model_tgt) || llama_model_is_recurrent(model_tgt);
                                                    in.n_tokens         = cur.n_tokens;
                                                    in.pos_min          = cur.pos_min;
                                                    in.pos_max          = cur.pos_max;
                                                    in.resume           = cur.n_tokens; // text-only: positions equal token indices
                                                    in.bytes_tgt        = cur.data_tgt.size();
                                                    in.bytes_dft        = cur.data_dft.size();
                                                    in.has_draft_ctx    = ckpt_needs_dft();
                                                    in.spec             = ckpt_needs_dft() ? pc_admit::spec_kind::draft_kv_only : pc_admit::spec_kind::none;
                                                    in.limit            = pos_next;
                                                    in.live_end         = (int64_t) llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1;
                                                    const pc_admit::reason r = pc_admit::check(in);
                                                    if (r != pc_admit::reason::ok) {
                                                        n_ckpt_refused++;
                                                        SLT_INF(slot, "cache admission: context checkpoint refused at restore (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", pos_next = %d): %s\n",
                                                                cur.pos_min, cur.pos_max, cur.n_tokens, pos_next, pc_admit::reason_str(r));
                                                        return false;
                                                    }
                                                }
                                                return eligible;
                                            }
                                        );

                                        bool do_reset = it == slot.prompt.checkpoints.rend();
                                        if (params_base.cache_admission) {
                                            // printed on every checkpoint search of the serving loop: the engage proof
                                            SLT_INF(slot, "cache admission ENGAGED: %zu checkpoint(s) stored, %zu refused, %s at pos_next = %d\n",
                                                    slot.prompt.checkpoints.size(), n_ckpt_refused, do_reset ? "miss (full prompt re-processing)" : "hit", pos_next);
                                        }

                                        if (!do_reset) {
                                            try {
                                                // fork: invalid disk checkpoints must fall back without aborting the server.
                                                const bool dft_sj_exact = ctx_dft && !it->data_dft.empty() &&
                                                        llama_sj_kvarn_ckpt_sealed_end(it->data_dft.data(), it->data_dft.size(), nullptr) >= 0;
                                                const llama_state_seq_flags dft_restore_flags =
                                                        (ckpt_needs_dft() ? ckpt_dft_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) |
                                                        (dft_sj_exact ? LLAMA_STATE_SEQ_FLAGS_SJ_EXACT : 0);
                                                if (it->n_tokens < 0 || it->n_tokens > slot.prompt.n_tokens() || it->pos_min < 0 || it->pos_max < it->pos_min ||
                                                        it->data_tgt.empty() ||
                                                        (ckpt_needs_dft() && it->data_dft.empty()) ||
                                                        llama_state_seq_set_data_ext(ctx_tgt, it->data_tgt.data(), it->data_tgt.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != it->data_tgt.size() ||
                                                        (ctx_dft && !it->data_dft.empty() && llama_state_seq_set_data_ext(ctx_dft, it->data_dft.data(), it->data_dft.size(), slot.id,
                                                                dft_restore_flags) != it->data_dft.size()) ||
                                                        !common_speculative_restore_state(spec.get(), slot.id, it->data_spec)) {
                                                    throw std::runtime_error("Invalid context checkpoint");
                                                }

                                                pos_next = std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                                                n_past   = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) it->n_tokens);
                                                slot.prompt_checkpoint_restored = true;
                                                slot.loop_guard = {};
                                                ckreply_used = it->n_tokens;
                                                SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) it->size() / 1024 / 1024);
                                                if (ckpt_msg_on()) {
                                                    SLT_INF(slot, "[CKMSG] resume from checkpoint at n_tokens = %" PRId64 " (common prefix %d, n_past = %d, %d prompt tokens)\n",
                                                            it->n_tokens, n_prefix, n_past, slot.task->n_tokens());
                                                }
                                                if (getenv("LLAMA_GH171_DIAG")) {
                                                    SLT_WRN(slot, "[GH171DIAG] restored checkpoint pos %d..%d n_tokens %" PRId64 " (n_prefix %d, n_past %d, pos_next %d, sj_end tgt %d dft %d, %zu ckpts) tgt mem %d..%d\n",
                                                            it->pos_min, it->pos_max, it->n_tokens, n_prefix, n_past, pos_next,
                                                            llama_sj_kvarn_ckpt_sealed_end(it->data_tgt.data(), it->data_tgt.size(), nullptr),
                                                            it->data_dft.empty() ? -2 : llama_sj_kvarn_ckpt_sealed_end(it->data_dft.data(), it->data_dft.size(), nullptr),
                                                            slot.prompt.checkpoints.size(),
                                                            llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id), llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
                                                }
                                            } catch (const std::exception & err) {
                                                SLT_WRN(slot, "invalid context checkpoint: %s; reprocessing the prompt\n", err.what());
                                                slot.prompt_clear();
                                                slot.prompt_checkpoint_restored = false;
                                                do_reset = true;
                                            }
                                        }

                                        if (do_reset) {
                                            SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                                    "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                            pos_next = 0;
                                            n_past = 0;
                                        }
                                    }
                                }
                            }

                            if (slot.ckreply_pend_n > 0 || slot.ckreply_end_n > 0) {
                                ckreply_note_prefix(slot, n_prefix, ckreply_searched, ckreply_used); // [CKREPLY]
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] land any pending copy before evicting checkpoints
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        slot.ckpt_recycle(*it);
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        // SJ-KVaRN: an edit inside the sealed body truncates at the group boundary below it (whole
                        // records are dropped, kept records stay bit-identical, nothing is re-quantised). Recurrent
                        // models get there through a boundary checkpoint (see sj_kvarn_ckpt_reachable); a model
                        // without recurrent state just re-processes from the boundary.
                        if (n_past > 0) {
                            const llama_pos p = slot.prompt.tokens.pos_next(n_past);
                            const llama_pos f = sj_kvarn_rm_floor(slot.id, p);
                            if (f != p) {
                                if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_PART && !slot.prompt.tokens.has_mtmd) {
                                    n_past = (int32_t) slot.prompt.tokens.size_up_to_pos(f);
                                    SLT_INF(slot, "edited prompt reaches sealed SJ-KVaRN rows; truncating at group boundary %d (n_past = %d)\n", f, n_past);
                                    llama_state_seq_flush(ctx_tgt); // [CKPTASYNC] land any pending copy before erasing checkpoints
                                    for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                        it = it->pos_max > f ? slot.prompt.checkpoints.erase(it) : std::next(it);
                                    }
                                } else {
                                    SLT_WRN(slot, "edited prompt reaches sealed SJ-KVaRN rows at %d and no boundary checkpoint restores it; reprocessing full prompt\n", p);
                                    slot.prompt_clear();
                                    n_past = 0;
                                }
                            }
                        }

                        slot.eval_cache_restored      = false;
                        slot.live_prefix_reused       = false;
                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                        // [#134 VOCABDEF] first bypass decision of the request: the tail of its prompt against the
                        // shortlist before the hot slots take this prompt's ids (a language the list does not hold
                        // shows here; once its ids are hot the prompt itself no longer does). Later decisions come
                        // from the generated tokens.
                        auto draft_vocab_bypass_first = [&]() {
                            if (!ctx_dft || params_base.speculative.draft.vocab_bypass < 0.0f) {
                                return;
                            }
                            slot.draft_vocab_bypass = false;
                            slot.draft_vocab_recent.clear();
                            llama_tokens tail;
                            const size_t nt = input_tokens.size();
                            for (size_t i = nt > server_slot::DRAFT_VOCAB_BYPASS_PROMPT ? nt - server_slot::DRAFT_VOCAB_BYPASS_PROMPT : 0; i < nt; ++i) {
                                if (input_tokens[i] != LLAMA_TOKEN_NULL) {
                                    tail.push_back(input_tokens[i]);
                                }
                            }
                            slot.draft_vocab_bypass_decide(tail.data(), tail.size(), params_base.speculative.draft.vocab_bypass);
                            draft_vocab_bypass_apply();
                        };
                        if (ctx_dft && llama_draft_vocab_n_hot(ctx_dft) <= 0) {
                            draft_vocab_bypass_first();
                        }
                        // adaptive draft-vocabulary tail: make this prompt's own ids hot before it is
                        // decoded, then re-rank the slots. Request granularity, no graph in flight.
                        if (ctx_dft && llama_draft_vocab_n_hot(ctx_dft) > 0) {
                            // [REPEAT] the tail is shared by all slots and used to carry the ids of earlier
                            // requests, so the drafts (and with them the sampled text, and at temp 0 the verify
                            // widths) of a request depended on what the server served before. Start from the
                            // load-time tail when no other slot is mid-request, so a request is a function of its
                            // own prompt. LLAMA_SPEC_VOCAB_HOT_CARRY=1 keeps the old cross-request memory.
                            static const bool hot_carry = [] {
                                const char * e = getenv("LLAMA_SPEC_VOCAB_HOT_CARRY");
                                return e && atoi(e) != 0;
                            }();
                            // conservative: two requests started in one pass, or n>1 / shared-prefix children
                            // waiting in WAIT_OTHER, count as busy and keep the shared tail (no reset)
                            bool others_busy = false;
                            for (const auto & other : slots) {
                                others_busy = others_busy || (other.id != slot.id && other.is_processing());
                            }
                            int32_t n_reset = 0;
                            if (!hot_carry && !others_busy) {
                                n_reset = common_speculative_vocab_reset(spec_init.get());
                            }
                            draft_vocab_bypass_first(); // after the reset: a function of this prompt, not of earlier requests
                            if (!input_tokens.has_mtmd) {
                                common_speculative_observe(spec_init.get(), input_tokens.get_tokens());
                            } else {
                                // with an mmproj loaded get_tokens() asserts; observe the text tokens only
                                // (media positions hold LLAMA_TOKEN_NULL)
                                llama_tokens text;
                                text.reserve(input_tokens.size());
                                for (size_t i = 0; i < input_tokens.size(); ++i) {
                                    if (input_tokens[i] != LLAMA_TOKEN_NULL) {
                                        text.push_back(input_tokens[i]);
                                    }
                                }
                                common_speculative_observe(spec_init.get(), text);
                            }

                            const int32_t n_replaced = common_speculative_refresh(spec_init.get());

                            SLT_INF(slot, "draft vocab hot: %s (%d back to load ids), %d/%d slots replaced, %zu candidates\n",
                                    hot_carry ? "carry" : (others_busy ? "shared, other slot busy" : "reset"), n_reset,
                                    n_replaced, llama_draft_vocab_n_hot(ctx_dft),
                                    llama_draft_vocab_n_candidates(ctx_dft));
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.size() + slot.task->n_tokens() > n_batch) {
                            return;
                        }
                    }

                    // A restored-checkpoint slot is unstable when co-batched with other
                    // active slots (turbo/CUDA path). Give it its own batch: if other slots
                    // already contributed to this batch, defer -- next update_slots() it starts
                    // empty and fills a FULL batch instead of one token per iteration.
                    // (Replaces an in-loop per-token `break` that crippled restored-prefix
                    //  prompt processing to decode speed ~40 tok/s; see feature/turboquant fix.)
                    if (slot.prompt_checkpoint_restored && n_tokens_prev > 0) {
                        return;
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    // [PCR1] SJ-KVaRN: a prefill resumed at a grid point (restored prompt / checkpoint) starts from the
                    // sealed state a cold prefill has there, so the restored turn computes like a cold one
                    if (llama_sj_kvarn_prefill_cut(ctx_tgt, slot.id, p0)) {
                        SLT_INF(slot, "SJ-KVaRN: prefill from %d resumes at the cold sealed end\n", p0);
                    }
                    if (ctx_dft) {
                        llama_sj_kvarn_prefill_cut(ctx_dft, slot.id, p0);
                    }

                    // [GH171] a memory that refuses the cut (hybrid/SJ-KVaRN state not reachable at p0) used to abort the
                    // server here; drop the cached prompt and read it again instead. LLAMA_SERVER_SEQRM_FATAL=1 keeps the abort.
                    {
                        const char * who = "target";
                        if (getenv("LLAMA_GH171_DIAG")) {
                            SLT_WRN(slot, "[GH171DIAG] cut at p0 %d (cached %d, restored %d) tgt mem %d..%d dft mem %d..%d\n", p0, slot.prompt.n_tokens(),
                                    (int) slot.prompt_checkpoint_restored,
                                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id), llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id),
                                    ctx_dft ? llama_memory_seq_pos_min(llama_get_memory(ctx_dft), slot.id) : -2,
                                    ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id) : -2);
                        }
                        if (!slot.mem.try_seq_rm(slot.id, p0, -1, &who)) {
                            static const bool seqrm_fatal = [] {
                                const char * e = getenv("LLAMA_SERVER_SEQRM_FATAL");
                                return e != nullptr && atoi(e) != 0;
                            }();
                            if (seqrm_fatal) {
                                GGML_ABORT("failed to remove sequence %d with p0=%d, p1=-1 (%s context)\n", slot.id, p0, who);
                            }
                            SLT_WRN(slot, "[GH171] the %s memory cannot cut the cached prompt at pos %d (%d cached tokens, %zu checkpoints); re-reading the prompt from the start\n",
                                    who, p0, slot.prompt.n_tokens(), slot.prompt.checkpoints.size());
                            slot.prompt_clear();
                            slot.prompt_checkpoint_restored = false;
                            // these tokens were counted as cached when the slot resumed; they are read again now
                            metrics.n_prompt_cached -= std::min(metrics.n_prompt_cached, slot.stats.n_prompt_cached);
                            slot.stats.n_prompt_cached = 0;
                            p0 = 0;
                        }
                    }
                    if (p0 == 0) { slot.t_kv_nonempty_us = 0; slot.n_prompt_prev = 0; } // fork (ELASTICMEM): KV cleared for new prompt

                    // [PFGAP] a long text prompt: the per-layer embedding rows it needs start reading now, while the batch
                    // is still being put together
                    if (n_tokens_prev == 0 && !slot.task->tokens.has_mtmd && slot.task->n_tokens() > slot.prompt.n_tokens()) {
                        const int64_t i0 = slot.prompt.n_tokens();
                        const int64_t i1 = std::min<int64_t>(slot.task->n_tokens(), i0 + n_batch);
                        if (i1 - i0 >= 4096) {
                            const llama_tokens all = slot.task->tokens.get_text_tokens();
                            llama_ple_prefetch_hint(ctx_tgt, all.data() + i0, (int32_t) (i1 - i0), p0);
                        }
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);
                    const bool ckpt_possible = do_checkpoint; // fork: before the per-batch rules (checkpoint prefault)

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            mtmd_vram_swap swap;
                            const bool use_swap = mmproj_swap_hooks(swap);
                            // [GH172] the image's own decode: this chunk plus everything after it in the prompt
                            mmproj_rotate_prompt_left = (int64_t) slot.task->n_tokens() - (int64_t) cur_token_idx;
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out,
                                    use_swap ? &swap : nullptr);
                            mmproj_rotate_prompt_left = -1;
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();
                    // [CKPTDYN] message-boundary spots (empty unless LLAMA_SERVER_CKPT_BRANCH)
                    const std::vector<int64_t> branch_spots = do_checkpoint && ckpt_branch_on() ?
                        ckpt_branch_spots(spans, slot.task->n_tokens()) : std::vector<int64_t>();
                    auto is_branch = [&](int64_t n) {
                        return !branch_spots.empty() && std::binary_search(branch_spots.begin(), branch_spots.end(), n);
                    };

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // SJ-KVaRN: prompt checkpoints go on group boundaries only, at the boundary below each usual
                    // spot (last user message, 4 + n_ubatch and 4 tokens before the end), so an edit that reaches
                    // sealed rows restores the recurrent state where seq_rm can cut the sealed body
                    // [#240] exact checkpoints (LLAMA_SJKVARN_EXACT_CKPT=1) add the f16 spots (4 and 4 + n_ubatch
                    // tokens before the end) on top of the grid, which stays (plain checkpoints) so that a rollback
                    // into the middle of a long prompt still finds a checkpoint
                    const bool sj_align = params_base.sj_kvarn_bits_k > 0 || params_base.speculative.draft.sj_kvarn;
                    const int64_t n_task = slot.task->n_tokens();
                    const bool sj_exact = sj_exact_ckpt_for_prompt(n_task, n_ubatch);
                    const int64_t ckpt_call0 = slot.prompt.n_tokens();
                    const bool ckpt_mtp_ranges = common_speculative_supports_process_range(spec.get());
                    // in-call checkpoints: a spot may stay inside the batch when the batch is this slot's alone and the
                    // spot ends one of its ubatches, i.e. it is a whole number of ubatches from the batch start and at
                    // least min_tail tokens before the batch end (the ubatch split keeps that many trailing tokens
                    // together). Scoped to SJ-KVaRN and Nano (plain-KV hybrid without indexer ring) so other hybrids
                    // keep their existing checkpoint layout. The drafter must not need a checkpoint of its own, nor
                    // keep speculative state in one.
                    int32_t ckpt_min_tail = -1;
                    const bool ckpt_in_call_arch_ok = sj_align || (model_tgt != nullptr && llama_model_is_nano(model_tgt));
                    if (do_checkpoint && ckpt_in_call_arch_ok && ckpt_in_call_enabled() && n_tokens_prev == 0 && !has_mtmd && !input_tokens.has_mtmd &&
                            alora_scale <= 0.0f && slot.task->decision.order.empty() && n_decision_first < 0 &&
                            !wait_shared && (!ckpt_needs_dft() || (ckpt_mtp_ranges && !dft_windowed())) && mix_prompt_cap < 0) {
                        std::vector<uint8_t> spec_state;
                        if (ckpt_mtp_ranges || (!common_speculative_get_state(spec.get(), slot.id, spec_state) && spec_state.empty())) {
                            ckpt_min_tail = llama_state_seq_capture_min_tail(ctx_tgt);
                        }
                    }
                    auto ckpt_target_floor = [&](int64_t q) {
                        const llama_pos base = sj_kvarn_ckpt_floor((llama_pos) q);
                        llama_pos f = base;
                        // Only snap to a ubatch end when in-call capture is active on this solo aligned batch;
                        // on co-batched unaligned prefills (ckpt_call0 % n_ubatch != 0), snapping monotonically
                        // collapses f <= ckpt_call0 and suppresses all target checkpoints (BUG-5).
                        if (ckpt_min_tail >= 0 && ckpt_call0 < f && (ckpt_call0 % n_ubatch) == 0) {
                            while (f > ckpt_call0) {
                                const llama_pos next = sj_kvarn_ckpt_floor((llama_pos) (ckpt_call0 + ((f - ckpt_call0) / n_ubatch) * n_ubatch));
                                if (next == f) {
                                    break;
                                }
                                f = next;
                            }
                            if (f <= ckpt_call0) {
                                f = base;
                            }
                        }
                        return f;
                    };
                    auto sj_exact_spot = [&](int64_t n) {
                        return sj_exact && n > 0 && n < n_task &&
                            (n == n_task - std::min<int64_t>(n_batch, 4) || n == n_task - std::min<int64_t>(n_batch, 4 + n_ubatch));
                    };
                    auto sj_ckpt_target = [&](int64_t n) {
                        if (n <= 0 || n >= n_task || sj_kvarn_ckpt_floor((llama_pos) n) != n) {
                            return false;
                        }
                        const int64_t spots[3] = {
                            (int64_t) last_user_pos,
                            n_task - std::min<int64_t>(n_batch, 4),
                            n_task - std::min<int64_t>(n_batch, 4 + n_ubatch),
                        };
                        for (int64_t q : spots) {
                            if (q > 0 && ckpt_target_floor(q) == n) {
                                return true;
                            }
                        }
                        for (int64_t q : branch_spots) { // [CKPTDYN]
                            if (ckpt_target_floor(q) == n) {
                                return true;
                            }
                        }
                        return false;
                    };
                    auto sj_branch_target = [&](int64_t n) { // [CKPTDYN] n is the grid spot of a message boundary
                        for (int64_t q : branch_spots) {
                            if (ckpt_target_floor(q) == n) {
                                return true;
                            }
                        }
                        return false;
                    };

                    auto ckpt_in_call = [&](int64_t n) {
                        const int64_t n_end = std::min<int64_t>(slot.task->n_tokens(), ckpt_call0 + n_batch);
                        return ckpt_min_tail >= 0 && (n - ckpt_call0) % n_ubatch == 0 && n_end - n >= ckpt_min_tail;
                    };
                    int64_t eval_cache_end = 0;
                    if (eval_cache && eval_cache->writable && slot.task->params.eval_cache_save_at > 0 &&
                            slot.task->type == SERVER_TASK_TYPE_COMPLETION && !input_tokens.has_mtmd && slot.prompt.n_tokens() == 0 &&
                            resolve_task_loop_passes(slot.task->params) == loop_passes_default) {
                        // Leave a logits tail and keep the cold prefill's physical batch and record boundaries.
                        const int64_t at = std::min<int64_t>(slot.task->params.eval_cache_save_at, n_task - 1);
                        eval_cache_end = sj_kvarn_ckpt_floor(at - at % n_ubatch);
                        if (eval_cache_end > 0 && eval_cache->find(input_tokens.get_tokens(), eval_cache_end - 1) >= 0) {
                            eval_cache_end = 0;
                        }
                    }

                    const int64_t ckpt_step = server_rtb_ckptgap()
                            ? server_rtb_ckptgap_step(slot.task->n_tokens(), params_base.n_ctx_checkpoints, params_base.checkpoint_min_step)
                            : params_base.checkpoint_min_step;
                    if (ckpt_possible && server_rtb_ckptgap() && ckpt_step != params_base.checkpoint_min_step) {
                        static std::atomic<bool> ckptgap_logged{false};
                        if (!ckptgap_logged.exchange(true)) {
                            // engage proof for A/B screens: the spread spacing replaced --checkpoint-min-step
                            SRV_WRN("LLAMA_RTB_CKPTGAP_ENGAGED: n_prompt=%d budget=%d step %d -> %" PRId64 "\n",
                                    (int) slot.task->n_tokens(), params_base.n_ctx_checkpoints,
                                    params_base.checkpoint_min_step, ckpt_step);
                        }
                    }

                    const bool ckpt_msg = ckpt_msg_on();
                    if (ckpt_possible && ckpt_msg) {
                        static std::atomic<bool> ckmsg_logged{false};
                        if (!ckmsg_logged.exchange(true)) {
                            SRV_INF("[CKMSG] message-start checkpoints on (min %d, step %d, pin system end, exact SJ=%d)\n",
                                    (int) ckpt_msg_min(), (int) ckpt_msg_step(),
                                    (int) sj_align);
                        }
                    }

                    const int64_t ckpt_msg_min_gap  = ckpt_msg ? ckpt_msg_min()  : 0;
                    const int64_t ckpt_msg_step_gap = ckpt_msg ? ckpt_msg_step() : 0;
                    const bool ckpt_msg_sj_exact    = ckpt_msg && sj_align;
                    int64_t ckpt_msg_sys_pin        = -1;
                    int64_t ckpt_msg_last_user      = -1;
                    int64_t ckpt_msg_last_asst      = -1;
                    std::vector<int64_t> ckpt_msg_starts;
                    if (do_checkpoint && ckpt_msg && eval_cache_end == 0) {
                        auto map_pos = [&](int64_t q) -> int64_t {
                            return (sj_align && !ckpt_msg_sj_exact) ? (int64_t) ckpt_target_floor(q) : q;
                        };
                        int32_t sys_end_raw = spans.first_system_end_pos();
                        // [CKSYS] LLAMA_CKPT_SYS_FIRST (default ON; =0 disables): templates whose message markers cover only user and
                        // assistant turns (e.g. Gemma 4) never report a system span, so the pin goes at the first marked message
                        // start: what comes before it (system prompt, tools) is the part other chats share (GH #143, many tabs)
                        if (sys_end_raw < 0 && ckpt_sys_first_on() && !spans.spans.empty() && spans.spans.front().valid()) {
                            sys_end_raw = (int32_t) spans.spans.front().pos;
                        }
                        if (sys_end_raw >= ckpt_msg_min_gap && sys_end_raw < n_task) {
                            const int64_t p = map_pos(sys_end_raw);
                            if (p >= ckpt_msg_min_gap && p < n_task) {
                                ckpt_msg_sys_pin = p;
                            }
                        }
                        if (last_user_pos >= ckpt_msg_min_gap && last_user_pos < n_task) {
                            const int64_t p = map_pos(last_user_pos);
                            if (p >= ckpt_msg_min_gap && p < n_task) {
                                ckpt_msg_last_user = p;
                            }
                        }
                        const int32_t last_asst_raw = spans.last_assistant_message_pos();
                        if (last_asst_raw >= ckpt_msg_min_gap && last_asst_raw < n_task) {
                            const int64_t p = map_pos(last_asst_raw);
                            if (p >= ckpt_msg_min_gap && p < n_task) {
                                ckpt_msg_last_asst = p;
                            }
                        }
                        for (const auto & sp : spans.spans) {
                            if (sp.valid() && (int64_t) sp.pos >= ckpt_msg_min_gap && (int64_t) sp.pos < n_task) {
                                const int64_t p = map_pos((int64_t) sp.pos);
                                if (p >= ckpt_msg_min_gap && p < n_task) {
                                    ckpt_msg_starts.push_back(p);
                                }
                            }
                        }
                        std::sort(ckpt_msg_starts.begin(), ckpt_msg_starts.end());
                        ckpt_msg_starts.erase(std::unique(ckpt_msg_starts.begin(), ckpt_msg_starts.end()), ckpt_msg_starts.end());
                        // the tail counts only starts that are not already the system-end pin, last user or last assistant start
                        ckpt_msg_starts.erase(std::remove_if(ckpt_msg_starts.begin(), ckpt_msg_starts.end(), [&](int64_t q) {
                            return q == ckpt_msg_sys_pin || q == ckpt_msg_last_user || q == ckpt_msg_last_asst;
                        }), ckpt_msg_starts.end());
                        if (ckpt_msg_starts.size() > ckpt_msg_tail()) {
                            ckpt_msg_starts.erase(ckpt_msg_starts.begin(), ckpt_msg_starts.end() - (std::ptrdiff_t) ckpt_msg_tail());
                        }
                    }

                    // [CKPLAN] the targets of this prompt read (position, kind), sorted, one per position; kind 0 sys-pin,
                    // 1 last-user, 2 last-asst, 3 msg, 4 step. A target T is taken at the batch start S when S <= T < the
                    // batch end, and the batch is ended at a ubatch boundary b when b <= T < b + n_ubatch, so the
                    // checkpoint lands on the ubatch boundary at or before T. SJ-KVaRN keeps the per-position rules.
                    const bool ckpt_plan = ckpt_msg && !sj_align && ckpt_plan_on() && eval_cache_end == 0; // eval-cache builder: old rules
                    std::vector<std::pair<int64_t, int>> ckpt_plan_targets;
                    if (do_checkpoint && ckpt_plan) {
                        auto add_target = [&](int64_t p, int kind) {
                            if (p > 0 && p < n_task) {
                                ckpt_plan_targets.emplace_back(p, kind);
                            }
                        };
                        add_target(ckpt_msg_sys_pin, 0);
                        add_target(ckpt_msg_last_user, 1);
                        add_target(ckpt_msg_last_asst, 2);
                        for (int64_t p : ckpt_msg_starts) {
                            add_target(p, 3);
                        }
                        // one step target per step tokens in a gap between the read start, the message targets and the end
                        const int64_t plan_base = std::clamp<int64_t>((int64_t) slot.stats.n_prompt_cached, 0, ckpt_call0);
                        std::vector<int64_t> anchors = { plan_base, n_task };
                        for (const auto & t : ckpt_plan_targets) {
                            if (t.first > plan_base) {
                                anchors.push_back(t.first);
                            }
                        }
                        std::sort(anchors.begin(), anchors.end());
                        anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
                        if (ckpt_msg_step_gap > 0) {
                            for (size_t i = 0; i + 1 < anchors.size(); ++i) {
                                for (int64_t q = anchors[i] + ckpt_msg_step_gap; q + ckpt_msg_min_gap < anchors[i + 1]; q += ckpt_msg_step_gap) {
                                    add_target(q, 4);
                                }
                            }
                        }
                        // a cold read cannot take a target inside its first ubatch (that checkpoint would be at 0)
                        if (plan_base == 0) {
                            ckpt_plan_targets.erase(std::remove_if(ckpt_plan_targets.begin(), ckpt_plan_targets.end(),
                                    [&](const auto & t) { return t.first < n_ubatch; }), ckpt_plan_targets.end());
                        }
                        // one target per position, the lowest kind wins
                        std::sort(ckpt_plan_targets.begin(), ckpt_plan_targets.end());
                        ckpt_plan_targets.erase(std::unique(ckpt_plan_targets.begin(), ckpt_plan_targets.end(),
                                [](const auto & a, const auto & b) { return a.first == b.first; }), ckpt_plan_targets.end());
                        if (slot.ckpt_plan_logged_task != slot.task->id) {
                            slot.ckpt_plan_logged_task = slot.task->id;
                            int n_kind[5] = {0, 0, 0, 0, 0};
                            for (const auto & t : ckpt_plan_targets) {
                                n_kind[t.second]++;
                            }
                            SLT_INF(slot, "[CKPLAN] prompt %" PRId64 " tokens read from %" PRId64 ": %zu planned checkpoints "
                                    "(sys-pin %d, last-user %d, last-asst %d, msg %d, step %d) at ubatch %d boundaries (LLAMA_CKPT_PLAN=0 disables)\n",
                                    n_task, plan_base, ckpt_plan_targets.size(), n_kind[0], n_kind[1], n_kind[2], n_kind[3], n_kind[4], n_ubatch);
                        }
                    }
                    static const char * const ckpt_plan_names[5] = { "sys-pin", "last-user", "last-asst", "msg", "step" };
                    // the first target in [lo, hi) with the lowest kind, or -1
                    auto ckpt_plan_hit = [&](int64_t lo, int64_t hi) -> int {
                        int kind = -1;
                        for (auto it = std::lower_bound(ckpt_plan_targets.begin(), ckpt_plan_targets.end(), std::make_pair(lo, -1));
                                it != ckpt_plan_targets.end() && it->first < hi; ++it) {
                            if (kind < 0 || it->second < kind) {
                                kind = it->second;
                            }
                        }
                        return kind;
                    };

                    auto ckpt_msg_has_existing = [&](int64_t pos) -> bool {
                        for (const auto & cp : slot.prompt.checkpoints) {
                            if (cp.n_tokens == pos && !cp.empty()) {
                                return true;
                            }
                        }
                        return false;
                    };

                    // [CKREPLY] a tail rung: prompt end minus one of ckpt_tail_offsets() (LLAMA_CKPT_TAIL / LLAMA_CKPT_REPLY)
                    auto ckpt_tail_spot = [&](int64_t pos) -> bool {
                        if (pos <= 0 || pos >= n_task || pos < ckpt_msg_min_gap) {
                            return false;
                        }
                        for (int64_t off : ckpt_tail_offsets()) {
                            if (pos + off == n_task) {
                                return true;
                            }
                        }
                        return false;
                    };

                    auto ckpt_msg_is_end_spot = [&](int64_t pos) -> bool {
                        if (pos <= 0 || pos >= n_task) {
                            return false;
                        }
                        if (sj_align) {
                            if (sj_exact_spot(pos)) {
                                return true;
                            }
                            if (sj_kvarn_ckpt_floor((llama_pos) pos) != pos) {
                                return false;
                            }
                            const int64_t end_spots[2] = {
                                n_task - std::min<int64_t>(n_batch, 4),
                                n_task - std::min<int64_t>(n_batch, 4 + n_ubatch),
                            };
                            for (int64_t q : end_spots) {
                                if (q > 0 && ckpt_target_floor(q) == pos) {
                                    return true;
                                }
                            }
                            return false;
                        }
                        const int64_t off0 = std::min<int64_t>(n_batch, 4 + n_ubatch);
                        const int64_t off1 = std::min<int64_t>(n_batch, 4);
                        return pos + off0 == n_task || pos + off1 == n_task;
                    };

                    auto ckpt_msg_classify = [&](int64_t pos, int64_t last_ckpt, int64_t last_msg_ckpt, bool include_near_end,
                            bool & out_pinned, bool & out_branch, bool & out_force_exact) -> const char * {
                        out_pinned      = false;
                        out_branch      = false;
                        out_force_exact = false;
                        if (pos <= 0 || pos >= n_task) {
                            return nullptr;
                        }
                        if (ckpt_msg_sys_pin > 0 && pos == ckpt_msg_sys_pin) {
                            out_pinned      = true;
                            out_branch      = true;
                            out_force_exact = ckpt_msg_sj_exact;
                            return "sys-pin";
                        }
                        if (ckpt_msg_last_user > 0 && pos == ckpt_msg_last_user) {
                            out_branch      = true;
                            out_force_exact = ckpt_msg_sj_exact;
                            return "last-user";
                        }
                        if (ckpt_msg_last_asst > 0 && pos == ckpt_msg_last_asst) {
                            out_branch      = true;
                            out_force_exact = ckpt_msg_sj_exact;
                            return "last-asst";
                        }
                        if (std::binary_search(ckpt_msg_starts.begin(), ckpt_msg_starts.end(), pos) &&
                                (last_msg_ckpt < 0 || pos >= last_msg_ckpt + ckpt_msg_min_gap)) {
                            out_branch      = true;
                            out_force_exact = ckpt_msg_sj_exact;
                            return "msg";
                        }
                        if (ckpt_tail_spot(pos)) {
                            out_force_exact = ckpt_msg_sj_exact; // [CKREPLY] exact under SJ-KVaRN: no grid snap
                            return "tail";
                        }
                        const bool exact_spot = sj_align && sj_exact_spot(pos);
                        if (sj_align && !exact_spot && sj_kvarn_ckpt_floor((llama_pos) pos) != pos) {
                            return nullptr;
                        }
                        const int64_t step_base = last_ckpt >= 0 ? last_ckpt : 0;
                        if (!exact_spot && pos >= step_base + ckpt_msg_step_gap) {
                            return "step";
                        }
                        if (include_near_end && ckpt_msg_is_end_spot(pos)) {
                            return "end";
                        }
                        return nullptr;
                    };

                    int64_t ckpt_msg_last_existing     = -1;
                    int64_t ckpt_msg_last_msg_existing = -1;
                    int64_t ckpt_msg_last_loop         = -1;
                    int64_t ckpt_msg_last_msg_loop     = -1;
                    if (do_checkpoint && ckpt_msg) {
                        for (const auto & cp : slot.prompt.checkpoints) {
                            ckpt_msg_last_existing = std::max(ckpt_msg_last_existing, cp.n_tokens);
                            if (cp.branch || cp.pinned) {
                                ckpt_msg_last_msg_existing = std::max(ckpt_msg_last_msg_existing, cp.n_tokens);
                            }
                        }
                        ckpt_msg_last_loop     = ckpt_msg_last_existing;
                        ckpt_msg_last_msg_loop = ckpt_msg_last_msg_existing;
                        // If ckpt_call0 itself will be checkpointed after this loop, measure in-loop spacing from it.
                        if (ckpt_call0 > 0 && !has_mtmd &&
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id) >= 0) {
                            bool s_pin = false, s_br = false, s_ex = false;
                            if (ckpt_msg_classify(ckpt_call0, ckpt_msg_last_existing, ckpt_msg_last_msg_existing, /*include_near_end=*/ true, s_pin, s_br, s_ex) != nullptr) {
                                ckpt_msg_last_loop = std::max(ckpt_msg_last_loop, ckpt_call0);
                                if (s_br || s_pin) {
                                    ckpt_msg_last_msg_loop = std::max(ckpt_msg_last_msg_loop, ckpt_call0);
                                }
                            }
                        }
                    }

                    const int64_t end_ub_spot   = n_task - std::min<int64_t>(n_batch, 4 + n_ubatch);
                    const int64_t end_tail_spot = n_task - std::min<int64_t>(n_batch, 4);
                    const bool b1_ckpt_in_pass  = !sj_align && ckpt_in_pass_enabled() && ckpt_min_tail >= 0 &&
                            !slot.task->params.warm && eval_cache_end == 0;
                    if (do_checkpoint && ckpt_in_call_enabled()) {
                        SLT_INF(slot, "B1 checkpoint plan: start %" PRId64 ", batch %d, ubatch %d, tail %d, draft state %d, in_pass %d\n",
                                ckpt_call0, n_batch, n_ubatch, ckpt_min_tail, (int) ckpt_needs_dft(),
                                (int) b1_ckpt_in_pass);
                    }

                    auto ckpt_in_call_end_ub = [&](int64_t pos) {
                        if (!b1_ckpt_in_pass || pos <= ckpt_call0 || pos != end_ub_spot || end_ub_spot == end_tail_spot) {
                            return false;
                        }
                        int64_t n_end = std::min<int64_t>(n_task, ckpt_call0 + n_batch);
                        if (end_tail_spot > pos && end_tail_spot < n_end && !ckpt_msg_has_existing(end_tail_spot)) {
                            n_end = end_tail_spot;
                        }
                        for (int64_t off : ckpt_tail_offsets()) {
                            const int64_t p = n_task - off;
                            if (p > pos && p < n_end && p >= ckpt_msg_min_gap && !ckpt_msg_has_existing(p)) {
                                n_end = p;
                            }
                        }
                        return n_end - pos >= ckpt_min_tail;
                    };

                    // Plain-KV in-call checkpoints must also leave >= ckpt_min_tail tokens before any later forced
                    // end/tail break so a planned spot is never queued and then trimmed away by the post-loop guard.
                    auto ckpt_in_call_plain = [&](int64_t pos) {
                        if (!ckpt_in_call(pos)) {
                            return false;
                        }
                        int64_t n_end = std::min<int64_t>(n_task, ckpt_call0 + n_batch);
                        if (!ckpt_in_call_end_ub(end_ub_spot) && end_ub_spot > pos && end_ub_spot < n_end && !ckpt_msg_has_existing(end_ub_spot)) {
                            n_end = end_ub_spot;
                        }
                        if (end_tail_spot > pos && end_tail_spot < n_end && !ckpt_msg_has_existing(end_tail_spot)) {
                            n_end = end_tail_spot;
                        }
                        for (int64_t off : ckpt_tail_offsets()) {
                            const int64_t p = n_task - off;
                            if (p > pos && p < n_end && p >= ckpt_msg_min_gap && !ckpt_msg_has_existing(p)) {
                                n_end = p;
                            }
                        }
                        return n_end - pos >= ckpt_min_tail;
                    };

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch) {
                        // warm prefill adds at most one ubatch per iteration, so a request that
                        // arrives meanwhile waits for at most one ubatch
                        if (slot.task->params.warm && batch.size() - n_tokens_prev >= warm_piece) {
                            break;
                        }

                        // writers are waiting: this call's prompt share is used up (LLAMA_SERVER_MIX_PROMPT_UBATCHES)
                        // never for a DECISION prompt (kept in one call), a cold eval-cache builder (keeps the cold
                        // prefill's batch boundaries) or a shared-wait slot
                        if (mix_capped() && n_decision_first < 0 && eval_cache_end == 0 && !wait_shared && slot.can_split()) {
                            SLT_INF(slot, "mix prompt cap: %d prompt tokens this call, %d of %d read, writers waiting\n",
                                    (int) (batch.size() - mix_batch0), (int) slot.prompt.n_tokens(), (int) slot.task->n_tokens());
                            break;
                        }

                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        if (!slot.task->decision.order.empty()) {
                            batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                        }
                        slot.prompt.tokens.push_back(cur_tok);

                        if (eval_cache_end > 0 && slot.prompt.n_tokens() == eval_cache_end) {
                            break;
                        }

                        if (do_checkpoint && ckpt_plan) {
                            // [CKPLAN] end the batch only at a ubatch boundary with a target in the ubatch that starts
                            // there, or at the near-end spots (4 + n_ubatch and 4 tokens before the end). Under
                            // in-call checkpoints (B1), interior ubatch-boundary targets (and the 4 + n_ubatch end spot
                            // when LLAMA_B1_CKPT_IN_PASS is enabled) stay inside the single batch and capture per layer
                            // instead of paying another pass over streamed experts.
                            const int64_t pos = slot.prompt.n_tokens();
                            if (pos > 0 && pos < n_task && !ckpt_msg_has_existing(pos)) {
                                const int hit_kind = (batch.size() % n_ubatch == 0) ? ckpt_plan_hit(pos, pos + n_ubatch) : -1;
                                const bool is_tail = ckpt_tail_spot(pos);
                                const bool end_or_tail = ckpt_msg_is_end_spot(pos) || is_tail;
                                const bool in_call_end_ub = !is_tail && ckpt_in_call_end_ub(pos);
                                const bool ckpt_plan_in_call_ok = model_tgt != nullptr && llama_model_is_nano(model_tgt) && ckpt_in_call_plain(pos);
                                if (in_call_end_ub) {
                                    const int end_kind = ckpt_plan_hit(pos, std::min<int64_t>(pos + n_ubatch, n_task));
                                    batch.ckpt_spots.push_back((llama_pos) pos);
                                    batch.ckpt_branch.push_back(end_kind >= 0 && end_kind <= 3);
                                    batch.ckpt_pinned.push_back(end_kind == 0);
                                    batch.ckpt_reason.push_back(end_kind >= 0 ? ckpt_plan_names[end_kind] : "end");
                                } else if (hit_kind >= 0 && !end_or_tail && ckpt_plan_in_call_ok) {
                                    batch.ckpt_spots.push_back((llama_pos) pos);
                                    batch.ckpt_branch.push_back(hit_kind <= 3);
                                    batch.ckpt_pinned.push_back(hit_kind == 0);
                                    batch.ckpt_reason.push_back(ckpt_plan_names[hit_kind]);
                                } else if (hit_kind >= 0 || end_or_tail) {
                                    break;
                                }
                            }
                        } else if (do_checkpoint && ckpt_msg) {
                            const int64_t pos = slot.prompt.n_tokens();
                            bool spot_pinned = false, spot_branch = false, spot_force_exact = false;
                            const char * spot_reason = ckpt_msg_classify(pos, ckpt_msg_last_loop, ckpt_msg_last_msg_loop,
                                    /*include_near_end=*/ true, spot_pinned, spot_branch, spot_force_exact);
                            if (spot_reason != nullptr && !ckpt_msg_has_existing(pos)) {
                                const bool in_call_end_ub = !sj_align && !ckpt_tail_spot(pos) && ckpt_in_call_end_ub(pos);
                                const bool can_in_call = sj_align
                                        ? (!spot_force_exact && !sj_exact_spot(pos) && ckpt_in_call(pos))
                                        : (in_call_end_ub || (!ckpt_msg_is_end_spot(pos) && !ckpt_tail_spot(pos) && ckpt_in_call_plain(pos)));
                                if (can_in_call) {
                                    batch.ckpt_spots.push_back((llama_pos) pos);
                                    batch.ckpt_branch.push_back(spot_branch);
                                    batch.ckpt_pinned.push_back(spot_pinned);
                                    batch.ckpt_reason.push_back(spot_reason);
                                    ckpt_msg_last_loop = std::max(ckpt_msg_last_loop, pos);
                                    if (spot_branch || spot_pinned) {
                                        ckpt_msg_last_msg_loop = std::max(ckpt_msg_last_msg_loop, pos);
                                    }
                                } else {
                                    break;
                                }
                            }
                        } else {
                            if (do_checkpoint && sj_align) {
                                const int64_t pos = slot.prompt.n_tokens();
                                const bool periodic_unaligned = (ckpt_call0 % n_ubatch) != 0 &&
                                        pos > 0 && pos < n_task &&
                                        sj_kvarn_ckpt_floor((llama_pos) pos) == pos &&
                                        (slot.prompt.checkpoints.empty() || pos > slot.prompt.checkpoints.back().n_tokens + ckpt_step);
                                if (sj_ckpt_target(pos) || periodic_unaligned) {
                                    if (!ckpt_in_call(pos)) {
                                        break;
                                    }
                                    batch.ckpt_spots.push_back((llama_pos) pos);
                                    batch.ckpt_branch.push_back(!branch_spots.empty() && sj_branch_target(pos));
                                }
                            } else
                            // break at the last user message, or at user messages at least min step past the last checkpoint
                            if (do_checkpoint && (spans.is_user_start(slot.prompt.n_tokens()) || is_branch(slot.prompt.n_tokens()))) {
                                const auto pos = slot.prompt.n_tokens();
                                const auto & checkpoints = slot.prompt.checkpoints;

                                if (pos == last_user_pos || is_branch(pos) || checkpoints.empty() || pos > checkpoints.back().n_tokens + ckpt_step) {
                                    break;
                                }
                            }

                            // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                            // create checkpoints that many tokens before the end of the prompt:
                            //  - 4 + n_ubatch
                            //  - 4
                            // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                            if (do_checkpoint && (!sj_align || sj_exact)) {
                                static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                                bool should_break = false;
                                for (int offset : checkpoint_offsets) {
                                    const int n_last = std::min(n_batch, offset);
                                    if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                        const int64_t pos = slot.prompt.n_tokens();
                                        if (pos == end_ub_spot && !ckpt_msg_has_existing(pos) && ckpt_in_call_end_ub(pos)) {
                                            batch.ckpt_spots.push_back((llama_pos) pos);
                                            batch.ckpt_branch.push_back(false);
                                            batch.ckpt_pinned.push_back(false);
                                            batch.ckpt_reason.push_back("end");
                                        } else {
                                            should_break = true;
                                        }
                                        break;
                                    }
                                }
                                if (should_break) {
                                    break;
                                }
                            }
                        }

                        // NOTE: the restored-checkpoint suffix is now filled as a full batch
                        // (isolation handled by the pre-loop guard above), not one token/iter.
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;
                    if (n_tokens_cur > 0) {
                        slot.t_fill_us = ggml_time_us();
                    }
                    // W-REC-4 F1: writers active, but they sat out this round for this warm slot's checkpoint-restored
                    // prompt (has_checkpoint_restored_prompt), so the staggered piece runs alone in its batch
                    const bool warm_isolated = warm_writers && has_checkpoint_restored_prompt &&
                            slot.prompt_checkpoint_restored && n_tokens_prev == 0;
                    if (warm_writers && n_tokens_cur > 0 && slot.task->params.warm &&
                            warm_stagger.piece_engaged(slot.task->id, (int) n_tokens_prev, warm_isolated)) {
                        // printed from the serving loop, once per warm task: its first piece that shares a batch with
                        // writer rows (a warm task starts only when no other slot reads a prompt, so the rows before
                        // it are writers'), or its first isolated staggered piece after a checkpoint restore
                        if (warm_isolated) {
                            SLT_INF(slot, "warm stagger ENGAGED: task %d, period %d, piece %d tokens, first piece %d tokens isolated (checkpoint-restored prompt, writers sit out 1 round in %d)\n",
                                    slot.task->id, warm_stagger.period, warm_piece, (int) n_tokens_cur, warm_stagger.period);
                        } else {
                            SLT_INF(slot, "warm stagger ENGAGED: task %d, period %d, piece %d tokens, first piece %d tokens with %d writer row(s) in the batch\n",
                                    slot.task->id, warm_stagger.period, warm_piece, (int) n_tokens_cur, (int) n_tokens_prev);
                        }
                    }

                    // If an earlier in-call spot was queued and a subsequent exact break shortened the batch below
                    // ckpt_min_tail, drop those trailing spots so capture_select never logs spurious misses.
                    while (!batch.ckpt_spots.empty() && ckpt_min_tail >= 0 &&
                            slot.prompt.n_tokens() - batch.ckpt_spots.back() < ckpt_min_tail) {
                        batch.ckpt_spots.pop_back();
                        if (!batch.ckpt_branch.empty()) { batch.ckpt_branch.pop_back(); }
                        if (!batch.ckpt_pinned.empty()) { batch.ckpt_pinned.pop_back(); }
                        if (!batch.ckpt_reason.empty()) { batch.ckpt_reason.pop_back(); }
                    }
                    if (!batch.ckpt_spots.empty()) {
                        batch.ckpt_slot = slot.id;
                        SLT_INF(slot, "in-call checkpoints at %zu spot(s), first n_tokens = %d, last n_tokens = %d, batch [%" PRId64 ", %d)\n",
                                batch.ckpt_spots.size(), batch.ckpt_spots.front(), batch.ckpt_spots.back(), ckpt_call0, slot.prompt.n_tokens());
                    }

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;
                        slot.sj_kvarn_keep_from = slot.prompt.tokens.pos_next();
                        // fork (ELASTICMEM): prior prompt length before reply (trim trailing assistant gen header after user turn)
                        const auto & msg_sp = slot.task->params.message_spans.spans;
                        const int32_t last_u = slot.task->params.message_spans.last_user_message_pos();
                        slot.n_prompt_prev = (!msg_sp.empty() && msg_sp.back().role == COMMON_CHAT_ROLE_ASSISTANT &&
                                msg_sp.back().len <= 16 && last_u >= 0 && msg_sp.back().pos > (size_t) last_u)
                                ? (int32_t) msg_sp.back().pos : slot.task->n_tokens();

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;
                        slot.prompt_checkpoint_restored = false;

                        slot.init_sampler();
                    } else if (!ckpt_msg && !sj_align && !server_rtb_ckptgap()) {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end && !is_branch(n_tokens_start)) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    bool ckpt_exact = true;
                    bool ckpt_force_sj_exact = false;
                    const char * ckpt_msg_reason = nullptr;
                    bool ckpt_msg_pinned = false;
                    bool ckpt_msg_branch = false;
                    if (ckpt_msg) {
                        if (do_checkpoint && ckpt_plan) {
                            // [CKPLAN] a target inside this batch is taken at its start (the batch was ended at the
                            // ubatch boundary before any later target; when in-call checkpoints are active, only the
                            // first ubatch belongs to n_tokens_start while later ubatch targets capture inside decode)
                            const int64_t plan_hi = ckpt_min_tail >= 0
                                    ? std::min<int64_t>(slot.prompt.n_tokens(), n_tokens_start + n_ubatch)
                                    : slot.prompt.n_tokens();
                            const int kind = n_tokens_start > 0 ? ckpt_plan_hit(n_tokens_start, plan_hi) : -1;
                            if (kind >= 0) {
                                ckpt_msg_reason = ckpt_plan_names[kind];
                                ckpt_msg_pinned = kind == 0;
                                ckpt_msg_branch = kind <= 3;
                            } else if (ckpt_msg_is_end_spot(n_tokens_start)) {
                                ckpt_msg_reason = "end";
                            } else if (ckpt_tail_spot(n_tokens_start)) {
                                ckpt_msg_reason = "tail"; // [CKREPLY]
                            }
                            if (ckpt_msg_reason == nullptr && near_prompt_end && n_tokens_start > 0 &&
                                    (ckpt_msg_last_existing < 0 || n_tokens_start > ckpt_msg_last_existing)) {
                                ckpt_msg_reason = "end";
                            }
                            do_checkpoint = ckpt_msg_reason != nullptr;
                        } else if (do_checkpoint) {
                            ckpt_msg_reason = ckpt_msg_classify(n_tokens_start, ckpt_msg_last_existing, ckpt_msg_last_msg_existing,
                                    /*include_near_end=*/ true, ckpt_msg_pinned, ckpt_msg_branch, ckpt_force_sj_exact);
                            if (ckpt_msg_reason == nullptr && !sj_align && near_prompt_end && n_tokens_start > 0 &&
                                    (ckpt_msg_last_existing < 0 || n_tokens_start > ckpt_msg_last_existing)) {
                                ckpt_msg_reason = "end";
                            }
                            do_checkpoint = ckpt_msg_reason != nullptr;
                            if (sj_align && !ckpt_force_sj_exact && !sj_exact_spot(n_tokens_start)) {
                                ckpt_exact = false;
                            }
                        }
                        {
                            if (do_checkpoint) {
                                for (auto & cp : slot.prompt.checkpoints) {
                                    if (cp.n_tokens == n_tokens_start && !cp.empty()) {
                                        if (ckpt_msg_pinned && !cp.pinned) {
                                            for (auto & o : slot.prompt.checkpoints) { o.pinned = false; }
                                            cp.pinned = true;
                                            SLT_DBG(slot, "[CKMSG] pinned existing checkpoint at n_tokens = %" PRId64 " (reason = %s)\n",
                                                    cp.n_tokens, ckpt_msg_reason);
                                        }
                                        if (ckpt_msg_branch) { cp.branch = true; }
                                        do_checkpoint = false;
                                        break;
                                    }
                                }
                            }
                        }
                    } else if (sj_align && sj_exact_spot(n_tokens_start)) {
                        // [#240] exact spot (seal state + open rows in the checkpoint)
                    } else if (sj_align) {
                        // boundary checkpoints: the targeted spots, plus one per min step along a long prompt
                        do_checkpoint = do_checkpoint && n_tokens_start > 0 &&
                            sj_kvarn_ckpt_floor((llama_pos) n_tokens_start) == n_tokens_start && (
                                sj_ckpt_target(n_tokens_start) ||
                                slot.prompt.checkpoints.empty() ||
                                n_tokens_start > slot.prompt.checkpoints.back().n_tokens + ckpt_step);
                        ckpt_exact = false;
                    } else {
                        // no need to create checkpoints that are too close together, unless it's the last user message
                        do_checkpoint = do_checkpoint && (
                                slot.prompt.checkpoints.empty() ||
                                is_last_user_message || near_prompt_end || is_branch(n_tokens_start) ||
                                n_tokens_start > slot.prompt.checkpoints.back().n_tokens + ckpt_step);
                    }
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // [EVALFLAG] builder: store the state at the start of the batch that contains the requested
                    // length (or of the last batch), i.e. at a batch boundary the same prompt also has without a
                    // cache, so a restored prompt runs the rest of its batches exactly as an uncached one. Taken
                    // before this batch's checkpoint, which the restored prompt then creates itself.
                    if (eval_cache && eval_cache->writable && slot.task->params.eval_cache_save_at > 0 && !has_mtmd &&
                            slot.task->type == SERVER_TASK_TYPE_COMPLETION &&
                            resolve_task_loop_passes(slot.task->params) == loop_passes_default) {
                        const int64_t at  = std::min<int64_t>(slot.task->params.eval_cache_save_at, slot.task->n_tokens());
                        const int64_t end = slot.prompt.n_tokens();
                        if (n_tokens_start <= at && (at < end || end == slot.task->n_tokens())) {
                            if (n_tokens_start == 0) {
                                SLT_WRN(slot, "eval cache: nothing to store, the first prompt batch already reaches %" PRId64 " tokens\n", at);
                            } else {
                                eval_cache_save(slot, n_tokens_start);
                            }
                        }
                    }

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, ckpt_exact, ckpt_force_sj_exact);
                        if (ckpt_msg && !slot.prompt.checkpoints.empty() &&
                                slot.prompt.checkpoints.back().n_tokens == n_tokens_start) {
                            if (ckpt_msg_pinned) {
                                for (auto & o : slot.prompt.checkpoints) { o.pinned = false; }
                                slot.prompt.checkpoints.back().pinned = true;
                            }
                            if (ckpt_msg_branch) {
                                slot.prompt.checkpoints.back().branch = true;
                            }
                            if (ckpt_msg_reason != nullptr && strcmp(ckpt_msg_reason, "tail") == 0) {
                                static std::atomic<bool> tail_logged{false};
                                if (!tail_logged.exchange(true)) {
                                    SLT_WRN(slot, "[CKREPLY] tail checkpoint ENGAGED: first rung at n_tokens = %" PRId64 " of %" PRId64 "\n",
                                            slot.prompt.checkpoints.back().n_tokens, n_task);
                                }
                            }
                            SLT_INF(slot, "[CKMSG] created checkpoint at n_tokens = %" PRId64 " (reason = %s, exact = %d, pinned = %d, total = %zu/%d)\n",
                                    slot.prompt.checkpoints.back().n_tokens,
                                    ckpt_msg_reason ? ckpt_msg_reason : "unknown",
                                    (int) ckpt_force_sj_exact,
                                    (int) slot.prompt.checkpoints.back().pinned,
                                    slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints);
                        } else if (!branch_spots.empty() && !slot.prompt.checkpoints.empty() &&
                                slot.prompt.checkpoints.back().n_tokens == n_tokens_start &&
                                (sj_align ? sj_branch_target(n_tokens_start) : is_branch(n_tokens_start))) {
                            slot.prompt.checkpoints.back().branch = true; // [CKPTDYN]
                            SLT_INF(slot, "context checkpoint at n_tokens = %" PRId64 " marked as a message boundary (LLAMA_SERVER_CKPT_BRANCH)\n",
                                    slot.prompt.checkpoints.back().n_tokens);
                        }
                    }
                    if (slot.state == SLOT_STATE_DONE_PROMPT) {
                        // fork: no more prompt checkpoints (the last one above took a pending buffer); free the rest
                        // off this thread instead of holding it through generation
                        slot.ckpt_prefault_end(false);
                    } else if (ckpt_possible && slot.prompt.n_tokens() < slot.task->n_tokens()) {
                        // fork: a later batch of this prompt may start at a checkpoint; fault its buffer in meanwhile
                        slot.ckpt_prefault_start(slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }

        chunkstall_round_writer_rows = mix_batch0;
        chunkstall_round_prompt_rows = batch.size() - mix_batch0;
        if (chunkstall_capped_round) {
            chunkstall_log_round(mix_batch0, batch.size() - mix_batch0, chunkstall_restored_on, chunkstall_restored_writers);
        }
    }

    // SWP-CHUNKSTALL proof line (first capped round that reads prompt rows) + a stats line every 256 capped rounds
    void chunkstall_log_round(int32_t writer_rows, int32_t prompt_rows, bool restored, bool restored_writers) {
        if (prompt_rows <= 0 && !restored_writers) {
            return;
        }
        ++chunkstall.n_capped_rounds;
        if (!chunkstall.engaged_logged && prompt_rows > 0) {
            chunkstall.engaged_logged = true;
            SRV_INF("[CHUNKSTALL] ENGAGED: %d prompt rows next to %d writer rows (%s), chunk %d rows (max %d, min %d, target %.0f ms)\n",
                    prompt_rows, writer_rows, restored ? "restored prompt, alternating rounds" : "shared batch", chunkstall.cur,
                    chunkstall.eff_max(llama_n_ubatch(ctx_tgt), llama_n_batch(ctx_tgt)),
                    chunkstall.eff_min(llama_n_ubatch(ctx_tgt), llama_n_batch(ctx_tgt)), chunkstall.target_ms);
        }
        if (chunkstall.n_capped_rounds % 256 == 0) {
            SRV_INF("[CHUNKSTALL] rounds %" PRIu64 ", chunk %d rows, writer step %.1f ms, prompt %.4f ms/row, restored rounds prompt %" PRIu64 " / writers %" PRIu64 "\n",
                    chunkstall.n_capped_rounds, chunkstall.cur, chunkstall.t_dec_ms, chunkstall.ms_per_row,
                    chunkstall.n_restored_prompt, chunkstall.n_restored_writer);
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                if (!slot.task->decision.order.empty()) {
                    batch.set_decision_order(batch.size() - 1, slot.task->decision.order[cur_token_idx]);
                }
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    mtmd_vram_swap swap;
                    const bool use_swap = mmproj_swap_hooks(swap);
                    res = encode_mtmd_chunk_swapped(slot, slot.mbatch, cur_token_idx,
                            use_swap ? &swap : nullptr);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        selfcommit_sync_release();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // in-call checkpoints are armed only for the whole batch in one view; a retry with a smaller view drops them
        bool ckpt_armed = false;
        std::future<std::vector<std::vector<uint8_t>>> ckpt_pf;
        // set when the decode returns (or on any exit) so the prefault helper stops waiting for a capture size
        auto ckpt_pf_stop = std::make_shared<std::atomic<bool>>(false);
        struct pf_stop_guard {
            std::shared_ptr<std::atomic<bool>> f;
            ~pf_stop_guard() { f->store(true); }
        } ckpt_pf_guard{ckpt_pf_stop};
        if (batch.ckpt_slot >= 0) {
            if (off == 0 && batch.view.size() == batch.size() &&
                    llama_state_seq_capture_arm(ctx_tgt, batch.ckpt_slot, batch.ckpt_spots.data(), (int32_t) batch.ckpt_spots.size()) == 0) {
                ckpt_armed = true;
                // LLAMA_CKPT_PREFAULT=1: a fresh checkpoint buffer costs ~80 ms of page faults and zero fill on the
                // main thread after the decode; fault the buffers in on a helper thread while the decode runs
                static const bool ckpt_prefault = [] {
                    const char * e = getenv("LLAMA_CKPT_PREFAULT");
                    return e != nullptr && atoi(e) != 0;
                }();
                if (ckpt_prefault) {
                    // the state before the decode is near empty, so size the buffers from the first capture the
                    // decode lays out (layer-major prefill lays it out in the first layer, long before the end)
                    const size_t n_pf = batch.ckpt_spots.size();
                    llama_context * pf_ctx = ctx_tgt;
                    try {
                        ckpt_pf = std::async(std::launch::async, [n_pf, pf_ctx, ckpt_pf_stop]() {
                            size_t sz = 0;
                            while ((sz = llama_state_seq_capture_size(pf_ctx)) == 0 && !ckpt_pf_stop->load()) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            }
                            if (sz == 0 || sz > (1ull << 31)) {
                                return std::vector<std::vector<uint8_t>>();
                            }
                            // 1/64 headroom for a later spot laid out a little larger; update_tgt accepts up to 1/8 waste
                            sz += sz / 64;
                            std::vector<std::vector<uint8_t>> bufs;
                            bufs.reserve(n_pf);
                            for (size_t i = 0; i < n_pf && !ckpt_pf_stop->load(); ++i) {
                                bufs.emplace_back();
                                common_buf_resize(bufs.back(), sz);
                            }
                            return bufs;
                        });
                    } catch (const std::system_error &) {
                        // no helper thread: update_tgt allocates as before
                    }
                }
            } else {
                SRV_WRN("dropping %zu in-call checkpoint(s): the batch is decoded in parts\n", batch.ckpt_spots.size());
                batch.ckpt_slot = -1;
                batch.ckpt_spots.clear();
                batch.ckpt_branch.clear();
                batch.ckpt_pinned.clear();
                batch.ckpt_reason.clear();
            }
        }

        // [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: the helper catches up after each target ubatch from rows the target
        // staged on its device, inside the decode call; in-call checkpoint spots stash the helper state there.
        struct ubatch_handoff {
            common_speculative * spec = nullptr;
            llama_context * ctx_dft = nullptr;
            const common_batch * view = nullptr;
            llama_seq_id seq = -1;
            int32_t done = 0;
            bool failed = false;
            bool phase_set = false;
            bool defer_last = false;
            int32_t deferred_count = 0;
            llama_context * held_target = nullptr;
            void release() {
                if (held_target) {
                    llama_set_ubatch_rows_callback(held_target, nullptr, nullptr);
                    held_target = nullptr;
                }
            }
            ~ubatch_handoff() {
                if (held_target && deferred_count) {
                    try {
                        llama_prompt_warm_join(held_target);
                    } catch (const std::exception & e) {
                        SRV_ERR("ubatch refill cleanup: %s\n", e.what());
                    }
                }
                try {
                    release();
                } catch (const std::exception & e) {
                    SRV_ERR("ubatch handoff cleanup: %s\n", e.what());
                }
            }
            std::vector<int32_t> spot_end;
            std::vector<std::vector<uint8_t>> spot_state;
            std::vector<bool> spot_have;
            static void cb(void * user, int32_t first, int32_t count) {
                auto * h = static_cast<ubatch_handoff *>(user);
                if (h->failed) {
                    return;
                }
                if (first != h->done) {
                    SRV_ERR("ubatch handoff out-of-order (first = %d, count = %d, done = %d)\n", first, count, h->done);
                    h->failed = true;
                    return;
                }
                // fork: keep only the last ubatch in the device ring beside the refill.
                if (h->defer_last && first + count == h->view->size()) {
                    h->deferred_count = count;
                    return;
                }
                try {
                    if (!h->phase_set) {
                        llama_set_decode_phase(h->ctx_dft, LLAMA_DECODE_PHASE_PROMPT);
                        h->phase_set = true;
                    }
                    if (!common_speculative_process_range(h->spec, *h->view, first, count)) {
                        SRV_ERR("ubatch handoff process_range failed (first = %d, count = %d, done = %d)\n", first, count, h->done);
                        h->failed = true;
                        return;
                    }
                    h->done = first + count;
                    for (size_t k = 0; k < h->spot_end.size(); ++k) {
                        if (h->spot_end[k] == h->done) {
                            h->spot_state[k].clear();
                            common_speculative_get_state(h->spec, h->seq, h->spot_state[k]);
                            h->spot_have[k] = true;
                        }
                    }
                } catch (const std::exception & e) {
                    SRV_ERR("ubatch handoff: %s\n", e.what());
                    h->failed = true;
                }
            }
        } handoff;
        // PP-1: defer only the final device handoff until the refill starts.
        const bool pp_overlap = spec && ctx_dft && llama_prompt_overlap_enabled();
        const bool media_slot = std::any_of(slots.begin(), slots.end(), [](const server_slot & s) { return s.spec_media; });
        const bool single_seq_prompt = batch.view.size() > 0 &&
                std::all_of(batch.view.tokens.begin(), batch.view.tokens.end(), [&](const auto & token) {
                    return token.seq_ids_extra.empty() && token.seq_id == batch.view.tokens.front().seq_id;
                }) && std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                    return slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT;
                }) && std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                    return slot.state == SLOT_STATE_GENERATING;
                });
        // fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: run Qwen4exp MTP prompt K/V pass inside target ubatch graph
        struct ingraph_guard {
            common_speculative * spec = nullptr;
            bool active = false;
            void finish(bool ok) {
                if (active) {
                    active = false;
                    common_speculative_ingraph_end(spec, ok);
                }
            }
            ~ingraph_guard() { finish(false); }
        } ingraph;
        bool ingraph_on = false;
        if (spec && ctx_dft && !media_slot && !batch.has_embd() && single_seq_prompt && !(ckpt_armed && ckpt_needs_dft())) {
            bool all_prompt = true;
            const llama_pos pos0 = batch.view.tokens.front().pos[0];
            for (int32_t j = 0; j < batch.view.size(); ++j) {
                if (!batch.tokens[off + j].is_prompt || batch.view.tokens[j].pos[0] != pos0 + j) {
                    all_prompt = false;
                    break;
                }
            }
            if (all_prompt) {
                ingraph_on = common_speculative_ingraph_begin(spec.get(),
                        batch.view.tokens.front().seq_id,
                        pos0,
                        ckpt_armed ? batch.ckpt_spots.data() : nullptr,
                        ckpt_armed ? (int32_t) batch.ckpt_spots.size() : 0);
                if (ingraph_on) {
                    ingraph.spec = spec.get();
                    ingraph.active = true;
                }
            }
        }
        const bool handoff_on = !ingraph_on && spec && ctx_dft && !media_slot && common_speculative_handoff_enabled(spec.get()) && batch.view.size() > 3072 &&
                single_seq_prompt;
        if (handoff_on) {
            handoff.spec = spec.get();
            handoff.ctx_dft = ctx_dft;
            handoff.view = &batch.view;
            handoff.seq = batch.view.tokens.front().seq_id;
            handoff.defer_last = pp_overlap;
            // The callback keeps device handoff readiness live until the deferred range is consumed.
            handoff.held_target = ctx_tgt;
            if (ckpt_armed) {
                for (const auto spot : batch.ckpt_spots) {
                    handoff.spot_end.push_back(spot - batch.view.tokens.front().pos[0]);
                }
                handoff.spot_state.resize(handoff.spot_end.size());
                handoff.spot_have.assign(handoff.spot_end.size(), false);
            }
            llama_set_ubatch_rows_callback(ctx_tgt, &ubatch_handoff::cb, &handoff);
        }

        // LLAMA_SERVER_PREFILL_CANCEL: a prompt-only remaining batch (no handoff) may stop between ubatches once every
        // remaining request in it was cancelled
        prefill_cancel_ids.clear();
        struct prefill_cancel_guard {
            llama_context * ctx = nullptr;
            std::vector<int> * ids = nullptr;
            ~prefill_cancel_guard() {
                if (ctx) {
                    llama_set_ubatch_abort_callback(ctx, nullptr, nullptr);
                }
                if (ids) {
                    ids->clear();
                }
            }
        } cancel_guard;
        if (server_prefill_cancel() && !handoff_on && batch.view.size() > 0) {
            for (int32_t i = off; i < batch.size(); ++i) {
                const auto & t = batch.tokens[i];
                if (!t.is_prompt || t.id_slot < 0 || t.id_slot >= (int32_t) slots.size() || !slots[t.id_slot].task) {
                    prefill_cancel_ids.clear();
                    break;
                }
                const int id_task = slots[t.id_slot].task->id;
                if (std::find(prefill_cancel_ids.begin(), prefill_cancel_ids.end(), id_task) == prefill_cancel_ids.end()) {
                    prefill_cancel_ids.push_back(id_task);
                }
            }
            if (!prefill_cancel_ids.empty()) {
                llama_set_ubatch_abort_callback(ctx_tgt, &server_context_impl::prefill_cancel_cb, this);
                cancel_guard.ctx = ctx_tgt;
                cancel_guard.ids = &prefill_cancel_ids;
            }
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        bool spec_processed_early = false;
        bool spec_early_ok        = true;
        {
            for (auto & s : slots) { s.spec_clock.exclude_begin(); }
            const int64_t t_decode_start = ggml_time_us();
            LLAMA_HOSTPROF_SCOPE("srv.verify");
            queue_tasks.yield_to_queue([&]() {
                // #217 trunk keep is lossy, so it may run only when every row is a sampled
                // token or a speculative verify row. Any prompt row (a one-token tail, cache
                // catch-up, checkpoint re-prefill, or a slot still prefilling beside another
                // slot's sample) keeps this call exact. The tag is cleared when decode returns.
                enum llama_decode_phase batch_phase = LLAMA_DECODE_PHASE_GENERATION;
                const int32_t n_view = batch.view.size();
                if (n_view <= 0) {
                    batch_phase = LLAMA_DECODE_PHASE_UNKNOWN;
                } else {
                    for (int32_t i = off; i < off + n_view; ++i) {
                        if (batch.tokens[i].is_prompt) {
                            batch_phase = LLAMA_DECODE_PHASE_PROMPT;
                            break;
                        }
                    }
                }
                llama_set_next_decode_phase(ctx_tgt, batch_phase);
                mmproj_rotate_prompt_left = -1; // [GH172]
                // [SPLITOVL] a single-slot verify longer than the first window runs as pipelined windows
                // (verify rows only: a prompt chunk keeps its ubatch size)
                const bool ovl_win = split_ovl_window > 0 && batch_phase == LLAMA_DECODE_PHASE_GENERATION &&
                    n_view > split_ovl_window && server_view_one_seq(batch.view) &&
                    llama_split_overlap_set_window(ctx_tgt, split_ovl_window);
                spec_ovl_win_active = ovl_win;
                if (batch_phase == LLAMA_DECODE_PHASE_PROMPT) {
                    // fork PPLAN: the prompt rows later calls add (the rest of this batch + each slot's unread prompt),
                    // so the context sizes its compute buffers once for the depth the prompt reaches
                    int64_t rows_after = std::max<int64_t>(0, (int64_t) batch.size() - off - n_view);
                    int64_t unread = 0;
                    for (const auto & slot : slots) {
                        if (slot.state == SLOT_STATE_PROCESSING_PROMPT && slot.task) {
                            const int64_t left = std::max<int64_t>(0, (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens());
                            unread = params_base.kv_unified ? unread + left : std::max(unread, left);
                        }
                    }
                    llama_set_next_prompt_rows(ctx_tgt, (int32_t) std::min<int64_t>(INT32_MAX, rows_after + unread));
                    // [GH172] --mmproj-rotate-min-tokens: what this decode and the later ones still have to read
                    mmproj_rotate_prompt_left = (int64_t) n_view + rows_after + unread;
                }
                // [V082-TOOLSAMP] Sync upcoming speculative linear verify drafts to multi-row GPU penalties samplers
                for (auto & slot : slots) {
                    if (!slot.smpl) {
                        continue;
                    }
                    if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate() &&
                            !slot.spec_draft.empty() && !slot.spec_smpl_after_verify) {
                        common_sampler_prepare_backend(slot.smpl.get(), slot.spec_draft.data(), slot.spec_draft.size());
                    } else {
                        common_sampler_prepare_backend(slot.smpl.get(), nullptr, 0);
                    }
                }
                if (llama_moe_cache_verify(ctx_tgt, 0, 0, 0) && !ovl_win && !spec_tree1seq && !spec_q4s_tree) {
                    for (const auto & slot : slots) {
                        const auto & rows = slot.spec_i_batch;
                        if (slot.spec_is_replay || slot.spec_smpl_after_verify || !slot.spec_tree.empty() || slot.spec_leaf_armed ||
                                rows.size() < 2 || rows.size() > 8 || rows.size() != slot.spec_draft.size() + 1 ||
                                rows.front() < off || rows.back() >= off + n_view || rows.back() - rows.front() != (int32_t) rows.size() - 1) {
                            continue;
                        }
                        llama_moe_cache_verify(ctx_tgt, rows.front() - off, (int32_t) rows.size(), 0);
                    }
                }
                bool draft_ahead_armed = false;
                if (spec && ctx_dft && common_speculative_draft_ahead_enabled(spec.get()) &&
                        batch_phase == LLAMA_DECODE_PHASE_GENERATION && !ovl_win && !ckpt_armed && !handoff_on &&
                        !ingraph_on && !spec_tree1seq && (!spec_q4s_tree || common_nano_hybrid_tree_on()) &&
                        !params_base.speculative.grammar_forced &&
                        !batch.has_embd() && slots.size() == 1 && !batch.view.tokens.empty()) {
                    const auto & slot = slots[0];
                    if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate() && !slot.spec_draft.empty() &&
                            !slot.spec_is_replay && !slot.spec_smpl_after_verify && slot.spec_tree.empty() &&
                            slot.spec_q4s_tree.n_leaves == 0 && slot.spec_tree1.size() == 0 &&
                            !slot.spec_leaf_armed && !slot.spec_media && !slot.prompt.tokens.has_mtmd &&
                            slot.task && slot.task->params.sampling.grammar.empty() &&
                            slot.spec_i_batch.size() == slot.spec_draft.size() + 1 &&
                            n_view == (int32_t) slot.spec_i_batch.size() &&
                            slot.spec_i_batch.front() == off &&
                            slot.spec_i_batch.back() == off + n_view - 1) {
                        const int32_t n_d = (int32_t) slot.spec_draft.size();
                        const ggml_mtp_ahead_pq_input * pq_ptr = nullptr;
                        static thread_local ggml_mtp_ahead_pq_input pq_in;
                        if (ggml_mtp_ahead_exact_pq_enabled() && slot.smpl &&
                                n_d >= 1 && n_d <= GGML_MTP_AHEAD_MAX_DRAFT &&
                                !slot.spec_draft_q.empty() && slot.spec_draft_q.size() <= slot.spec_draft.size()) {
                            pq_in = {};
                            if (common_sampler_peek_pq_draws(slot.smpl.get(), pq_in.u_draws, n_d + 1)) {
                                bool q_fit = true;
                                for (size_t j = 0; j < slot.spec_draft_q.size(); ++j) {
                                    const auto & qj = slot.spec_draft_q[j];
                                    if ((int32_t) qj.size() > GGML_MTP_AHEAD_PQ_MAX_Q) {
                                        q_fit = false;
                                        break;
                                    }
                                    pq_in.q_len[j] = (int32_t) qj.size();
                                    for (size_t k = 0; k < qj.size(); ++k) {
                                        pq_in.q_ids[j][k]   = (int32_t) qj[k].id;
                                        pq_in.q_probs[j][k] = qj[k].p;
                                    }
                                }
                                if (q_fit) {
                                    pq_in.enabled = 1;
                                    pq_ptr = &pq_in;
                                }
                            }
                        }
                        // On temp > 0 sampled requests, launching draft-ahead without pq_ptr (e.g. hybrid-ngram
                        // point-mass spans or active reasoning-budget forcing) predicts greedy ID-match and misses
                        // p/q verification on nearly every round; only arm when greedy or exact/mode-biased pq is ready.
                        if (slot.task->params.sampling.temp <= 0.0f || pq_ptr != nullptr) {
                            draft_ahead_armed = common_speculative_draft_ahead_arm_verify_pq(
                                    spec.get(), slot.id, batch.view.tokens[0].pos[0],
                                    batch.view.tokens[0].id, slot.spec_draft.data(), n_d, pq_ptr);
                        }
                    }
                }
                ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
                mmproj_rotate_prompt_left = -1; // [GH172] only valid inside the decode above
                if (ret == 0 && draft_ahead_armed) {
                    common_speculative_draft_ahead_launch(spec.get());
                }
                if (ret == 0 && (spec_tree1seq || spec_q4s_tree)) {
                    batch.tree1seq_hide(off, (llama_seq_id) params_base.n_parallel);
                }
                if (ovl_win) {
                    llama_split_overlap_set_window(ctx_tgt, 0);
                    n_split_ovl_rounds++;
                }
                if (spec && common_speculative_verify_prestage_enabled()) {
                    // VERIFY-PRESTAGE: the decode replaced a slot's placeholder draft tokens (spec_draft / spec_draft_q
                    // hold the real ones now): mirror them in the batch and in the slot's token history. Also after a
                    // failed decode, so a retry of this batch sends the real ids.
                    for (auto & slot : slots) {
                        const int32_t n_fix = common_speculative_prestage_patched(spec.get(), slot.id);
                        if (n_fix > 0) {
                            slot.spec_prestage_fix(batch, n_fix);
                        }
                    }
                }
                if (ret == 0 && llama_context_dspine_pipe_mode(ctx_dft ? ctx_dft : ctx_tgt) == 1 && spec && has_output && !ovl_win &&
                        batch_phase == LLAMA_DECODE_PHASE_GENERATION && !ckpt_armed && !handoff_on &&
                        common_speculative_can_pipe_process(spec.get(), batch.view)) {
                    spec_early_ok        = common_speculative_process(spec.get(), batch.view);
                    spec_processed_early = true;
                }
                if (ret == 0 && has_output && !ovl_win) {
                    // a windowed verify is waited per window by the row reads (llama_get_logits_ith)
                    if ((server_selfcommit_enabled() || server_q4s_win_enabled()) && !spec && !ckpt_armed && !handoff_on &&
                            batch_phase == LLAMA_DECODE_PHASE_GENERATION) {
                        static bool logged_selfcommit_sync = false;
                        if (!logged_selfcommit_sync) {
                            logged_selfcommit_sync = true;
                            SRV_WRN("%s", "[SELFCOMMIT] plain decode redundant sync hold active (1 sync/step)\n");
                        }
                        llama_synchronize_hold(ctx_tgt, true);
                        selfcommit_sync_held = true;
                    } else {
                        llama_synchronize(ctx_tgt);
                    }
                }
            });
            t_decode_pass += ggml_time_us() - t_decode_start;
            for (auto & s : slots) { s.spec_clock.exclude_end(); }
        }
        if (ingraph_on) {
            // fork (Q4ARCH-G4): finalize in-graph MTP prompt pass and pull final 1-row carry before checkpoints/drafting
            ingraph.finish(ret == 0);
        }
        if (!prefill_cancel_ids.empty()) {
            llama_set_ubatch_abort_callback(ctx_tgt, nullptr, nullptr);
            cancel_guard.ctx = nullptr;
            if (ret == 2) {
                // stopped between ubatches: the memory holds part of the view. Roll back each cancelled slot to its
                // newest completed checkpoint before this batch so already-prefilled prompt work survives in the
                // slot and RAM prompt cache; fall back to prompt_clear() if no clean checkpoint is available.
                for (auto & slot : slots) {
                    if (slot.task && std::find(prefill_cancel_ids.begin(), prefill_cancel_ids.end(), slot.task->id) != prefill_cancel_ids.end()) {
                        llama_pos batch_pos0 = INT32_MAX;
                        for (int32_t i = off; i < batch.size(); ++i) {
                            if (batch.tokens[i].id_slot == slot.id) {
                                batch_pos0 = std::min(batch_pos0, batch.tokens[i].pos[0]);
                            }
                        }
                        bool recovered = false;
                        if (!slot.prompt.tokens.has_mtmd && batch_pos0 < INT32_MAX && !slot.prompt.checkpoints.empty()) {
                            llama_state_seq_flush(ctx_tgt);
                            for (auto it = slot.prompt.checkpoints.rbegin(); it != slot.prompt.checkpoints.rend(); ++it) {
                                if (it->empty() || it->n_tokens <= 0 || it->n_tokens > slot.prompt.n_tokens() ||
                                        it->pos_min < 0 || it->pos_max < it->pos_min || it->pos_max >= batch_pos0) {
                                    continue;
                                }
                                if (ckpt_needs_dft() && it->data_dft.empty()) {
                                    continue;
                                }
                                if (!sj_kvarn_ckpt_reachable(slot.id, *it)) {
                                    continue;
                                }
                                const llama_pos p_restore = std::max(it->pos_min + 1, it->pos_max);
                                const size_t    n_restore = std::min(slot.prompt.tokens.size_up_to_pos(p_restore), (size_t) it->n_tokens);
                                if (p_restore > batch_pos0 || n_restore == 0) {
                                    continue;
                                }
                                try {
                                    if (llama_state_seq_set_data_ext(ctx_tgt, it->data_tgt.data(), it->data_tgt.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != it->data_tgt.size()) {
                                        break; // ctx_tgt may have been partially mutated; fall back to prompt_clear()
                                    }
                                    const bool dft_sj_exact = ctx_dft && !it->data_dft.empty() &&
                                            llama_sj_kvarn_ckpt_sealed_end(it->data_dft.data(), it->data_dft.size(), nullptr) >= 0;
                                    const llama_state_seq_flags dft_restore_flags =
                                            (ckpt_needs_dft() ? ckpt_dft_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) |
                                            (dft_sj_exact ? LLAMA_STATE_SEQ_FLAGS_SJ_EXACT : 0);
                                    if ((ctx_dft && !it->data_dft.empty() && llama_state_seq_set_data_ext(ctx_dft, it->data_dft.data(), it->data_dft.size(), slot.id,
                                                    dft_restore_flags) != it->data_dft.size()) ||
                                            !common_speculative_restore_state(spec.get(), slot.id, it->data_spec)) {
                                        break;
                                    }
                                    if (sj_kvarn_rm_floor(slot.id, p_restore) != p_restore) {
                                        break;
                                    }
                                    llama_sj_kvarn_prefill_cut(ctx_tgt, slot.id, p_restore);
                                    if (ctx_dft) {
                                        llama_sj_kvarn_prefill_cut(ctx_dft, slot.id, p_restore);
                                    }
                                    // Call llama_memory_seq_rm directly instead of slot.mem.seq_rm (which GGML_ABORTs on false)
                                    if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, p_restore, -1) ||
                                            (ctx_dft && !llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, p_restore, -1))) {
                                        break;
                                    }
                                    slot.prompt.tokens.keep_first(n_restore);
                                    for (auto cit = slot.prompt.checkpoints.begin(); cit != slot.prompt.checkpoints.end(); ) {
                                        if (cit->pos_max > p_restore || cit->n_tokens > (int64_t) n_restore) {
                                            slot.ckpt_recycle(*cit);
                                            cit = slot.prompt.checkpoints.erase(cit);
                                        } else {
                                            ++cit;
                                        }
                                    }
                                    slot.sj_kvarn_keep_from = -1;
                                    slot.sj_kvarn_accepted_end = -1;
                                    recovered = true;
                                    slot.bump_prompt_state();
                                    SLT_INF(slot, "prompt read stopped between ubatches: recovered to checkpoint at n_tokens = %zu (%zu checkpoint(s) kept)\n",
                                            n_restore, slot.prompt.checkpoints.size());
                                    break;
                                } catch (const std::exception &) {
                                    break;
                                }
                            }
                        }
                        SLT_INF(slot, "prompt read stopped between ubatches: the request was cancelled, n_tokens = %d\n", slot.prompt.n_tokens());
                        if (!recovered) {
                            slot.prompt_clear();
                        }
                        slot.release();
                        slot.i_batch = -1;
                    }
                }
                prefill_cancel_ids.clear();
                if (ckpt_armed) {
                    llama_state_seq_capture_arm(ctx_tgt, -1, nullptr, 0);
                    batch.ckpt_slot = -1;
                    batch.ckpt_spots.clear();
                    batch.ckpt_branch.clear();
                    batch.ckpt_pinned.clear();
                    batch.ckpt_reason.clear();
                }
                prefill_cancel_stopped = true;
                return true;
            }
            prefill_cancel_ids.clear();
        }
        if (handoff_on) {
            if (!handoff.deferred_count || ret != 0) {
                handoff.release();
            }
            if (handoff.failed || (ret != 0 && handoff.done > 0)) {
                SRV_ERR("ubatch handoff failed (done = %d, ret = %d)\n", handoff.done, ret);
                throw std::runtime_error("MTP ubatch handoff failed");
            }
            // the full catch-up (with the last ubatch deferred by design under PP overlap) is routine: debug level
            if (handoff.done + handoff.deferred_count < batch.view.size()) {
                SRV_WRN("ubatch handoff: helper caught up %d of %d rows during the decode\n", handoff.done, batch.view.size());
            } else {
                SRV_DBG("ubatch handoff: helper caught up %d of %d rows during the decode\n", handoff.done, batch.view.size());
            }
            if (handoff.deferred_count) {
                SRV_DBG("[PP] deferred final device handoff: first %d, rows %d\n", handoff.done, handoff.deferred_count);
            }
        }

        if (ckpt_armed && ret != 0) {
            SRV_WRN("dropping %zu in-call checkpoint(s): the decode returned %d\n", batch.ckpt_spots.size(), ret);
            llama_state_seq_capture_arm(ctx_tgt, -1, nullptr, 0);
            batch.ckpt_slot = -1;
            batch.ckpt_spots.clear();
            batch.ckpt_branch.clear();
            batch.ckpt_pinned.clear();
            batch.ckpt_reason.clear();
        }

        if (ret != 0) {
            // fork (ELASTICMEM): paged elastic KV out of VRAM for a slot's next records -> clear idle slot first,
            // else compute guarantees in descending reservation order using real keep-line record-pool capacity minus
            // records not owned by any single active slot (shared ref>1, lent scratch, idle/non-active sequences),
            // with caps, capacity, and usage all in sealed-record positions (excluding fixed per-slot sink + tail).
            // With --slot-ctx: stop the active slot most over its guarantee (even if not a requester this step); only when
            // none is over does a requester stop (503 in prompt phase, "length" while generating).
            // Without --slot-ctx (DESIGN 7.13 as amended): refuse the newest conversation by first-admit KV age
            // (t_kv_nonempty_us, kept across turns), not by phase (503 in prompt phase, "length" while generating).
            // N7 admission (LLAMA_ADMIT_WAIT_MS -> 503) plugs in at launch_slot_with_task() and
            // SERVER_TASK_TYPE_SLOT_GET (/slots); N7's /slots capacity hint must report guar_i - held_i per slot so a
            // retrying client knows what fits (B3), keeping this path for unbounded growth refusal (DESIGN 7.1(d)).
            if (ret == 1) {
                const llama_seq_id cow_oom_seq = llama_kv_cow_write_failure(ctx_tgt);
                const llama_seq_id oom_seq = cow_oom_seq >= 0 ? cow_oom_seq : llama_elastic_kv_oom_seq(ctx_tgt);
                if (oom_seq >= 0) {
                    if (try_clear_idle_slots()) { return false; }
                    const auto    mem_tgt     = llama_get_memory(ctx_tgt);
                    const int64_t n_ctx_total = (int64_t) llama_n_ctx(ctx_tgt);
                    // fork (ELASTICMEM): real capacity under elastic_keep_line; max-seen floor only if API cannot answer
                    const int64_t cap_pos     = (int64_t) llama_elastic_kv_capacity_pos(ctx_tgt);
                    if (cap_pos > 0) {
                        elastic_pool_cap_max = std::max(elastic_pool_cap_max, cap_pos);
                    }
                    const int64_t raw_pos     = cap_pos > 0 ? cap_pos : elastic_pool_cap_max;
                    std::vector<int32_t> pending_toks(slots.size(), 0);
                    std::vector<int32_t> slot_delta(slots.size(), 0);
                    for (const auto & s : slots) {
                        if (s.is_processing()) {
                            slot_delta[s.id] = llama_elastic_kv_oom_seq_delta(ctx_tgt, s.id);
                        }
                    }
                    for (int32_t i = off; i < batch.size(); ++i) {
                        const auto & t = batch.tokens[i];
                        if (t.id_slot >= 0 && t.id_slot < (int32_t) slots.size() && slots[t.id_slot].is_processing()) {
                            pending_toks[t.id_slot]++;
                            if (t.seq != t.id_slot) {
                                slot_delta[t.id_slot] = std::max(slot_delta[t.id_slot], llama_elastic_kv_oom_seq_delta(ctx_tgt, t.seq));
                            }
                        }
                    }
                    // fork (ELASTICMEM): guarantees in descending reservation order: --slot-ctx cap descending
                    // (reserved before shared; equal caps when no --slot-ctx), then KV-start time t_kv_nonempty_us
                    // ascending (oldest first); guar_i = min(cap_i, max(0, avail_pos - sum of caps ranked above it)).
                    // Usage (held) = exclusively-owned sealed records (ref == 1); slots owning 0 records cannot be preempted.
                    struct slot_guar {
                        server_slot * slot        = nullptr;
                        int32_t       id          = -1;
                        int64_t       res_key     = 0;
                        int64_t       cap         = 0;
                        int64_t       held        = 0;
                        int64_t       shared      = 0;
                        int64_t       kv_since_us = INT64_MAX;
                        int64_t       guar        = 0;
                        int64_t       over        = 0;
                        int32_t       order_idx   = 0;
                    };
                    std::vector<int64_t>   slot_pos_cur(slots.size(), 0);
                    std::vector<slot_guar> active;
                    std::vector<llama_seq_id> active_seqs;
                    int32_t n_shared_active = 0;
                    for (auto & s : slots) {
                        const llama_pos pmax = llama_memory_seq_pos_max(mem_tgt, s.id);
                        slot_pos_cur[s.id] = pmax >= 0 ? (int64_t) (pmax + 1) : 0;
                        if (!s.is_processing()) {
                            continue;
                        }
                        if (s.state == SLOT_STATE_WAIT_OTHER ||
                                (s.task && (s.task->type == SERVER_TASK_TYPE_TTS || s.task->type == SERVER_TASK_TYPE_REALTIME))) {
                            continue;
                        }
                        if (!params_base.slot_ctx.empty() && s.ctx_shared) {
                            ++n_shared_active;
                        }
                        const int64_t owned = (int64_t) llama_elastic_kv_seq_owned_pos(ctx_tgt, s.id);
                        const int64_t kv_us = s.t_kv_nonempty_us > 0 ? s.t_kv_nonempty_us : INT64_MAX;
                        if (cow_oom_seq >= 0 && s.id != cow_oom_seq) { continue; }
                        active.push_back({ &s, s.id, 0, 0, owned, 0, kv_us, 0, 0, 0 });
                        active_seqs.push_back((llama_seq_id) s.id);
                    }
                    // fork (ELASTICMEM): subtract unowned pool records (shared ref>1, lent scratch, idle/non-active)
                    // and align caps/pool fallback to sealed-record positions (minus per-slot sink + tail).
                    std::vector<uint32_t> active_shared(active_seqs.size(), 0);
                    uint32_t fixed_slot_u32 = 0;
                    const uint32_t cap_u32 = (uint32_t) std::min<int64_t>(UINT32_MAX, std::max<int64_t>(0, raw_pos));
                    const int64_t unowned_pos = (int64_t) llama_elastic_kv_unowned_pos(
                            ctx_tgt, cap_u32, active_seqs.data(), (int32_t) active_seqs.size(), active_shared.data(), &fixed_slot_u32);
                    const int64_t fixed_slot_pos = (int64_t) fixed_slot_u32;
                    const int64_t pool_max = std::max<int64_t>(0, n_ctx_total - fixed_slot_pos);
                    const int64_t pool_pos = raw_pos > 0 ? std::min(raw_pos, pool_max) : pool_max;
                    for (size_t i = 0; i < active.size(); ++i) { active[i].shared = (int64_t) active_shared[i]; }
                    const int64_t eq_cap = params_base.kv_unified_per_slot > 0 ? (int64_t) n_ctx_slot()
                            : std::min<int64_t>((int64_t) n_ctx_slot(), n_ctx_total / std::max<int64_t>(1, (int64_t) active.size()));
                    for (auto & a : active) {
                        if (!params_base.slot_ctx.empty()) {
                            if (!a.slot->ctx_shared && a.slot->n_ctx_cap > 0) {
                                a.res_key = (int64_t) a.slot->n_ctx_cap;
                                a.cap     = (int64_t) a.slot->n_ctx_cap;
                            } else {
                                a.res_key = 0;
                                a.cap     = n_shared_active > 0
                                        ? std::min<int64_t>((int64_t) n_ctx_slot(), (int64_t) slot_ctx_share_budget / n_shared_active)
                                        : 0;
                            }
                        } else {
                            a.res_key = eq_cap;
                            a.cap     = eq_cap;
                        }
                        a.cap = std::max<int64_t>(0, a.cap - fixed_slot_pos - a.shared);
                    }
                    std::sort(active.begin(), active.end(), [](const slot_guar & a, const slot_guar & b) {
                        if (a.res_key     != b.res_key)     { return a.res_key     > b.res_key; }
                        if (a.kv_since_us != b.kv_since_us) { return a.kv_since_us < b.kv_since_us; }
                        if (a.slot->t_admit_us != b.slot->t_admit_us) { return a.slot->t_admit_us < b.slot->t_admit_us; }
                        const int64_t ta = a.slot->task ? (int64_t) a.slot->task->id : INT64_MAX;
                        const int64_t tb = b.slot->task ? (int64_t) b.slot->task->id : INT64_MAX;
                        if (ta != tb) { return ta < tb; }
                        return a.id < b.id;
                    });
                    const int64_t     avail_pos  = std::max<int64_t>(0, pool_pos - unowned_pos);
                    int64_t           caps_above = 0;
                    const slot_guar * best_over  = nullptr;
                    const slot_guar * best_req   = nullptr;
                    const slot_guar * newest     = nullptr;
                    for (size_t idx = 0; idx < active.size(); ++idx) {
                        auto & a = active[idx];
                        a.order_idx = (int32_t) idx;
                        a.guar      = std::min(a.cap, std::max<int64_t>(0, avail_pos - caps_above));
                        a.over      = std::max<int64_t>(0, a.held - a.guar);
                        caps_above += a.cap;
                        if (slot_delta[a.id] > 0 || a.held > 0) {
                            newest = &a; // active is oldest-first, so later idx = newest conversation
                        }
                        if (a.held > 0 && a.over > 0 && (best_over == nullptr || a.over > best_over->over ||
                                (a.over == best_over->over && a.order_idx > best_over->order_idx))) {
                            best_over = &a;
                        }
                        if (slot_delta[a.id] > 0) {
                            const int64_t oa = std::max<int64_t>(0, a.held + (int64_t) pending_toks[a.id] - a.guar);
                            const int64_t ob = best_req ? std::max<int64_t>(0, best_req->held + (int64_t) pending_toks[best_req->id] - best_req->guar) : -1;
                            if (best_req == nullptr || oa > ob || (oa == ob && a.order_idx > best_req->order_idx)) {
                                best_req = &a;
                            }
                        }
                    }
                    // fork (ELASTICMEM): without --slot-ctx (DESIGN 7.13 as amended), refuse the newest conversation by
                    // first-admit KV age (t_kv_nonempty_us, kept across turns), not by phase. With --slot-ctx, never
                    // stop a slot under its guarantee while any active slot with exclusively-owned records is over its own.
                    const bool no_slot_ctx_pick = params_base.slot_ctx.empty() && newest != nullptr;
                    const slot_guar * pick = no_slot_ctx_pick ? newest
                            : (best_over != nullptr ? best_over : best_req);
                    if (pick == nullptr && !active.empty()) {
                        SRV_WRN("[ELASTICKV-MU] no requester slot matched oom seq %d; selecting slot with largest owned/pending growth\n",
                                (int) oom_seq);
                        for (const auto & a : active) {
                            if (a.held == 0 && pending_toks[a.id] == 0) { continue; }
                            const bool a_owns = a.held > 0;
                            const bool p_owns = pick != nullptr && pick->held > 0;
                            if (pick == nullptr || (a_owns && !p_owns) ||
                                    (a_owns == p_owns && (pending_toks[a.id] > pending_toks[pick->id] ||
                                    (pending_toks[a.id] == pending_toks[pick->id] && a.order_idx > pick->order_idx)))) {
                                pick = &a;
                            }
                        }
                    }
                    server_slot * victim       = pick != nullptr ? pick->slot : nullptr;
                    const int64_t victim_owned = pick != nullptr ? pick->held : 0;
                    const int64_t victim_guar  = pick != nullptr ? pick->guar : 0;
                    const int64_t victim_over  = pick != nullptr ? pick->over : 0;
                    if (victim != nullptr) {
                        const int32_t stop_id    = victim->id;
                        const int32_t n_pos      = (int32_t) slot_pos_cur[stop_id];
                        const bool    generating = victim->state == SLOT_STATE_GENERATING;
                        if (no_slot_ctx_pick) {
                            int32_t kept_id = -1; int64_t kept_pos = 0;
                            for (const auto & a : active) {
                                if (a.id != stop_id && (kept_id < 0 || (slot_delta[a.id] > 0 && slot_delta[kept_id] == 0))) {
                                    kept_id = a.id; kept_pos = slot_pos_cur[a.id];
                                }
                            }
                            for (const auto & s : slots) {
                                if (kept_id < 0 && !s.is_processing() && s.id != stop_id && slot_pos_cur[s.id] > 0) { kept_id = s.id; kept_pos = slot_pos_cur[s.id]; break; }
                            }
                            if (kept_id >= 0) {
                                SRV_WRN("[ELASTICKV-MU] no --slot-ctx: slot %d at %d pos refused (%s), older slot %d at %" PRId64 " pos keeps its memory\n",
                                        stop_id, n_pos, generating ? "length" : "503", kept_id, kept_pos);
                            }
                        }
                        SRV_WRN("[ELASTICKV-MU] slot %d stopped (%s) at %d positions (owned %" PRId64 ", guar %" PRId64 ", over %" PRId64 ", avail %" PRId64 ", unowned %" PRId64 "): %s (other slots continue)\n",
                                stop_id, generating ? "length" : "503 unavailable", n_pos,
                                victim_owned, victim_guar, victim_over, avail_pos, unowned_pos,
                                cow_oom_seq >= 0 ? "cannot reserve a private KV page"
                                        : no_slot_ctx_pick ? "newest conversation refused without --slot-ctx"
                                        : (victim_over > 0 ? "most over guarantee" : "no VRAM for next records"));
                        if (!victim->prompt.tokens.has_mtmd && n_pos < victim->prompt.n_tokens()) {
                            victim->prompt.tokens.keep_first((size_t) n_pos);
                        }
                        if (generating && victim->task && victim->task->type == SERVER_TASK_TYPE_COMPLETION) {
                            victim->truncated = true; victim->stop = STOP_TYPE_LIMIT; victim->has_next_token = false;
                            if (victim->stats.n_gen > 0) {
                                victim->print_timings();
                            }
                            send_final_response(*victim);
                        } else {
                            // fork (ELASTICMEM): n>1 children waiting on a prompt-phase victim get the same 503 and are released
                            const std::string oom_err = "context memory exhausted: retry later";
                            if (victim->task && victim->task->is_parent()) {
                                const int parent_id = victim->task->id;
                                for (auto & other : slots) {
                                    if (other.state == SLOT_STATE_WAIT_OTHER && other.task && other.task->id_parent == parent_id) {
                                        send_error(other, oom_err, ERROR_TYPE_UNAVAILABLE);
                                        other.release();
                                        other.i_batch = -1;
                                    }
                                }
                            }
                            if (victim->task) {
                                send_error(*victim, oom_err, ERROR_TYPE_UNAVAILABLE);
                            }
                        }
                        victim->release();
                        victim->prompt_clear();
                        victim->i_batch = -1;
                        if (batch.ckpt_slot == stop_id) {
                            batch.ckpt_slot = -1;
                            batch.ckpt_spots.clear();
                            batch.ckpt_branch.clear();
                            batch.ckpt_pinned.clear();
                            batch.ckpt_reason.clear();
                        }
                        const int32_t old_size = batch.size();
                        std::vector<int32_t> remap((size_t) (old_size - off), -1);
                        int32_t dst = off;
                        for (int32_t i = off; i < old_size; ++i) {
                            if (batch.tokens[i].id_slot == stop_id) { continue; }
                            remap[(size_t) (i - off)] = dst;
                            if (dst != i) { batch.tokens[dst] = batch.tokens[i]; }
                            ++dst;
                        }
                        batch.tokens.resize(dst);
                        auto fix = [&](int32_t & idx) { if (idx >= off) { idx = idx < old_size ? remap[(size_t) (idx - off)] : -1; } };
                        for (auto & s : slots) {
                            if (!s.is_processing()) { continue; }
                            fix(s.i_batch); fix(s.spec_tree1_b0); fix(s.spec_leaf_row); fix(s.spec_leaf_chk_row);
                            for (int32_t & idx : s.spec_i_batch) { fix(idx); }
                            for (auto & p : s.spec_tree) { for (int32_t & idx : p.rows) { fix(idx); } }
                        }
                        return false;
                    }
                }
            }
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
            // fork (ELASTICMEM): record when an empty slot's KV first becomes non-empty (shared stamp so tie-break uses t_admit_us)
            int64_t t_kv_now = 0;
            for (auto & s : slots) {
                if (s.is_processing() && s.t_kv_nonempty_us == 0) {
                    if (t_kv_now == 0) { t_kv_now = ggml_time_us(); }
                    s.note_kv_state(t_kv_now);
                }
            }
        }

        // PP-1: a finished prompt with nothing else running starts the target's generation phase now; its expert
        // refill streams in while the helper catches up below, and is joined before the first sampled token.
        struct pp_overlap_guard_t {
            llama_context * ctx = nullptr;
            bool active = false;
            ~pp_overlap_guard_t() {
                if (active && ctx) {
                    try {
                        llama_prompt_warm_join(ctx);
                    } catch (const std::exception & e) {
                        SRV_ERR("pp overlap cleanup: %s\n", e.what());
                    }
                }
            }
        } pp_overlap_guard{ctx_tgt, false};
        const bool start_pp_overlap = pp_overlap && handoff.deferred_count > 0 &&
                std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                    return slot.state == SLOT_STATE_DONE_PROMPT;
                }) && std::none_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                    return slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_GENERATING;
                });
        if (start_pp_overlap && !ckpt_armed) {
            pp_overlap_guard.active = true;
            queue_tasks.yield_to_queue([&]() {
                llama_set_decode_phase_async(ctx_tgt, LLAMA_DECODE_PHASE_GENERATION);
            });
        }

        const int64_t t_deferred_start = handoff.deferred_count ? ggml_time_us() : 0;
        // fork: grow draft scratch only for a large prompt, then return it before generation.
        if (ctx_dft && !ingraph_on && batch.view.size() > 3072 &&
                single_seq_prompt) {
            llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_PROMPT);
        }

        // in-call checkpoints: catch the hybrid draft up to each captured target boundary before saving it.
        int32_t spec_processed = 0;
        const bool spec_ranges = ckpt_armed && !ingraph_on && !media_slot && common_speculative_supports_process_range(spec.get());
        if (ckpt_armed) {
            server_slot * cslot = nullptr;
            for (auto & s : slots) {
                if (s.id == batch.ckpt_slot) {
                    cslot = &s;
                }
            }
            std::vector<std::vector<uint8_t>> pf_bufs;
            if (ckpt_pf.valid()) {
                ckpt_pf_stop->store(true);
                const int64_t t_pf_us = ggml_time_us();
                try {
                    pf_bufs = ckpt_pf.get();
                } catch (const std::exception &) {
                    // allocation failed on the helper: update_tgt allocates as before
                }
                SRV_INF("[CKPT_PF] %zu prefaulted buffer(s) of %zu bytes, wait %.2f ms\n", pf_bufs.size(),
                        pf_bufs.empty() ? (size_t) 0 : pf_bufs.front().size(), (ggml_time_us() - t_pf_us) / 1000.0);
            }
            for (size_t k = 0; k < batch.ckpt_spots.size() && cslot && cslot->task; ++k) {
                llama_pos p_min = -1;
                llama_pos p_max = -1;
                if (!llama_state_seq_capture_select(ctx_tgt, (int32_t) k, &p_min, &p_max) || p_min < 0) {
                    SLT_WRN(*cslot, "in-call checkpoint at n_tokens = %d was not captured\n", batch.ckpt_spots[k]);
                    continue;
                }
                const bool spot_handed = handoff_on && k < handoff.spot_have.size() && handoff.spot_have[k];
                if (spec_ranges) {
                    const int32_t end = batch.ckpt_spots[k] - batch.view.tokens.front().pos[0];
                    bool ok = false;
                    if (spot_handed || (handoff_on && end <= handoff.done)) {
                        // the helper already passed this spot inside the decode; its state there was stashed
                        ok = spot_handed;
                    } else {
                        queue_tasks.yield_to_queue([&]() {
                            ok = common_speculative_process_range(spec.get(), batch.view, std::max(spec_processed, handoff.done),
                                    end - std::max(spec_processed, handoff.done));
                        });
                    }
                    if (!ok) {
                        llama_state_seq_capture_select(ctx_tgt, -1, nullptr, nullptr);
                        throw std::runtime_error("failed to process speculative checkpoint range");
                    }
                    spec_processed = end;
                }
                if (cslot->ckpt_spare.empty() && !pf_bufs.empty()) {
                    // a size mismatch falls back to a fresh buffer inside update_tgt
                    cslot->ckpt_spare = std::move(pf_bufs.back());
                    pf_bufs.pop_back();
                }
                create_checkpoint_at(*cslot, batch.ckpt_spots[k], p_min, p_max, /*exact=*/ false); // [#240] in-call spots are seal-grid spots: plain
                if (ckpt_msg_on() && !cslot->prompt.checkpoints.empty() &&
                        cslot->prompt.checkpoints.back().n_tokens == batch.ckpt_spots[k]) {
                    if (k < batch.ckpt_pinned.size() && batch.ckpt_pinned[k]) {
                        for (auto & o : cslot->prompt.checkpoints) { o.pinned = false; }
                        cslot->prompt.checkpoints.back().pinned = true;
                    }
                    if (k < batch.ckpt_branch.size() && batch.ckpt_branch[k]) {
                        cslot->prompt.checkpoints.back().branch = true;
                    }
                    const char * reason = k < batch.ckpt_reason.size() && batch.ckpt_reason[k] ? batch.ckpt_reason[k] : "unknown";
                    SLT_INF(*cslot, "[CKMSG] created in-call checkpoint at n_tokens = %" PRId64 " (reason = %s, pinned = %d, total = %zu/%d)\n",
                            cslot->prompt.checkpoints.back().n_tokens, reason,
                            (int) cslot->prompt.checkpoints.back().pinned,
                            cslot->prompt.checkpoints.size(), params_base.n_ctx_checkpoints);
                } else if (k < batch.ckpt_branch.size() && batch.ckpt_branch[k] && !cslot->prompt.checkpoints.empty() &&
                        cslot->prompt.checkpoints.back().n_tokens == batch.ckpt_spots[k]) {
                    cslot->prompt.checkpoints.back().branch = true; // [CKPTDYN]
                    SLT_INF(*cslot, "context checkpoint at n_tokens = %" PRId64 " marked as a message boundary (LLAMA_SERVER_CKPT_BRANCH)\n",
                            cslot->prompt.checkpoints.back().n_tokens);
                }
                if (spot_handed && !cslot->prompt.checkpoints.empty()) {
                    cslot->prompt.checkpoints.back().data_spec = handoff.spot_state[k];
                } else if (ingraph_on && !cslot->prompt.checkpoints.empty() &&
                        cslot->prompt.checkpoints.back().n_tokens == batch.ckpt_spots[k]) {
                    // fork (Q4ARCH-G4): populate in-call checkpoint speculative carry from the captured 1-row device carry
                    std::vector<uint8_t> ig_state;
                    if (!common_speculative_ingraph_ckpt_state(spec.get(), cslot->id, (int32_t) k, ig_state)) {
                        llama_state_seq_capture_select(ctx_tgt, -1, nullptr, nullptr);
                        throw std::runtime_error("failed to read in-graph MTP checkpoint carry");
                    }
                    cslot->prompt.checkpoints.back().data_spec = std::move(ig_state);
                }
                llama_state_seq_capture_select(ctx_tgt, -1, nullptr, nullptr);
            }
            llama_state_seq_capture_arm(ctx_tgt, -1, nullptr, 0);
            batch.ckpt_slot = -1;
            batch.ckpt_spots.clear();
            batch.ckpt_branch.clear();
            batch.ckpt_pinned.clear();
            batch.ckpt_reason.clear();
        }
        // Defer overlap start past ckpt_armed so create_checkpoint_at (state flush/sync/save) cannot race with pp_warm_thread.
        if (start_pp_overlap && ckpt_armed) {
            pp_overlap_guard.active = true;
            queue_tasks.yield_to_queue([&]() {
                llama_set_decode_phase_async(ctx_tgt, LLAMA_DECODE_PHASE_GENERATION);
            });
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec && !ingraph_on) {
            bool ok = spec_early_ok;
            LLAMA_HOSTPROF_SCOPE("srv.spec_process");
            if (!spec_processed_early) {
                queue_tasks.yield_to_queue([&]() {
                    const int32_t from = std::max(spec_processed, handoff.done);
                    ok = (spec_ranges || handoff_on)
                        ? common_speculative_process_range(spec.get(), batch.view, from, batch.view.size() - from)
                        : common_speculative_process(spec.get(), batch.view);
                });
            }

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        if (t_deferred_start) {
            SRV_DBG("[PP] final device catch-up: %d rows, %.3f ms\n", handoff.deferred_count,
                    (ggml_time_us() - t_deferred_start) / 1000.0);
        }
        // fork: finish draft catch-up before returning scratch to the response cache.
        const bool prompt_done = std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.state == SLOT_STATE_DONE_PROMPT;
        });
        const bool other_work = std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
            return slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_GENERATING;
        });
        if (pp_overlap_guard.active) {
            bool joined = true;
            queue_tasks.yield_to_queue([&]() {
                joined = llama_prompt_warm_join(ctx_tgt);
                pp_overlap_guard.active = false;
                llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_GENERATION);
                if (joined) {
                    joined = llama_prompt_warm_join(ctx_tgt);
                }
            });
            if (!joined) {
                throw std::runtime_error("expert cache refill failed");
            }
        } else if (prompt_done && !other_work) {
            selfcommit_sync_release();
            // The deferred range was consumed above, even if the refill stayed synchronous.
            handoff.release();
            queue_tasks.yield_to_queue([&]() {
                if (ctx_dft) {
                    llama_set_decode_phase(ctx_dft, LLAMA_DECODE_PHASE_GENERATION);
                }
                llama_set_decode_phase(ctx_tgt, LLAMA_DECODE_PHASE_GENERATION);
            });
        }
        handoff.release();

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    selfcommit_sync_release();
                    if (!spec && !ctx_dft && llama_kv_cow_enabled(ctx_tgt)) {
                        try {
                            slot.copy_state_to(*child, true);
                        } catch (const std::exception & err) {
                            send_error(*child, err.what());
                            child->release(); // clears the child's caches and any pending CoW copy
                            continue;
                        }
                    } else {
                        slot.copy_state_to(*child);
                    }
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    // [#250] PARSAMPLE (LLAMA_SERVER_PAR_SAMPLE=N >= 2, default off): before the slot loops of post_decode, run the
    // sampler calls of every slot that samples in this pass on N threads. A plain step stores its token (par_id), a
    // draft verify its accepted tokens and the sampler copy the loop would have taken first (par_smpl_save). The loops
    // then use these results in the usual order, so every side effect stays on this thread and in slot order; each
    // slot's sampler sees the same calls in the same order as in the sequential loop, so the tokens are the same.
    // Not used for synthetic-draft rounds or with LLAMA_D1_HEAD (lazy logit rows are rescored on first read).
    std::unique_ptr<server_par_sample_pool> par_pool;

    template <typename InView, typename StopOf>
    void par_sample_prepass(const InView & is_inside_view, int32_t off, const StopOf & spec_is_stop) {
        const int n_thr = server_par_sample_pool::env_threads();
        if (n_thr < 2) {
            return;
        }
        // the d1 head keeps PARSAMPLE off (its row hooks are single-threaded); LLAMA_D1_HEAD=0 means no head (review F8.3)
        static const bool d1 = [] { const char * e = getenv("LLAMA_D1_HEAD"); return e != nullptr && *e != '\0' && strcmp(e, "0") != 0; }();
        if (d1) {
            return;
        }
        struct job {
            server_slot * slot;
            int kind;
            int tok_idx;
            std::function<bool(llama_token, const llama_tokens &)> stop;
            bool save;
        };
        std::vector<job> jobs;
        const bool synth = spec && !common_speculative_get_synth_probs(spec.get()).empty();
        for (auto & slot : slots) {
            if (slot.par_kind != 0) {
                SLT_WRN(slot, "%s", "PARSAMPLE: a sampled result of the previous pass was not used, dropped\n");
            }
            slot.par_kind = 0;
            slot.par_err  = nullptr;
            slot.par_smpl_save.reset();
            if (!slot.is_processing() || !slot.task) {
                continue;
            }
            const auto type = slot.task->type;
            const bool to_gen = slot.state == SLOT_STATE_GENERATING ||
                (slot.state == SLOT_STATE_DONE_PROMPT && !slot.task->params.warm && slot.task->need_sampling() &&
                 type != SERVER_TASK_TYPE_EMBEDDING && type != SERVER_TASK_TYPE_RERANK && type != SERVER_TASK_TYPE_DECISION);
            const bool spec_round = slot.can_speculate() && (!slot.spec_draft.empty() || slot.spec_smpl_after_verify);
            if (to_gen && is_inside_view(slot.i_batch) && !spec_round) {
                // the first loop: one token from row i_batch
                jobs.push_back({&slot, 1, slot.i_batch - off, {}, false});
            } else if (!synth && slot.state == SLOT_STATE_GENERATING && slot.can_speculate() && !slot.spec_draft.empty() &&
                    !slot.spec_smpl_after_verify && slot.spec_q4s_tree.n_leaves == 0 &&
                    slot.spec_i_batch.size() == slot.spec_draft.size() + 1 &&
                    (slot.spec_draft_q.empty() || slot.spec_draft_q.size() == slot.spec_draft.size())) {
                // the second loop: verify the draft (same sampler-copy rule as there)
                const size_t n_draft = slot.spec_draft.size();
                const bool may_replay = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));
                jobs.push_back({&slot, 2, -1, spec_is_stop(slot), !server_bookkeep_enabled() || may_replay});
            }
        }
        if (jobs.size() < 2) {
            return;
        }
        if (!par_pool) {
            par_pool = std::make_unique<server_par_sample_pool>(n_thr);
            SRV_INF("PARSAMPLE: sampling runs on %d threads (LLAMA_SERVER_PAR_SAMPLE)\n", par_pool->n_threads());
        }
        // logits are final after this; the first read also applies the output row order, once, on this thread
        selfcommit_sync_release();
        llama_synchronize(ctx_tgt);
        {
            const job & j0 = jobs.front();
            (void) llama_get_sampled_token_ith(ctx_tgt, j0.kind == 1 ? j0.tok_idx : j0.slot->spec_i_batch.front());
        }
        // the workers' sampler calls would each run ctx_tgt->synchronize() (scheduler and timing state, not thread safe):
        // hold it, the outputs are final; released when this scope ends
        llama_synchronize_hold(ctx_tgt, true);
        struct hold_release { llama_context * c; ~hold_release() { llama_synchronize_hold(c, false); } } hold_guard{ctx_tgt};
        par_pool->run((int) jobs.size(), [&](int i) {
            job & j = jobs[i];
            server_slot & slot = *j.slot;
            slot.par_t0_us = ggml_time_us();
            try {
                if (j.kind == 1) {
                    slot.par_id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, j.tok_idx);
                } else {
                    if (j.save) {
                        slot.par_smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                    }
                    // same pick as the second loop (incl. the RTB hash sampler taking the plain verify)
                    slot.par_accepted = (slot.spec_draft_q.empty() || common_sampler_rtb_hash_enabled())
                        ? common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft, false, j.stop)
                        : common_sampler_sample_and_accept_n_pq(slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch,
                                slot.spec_draft, slot.spec_draft_q, false, slot.spec_is_replay, slot.id, slot.stats.n_gen, j.stop);
                }
            } catch (...) {
                slot.par_err = std::current_exception();
            }
            slot.par_t1_us = ggml_time_us();
            slot.par_kind  = j.kind;
        });
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        LLAMA_HOSTPROF_SCOPE("srv.post_decode");
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
            if (slot.spec_tree1_b0 >= 0 && (!is_inside_view(slot.spec_tree1_b0) ||
                    !is_inside_view(slot.spec_tree1_b0 + (int32_t) slot.spec_tree1.size() - 1))) {
                throw std::runtime_error(string_format("tree1seq batch range [%d, %d) is not inside the current sub-batch [%d, %d)",
                        slot.spec_tree1_b0, slot.spec_tree1_b0 + (int32_t) slot.spec_tree1.size(), off, off + n_batch_tokens));
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        // stop-word check of a draft verify: the antiprompt tail of the slot's text plus the tokens accepted so far
        auto spec_is_stop = [&](server_slot & slot) -> std::function<bool(llama_token, const llama_tokens &)> {
            return [&accept_special_token, &slot = slot](llama_token token, const llama_tokens & prefix) {
                if (slot.task->params.antiprompt.empty()) {
                    return false;
                }
                size_t tail = 0;
                for (const auto & word : slot.task->params.antiprompt) {
                    tail = std::max(tail, word.size());
                }
                size_t from = slot.generated.text.size() - std::min(tail + 4, slot.generated.text.size());
                while (from < slot.generated.text.size() && (static_cast<unsigned char>(slot.generated.text[from]) & 0xc0) == 0x80) {
                    ++from;
                }
                std::string text = slot.generated.text.substr(from);
                for (const auto id : prefix) {
                    text += common_token_to_piece(slot.ctx_tgt, id, accept_special_token(slot, id));
                }
                const std::string piece = common_token_to_piece(slot.ctx_tgt, token, accept_special_token(slot, token));
                text += piece;
                if (validate_utf8(text) < text.size()) {
                    return false;
                }
                for (const auto & word : slot.task->params.antiprompt) {
                    const size_t span = word.size() + piece.size();
                    if (text.find(word, text.size() > span ? text.size() - span : 0) != std::string::npos) {
                        return true;
                    }
                }
                return false;
            };
        };

        // [#250] PARSAMPLE: the sampler calls of this pass, side by side (off unless LLAMA_SERVER_PAR_SAMPLE >= 2)
        par_sample_prepass(is_inside_view, off, spec_is_stop);

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->params.warm) {
                    // background warm prefill done: keep the cache, sample nothing, send nothing
                    SLT_INF(slot, "warm prefill done, n_tokens = %d\n", slot.prompt.n_tokens());
                    if (warm_stagger.on()) {
                        SLT_INF(slot, "warm stagger: %" PRIu64 " piece(s) batched with writers, %" PRIu64 " isolated (checkpoint-restored) so far\n",
                                warm_stagger.n_pieces, warm_stagger.n_pieces_isolated);
                    }
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // [CKREPLY] prompt-end checkpoint: the memory holds exactly the prompt here
                if (ckpt_reply_on() && ckreply_take(slot, "prompt-end")) {
                    slot.ckreply_pend_n = slot.prompt.n_tokens();
                }

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && (!slot.spec_draft.empty() || slot.spec_smpl_after_verify)) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            if (slot.par_kind == 1) {
                slot.par_kind = 0;
                if (slot.par_err) {
                    std::rethrow_exception(std::exchange(slot.par_err, nullptr));
                }
                id = slot.par_id;
            } else {
                scoped_timer timer(t_sampl, n_sampl);
                const bool is_thinking = common_sampler_is_thinking(slot.smpl.get(), slot.think_tracker.get());
                llama_loopcd_apply_ith(slot.ctx_tgt, tok_idx, is_thinking);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }
            bool pit_test_forced = false;
            if (llama_tokens f; server_spec_force::get().apply(slot.task->id, slot.stats.n_gen, {}, f)) {
                id = f[0];
                pit_test_forced = true;
            }

            slot.i_batch = -1;
            slot.settle_moe_verify(1);

            if (server_sampled_logit_bad(slot.smpl.get(), slot.stats.n_gen + 1)) {
                nan_guard_abort(slot);
                return;
            }

            common_sampler_accept(slot.smpl.get(), id, true);
            slot.sj_kvarn_accepted_end = slot.prompt.tokens.pos_next();

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            // a plain (undrafted) step also ends the interval the next speculative round is charged from; otherwise
            // drafters that only draft on a match (n-gram) would have the plain steps in between folded into
            // "round cost by draft width"
            if (FILE * rl = server_spec_round_log()) {
                fprintf(rl, "R %d %d 0 1 %lld 1 0\n", slot.task->id, (int) slot.stats.n_gen,
                        slot.t_spec_round_last > 0 ? (long long) (t_now - slot.t_spec_round_last) : -1LL);
                fflush(rl);
            }
            slot.t_spec_round_last = t_now;
            slot.spec_clock.start(slot.ctx_tgt, slot.ctx_dft);

            slot.stats.n_gen += 1;
            slot.draft_vocab_bypass_note(id, params_base.speculative.draft.vocab_bypass);
            if (ctx_dft != nullptr && llama_draft_vocab_n_hot(ctx_dft) > 0 && server_draft_vocab_hot_live_enabled()) {
                llama_draft_vocab_observe_live(ctx_dft, &id, 1);
            }

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }
            if (slot.pit_active) {
                populate_pit(slot, result, tok_idx);
                if (pit_test_forced) {
                    result.pit.status = COMMON_PIT_FORCED; // test hook: not drawn from the model
                }
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                selfcommit_sync_release();
                slot.print_timings();
                send_final_response(slot);
                if (ckpt_reply_on() && ckreply_take(slot, "reply-end")) { // [CKREPLY] after the response is out
                    slot.ckreply_end_n = slot.prompt.n_tokens();
                }
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    (slot.spec_draft.empty() && !slot.spec_smpl_after_verify) || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();
            const size_t verify_width = slot.spec_smpl_after_verify ? slot.spec_verify_width : n_draft;
            std::vector<completion_token_output> pre_sample_probs;
            std::vector<common_pit_value> pit_res; // served-distribution calibration gate, parallel to the committed ids

            GGML_ASSERT(n_draft > 0 || slot.spec_smpl_after_verify);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // UZU-1T: tokens an extra path commits after the chain's miss, and that path
            std::vector<llama_token> tree_ext;
            int32_t tree_k = -1;
            // TREELITE-b: the leaf's row as a path (rows[depth + 1]) when the leaf extended the round
            common_spec_tree_path leaf_path;
            bool    leaf_won    = false;
            bool    leaf_nf_arm = false;
            int32_t leaf_nf_row = -1;

            // [Q4S-TREE] 1-seq multi-leaf exact p/q tree verify result (inactive unless LLAMA_Q4S_TREE=1 drafted leaves)
            common_sampler_tree_pq_result q4s_tr;
            bool          q4s_tree_used   = false;
            const int32_t q4s_verify_rows = (slot.spec_q4s_tree.n_leaves > 0 && slot.spec_tree1_b0 >= 0)
                ? (int32_t) slot.spec_tree1.size()
                : (int32_t) (1 + n_draft);

            // verify and try to accept the draft
            {
                // fork: a sampler snapshot is used only when this round can require checkpoint replay.
                const bool may_replay = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));
                const bool par_done = slot.par_kind == 2;
                common_sampler_ptr smpl_save(par_done ? slot.par_smpl_save.release() :
                        !server_bookkeep_enabled() || may_replay ? common_sampler_clone(slot.smpl.get()) : nullptr);

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());
                const auto is_stop = spec_is_stop(slot);
                llama_tokens accepted;
                const int64_t t_sample0 = ggml_time_us();
                const bool replayed_verify = bool(slot.spec_smpl_after_verify);
                {
                    LLAMA_HOSTPROF_SCOPE("srv.sample_accept");
                    if (slot.spec_smpl_after_verify) {
                        accepted = slot.spec_draft;
                        accepted.push_back(slot.spec_replay_token);
                        common_sampler_copy(slot.spec_smpl_after_verify.get(), slot.smpl.get());
                        slot.spec_smpl_after_verify.reset();
                        if (slot.spec_topk_rearmed_for_rbudget) {
                            std::vector<llama_token> check_bans;
                            if (!common_sampler_reasoning_done_bans(slot.smpl.get(), check_bans)) {
                                llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                                slot.spec_topk_rearmed_for_rbudget = false;
                                slot.spec_topk_dropped_for_think   = slot.spec_topk_rearm_eligible;
                            }
                        }
                    } else if (par_done) {
                        slot.par_kind = 0;
                        if (slot.par_err) {
                            std::rethrow_exception(std::exchange(slot.par_err, nullptr));
                        }
                        accepted = std::move(slot.par_accepted);
                        // as the sequential branch below: natural accept count, then the forced-token override (DSPINE-FU S4)
                        slot.spec_n_nat = accepted.size();
                        slot.spec_forced = server_spec_force::get().apply(slot.task->id, slot.stats.n_gen, slot.spec_draft, accepted);
                    } else {
                        const bool use_q4s_tree = slot.spec_q4s_tree.n_leaves > 0 && slot.spec_tree1_b0 >= 0 &&
                                llama_tree1seq_declined(slot.ctx_tgt, slot.id) == nullptr &&
                                !replayed_verify && synth_probs.empty() && !slot.spec_is_replay &&
                                !llama_loopcd_is_active(slot.ctx_tgt);
                        if (use_q4s_tree) {
                            q4s_tr = common_sampler_sample_and_accept_tree_pq(
                                    slot.smpl.get(), slot.ctx_tgt, slot.spec_tree1_b0 - off,
                                    slot.spec_draft, slot.spec_draft_q, slot.spec_q4s_tree,
                                    false, slot.id, slot.stats.n_gen, is_stop);
                            accepted      = q4s_tr.tokens;
                            q4s_tree_used = true;
                            slot.spec_n_nat  = accepted.size();
                            slot.spec_forced = false;
                        } else {
                            // [LOOPCD] opt-in LoopCD-Logits (incl. NON_THINK=1) on every verified row, with a temporary think-state copy
                            if (llama_loopcd_is_active(slot.ctx_tgt)) {
                                llama_sampler_ptr tmp_think;
                                if (slot.think_tracker) {
                                    tmp_think.reset(llama_sampler_clone(slot.think_tracker.get()));
                                }
                                for (size_t j = 0; j < spec_i_batch.size(); ++j) {
                                    const bool is_thinking_j = common_sampler_is_thinking(slot.smpl.get(), tmp_think.get());
                                    llama_loopcd_apply_ith(slot.ctx_tgt, spec_i_batch[j], is_thinking_j);
                                    if (tmp_think && j < slot.spec_draft.size()) {
                                        llama_sampler_accept(tmp_think.get(), slot.spec_draft[j]);
                                    }
                                }
                            }
                            const bool use_dev_accept = llama_spec_dev_accept_is_enabled() && !spec_ovl_win_active;
                            if (use_dev_accept && synth_probs.empty()) {
                                static bool logged_dev_accept = false;
                                if (!logged_dev_accept) {
                                    logged_dev_accept = true;
                                    SRV_INF("%s", "[DEVACCEPT] coalesced speculative verify accept ENGAGED (LLAMA_SPEC_DEV_ACCEPT=1)\n");
                                }
                            }
                            accepted = !synth_probs.empty()
                                ? server_sample_and_accept_synth(
                                        slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                                        synth_probs, slot.spec_synth_rng, slot.spec_is_replay)
                                : ((slot.spec_draft_q.empty() || common_sampler_rtb_hash_enabled())
                                    ? (use_dev_accept
                                        ? common_sampler_sample_and_accept_dev(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, false, is_stop)
                                        : common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, false, is_stop))
                                    : (use_dev_accept
                                        ? common_sampler_sample_and_accept_dev_pq(slot.smpl.get(), slot.ctx_tgt, spec_i_batch,
                                                slot.spec_draft, slot.spec_draft_q, false, slot.spec_is_replay, slot.id, slot.stats.n_gen, is_stop)
                                        : common_sampler_sample_and_accept_n_pq(slot.smpl.get(), slot.ctx_tgt, spec_i_batch,
                                                slot.spec_draft, slot.spec_draft_q, false, slot.spec_is_replay, slot.id, slot.stats.n_gen, is_stop)));
                            slot.spec_n_nat = accepted.size();
                            slot.spec_forced = server_spec_force::get().apply(slot.task->id, slot.stats.n_gen, slot.spec_draft, accepted);
                        }
                    }
                    slot.spec_round_restored = replayed_verify;
                }
                slot.spec_sample_end_us = ggml_time_us();
                slot.spec_sample_us += par_done ? (uint64_t) (slot.par_t1_us - slot.par_t0_us)
                                                : (uint64_t) (slot.spec_sample_end_us - t_sample0);
                GGML_ASSERT(accepted.size() >= 1);
                if (server_sampled_logit_bad(slot.smpl.get(), slot.stats.n_gen + 1)) {
                    nan_guard_abort(slot);
                    return;
                }
                if (common_inkspec_log_on() && !slot.spec_is_replay && !replayed_verify) {
                    inkspec_log_round(slot.ctx_tgt, spec_i_batch, slot.spec_draft, accepted.size());
                }
                if (!q4s_tree_used && (!slot.spec_tree.empty() || (spec_tree1seq && slot.spec_tree1_b0 >= 0))) {
                    // UZU-1T: the chain missed at depth n0 and the target committed x there: continue on an extra
                    // path that holds x (only with the in-place rollback the paths were built for)
                    const size_t n0 = accepted.size() - 1;
                    const llama_token x = accepted.back();
                    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const llama_tokens before(accepted.begin(), accepted.end() - 1);
                    if (spec_tree1seq) {
                        // TREE1SEQ: exact sample-and-walk from the chain's node at depth n0, whose target draw x
                        // the chain walk already committed: follow the child holding each draw, sample at its row
                        // a declined tree (split over ubatches, fragmented cells) has exact chain rows only
                        if (slot.spec_tree1_b0 >= 0 && llama_tree1seq_declined(slot.ctx_tgt, slot.id) == nullptr &&
                                !replayed_verify && synth_probs.empty() && !slot.spec_is_replay &&
                                n0 < n_draft && x != slot.spec_draft[n0] && !llama_vocab_is_eog(vocab, x) && !is_stop(x, before) &&
                                llama_get_sampled_token_ith(slot.ctx_tgt, spec_i_batch[0]) == LLAMA_TOKEN_NULL) {
                            llama_tokens pre = before;
                            const auto w = common_tree1seq_walk(slot.spec_tree1, (int32_t) n0, x,
                                    [&](int32_t col) {
                                        const llama_token y = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, slot.spec_tree1_b0 - off + col);
                                        common_sampler_accept(slot.smpl.get(), y, true);
                                        return y;
                                    },
                                    [&](llama_token y) {
                                        const bool st = llama_vocab_is_eog(vocab, y) || is_stop(y, pre);
                                        pre.push_back(y);
                                        return st;
                                    });
                            if (!w.cols.empty()) {
                                tree_ext.assign(w.tokens.begin() + 1, w.tokens.end());
                                slot.spec_tree1_cols = w.cols;
                                tree_k = 0;
                            }
                        }
                    } else if (!replayed_verify && synth_probs.empty() && !slot.spec_is_replay && n0 < n_draft &&
                            x != slot.spec_draft[n0] && !llama_vocab_is_eog(vocab, x) && !is_stop(x, before) &&
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft <= llama_n_rs_seq(ctx_tgt) &&
                            llama_get_sampled_token_ith(slot.ctx_tgt, spec_i_batch[0]) == LLAMA_TOKEN_NULL) {
                        tree_ext = common_spec_tree_extend(slot.smpl.get(), slot.ctx_tgt, slot.spec_draft, slot.spec_tree,
                                n0, x, accepted, slot.spec_tree_pos0,
                                slot.task->params.sampling.grammar.empty() ? slot.task->params.sampling.temp : 0.0f,
                                is_stop, tree_k);
                    }
                    if (tree_ext.empty()) {
                        tree_k = -1;
                    }
                    for (const auto & p : slot.spec_tree) {
                        llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), p.seq, -1, -1);
                    }
                }
                if (slot.spec_leaf_chk_row >= 0 && !slot.spec_leaf_chk.empty()) {
                    // TREELITE-b check: last round's leaf (or noise-floor chain) row against this round's chain row
                    const int32_t chk_mode = common_spec_tree_light_check();
                    const bool ub_ok = chk_mode != 3 ||
                            (slot.spec_leaf_chk_ub0 > 0 && slot.spec_leaf_chk_ub1 > 0 &&
                             slot.spec_leaf_chk_ub1 != slot.spec_leaf_chk_ub0);
                    if (ub_ok) {
                        const float * lg = llama_get_logits_ith(slot.ctx_tgt, slot.spec_leaf_chk_row);
                        const auto cmp = common_spec_tree_light_compare(lg, slot.spec_leaf_chk.data(), slot.spec_leaf_chk.size());
                        slot.spec_leaf_chk_n         += 1;
                        slot.spec_leaf_chk_bad       += !cmp.argmax_same;
                        slot.spec_leaf_chk_nonfinite += cmp.n_nonfinite;
                        slot.spec_leaf_chk_max        = std::max(slot.spec_leaf_chk_max, cmp.dmax);
                        slot.spec_leaf_chk_kld       += cmp.kld;
                        slot.spec_leaf_chk_kld_max    = std::max(slot.spec_leaf_chk_kld_max, cmp.kld);
                        if (chk_mode == 3) {
                            SLT_INF(slot, "[TREELITE-CHECK] row: max logit diff %.6f, argmax %s, kld %.3e, nonfinite %zu, ub %d->%d\n",
                                    cmp.dmax, cmp.argmax_same ? "same" : "DIFFER", cmp.kld, cmp.n_nonfinite,
                                    slot.spec_leaf_chk_ub0, slot.spec_leaf_chk_ub1);
                        } else {
                            SLT_INF(slot, "[TREELITE-CHECK] row: max logit diff %.6f, argmax %s, kld %.3e, nonfinite %zu\n",
                                    cmp.dmax, cmp.argmax_same ? "same" : "DIFFER", cmp.kld, cmp.n_nonfinite);
                        }
                    }
                }
                slot.spec_leaf_chk.clear();
                slot.spec_leaf_chk_row = -1;
                slot.spec_leaf_chk_ub0 = -1;
                slot.spec_leaf_chk_ub1 = -1;
                if (slot.spec_leaf_row >= 0) {
                    // TREELITE-b: the chain missed at the leaf's depth and the target committed the leaf's token: the
                    // next token comes from the leaf's row. Exactly one ubatch must have run the row as a leaf.
                    const bool leaf_ok = slot.spec_leaf_armed && llama_spec_leaf_end(slot.ctx_tgt) == 1;
                    slot.spec_leaf_armed = false;
                    const size_t n0 = accepted.size() - 1;
                    const llama_token x = accepted.back();
                    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const llama_tokens before(accepted.begin(), accepted.end() - 1);
                    if (leaf_ok && tree_ext.empty() && !replayed_verify && synth_probs.empty() && !slot.spec_is_replay &&
                            n0 == (size_t) slot.spec_leaf.depth && n0 < n_draft && x == slot.spec_leaf.token &&
                            x != slot.spec_draft[n0] && !llama_vocab_is_eog(vocab, x) && !is_stop(x, before) &&
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft + 1 <= llama_n_rs_seq(ctx_tgt) &&
                            llama_get_sampled_token_ith(slot.ctx_tgt, spec_i_batch[0]) == LLAMA_TOKEN_NULL) {
                        const float * lg = llama_get_logits_ith(slot.ctx_tgt, slot.spec_leaf_row);
                        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                        const bool leaf_fin = lg != nullptr && n_vocab > 0 &&
                                common_spec_tree_light_logits_finite(lg, (size_t) n_vocab);
                        const int32_t chk_mode = common_spec_tree_light_check();
                        if ((chk_mode == 1 || chk_mode == 2) && lg != nullptr && n_vocab > 0) {
                            slot.spec_leaf_chk.assign(lg, lg + n_vocab);
                            slot.spec_leaf_chk_ub0 = -1;
                        }
                        if (chk_mode < 2) { // 2 = shadow: compared next round, never used
                            if (!leaf_fin) {
                                slot.spec_leaf_nonfinite += 1;
                                SLT_WRN(slot, "%s", "[TREELITE] leaf row has non-finite logits: discarded\n");
                            } else {
                                tree_ext.push_back(common_spec_tree_light_extend(slot.smpl.get(), slot.ctx_tgt, slot.spec_leaf_row));
                                leaf_path.seq = slot.id;
                                leaf_path.rows.assign(n0 + 2, slot.spec_leaf_row);
                                leaf_won = true;
                                tree_k   = 0;
                            }
                        }
                    }
                    slot.spec_leaf_row = -1;
                    slot.spec_leaf     = common_spec_tree_leaf();
                }
                if (spec_leaf_on && common_spec_tree_light_check() == 3 &&
                        tree_ext.empty() && !replayed_verify && synth_probs.empty() && !slot.spec_is_replay &&
                        slot.spec_replay_prefix.empty() && slot.spec_leaf_chk.empty() &&
                        !slot.prompt.tokens.has_mtmd && accepted.size() >= 2 &&
                        slot.spec_leaf_batch_rows == (int32_t) (1 + n_draft) &&
                        ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                        n_draft <= llama_n_rs_seq(ctx_tgt) &&
                        2 + n_draft <= llama_n_ubatch(ctx_tgt) &&
                        2 + n_draft <= llama_n_batch(ctx_tgt)) {
                    // TREELITE-b noise-floor arm: re-decode the last accepted chain token in next round's larger ubatch
                    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const llama_tokens before(accepted.begin(), accepted.end() - 1);
                    if (!llama_vocab_is_eog(vocab, accepted.back()) && !is_stop(accepted.back(), before)) {
                        leaf_nf_row = spec_i_batch[accepted.size() - 1];
                        leaf_nf_arm = true;
                    }
                }
                if (FILE * tl = server_spec_toklog(); tl && !slot.spec_is_replay && !replayed_verify) {
                    const char path = !synth_probs.empty() ? 's' : (!slot.spec_draft_q.empty() && common_sampler_pq_supported(slot.smpl.get()) ? 'p' : 'i');
                    static const std::vector<float> empty_pq;
                    server_spec_toklog_round(tl, slot.id, slot.task->id, (int) slot.stats.n_gen, (int) (slot.prompt.n_tokens() - slot.spec_draft.size()),
                            slot.sampled, slot.spec_draft, slot.spec_draft_q, path, accepted,
                            common_sampler_get_first_rescue(slot.smpl.get()), common_sampler_get_top1_trace(slot.smpl.get()),
                            path == 'p' ? common_sampler_get_pq_trace(slot.smpl.get()) : empty_pq);
                }
                if (!slot.spec_is_replay && params_base.speculative.draft.depth_policy == "cdepth") {
                    // CDEPTH history: target top-1 of the committed rows (the re-decode after a restore is not counted twice)
                    const auto & top1 = common_sampler_get_top1_trace(slot.smpl.get());
                    common_speculative_note_target_conf(spec.get(), slot.id, top1.data(), std::min(top1.size(), accepted.size()));
                }
                // Capture PRE probabilities while the verification rows still exist, before checkpoint replay.
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    pre_sample_probs.resize(accepted.size());
                    for (size_t i = 0; i < accepted.size(); ++i) {
                        pre_sample_probs[i].tok = accepted[i];
                        const int32_t row_i = q4s_tree_used
                            ? (slot.spec_tree1_b0 - off + q4s_tr.keep_cols[i])
                            : spec_i_batch[i];
                        populate_token_probs(slot, pre_sample_probs[i], false, params_base.special, row_i);
                    }
                }

                if (n_draft < 8) {
                    llama_moe_cache_verify(ctx_tgt, spec_i_batch.front() - off, (int32_t) n_draft + 1, (int32_t) accepted.size());
                }
                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // copy mode: the snapshots cover the last n_rs_seq + 1 tokens of the verify batch whatever its
                // width, so a reject of up to n_rs_seq tokens is rolled back in place like a narrow draft. Not on a
                // replay pass (nothing is rejected there) and not when the draft context would need its checkpoint.
                if (n_rollback > 0 && use_ckpt_tgt && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                        spec_copy_wide() && server_copy_inplace() && !slot.spec_is_replay &&
                        n_rollback + (slot.spec_round_kb ? 1 : 0) <= llama_n_rs_seq(ctx_tgt) &&
                        (slot.ctx_dft == nullptr || ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                         n_draft <= llama_n_rs_seq(slot.ctx_dft))) {
                    use_ckpt_tgt = false;
                    slot.spec_inplace_rounds += 1;
                }

                // check for partial draft acceptance
                if (n_rollback > 0 && !q4s_tree_used) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);
                        if (synth_probs.empty()) {
                            slot.spec_smpl_after_verify.reset(common_sampler_clone(slot.smpl.get()));
                            slot.spec_verify_width = n_draft;
                            slot.spec_replay_token = slot.spec_draft.back();
                            slot.spec_draft.pop_back();
                            slot.spec_draft_q.clear();
                        } else if (slot.spec_draft_q.size() > slot.spec_draft.size() - 1) {
                            slot.spec_draft_q.resize(slot.spec_draft.size() - 1);
                        }

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        const int64_t t_restore0 = ggml_time_us();

                        selfcommit_sync_release();
                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        common_speculative_set_state(spec.get(), slot.id, ckpt.data_spec);

                        // the target state may come from an earlier wide round (copy mode): go back to where it was
                        // taken and queue the committed tokens in between for the replay pass
                        int64_t   ckpt_n_tokens = ckpt.n_tokens;
                        llama_pos ckpt_pos_max  = ckpt.pos_max;
                        GGML_ASSERT(slot.spec_replay_prefix.empty());
                        if (slot.spec_ckpt_tgt_n_tokens >= 0 && slot.spec_ckpt_tgt_n_tokens < ckpt.n_tokens) {
                            GGML_ASSERT(!slot.prompt.tokens.has_mtmd);
                            const auto & toks = slot.prompt.tokens.get_tokens();
                            GGML_ASSERT((int64_t) toks.size() >= ckpt.n_tokens);
                            slot.spec_replay_prefix.assign(toks.begin() + slot.spec_ckpt_tgt_n_tokens, toks.begin() + ckpt.n_tokens);
                            ckpt_n_tokens = slot.spec_ckpt_tgt_n_tokens;
                            ckpt_pos_max  = slot.spec_ckpt_tgt_pos_max;
                        }

                        slot.mem.seq_rm(slot.id, ckpt_pos_max + 1, -1);
                        if (slot.spec_round_kb &&
                                llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.id) != ckpt_pos_max) {
                            GGML_ABORT("failed to remove sequence %d (keep-base rollback refused)\n", slot.id);
                        }
                        slot.spec_round_kb = false;

                        slot.prompt.tokens.keep_first(ckpt_n_tokens);
                        GGML_ASSERT(smpl_save);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());
                        if (slot.spec_topk_rearmed_for_rbudget) {
                            std::vector<llama_token> check_bans;
                            if (!common_sampler_reasoning_done_bans(slot.smpl.get(), check_bans)) {
                                llama_set_sampler(slot.ctx_tgt, slot.id, nullptr);
                                slot.spec_topk_rearmed_for_rbudget = false;
                                slot.spec_topk_dropped_for_think   = slot.spec_topk_rearm_eligible;
                            }
                        }

                        slot.spec_restore_rounds += 1;
                        slot.spec_restore_us     += (uint64_t) (ggml_time_us() - t_restore0);

                        // Blocker #5/#6: explicitly cancel the rolled-back verify round by its generation token
                        slot.settle_moe_verify(0);

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                // served-distribution calibration gate: the committed tokens' PIT values, from the verify rows they were
                // sampled from (a round that restores its checkpoint returned above and is read on its replay pass)
                if (slot.pit_active) {
                    pit_res.resize(accepted.size());
                    for (size_t i = 0; i < accepted.size(); ++i) {
                        completion_token_output tmp;
                        tmp.tok = accepted[i];
                        const int32_t row_i = q4s_tree_used
                            ? (slot.spec_tree1_b0 - off + q4s_tr.keep_cols[i])
                            : spec_i_batch[i];
                        populate_pit(slot, tmp, row_i);
                        pit_res[i] = tmp.pit;
                    }
                    // tokens an extra tree path commits after the chain's miss: read now, before the commits below touch the batch
                    if (tree_k >= 0 && !tree_ext.empty()) {
                        const common_spec_tree_path * tpath = (slot.spec_tree1_b0 >= 0 || q4s_tree_used) ? nullptr
                            : &(leaf_won ? leaf_path : slot.spec_tree[tree_k]);
                        for (size_t j = 0; j < tree_ext.size(); ++j) {
                            completion_token_output r;
                            r.tok = tree_ext[j];
                            const int32_t row_j = tpath ? tpath->rows[accepted.size() + j]
                                                        : slot.spec_tree1_b0 - off + slot.spec_tree1_cols[j];
                            populate_pit(slot, r, row_j);
                            pit_res.push_back(r.pit);
                        }
                    }
                    // test hooks (forced tokens) and synthetic acceptance: tokens not drawn from the model
                    if (slot.spec_forced || !synth_probs.empty()) {
                        for (auto & r : pit_res) {
                            r.status = COMMON_PIT_FORCED;
                        }
                    }
                }

                // [MBFIX] Under strict mode-biased (--spec-mb-kappa=3.0), default to feeding the kept count to the
                // adaptive depth controller. LLAMA_SPEC_MB_CTRL=exact restores feeding the exact-rule count (first rescue).
                int32_t n_ctrl = -1;
                if (slot.task->params.sampling.spec_lossy && server_mb_ctrl_exact() &&
                        (!slot.spec_draft_q.empty() || replayed_verify) && synth_probs.empty()) {
                    n_ctrl = common_sampler_get_first_rescue(slot.smpl.get());
                }
                if (slot.spec_forced) {  // the controller sees what the real rule accepted (n_ctrl only caps it)
                    common_speculative_set_accepted_real(spec.get(), slot.id, (int32_t) slot.spec_n_nat - 1);
                }
                if (q4s_tree_used && q4s_tr.leaf_committed) {
                    if (!common_speculative_commit_tree_leaf(spec.get(), slot.id,
                            slot.spec_tree_pos0 + (llama_pos) (q4s_tr.leaf_depth + 1),
                            q4s_tr.leaf_tok, q4s_tr.leaf_depth, q4s_tr.leaf_col)) {
                        SLT_WRN(slot, "%s", "[Q4S-TREE] drafter leaf commit failed\n");
                    }
                }
                {
                    LLAMA_HOSTPROF_SCOPE("srv.spec_accept");
                    common_speculative_accept(spec.get(), slot.id, accepted.size() - 1, n_ctrl, verify_width);
                }

                slot.spec_draft = std::move(accepted);
                slot.spec_draft_q.clear();
            }

            auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            const size_t n_acc_ctl = slot.spec_forced ? slot.spec_n_nat - 1 : n_accepted;  // DSPINE-FU S4
            if (slot.spec_is_replay && !common_speculative_get_synth_probs(spec.get()).empty() && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            {
                // round cost by draft width: the interval between consecutive accept events on this slot covers
                // the draft, the verify decode and the sampling of one round (the first round has no interval).
                const int64_t t_now = ggml_time_us();
                if (slot.t_spec_round_last > 0) {
                    const size_t w = verify_width;
                    if (slot.spec_rounds_by_w.size() <= w) {
                        slot.spec_rounds_by_w.resize(w + 1, 0);
                        slot.spec_round_us_by_w.resize(w + 1, 0);
                        slot.spec_committed_by_w.resize(w + 1, 0);
                        slot.spec_draft_us_by_w.resize(w + 1, 0);
                        slot.spec_verify_us_by_w.resize(w + 1, 0);
                    }
                    slot.spec_rounds_by_w[w]    += 1;
                    slot.spec_round_us_by_w[w]  += (uint64_t) (t_now - slot.t_spec_round_last);
                    slot.spec_committed_by_w[w] += (uint64_t) ids.size();
                    slot.spec_draft_us_by_w[w]  += (uint64_t) slot.spec_draft_us_pending;
                    slot.spec_verify_us_by_w[w] += (uint64_t) t_decode_pass;
                    slot.spec_clock.finish(w);
                    if (slot.spec_sample_end_us > 0) {
                        slot.spec_pre_us += (uint64_t) (t_now - slot.spec_sample_end_us);
                    }
                }
                if (slot.spec_adapt.active() && !common_speculative_last_round_copy(spec.get(), slot.id)) {
                    slot.spec_adapt.observe((int) verify_width, (int) n_acc_ctl, slot.t_spec_round_last > 0 ? t_now - slot.t_spec_round_last : 0);
                }
                if (FILE * rl = server_spec_round_log()) {
                    fprintf(rl, "R %d %d %zu %zu %lld %zu %d\n", slot.task->id, (int) slot.stats.n_gen, (size_t) verify_width, ids.size(),
                            slot.t_spec_round_last > 0 ? (long long) (t_now - slot.t_spec_round_last) : -1LL,
                            slot.spec_forced ? slot.spec_n_nat : ids.size(), (int) slot.spec_round_restored);
                    fflush(rl);
                }
                // (a copy-first span is not the drafter's depth: it does not feed the depth model)
                if (slot.rtb_depth.active() && !common_speculative_last_round_copy(spec.get(), slot.id)) {
                    slot.rtb_depth.observe((int) verify_width, (int) n_accepted,
                            slot.t_spec_round_last > 0 ? t_now - slot.t_spec_round_last : 0, (double) slot.prompt.tokens.pos_next());
                }
                slot.t_spec_round_last = t_now;
                slot.spec_clock.start(slot.ctx_tgt, slot.ctx_dft);
                slot.spec_draft_us_pending = 0;
            }

            for (size_t k = 0; k < slot.verify_budget_accept.size() && k < n_draft; ++k) {
                if (k > n_acc_ctl) {
                    break;
                }
                const double accepted = k < n_acc_ctl ? 1.0 : 0.0;
                slot.verify_budget_accept[k] += 0.05 * (accepted - slot.verify_budget_accept[k]);
            }

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // TREE1SEQ: keep the chain's columns 0..n_accepted and the branch the walk took, in place (its K/V rows move
            // to the cells of their depths, every other tree cell is freed); the branch's tokens join the accepted ones
            // and are not re-decoded
            if (slot.spec_tree1_b0 >= 0) {
                std::vector<int32_t> keep;
                if (q4s_tree_used) {
                    keep = q4s_tr.keep_cols;
                } else {
                    for (size_t c = 0; c <= n_accepted; ++c) {
                        keep.push_back((int32_t) c);
                    }
                    if (tree_k >= 0) {
                        keep.insert(keep.end(), slot.spec_tree1_cols.begin(), slot.spec_tree1_cols.end());
                    }
                }
                if (!llama_tree1seq_commit(ctx_tgt, slot.id, keep.data(), (int32_t) keep.size())) {
                    // not reached (a declined tree is walked as its chain): keep the sampled token only, drop the
                    // rest of the round from the cache, and let the next round decode from there
                    SLT_ERR(slot, "[TREE1SEQ] compaction of the accepted path failed, keeping the first token (n_accepted = %zu)\n", n_accepted);
                    llama_memory_seq_rm(llama_get_memory(ctx_tgt), slot.id, slot.spec_tree_pos0 + 1, -1);
                    ids.resize(1);
                    pre_sample_probs.resize(std::min<size_t>(pre_sample_probs.size(), 1));
                    pit_res.resize(std::min<size_t>(pit_res.size(), 1));
                    n_accepted = 0;
                    tree_k     = -1;
                    if (q4s_tree_used && q4s_tr.leaf_committed) {
                        if (ctx_dft != nullptr) {
                            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, slot.spec_tree_pos0 + 1, -1);
                        }
                        common_speculative_accept(spec.get(), slot.id, 0);
                        q4s_tr.leaf_committed = false;
                        q4s_tr.leaf_won       = false;
                    }
                }
                if (tree_k >= 0) {
                    if (!spec_tree1seq_commit_dft(slot, n_accepted + 1, off)) {
                        SLT_WRN(slot, "%s", "[TREE1SEQ] drafter feature commit failed\n");
                    }
                    if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                        for (size_t j = 0; j < tree_ext.size(); ++j) {
                            completion_token_output r;
                            r.tok = tree_ext[j];
                            populate_token_probs(slot, r, false, params_base.special, slot.spec_tree1_b0 - off + slot.spec_tree1_cols[j]);
                            pre_sample_probs.push_back(std::move(r));
                        }
                    }
                    ids.insert(ids.end(), tree_ext.begin(), tree_ext.end());
                    slot.stats.n_draft_accepted += (int32_t) tree_ext.size();
                    slot.spec_tree_won    += 1;
                    slot.spec_tree_tokens += tree_ext.size();
                    tree_k = -1; // done here (the per-path block below is the multi-sequence tree's)
                }
                slot.spec_tree1    = common_tree1seq();
                slot.spec_q4s_tree = common_q4s_tree_plan();
                slot.spec_tree1_b0 = -1;
                slot.spec_tree1_cols.clear();
            }
            slot.spec_q4s_tree = common_q4s_tree_plan();
            if (spec_q4s_tree && !slot.spec_round_restored) {
                slot.spec_q4s_rounds       += 1;
                slot.spec_q4s_tree_rounds  += q4s_tree_used ? 1 : 0;
                slot.spec_q4s_tokens       += ids.size();
                slot.spec_q4s_leaf_accepts += (q4s_tree_used && q4s_tr.leaf_won) ? 1 : 0;
                slot.spec_q4s_rows         += (uint64_t) q4s_verify_rows;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
            slot.settle_moe_verify(1 + (int32_t) n_accepted);
            if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == slot.prompt.tokens.pos_next()) {
                slot.sj_kvarn_accepted_end = slot.prompt.tokens.pos_next();
            }

            if (leaf_nf_arm && tree_k < 0 && n_accepted >= 1 && slot.prompt.n_tokens() > 0) {
                // TREELITE-b noise-floor arm: roll back only ctx_tgt by 1 token so the next round re-decodes it in a
                // larger ubatch; ctx_dft keeps the token's features until pre_decode removes it after drafting
                const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                const float * lg = llama_get_logits_ith(slot.ctx_tgt, leaf_nf_row);
                const llama_pos pos_last = slot.prompt.tokens.pos_next() - 1;
                if (lg != nullptr && n_vocab > 0 && pos_last >= (llama_pos) n_draft &&
                        llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, pos_last, -1)) {
                    slot.spec_leaf_chk.assign(lg, lg + n_vocab);
                    slot.spec_leaf_chk_ub0 = slot.spec_leaf_batch_rows;
                    slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - 1);
                    slot.spec_replay_prefix.push_back(ids[n_accepted - 1]);
                    if (llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == slot.prompt.tokens.pos_next()) {
                        slot.sj_kvarn_accepted_end = slot.prompt.tokens.pos_next();
                    } else {
                        slot.sj_kvarn_accepted_end = -1;
                    }
                }
            }

            if (tree_k >= 0) {
                // UZU-1T: the path's rows of x and the extension go to the drafter now; the target re-decodes those
                // tokens ahead of the next anchor (no output rows), the last extension token is the new anchor
                const auto & tp = leaf_won ? leaf_path : slot.spec_tree[tree_k];
                if (!spec_tree_commit_dft(slot, tp, n_accepted + 1, tree_ext.size())) {
                    SLT_WRN(slot, "%s", "tree verify: drafter feature commit failed\n");
                }
                GGML_ASSERT(slot.spec_replay_prefix.empty());
                slot.spec_replay_prefix.push_back(ids.back());
                slot.spec_replay_prefix.insert(slot.spec_replay_prefix.end(), tree_ext.begin(), tree_ext.end() - 1);
                slot.sampled = tree_ext.back();
                ids.insert(ids.end(), tree_ext.begin(), tree_ext.end());
                slot.stats.n_draft_accepted += (int32_t) tree_ext.size();
                slot.spec_tree_won    += 1;
                slot.spec_tree_tokens += tree_ext.size();
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    for (size_t j = 0; j < tree_ext.size(); ++j) {
                        completion_token_output r;
                        r.tok = tree_ext[j];
                        populate_token_probs(slot, r, false, params_base.special, tp.rows[n_accepted + 1 + j]);
                        pre_sample_probs.push_back(std::move(r));
                    }
                }
            }
            slot.spec_tree.clear();

            if (ctx_dft != nullptr && !ids.empty() && llama_draft_vocab_n_hot(ctx_dft) > 0 && server_draft_vocab_hot_live_enabled()) {
                llama_draft_vocab_observe_live(ctx_dft, ids.data(), ids.size());
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                if (!pre_sample_probs.empty()) {
                    result.prob  = pre_sample_probs[i].prob;
                    result.probs = std::move(pre_sample_probs[i].probs);
                }
                if (i < pit_res.size()) {
                    result.pit = pit_res[i];
                }

                slot.stats.n_gen += 1;
                slot.draft_vocab_bypass_note(ids[i], params_base.speculative.draft.vocab_bypass);

                if (!process_token(result, slot, i + 1 == ids.size())) {
                    if (spec) {
                        common_speculative_draft_ahead_invalidate(spec.get(), GGML_MTP_AHEAD_MISS_STOP_OR_EOS);
                    }
                    slot.print_timings();
                    send_final_response(slot);
                    if (ckpt_reply_on() && ckreply_take(slot, "reply-end")) { // [CKREPLY] after the response is out
                        slot.ckreply_end_n = slot.prompt.n_tokens();
                    }
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();


            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // UZU-1T: build this round's extra paths from the drafter's per-depth candidates and give each a copy of the
    // slot's sequence (the paths are decoded after the chain in the same batch, see handle_last_sampled_token)
    // fixed-width multi-user draft cohort (common/speculative-cohort.h, LLAMA_SPEC_COHORT=1, default off): when the
    // target splits a multi-sequence verify batch by sequence (split_equal: recurrent / hybrid memory, or one KV stream
    // per sequence), every distinct verify width costs one more ubatch. After the drafts of the round exist, pick one
    // shared width and truncate the fresh drafts to it. Exact: tokens past the width are not verified, and the depth
    // controller is fed the verified width (common_speculative_accept n_drafted), as after a grammar cut.
    struct spec_cohort_stats {
        uint64_t rounds    = 0; // multi-slot rounds the cohort looked at
        uint64_t cut       = 0; // rounds it shortened at least one draft
        uint64_t skipped   = 0; // rounds with a slot it cannot model (replay prefix, embeddings, retained draft, prompt rows)
        uint64_t rows_cut  = 0; // draft rows not verified
        uint64_t passes0   = 0; // ubatches the uncut rounds would have run
        uint64_t passes    = 0; // ubatches after the cut
    } spec_cohort_st;
    int spec_cohort_target = -1; // -1 = not decided, 0 = the target takes ragged widths in one ubatch, 1 = it splits

    bool spec_cohort_target_splits() {
        if (spec_cohort_target < 0) {
            const char * rag = getenv("LLAMA_VERIFY_RAGGED");
            const bool ragged = rag != nullptr && atoi(rag) != 0;
            const bool splits = model_tgt != nullptr &&
                    (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ||
                     (!params_base.kv_unified && params_base.n_parallel > 1));
            spec_cohort_target = splits && !ragged ? 1 : 0;
            SRV_INF("[SPEC-COHORT] %s (target %s, LLAMA_VERIFY_RAGGED=%d, row cost %.3f, hysteresis %.3f)\n",
                    spec_cohort_target ? "on" : "off: the target verifies ragged widths in one ubatch",
                    splits ? "splits by sequence" : "does not split by sequence", ragged ? 1 : 0,
                    spec_cohort::cfg::get().row_cost, spec_cohort::cfg::get().hyst);
        }
        return spec_cohort_target == 1;
    }

    void spec_cohort_apply(std::vector<server_slot *> & generating, const std::vector<server_slot *> & drafting) {
        if (!spec_cohort::cfg::get().enabled || !spec || generating.size() < 2 || drafting.empty()) {
            return;
        }
        // tree / leaf verify adds rows of its own; copy spans have their own rollback plan
        if (spec_tree_n > 0 || spec_q4s_tree || spec_leaf_on ||
                params_base.speculative.copy_tail > 0 || params_base.speculative.copy_first > 0) {
            return;
        }
        if (!spec_cohort_target_splits()) {
            return;
        }
        spec_cohort_st.rounds++;

        // prompt rows in the same batch change the split; leave those rounds alone
        const bool has_prompt_slot = std::any_of(slots.begin(), slots.end(), [](const server_slot & s) {
            return s.state == SLOT_STATE_PROCESSING_PROMPT || s.state == SLOT_STATE_STARTED;
        });
        if (has_prompt_slot) {
            spec_cohort_st.skipped++;
            return;
        }

        const int32_t n_spec_max = common_speculative_n_max(spec.get());
        std::vector<spec_cohort::member> ms;
        ms.reserve(generating.size());
        for (server_slot * s : generating) {
            if (!s->spec_replay_prefix.empty() || !s->inp_embd.empty() || s->spec_smpl_after_verify) {
                spec_cohort_st.skipped++;
                return; // rows other than [sampled, draft...]: the split model does not hold
            }
            const bool fresh = std::find(drafting.begin(), drafting.end(), s) != drafting.end() && !s->spec_is_replay;
            spec_cohort::member m;
            m.width = (int32_t) s->spec_draft.size();
            m.cut   = fresh && m.width > 0;
            if (s->spec_adapt.active()) {
                m.p = s->spec_adapt.p;
            } else {
                if ((int32_t) s->verify_budget_accept.size() < n_spec_max) {
                    s->verify_budget_accept.resize(n_spec_max, 0.85); // the per-position EWMA the accept path updates
                }
                m.p = s->verify_budget_accept;
            }
            ms.push_back(std::move(m));
        }

        const spec_cohort::plan pl = spec_cohort::choose(ms, llama_n_ubatch(ctx_tgt));
        if (!pl.changed) {
            return;
        }
        spec_cohort_st.cut++;
        spec_cohort_st.passes0 += pl.passes0;
        spec_cohort_st.passes  += pl.passes;
        for (size_t i = 0; i < generating.size(); ++i) {
            server_slot * s = generating[i];
            const int32_t w = spec_cohort::eff_width(ms[i], pl.width);
            if (w >= (int32_t) s->spec_draft.size()) {
                continue;
            }
            spec_cohort_st.rows_cut += s->spec_draft.size() - (size_t) w;
            s->spec_draft.resize(w);
            if (s->spec_draft_q.size() > (size_t) w) {
                s->spec_draft_q.resize(w);
            }
        }
        if (spec_cohort_st.cut == 1 || (spec_cohort_st.cut % 2000) == 0) {
            SRV_INF("[SPEC-COHORT] width %d over %zu slots: %d -> %d ubatches (score %.3f -> %.3f); "
                    "rounds %" PRIu64 ", cut %" PRIu64 ", skipped %" PRIu64 ", rows cut %" PRIu64 ", ubatches %" PRIu64 " -> %" PRIu64 "\n",
                    pl.width, generating.size(), pl.passes0, pl.passes, pl.score0, pl.score,
                    spec_cohort_st.rounds, spec_cohort_st.cut, spec_cohort_st.skipped, spec_cohort_st.rows_cut,
                    spec_cohort_st.passes0, spec_cohort_st.passes);
        }
    }

    void spec_tree_prepare(server_slot & slot) {
        for (const auto & p : slot.spec_tree) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), p.seq, -1, -1); // a round that never reached its verify
        }
        slot.spec_tree.clear();
        slot.spec_tree1    = common_tree1seq();
        slot.spec_tree1_b0 = -1;
        slot.spec_tree1_cols.clear();
        if (spec_tree1seq) {
            spec_tree1seq_prepare(slot);
            return;
        }
        const auto & draft = slot.spec_draft;
        if (draft.empty() || slot.spec_smpl_after_verify || slot.spec_is_replay || slot.prompt.tokens.has_mtmd ||
                ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS || draft.size() > llama_n_rs_seq(ctx_tgt)) {
            return; // the in-place rollback of the chain is what lets a path extend it
        }
        const common_spec_tree_marg * marg = common_speculative_get_tree_marg(spec.get(), slot.id);
        if (!marg || marg->chain.size() < draft.size() || !std::equal(draft.begin(), draft.end(), marg->chain.begin())) {
            return; // not a block draft with candidates (copy span, other drafter, failed walk)
        }
        const size_t n_rows = (draft.size() + 1 + slot.spec_replay_prefix.size()) * (size_t) (1 + spec_tree_n);
        if (n_rows > (size_t) llama_n_ubatch(ctx_tgt) || n_rows > (size_t) llama_n_batch(ctx_tgt)) {
            return;
        }
        const auto paths = common_spec_tree_build(*marg, draft.size(), spec_tree_n, common_spec_tree_branch());
        auto * mem = llama_get_memory(ctx_tgt);
        for (size_t k = 0; k < paths.size(); ++k) {
            common_spec_tree_path p;
            p.tokens = paths[k];
            p.seq    = (llama_seq_id) (params_base.n_parallel + (int32_t) k);
            llama_memory_seq_rm(mem, p.seq, -1, -1);
            llama_memory_seq_cp(mem, slot.id, p.seq, -1, -1);
            slot.spec_tree.push_back(std::move(p));
        }
        if (!slot.spec_tree.empty()) {
            slot.spec_tree_rounds += 1;
        }
    }

    // TREE1SEQ: the tree of this round from the drafter's per-depth candidates: the chain is columns 0..L, the extra
    // paths (best-first) fill up to LLAMA_TREE1SEQ_COLS columns. No sequence copy: the columns go into the slot's own
    // sequence (handle_last_sampled_token), so no in-place recurrent rollback is needed either (plain KV only).
    void spec_tree1seq_prepare(server_slot & slot) {
        const auto & draft = slot.spec_draft;
        const int32_t max_cols = std::min<int32_t>({
            common_tree1seq_cols(),
            (int32_t) llama_n_ubatch(ctx_tgt),
            (int32_t) llama_n_batch(ctx_tgt),
            (int32_t) std::max<int64_t>(0, (int64_t) slot.n_ctx - (int64_t) slot.prompt.n_tokens()),
        });
        if (draft.empty() || slot.spec_smpl_after_verify || slot.spec_is_replay || slot.prompt.tokens.has_mtmd ||
                !slot.spec_replay_prefix.empty() || (int32_t) draft.size() + 1 >= max_cols) {
            return;
        }
        const common_spec_tree_marg * marg = common_speculative_get_tree_marg(spec.get(), slot.id);
        if (!marg || marg->chain.size() < draft.size() || !std::equal(draft.begin(), draft.end(), marg->chain.begin())) {
            return; // not a block draft with candidates (copy span, other drafter, failed walk)
        }
        const auto paths = common_spec_tree_build(*marg, draft.size(), spec_tree_n, common_spec_tree_branch());
        auto tree = common_tree1seq_build(slot.sampled, draft, paths, max_cols);
        if (tree.size() <= draft.size() + 1) {
            return; // no extra column fits
        }
        if (!common_tree1seq_valid(tree, draft.size())) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                SLT_WRN(slot, "%s", "[TREE1SEQ] declined: the built tree breaks the column layout, verifying the chain\n");
            }
            return;
        }
        if (slot.spec_tree_rounds == 0) {
            size_t n_full = 0;
            for (const auto & t : paths) {
                n_full += common_tree1seq_path_cols(tree, t).size() == t.size() + 1 ? 1 : 0;
            }
            SLT_INF(slot, "[TREE1SEQ] first tree verify: %zu columns (chain %zu + %zu), %zu of %zu extra paths whole\n",
                    tree.size(), draft.size() + 1, tree.size() - draft.size() - 1, n_full, paths.size());
        }
        slot.spec_tree1 = std::move(tree);
        slot.spec_tree_rounds += 1;
    }

    // Q4S-TREE (LLAMA_Q4S_TREE=1): draft 1-3 alternative leaves at depths 0 and/or 1 from the MTP drafter's
    // own per-depth candidate distributions q (before target runs). When 0 leaves are drafted, spec_tree1 stays
    // empty and the round runs the unchanged plain-chain path.
    void spec_q4s_tree_prepare(server_slot & slot, bool single_generating) {
        slot.spec_q4s_tree = common_q4s_tree_plan();
        slot.spec_tree1    = common_tree1seq();
        slot.spec_tree1_b0 = -1;
        slot.spec_tree1_cols.clear();

        const bool nano_ht = common_nano_hybrid_tree_on();
        const int32_t want_leaves = nano_ht ? 1 : common_q4s_tree_leaves();
        const auto & draft = slot.spec_draft;
        if (want_leaves <= 0 || !single_generating || draft.empty() || slot.spec_draft_q.size() != draft.size() ||
                slot.spec_smpl_after_verify || slot.spec_is_replay || slot.prompt.tokens.has_mtmd ||
                !slot.spec_replay_prefix.empty() || llama_loopcd_is_active(slot.ctx_tgt)) {
            return;
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt))) {
            return;
        }
        if (!common_sampler_pq_supported(slot.smpl.get()) || common_sampler_rtb_hash_enabled() ||
                !common_speculative_get_synth_probs(spec.get()).empty() ||
                (!nano_ht && common_sampler_backend_verify_ready(slot.smpl.get())) ||
                common_sampler_greedy_backend_ready(slot.smpl.get())) {
            return;
        }

        const int32_t max_cols = std::min<int32_t>({
            64,
            (int32_t) llama_n_ubatch(ctx_tgt),
            (int32_t) llama_n_batch(ctx_tgt),
            params_base.n_outputs_max_per_seq,
            (int32_t) std::max<int64_t>(0, (int64_t) slot.n_ctx - (int64_t) slot.prompt.n_tokens()),
        });
        if ((int32_t) draft.size() + 1 >= max_cols) {
            return;
        }

        if (!slot.spec_q4s_tree_rng_seeded) {
            const uint32_t base_seed = slot.task ? slot.task->params.sampling.seed : LLAMA_DEFAULT_SEED;
            const uint32_t seed = base_seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : (base_seed ^ 0x9e3779b9u);
            slot.spec_q4s_tree_rng.seed(seed);
            slot.spec_q4s_tree_rng_seeded = true;
        }

        auto plan = nano_ht
            ? common_nano_hybrid_tree_build(slot.sampled, draft, slot.spec_draft_q, max_cols, slot.spec_q4s_tree_rng)
            : common_q4s_tree_build(slot.sampled, draft, slot.spec_draft_q, want_leaves, max_cols, slot.spec_q4s_tree_rng);
        if (plan.n_leaves <= 0 || !common_tree1seq_valid(plan.tree, draft.size())) {
            return;
        }
        slot.spec_tree1    = plan.tree;
        slot.spec_q4s_tree = std::move(plan);
    }

    // TREE1SEQ: a view never cuts through a slot's tree (the library takes a tree from one llama_decode only): end the
    // view before the tree, or stretch it over the tree that starts it (a tree has at most n_ubatch <= n_batch rows,
    // so the stretch only undoes a retry's halved n_batch)
    int32_t tree1seq_view_len(int32_t off, int32_t n) const {
        if (!spec_tree1seq && !spec_q4s_tree) {
            return n;
        }
        for (bool moved = true; moved; ) {
            moved = false;
            for (const auto & slot : slots) {
                if (slot.spec_tree1_b0 < 0 || slot.spec_tree1.size() == 0) {
                    continue;
                }
                const int32_t b0 = slot.spec_tree1_b0;
                const int32_t b1 = std::min<int32_t>(b0 + (int32_t) slot.spec_tree1.size(), batch.size());
                if (b0 < off + n && b1 > off + n) {
                    n     = b0 > off ? b0 - off : b1 - off;
                    moved = true;
                }
            }
        }
        return n;
    }

    // TREE1SEQ: the drafter takes the target features of the branch the walk took (columns spec_tree1_cols, depths
    // d0, d0 + 1, ...) as the slot's committed rows, in place of the chain's rows it got during the verify decode
    bool spec_tree1seq_commit_dft(const server_slot & slot, size_t d0, int32_t off) {
        const auto & cols = slot.spec_tree1_cols;
        if (cols.empty()) {
            return true;
        }
        // trim the rejected chain rows from the draft context before feeding the winning branch's rows at depths d0..
        if (ctx_dft != nullptr) {
            llama_synchronize(ctx_dft);
            if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, slot.spec_tree_pos0 + (llama_pos) d0, -1)) {
                return false;
            }
        }
        const int32_t b0 = slot.spec_tree1_b0 - off;
        // common_speculative_process assumes one contiguous span per sequence, so send each contiguous run of cols
        for (size_t k0 = 0; k0 < cols.size(); ) {
            size_t k1 = k0 + 1;
            while (k1 < cols.size() && cols[k1] == cols[k1 - 1] + 1) {
                ++k1;
            }
            const int32_t beg = b0 + cols[k0];
            const int32_t end = b0 + cols[k1 - 1];
            common_batch b(ctx_tgt);
            for (int32_t i = 0; i <= end; ++i) {
                const bool mine = i >= beg;
                b.add(0, mine ? slot.spec_tree_pos0 + (llama_pos) (d0 + k0 + (size_t) (i - beg)) : 0,
                      mine ? (llama_seq_id) slot.id : (llama_seq_id) params_base.n_parallel, false);
            }
            if (!common_speculative_process(spec.get(), b)) {
                return false;
            }
            k0 = k1;
        }
        return true;
    }

    // TREELITE-b: pick this round's leaf from the drafter's per-depth candidates (handle_last_sampled_token adds it)
    void spec_leaf_prepare(server_slot & slot) {
        slot.spec_leaf_drop();
        if (common_spec_tree_light_check() == 3) {
            return; // noise-floor arm: plain chain rounds only, no leaf row
        }
        const auto & draft = slot.spec_draft;
        // the leaf is one more row to roll back in place, and the batch must stay inside the small-batch kernels
        const size_t n_rows = slot.spec_replay_prefix.size() + 1 + draft.size() + 1;
        if (draft.empty() || slot.spec_smpl_after_verify || slot.spec_is_replay || slot.prompt.tokens.has_mtmd ||
                !slot.use_spec_rejection() || ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                draft.size() + 1 > llama_n_rs_seq(ctx_tgt) || n_rows > (size_t) common_spec_tree_light_rows() ||
                n_rows > (size_t) llama_n_ubatch(ctx_tgt) || n_rows > (size_t) llama_n_batch(ctx_tgt)) {
            return;
        }
        const common_spec_tree_marg * marg = common_speculative_get_tree_marg(spec.get(), slot.id);
        if (!marg || marg->chain.size() < draft.size() || !std::equal(draft.begin(), draft.end(), marg->chain.begin())) {
            return; // not a block draft with candidates (other drafter, failed walk)
        }
        slot.spec_leaf = common_spec_tree_light_pick(*marg, draft.size(), common_spec_tree_light_acc(), common_spec_tree_light_min());
        slot.spec_leaf_n_draft = draft.size();
    }

    // UZU-1T: the drafter takes the target features of the winning path's rows [r0, r0 + n) as the slot's committed
    // rows (positions pos_row0 + r), in place of the chain's rows it got during the verify decode
    bool spec_tree_commit_dft(const server_slot & slot, const common_spec_tree_path & p, size_t r0, size_t n) {
        const int32_t beg = p.rows[r0];
        const int32_t end = p.rows[r0 + n - 1];
        GGML_ASSERT(end - beg + 1 == (int32_t) n);
        common_batch b(ctx_tgt);
        for (int32_t i = 0; i <= end; ++i) {
            // rows before the path's are not this slot's: a sequence id past the drafter's skips them
            const bool mine = i >= beg;
            b.add(0, mine ? slot.spec_tree_pos0 + (llama_pos) (r0 + (size_t) (i - beg)) : 0,
                  mine ? (llama_seq_id) slot.id : (llama_seq_id) (params_base.n_parallel + spec_tree_n), false);
        }
        return common_speculative_process(spec.get(), b);
    }

    // context size of a single slot, capped by --kv-unified-per-slot
    // note: not capped by the training context of the model - the caller may have configured rope scaling
    //       (--rope-scale / --rope-scaling yarn) to extend it
    static constexpr int32_t SLOT_CTX_SHARE_MARGIN = 256; // D-share: per shared slot, one decode step + one record group
    int32_t slot_ctx_share_budget = 0;                     // D-share: cells the shared slots split; 0 = no shared slots
    int64_t elastic_pool_cap_max  = 0;                     // fork (ELASTICMEM): max-seen pool capacity floor when capacity API returns 0

    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        if (!params_base.slot_ctx.empty()) {
            const int32_t mx = *std::max_element(params_base.slot_ctx.begin(), params_base.slot_ctx.end());
            res = std::min(res, mx > 0 ? mx : slot_ctx_share_budget); // all shared: the shared budget
        }

        return res;
    }

    std::vector<int> slot_ctx_list() const {
        std::vector<int> res;
        if (!params_base.slot_ctx.empty()) {
            for (const auto & slot : slots) {
                res.push_back(slot.n_ctx);
            }
        }
        return res;
    }

    // --slot-ctx: the smallest slot cap (n_ctx_slot() when unset)
    int n_ctx_slot_min() const {
        if (params_base.slot_ctx.empty()) {
            return n_ctx_slot();
        }
        int res = n_ctx_slot();
        for (const int32_t n : params_base.slot_ctx) {
            res = std::min(res, n > 0 ? n : slot_ctx_share_budget); // shared: the most a shared slot can get
        }
        return res;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);

    // the loop returns on shutdown: keep the cached conversations for the next run
    if (!impl->sleeping) {
        impl->keep_warm_stop(); // no warm kernel beside the prompt-cache copies
        impl->prompt_cache_flush();
    }
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* slot_n_ctx_min          */ impl->n_ctx_slot_min(),
        /* slot_n_ctx_list         */ impl->slot_ctx_list(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
        /* loop_passes_min         */ impl->loop_passes_min,
        /* loop_passes_default     */ impl->loop_passes_default,
        /* loop_passes_max         */ impl->loop_passes_max,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    std::unique_ptr<server_replica_lease> replica_lease;
    std::function<void()> on_finish_cleanup;
    server_res_generator(
            server_queue & queue_tasks,
            server_response & queue_results,
            int sleep_idle_seconds,
            bool bypass_sleep = false,
            std::unique_ptr<server_replica_lease> lease = nullptr)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS),
              replica_lease(std::move(lease)) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    void release_replica() {
        if (replica_lease) {
            replica_lease->release();
            replica_lease.reset();
        }
        if (on_finish_cleanup) {
            auto fn = std::move(on_finish_cleanup);
            on_finish_cleanup = nullptr;
            fn();
        }
    }
    ~server_res_generator() {
        release_replica();
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_replica_info(int replica_id, int slot_id_offset) {
    impl->replica_id     = replica_id;
    impl->slot_id_offset = slot_id_offset;
}

void server_context::set_slot_state_callback(server_slot_state_callback_t callback) {
    impl->callback_slot_state = std::move(callback);
}

void server_context::set_slot_contexts_callback(server_slot_contexts_callback_t callback) {
    impl->callback_slot_contexts = std::move(callback);
}

void server_context::set_ram_cache_callback(server_ram_cache_callback_t callback) {
    impl->callback_ram_cache = std::move(callback);
}

int server_context::get_replica_id() const {
    return impl->replica_id;
}

int server_context::get_slot_id_offset() const {
    return impl->slot_id_offset;
}

server_queue & server_context::get_queue_tasks() {
    return impl->queue_tasks;
}

server_response & server_context::get_queue_results() {
    return impl->queue_results;
}

const llama_vocab * server_context::get_vocab() const {
    return impl->vocab;
}

mtmd_context * server_context::get_mtmd_context() const {
    return impl->mctx;
}

const mtmd_helper_init_opt & server_context::get_init_opt() const {
    return impl->init_opt;
}

const common_params & server_context::get_params() const {
    return impl->params_base;
}

std::vector<int32_t> server_context::get_slot_contexts() const {
    std::vector<int32_t> out;
    out.reserve(impl->slots.size());
    for (const auto & s : impl->slots) {
        out.push_back(s.n_ctx);
    }
    return out;
}

void server_routes::update_meta_multi(const server_context & primary, const std::vector<int32_t> & all_slot_ctxs) {
    server_context_meta m = primary.get_meta();
    if (!all_slot_ctxs.empty()) {
        int32_t max_c = all_slot_ctxs.front();
        int32_t min_c = all_slot_ctxs.front();
        for (const int32_t c : all_slot_ctxs) {
            max_c = std::max(max_c, c);
            min_c = std::min(min_c, c);
        }
        m.slot_n_ctx     = max_c;
        m.slot_n_ctx_min = min_c;
        if (!m.slot_n_ctx_list.empty()) {
            m.slot_n_ctx_list.assign(all_slot_ctxs.begin(), all_slot_ctxs.end());
        }
    }
    this->meta = std::make_unique<server_context_meta>(std::move(m));
}

bool server_context::has_cap_chat() const {
    return impl->has_cap_chat();
}

bool server_context::has_cap_tts() const {
    return impl->has_cap_tts();
}

server_metrics server_context::get_metrics() const {
    return impl->get_metrics();
}

void server_context::reset_metrics_bucket() {
    impl->reset_metrics_bucket();
}

//
// server_routes
//

//
// --warm-prefill worker
//
// After a chat reply, the start of the next request is already known: the history, the reply as
// the chat template will render it (which can differ from the generated tokens, e.g. a stripped
// <think> block), and the opening of the next user/tool turn. The worker renders that next request
// with a few different placeholder turns, keeps the token prefix they all share, and posts it as a
// background prompt-only task on the slot that served the reply. Rendering and tokenizing run on
// this thread, not on the request path and not on the inference loop.
//
struct server_warm_worker {
    struct job {
        json body;  // the request body in OAI chat form, before template parsing
        json reply; // the assistant message as returned to the client
        int  id_slot;
        int  id_task;
    };

    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<job>         jobs;
    bool                    stopping = false;
    std::thread             th;

    explicit server_warm_worker(std::function<void(const job &)> fn) {
        th = std::thread([this, fn = std::move(fn)]() {
            while (true) {
                job j;
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv.wait(lock, [this] { return stopping || !jobs.empty(); });
                    if (stopping) {
                        return;
                    }
                    j = std::move(jobs.front());
                    jobs.pop_front();
                }
                try {
                    fn(j);
                } catch (const std::exception & e) {
                    SRV_WRN("warm prefill: skipped (%s)\n", e.what());
                }
            }
        });
    }

    ~server_warm_worker() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopping = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }

    void push(job && j) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            // a newer reply makes any queued older one stale
            jobs.clear();
            jobs.push_back(std::move(j));
        }
        cv.notify_one();
    }
};

std::shared_ptr<const json> server_routes::warm_source(const json & body) const {
    if (!warm_worker || ctx_server.mctx != nullptr || !body.contains("messages") || !body.at("messages").is_array()) {
        return nullptr;
    }
    return std::make_shared<const json>(body);
}

void server_routes::warm_build_and_post(const json & body, const json & reply, int id_slot, int id_task) {
    const int64_t t_start = ggml_time_us();

    // the next turn: a tool result after a tool call, otherwise a user message. Two placeholder
    // contents; their shared prefix is what any real next turn of that kind starts with. (Some
    // templates render the reply differently depending on what follows, e.g. Qwen keeps the
    // reasoning of an assistant turn that comes after the last user message, so the kinds are not mixed.)
    std::vector<json> next_turns;
    if (reply.contains("tool_calls") && reply.at("tool_calls").is_array() && !reply.at("tool_calls").empty()) {
        const json & tc = reply.at("tool_calls").at(0);
        for (const char * content : {"A", "B"}) {
            json tool_msg = {{"role", "tool"}, {"content", content}};
            if (tc.contains("id")) {
                tool_msg["tool_call_id"] = tc.at("id");
            }
            if (tc.contains("function") && tc.at("function").contains("name")) {
                tool_msg["name"] = tc.at("function").at("name");
            }
            next_turns.push_back(std::move(tool_msg));
        }
    } else {
        next_turns.push_back(json {{"role", "user"}, {"content", "A"}});
        next_turns.push_back(json {{"role", "user"}, {"content", "B"}});
    }

    json parsed_first;
    common_chat_session session_first; // upstream #30210: the session owns the message delimiters
    llama_tokens prefix;
    bool first = true;
    for (const auto & next : next_turns) {
        json b = body;
        b["messages"].push_back(reply);
        b["messages"].push_back(next);
        b["stream"] = false;
        std::vector<raw_buffer> files;
        json parsed;
        common_chat_session session;
        try {
            parsed = oaicompat_chat_params_parse(ctx_server.vocab, b, meta->chat_params, files, session);
        } catch (const std::exception & e) {
            SRV_WRN("warm prefill: next turn does not render (%s)\n", e.what());
            return;
        }
        if (!files.empty()) {
            return;
        }
        auto inputs = tokenize_input_prompts(ctx_server.vocab, nullptr, parsed.at("prompt"), true, true, ctx_server.init_opt);
        if (inputs.size() != 1) {
            return;
        }
        const llama_tokens toks = inputs[0].get_text_tokens();
        if (first) {
            prefix       = toks;
            parsed_first  = std::move(parsed);
            session_first = std::move(session);
            first         = false;
        } else {
            size_t n = 0;
            while (n < prefix.size() && n < toks.size() && prefix[n] == toks[n]) {
                n++;
            }
            prefix.resize(n);
        }
    }

    // keep one token of margin: the last shared token may merge differently with the real next turn
    if (prefix.size() < 2) {
        return;
    }
    prefix.pop_back();

    int warm_replica_id = -1;
    int local_id_slot   = id_slot;
    if (replica_router != nullptr) {
        if (!replica_router->resolve_global_slot(id_slot, warm_replica_id, local_id_slot)) {
            return;
        }
    }
    server_queue & target_queue = replica_router != nullptr
        ? replica_router->replica(warm_replica_id).get_queue_tasks()
        : queue_tasks;

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id     = target_queue.get_new_id();
    task.index  = 0;
    task.tokens = server_tokens(prefix, false);
    task.params = server_schema::eval_llama_cmpl_schema(ctx_server.vocab, params, meta->logit_bias_eog, parsed_first);

    task.apply_chat_session(session_first);

    task.params.stream        = false;
    task.params.n_cmpl        = 1;
    task.params.res_type      = TASK_RESPONSE_TYPE_NONE;
    task.params.warm          = true;
    task.params.warm_src_task = id_task;
    task.id_slot              = local_id_slot;

    SRV_INF("warm prefill: posting %zu-token prefix for slot %d (render %.1f ms)\n",
            prefix.size(), id_slot, (ggml_time_us() - t_start) / 1e3);

    // nobody waits on this task id, so its results (if any) are dropped by server_response::send()
    target_queue.post(std::move(task));
}

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            std::shared_ptr<const json> warm_src,
            const common_chat_session & chat_session,
            std::shared_ptr<const agent_loop::report> agent_loop_rep) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto completion_id = gen_chatcmplid();
    auto & params = this->params;

    if (!ctx_server.has_cap_chat()) {
        auto res = create_response(true);
        res->set_req(&req);
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;
    std::unique_ptr<server_res_generator> res;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        const int requested_id_slot = json_value(data, "id_slot", -1);
        if (requested_id_slot < -1) {
            throw std::invalid_argument("id_slot must be >= -1");
        }

        std::vector<server_tokens> inputs;
        int local_id_slot = requested_id_slot;

        if (replica_router != nullptr) {
            const task_params pre_params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);
            int replica_id = 0;
            std::unique_ptr<server_replica_lease> lease;
            if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
                lease = replica_router->acquire_for_prompt(
                        {}, requested_id_slot, pre_params.n_cmpl, completion_id, replica_id, local_id_slot);
                res = create_response_for(replica_id, std::move(lease));
                res->on_finish_cleanup = [rr = this->replica_router, completion_id]() {
                    rr->forget_cmpl(completion_id);
                };
                auto & rep_ctx = replica_router->replica(replica_id);
                inputs.push_back(process_mtmd_prompt(rep_ctx.get_mtmd_context(), prompt.get<std::string>(), files, rep_ctx.get_init_opt()));
            } else {
                inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
                const llama_tokens route_tokens = inputs.empty() ? llama_tokens{} : inputs[0].get_text_tokens();
                lease = replica_router->acquire_for_prompt(
                        route_tokens, requested_id_slot, pre_params.n_cmpl, completion_id, replica_id, local_id_slot);
                res = create_response_for(replica_id, std::move(lease));
                res->on_finish_cleanup = [rr = this->replica_router, completion_id]() {
                    rr->forget_cmpl(completion_id);
                };
            }
        } else {
            res = create_response();
            if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
                // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
                inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
            } else {
                // Everything else, including multimodal completions.
                inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
            }
        }
        res->set_req(&req); // will also set spipe if needed
        auto & rd = res->rd;

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = local_id_slot;
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        // --warm-prefill: once the reply is final, warm the next turn in the background
        if (warm_src && warm_worker && type == SERVER_TASK_TYPE_COMPLETION &&
                tasks.size() == 1 && !tasks[0].is_parent()) {
            rd.on_stop = [ww = std::weak_ptr<server_warm_worker>(warm_worker), warm_src](server_task_result & r) {
                auto w = ww.lock();
                if (!w) {
                    return;
                }
                auto * fin = dynamic_cast<server_task_result_cmpl_final *>(&r);
                if (fin == nullptr || !fin->is_updated) {
                    return;
                }
                json reply = fin->oaicompat_msg.to_json_oaicompat();
                w->push({ *warm_src, std::move(reply), fin->id_slot, fin->id });
            };
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        if (!res) {
            res = create_response(true);
            res->set_req(&req);
        }
        res->release_replica();
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    auto & rd = res->rd;
    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // one JSON body from the final results (a single object, or the OAI multi-choice merge, or an array)
        auto build_final_raw = [res_type](std::vector<server_task_result_ptr> & results) -> json {
            json arr = json::array();
            for (auto & r : results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(r.get()) != nullptr);
                arr.push_back(r->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                return arr[0];
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
    
                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;
    
                return arr[0];
            } else {
                // multi-results, non-OAI compat
                return arr;
            }
        };
        // agent failure-loop guard (block): drop only the stuck calls from the finished non-streaming chat body
        auto build_final = [build_final_raw, res_type, agent_loop_rep](std::vector<server_task_result_ptr> & results) -> json {
            json j = build_final_raw(results);
            if (agent_loop_rep && agent_loop_rep->level == agent_loop::LEVEL_BLOCK && res_type == TASK_RESPONSE_TYPE_OAI_CHAT) {
                std::string what;
                const int n = agent_loop::filter_response(j, *agent_loop_rep, &what);
                if (n > 0) {
                    SRV_WRN("agent-loop-guard ENGAGED: blocked %d repeated tool call(s): %s\n", n, what.c_str());
                }
            }
            return j;
        };

        // opt-in keep-alive for non-streaming requests (LLAMA_SERVER_JSON_KEEPALIVE=S, unset or 0 = off): a long
        // prompt read (100K prefill, or a wait for a free slot) sends nothing until the reply is ready, and clients
        // with a read timeout give up. When no reply is ready after S seconds, the 200 headers go out and a space
        // (whitespace before a JSON value is valid JSON) is sent every S seconds until the body follows. An error
        // after that point is sent as the JSON error body with status 200. A reply ready within S seconds is sent
        // exactly as without the flag.
        const int32_t keepalive_s = server_json_keepalive_s();
        if (keepalive_s <= 0) {
            // non-stream, wait for the results
            auto all_results = rd.wait_for_all(req.should_stop);
            res->release_replica();
            if (all_results.is_terminated) {
                return res; // connection is closed
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            }
            res->ok(build_final(all_results.results));
            return res;
        }

        auto collected = std::make_shared<std::vector<server_task_result_ptr>>(rd.id_tasks.size());
        // 1 = all results in, 0 = should_stop, -1 = error (stored in *err)
        auto collect = [collected](server_response_reader & r, const std::function<bool()> & should_stop,
                                   server_task_result_ptr & err) -> int {
            while (r.has_next()) {
                auto one = r.next(should_stop);
                if (one == nullptr) {
                    return 0;
                }
                if (one->is_error()) {
                    err = std::move(one);
                    return -1;
                }
                const size_t idx = one->index;
                GGML_ASSERT(idx < collected->size() && "index out of range");
                GGML_ASSERT((*collected)[idx] == nullptr && "duplicate result received");
                (*collected)[idx] = std::move(one);
            }
            return 1;
        };

        bool first_timeout = false;
        const int64_t t_first = ggml_time_ms();
        server_task_result_ptr first_err;
        const int first_rc = collect(rd, [&req, &rd, &first_timeout, t_first, keepalive_s]() {
            if (req.should_stop()) {
                return true;
            }
            if (!rd.queue_tasks.is_terminated() && ggml_time_ms() - t_first >= (int64_t) keepalive_s * 1000) {
                first_timeout = true;
                return true;
            }
            return false;
        }, first_err);

        if (!first_timeout) {
            res->release_replica();
            if (first_rc == 0) {
                return res; // connection is closed
            }
            if (first_rc < 0) {
                res->error(first_err->to_json());
                return res;
            }
            res->ok(build_final(*collected));
            return res;
        }

        SRV_DBG("%s", "no reply within the JSON keep-alive interval, sending the headers and keep-alive spaces\n");
        res->status       = 200;
        res->content_type = "application/json; charset=utf-8";
        res->data         = " ";
        res->next = [res_this = res.get(), collected, collect, build_final, keepalive_s](std::string & output) -> bool {
            try {
                if (!res_this->conn_alive()) {
                    res_this->release_replica();
                    return false;
                }
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                bool timeout = false;
                const int64_t t_start = ggml_time_ms();
                server_task_result_ptr err;
                const int rc = collect(res_this->rd, [res_this, &timeout, t_start, keepalive_s]() {
                    if (!res_this->conn_alive()) {
                        return true;
                    }
                    if (!res_this->rd.queue_tasks.is_terminated() && ggml_time_ms() - t_start >= (int64_t) keepalive_s * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                }, err);
                if (rc == 0) {
                    if (timeout) {
                        output = " ";
                        return true;
                    }
                    res_this->release_replica();
                    return false; // connection is closed
                }
                res_this->release_replica();
                if (rc < 0) {
                    output = safe_json_to_str({{ "error", err->to_json() }});
                    return false;
                }
                output = safe_json_to_str(build_final(*collected));
                return false;
            } catch (const std::exception & e) {
                res_this->release_replica();
                output = safe_json_to_str({{ "error", format_error_response(e.what(), ERROR_TYPE_SERVER) }});
                return false;
            }
        };
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        //
        // keep-alive while queued: a request that waits for a free slot gets no result, so without a limit its
        // client would see no headers and no pings until the slot starts. after one SSE ping interval without a
        // first result the stream is started with a ping; from then on the streaming loop below sends the pings,
        // and an error that arrives later is sent as an SSE error event, like any error during streaming
        // opt-in (--sse-ping-queued): once the stream has started, a later error is sent with HTTP 200 as an SSE
        // error event instead of an HTTP error status
        bool first_timeout = false;
        const bool ping_queued = params.sse_ping_queued && sse_ping_interval > 0;
        const int64_t t_first_start = ggml_time_ms();
        auto first_result = rd.next([&req, &first_timeout, t_first_start, sse_ping_interval, ping_queued]() {
            if (req.should_stop()) {
                return true;
            }
            if (ping_queued && ggml_time_ms() - t_first_start > (int64_t) sse_ping_interval * 1000) {
                first_timeout = true;
                return true;
            }
            return false;
        });

        if (first_timeout) {
            SRV_DBG("%s", "no first result within the SSE ping interval, starting the stream with a ping\n");
            res->data = ":\n\n";
        } else {
            if (first_result == nullptr) {
                res->release_replica();
                GGML_ASSERT(req.should_stop());
                return res; // connection is closed
            }

            if (first_result->is_error()) {
                res->release_replica();
                res->error(first_result->to_json());
                return res;
            }

            if (!rd.has_next()) {
                res->release_replica();
            }

            GGML_ASSERT(
                dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
                dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
            );

            // next responses are streamed
            // to be sent immediately
            json first_result_json = first_result->to_json();
            if (first_result_json == nullptr) {
                res->data = ""; // simply send HTTP headers and status code
            } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                res->data = format_anthropic_sse(first_result_json);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                res->data = format_oai_resp_sse(first_result_json);
            } else {
                res->data = format_oai_sse(first_result_json);
            }
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    res_this->release_replica();
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    res_this->release_replica();
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    res_this->release_replica();
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    res_this->release_replica();
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    if (!rd.has_next()) {
                        res_this->release_replica();
                    }
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_json.is_null()) {
                        // the begin partial (no return_progress) has no payload; it reaches this loop when the
                        // stream was started early by a queued-request ping
                        output = "";
                    } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                res_this->release_replica();
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

std::unique_ptr<server_res_generator> server_routes::create_response_for(
        int replica_id,
        std::unique_ptr<server_replica_lease> lease,
        bool bypass_sleep) {
    if (replica_router == nullptr) {
        return create_response(bypass_sleep);
    }
    auto & rep = replica_router->replica(replica_id);
    return std::make_unique<server_res_generator>(
            rep.get_queue_tasks(),
            rep.get_queue_results(),
            rep.get_params().sleep_idle_seconds,
            bypass_sleep,
            std::move(lease));
}

std::unique_ptr<server_res_generator> server_routes::create_response_least_loaded(
        int & out_replica_id,
        bool bypass_sleep) {
    if (replica_router == nullptr) {
        out_replica_id = -1;
        return create_response(bypass_sleep);
    }
    auto lease = replica_router->acquire_least_loaded(out_replica_id);
    return create_response_for(out_replica_id, std::move(lease), bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server, server_replica_router * replica_router)
        : params(params),
          ctx_server(*ctx_server.impl),
          replica_router(replica_router),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    if (params.warm_prefill) {
        warm_worker = std::make_shared<server_warm_worker>([this](const server_warm_worker::job & j) {
            warm_build_and_post(j.body, j.reply, j.id_slot, j.id_task);
        });
    }
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping, int total_slots_override = -1, int n_replicas = 0) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    tparams.loop_passes = meta.loop_passes_default;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 total_slots_override > 0 ? total_slots_override : params.n_parallel },
        { "eval_cache",                  {
            { "path",     params.eval_cache_path },
            { "build",    params.eval_cache_build },
            { "n_batch",  params.n_batch },
            { "n_ubatch", params.n_ubatch },
        } },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!meta.slot_n_ctx_list.empty()) {
        props["slot_n_ctx"] = meta.slot_n_ctx_list; // --slot-ctx: each slot's reserved context (n_ctx above is the max)
    }

    if (meta.loop_passes_max > meta.loop_passes_min) {
        props["loop_passes_min"]     = meta.loop_passes_min;
        props["loop_passes_default"] = meta.loop_passes_default;
        props["loop_passes_max"]     = meta.loop_passes_max;
    }

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    if (n_replicas > 0) {
        props["replicas"] = n_replicas;
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "speed" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

// --anthropic-thinking on-request applies only while the operator left thinking at the template default: an explicit
// --reasoning on/off or --chat-template-kwargs '{"enable_thinking":...}' keeps its meaning for /v1/messages too.
static bool anthropic_think_on_request(const common_params & params) {
    return params.anthropic_think_on_request && params.enable_reasoning == -1 &&
           params.default_template_kwargs.find("enable_thinking") == params.default_template_kwargs.end();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (replica_router != nullptr) {
            bool ok = false;
            server_task_result_metrics agg = replica_router->collect_metrics(req.should_stop, ok);
            if (!ok) {
                return res;
            }
            res->headers["Process-Start-Time-Unix"] = std::to_string(agg.metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = agg.to_metrics();
            return res;
        }

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_experts = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_experts) {
            res->error(format_error_response("This server does not expose MoE routing statistics. Start it with `--expert-stats`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        res->ok(expert_stats_to_json(req.get_param("total") == "1"));
        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        if (replica_router != nullptr) {
            int n_idle_slots = 0;
            json slots_data = replica_router->collect_slots(req.should_stop, n_idle_slots);
            if (req.should_stop()) {
                return res;
            }
            if (slots_data.contains("error") && slots_data.is_object()) {
                res->error(slots_data.at("error"));
                return res;
            }
            if (!req.get_param("fail_on_no_slot").empty() && n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
            res->ok(slots_data);
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        int target_replica_id = -1;
        int local_id_slot    = id_slot;
        if (replica_router != nullptr) {
            if (!replica_router->resolve_global_slot(id_slot, target_replica_id, local_id_slot)) {
                res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }

        if (action == "save") {
            return handle_slots_save(req, local_id_slot, target_replica_id);
        }
        if (action == "restore") {
            return handle_slots_restore(req, local_id_slot, target_replica_id);
        }
        if (action == "erase") {
            return handle_slots_erase(req, local_id_slot, target_replica_id);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else if (replica_router != nullptr) {
            res->ok(get_res_props(*meta, params, false, replica_router->total_slots(), replica_router->size()));
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx_min, // --slot-ctx: an infill prompt must fit any slot it may land on
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        auto warm_src = warm_source(body); // copy before parsing, which edits body
        // agent failure-loop guard: off unless --agent-loop-guard or the per-request field turns it on; off touches nothing
        std::shared_ptr<const agent_loop::report> loop_rep;
        bool loop_warned = false;
        std::string loop_reason;
        {
            agent_loop::config lcfg;
            lcfg.mode     = params.agent_loop_mode;
            lcfg.warn_at  = params.agent_loop_warn;
            lcfg.block_at = params.agent_loop_block;
            if (body.is_object() && body.contains("agent_loop_guard")) {
                lcfg.mode = agent_loop::parse_mode(body.at("agent_loop_guard"), lcfg.mode);
                body.erase("agent_loop_guard");
            }
            if (lcfg.mode != agent_loop::MODE_OFF && body.is_object() && body.contains("messages")) {
                const bool want_stream = body.contains("stream") && body.at("stream").is_boolean() && body.at("stream").get<bool>();
                auto rep = agent_loop::analyze(body.at("messages"), lcfg);
                if (rep.level != agent_loop::LEVEL_NONE) {
                    // streaming cannot retract tool-call deltas already sent: no block there, the warning only
                    if (want_stream && rep.level == agent_loop::LEVEL_BLOCK) {
                        rep.level = agent_loop::LEVEL_WARN;
                        rep.blocked.clear();
                    }
                    loop_warned = agent_loop::apply_warning(body["messages"], rep.note);
                    loop_reason = rep.reason;
                    if (rep.level == agent_loop::LEVEL_BLOCK || loop_warned) {
                        loop_rep = std::make_shared<const agent_loop::report>(std::move(rep));
                    }
                }
            }
        }
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        if (loop_warned) {
            SRV_WRN("agent-loop-guard ENGAGED: notice added to messages (%s)\n", loop_reason.c_str());
        }
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            warm_src,
            session,
            loop_rep);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            auto res = create_response();
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            auto res = create_response();
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int target_replica = -1;
        if (replica_router != nullptr) {
            target_replica = replica_router->lookup_cmpl_replica(cmpl_id);
            if (target_replica < 0) {
                auto res = create_response(true);
                res->ok({
                    {"success", false},
                    {"message", "no active completion for this id"},
                });
                return res;
            }
        }
        auto res = target_replica >= 0 ? create_response_for(target_replica) : create_response();
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        auto warm_src = warm_source(body); // copy before parsing, which edits body
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            warm_src,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            nullptr,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr) {
            if (replica_router != nullptr) {
                int rep_id = 0;
                auto lease = replica_router->acquire_least_loaded(rep_id);
                auto & rep_pub = replica_router->replica(rep_id);
                auto & rep_ctx = *rep_pub.impl;
                server_realtime_conversation({rep_ctx.queue_tasks, rep_ctx.queue_results, *meta, rep_pub.get_params(), rep_ctx.mctx, rep_ctx.mtmd_cap, rep_ctx.vocab}, conn);
            } else {
                server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            }
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        int rt_rep_id = -1;
        auto res = create_response_least_loaded(rt_rep_id);
        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(rd.queue_tasks, rd.queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body), anthropic_think_on_request(params));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        auto warm_src = warm_source(body); // copy before parsing, which edits body
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            warm_src,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        int rep_id = -1;
        auto res = create_response_least_loaded(rep_id);
        auto & target_ctx = rep_id >= 0 ? *replica_router->replica(rep_id).impl : ctx_server;
        const auto & decision = target_ctx.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, target_ctx.mctx, target_ctx.init_opt, task);
                tasks.push_back(std::move(task));
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, target_ctx.mctx, target_ctx.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                const int np_dec = rep_id >= 0 ? replica_router->replica(rep_id).get_params().n_parallel : params.n_parallel;
                tasks = server_decision_group_tasks(std::move(tasks), np_dec);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);
        res->release_replica();

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (decision.is_joint()) {
                // one result with the scores of all the questions, in order
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[0].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                i_score += question.options.size();
                n_tokens = result->n_tokens;
            }
            for (size_t variant = 0; !decision.is_joint() && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const auto lora_req = parse_lora_request(body);
        if (replica_router != nullptr) {
            json err_json;
            json ok_json = replica_router->set_lora_all(lora_req, req.should_stop, err_json);
            if (req.should_stop()) {
                return res;
            }
            if (!err_json.is_null()) {
                res->error(err_json);
                return res;
            }
            res->ok(ok_json);
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = lora_req;
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot, int replica_id) {
    auto res = replica_id >= 0 ? create_response_for(replica_id) : create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot, int replica_id) {
    auto res = replica_id >= 0 ? create_response_for(replica_id) : create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot, int replica_id) {
    auto res = replica_id >= 0 ? create_response_for(replica_id) : create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    int rep_id = -1;
    auto res = create_response_least_loaded(rep_id);
    auto & target_ctx = rep_id >= 0 ? *replica_router->replica(rep_id).impl : ctx_server;
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(target_ctx.vocab, target_ctx.mctx, meta->chat_params, p.at("content"), true, true, target_ctx.init_opt);
        }
        return tokenize_input_subprompt(target_ctx.vocab, target_ctx.mctx, p, true, true, target_ctx.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);
    res->release_replica();

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    int rep_id = -1;
    auto res = create_response_least_loaded(rep_id);
    auto & target_ctx = rep_id >= 0 ? *replica_router->replica(rep_id).impl : ctx_server;
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(target_ctx.model_tgt, target_ctx.vocab, target_ctx.mctx, query_str, documents[i], query_files, document_files[i], target_ctx.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);
    res->release_replica();

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    int rep_id = -1;
    auto res = create_response_least_loaded(rep_id);
    auto & target_ctx = rep_id >= 0 ? *replica_router->replica(rep_id).impl : ctx_server;
    res->set_req(&req); // will also set spipe if needed

    if (!target_ctx.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(target_ctx.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    const std::string tts_prompt = common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(target_ctx.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(target_ctx.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(target_ctx.mctx, speaker_ref_data, speaker_ref_len, false, target_ctx.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(target_ctx.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(target_ctx.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE mono samples; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate);
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body, anthropic_think_on_request(params));
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
