#pragma once

// Opt-in routed-expert traffic log (LLAMA_MOE_ROUTE_LOG=<path>; unset, empty, "0" or "off" = off). When off nothing is added
// to the graph. Per layer and expert it accumulates hits (routes), the sum of the routing weights and the sum of their
// squares, where the weights are the final per-route weights of build_moe_ffn (after normalisation and scale) and the ids are
// the ORIGINAL expert ids (before any hot/cold bucket remap). Used to rank experts for the B2 hot/cold split.
//
// Scope: the PRIMARY router call of LLM_ARCH_DEEPSEEK41 only (llama_moe_routelog_hook below). Inner hot/cold bucket / bank
// calls (moe_defer_reduce), weight overrides and other architectures (GroveMoE's two router calls, hash-routed DeepSeek V4,
// the DSpark drafter) are not logged. One model per process: a layer seen with a different expert count aborts.
// Warmup: common_init_from_params wraps its warmup decodes in llama_moe_routelog_suppress(ctx, true/false): a counter owned by
// THAT context and reached by the custom op through its userdata, so another context's real traffic is never dropped.
// Nothing is ever cleared. Run with --no-warmup anyway.
// Model identity: every llama_model gets a unique id (llama_moe_routelog_next_uid); the logger binds to the id of the first
// unsuppressed routed batch and REFUSES batches from any other model (counted in "rejected", never added to the statistics);
// the final line is then FAILED. A failed or aborted graph execution of an unsuppressed decode also makes the final line FAILED
// (the callback commits per node, so the counts of a failed decode cannot be trusted).
//
// The temp file keeps mkstemp's private mode (0600) and is renamed over the destination.
// Files: <path> is written ONLY by a clean finish ("status":"complete"); periodic snapshots go to <path>.partial ("partial"); a
// session that failed (aborted/failed decode, second model) writes <path>.failed ("failed") and never replaces <path>.
// File (JSON, written on exit and every LLAMA_MOE_ROUTE_LOG_EVERY calls, default 4000; tmp file name carries the pid, the
// replace is std::filesystem::rename, which replaces an existing file on POSIX and Windows):
//   {"version":1,"layers":{"<il>":{"n_expert":E,"tokens":T,"hits":[E],"wsum":[E],"w2sum":[E]}, ...}}
// On exit one line is printed:  [moe-routelog] ENGAGED layers=L tokens/layer min=a max=b hits=H -> path

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cmath>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <filesystem>
#ifdef _WIN32
#  include <fcntl.h>
#  include <io.h>
#  include <process.h>
#  include <share.h>
#  include <sys/stat.h>
#else
#  include <unistd.h>
#endif

// Process-wide opt-in: LLAMA_MOE_ROUTE_LOG is honoured ONLY when the process called llama_moe_routelog_allow() (the dedicated
// llama-perplexity main() does, before any model load). Everywhere else a set variable is a hard refusal (model load returns
// null with an error), so no other tool (cli, server, bench, ...) can ever publish a calibration log. The allowlist state lives
// in exactly ONE place: llama_moe_routelog_allow()/llama_moe_routelog_allowed(), defined in libllama (llama-context.cpp).
static inline bool llama_moe_routelog_env_requested() {
    const char * p = getenv("LLAMA_MOE_ROUTE_LOG");
    return p && *p && strcmp(p, "0") != 0 && strcmp(p, "off") != 0;
}
// true (and msg filled) when the environment asks for the log but this process did not opt in
static inline bool llama_moe_routelog_refusal(std::string & msg, bool allowed = llama_moe_routelog_allowed()) {
    if (allowed || !llama_moe_routelog_env_requested()) return false;
    msg = std::string("LLAMA_MOE_ROUTE_LOG is set (") + getenv("LLAMA_MOE_ROUTE_LOG") + ") but this program is not allowed to write a routed-expert calibration log "
          "(only llama-perplexity is); refusing to load the model so nothing is published. Unset LLAMA_MOE_ROUTE_LOG.";
    return true;
}

static inline uint64_t llama_moe_routelog_next_uid() {
    static std::atomic<uint64_t> n{0};
    return ++n;
}

// llama.cpp-side state of ONE context: the suppression counter (warmup decodes of THIS context) and the stable per-(layer,
// expert count) node records that the custom op receives as userdata. Owned by llama_context (outlives its graphs).
struct llama_moe_routelog;
struct llama_moe_routelog_ctx {
    // evaluation callback the context was asked to run (user cb_eval / b1 cache cb) while the log wraps it: a false answer
    // after a node cancels the rest of the split without an error status, so it must void the session
    ggml_backend_sched_eval_callback inner_cb = nullptr;
    void *                           inner_ud = nullptr;
    llama_moe_routelog *             lg       = nullptr;   // null = the process-wide logger (tests inject their own)
    struct node { llama_moe_routelog_ctx * owner; int il; int64_t n_expert; };
    std::atomic<int> suppressed{0};
    uint64_t         model_uid = 0;     // identity of the model this context runs (llama_model::routelog_uid)
    std::mutex       mtx;
    std::map<std::pair<int, int64_t>, std::unique_ptr<node>> nodes;
    node * get(int il, int64_t n_expert) {
        std::lock_guard<std::mutex> lk(mtx);
        auto & p = nodes[{ il, n_expert }];
        if (!p) p.reset(new node{ this, il, n_expert });
        return p.get();
    }
    void suppress(bool on) { if (on) suppressed++; else if (suppressed > 0) suppressed--; }
};

struct llama_moe_routelog {
    struct layer {
        int64_t               n_expert = 0;
        uint64_t              tokens   = 0;
        std::vector<uint64_t> hits;
        std::vector<double>   wsum;
        std::vector<double>   w2sum;
        uint64_t              nonfinite = 0;   // routes with a non-finite weight: skipped, not counted as hits
        uint64_t              badid     = 0;   // routes with an id >= n_expert (a router never produces one): skipped, fails the session
    };

    std::mutex            mtx;
    std::map<int, layer>  layers;
    std::string           path;
    uint64_t              calls = 0;
    uint64_t              every = 4000;
    bool                  announced = false;
    uint64_t              bound_uid = 0;     // model identity of the first accepted batch (0 = not bound yet)
    uint64_t              rejected  = 0;     // batches refused because they came from another model
    int                   outstanding_at_failure = -1;
    uint64_t              failures  = 0;     // failed / aborted graph executions of unsuppressed decodes
    std::atomic<int>      outstanding{0};    // unsuppressed eligible decodes entered and not yet returned (a forced exit leaves this > 0)

    // The process-wide logger is allocated once and NEVER destroyed (a worker may still touch it while another thread runs
    // exit()); an atexit finalizer publishes (or refuses to) without destroying anything.
    static llama_moe_routelog & get() {
        static llama_moe_routelog * inst = [] {
            llama_moe_routelog * r = new llama_moe_routelog();
            r->init_from_env();
            atexit([] { llama_moe_routelog::get().finish(); });
            return r;
        }();
        return *inst;
    }
    // number of logger locks held by THIS thread (an exit() from inside accumulation must not re-lock the same mutex)
    static int & tl_locked() { static thread_local int n = 0; return n; }
    struct scoped_lock {
        std::unique_lock<std::mutex> lk;
        explicit scoped_lock(std::mutex & m) : lk(m) { tl_locked()++; }
        ~scoped_lock() { tl_locked()--; }
    };
    llama_moe_routelog() = default;
    llama_moe_routelog(llama_moe_routelog && o) noexcept : layers(std::move(o.layers)), path(std::move(o.path)), calls(o.calls), every(o.every), bound_uid(o.bound_uid), rejected(o.rejected), failures(o.failures) {}
    ~llama_moe_routelog() { finish(); }

    // on only when configured AND the process opted in (the single library-side flag)
    bool enabled() const { return !path.empty() && llama_moe_routelog_allowed(); }

    void init_from_env() {
        const char * p = getenv("LLAMA_MOE_ROUTE_LOG");
        path = (p && *p && strcmp(p, "0") != 0 && strcmp(p, "off") != 0) ? p : "";
        const char * e = getenv("LLAMA_MOE_ROUTE_LOG_EVERY");
        if (e && atoll(e) > 0) every = (uint64_t) atoll(e);
    }

    // test helper only (the product never clears counters)
    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        layers.clear();
        calls = 0;
        bound_uid = rejected = failures = 0;
    }

    // a graph execution of an unsuppressed decode failed or was aborted: this session can no longer report success
    // model_uid != 0 and already bound to ANOTHER model: that model cannot contribute routes, its failures are not ours
    void note_failure(uint64_t model_uid = 0) {
        std::lock_guard<std::mutex> lk(mtx);
        if (path.empty()) return;
        if (model_uid != 0 && bound_uid != 0 && bound_uid != model_uid) return;
        outstanding_at_failure = outstanding.load();   // test observable: a failure must be committed while its decode is still outstanding
        failures++;
    }

    // sel: i32 ids [n_used, n_tok] with strides (bytes); w: f32 weights [1, n_used, n_tok]. ids < 0 or >= n_expert skipped.
    void add(uint64_t model_uid, int il, int64_t n_expert, int64_t n_used, int64_t n_tok,
             const char * sel, size_t sel_nb0, size_t sel_nb1, const char * w, size_t w_nb1, size_t w_nb2) {
        scoped_lock lk(mtx);
        if (bound_uid == 0) {
            bound_uid = model_uid;
        } else if (bound_uid != model_uid) {
            if (rejected++ == 0) {
                fprintf(stderr, "[moe-routelog] REFUSED: batch from model #%llu but the log is bound to model #%llu: one model per log\n",
                        (unsigned long long) model_uid, (unsigned long long) bound_uid);
            }
            return;   // never contaminate the statistics of the bound model
        }
        layer & L = layers[il];
        if (L.n_expert == 0) {
            L.n_expert = n_expert;
            L.hits.assign((size_t) n_expert, 0);
            L.wsum.assign((size_t) n_expert, 0.0);
            L.w2sum.assign((size_t) n_expert, 0.0);
        } else if (L.n_expert != n_expert) {
            fprintf(stderr, "[moe-routelog] FATAL: layer %d seen with %lld experts, then %lld: one model per process\n",
                    il, (long long) L.n_expert, (long long) n_expert);
            abort();
        }
        if (!announced) {
            announced = true;
            fprintf(stderr, "[moe-routelog] first routed batch seen (layer %d, %lld tokens), logging to %s\n", il, (long long) n_tok, path.c_str());
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                int32_t id; float wv;
                memcpy(&id, sel + k * sel_nb0 + t * sel_nb1, 4);
                memcpy(&wv, w + k * w_nb1 + t * w_nb2, 4);
                if (id < 0) continue;                       // masked route (intentional)
                if (id >= n_expert) { L.badid++; continue; }
                if (!std::isfinite(wv)) { L.nonfinite++; continue; }
                L.hits[(size_t) id] += 1;
                L.wsum[(size_t) id] += wv;
                L.w2sum[(size_t) id] += (double) wv * wv;
            }
        }
        L.tokens += (uint64_t) n_tok;
        if (++calls % every == 0) dump_locked(path + ".partial", "partial");   // periodic snapshots never touch the destination
    }

    // test helper: write a snapshot to the destination path itself
    bool dump() {
        std::lock_guard<std::mutex> lk(mtx);
        return dump_locked(path, "snapshot");
    }

    // final dump; ENGAGED only after a successful write + replace of a clean session, else a distinct FAILED line (once).
    // Returns the diagnostic line (also printed to stderr); empty when there was nothing to report.
    std::string finish() {
        // try_lock: finish() also runs from the static destructor of a forced exit() that may interrupt an accumulation holding mtx
        std::unique_lock<std::mutex> lk;
        if (tl_locked() == 0) lk = std::unique_lock<std::mutex>(mtx, std::try_to_lock);   // never re-lock on the owning thread
        if (!lk.owns_lock()) {
            if (path.empty()) return "";
            fprintf(stderr, "[moe-routelog] FAILED: interrupted while accumulating, nothing published -> %s\n", path.c_str());
            return "[moe-routelog] FAILED: interrupted";
        }
        if (path.empty() || (layers.empty() && rejected == 0 && failures == 0 && outstanding.load() == 0)) return "";
        // a clean session publishes the destination ("complete"); a failed one writes <path>.failed and leaves the destination alone
        uint64_t tmin = ~0ull, tmax = 0, h = 0, nf = 0, bad = 0;
        const int inflight = outstanding.load();
        for (const auto & kv : layers) {
            tmin = std::min(tmin, kv.second.tokens); tmax = std::max(tmax, kv.second.tokens); nf += kv.second.nonfinite; bad += kv.second.badid;
            for (auto x : kv.second.hits) h += x;
        }
        // totals FIRST: only a session with valid routes, no non-finite weight, no failure and no second model may publish
        const bool clean = failures == 0 && rejected == 0 && nf == 0 && bad == 0 && inflight == 0 && h > 0;
        const bool ok = layers.empty() ? true : (clean ? dump_locked(path, "complete") : dump_locked(path + ".failed", "failed"));
        char b[512];
        if (inflight > 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: %d decode(s) still in flight (interrupted / forced exit), statistics incomplete (layers=%zu hits=%llu) -> %s",
                     inflight, layers.size(), (unsigned long long) h, path.c_str());
        } else if (bad > 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: %llu route(s) with an expert id >= n_expert dropped, statistics incomplete (layers=%zu hits=%llu) -> %s",
                     (unsigned long long) bad, layers.size(), (unsigned long long) h, path.c_str());
        } else if (failures > 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: %llu graph execution(s) failed or aborted, counts untrusted (layers=%zu hits=%llu) -> %s",
                     (unsigned long long) failures, layers.size(), (unsigned long long) h, path.c_str());
        } else if (rejected > 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: %llu batch(es) from a second model refused (layers=%zu hits=%llu) -> %s",
                     (unsigned long long) rejected, layers.size(), (unsigned long long) h, path.c_str());
        } else if (nf > 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: %llu route(s) with a non-finite weight were dropped, statistics incomplete (layers=%zu hits=%llu) -> %s",
                     (unsigned long long) nf, layers.size(), (unsigned long long) h, path.c_str());
        } else if (ok && h == 0) {
            snprintf(b, sizeof b, "[moe-routelog] FAILED: no valid routes recorded (layers=%zu nonfinite=%llu) -> %s", layers.size(), (unsigned long long) nf, path.c_str());
        } else if (ok) {
            snprintf(b, sizeof b, "[moe-routelog] ENGAGED layers=%zu tokens/layer min=%llu max=%llu hits=%llu nonfinite=%llu -> %s", layers.size(),
                     (unsigned long long) tmin, (unsigned long long) tmax, (unsigned long long) h, (unsigned long long) nf, path.c_str());
        } else {
            snprintf(b, sizeof b, "[moe-routelog] FAILED to write %s (layers=%zu hits=%llu)", path.c_str(), layers.size(), (unsigned long long) h);
        }
        fprintf(stderr, "%s\n", b);
        layers.clear();   // a second finish() (static destructor after an explicit one) prints nothing
        rejected = failures = 0;
        return b;
    }

    // locale-independent number text
    template <class T> static std::string num(T v, int prec = 9) {
        std::ostringstream o; o.imbue(std::locale::classic()); o.precision(prec); o << v; return o.str();
    }

    // exclusive unique temp file in the destination directory; returns an open FILE* (or null) and its name
    static FILE * open_tmp(const std::string & dest, std::string & tmp) {
        const size_t sl = dest.find_last_of("/\\");
        const std::string dir = sl == std::string::npos ? "." : dest.substr(0, sl);
#ifdef _WIN32
        for (int i = 0; i < 100; ++i) {
            tmp = dir + "\\.routelog." + std::to_string(_getpid()) + "." + std::to_string(i) + ".tmp";
            int fd = -1;
            if (_sopen_s(&fd, tmp.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _SH_DENYRW, _S_IREAD | _S_IWRITE) != 0) continue;   // exclusive create
            FILE * f = _fdopen(fd, "wb");
            if (!f) { _close(fd); remove(tmp.c_str()); }
            return f;
        }
        return nullptr;
#else
        tmp = dir + "/.routelog.XXXXXX";
        std::vector<char> b(tmp.begin(), tmp.end()); b.push_back(0);
        const int fd = mkstemp(b.data());          // O_CREAT|O_EXCL, mode 0600
        if (fd < 0) return nullptr;
        tmp = b.data();
        FILE * f = fdopen(fd, "w");
        if (!f) { close(fd); unlink(tmp.c_str()); }
        return f;
#endif
    }

    bool dump_locked(const std::string & dest, const char * status) const {
        if (path.empty() || layers.empty()) return true;
        std::string tmp;
        FILE * f = open_tmp(dest, tmp);
        if (!f) { fprintf(stderr, "[moe-routelog] cannot create a temp file next to %s\n", dest.c_str()); return false; }
        std::string out = std::string("{\"version\":1,\"status\":\"") + status + "\",\"layers\":{";
        bool first = true;
        for (const auto & kv : layers) {
            const layer & L = kv.second;
            out += (first ? "" : ",") + std::string("\"") + std::to_string(kv.first) + "\":{\"n_expert\":" + std::to_string(L.n_expert) +
                   ",\"tokens\":" + std::to_string(L.tokens) + ",\"nonfinite\":" + std::to_string(L.nonfinite) + ",\"badid\":" + std::to_string(L.badid) + ",\"hits\":[";
            for (size_t e = 0; e < L.hits.size(); ++e) out += (e ? "," : "") + std::to_string(L.hits[e]);
            out += "],\"wsum\":[";
            for (size_t e = 0; e < L.wsum.size(); ++e) out += (e ? "," : "") + num(L.wsum[e]);
            out += "],\"w2sum\":[";
            for (size_t e = 0; e < L.w2sum.size(); ++e) out += (e ? "," : "") + num(L.w2sum[e]);
            out += "]}";
            first = false;
        }
        out += "}}\n";
        bool ok = fwrite(out.data(), 1, out.size(), f) == out.size();
        ok &= fflush(f) == 0;
        ok &= fclose(f) == 0;
        if (ok) {
            std::error_code ec;
            std::filesystem::rename(tmp, dest, ec);   // replaces an existing destination on POSIX and Windows
            ok = !ec;
        }
        if (!ok) {
            fprintf(stderr, "[moe-routelog] writing %s failed\n", dest.c_str());
            remove(tmp.c_str());
        }
        return ok;
    }
};

static inline void llama_moe_routelog_op(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int /*nth*/, void * ud) {
    if (ith != 0) return;
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(dst) && a->ne[0] == 1);
    const llama_moe_routelog_ctx::node * nd = (const llama_moe_routelog_ctx::node *) ud;
    const int64_t n_used = a->ne[1], n_tok = a->ne[2];
    GGML_ASSERT(b->ne[0] == n_used && b->ne[1] == n_tok);
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t k = 0; k < n_used; ++k)
            memcpy((char *) dst->data + k * dst->nb[1] + t * dst->nb[2], (const char *) a->data + k * a->nb[1] + t * a->nb[2], 4);
    if (nd->owner->suppressed.load() > 0) return;   // this context is warming up
    llama_moe_routelog::get().add(nd->owner->model_uid, nd->il, nd->n_expert, n_used, n_tok, (const char *) b->data, b->nb[0], b->nb[1],
                                  (const char *) a->data, a->nb[1], a->nb[2]);
}

// Eligibility of a build_moe_ffn call: the primary DeepSeek 4.1 router call (not an inner bucket/bank call, no weight override).
static inline bool llama_moe_routelog_primary_call(bool is_deepseek41, bool ids_not_supplied, bool defer_reduce, bool no_weights_override) {
    return is_deepseek41 && ids_not_supplied && !defer_reduce && no_weights_override;
}

// The ONE production hook (called from build_moe_ffn). Returns `weights` unchanged when logging is off or the call is not
// eligible; otherwise a pass-through custom node named "moe_routelog-<il>". (graph_reserve builds but never executes the node.)
static inline ggml_tensor * llama_moe_routelog_hook(ggml_context * ctx0, ggml_tensor * weights, ggml_tensor * selected_experts,
        int il, int64_t n_expert, bool eligible, llama_moe_routelog_ctx * rc, const llama_moe_routelog & lg = llama_moe_routelog::get()) {
    if (!lg.enabled() || !eligible || rc == nullptr || il < 0 || weights->type != GGML_TYPE_F32 || weights->ne[0] != 1) {
        return weights;
    }
    ggml_tensor * out = ggml_map_custom2(ctx0, weights, selected_experts, llama_moe_routelog_op, 1, rc->get(il, n_expert));
    ggml_format_name(out, "moe_routelog-%d", il);
    return out;
}

// Called by llama_context when a graph execution fails or aborts: only an unsuppressed decode of a logging run invalidates it.
static inline void llama_moe_routelog_graph_failed(llama_moe_routelog_ctx & rc, llama_moe_routelog & lg = llama_moe_routelog::get()) {
    if (lg.enabled() && rc.suppressed.load() == 0) lg.note_failure(rc.model_uid);
}

// Evaluation-callback wrapper (installed by llama_context only when logging is on and a callback is set; ud = the context's
// llama_moe_routelog_ctx): forwards to the real callback; a false answer to an observation cancels the rest of the split
// with GGML_STATUS_SUCCESS, so the decode looks successful although routes of later layers never ran -> void the session.
static inline bool llama_moe_routelog_eval_trampoline(struct ggml_tensor * t, bool ask, void * ud) {
    llama_moe_routelog_ctx * rc = (llama_moe_routelog_ctx *) ud;
    if (!rc->inner_cb) return ask ? false : true;
    const bool r = rc->inner_cb(t, ask, rc->inner_ud);
    if (!ask && !r) llama_moe_routelog_graph_failed(*rc, rc->lg ? *rc->lg : llama_moe_routelog::get());
    return r;
}

// Outer decode boundary (llama_context::decode): ret == 0 is the only success. Any other result (2 = aborted, also between
// ubatches; -2 alloc failure; -3 input/compute failure; 1 = no KV slot, conservative) means this decode may have committed
// part of its routes, so the session can no longer report success. Warmup (suppressed) decodes are ignored.
// `eligible_model` = the context's model is one the log can record (DeepSeek 4.1): an unrelated model sharing the process cannot
// void the calibration of the eligible one.
static inline bool llama_moe_routelog_decode_result(llama_moe_routelog_ctx & rc, int ret, bool eligible_model, llama_moe_routelog & lg = llama_moe_routelog::get()) {
    if (ret == 0 || !eligible_model) return false;
    if (!lg.enabled() || rc.suppressed.load() != 0) return false;
    lg.note_failure(rc.model_uid);
    return true;
}

// RAII scope of one llama_context::decode() call: counts the decode as outstanding from entry until done(ret) (or the destructor
// on an exception). A forced exit() from inside the decode never reaches done(), so the logger's final report sees outstanding > 0
// and refuses to publish the partial calibration.
struct llama_moe_routelog_decode_scope {
    llama_moe_routelog_ctx & rc; bool eligible; llama_moe_routelog & lg; bool active = false;
    llama_moe_routelog_decode_scope(llama_moe_routelog_ctx & rc_, bool eligible_, llama_moe_routelog & lg_ = llama_moe_routelog::get())
        : rc(rc_), eligible(eligible_), lg(lg_) {
        if (eligible && lg.enabled() && rc.suppressed.load() == 0) { lg.outstanding++; active = true; }
    }
    void done(int ret) {
        // failure is committed BEFORE the decode stops being outstanding: a concurrent exit()-time finish() sees either
        // "still outstanding" or "failure recorded", never "returned and clean"
        llama_moe_routelog_decode_result(rc, ret, eligible, lg);
        if (active) { lg.outstanding--; active = false; }
    }
    ~llama_moe_routelog_decode_scope() { if (active) { lg.note_failure(rc.model_uid); lg.outstanding--; } }
};
