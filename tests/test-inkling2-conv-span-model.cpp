// LLAMA_INKLING2_CONV_SPAN on the real code: llama_memory_recurrent (find_slot, seq_rm rollback, seq_cp, the CSPN state
// section) and the real Inkling 2 graph (build_rs_conv_span / build_conv_state_span_store) on the generated dummy model
// (generate-models fixture: inkling2-moe.gguf). Every script runs twice, flag off and flag on, on the same model; the logits of
// every output row must be bit-identical (the span layout only moves where the same conv-state values are kept).
//   A  one sequence: prefill, then verify-like ubatches of width 1..9, each followed by a rollback of 0..w-1 (seq_rm)
//   B  four sequences: prefill seq 0, seq_cp to 1..3 (shared tail cell, copy on the next decode), equal-width rounds (one
//      ubatch with n_seqs 4) and unequal-width rounds, per-sequence rollbacks
//   C  state round trip: save seq 0 mid-script (after a rollback), restore into a fresh context, continue the script;
//      the continuation must equal the uninterrupted run (per flag) and flag off must equal flag on. Flag on also rolls
//      back right after the restore (the CSPN section keeps rs_off / rs_valid) and must match the uninterrupted run doing
//      the same rollback; flag off refuses that rollback (no snapshots after a restore), which is reported, not compared.
// The flag-on contexts must log "rollback layout = conv_span", the flag-off contexts must not.
// usage: test-inkling2-conv-span-model -m <generated inkling2-moe.gguf> [-ngl 0]   (F16 KV, no -fit: set here)
// -ngl 99 on a CUDA build runs the same scripts through the CUDA conv kernels: the flag stays set for the whole life of each
// flag-on context (the CUDA side reads it at run time), and the run ends with a "SPANLOG fused N refused M" line (the CUDA
// [CONVSPAN] conv ring diagnostics seen; CPU: 0 0). LLAMA_TEST_CONVSPAN_TOL=<x> accepts a max |logit diff| <= x instead of
// bit-identical rows (default 0 = bit-identical); each compare prints whether it was bit-identical either way.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_log;
static int         g_span_fused   = 0;
static int         g_span_refused = 0;
static float       g_tol          = 0.0f;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (text != nullptr) {
        g_log += text;
        g_span_fused   += std::strstr(text, "[CONVSPAN] conv ring fused span store") != nullptr;
        g_span_refused += std::strstr(text, "[CONVSPAN] conv ring refused") != nullptr;
        if (std::strstr(text, "[CONVSPAN] conv ring") != nullptr) {
            fputs(text, stderr);
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int g_n_vocab = 0;

static void set_env(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

static void unset_env(const char * key) {
#ifdef _WIN32
    _putenv_s(key, "");
#else
    unsetenv(key);
#endif
}

struct script_out {
    std::vector<std::vector<float>> logits; // every output row, in order
    std::vector<int>                accepted; // seq_rm results, in order
    bool                            ok = true;
};

static llama_context * make_ctx(const common_params & params, llama_model * model, uint32_t n_seq_max, bool span) {
    if (span) {
        set_env("LLAMA_INKLING2_CONV_SPAN", "1");
    } else {
        unset_env("LLAMA_INKLING2_CONV_SPAN");
    }
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = n_seq_max;
    cparams.n_rs_seq  = 8;
    cparams.n_ctx     = std::max<uint32_t>(cparams.n_ctx, 1024u);
    cparams.n_batch   = std::max<uint32_t>(cparams.n_batch,  64u);
    cparams.n_ubatch  = std::max<uint32_t>(cparams.n_ubatch, 64u);
    cparams.type_k    = GGML_TYPE_F16; // the dummy model's 32-channel heads do not take the SJ-KVaRN cache
    cparams.type_v    = GGML_TYPE_F16;
    g_log.clear();
    // the flag stays as set here until the next make_ctx: the CUDA conv paths read it at run time (contexts never overlap)
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        return nullptr;
    }
    const bool seen = g_log.find("rollback layout = conv_span") != std::string::npos;
    if (seen != span) {
        fprintf(stderr, "conv-span-model : FAIL layout line %s with the flag %s\n", seen ? "present" : "missing", span ? "on" : "off");
        llama_free(ctx);
        return nullptr;
    }
    return ctx;
}

static llama_token tok_at(llama_pos pos, int s) {
    return (llama_token) ((7*(int64_t) pos + 3 + 11*s) % g_n_vocab);
}

// one batch: for each listed seq, `w[s]` tokens from its next position; every row is an output
static bool decode_rows(llama_context * ctx, const std::vector<int> & seqs, const std::vector<uint32_t> & w,
        std::vector<llama_pos> & next, script_out & out) {
    uint32_t n = 0;
    for (size_t k = 0; k < seqs.size(); ++k) {
        n += w[k];
    }
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (size_t k = 0; k < seqs.size(); ++k) {
        const int s = seqs[k];
        for (uint32_t j = 0; j < w[k]; ++j) {
            const llama_pos p = next[s] + (llama_pos) j;
            common_batch_add(batch, tok_at(p, s), p, { s }, true);
        }
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    if (!ok) {
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
        if (lg == nullptr) {
            return false;
        }
        out.logits.emplace_back(lg, lg + g_n_vocab);
    }
    for (size_t k = 0; k < seqs.size(); ++k) {
        next[seqs[k]] += (llama_pos) w[k];
    }
    return true;
}

static void rollback(llama_context * ctx, int s, uint32_t r, std::vector<llama_pos> & next, script_out & out) {
    if (r == 0) {
        return;
    }
    const bool ok = llama_memory_seq_rm(llama_get_memory(ctx), s, next[s] - (llama_pos) r, -1);
    out.accepted.push_back(ok ? 1 : 0);
    if (ok) {
        next[s] -= (llama_pos) r;
    } else {
        out.ok = false; // every rollback in the scripts is within the last ubatch and <= n_rs_seq
    }
}

// script A rounds [i0, i1) on seq 0
static bool rounds_a(llama_context * ctx, int i0, int i1, std::vector<llama_pos> & next, script_out & out) {
    for (int i = i0; i < i1; ++i) {
        const uint32_t w = 1 + (uint32_t) ((i*5) % 9);
        if (!decode_rows(ctx, { 0 }, { w }, next, out)) {
            return false;
        }
        rollback(ctx, 0, (uint32_t) ((i*7) % w), next, out);
    }
    return true;
}

static script_out script_a(const common_params & params, llama_model * model, bool span) {
    script_out out;
    llama_context * ctx = make_ctx(params, model, 1, span);
    if (!ctx) { out.ok = false; return out; }
    std::vector<llama_pos> next(1, 0);
    out.ok = decode_rows(ctx, { 0 }, { 12 }, next, out) && rounds_a(ctx, 0, 18, next, out) && out.ok;
    llama_free(ctx);
    return out;
}

static script_out script_b(const common_params & params, llama_model * model, bool span) {
    script_out out;
    llama_context * ctx = make_ctx(params, model, 4, span);
    if (!ctx) { out.ok = false; return out; }
    std::vector<llama_pos> next(4, 0);
    bool ok = decode_rows(ctx, { 0 }, { 12 }, next, out);
    for (int s = 1; ok && s < 4; ++s) {
        llama_memory_seq_cp(llama_get_memory(ctx), 0, s, -1, -1);
        next[s] = next[0];
    }
    for (int i = 0; ok && i < 14; ++i) {
        std::vector<uint32_t> w(4);
        for (int s = 0; s < 4; ++s) {
            // even rounds: one width for all (one ubatch, n_seqs 4); odd rounds: unequal widths
            w[s] = i % 2 == 0 ? 1 + (uint32_t) ((i*5) % 9) : 1 + (uint32_t) ((i*5 + 3*s) % 9);
        }
        ok = decode_rows(ctx, { 0, 1, 2, 3 }, w, next, out);
        for (int s = 0; ok && s < 4; ++s) {
            rollback(ctx, s, (uint32_t) ((i*7 + 3*s) % w[s]), next, out);
        }
    }
    out.ok = ok && out.ok;
    llama_free(ctx);
    return out;
}

// C: uninterrupted (u) vs saved-and-restored (r); post-restore immediate rollback only checked with the flag on
struct c_out { script_out u, r, u_rb, r_rb; int rb_after_restore = -1, rb_uninterrupted = -1; };

static c_out script_c(const common_params & params, llama_model * model, bool span) {
    c_out o;
    std::vector<uint8_t> blob;
    std::vector<llama_pos> next_save;
    {   // uninterrupted run; the state is saved after rounds 0..10 (round 10 decodes 6 and rolls back 4: one snapshot left, the
        // conv_span / VSHIFT rule keeps only the last ubatch's windows)
        llama_context * ctx = make_ctx(params, model, 1, span);
        if (!ctx) { o.u.ok = false; return o; }
        std::vector<llama_pos> next(1, 0);
        bool ok = decode_rows(ctx, { 0 }, { 12 }, next, o.u) && rounds_a(ctx, 0, 11, next, o.u);
        if (ok) {
            blob.resize(llama_state_seq_get_size(ctx, 0));
            ok = llama_state_seq_get_data(ctx, blob.data(), blob.size(), 0) > 0;
            next_save = next;
        }
        o.u.logits.clear(); // compare only what follows the save point
        o.u.accepted.clear();
        ok = ok && rounds_a(ctx, 11, 18, next, o.u);
        o.u.ok = ok && o.u.ok;
        llama_free(ctx);
    }
    if (!o.u.ok) { return o; }
    {   // restored run
        llama_context * ctx = make_ctx(params, model, 1, span);
        if (!ctx) { o.r.ok = false; return o; }
        std::vector<llama_pos> next = next_save;
        bool ok = llama_state_seq_set_data(ctx, blob.data(), blob.size(), 0) > 0 && rounds_a(ctx, 11, 18, next, o.r);
        o.r.ok = ok && o.r.ok;
        llama_free(ctx);
    }
    {   // immediate rollback of 1 after the restore, then one 3-token ubatch; the same on an uninterrupted context
        // (both flags run it; only flag on is judged, flag off refuses it after a restore by design)
        for (int restored = 0; restored < 2; ++restored) {
            script_out & so = restored ? o.r_rb : o.u_rb;
            llama_context * ctx = make_ctx(params, model, 1, span);
            if (!ctx) { so.ok = false; return o; }
            std::vector<llama_pos> next(1, 0);
            bool ok;
            if (restored) {
                next = next_save;
                ok = llama_state_seq_set_data(ctx, blob.data(), blob.size(), 0) > 0;
            } else {
                ok = decode_rows(ctx, { 0 }, { 12 }, next, so) && rounds_a(ctx, 0, 11, next, so);
                so.logits.clear();
                so.accepted.clear();
            }
            if (ok) {
                const bool acc = llama_memory_seq_rm(llama_get_memory(ctx), 0, next[0] - 1, -1);
                (restored ? o.rb_after_restore : o.rb_uninterrupted) = acc ? 1 : 0;
                if (acc) { next[0] -= 1; }
                ok = decode_rows(ctx, { 0 }, { 3 }, next, so);
            }
            so.ok = ok;
            llama_free(ctx);
        }
    }
    return o;
}

static bool same(const script_out & a, const script_out & b, const char * what) {
    if (!a.ok || !b.ok) {
        fprintf(stderr, "conv-span-model : %s FAIL (a run failed: ok %d / %d)\n", what, (int) a.ok, (int) b.ok);
        return false;
    }
    if (a.logits.size() != b.logits.size() || a.accepted != b.accepted) {
        fprintf(stderr, "conv-span-model : %s FAIL (rows %zu vs %zu, rollbacks accepted differ: %d)\n", what,
                a.logits.size(), b.logits.size(), (int) (a.accepted != b.accepted));
        return false;
    }
    bool   exact = true;
    double maxd  = 0.0;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        if (std::memcmp(a.logits[i].data(), b.logits[i].data(), a.logits[i].size()*sizeof(float)) == 0) {
            continue;
        }
        exact = false;
        for (size_t t = 0; t < a.logits[i].size(); ++t) {
            const double d = std::fabs((double) a.logits[i][t] - (double) b.logits[i][t]);
            if (!(d <= (double) g_tol)) {
                fprintf(stderr, "conv-span-model : %s FAIL row %zu token %zu: %.9g vs %.9g (tol %g)\n", what, i, t,
                        (double) a.logits[i][t], (double) b.logits[i][t], (double) g_tol);
                return false;
            }
            maxd = std::max(maxd, d);
        }
    }
    fprintf(stderr, "conv-span-model : %s PASS (%zu rows, %zu rollbacks, %s, max |diff| %g)\n", what, a.logits.size(),
            a.accepted.size(), exact ? "bit-identical" : "NOT bit-identical", maxd);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    set_env("LLAMA_INK_KV44", "0"); // F16 KV: the dummy model's heads are 32 channels (SJ-KVaRN needs 256)
    // INKREL (wide-ubatch far/near attention split) asserts on the dummy model's F16 cache (build_attn_inkrel shape check,
    // flag-independent); it does not touch the conv state, so it is off here for both arms
    set_env("LLAMA_INKREL", "0");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.fit_params = false;
    if (const char * e = getenv("LLAMA_TEST_CONVSPAN_TOL")) {
        g_tol = (float) std::atof(e);
    }
    ggml_backend_load_all();
    unset_env("LLAMA_INKLING2_CONV_SPAN");
    common_init_result_ptr init = common_init_from_params(params);
    llama_model * model = init->model();
    if (model == nullptr) {
        fprintf(stderr, "conv-span-model : failed to load the model\n");
        return 1;
    }
    g_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_log_set(log_cb, nullptr);

    int fails = 0;
    fails += !same(script_a(params, model, false), script_a(params, model, true), "A one sequence, off vs on");
    fails += !same(script_b(params, model, false), script_b(params, model, true), "B four sequences + seq_cp, off vs on");
    const c_out c0 = script_c(params, model, false);
    const c_out c1 = script_c(params, model, true);
    fails += !same(c0.u, c0.r, "C flag off: restored vs uninterrupted");
    fails += !same(c1.u, c1.r, "C flag on: restored vs uninterrupted");
    fails += !same(c0.r, c1.r, "C restored, off vs on");
    fprintf(stderr, "conv-span-model : C flag on: rollback of 1 at the save point: uninterrupted %d, restored %d (flag off restored %d)\n",
            c1.rb_uninterrupted, c1.rb_after_restore, c0.rb_after_restore);
    if (c1.rb_uninterrupted != 1 || c1.rb_after_restore != 1) {
        fprintf(stderr, "conv-span-model : C flag on FAIL: rollback right after the restore refused (%s)\n",
                c1.rb_uninterrupted != 1 ? "the uninterrupted context refuses it too: script bug" : "CSPN rollback state lost");
        fails++;
    } else {
        fails += !same(c1.u_rb, c1.r_rb, "C flag on: rollback right after restore vs uninterrupted");
    }
    unset_env("LLAMA_INKLING2_CONV_SPAN");
    fprintf(stderr, "SPANLOG fused %d refused %d\n", g_span_fused, g_span_refused);
    if (fails == 0) {
        fprintf(stderr, "OK: conv-span model tests passed\n");
    }
    return fails == 0 ? 0 : 1;
}
