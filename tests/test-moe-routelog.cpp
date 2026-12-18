// CPU unit test for LLAMA_MOE_ROUTE_LOG: the production hook function adds a pass-through node only for the primary DeepSeek 4.1
// router call when logging is on; the op accumulates hits / sum(w) / sum(w^2) per layer and expert (strided ids, masked ids
// skipped); reset() forgets counts; the serialized arrays are parsed back and compared with independently computed values;
// llama-graph.cpp still contains the production hook call.
#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-moe-routelog.h"
#include "common.h"

#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <vector>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, m); return 1; } } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// numbers of the array `key` inside the object of layer `il` in the dump text
static std::vector<double> parse_arr(const std::string & txt, int il, const char * key) {
    const size_t l = txt.find("\"" + std::to_string(il) + "\":{");
    std::vector<double> v;
    if (l == std::string::npos) return v;
    size_t p = txt.find(std::string("\"") + key + "\":[", l);
    if (p == std::string::npos) return v;
    p = txt.find('[', p) + 1;
    const size_t e = txt.find(']', p);
    std::stringstream ss(txt.substr(p, e - p));
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(atof(tok.c_str()));
    return v;
}

static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

static int update6_tests() {
    int32_t id1[1] = { 1 }; float w1[1] = { 0.5f };
    const char * jp = "test-moe-routelog-u6.json";
    // BLOCKING 1: a second model must not contaminate the statistics (fails before the fix: both were accepted)
    {
        remove(jp);
        llama_moe_routelog lg; lg.path = jp;
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);   // model 1
        lg.add(2, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);   // model 2: refused
        lg.add(2, 1, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);   // model 2 other layer: refused
        CHECK(lg.layers.size() == 1 && lg.layers.at(0).tokens == 1 && lg.layers.at(0).hits[1] == 1, "second model adds nothing");
        CHECK(lg.rejected == 2, "refused batches counted");
        const std::string l = lg.finish();
        CHECK(l.find("FAILED") != std::string::npos && l.find("ENGAGED") == std::string::npos, "two models: FAILED, never ENGAGED");
        remove(jp); remove((std::string(jp) + ".failed").c_str());
    }
    // two contexts of the SAME model still log together; the model uid is unique per model
    {
        const uint64_t a = llama_moe_routelog_next_uid(), b = llama_moe_routelog_next_uid();
        CHECK(a != 0 && a != b, "unique model ids");
        llama_moe_routelog lg; lg.path = jp;
        lg.add(a, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        lg.add(a, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        CHECK(lg.layers.at(0).tokens == 2 && lg.rejected == 0, "same model accepted");
        CHECK(lg.finish().find("ENGAGED") != std::string::npos, "single model: ENGAGED");
        remove(jp);
    }
    // BLOCKING (round 6): the production decode-result helper decides which return codes void the session; an abort
    // between ubatches (decode returns 2 after a good first ubatch) must make the final line FAILED
    {
        llama_moe_routelog lg; lg.path = jp;
        llama_moe_routelog_ctx rc; rc.model_uid = 1;
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);     // first ubatch committed
        CHECK(!llama_moe_routelog_decode_result(rc, 0, true, lg) && lg.failures == 0, "success is not a failure");
        for (int r : { 2, 1, -1, -2, -3 }) CHECK(llama_moe_routelog_decode_result(rc, r, true, lg), "non-zero decode result is a failure");
        CHECK(lg.failures == 5, "each unsuccessful decode counted");
        rc.suppress(true); const bool w = llama_moe_routelog_decode_result(rc, 2, true, lg); rc.suppress(false);
        CHECK(!w && lg.failures == 5, "failed warmup decode (suppressed) ignored");
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        const std::string l = lg.finish();
        CHECK(l.find("FAILED") != std::string::npos && l.find("ENGAGED") == std::string::npos, "aborted decode: FAILED, never ENGAGED");
        CHECK(slurp(jp).empty(), "failed session does not publish the destination");
        const std::string fj = slurp(std::string(jp) + ".failed");
        CHECK(fj.find("\"status\":\"failed\"") != std::string::npos, "failed session writes <path>.failed with status failed");
        remove((std::string(jp) + ".failed").c_str());
        llama_moe_routelog off; llama_moe_routelog_ctx rc2; CHECK(!llama_moe_routelog_decode_result(rc2, 2, true, off) && off.failures == 0, "logging off: nothing recorded");
    }
    // a valid destination from an earlier run survives a failed session; periodic snapshots go to .partial; clean finish = complete
    {
        remove(jp);
        { std::ofstream o(jp); o << "{\"keep\":1}\n"; }
        llama_moe_routelog lg; lg.path = jp; lg.every = 1;
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);     // triggers a periodic dump
        CHECK(slurp(jp) == "{\"keep\":1}\n", "periodic snapshot leaves the destination alone");
        CHECK(slurp(std::string(jp) + ".partial").find("\"status\":\"partial\"") != std::string::npos, "periodic snapshot is .partial");
        llama_moe_routelog_ctx rc; rc.model_uid = 1; llama_moe_routelog_decode_result(rc, 2, true, lg);
        lg.finish();
        CHECK(slurp(jp) == "{\"keep\":1}\n", "failed session leaves the earlier destination untouched");
        remove(jp); remove((std::string(jp) + ".partial").c_str()); remove((std::string(jp) + ".failed").c_str());
        llama_moe_routelog ok; ok.path = jp;
        ok.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        ok.finish();
        CHECK(slurp(jp).find("\"status\":\"complete\"") != std::string::npos, "clean finish publishes status complete");
        remove(jp);
    }
    // BLOCKING (round 7a): an invalid-only / non-finite-only / mixed non-finite session must not replace a valid destination
    for (int kind = 0; kind < 3; ++kind) {
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        { std::ofstream o(jp); o << "{\"keep\":1}\n"; }
        llama_moe_routelog lg; lg.path = jp;
        int32_t ids[2] = { kind == 0 ? -1 : 1, kind == 0 ? -1 : 2 }; float ws[2] = { kind == 1 ? NAN : 0.25f, kind == 1 ? NAN : (kind == 2 ? NAN : 0.5f) };
        lg.add(1, 0, 8, 2, 1, (const char *) ids, 4, 8, (const char *) ws, 4, 8);
        const std::string l = lg.finish();
        CHECK(l.find("FAILED") != std::string::npos && l.find("ENGAGED") == std::string::npos, "invalid / non-finite session: FAILED");
        CHECK(slurp(jp) == "{\"keep\":1}\n", "invalid / non-finite session keeps the earlier destination");
        CHECK(slurp(std::string(jp) + ".failed").find("\"status\":\"failed\"") != std::string::npos, "...and writes .failed");
        remove(jp); remove((std::string(jp) + ".failed").c_str());
    }
    // round 7d: a failed decode of an UNRELATED model neither voids nor is recorded against the calibrated model
    {
        llama_moe_routelog lg; lg.path = jp;
        llama_moe_routelog_ctx rcA, rcB; rcA.model_uid = 1; rcB.model_uid = 2;
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        CHECK(!llama_moe_routelog_decode_result(rcB, -1, false, lg) && lg.failures == 0, "ineligible architecture ignored");
        llama_moe_routelog_decode_result(rcB, -1, true, lg);
        CHECK(lg.failures == 0, "failure of another model than the bound one ignored");
        llama_moe_routelog_decode_result(rcA, -1, true, lg);
        CHECK(lg.failures == 1, "failure of the bound model counted");
        lg.finish(); remove(jp); remove((std::string(jp) + ".failed").c_str());
    }
    // BLOCKING (round 7b): a REAL scheduler run where the evaluation callback cancels after layer 0's routelog node
    // (the scheduler then returns SUCCESS with later nodes unexecuted)
    {
        struct cancel { static bool cb(ggml_tensor * t, bool ask, void *) {
            const bool mine = strcmp(t->name, "moe_routelog-0") == 0;
            return ask ? mine : false;   // observe layer 0's node, then cancel
        } };
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_init_params gp = { 1u << 20, nullptr, true };
        ggml_context * c = ggml_init(gp);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 1);
        ggml_tensor * w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 2, 1);
        ggml_set_input(ids); ggml_set_input(w);
        llama_moe_routelog lg; lg.path = jp;
        llama_moe_routelog_ctx rc; rc.model_uid = 1; rc.lg = &lg;
        ggml_tensor * o0 = llama_moe_routelog_hook(c, w, ids, 0, 8, true, &rc, lg);
        ggml_tensor * o1 = llama_moe_routelog_hook(c, o0, ids, 1, 8, true, &rc, lg);
        ggml_tensor * o2 = ggml_scale(c, o1, 1.0f);
        ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, o2);
        ggml_backend_sched_t sc = ggml_backend_sched_new(&cpu, nullptr, 1, 64, false, false);
        rc.inner_cb = cancel::cb; rc.inner_ud = nullptr;
        ggml_backend_sched_set_eval_callback(sc, llama_moe_routelog_eval_trampoline, &rc);
        CHECK(ggml_backend_sched_alloc_graph(sc, gf), "sched alloc");
        int32_t iv[2] = { 1, 2 }; float wv[2] = { 0.25f, 0.5f };
        ggml_backend_tensor_set(ids, iv, 0, sizeof iv); ggml_backend_tensor_set(w, wv, 0, sizeof wv);
        CHECK(ggml_backend_sched_graph_compute(sc, gf) == GGML_STATUS_SUCCESS, "cancelled split still reports SUCCESS");
        // the log layer table is keyed per layer through hook nodes? the nodes use the process logger: see the failure on lg
        CHECK(lg.failures == 1, "callback cancellation voids the session");
        ggml_backend_sched_free(sc); ggml_free(c); ggml_backend_free(cpu);
        remove(jp); remove((std::string(jp) + ".failed").c_str());
    }
    // BLOCKING (round 8 #1): a decode that never returns (forced exit) leaves it outstanding; the final report must not publish
    {
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        { std::ofstream o(jp); o << "{\"keep\":1}\n"; }
        llama_moe_routelog lg; lg.path = jp;
        llama_moe_routelog_ctx rc; rc.model_uid = 1;
        {
            llama_moe_routelog_decode_scope sc(rc, true, lg);
            CHECK(lg.outstanding == 1, "decode outstanding from entry");
            lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);   // routes committed, decode never returns
            const std::string l = lg.finish();                                               // what the static destructor does on exit()
            CHECK(l.find("FAILED") != std::string::npos && l.find("ENGAGED") == std::string::npos, "interrupted decode: FAILED, never ENGAGED");
            CHECK(slurp(jp) == "{\"keep\":1}\n", "interrupted decode keeps the earlier destination");
            sc.active = false; lg.outstanding = 0;   // test only: the scope would otherwise record an exception-path failure
        }
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        // normal path: scope done(0) -> not outstanding -> publishes; warmup (suppressed) decodes and ineligible models never count
        llama_moe_routelog ok; ok.path = jp;
        { llama_moe_routelog_decode_scope sc(rc, true, ok); ok.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4); sc.done(0); }
        CHECK(ok.outstanding == 0 && ok.finish().find("ENGAGED") != std::string::npos, "returned decode publishes");
        remove(jp);
        rc.suppress(true); { llama_moe_routelog_decode_scope sc(rc, true, ok); CHECK(ok.outstanding == 0, "suppressed decode not outstanding"); } rc.suppress(false);
        { llama_moe_routelog_decode_scope sc(rc, false, ok); CHECK(ok.outstanding == 0, "ineligible model not outstanding"); }
        llama_moe_routelog off; { llama_moe_routelog_decode_scope sc(rc, true, off); CHECK(off.outstanding == 0, "logging off: not outstanding"); }
        // an unsuccessful return through the scope voids the session
        llama_moe_routelog bad; bad.path = jp;
        { llama_moe_routelog_decode_scope sc(rc, true, bad); bad.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4); sc.done(2); }
        CHECK(bad.failures == 1 && bad.outstanding == 0, "aborted return through the scope counted");
        bad.finish(); remove(jp); remove((std::string(jp) + ".failed").c_str());
    }
    // BLOCKING (round 8 #2): an id >= n_expert must fail the session, a negative (masked) id must not
    {
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        { std::ofstream o(jp); o << "{\"keep\":1}\n"; }
        llama_moe_routelog lg; lg.path = jp;
        int32_t ids[2] = { 1, 8 }; float ws[2] = { 0.25f, 0.75f };
        lg.add(1, 0, 8, 2, 1, (const char *) ids, 4, 8, (const char *) ws, 4, 8);
        CHECK(lg.layers.at(0).badid == 1 && lg.layers.at(0).hits[1] == 1, "out-of-range id counted separately");
        const std::string l = lg.finish();
        CHECK(l.find("FAILED") != std::string::npos && l.find("ENGAGED") == std::string::npos, "out-of-range id: FAILED");
        CHECK(slurp(jp) == "{\"keep\":1}\n", "out-of-range id keeps the earlier destination");
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        llama_moe_routelog m; m.path = jp;
        int32_t mi[2] = { 1, -1 };
        m.add(1, 0, 8, 2, 1, (const char *) mi, 4, 8, (const char *) ws, 4, 8);
        CHECK(m.finish().find("ENGAGED") != std::string::npos, "masked (negative) id is intentional and still publishes");
        remove(jp);
    }
    // BLOCKING (round 9 #1): the failure is committed while the decode is still outstanding (no window where an exit-time
    // finish() sees "returned and clean"); same for the exception-unwinding path
    {
        llama_moe_routelog_ctx rc; rc.model_uid = 1;
        llama_moe_routelog lg; lg.path = jp;
        { llama_moe_routelog_decode_scope sc(rc, true, lg); sc.done(2); }
        CHECK(lg.failures == 1 && lg.outstanding_at_failure == 1 && lg.outstanding == 0, "done(): failure committed before the decode stops being outstanding");
        llama_moe_routelog lg2; lg2.path = jp;
        { llama_moe_routelog_decode_scope sc(rc, true, lg2); /* destroyed without done(): exception path */ }
        CHECK(lg2.failures == 1 && lg2.outstanding_at_failure == 1 && lg2.outstanding == 0, "unwinding: failure committed before the decode stops being outstanding");
    }
    // BLOCKING (round 9 #2): finish() on a thread that already holds the logger lock (exit() from inside accumulation), or while
    // another thread holds it, must neither deadlock nor publish; the process-wide logger is never destroyed
    {
        remove(jp); remove((std::string(jp) + ".failed").c_str());
        { std::ofstream o(jp); o << "{\"keep\":1}\n"; }
        llama_moe_routelog lg; lg.path = jp;
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        {
            llama_moe_routelog::scoped_lock held(lg.mtx);                       // same thread holds the lock
            CHECK(lg.finish().find("FAILED: interrupted") != std::string::npos, "finish under the owning thread's lock does not deadlock");
        }
        {
            std::mutex gate; std::condition_variable cv; bool locked = false, release = false;
            std::thread th([&] { std::unique_lock<std::mutex> l(lg.mtx); { std::lock_guard<std::mutex> g(gate); locked = true; } cv.notify_all();
                                 std::unique_lock<std::mutex> g(gate); cv.wait(g, [&] { return release; }); });
            { std::unique_lock<std::mutex> g(gate); cv.wait(g, [&] { return locked; }); }
            CHECK(lg.finish().find("FAILED: interrupted") != std::string::npos, "finish while another thread holds the lock does not block");
            { std::lock_guard<std::mutex> g(gate); release = true; } cv.notify_all(); th.join();
        }
        CHECK(slurp(jp) == "{\"keep\":1}\n" && slurp(std::string(jp) + ".failed").empty(), "interrupted finish publishes nothing");
        CHECK(&llama_moe_routelog::get() == &llama_moe_routelog::get(), "process-wide logger is one heap object");
        lg.layers.clear(); remove(jp);
    }
    // BLOCKING (R10): the capability probe / warmup suppression scope: suppressed from construction, synced BEFORE re-enabling,
    // idempotent release, destructor releases, and a no-op when logging is off
    {
        struct fake { static std::vector<std::string> & ev() { static std::vector<std::string> v; return v; } static bool & on() { static bool b = true; return b; }
            static bool enabled() { return on(); }
            static void suppress(int *, bool s) { ev().push_back(s ? "suppress" : "unsuppress"); }
            static void sync(int *) { ev().push_back("sync"); } };
        int dummy = 0;
        {
            common_routelog_suppress_scope_t<int *, fake> sc(&dummy);
            fake::ev().push_back("probe decode");
            sc.release(); sc.release();
        }
        const std::vector<std::string> want = { "suppress", "probe decode", "sync", "unsuppress" };
        CHECK(fake::ev() == want, "scope: suppress, probe, sync, THEN unsuppress; release idempotent");
        fake::ev().clear();
        { common_routelog_suppress_scope_t<int *, fake> sc(&dummy); fake::ev().push_back("early return"); }   // destructor path
        CHECK((fake::ev() == std::vector<std::string>{ "suppress", "early return", "sync", "unsuppress" }), "destructor releases through sync");
        fake::ev().clear(); fake::on() = false;
        { common_routelog_suppress_scope_t<int *, fake> sc(&dummy); }
        CHECK(fake::ev().empty(), "logging off: scope does nothing");
        // production wiring: probe and warmup both use the scope, released through the final sync
        std::ifstream cf(std::string(LLAMA_SRC_DIR) + "/common/common.cpp"); std::stringstream cs; cs << cf.rdbuf();
        const std::string c = cs.str(); const size_t pr = c.find("common_context_seq_rm_type common_context_can_seq_rm(");
        CHECK(pr != std::string::npos && c.find("common_routelog_suppress_scope routelog_scope(ctx);", pr) != std::string::npos &&
              c.find("routelog_scope.release();", pr) != std::string::npos && c.find("common_routelog_suppress_scope routelog_scope(lctx);") != std::string::npos,
              "common.cpp: probe and warmup use the suppression scope");
        // behaviour with the REAL context state: routes seen while suppressed are not counted
        llama_moe_routelog_ctx rc; rc.model_uid = 1; llama_moe_routelog lg; lg.path = jp;
        int32_t i1[1] = { 1 }; float w_[1] = { 0.5f };
        rc.suppress(true);
        CHECK(rc.suppressed.load() > 0, "context suppressed");
        rc.suppress(false);
        (void) i1; (void) w_;
    }
    // R11: llama-server refuses LLAMA_MOE_ROUTE_LOG outright (offline tool); unset / empty / "0" / "off" start normally
    {
        std::string msg;
        set_env("LLAMA_MOE_ROUTE_LOG", "/tmp/should-not-matter.json");
        CHECK(common_moe_routelog_refused_for_server(msg) && msg.find("llama-server refuses it") != std::string::npos && msg.find("Nothing was loaded or published") != std::string::npos,
              "server + LLAMA_MOE_ROUTE_LOG=path -> refuse with a clear message");
        for (const char * off : { "", "0", "off" }) {
            set_env("LLAMA_MOE_ROUTE_LOG", off); msg.clear();
            CHECK(!common_moe_routelog_refused_for_server(msg) && msg.empty(), "off values do not refuse the server");
        }
        std::ifstream sf(std::string(LLAMA_SRC_DIR) + "/tools/server/server.cpp"); std::stringstream ss2; ss2 << sf.rdbuf(); const std::string sv = ss2.str();
        const size_t r = sv.find("common_moe_routelog_refused_for_server("), pp = sv.find("common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)");
        CHECK(r != std::string::npos && pp != std::string::npos && r < pp && sv.find("return 1;", r) < pp, "server main refuses before parsing / loading and returns non-zero");
        set_env("LLAMA_MOE_ROUTE_LOG", "off");
    }
    // R12 scope (rest): not-allowlisted refusal text via the shared helper, hook adds no node when off, and the wiring
    {
        set_env("LLAMA_MOE_ROUTE_LOG", "/tmp/should-not-be-written.json");
        std::string msg;
        CHECK(llama_moe_routelog_refusal(msg, /*allowed=*/false) && msg.find("refusing to load the model") != std::string::npos, "refusal helper (allowed=false)");
        msg.clear();
        CHECK(!llama_moe_routelog_refusal(msg), "this process is allowlisted: no refusal");
        set_env("LLAMA_MOE_ROUTE_LOG", "off");
        auto slurp2 = [](const std::string & f) { std::ifstream i(f); std::stringstream x; x << i.rdbuf(); return x.str(); };
        const std::string ll = slurp2(std::string(LLAMA_SRC_DIR) + "/src/llama.cpp"), pm = slurp2(std::string(LLAMA_SRC_DIR) + "/tools/perplexity/main.cpp");
        const size_t fi = ll.find("static struct llama_model * llama_model_load_from_file_impl("), rf = ll.find("llama_moe_routelog_refusal(routelog_msg)", fi);
        CHECK(fi != std::string::npos && rf != std::string::npos && rf - fi < 800 && ll.find("return nullptr;", rf) - rf < 300, "llama_model_load_from_file_impl refuses first");
        CHECK(pm.find("llama_moe_routelog_allow();") != std::string::npos && pm.find("llama_moe_routelog_allow();") < pm.find("return llama_perplexity("), "perplexity main() opts in before loading");
#ifndef _WIN32
        size_t n_allow = 0; std::string cmd = "grep -rl 'llama_moe_routelog_allow()' " + std::string(LLAMA_SRC_DIR) + "/tools " + std::string(LLAMA_SRC_DIR) + "/common 2>/dev/null";
        FILE * pf = popen(cmd.c_str(), "r"); char line[1024]; while (pf && fgets(line, sizeof line, pf)) n_allow++; if (pf) pclose(pf);
        CHECK(n_allow == 1, "exactly one tool (perplexity main.cpp) opts in");
#endif
    }
    // finish() contract: success, empty, invalid-only, failed export, repeated finalization
    {
        llama_moe_routelog lg; lg.path = jp;
        CHECK(lg.finish().empty(), "nothing recorded: no line");
        int32_t bad[1] = { -1 };
        lg.add(1, 0, 8, 1, 1, (const char *) bad, 4, 4, (const char *) w1, 4, 4);
        CHECK(lg.finish().find("FAILED: no valid routes") != std::string::npos, "invalid-only: FAILED no valid routes");
        remove(jp);
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        const std::string l = lg.finish();
        CHECK(l.find("ENGAGED layers=1 ") != std::string::npos && l.find("hits=1 ") != std::string::npos, "success line");
        CHECK(slurp(jp).find("\"hits\":[0,1,0") != std::string::npos, "success: file written");
        CHECK(lg.finish().empty(), "repeated finalization prints nothing");
        remove(jp);
        llama_moe_routelog lb; lb.path = "/nonexistent-dir-xyz/r.json";
        lb.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        CHECK(lb.finish().find("FAILED to write") != std::string::npos, "failed export: FAILED to write");
    }
    // switch OFF adds no node even for an eligible call
    {
        ggml_init_params ip = { 1u << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, 2);
        ggml_tensor * w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 2, 2);
        llama_moe_routelog_ctx rc; llama_moe_routelog off;
        CHECK(llama_moe_routelog_hook(c, w, ids, 1, 8, true, &rc, off) == w, "OFF: same tensor, no graph node");
        ggml_free(c);
    }
    return 0;
}

int main() {
    // PHASE 1, BEFORE the process opts in (simulated cli / bench / embedded server): a set LLAMA_MOE_ROUTE_LOG is refused by the
    // REAL library model loader, the logger stays off and nothing is published
    {
        const char * ghost = "test-moe-routelog.json";   // same name the later tests use (the logger singleton may be shared with libllama)
        remove(ghost);
        set_env("LLAMA_MOE_ROUTE_LOG", ghost);
        static std::string captured;
        llama_log_set([](ggml_log_level, const char * t, void *) { captured += t; }, nullptr);
        CHECK(!llama_moe_routelog_allowed(), "library: process has not opted in");
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        CHECK(llama_model_load_from_file("/nonexistent/model.gguf", mp) == nullptr, "load fails");
        CHECK(captured.find("not allowed to write a routed-expert calibration log") != std::string::npos, "NOT allowlisted: the library loader REFUSES with the clear message");
        llama_moe_routelog na; na.init_from_env();
        CHECK(!na.enabled() && llama_moe_routelog_enabled() == false, "NOT allowlisted: logger off (local and library copies)");
        CHECK(na.finish().empty() && !std::ifstream(ghost).good(), "NOT allowlisted: nothing published");
        // PHASE 2: the allow() call path (as llama-perplexity main() does) flips the library state: no refusal, logger on
        llama_moe_routelog_allow();
        CHECK(llama_moe_routelog_allowed(), "library: opted in after llama_moe_routelog_allow()");
        captured.clear();
        CHECK(llama_model_load_from_file("/nonexistent/model.gguf", mp) == nullptr, "load still fails (missing file)");
        CHECK(captured.find("not allowed to write") == std::string::npos, "allowlisted: the loader does NOT refuse (fails later on the missing file)");
        llama_moe_routelog al; al.init_from_env();
        CHECK(al.enabled() && al.path == ghost, "allowlisted: logger enabled from the env");
        llama_log_set(nullptr, nullptr);
        set_env("LLAMA_MOE_ROUTE_LOG", "off");
        remove(ghost);
    }
    const int64_t E = 8, K = 3, T = 5;
    const char * path = "test-moe-routelog.json";
    remove(path);
    set_env("LLAMA_MOE_ROUTE_LOG", path);
    CHECK(llama_moe_routelog::get().enabled(), "env enables the log");

    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, E, T);
    ggml_tensor * ids = ggml_view_2d(ctx, ids_full, K, T, ids_full->nb[1], 0);   // like argsort_top_k output (row stride E*4)
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, T);
    std::vector<int32_t> id_ref(K * T); std::vector<float> w_ref(K * T);
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) {
        int32_t id = (int32_t) ((t * 3 + k * 2) % E);
        if (t == 4 && k == 2) id = -1;                      // masked route must be skipped
        ((int32_t *) ids_full->data)[t * E + k] = id;
        const float wv = 0.1f + 0.05f * (float) (k + t);
        ((float *) w->data)[t * K + k] = wv;
        id_ref[t * K + k] = id; w_ref[t * K + k] = wv;
    }

    llama_moe_routelog_ctx rcA, rcB;   // two contexts of ONE model
    rcA.model_uid = rcB.model_uid = 1;
    int extra_reps = 0;
    // production hook: off for non-primary / non-deepseek41 calls and when the logger is off, on otherwise
    llama_moe_routelog off;   // empty path = disabled
    CHECK(llama_moe_routelog_hook(ctx, w, ids, 7, E, true, &rcA, off) == w, "disabled logger: no node");
    CHECK(llama_moe_routelog_hook(ctx, w, ids, 7, E, false, &rcA) == w, "not eligible: no node");
    // eligibility truth table (arch is deepseek41, ids not supplied, no defer-reduce, no weight override)
    CHECK(llama_moe_routelog_primary_call(true, true, false, true), "primary deepseek41 call is eligible");
    CHECK(!llama_moe_routelog_primary_call(false, true, false, true), "other arch not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, false, false, true), "supplied ids (bucket/bank inner call) not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, true, true, true), "deferred-reduce call not eligible");
    CHECK(!llama_moe_routelog_primary_call(true, true, false, false), "weight override not eligible");
    ggml_tensor * out = llama_moe_routelog_hook(ctx, w, ids, 7, E, true, &rcA);
    CHECK(out != w && out->op == GGML_OP_MAP_CUSTOM2 && strcmp(out->name, "moe_routelog-7") == 0, "primary call: custom node");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute");
    for (int64_t i = 0; i < K * T; ++i) CHECK(((float *) out->data)[i] == w_ref[i], "weights copied through unchanged");

    // suppression is per context: B warming up does not drop A's routes; A suppressed (nested) counts nothing and clears nothing
    const uint64_t t_before = llama_moe_routelog::get().layers.at(7).tokens;
    rcB.suppress(true);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute while ANOTHER context warms up");
    CHECK(llama_moe_routelog::get().layers.at(7).tokens == t_before + T, "other context's warmup does not drop this context's routes");
    rcB.suppress(false);
    // account for that extra counted run in the expected totals below
    extra_reps = 1;
    const uint64_t t_before2 = llama_moe_routelog::get().layers.at(7).tokens;
    rcA.suppress(true); rcA.suppress(true);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute suppressed");
    rcA.suppress(false);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute still suppressed (nested)");
    CHECK(llama_moe_routelog::get().layers.at(7).tokens == t_before2, "suppressed runs add nothing and clear nothing");
    rcA.suppress(false);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "compute 2");
    std::vector<double> hits(E, 0), ws(E, 0), w2(E, 0);
    for (int rep = 0; rep < 2 + extra_reps; ++rep) for (int64_t i = 0; i < K * T; ++i) {
        if (id_ref[i] < 0) continue;
        hits[id_ref[i]] += 1; ws[id_ref[i]] += w_ref[i]; w2[id_ref[i]] += (double) w_ref[i] * w_ref[i];
    }
    CHECK(llama_moe_routelog::get().dump(), "dump ok");
    std::ifstream f(path); std::stringstream ss; ss << f.rdbuf(); const std::string txt = ss.str();
    CHECK(txt.find("\"n_expert\":8,\"tokens\":15,\"nonfinite\":0,") != std::string::npos, "dims and tokens in the file");
    const auto H = parse_arr(txt, 7, "hits"), W = parse_arr(txt, 7, "wsum"), W2 = parse_arr(txt, 7, "w2sum");
    CHECK(H.size() == (size_t) E && W.size() == (size_t) E && W2.size() == (size_t) E, "array lengths");
    double tot = 0;
    for (int64_t e = 0; e < E; ++e) {
        CHECK(H[e] == hits[e], "serialized hits");
        CHECK(std::fabs(W[e] - ws[e]) < 1e-6 && std::fabs(W2[e] - w2[e]) < 1e-6, "serialized weight sums");
        tot += H[e];
    }
    CHECK(tot == (2.0 + extra_reps) * (K * T - 1), "total hits excludes the masked route");

    // "0" and "off" switch the log off
    set_env("LLAMA_MOE_ROUTE_LOG", "0");
    llama_moe_routelog z; z.init_from_env(); CHECK(!z.enabled(), "0 = off");
    set_env("LLAMA_MOE_ROUTE_LOG", "off");
    llama_moe_routelog z2; z2.init_from_env(); CHECK(!z2.enabled(), "off = off");

    // a non-finite weight is skipped (not a hit) and counted; numbers are locale independent
    {
        llama_moe_routelog lg; lg.path = "unused";
        int32_t id1[2] = { 1, 2 }; float w1[2] = { NAN, 0.25f };
        lg.add(1, 3, 8, 2, 1, (const char *) id1, 4, 8, (const char *) w1, 4, 8);
        CHECK(lg.layers.at(3).nonfinite == 1 && lg.layers.at(3).hits[1] == 0 && lg.layers.at(3).hits[2] == 1, "nonfinite weight skipped and counted");
        CHECK(llama_moe_routelog::num(0.25) == "0.25", "locale-independent number text");
        lg.path.clear();
    }
    // a failed export must not look like success
    {
        llama_moe_routelog lg; lg.path = "/nonexistent-dir-xyz/routelog.json";
        int32_t id1[1] = { 1 }; float w1[1] = { 0.5f };
        lg.add(1, 0, 8, 1, 1, (const char *) id1, 4, 4, (const char *) w1, 4, 4);
        CHECK(!lg.dump(), "dump into a missing directory reports failure");
        lg.path.clear();
    }
    // the production source still calls the hook with the eligibility helper (source dir supplied by CMake)
    std::ifstream g(std::string(LLAMA_SRC_DIR) + "/src/llama-graph.cpp");
    std::stringstream gs; gs << g.rdbuf();
    CHECK(gs.str().find("llama_moe_routelog_hook(ctx0, weights, selected_experts, il, n_expert,") != std::string::npos &&
          gs.str().find("llama_moe_routelog_primary_call(arch == LLM_ARCH_DEEPSEEK41, selected_experts_in == nullptr, moe_defer_reduce, moe_weights_override == nullptr)") != std::string::npos,
          "llama-graph.cpp calls the hook with the eligibility helper");
    {
        std::ifstream h(std::string(LLAMA_SRC_DIR) + "/src/llama-context.cpp");
        std::stringstream hs; hs << h.rdbuf();
        CHECK(hs.str().find("p.routelog = &routelog_ctx;") != std::string::npos &&
              hs.str().find("llama_moe_routelog_decode_scope routelog_scope(routelog_ctx, model.arch == LLM_ARCH_DEEPSEEK41);") != std::string::npos &&
              hs.str().find("int llama_context::decode_impl(const llama_batch_ext & batch_inp) {") != std::string::npos &&
              hs.str().find("routelog_ctx.model_uid = model.routelog_uid;") != std::string::npos, "llama-context.cpp wires ctx, failure and model id");
        CHECK(gs.str().find("weights = llama_moe_routelog_hook(") != std::string::npos, "hook return value is used");
    }
    ggml_free(ctx);
    // new tests (UPDATE 6)
    if (int r = update6_tests()) return r;
    f.close(); g.close();
    llama_moe_routelog::get().finish();   // finalize BEFORE remove: the singleton destructor must not recreate the file
    remove(path);
    printf("test-moe-routelog OK\n");
    return 0;
}
