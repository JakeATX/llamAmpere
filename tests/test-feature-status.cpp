// fork (FEATLOG): feature status / FEATURE-WHY-NOT decision table (pure CPU, no model)

#include "feature-status.h"

#include "gguf.h"
#include "llama.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <cstdlib>
#include <string>

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

static int n_fail = 0;

static bool has(const std::vector<std::string> & v, const std::string & needle) {
    for (const auto & s : v) {
        if (s.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static bool strcasestr_compat(const std::string & t, const char * n) {
    std::string l = t;
    for (auto & c : l) { c = (char) tolower((unsigned char) c); }
    return l.find(n) != std::string::npos;
}

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += ok ? 0 : 1;
}

static void clear_env() {
    for (const char * k : { "GGML_CUDA_DENSE_TC", "GGML_CUDA_DENSE_TC_MIN", "GGML_CUDA_AIT_F16SLAB", "GGML_CUDA_AIT_F16SLAB_MIN_N",
                            "GGML_CUDA_AIT_REF", "LLAMA_LOG_FEATURES", "LLAMA_LSA_MODE", "LLAMA_LSA_MAP", "GGML_CUDA_TC_RATE_PROBE" }) {
        set_env(k, nullptr);
    }
}

// write a tiny split GGUF (one F32 tensor per file, split.count in each) and read it back through the census
static void test_split_reader() {
    const std::string dir    = (std::filesystem::temp_directory_path() / "test-feature-status").string();
    std::filesystem::create_directories(dir);
    const std::string prefix = dir + "/tiny";
    const int n_split = 2;
    std::string first;
    for (int i = 0; i < n_split; ++i) {
        ggml_init_params ip = { /*mem_size =*/ 1 << 20, /*mem_buffer =*/ nullptr, /*no_alloc =*/ false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 4);
        ggml_set_name(t, i == 0 ? "blk.0.ffn_up.weight" : "blk.1.ffn_up.weight");
        memset(t->data, 0, ggml_nbytes(t));
        gguf_context * g = gguf_init_empty();
        gguf_set_val_u16(g, "split.no", (uint16_t) i);
        gguf_set_val_u16(g, "split.count", (uint16_t) n_split);
        gguf_add_tensor(g, t);
        char path[4096];
        llama_split_path(path, sizeof(path), prefix.c_str(), i, n_split);
        if (i == 0) {
            first = path;
        }
        gguf_write_to_file(g, path, false);
        gguf_free(g);
        ggml_free(ctx);
    }
    const common_feature_census c = common_feature_read_census(first);
    check(c.ok && c.tensors.size() == 2 && c.tensors[1].ne[0] == 32 && c.tensors[1].ne[1] == 4,
          "split reader: both files of a 2-split GGUF read");
    std::filesystem::remove_all(dir);
}

// the one warning about defaults the user's arguments turned off
static void test_lost_defaults() {
    const auto lines = [](const common_params & p) {
        const common_feature_eval ev = common_feature_status_eval(p, 512, false, common_feature_census{});
        std::vector<std::string> v;
        for (const auto & s : ev.why_not) {
            if (s.find("your arguments") != std::string::npos) {
                v.push_back(s);
            }
        }
        return v;
    };
    common_params p;
    check(lines(p).empty(), "nothing lost: no line");
    p.sj_kvarn_lost_by = "-ctk q8_0 -ctv q8_0";
    check(lines(p).size() == 1 && has(lines(p), "-ctk q8_0 -ctv q8_0") && has(lines(p), "SJ-KVaRN 4/4") && !has(lines(p), "ubatch"),
          "cache types: one line, no ubatch part");
    p.ub_ceiling_lost = 4096;
    p.ub_lost_by      = "-ub 512";
    check(lines(p).size() == 1 && has(lines(p), "-ctk q8_0") && has(lines(p), "-ub 512") && has(lines(p), "4096 rows"),
          "both: still one line");
}

int main(int argc, char ** argv) {
    if (argc > 1) { // optional: census of a real model (split or not), e.g. a Flash-Next 2-file split
        const common_feature_census c = common_feature_read_census(argv[1]);
        printf("census %s: ok=%d tensors=%zu\n", argv[1], c.ok ? 1 : 0, c.tensors.size());
        return c.ok ? 0 : 1;
    }
    test_split_reader();
    test_lost_defaults();

    common_params params;

    // 27B AI4-like: AIT4 dense layers, Q4_K token_embd (row lookup), Q6_K output too big for a bf16 copy
    common_feature_census ai4;
    ai4.ok = true;
    ai4.tensors.push_back({ "token_embd.weight",       GGML_TYPE_Q4_K, { 5120, 248320, 1, 1 } });
    ai4.tensors.push_back({ "output.weight",           GGML_TYPE_Q6_K, { 5120, 248320, 1, 1 } });
    ai4.tensors.push_back({ "blk.0.ffn_up.weight",     GGML_TYPE_AIT4, { 5120, 17408, 1, 1 } });
    ai4.tensors.push_back({ "blk.0.attn_norm.weight",  GGML_TYPE_F32,  { 5120, 1, 1, 1 } });

    // dense K-quant model
    common_feature_census kq;
    kq.ok = true;
    kq.tensors.push_back({ "blk.0.ffn_up.weight", GGML_TYPE_Q4_K, { 4096, 14336, 1, 1 } });

    // MoE with K-quant experts only
    common_feature_census moe;
    moe.ok = true;
    moe.tensors.push_back({ "blk.0.ffn_up_exps.weight", GGML_TYPE_Q4_K, { 2048, 768, 128, 1 } });
    moe.tensors.push_back({ "blk.0.attn_q.weight",      GGML_TYPE_Q8_0, { 2048, 4096, 1, 1 } });

    clear_env();
    {
        auto e = common_feature_status_eval(params, 2048, false, kq);
        check(has(e.rows, "[OFF  ] DENSE_TC") && e.why_not.empty(), "all unset: OFF rows, no why-not");
    }
    set_env("GGML_CUDA_DENSE_TC", "1");
    {
        auto e = common_feature_status_eval(params, 2048, false, kq);
        check(has(e.why_not, "DENSE_TC: -ub 2048 < GGML_CUDA_DENSE_TC_MIN 4096"), "DENSE_TC=1 -ub 2048: why-not floor");
        e = common_feature_status_eval(params, 4096, false, kq);
        check(has(e.rows, "[ON   ] DENSE_TC") && e.why_not.empty(), "DENSE_TC=1 -ub 4096 Q4_K dense: ON");
        e = common_feature_status_eval(params, 4096, false, ai4);
        check(has(e.why_not, "DENSE_TC: no dense"), "DENSE_TC=1 on AI4 file (embd lookup + 2.4 GiB output): why-not");
        e = common_feature_status_eval(params, 4096, true, moe);
        check(has(e.why_not, "MoE expert matmuls"), "DENSE_TC=1 on K-quant experts only: why-not names MoE");
        common_feature_census unk; // unreadable tables: no weight verdict, no ON claim
        e = common_feature_status_eval(params, 4096, false, unk);
        check(!has(e.why_not, "DENSE_TC") && has(e.rows, "[SET  ] DENSE_TC"), "unreadable census: SET, no weight-based why-not");
    }
    clear_env();
    set_env("GGML_CUDA_DENSE_TC_MIN", "2048");
    check(has(common_feature_status_eval(params, 4096, false, kq).why_not, "DENSE_TC_MIN is set but"), "MIN without switch");

    clear_env();
    set_env("GGML_CUDA_AIT_F16SLAB", "1");
    check(has(common_feature_status_eval(params, 512, false, ai4).why_not, "AIT_F16SLAB: -ub 512"), "F16SLAB -ub 512: why-not");
    check(has(common_feature_status_eval(params, 2048, false, ai4).rows, "[ON   ] AIT_F16SLAB"), "F16SLAB on AIT4: ON");
    check(has(common_feature_status_eval(params, 2048, false, kq).why_not, "no dense AIT"), "F16SLAB on K-quant: why-not");
    set_env("GGML_CUDA_AIT_F16SLAB", "3");
    check(has(common_feature_status_eval(params, 2048, false, ai4).why_not, "is not 1 or 2"), "F16SLAB=3: why-not");
    set_env("GGML_CUDA_AIT_F16SLAB", "0");
    check(common_feature_status_eval(params, 2048, false, ai4).why_not.empty(), "F16SLAB=0: plain OFF");

    clear_env();
    set_env("LLAMA_LSA_MAP", "/nonexistent/map.gguf");
    set_env("LLAMA_LSA_MODE", "off");
    {
        auto e = common_feature_status_eval(params, 2048, false, kq);
        check(has(e.rows, "[OFF  ] LSA") && !has(e.why_not, "LSA"), "LSA mode off with a preset map: OFF");
    }
    set_env("LLAMA_LSA_MODE", "lsa");
    check(has(common_feature_status_eval(params, 2048, false, kq).why_not, "not a readable file"), "LSA missing map file");
    set_env("LLAMA_LSA_MODE", "bogus");
    check(has(common_feature_status_eval(params, 2048, false, kq).why_not, "unknown LLAMA_LSA_MODE"), "LSA unknown mode");
    set_env("LLAMA_LSA_MAP", nullptr);
    set_env("LLAMA_LSA_MODE", "oracle");
    check(has(common_feature_status_eval(params, 2048, false, kq).rows, "[ON   ] LSA"), "LSA oracle runs mapless");
    set_env("LLAMA_LSA_MODE", "lsa");
    check(has(common_feature_status_eval(params, 2048, false, kq).why_not, "needs a map"), "LSA lsa without map");

    clear_env();
    set_env("GGML_CUDA_TC_RATE_PROBE", "-1");
    check(has(common_feature_status_eval(params, 2048, false, kq).rows, "[OFF  ] TC unlock"), "TC probe <= 0: not run");

    // preset / prompt cache / mode bias rows and the opt-out switch
    clear_env();
    {
        common_params p;
        auto e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[OFF  ] preset") && has(e.rows, "[N/A  ] prompt cache"),
              "no preset: OFF row; non-server: prompt cache N/A");
        check(!has(e.rows, "mode bias"), "no drafter: no mode-bias row");
        p.card_preset       = "24dense";
        p.card_preset_flags = " --fit-target 1024 --cache-type-k q8_0";
        p.cache_ram_mib     = 0;
        p.cache_disk        = false;
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[ON   ] preset       24dense") && has(e.rows, "defaults it set: --fit-target 1024 --cache-type-k q8_0"),
              "preset row names the preset and the flags it set");
        check(has(e.rows, "[N/A  ] prompt cache") && has(e.rows, "llama-server only"), "non-server binary: prompt cache N/A");
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[OFF  ] mode bias") && has(e.rows, "exact accept"), "MTP, spec_lossy off: mode bias OFF");
        p.sampling.spec_lossy = true;
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[ON   ] mode bias") && has(e.rows, "kappa"), "MTP, spec_lossy on: mode bias ON with kappa");
    }
    // prompt cache row: what the server builds (M2)
    {
        common_feature_extra srv;
        srv.server = true;
        common_params p; // defaults: --cache-ram auto, disk tier on
        auto e = common_feature_status_eval(p, 2048, false, kq, srv);
        check(has(e.rows, "[ON   ] prompt cache") && has(e.rows, "requested: RAM tier auto-sized") && has(e.rows, "disk tier 16384 MiB"),
              "server, defaults: ON, requested, sizes final in the server");
        p.cache_ram_mib = 0; // disk tier at its default (on) must not make the row ON
        e = common_feature_status_eval(p, 2048, false, kq, srv);
        check(has(e.rows, "[OFF  ] prompt cache") && has(e.rows, "needs the RAM tier") && !has(e.rows, "disk tier 16384"),
              "server, --cache-ram 0 + default disk tier: OFF, disk tier needs the RAM tier");
        p.cache_ram_mib = 4096;
        p.kv_stream_arena_mib = 512;
        e = common_feature_status_eval(p, 2048, false, kq, srv);
        check(has(e.rows, "[OFF  ] prompt cache") && has(e.rows, "--kv-stream-arena-mib"), "server, KV stream arena: OFF");
        p.kv_stream_arena_mib = 0;
        srv.decision_model = true;
        p.cache_ram_explicit = true;
        e = common_feature_status_eval(p, 2048, false, kq, srv);
        check(has(e.rows, "[ON   ] prompt cache"), "decision model with --cache-ram given stays ON");
        p.cache_ram_explicit = false;
        e = common_feature_status_eval(p, 2048, false, kq, srv);
        check(has(e.rows, "[OFF  ] prompt cache") && has(e.rows, "decision model"), "decision model without explicit --cache-ram: OFF");
        common_params emb;
        emb.embedding = true;
        e = common_feature_status_eval(emb, 2048, false, kq);
        check(has(e.rows, "[N/A  ] ub ladder"), "embedding run: ub ladder N/A");
        common_params df;
        df.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        df.speculative.auto_qwen4_dflash2 = true;
        e = common_feature_status_eval(df, 2048, false, kq);
        check(has(e.rows, "may fall back to built-in MTP"), "auto DFlash2 drafter: row warns about the server fallback");
    }

    // M1: no row or WHY-NOT text may carry another log line's marker, or the gates' greps match the features block.
    // Markers collected from the engage greps of the gate scripts (wq/W-REC-6/jobs/gate-u3fp16.sh ENG, wq/tq/tw/TW-08U0.sh,
    // tq/h/tomeas*.sh, the ENGAGE_B / tw_engaged patterns of the other TW-* gates) that name features this block covers.
    {
        static const char * const k_markers[] = {
            "AITF16SLAB", "FP32-acc", "FP16-acc", "ENGAGED", "[DENSE_TC]", "TC_RATE", "[moe-cache]", "engaged path", "lean prompt", "FYI: mode-biased",
            "[KVTAIL]", "[RUNG]", "[UBLOAN]", "[PLOAN]", "[ELASTICKV]", "MTSPLIT", "LSA STAGE", "DSpark draft context", "CONF_STOP",
            "fit counts", "ceiling changes", "AUTOFUSE", "GRAPH_OPT", "VGRAPH", "[CKPTASYNC]", "[I8QK]", "[Q8TC",
        };
        std::vector<std::string> all;
        auto collect = [&](const common_feature_eval & e) {
            for (const auto & r : e.rows) {
                // drop the "  [STATE] " tag; every other bracket tag in the text would be another line's marker
                const size_t b = r.find("] ");
                all.push_back(b == std::string::npos ? r : r.substr(b + 2));
            }
            for (const auto & w : e.why_not) {
                const std::string t = "[FEATURE-WHY-NOT] ";
                all.push_back(w.compare(0, t.size(), t) == 0 ? w.substr(t.size()) : w);
            }
        };
        common_feature_extra srv;
        srv.server = true;
        const char * dtc[]  = { nullptr, "1", "-1" };
        const char * f16[]  = { nullptr, "1", "2", "3" };
        const char * rate[] = { nullptr, "1" };
        for (const char * a : dtc) for (const char * b : f16) for (const char * c : rate) for (uint32_t ub : { 256u, 2048u, 4096u }) {
            clear_env();
            set_env("GGML_CUDA_DENSE_TC", a);
            set_env("GGML_CUDA_AIT_F16SLAB", b);
            set_env("GGML_CUDA_TC_RATE_PROBE", c);
            common_params p;
            p.card_preset = "24dense";
            p.card_preset_flags = " --fit-target 1024";
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            p.sampling.spec_lossy = true;
            for (const common_feature_census * cc : { &kq, &ai4, &moe }) {
                collect(common_feature_status_eval(p, ub, cc == &moe, *cc, srv));
            }
        }
        clear_env();
        set_env("GGML_CUDA_DENSE_TC_MIN", "2048");
        set_env("GGML_CUDA_AIT_F16SLAB_MIN_N", "512");
        collect(common_feature_status_eval(params, 4096, true, moe, srv));
        for (const char * m : { "lsa", "oracle", "bogus" }) {
            set_env("LLAMA_LSA_MODE", m);
            collect(common_feature_status_eval(params, 2048, false, kq, srv));
        }
        clear_env();
        common_params mc;
        mc.moe_cache_size = 1024 * 1024 * 1024;
        collect(common_feature_status_eval(mc, 2048, true, moe, srv));
        mc.moe_cache_size = 0;
        collect(common_feature_status_eval(mc, 2048, true, moe, srv));

        int bad = 0;
        for (const auto & t : all) {
            for (const char * m : k_markers) {
                if (t.find(m) != std::string::npos) {
                    printf("     marker '%s' in: %s\n", m, t.c_str());
                    ++bad;
                }
            }
            if (t.find('[') != std::string::npos || strcasestr_compat(t, "engage")) {
                printf("     bracket tag or 'engage' in: %s\n", t.c_str());
                ++bad;
            }
        }
        check(bad == 0 && all.size() > 100, "no row or why-not text carries a gate marker, a bracket tag or 'engage'");
    }
    clear_env();

    check(common_feature_status_enabled(), "LLAMA_LOG_FEATURES unset: block on by default");
    for (const char * off : { "0", "off", "false", "no", "OFF", "False", "NO" }) {
        set_env("LLAMA_LOG_FEATURES", off);
        check(!common_feature_status_enabled(), "LLAMA_LOG_FEATURES opt-out value silences the block");
    }
    set_env("LLAMA_LOG_FEATURES", "1");
    check(common_feature_status_enabled(), "LLAMA_LOG_FEATURES=1 stays on");
    clear_env();

    printf("%s (%d failed)\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 1 : 0;
}
