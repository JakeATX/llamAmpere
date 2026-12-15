// fork (FEATLOG): feature status / FEATURE-WHY-NOT decision table (pure CPU, no model)

#include "feature-status.h"

#include "gguf.h"
#include "llama.h"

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

int main(int argc, char ** argv) {
    if (argc > 1) { // optional: census of a real model (split or not), e.g. a Flash-Next 2-file split
        const common_feature_census c = common_feature_read_census(argv[1]);
        printf("census %s: ok=%d tensors=%zu\n", argv[1], c.ok ? 1 : 0, c.tensors.size());
        return c.ok ? 0 : 1;
    }
    test_split_reader();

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
        check(has(e.rows, "[OFF  ] preset") && has(e.rows, "[ON   ] prompt cache") && has(e.rows, "RAM tier auto-sized"),
              "no preset: OFF row; default prompt cache: auto RAM tier");
        check(!has(e.rows, "mode bias"), "no drafter: no mode-bias row");
        p.card_preset       = "24dense";
        p.card_preset_flags = " --fit-target 1024 --cache-type-k q8_0";
        p.cache_ram_mib     = 0;
        p.cache_disk        = false;
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[ON   ] preset      24dense") && has(e.rows, "defaults it set: --fit-target 1024 --cache-type-k q8_0"),
              "preset row names the preset and the flags it set");
        check(has(e.rows, "[OFF  ] prompt cache"), "RAM 0 + disk off: prompt cache OFF");
        p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[OFF  ] mode bias") && has(e.rows, "exact accept"), "MTP, spec_lossy off: mode bias OFF");
        p.sampling.spec_lossy = true;
        e = common_feature_status_eval(p, 2048, false, kq);
        check(has(e.rows, "[ON   ] mode bias") && has(e.rows, "kappa 3.00"), "MTP, spec_lossy on: mode bias ON with kappa");
    }
    check(common_feature_status_enabled(), "LLAMA_LOG_FEATURES unset: block on by default");
    for (const char * off : { "0", "off", "false", "no" }) {
        set_env("LLAMA_LOG_FEATURES", off);
        check(!common_feature_status_enabled(), "LLAMA_LOG_FEATURES opt-out value silences the block");
    }
    set_env("LLAMA_LOG_FEATURES", "1");
    check(common_feature_status_enabled(), "LLAMA_LOG_FEATURES=1 stays on");
    clear_env();

    printf("%s (%d failed)\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 1 : 0;
}
