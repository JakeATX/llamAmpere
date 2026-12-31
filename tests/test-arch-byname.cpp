// fork V1-GENERIC: what every architecture of the defaults tables resolves to. CPU only: GGUF headers without weights.
// No argument: checks the day-0 rules (LLAMA_ARCH_BYNAME, the structural drafter, the structural switches, the small-card field).
// "dump <dir>": prints the settings of every architecture, one process per case, to diff two builds (old against new) without a card.
#include "arch-defaults.h"
#include "common.h"
#include "ggml-defaults.h"
#include "preset-auto.h"
#include "spec-defaults.h"
#include "speculative.h"
#include "gguf.h"
#include "ggml.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;

static int n_fail = 0;
#define CHECK(x, what) do { if (!(x)) { n_fail++; printf("FAIL %s: %s (line %d)\n", std::string(what).c_str(), #x, __LINE__); } } while (0)

static std::map<std::string, std::string> env_now() {
    std::map<std::string, std::string> m;
    for (char ** e = environ; *e; ++e) {
        const std::string s = *e;
        if (s.rfind("LLAMA_", 0) == 0 || s.rfind("GGML_", 0) == 0) {
            m[s.substr(0, s.find('='))] = s.substr(s.find('=') + 1);
        }
    }
    return m;
}

// a header with every structure tag (experts, recurrent, hyper-connections, sparse indexer) and one MTP layer
static std::string write_header(const std::string & dir, const std::string & arch) {
    std::filesystem::create_directories(dir);
    gguf_context * g = gguf_init_empty();
    int32_t n_layer = 0, n_embd = 0; // the row's measured shape, so that shape-bound values apply
    std::string row_name;
    if (!common_arch_shape(arch, n_layer, n_embd, row_name)) {
        n_layer = 3;
        n_embd  = 64;
    }
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    for (const auto & kv : std::vector<std::pair<const char *, uint32_t>>{ {"block_count", (uint32_t) n_layer + 1}, {"embedding_length", (uint32_t) n_embd},
            {"context_length", 262144}, {"nextn_predict_layers", 1}, {"expert_count", 64}, {"ssm.state_size", 16},
            {"hyper_connection.count", 4}, {"attention.indexer.top_k", 512}, {"attention.key_length", 256},
            {"attention.value_length", 256}, {"attention.head_count_kv", 4} }) {
        gguf_set_val_u32(g, (arch + "." + kv.first).c_str(), kv.second);
    }
    const std::string path = dir + "/" + arch + ".gguf";
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    return path;
}

static void dump_case(const std::string & dir, const std::string & arch, int np, size_t mib) {
    const std::string path = write_header(dir + "/" + arch, arch);
    common_arch_test_set_gpu_mib(mib);
    common_params params;
    params.model.path = path;
    params.n_parallel = np;
    common_arch_spec_default row;
    if (common_arch_spec_default_get(arch, row) && !row.model.empty()) {
        std::ofstream(dir + "/" + arch + "/" + row.model) << "x"; // the drafter beside the model
    }
    for (const auto & d : common_arch_base_decide(params, true, true)) {
        if (d.blocked.empty()) {
            printf("base %s=%s\n", d.env.c_str(), d.value.c_str());
        }
    }
    const auto before = env_now();
    common_arch_defaults_apply(params);
    common_speculative_apply_model_default(params, nullptr);
    for (const auto & kv : env_now()) {
        if (!before.count(kv.first) || before.at(kv.first) != kv.second) {
            printf("env %s=%s\n", kv.first.c_str(), kv.second.c_str());
        }
    }
    bool needs_ctx = false;
    printf("ub %u %d batch %d fit %d\n", (unsigned) common_arch_ub_ceiling_24g(arch, &needs_ctx), (int) needs_ctx,
            (int) common_arch_batch_24g(arch), (int) common_arch_fit_target_mib(arch));
    const auto & s = params.speculative;
    printf("spec types");
    for (const auto t : s.types) {
        printf(" %s", common_speculative_type_to_str(t).c_str());
    }
    printf(" n_max %d n_min %d p_min %g vocab %s file %s ngl %d ubd %d kv %d/%d auto %d%d copy_first %d\n", s.draft.n_max,
            s.draft.n_min_adaptive, (double) s.draft.p_min, s.draft.vocab_map.c_str(),
            std::filesystem::path(s.draft.mparams.path).filename().string().c_str(), s.draft.n_gpu_layers, s.draft.n_ubatch,
            (int) s.draft.cache_type_k, (int) s.draft.cache_type_v, (int) s.auto_family_default, (int) s.auto_file_default,
            s.copy_first);
    common_card_preset_auto_input in;
    in.arch = arch;
    std::string name;
    common_arch_shape(arch, in.n_layer, in.n_embd, name);
    for (const size_t card : { (size_t) 8192, (size_t) 10240, (size_t) 12288, (size_t) 24576 }) {
        in.gpu_mib = { card };
        std::string why;
        printf("small_moe %zu '%s'\n", card, common_card_preset_small_moe(in, why).c_str());
    }
}

static std::vector<std::string> dump_archs() {
    std::vector<std::string> a = common_arch_table_names();
    for (const char * x : { "qwen35", "qwen4exp", "qwen35moe", "nemochonk" }) { // the drafter rows
        bool found = false;
        for (const auto & y : a) {
            found = found || y == x;
        }
        if (!found) {
            a.push_back(x);
        }
    }
    return a;
}

static int dump(const std::string & dir) {
    const std::vector<std::vector<std::pair<const char *, const char *>>> modes = {
        {}, { {"LLAMA_DEFAULTS", "legacy"} }, { {"LLAMA_ARCH_DEFAULTS", "0"} }, { {"LLAMA_BASE_FAST", "1"} },
    };
    for (const auto & arch : dump_archs()) {
        for (const auto & mode : modes) {
            for (const int np : { 1, 4 }) {
                for (const size_t mib : { (size_t) 24576, (size_t) 10240 }) {
                    std::string tag = arch + " np" + std::to_string(np) + " " + std::to_string(mib);
                    for (const auto & kv : mode) {
                        tag += std::string(" ") + kv.first + "=" + kv.second;
                    }
                    printf("== %s\n", tag.c_str());
                    fflush(stdout);
                    const pid_t pid = fork(); // the appliers run once per process
                    if (pid == 0) {
                        for (const auto & kv : mode) {
                            setenv(kv.first, kv.second, 1);
                        }
                        dump_case(dir, arch, np, mib);
                        fflush(stdout);
                        _exit(0);
                    }
                    int status = 0;
                    waitpid(pid, &status, 0);
                    if (status != 0) {
                        printf("CASE FAILED %d\n", status);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    for (const auto & kv : env_now()) {
        unsetenv(kv.first.c_str());
    }
    if (argc == 3 && std::string(argv[1]) == "dump") {
        return dump(argv[2]);
    }
    const std::string dir = (std::filesystem::temp_directory_path() / ("arch-byname-" + std::to_string(getpid()))).string();
    common_arch_test_set_gpu_mib(24576);

    // known names keep their rows
    CHECK(llama_arch_byname(), "default");
    CHECK(common_arch_small_card_auto("inkling2") && common_arch_small_card_auto("inkling2_loop"), "small card rows");
    CHECK(!common_arch_small_card_auto("qwen35moe") && !common_arch_small_card_auto("day0-x"), "no other small card row");
    const auto * q = common_speculative_family_default_find("qwen35", 1);
    CHECK(q && q->n_max == 4 && q->n_min_adaptive == 3, "qwen35 keeps its depth");

    // a new model with draft layers drafts, without any switch; no draft layers, no MTP graph or legacy: no drafter
    const auto * d = common_speculative_family_default_find("step35", 1);
    CHECK(d && d->n_max == 3 && d->n_min_adaptive == 2, "structural drafter");
    CHECK(!common_speculative_family_default_find("step35", 0) && !common_speculative_family_default_find("llama", 1), "no head");

    // only as many MTP blocks as the builder takes: one, unless it says it indexes several heads
    for (const char * a : { "glm4moe", "deepseek2", "qwen3next", "mellum2" }) {
        CHECK(!common_speculative_family_default_find(a, 2), a);
    }
    for (const char * a : { "mimo2", "step35" }) {
        CHECK(common_speculative_family_default_find(a, 2), a);
    }
    CHECK(!llama_arch_has_mtp_graph("deepseek41"), "no graph, not declared");

    // room is judged card by card, not as a sum; a card that holds nothing does not count
    CHECK(common_speculative_cards_hold({ { 10, 2, 20 }, { 10, 2, 20 } }), "both have room");
    CHECK(!common_speculative_cards_hold({ { 5, 2, 30 }, { 20, 2, 10 } }), "one is over, the sum passes");
    CHECK(common_speculative_cards_hold({ { 10, 2, 20 }, { 0, 2, 0 } }), "idle card");
    CHECK(!common_speculative_cards_hold({}), "no card");

    // a dropped default leaves nothing behind that sizes a context
    common_params_speculative ds;
    ds.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
    ds.auto_family_default = ds.auto_base_default = true;
    common_speculative_drop_default(ds);
    CHECK(ds.types == std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE }, "types");
    CHECK(!ds.auto_family_default && !ds.auto_base_default && ds.default_dropped, "flags");

    // the exact switches of the by-name runtime table come by structure
    common_params p;
    p.model.path = write_header(dir, "day0-all");
    setenv("LLAMA_BASE_FAST", "1", 1);
    std::map<std::string, std::string> got;
    for (const auto & e : common_arch_base_decide(p, true, true)) {
        if (e.blocked.empty()) {
            got[e.env] = e.value;
        }
    }
    for (const char * e : { "GGML_CUDA_CONCAT_TILE", "GGML_CUDA_NORM_CAST", "GGML_CUDA_LID_EXACT", "GGML_CUDA_GDN_R16",
            "LLAMA_HC_BF16_ONCE", "LLAMA_QSA_POOL_COMPACT", "GGML_CUDA_KQ_ROWS" }) {
        CHECK(got.count(e), e);
    }
    CHECK(got["GGML_CUDA_FA_SPARSE_G16"] == "4", "value");
    CHECK(!got.count("GGML_CUDA_TOPK_AMPERE") && !got.count("GGML_CUDA_KQ_TC"), "not exact: left out");
    unsetenv("LLAMA_BASE_FAST");

    // LLAMA_ARCH_BYNAME=0: no rows, the general drafter for known names
    setenv("LLAMA_ARCH_BYNAME", "0", 1);
    CHECK(!llama_arch_byname(), "off");
    CHECK(!common_arch_small_card_auto("inkling2"), "small card off");
    common_arch_spec_default row;
    CHECK(!common_arch_spec_default_get("gemma4", row), "file drafter off");
    q = common_speculative_family_default_find("qwen35", 1);
    CHECK(q && q->n_max == 3 && q->n_min_adaptive == 2, "general depth");
    bool nc = false;
    CHECK(common_arch_family_of_header(nullptr, "day0-all") == "day0-all", "no twin");
    CHECK(common_arch_batch_24g("inkling2") == 0 && common_arch_fit_target_mib("inkling2") == 0 && !nc, "row numbers off");
    setenv("LLAMA_DEFAULTS", "legacy", 1);
    if (ggml_defaults_legacy()) {
        CHECK(!common_speculative_family_default_find("step35", 1), "legacy");
    }

    std::filesystem::remove_all(dir);
    printf("%s: %d failures\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 1 : 0;
}
