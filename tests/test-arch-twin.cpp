// fork V1-GENERIC: an architecture without a defaults row resolves to the same defaults as the known model with its structure.
// CPU only: writes small GGUF headers (metadata and tensor names, no model) and compares what the tables resolve.
#include "../src/llama-impl.h"
#include "arch-defaults.h"
#include "spec-pipestop.h"
#include "ggml-defaults.h"
#include "common.h"
#include "spec-defaults.h"
#include "speculative.h"
#include "gguf.h"
#include "ggml.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <map>
#include <string>
#include <vector>

#ifndef _WIN32
extern char ** environ;
#endif

static int n_fail = 0;
#define CHECK(x, what) do { if (!(x)) { n_fail++; printf("FAIL %s: %s (line %d)\n", std::string(what).c_str(), #x, __LINE__); } } while (0)

struct shape {
    const char * twin;
    std::vector<std::pair<const char *, uint32_t>> kv;
    std::vector<const char *> tensors;
};

static const std::vector<shape> shapes = {
    { "qwen35",   {{"ssm.state_size", 16}, {"nextn_predict_layers", 1}, {"expert_count", 0}}, {"ssm_beta", "attn_q"} },
    { "qwen35moe",{{"ssm.state_size", 16}, {"nextn_predict_layers", 1}, {"expert_count", 256}}, {"ssm_ba", "ffn_gate_exps"} },
    { "qwen4exp", {{"ssm.state_size", 16}, {"nextn_predict_layers", 1}, {"expert_count", 256}, {"hyper_connection.count", 4},
                   {"attention.indexer.top_k", 2048}, {"attention.compress_ratios", 4}, {"ple.layers", 1}}, {"ssm_beta", "hc_attn_down"} },
    { "nemochonk",{{"ssm.state_size", 16}, {"nextn_predict_layers", 1}, {"expert_count", 128}, {"hyper_connection.count", 3},
                   {"attention.indexer.top_k", 512}, {"moe_latent_size", 1024}}, {"ssm_beta", "hc_attn_mix"} },
    { "inkling2", {{"attention.relative_length", 64}, {"attn_res.block_size", 4}, {"expert_count", 64}, {"attention.sliding_window", 512}}, {"attn_rel"} },
    { "nanbeige", {{"num_loops", 2}}, {"attn_norm", "attn_output", "ffn_norm", "ffn_gate"} },
    { "muse-glimmer", {{"attention.sliding_window", 1024}, {"logit_scale", 1}, {"rope.freq_base_swa", 10000}}, {"post_attention_norm"} },
};

// stands in for llama_draft_list_known(): a header marked `vocab` has a tokenizer with a list, "none" has none, a file is one
static bool test_draft_list(const gguf_context * meta, const char * vocab_map, bool by_tokenizer) {
    const std::string v = vocab_map;
    if (v == "none" || v.empty()) {
        return false;
    }
    return v.rfind("auto", 0) != 0 || (by_tokenizer && gguf_find_key(meta, "test.word_list") >= 0);
}

// vocab: the header counts as one whose tokenizer the binary has a draft word list for
static std::string write_header(const std::string & arch, const shape & s, uint32_t n_block = 4, uint32_t n_embd = 64,
        bool vocab = false) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_u32(g, (arch + ".block_count").c_str(), n_block);
    gguf_set_val_u32(g, (arch + ".embedding_length").c_str(), n_embd);
    gguf_set_val_u32(g, (arch + ".context_length").c_str(), 262144);
    gguf_set_val_u32(g, (arch + ".attention.key_length").c_str(), 256);
    gguf_set_val_u32(g, (arch + ".attention.head_count_kv").c_str(), 4);
    for (const auto & kv : s.kv) {
        gguf_set_val_u32(g, (arch + "." + kv.first).c_str(), kv.second);
    }
    if (vocab) {
        gguf_set_val_u32(g, "test.word_list", 1); // read by test_draft_list()
    }
    ggml_context * ctx = ggml_init({ 1u << 20, nullptr, false });
    for (const char * t : s.tensors) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        memset(x->data, 0, ggml_nbytes(x));
        ggml_set_name(x, ((std::strncmp(t, "blk.", 4) ? std::string("blk.0.") + t : t) + ".weight").c_str());
        gguf_add_tensor(g, x);
    }
    const std::string path = (std::filesystem::temp_directory_path() / ("arch-twin-" + arch + ".gguf")).string();
    gguf_write_to_file(g, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(g);
    return path;
}

static std::map<std::string, std::string> env_now() {
    std::map<std::string, std::string> m;
#ifndef _WIN32
    for (char ** e = environ; *e; ++e) {
        const std::string s = *e;
        if (s.rfind("LLAMA_", 0) != 0 && s.rfind("GGML_", 0) != 0) {
            continue; // not ours: the CPU backend sets KMP_BLOCKTIME once, at its first use
        }
        m[s.substr(0, s.find('='))] = s.substr(s.find('=') + 1);
    }
#endif
    return m;
}

// everything the tables decide for a file: the env they set, ub ceiling, batch, fit target, MTP drafter row
static std::map<std::string, std::string> resolve(const std::string & path, int n_parallel, size_t gpu_mib) {
    common_arch_test_set_gpu_mib(gpu_mib);
    common_params params;
    params.model.path = path;
    params.n_parallel = n_parallel;
    const auto before = env_now();
    common_arch_defaults_rearm();
    common_arch_defaults_apply(params);
    std::map<std::string, std::string> out;
    for (const auto & kv : env_now()) {
        auto it = before.find(kv.first);
        if (it == before.end() || it->second != kv.second) {
            out[kv.first] = kv.second;
#ifndef _WIN32
            unsetenv(kv.first.c_str());
#endif
        }
    }
    const std::string fam = common_arch_memory_of_model(path);
    bool needs_ctx = false;
    out["ub"]    = std::to_string(common_arch_ub_ceiling_24g(fam, &needs_ctx)) + (needs_ctx ? " needs -c" : "");
    out["batch"] = std::to_string(common_arch_batch_24g(fam));
    out["fit"]   = std::to_string(common_arch_fit_target_mib(fam));
    const auto * d = common_speculative_family_default_find(fam, common_get_gguf_info(path).n_layer_nextn);
    out["mtp"]   = d ? common_speculative_type_to_str(d->type) + " n_max " + std::to_string(d->n_max) + " map " + d->vocab_map : "none";
    common_arch_spec_default row;
    out["drafter file"] = common_arch_spec_default_get(fam, row) ? row.type + " " + row.model : "none";
    return out;
}

int main() {
    common_arch_test_set_draft_list(test_draft_list);
    // known architectures: nothing moves
    for (const std::string & a : common_arch_table_names()) {
        CHECK(llama_arch_graph_family(a) == a, a);
    }
    for (llm_arch a : llm_arch_all()) {
        const std::string name = llm_arch_name(a);
        CHECK(a == LLM_ARCH_UNKNOWN || llama_arch_graph_family(name) == name, name);
    }
    CHECK(llama_arch_graph_family("no-such-arch").empty(), "unknown name");
    // the builders that declare an MTP graph
    std::set<std::string> mtp;
    for (llm_arch a : llm_arch_all()) {
        if (llama_arch_has_mtp_graph(llm_arch_name(a))) { mtp.insert(llm_arch_name(a)); }
    }
    CHECK(mtp.size() == 19 && mtp.count("qwen35") && !mtp.count("deepseek41") && !mtp.count("mistral4") && !mtp.count("clef"),
            std::to_string(mtp.size()));

    size_t n_env = 0;
    for (const auto & s : shapes) {
        // at the row's measured shape a twin takes everything; a row without a shape hands its twin the switches only
        int32_t n_layer = 0, n_embd = 0;
        std::string row_name;
        const bool shaped = common_arch_shape(s.twin, n_layer, n_embd, row_name);
        uint32_t nextn = 0;
        for (const auto & kv : s.kv) { nextn = std::string(kv.first) == "nextn_predict_layers" ? kv.second : nextn; }
        const uint32_t blocks = shaped ? (uint32_t) n_layer + nextn : 4, width = shaped ? (uint32_t) n_embd : 64;
        const std::string known = write_header(s.twin, s, blocks, width);
        const std::string fresh = write_header(std::string("day0-") + s.twin, s, blocks, width);
        CHECK(common_get_gguf_info(known).family == s.twin, s.twin);
        CHECK(common_get_gguf_info(fresh).arch == std::string("day0-") + s.twin, s.twin);
        CHECK(common_get_gguf_info(fresh).family == s.twin, s.twin);
        for (int np : { 1, 4 }) {
            for (size_t mib : { (size_t) 24576, (size_t) 10240 }) {
                auto a = resolve(known, np, mib);
                auto b = resolve(fresh, np, mib);
                if (!shaped) {
                    for (const char * k : { "ub", "batch", "fit", "mtp", "drafter file" }) { a.erase(k); b.erase(k); }
                }
                CHECK(a == b, std::string(s.twin) + " np " + std::to_string(np) + " MiB " + std::to_string(mib));
                for (const auto & kv : a) { if (!b.count(kv.first) || b.at(kv.first) != kv.second) { printf("  only known: %s=%s\n", kv.first.c_str(), kv.second.c_str()); } }
                for (const auto & kv : b) { if (!a.count(kv.first) || a.at(kv.first) != kv.second) { printf("  only twin:  %s=%s\n", kv.first.c_str(), kv.second.c_str()); } }
                n_env += a.size();
                if (np == 1 && mib == 24576) {
                    printf("%-13s %zu settings, %s\n", s.twin, a.size(), shaped ? "shape-matched" : "switches only");
                }
            }
        }
        // a name the library builds with its own graph never takes a twin; the same builder does
        gguf_context * g = llama_model_load_metadata(fresh.c_str());
        const std::string own = std::string("day0-") + s.twin, same = s.twin, other = "llama";
        CHECK(common_arch_family_of_header(g, own, &own)   == own, s.twin);
        CHECK(common_arch_family_of_header(g, own, &same)  == same, s.twin);
        CHECK(common_arch_family_of_header(g, own, &other) == own, s.twin);
#ifndef _WIN32
        setenv("LLAMA_ARCH_TWIN", "0", 1);
        CHECK(common_arch_family_of_header(g, own, &same) == own, s.twin);
        unsetenv("LLAMA_ARCH_TWIN");
#endif
        gguf_free(g);
        // another size: switches only
        const std::string big = write_header(std::string("day0b-") + s.twin, s, blocks * 2, width * 2);
        CHECK(common_get_gguf_info(big).family == s.twin, s.twin);
        CHECK(common_arch_memory_of_model(big) == std::string("day0b-") + s.twin, s.twin);
        std::filesystem::remove(big);
        std::filesystem::remove(known);
        std::filesystem::remove(fresh);
    }
    // the library's own lookup: no list for the test tokenizer of the repo; "none" is none; a map file is a list
    {
        const auto file = std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-qwen35.gguf";
        gguf_context * v = llama_model_load_metadata(file.string().c_str());
        CHECK(v != nullptr, file.string());
        CHECK(!llama_draft_list_known(v, "auto", true) && !llama_draft_list_known(v, "auto:rm24h", true), "no list");
        CHECK(!llama_draft_list_known(v, "none", true) && llama_draft_list_known(v, "my.map", false), "none and a file");
        gguf_free(v);
    }
    // a plain dense model has no twin
    const std::string plain = write_header("day0-plain", { "", {}, {"attn_q"} });
    CHECK(common_get_gguf_info(plain).family == "day0-plain", "plain");
    std::filesystem::remove(plain);
#ifndef _WIN32
    // the base set: made-up plain dense, MoE and hybrid headers that match no row
    const std::vector<std::pair<const char *, shape>> made_up = {
        { "day0-dense",  { "", {}, {"attn_q"} } },
        { "day0-moe",    { "", {{"expert_count", 64}}, {"attn_q", "ffn_gate_exps"} } },
        { "day0-hybrid", { "", {{"ssm.state_size", 16}, {"expert_count", 64}}, {"attn_q", "ssm_x_proj"} } },
    };
    unsetenv("LLAMA_BASE_FAST");
    CHECK(common_speculative_family_default_find("step35", 1) != nullptr, "the structural MTP drafter needs no switch");
    setenv("LLAMA_BASE_FAST", "1", 1);
    size_t n80 = 0, n86 = 0;
    for (const auto & [name, s] : made_up) {
        const std::string path = write_header(name, s);
        const std::string fam = common_get_gguf_info(path).family;
        CHECK(fam == name, name);
        common_params params;
        params.model.path = path;
        n80 = common_arch_base_decide(params, true, false).size();
        n86 = common_arch_base_decide(params, true, true).size();
        CHECK(n80 > 0 && n86 == n80, name);
        CHECK(common_arch_base_decide(params, false, false).empty(), name);
        std::filesystem::remove(path);
    }
    // which base entries are set, vetoed or blocked, and why: made-up structures and every row (one slot, 24 GB, sm_86)
    {
        std::vector<std::pair<std::string, shape>> cases = {
            { "day0-dense",        { "", {}, {"attn_q"} } },
            { "day0-moe",          { "", {{"expert_count", 64}}, {"attn_q", "ffn_gate_exps"} } },
            { "day0-window",       { "", {{"attention.sliding_window", 512}}, {"attn_q"} } },
            { "day0-dense-hybrid", { "", {{"ssm.state_size", 16}}, {"attn_q", "ssm_x_proj"} } },
            { "day0-moe-hybrid",   { "", {{"ssm.state_size", 16}, {"expert_count", 64}}, {"attn_q", "ssm_x_proj"} } },
            { "day0-latent",       { "", {{"expert_count", 64}, {"moe_latent_size", 512}}, {"attn_q", "ffn_latent_down"} } },
        };
        for (const auto & sh : shapes) {
            cases.emplace_back(sh.twin, sh);
        }
        cases.emplace_back("gemma4", shape{ "", {{"attention.sliding_window", 1024}}, {"attn_q"} });
        common_arch_test_set_gpu_mib(24576);
        for (const auto & [name, sh] : cases) {
            const std::string path = write_header(name, sh);
            common_params params;
            params.model.path = path;
            std::map<std::string, std::vector<std::string>> by_reason;
            for (const auto & d : common_arch_base_decide(params, true, true)) {
                by_reason[d.blocked.empty() ? "set" : d.blocked].push_back(d.env);
            }
            printf("== %s\n", name.c_str());
            for (const auto & [why, envs] : by_reason) {
                printf("  %s (%zu):", why.c_str(), envs.size());
                for (const auto & e : envs) { printf(" %s", e.c_str()); }
                printf("\n");
            }
            if (name == "nemochonk") { CHECK(by_reason["set"].size() < n86, name); }
            if (name == "muse-glimmer") { CHECK(by_reason["vetoed by the row"].size() == 1, name); }
            std::filesystem::remove(path);
        }
        // the base entries added for the Qwen4 gap: chosen by structure; each CHECK fails without the entry or its condition
        {
            const std::set<std::string> any_moe = { "GGML_CUDA_Q4_AI4_MOE_GLU", "GGML_CUDA_Q4F_MOEGLU_FAST", "GGML_CUDA_ROUTERGATE",
                    "GGML_CUDA_Q4_HC_AIPREP" };
            const std::set<std::string> indexer = { "GGML_CUDA_Q4P_MU", "GGML_CUDA_Q4P_MU_LID_FAST", "GGML_CUDA_Q4_QSA_TOPK_SPLIT" };
            const std::set<std::string> pad = { "LLAMA_NK_KV_PAD", "LLAMA_NK_KV_PAD_MIN" };
            auto set_of = [](const common_params & p) {
                std::set<std::string> r;
                for (const auto & d : common_arch_base_decide(p, true, true)) {
                    if (d.blocked.empty()) { r.insert(d.env); }
                }
                return r;
            };
            auto has = [](const std::set<std::string> & got, const std::set<std::string> & want, bool all) {
                size_t n = 0;
                for (const auto & e : want) { n += got.count(e); }
                return n == (all ? want.size() : 0);
            };
            const std::string sparse = write_header("day0-sparse", { "", {{"expert_count", 64}, {"attention.indexer.top_k", 512}}, {"attn_q"} });
            const std::string window = write_header("day0-window2", { "", {{"attention.sliding_window", 512}}, {"attn_q"} });
            common_arch_test_set_gpu_mib(24576); // Q4P_MU is for 24 GB cards
            common_params p;
            p.model.path = sparse;
            auto got = set_of(p);
            CHECK(has(got, any_moe, true) && has(got, indexer, true) && has(got, pad, true), "sparse structure");
            CHECK(!got.count("GGML_CUDA_Q4F_GDN_NORM") && !got.count("GGML_CUDA_TOPK_AMPERE"), "left out");
            p.n_parallel = 4;
            got = set_of(p);
            CHECK(has(got, pad, false) && has(got, indexer, true), "4 slots: no pad");
            p.n_parallel = 1;
            p.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            got = set_of(p);
            CHECK(has(got, any_moe, false) && has(got, indexer, false) && has(got, pad, false), "tensor split");
            p.split_mode = LLAMA_SPLIT_MODE_LAYER;
            p.model.path = window;
            got = set_of(p);
            CHECK(has(got, indexer, false) && has(got, pad, false), "window, no indexer");
            // a user value wins over the base
            p.model.path = sparse;
            setenv("GGML_CUDA_ROUTERGATE", "0", 1);
            common_arch_base_apply(p, true, true);
            CHECK(std::string(getenv("GGML_CUDA_ROUTERGATE")) == "0", "user value");
            CHECK(getenv("LLAMA_NK_KV_PAD") && std::string(getenv("LLAMA_NK_KV_PAD")) == "4096", "base applied");
            auto clear = [&]() {
                for (const auto & kv : env_now()) {
                    if (kv.first != "LLAMA_BASE_FAST") { unsetenv(kv.first.c_str()); }
                }
            };
            clear();
            // the LLAMA_ alias of a base switch is a user value too, also when it is 0
            setenv("LLAMA_Q4P_MU", "0", 1);
            common_arch_base_apply(p, true, true);
            CHECK(!getenv("GGML_CUDA_Q4P_MU"), "alias beats the base");
            CHECK(!getenv("GGML_CUDA_Q4P_MU_TOPK") && !getenv("GGML_CUDA_Q4P_MU_VGRAPH"), "no companion without it");
            clear();
            // Q4P_MU from the base: no range top-k (other tie order), no extra verify graphs
            common_arch_base_apply(p, true, true);
            CHECK(getenv("GGML_CUDA_Q4P_MU_TOPK") && std::string(getenv("GGML_CUDA_Q4P_MU_TOPK")) == "0", "base: no range top-k");
            CHECK(getenv("GGML_CUDA_Q4P_MU_VGRAPH") && std::string(getenv("GGML_CUDA_Q4P_MU_VGRAPH")) == "0", "base: no vgraph");
            CHECK(getenv("LLAMA_NK_KV_PAD_MIN"), "pad min with the pad");
            clear();
            // LLAMA_NK_KV_PAD_MIN only comes with the base's own LLAMA_NK_KV_PAD
            setenv("LLAMA_NK_KV_PAD", "1024", 1);
            common_arch_base_apply(p, true, true);
            CHECK(!getenv("LLAMA_NK_KV_PAD_MIN"), "no pad min under a user pad");
            clear();
            // a small card keeps its previous behaviour
            common_arch_test_set_gpu_mib(8192);
            got = set_of(p);
            CHECK(!got.count("GGML_CUDA_Q4P_MU") && !got.count("GGML_CUDA_Q4P_MU_LID_FAST") &&
                  !got.count("GGML_CUDA_Q4P_MU_VGRAPH"), "small card: no Q4P_MU");
            common_arch_test_set_gpu_mib(24576);
            // the drafter's part of the Qwen4 row: only for one in-model next-token layer on an indexer MoE that drafts
            {
                const std::set<std::string> draft = { "LLAMA_Q4S_PIPESTOP", "LLAMA_Q4S_PIPESTOP_SURV",
                        "LLAMA_Q4S_PIPESTOP_NMIN", "LLAMA_Q4S_PIPESTOP_NMAX", "LLAMA_Q4S_WIN", "LLAMA_TOPK_PLAIN",
                        "LLAMA_Q4S_DQ", "LLAMA_MTP_DEVICE_FEEDBACK", "LLAMA_MTP_PIPELINE",
                        "GGML_CUDA_MTP_DRAFT_FAST", "GGML_CUDA_Q4F_MTP_HC", "LLAMA_UB_SMALL_CARD_CAP" };
                const shape full = { "", {{"expert_count", 64}, {"attention.indexer.top_k", 512}, {"nextn_predict_layers", 1}}, {"attn_q"} };
                const std::string drafted = write_header("day0-mtp", full);
                common_params q;
                q.model.path = drafted;
                q.n_ctx = 114688;
                q.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
                CHECK(has(set_of(q), draft, true), "drafter part: set for the shape");
                CHECK(!set_of(q).count("LLAMA_DRAFT_HEAD_Q4") && !set_of(q).count("LLAMA_DRAFT_HOT_AI"), "no shortlist: no head entries");
                // the same depth for one draft layer without experts, with the values of the dense 27B row
                {
                    const std::set<std::string> depth = { "LLAMA_Q4S_PIPESTOP", "LLAMA_Q4S_PIPESTOP_SURV", "LLAMA_Q4S_PIPESTOP_NMIN",
                            "LLAMA_Q4S_PIPESTOP_NMAX", "LLAMA_Q4S_WIN", "LLAMA_TOPK_PLAIN", "LLAMA_Q4S_DQ" };
                    common_params x = q;
                    x.model.path = write_header("day0-mtp-dense", shape{ "", {{"nextn_predict_layers", 1}}, {"attn_q"} }, 4, 64, true);
                    const std::set<std::string> list = { "LLAMA_DRAFT_LIST_TOKENIZER", "LLAMA_DRAFT_HEAD_Q4", "LLAMA_DRAFT_HOT_AI",
                            "GGML_CUDA_MTP_DRAFT_FAST", "LLAMA_MTP_DEVICE_FEEDBACK", "LLAMA_MTP_PIPELINE" };
                    CHECK(has(set_of(x), list, true), "dense: list and compact head");
                    CHECK(has(set_of(x), depth, true), "dense drafter part: set");
                    // without experts exactly the depth switches of this part, with or without a sparse index
                    const std::string indexed = write_header("day0-mtp-dense-indexed",
                            shape{ "", {{"attention.indexer.top_k", 512}, {"nextn_predict_layers", 1}}, {"attn_q"} }, 4, 64, true);
                    for (const std::string & path : { x.model.path, indexed }) {
                        common_params y = x;
                        y.model.path = path;
                        const auto got = set_of(y);
                        CHECK(has(got, depth, true), "no experts: depth part");
                        for (const auto & e : draft) { CHECK(depth.count(e) || list.count(e) || !got.count(e), "no experts: " + e); }
                    }
                    std::filesystem::remove(indexed);
                    std::map<std::string, std::string> val;
                    for (const auto & d : common_arch_base_decide(x, true, true)) {
                        if (d.blocked.empty()) { val[d.env] = d.value; }
                    }
                    CHECK(val["LLAMA_Q4S_PIPESTOP"] == "0.25" && val["LLAMA_Q4S_PIPESTOP_SURV"] == "0.15" &&
                          val["LLAMA_Q4S_PIPESTOP_NMIN"] == "4" && val["LLAMA_Q4S_PIPESTOP_NMAX"] == "7", "dense values");
                    // the depth only with a word list in use
                    {
                        common_params y = x;
                        y.model.path = write_header("day0-mtp-dense-novocab",
                                shape{ "", {{"nextn_predict_layers", 1}}, {"attn_q"} });
                        CHECK(has(set_of(y), depth, false), "unknown tokenizer: no depth");
                        CHECK(has(set_of(y), list, true), "unknown tokenizer: the head entries stay");
                        std::filesystem::remove(y.model.path);
                        y = x;
                        y.speculative.draft.vocab_map = "none";
                        CHECK(has(set_of(y), depth, false), "--spec-draft-vocab-map none: no depth");
                        y.speculative.draft.vocab_map = "my.map";
                        CHECK(has(set_of(y), depth, true), "the user's map file: depth");
                        setenv("LLAMA_DRAFT_LIST_TOKENIZER", "0", 1);
                        CHECK(has(set_of(x), depth, false), "no list by tokenizer: no depth");
                        unsetenv("LLAMA_DRAFT_LIST_TOKENIZER");
                        // depth off alone: one switch, the list stays
                        clear();
                        setenv("LLAMA_Q4S_PIPESTOP", "0", 1);
                        common_arch_base_apply(x, true, true);
                        CHECK(!getenv("LLAMA_Q4S_WIN") && !getenv("LLAMA_Q4S_DQ") && !getenv("LLAMA_TOPK_PLAIN") &&
                              !getenv("LLAMA_Q4S_PIPESTOP_NMAX"), "LLAMA_Q4S_PIPESTOP=0: the whole depth part off");
                        CHECK(getenv("LLAMA_DRAFT_LIST_TOKENIZER") && getenv("LLAMA_DRAFT_HEAD_Q4"), "the list stays");
                        clear();
                    }
                    x.n_parallel = 4;
                    CHECK(has(set_of(x), depth, false), "dense, several users: none");
                    std::filesystem::remove(x.model.path);
                }
                for (const auto & d : common_arch_base_decide(q, true, true)) {
                    if (!d.blocked.empty()) { continue; }
                    if (d.env == "LLAMA_Q4S_PIPESTOP")      { CHECK(d.value == "0.88", d.value); }
                    if (d.env == "LLAMA_Q4S_PIPESTOP_SURV") { CHECK(d.value == "0.70", d.value); }
                    if (d.env == "LLAMA_Q4S_PIPESTOP_NMIN") { CHECK(d.value == "1", d.value); }
                    if (d.env == "LLAMA_Q4S_PIPESTOP_NMAX") { CHECK(d.value == "7", d.value); }
                    if (d.env == "LLAMA_UB_SMALL_CARD_CAP") { CHECK(d.value == "0", d.value); }
                }
                // the one pre-span snapshot is of a recurrent state: a model without one does not get it
                {
                    CHECK(!set_of(q).count("LLAMA_RTB_GDNSNAP"), "no recurrent state: no snapshot form");
                    shape rec = full;
                    rec.kv.push_back({"ssm.state_size", 16});
                    rec.tensors.push_back("ssm_x_proj");
                    common_params x = q;
                    x.model.path = write_header("day0-mtp-recurrent", rec);
                    CHECK(set_of(x).count("LLAMA_RTB_GDNSNAP") && set_of(x).count("LLAMA_Q4S_WIN"), "recurrent: snapshot form");
                    std::filesystem::remove(x.model.path);
                }
                // one negative case per condition
                auto none = [&](const common_params & x, const char * what) { CHECK(has(set_of(x), draft, false), what); };
                const std::vector<std::pair<const char *, shape>> lacking = {
                    { "no next-token layer",  { "", {{"expert_count", 64}, {"attention.indexer.top_k", 512}}, {"attn_q"} } },
                    { "two next-token layers", { "", {{"expert_count", 64}, {"attention.indexer.top_k", 512}, {"nextn_predict_layers", 2}}, {"attn_q"} } },
                    { "no sparse index",      { "", {{"expert_count", 64}, {"nextn_predict_layers", 1}}, {"attn_q"} } },
                };
                for (const auto & [what, sh] : lacking) {
                    common_params x = q;
                    x.model.path = write_header("day0-mtp-lacking", sh);
                    none(x, what);
                    std::filesystem::remove(x.model.path);
                }
                { common_params x = q; x.n_parallel = 2; none(x, "one slot only"); }
                { common_params x = q; x.split_mode = LLAMA_SPLIT_MODE_TENSOR; none(x, "not under tensor split"); }
                { common_params x = q; x.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE }; none(x, "no drafter"); }
                { common_params x = q; x.speculative.draft.mparams.path = "other.gguf"; none(x, "a separate draft model"); }
                { common_params x = q; x.embedding = true; none(x, "embedding mode"); }
                common_arch_test_set_gpu_mib(8192);
                none(q, "not on a small card");
                common_arch_test_set_gpu_mib(24576);
                common_arch_test_set_ampere(2);
                none(q, "one card only");
                common_arch_test_set_ampere(0);
                // a model with a row of its own keeps its row
                { common_params x = q; x.model.path = write_header("qwen4exp", full); none(x, "unrowed only"); std::filesystem::remove(x.model.path); }
                // the prompt batch entry has the by-name rule's conditions
                auto no_ub = [&](const common_params & x, const char * what) {
                    CHECK(!set_of(x).count("LLAMA_UB_SMALL_CARD_CAP") && set_of(x).count("LLAMA_Q4S_WIN"), what);
                };
                { common_params x = q; x.n_ctx = 200000; no_ub(x, "ub: above 160K"); }
                { common_params x = q; x.n_ctx = 0; no_ub(x, "ub: no -c"); }
                { common_params x = q; x.n_cpu_moe_auto = true; no_ub(x, "ub: experts off the card"); }
                { common_params x = q; x.n_gpu_layers = 0; no_ub(x, "ub: layers off the card"); }
                { common_params x = q; x.replicas = 1; no_ub(x, "ub: replica"); }
                common_arch_test_set_gpu_mib(32768);
                no_ub(q, "ub: 32 GB card");
                common_arch_test_set_gpu_mib(24576);
                {
                    common_params x = q;
                    x.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE;
                    const auto r = set_of(x);
                    CHECK(!r.count("LLAMA_Q4S_PIPESTOP") && !r.count("LLAMA_Q4S_PIPESTOP_NMAX"), "typed min depth: no stop");
                }
                // the window's alias turned off is a user value, and takes its companions along
                setenv("GGML_CUDA_Q4S_WIN", "0", 1);
                common_arch_base_apply(q, true, true);
                CHECK(!getenv("LLAMA_Q4S_WIN") && !getenv("LLAMA_Q4S_DQ") && !getenv("LLAMA_TOPK_PLAIN"), "window alias off");
                clear();

                // the server's own order: drafter default (with its estimate), table apply, depth correction.
                // step35: an unlisted architecture here whose builder has the MTP graph
                const std::string served = write_header("step35", { "", full.kv, {"attn_q", "blk.3.nextn.eh_proj"} });
                static std::string at_estimate;
                static bool estimate_fits = true;
                static uint32_t estimate_rs_max = 64; // the most rollback states the fake card holds
                const auto estimate = +[](const common_params & p) {
                    auto v = [](const char * n) { const char * e = getenv(n); return std::string(e ? e : "-"); };
                    at_estimate = v("LLAMA_UB_SMALL_CARD_CAP") + " " + v("LLAMA_Q4S_WIN");
                    return estimate_fits && p.speculative.need_n_rs_seq() <= estimate_rs_max;
                };
                common_speculative_test_set_base_card(24576, estimate);
                common_arch_test_set_ampere(1);
                auto start = [&](common_params & x) {
                    clear();
                    common_q4s_pipestop::refresh();
                    common_arch_defaults_rearm();
                    at_estimate.clear();
                    x.model.path = served;
                    CHECK(common_speculative_apply_model_default(x), "drafter default");
                    common_arch_defaults_apply(x);
                    common_arch_defaults_sync_spec(x);
                };
                {
                    common_params x;
                    x.n_ctx = 114688;
                    start(x);
                    CHECK(at_estimate == "0 1", "in force at the estimate: " + at_estimate);
                    CHECK(x.speculative.draft.n_max == 7, std::to_string(x.speculative.draft.n_max));
                    CHECK(getenv("LLAMA_Q4S_PIPESTOP") && getenv("LLAMA_UB_SMALL_CARD_CAP"), "set at a default start");
                    CHECK(!common_arch_defaults_env_is_user("LLAMA_Q4S_PIPESTOP") &&
                          !common_arch_defaults_env_is_user("LLAMA_UB_SMALL_CARD_CAP"), "still table values");
                }
                {
                    common_params x;
                    x.n_ctx = 114688;
                    estimate_fits = false;
                    start(x);
                    estimate_fits = true;
                    CHECK(!getenv("LLAMA_Q4S_PIPESTOP") && !getenv("LLAMA_Q4S_WIN") && !getenv("LLAMA_UB_SMALL_CARD_CAP"),
                            "no drafter: nothing left set");
                }
                // room for the row's 3 rollback states, not for the 7 of the confidence stop: depth 3 without the stop
                {
                    common_params x;
                    x.n_ctx = 114688;
                    estimate_rs_max = 3;
                    start(x);
                    estimate_rs_max = 64;
                    CHECK(x.speculative.auto_base_default && x.speculative.draft.n_max == 3, "tight: " + std::to_string(x.speculative.draft.n_max));
                    CHECK(!common_q4s_pipestop::cfg().on, "tight: no stop");
                    CHECK(getenv("LLAMA_Q4S_WIN") && !common_arch_defaults_env_is_user("LLAMA_Q4S_PIPESTOP"), "tight: the rest stays");
                }
                // the fit's trial without the drafter must leave the switches as they were
                {
                    common_params x;
                    x.n_ctx = 114688;
                    start(x);
                    common_fit_env_snapshot snap;
                    snap.save();
                    common_params without = x;
                    common_speculative_drop_default(without.speculative);
                    CHECK(!getenv("LLAMA_Q4S_WIN"), "trial without the drafter");
                    snap.restore();
                    CHECK(getenv("LLAMA_Q4S_WIN") && common_q4s_pipestop::cfg().on &&
                          !common_arch_defaults_env_is_user("LLAMA_Q4S_PIPESTOP"), "back after the trial");
                    CHECK(common_speculative_shallow_default(x.speculative) && x.speculative.draft.n_max == 3 &&
                          !common_q4s_pipestop::cfg().on, "shallow retry");
                    CHECK(!common_speculative_shallow_default(x.speculative), "nothing shallower");
                    common_speculative_drop_default(x.speculative);
                    CHECK(!getenv("LLAMA_Q4S_PIPESTOP") && !getenv("LLAMA_Q4S_WIN"), "dropped: nothing left");
                }
                // the window switch is read again for each context: an estimate's read does not stay for the process
                {
                    setenv("LLAMA_Q4S_WIN", "1", 1);
                    llama_q4s_win_reread();
                    CHECK(llama_q4s_win_enabled(), "window read");
                    unsetenv("LLAMA_Q4S_WIN");
                    llama_q4s_win_reread();
                    CHECK(!llama_q4s_win_enabled(), "window read again");
                }
                for (const bool typed_depth : { false, true }) {
                    common_params x;
                    x.n_ctx = 114688;
                    x.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
                    x.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE;
                    x.speculative.draft.n_max = 3;
                    if (typed_depth) {
                        x.speculative.draft.n_max = 5;
                        x.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX;
                    }
                    start(x);
                    CHECK(x.speculative.draft.n_max == (typed_depth ? 5 : 7), "typed --spec-type: " + std::to_string(x.speculative.draft.n_max));
                }
                {
                    common_params x;
                    x.n_ctx = 114688;
                    x.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE; // --spec-type none
                    start(x);
                    CHECK(!getenv("LLAMA_Q4S_PIPESTOP") && !getenv("LLAMA_Q4S_WIN"), "--spec-type none");
                }
                // a dense model in the server's order: list and depth, depth 3 without a list, the user's map, base off
                for (const int arm : { 0, 1, 2, 3 }) {
                    write_header("step35", { "", {{"nextn_predict_layers", 1}}, {"attn_q", "blk.3.nextn.eh_proj"} }, 4, 64, arm != 1);
                    common_params x;
                    x.n_ctx = 114688;
                    if (arm == 2) {
                        x.speculative.draft.vocab_map = "none";
                        x.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP;
                    }
                    if (arm == 3) { unsetenv("LLAMA_BASE_FAST"); }
                    start(x);
                    const std::string at = "dense arm " + std::to_string(arm) + ": ";
                    const std::string want_map = arm == 2 ? "none" : arm == 3 ? "" : "auto";
                    CHECK(x.speculative.auto_base_default, at + "base drafter");
                    CHECK(x.speculative.draft.vocab_map == want_map, at + x.speculative.draft.vocab_map);
                    CHECK(x.speculative.draft.n_max == (arm == 0 ? 7 : 3), at + std::to_string(x.speculative.draft.n_max));
                    CHECK(x.speculative.draft.n_min_adaptive == 2 || arm == 0, at + "n-min-adaptive");
                    CHECK(common_q4s_pipestop::cfg().on == (arm == 0), at + "confidence stop");
                    if (arm == 3) { setenv("LLAMA_BASE_FAST", "1", 1); }
                }
                // a listed model keeps its row's word list setting with the base on
                {
                    common_params_speculative on, off;
                    const auto * a = common_speculative_apply_family_default(on, "qwen35", 1);
                    unsetenv("LLAMA_BASE_FAST");
                    const auto * b = common_speculative_apply_family_default(off, "qwen35", 1);
                    setenv("LLAMA_BASE_FAST", "1", 1);
                    CHECK(a && a == b && on.draft.vocab_map == off.draft.vocab_map, "listed model unchanged");
                }
                common_speculative_test_set_base_card(0, nullptr);
                common_arch_test_set_ampere(0);
                clear();
                common_arch_defaults_rearm();
                common_q4s_pipestop::refresh();
                std::filesystem::remove(served);
                std::filesystem::remove(drafted);
            }
            // tables off: nothing, unless LLAMA_BASE_ALONE=1, which also ignores the row of a known architecture
            const std::string q4 = write_header("qwen4exp", shapes[2]);
            p.model.path = q4;
            setenv("LLAMA_ARCH_DEFAULTS", "0", 1);
            CHECK(set_of(p).empty(), "tables off");
            setenv("LLAMA_BASE_ALONE", "1", 1);
            got = set_of(p);
            CHECK(has(got, any_moe, true) && got.count("GGML_CUDA_Q4P_HC"), "base alone ignores the row");
            common_arch_base_apply(p, true, true);
            CHECK(getenv("GGML_CUDA_Q4P_HC") && getenv("GGML_CUDA_ROUTERGATE"), "base alone applies");
            CHECK(!getenv("GGML_CUDA_Q4F_Q8P_GLU"), "base alone: no row switch");
            clear();
            setenv("LLAMA_BASE_FAST", "1", 1);
            for (const auto & f : { sparse, window, q4 }) { std::filesystem::remove(f); }
        }
        // a user value and legacy
        const std::string path = write_header("day0-legacy", { "", {}, {"attn_q"} });
        common_params params;
        params.model.path = path;
        setenv("LLAMA_DEFAULTS", "legacy", 1);
        setenv("LLAMA_ARCH_DEFAULTS", "1", 1);
        CHECK(common_arch_base_decide(params, true, true).empty() == ggml_defaults_legacy(), "legacy");
        unsetenv("LLAMA_DEFAULTS");
        unsetenv("LLAMA_ARCH_DEFAULTS");
        std::filesystem::remove(path);
    }
    CHECK(llama_arch_has_mtp_graph("step35") && !llama_arch_has_mtp_graph("llama") && !llama_arch_has_mtp_graph("day0-dense"), "mtp graph");
    const auto * d = common_speculative_family_default_find("step35", 1);
    CHECK(d && d->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, "base MTP");
    CHECK(common_speculative_family_default_find("step35", 0) == nullptr, "no nextn, no MTP");
    CHECK(common_speculative_family_default_find("llama", 1) == nullptr, "no MTP graph");
    for (const std::string & a : common_arch_table_names()) {
        const auto * r = common_speculative_family_default_find(a, 1);
        unsetenv("LLAMA_BASE_FAST");
        CHECK(r == common_speculative_family_default_find(a, 1), a);
        setenv("LLAMA_BASE_FAST", "1", 1);
    }
    unsetenv("LLAMA_BASE_FAST");
    printf("base set: %zu entries (%zu on sm_86)\n", n80, n86);
#endif
    printf("%s: %d failures, %zu settings compared\n", n_fail ? "FAIL" : "PASS", n_fail, n_env);
    return n_fail ? 1 : 0;
}
