#include "arg.h"
#include "arch-defaults.h"
#include "common.h"
#include "../src/llama-ext.h"
#include "download.h"
#include "llama.h"
#include "speculative.h"
#include "spec-defaults.h"
#include "preset.h"
#include "preset-auto.h"
#include "fit.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "test-portable-env.h"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <set>
#include <string>
#ifdef __linux__
#include <unistd.h>
#endif
#include <vector>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

// the parser notes which argument turned the SJ-KVaRN 4/4 default off (an inkling2 stub takes it without a GPU)
static void test_sjkvarn_lost_by() {
    const std::string path = (std::filesystem::temp_directory_path() / ("sjlost-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "inkling2");
    gguf_set_val_u32(ctx, "inkling2.attention.key_length", 256);
    gguf_set_val_u32(ctx, "inkling2.attention.value_length", 256);
    gguf_set_val_u32(ctx, "inkling2.attention.head_count_kv", 4);
    assert(gguf_write_to_file(ctx, path.c_str(), false));
    gguf_free(ctx);
    const auto lost = [&](std::vector<std::string> extra) {
        std::vector<std::string> argv = { "binary_name", "-m", path };
        argv.insert(argv.end(), extra.begin(), extra.end());
        std::vector<char *> av;
        for (auto & a : argv) {
            av.push_back(const_cast<char *>(a.data()));
        }
        common_params p;
        assert(common_params_parse(av.size(), av.data(), p, LLAMA_EXAMPLE_SERVER));
        return p.sj_kvarn_lost_by;
    };
    assert(lost({}).empty());
    assert(lost({ "-ctk", "q8_0", "-ctv", "q8_0" }) == "-ctk/-ctv q8_0/q8_0");
    assert(lost({ "-fa", "off" }) == "-fa off");
    assert(lost({ "-ub", "512" }).empty());
    std::filesystem::remove(path);
}

// 10glim: the LSA map only when its file is beside the model; the user's values win over the preset's
static void test_glim_presets() {
    const auto dir = std::filesystem::temp_directory_path() / ("glim-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string model = (dir / "m.gguf").string();
    const std::string map   = (dir / "lsa-muse-glimmer-1.5-pca64.gguf").string();
    const auto unset = [] {
        for (const char * k : { "LLAMA_LSA_MODE", "LLAMA_LSA_MAP", "LLAMA_LSA_IDX_CACHE", "LLAMA_LSA_IDX_Q4", "LLAMA_LSA_IDX_Q8" }) {
#ifdef _WIN32
            _putenv_s(k, "");
#else
            unsetenv(k);
#endif
        }
    };
    const auto parse = [&](std::vector<std::string> extra) {
        std::vector<std::string> argv = { "binary_name", "--preset", "10glim", "-m", model };
        argv.insert(argv.end(), extra.begin(), extra.end());
        std::vector<char *> av;
        for (auto & a : argv) {
            av.push_back(const_cast<char *>(a.data()));
        }
        common_params p;
        assert(common_params_parse(av.size(), av.data(), p, LLAMA_EXAMPLE_SERVER));
        return p;
    };
    unset();
    assert(parse({}).n_ctx == 250112);
    assert(parse({ "-c", "65536" }).n_ctx == 65536);
    common_params p = parse({});
    unset();
    common_card_preset_apply_env(p);
    assert(!std::getenv("LLAMA_LSA_MODE") && !std::getenv("LLAMA_LSA_MAP") && !std::getenv("LLAMA_LSA_IDX_CACHE"));
    std::ofstream(map) << "x";
    unset();
    common_card_preset_apply_env(p);
    assert(std::getenv("LLAMA_LSA_MODE") && std::string(std::getenv("LLAMA_LSA_MAP")) == map);
    // the default SJ-KVaRN cache refuses sparse attention without it: the server would not start
    assert(std::getenv("LLAMA_LSA_IDX_CACHE") && std::string(std::getenv("LLAMA_LSA_IDX_CACHE")) == "1");
    assert(std::getenv("LLAMA_LSA_IDX_Q4"));
    // a user's Q8 index stays: Q4 beside it would win
    unset();
#ifdef _WIN32
    _putenv_s("LLAMA_LSA_IDX_Q8", "1");
#else
    setenv("LLAMA_LSA_IDX_Q8", "1", 1);
#endif
    common_card_preset_apply_env(p);
    assert(std::getenv("LLAMA_LSA_IDX_CACHE") && !std::getenv("LLAMA_LSA_IDX_Q4"));
    unset();
    std::filesystem::remove_all(dir);
}

// the SJ-KVaRN default: which GGUF shapes it takes (common_sjkvarn_unfit_reason)
// several users with experts in host memory: the decision the fit really runs, over made-up mixture models
struct test_users_model {
    size_t   dense_mib;  // weights on the card
    size_t   layer_mib;  // routed experts of one layer
    uint32_t n_layers;   // layers with experts
    size_t   cell_bytes; // KV of one token
    size_t   comp_mib;   // compute buffer: fixed part
    size_t   comp_bytes; // and per token
    uint32_t n_train;
};

struct test_users_start {
    test_users_model mdl;
    size_t   total_mib;
    uint32_t users;
    uint32_t given;       // -c, 0 = none
    int      fail_at;     // this call (1 = first) throws, 0 = none
    int      calls;
    bool     rule_asked;
    bool     switched_off = false; // LLAMA_FIT_CACHE_CTX=0
};

static common_fit_users_meas test_users_fit(test_users_start & s, uint32_t ctx_try, bool rule) {
    constexpr size_t MiB = 1024 * 1024;
    s.calls++;
    s.rule_asked |= rule;
    if (s.calls == s.fail_at) {
        throw std::runtime_error("no fit");
    }
    const auto &   d    = s.mdl;
    const uint32_t step = 256 * s.users;
    const int64_t  room = int64_t(s.total_mib - 500 - 1024 - d.dense_mib - d.comp_mib) * int64_t(MiB); // other programs, margin
    uint32_t ctx = ctx_try ? ctx_try : s.given;
    if (ctx == 0) {
        ctx = uint32_t(std::min<int64_t>(d.n_train, std::max<int64_t>(0, room) / int64_t(d.cell_bytes + d.comp_bytes))) / step * step;
    }
    common_fit_users_meas m;
    m.n_ctx         = ctx;
    m.n_users       = s.users;
    m.gpu_total_mib = s.total_mib;
    m.floor         = common_fit_users_ctx_floor(s.total_mib, d.n_train, 4096, s.users, true);
    m.margin        = 1024 * MiB;
    m.compute       = d.comp_mib * MiB + size_t(ctx) * d.comp_bytes;
    const int64_t spare = room - int64_t(ctx) * int64_t(d.cell_bytes + d.comp_bytes);
    uint32_t on_card = uint32_t(std::min<int64_t>(d.n_layers, std::max<int64_t>(0, spare) / int64_t(d.layer_mib * MiB)));
    const bool majority = (s.users > 1) && common_fit_users_cache_over_resident(s.given == 0, false, d.n_layers - on_card, d.n_layers);
    m.resident_majority = majority;
    if (majority && rule) {
        on_card      = 0;
        m.all_behind = true;
    }
    m.experts_in_host = on_card < d.n_layers;
    m.cache_path      = on_card == 0;
    m.cache_allowed   = true;
    m.host_experts    = size_t(d.n_layers - on_card) * d.layer_mib * MiB;
    // layers that find no room for their share leave the card
    m.ngl  = spare >= 0 ? int32_t(d.n_layers) + 1 :
            std::max<int32_t>(0, int32_t(d.n_layers) + 1 - int32_t(-spare / int64_t(d.layer_mib * MiB / 4)) - 1);
    m.left = 1024 * int64_t(MiB) + std::max<int64_t>(0, spare - int64_t(on_card) * int64_t(d.layer_mib * MiB));
    return m;
}

static common_fit_users_meas test_users_decide(test_users_start & s) {
    common_fit_users_opt opt;
    opt.ctx_auto  = s.given == 0;
    opt.cache_ctx = !s.switched_off && s.users > 1; // one user: test-smallfit
    s.calls       = 0;
    std::string note;
    return common_fit_users_decide(opt, [&](uint32_t c, bool r) { return test_users_fit(s, c, r); }, note);
}

static void test_fit_users_decision() {
    constexpr size_t MiB = 1024 * 1024;
    // two shapes: many thin expert layers; few wide ones with a small KV cache cell
    const test_users_model a = { 2600, 420, 24, 3000, 200, 3000, 2097152 };
    const test_users_model b = { 3800, 1100, 12, 1500, 300, 1200, 1048576 };
    for (const auto & mdl : { a, b }) {
        for (const size_t gib : { 10, 12, 16, 24 }) {
            for (const uint32_t users : { 1, 2, 4 }) {
                test_users_start s = { mdl, gib * 1024, users, 0, 0, 0, false };
                const auto base = test_users_fit(s, 0, false);
                const auto got  = test_users_decide(s);
                // never below today's start, or the floor where today's start is above it
                assert(got.n_ctx >= std::min(base.n_ctx, base.floor));
                // all experts given up for the cache only with a cache of the minimum
                assert(!got.all_behind || common_fit_users_cache_bytes(got) >= std::min<size_t>(COMMON_FIT_USERS_CACHE_MIN, got.host_experts));
                if (users == 1) { // one user: today's one fit, unchanged
                    assert(s.calls == 1 && got.n_ctx == base.n_ctx && got.ngl == base.ngl && !got.all_behind);
                }
            }
        }
    }
    // D1: 2,097,152 tokens leave less than the minimum: the context gives way to the cache
    {
        const test_users_model big = { 2600, 420, 24, 2000, 200, 800, 2097152 };
        test_users_start s = { big, 12288, 2, 0, 0, 0, false };
        const auto base = test_users_fit(s, 0, false);
        assert(base.n_ctx > base.floor && base.resident_majority);
        const auto got = test_users_decide(s);
        assert(got.all_behind && got.n_ctx < base.n_ctx && got.n_ctx >= got.floor);
        assert(common_fit_users_cache_bytes(got) >= COMMON_FIT_USERS_CACHE_MIN);
    }
    // D1: no cache of the minimum even at the floor: today's placement and context
    {
        const test_users_model tight = { 7000, 900, 24, 1000, 200, 500, 250112 };
        test_users_start s = { tight, 10240, 2, 0, 0, 0, false };
        const auto base = test_users_fit(s, 0, false);
        const auto got  = test_users_decide(s);
        assert(!got.all_behind && got.n_ctx == base.n_ctx && got.ngl == base.ngl);
    }
    // D3: the second attempt fails: the first result, not a refusal
    for (const size_t gib : { 8, 10, 12, 24 }) {
        test_users_start s = { a, gib * 1024, 4, 0, 2, 0, false };
        const auto base = test_users_fit(s, 0, false);
        s.fail_at = 2;
        const auto got = test_users_decide(s);
        assert(got.n_ctx == base.n_ctx && got.ngl == base.ngl && !got.all_behind);
    }
    // the rule "all experts behind the cache": not on 24 GiB class cards, not with LLAMA_FIT_CACHE_CTX=0 (legacy)
    for (const bool off : { false, true }) {
        const test_users_model big = { 2600, 420, 24, 2000, 200, 800, 2097152 };
        test_users_start s = { big, off ? size_t(12288) : size_t(24576), 2, 0, 0, 0, false };
        s.switched_off = off;
        const auto got = test_users_decide(s);
        assert(!s.rule_asked && !got.all_behind);
    }
    // D2: a small card keeps the floor where the file's shapes give the small-card floor, also when layers leave; else, and on a
    // 24 GiB card, it goes back
    for (const auto & [total, holds] : { std::make_pair(10240, true), std::make_pair(10240, false), std::make_pair(24576, true) }) {
        std::string note;
        common_fit_users_opt opt;
        const auto got = common_fit_users_decide(opt, [&](uint32_t c, bool) {
            common_fit_users_meas m;
            m.n_users = 4;
            m.n_ctx = c ? c : 16384;
            m.floor = 250880;
            m.gpu_total_mib = total;
            m.floor_holds = holds;
            m.experts_in_host = m.cache_path = m.cache_allowed = true;
            m.ngl = c ? 20 : 25;
            m.left = 4096 * int64_t(MiB);
            m.margin = 1024 * MiB;
            m.host_experts = 8192 * MiB;
            return m;
        }, note);
        assert(got.n_ctx == (total < 15616 && holds ? 250880u : 16384u));
    }
    // D4: -c given: one fit, never the rule, for one user as for several
    for (const uint32_t users : { 1, 4 }) {
        test_users_start s = { a, 12288, users, 8192, 0, 0, false };
        const auto base = test_users_fit(s, 0, false);
        s.rule_asked = false;
        const auto got = test_users_decide(s);
        assert(s.calls == 1 && !s.rule_asked && got.n_ctx == base.n_ctx && got.ngl == base.ngl);
    }
    // D4: the load after the fits: one user is never refused, as before
    const std::vector<std::string> errors = { "x holds weights the CPU cannot run", "", "4 users do not fit at 250880 tokens in all" };
    assert(common_fit_load_refusal(false, 1, errors) == nullptr);
    assert(common_fit_load_refusal(true, 4, errors) == nullptr);
    assert(common_fit_load_refusal(false, 4, errors) != nullptr);
}

// The fixed small-card contexts go by the shape of a file (experts, K and V widths, window pattern), never by its architecture name
static common_gguf_info test_floor_shape(const std::string & arch, uint32_t n_expert, uint32_t n_layer, uint32_t kv_width, int64_t other_mib) {
    const std::string path = (std::filesystem::temp_directory_path() / ("floor-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    ggml_init_params ip = { 1024*1024, nullptr, /*no_alloc=*/ true };
    ggml_context * meta = ggml_init(ip);
    gguf_context * ctx  = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    gguf_set_val_u32(ctx, (arch + ".context_length").c_str(), 1048576);
    gguf_set_val_u32(ctx, (arch + ".block_count").c_str(), n_layer);
    gguf_set_val_u32(ctx, (arch + ".attention.sliding_window").c_str(), 1024);
    const bool window[6] = { true, true, true, true, true, false };
    std::vector<int8_t> pattern;
    for (uint32_t i = 0; i < n_layer; ++i) {
        pattern.push_back(window[i % 6]);
    }
    gguf_set_arr_data(ctx, (arch + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, pattern.data(), pattern.size());
    if (n_expert > 0) {
        gguf_set_val_u32(ctx, (arch + ".expert_count").c_str(), n_expert);
    }
    const auto add = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(meta, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(ctx, t);
    };
    for (uint32_t i = 0; i < n_layer; ++i) {
        const std::string blk = "blk." + std::to_string(i) + ".";
        add(blk + "attn_k.weight", 2048, kv_width);
        add(blk + "attn_v.weight", 2048, kv_width);
        add(blk + (n_expert > 0 ? "ffn_up_exps.weight" : "ffn_up.weight"), 2048, 4096);
    }
    // a recurrent layer: fused projections that keep nothing per token
    add("blk." + std::to_string(n_layer) + ".attn_qkv.weight", 2048, 8192);
    add("blk." + std::to_string(n_layer) + ".ssm_conv1d.weight", 4, 4);
    add("output.weight", 2048, other_mib * 128); // 2048 floats x 128 rows = 1 MiB
    assert(gguf_write_to_file(ctx, path.c_str(), true));
    gguf_free(ctx);
    ggml_free(meta);
    const common_gguf_info info = common_get_gguf_info(path);
    std::filesystem::remove(path);
    return info;
}

static void test_fit_ctx_floor() {
    const common_gguf_info listed = test_floor_shape("inkling2",   128, 24, 1024, 512);
    const common_gguf_info unseen = test_floor_shape("newmoe2027", 128, 24, 1024, 512);
    assert(unseen.has_expert_tensors && unseen.kv_values == 4 * 2048 && unseen.card_bytes == listed.card_bytes);
    for (const common_gguf_info & m : { listed, unseen }) {
        assert(common_fit_ctx_floor(m, true, 8192,  1) == 204800);
        assert(common_fit_ctx_floor(m, true, 10240, 4) >= 250000);
        assert(common_fit_ctx_floor(m, true, 12288, 1) >= 250000);
        assert(common_fit_ctx_floor(m, true, 16384, 1) == 32768);
        assert(common_fit_ctx_floor(m, true, 24576, 1) == 32768);
        assert(common_fit_ctx_floor(m, true, 0,     1) == 32768);  // no GPU found
    }
    // dense: layers would have to leave the card
    assert(common_fit_ctx_floor(test_floor_shape("newdense", 0, 24, 1024, 512), true, 8192, 1) == 32768);
    // experts, but the other weights or the cache do not fit beside the long context
    assert(common_fit_ctx_floor(test_floor_shape("newmoe2027", 128, 24, 1024, 6144), true, 8192, 1) == 32768);
    const common_gguf_info wide = test_floor_shape("newmoe2027", 128, 48, 8192, 512);
    assert(common_fit_ctx_floor(wide, true, 12288, 1) == 32768);
    // an F16 cache is over three times the size
    assert(common_fit_ctx_floor(test_floor_shape("newmoe2027", 128, 48, 1024, 2048), false, 8192, 1) == 32768);
    common_gguf_info small = unseen;
    small.n_ctx_train = 8192;
    assert(common_fit_ctx_floor(small, true, 8192, 1) == 8192);    // trained for less
    small.n_ctx_train = 131072;
    assert(common_fit_ctx_floor(small, true, 8192, 1) == 131072);
    assert(common_fit_ctx_floor(common_gguf_info{}, true, 8192, 3) == 33024); // a multiple of 256 a user, never below
}

static void test_sjkvarn_unfit() {
    const std::string path = (std::filesystem::temp_directory_path() / ("sjfit-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    const auto reason = [&](const std::string & arch, uint32_t k, uint32_t n_kv, const std::vector<std::pair<std::string, uint32_t>> & extra) {
        gguf_context * ctx = gguf_init_empty();
        gguf_set_val_str(ctx, "general.architecture", arch.c_str());
        gguf_set_val_u32(ctx, (arch + ".attention.key_length").c_str(), k);
        gguf_set_val_u32(ctx, (arch + ".attention.value_length").c_str(), k);
        gguf_set_val_u32(ctx, (arch + ".attention.head_count_kv").c_str(), n_kv);
        for (const auto & e : extra) {
            gguf_set_val_u32(ctx, (arch + "." + e.first).c_str(), e.second);
        }
        assert(gguf_write_to_file(ctx, path.c_str(), false));
        gguf_free(ctx);
        return common_sjkvarn_unfit_reason(path);
    };
    assert(reason("qwen2",     128, 4, {}).empty());
    assert(reason("qwen35",    256, 4, {}).empty());
    assert(reason("gemma4",    512, 4, { { "attention.sliding_window", 1024 }, { "attention.key_length_swa", 256 }, { "attention.value_length_swa", 256 } }).empty());
    assert(!reason("llama",     64, 8, {}).empty());
    assert(!reason("phi3",      96, 8, {}).empty());
    assert(!reason("gemma3",   128, 1, {}).empty());
    assert(!reason("qwen35",   128, 4, {}).empty());
    assert(!reason("llama",    128, 4, { { "nextn_predict_layers", 1 } }).empty());
    assert(!reason("gemma4",   256, 4, { { "attention.shared_kv_layers", 10 } }).empty());
    assert(!reason("deepseek2", 256, 4, {}).empty());
    assert(!reason("llama",    256, 4, { { "attention.key_length_mla", 512 } }).empty());
    std::filesystem::remove(path);
    assert(!common_sjkvarn_unfit_reason(path).empty()); // no file

    // 28 blocks: all KV layers are on the GPU with -1 (all) or 29 (28 and the output); fewer leave KV on the CPU
    assert(!common_sjkvarn_kv_on_cpu(-1, 28));
    assert(!common_sjkvarn_kv_on_cpu(29, 28));
    assert(!common_sjkvarn_kv_on_cpu(999, 28));
    assert(common_sjkvarn_kv_on_cpu(28, 28));
    assert(common_sjkvarn_kv_on_cpu(20, 28));
    assert(common_sjkvarn_kv_on_cpu(0, 28));

    // LLAMA_FIT_KEEP_CTX: on by default, LLAMA_DEFAULTS=legacy turns it off, a value of the user wins over both
    assert(common_fit_keep_ctx_mode(nullptr, false) == 3);
    assert(common_fit_keep_ctx_mode("",      false) == 3);
    assert(common_fit_keep_ctx_mode(nullptr, true)  == 0);
    assert(common_fit_keep_ctx_mode("0",     false) == 0);
    assert(common_fit_keep_ctx_mode("3",     true)  == 3);
    // the context below which the fit moves the cache or layers instead
    // several users: the total floor, --fit-ctx followed
    assert(common_fit_users_ctx_floor( 8192, 1048576, 4096, 2, true)  == 204800);
    assert(common_fit_users_ctx_floor(10240, 1048576, 4096, 4, false) >= 250000);
    assert(common_fit_users_ctx_floor(10240, 131072,  4096, 2, true)  == 131072);
    assert(common_fit_users_ctx_floor(10240, 1048576, 32768, 2, false) == 65536);
    for (size_t gib : { 10, 12 }) {
        // several users on a small card: a total that holds a real prompt for each of them
        assert(common_fit_users_ctx_floor(gib*1024, 1048576, 4096, 2, false) / 2 >= 100000);
        assert(common_fit_users_ctx_floor(gib*1024, 1048576, 4096, 4, false) / 4 >= 50000);
    }
    // experts mostly in host memory and several users: the expert cache over all of them, not a few layers without it
    for (uint32_t users : { 2, 4 }) {
        assert( common_fit_users_cache_over_resident(true,  false, 23, 24)); // 12 GiB, 2 users: one layer was resident
        assert(!common_fit_users_cache_over_resident(true,  false, 24, 24)); // already all behind the cache
        assert(!common_fit_users_cache_over_resident(true,  false,  3, 40)); // most layers on the card: as before
        assert(!common_fit_users_cache_over_resident(true,  false, 12, 24));
        assert(!common_fit_users_cache_over_resident(false, false, 23, 24)); // context given by hand
        assert(!common_fit_users_cache_over_resident(true,  true,  23, 24)); // --n-cpu-moe auto
    }
    // a fit that only answers a question puts the expert cache's limit back
    llama_moe_cache_set_auto_keep_free(123);
    {
        common_fit_kept_state kept;
        llama_moe_cache_set_auto_keep_free(456);
    }
    assert(llama_moe_cache_get_auto_keep_free() == 123);
    llama_moe_cache_set_auto_keep_free(0);
    test_fit_ctx_floor();
}

#ifdef __linux__
// a model file that is only a header, of the shape of Inkling 2 Mini
static std::string test_write_inkling_header(const std::filesystem::path & dir) {
    const std::string path = (dir / "inkling-header.gguf").string();
    gguf_context * g = gguf_init_empty();
    int32_t n_layer = 0, n_embd = 0;
    std::string row;
    assert(common_arch_shape("inkling2", n_layer, n_embd, row));
    gguf_set_val_str(g, "general.architecture", "inkling2");
    gguf_set_val_u32(g, "inkling2.block_count", n_layer);
    gguf_set_val_u32(g, "inkling2.embedding_length", n_embd);
    assert(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    return path;
}

static bool test_parse_server(std::vector<std::string> args, common_params & out) {
    args.insert(args.begin(), "test-arg-parser");
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);
    return common_params_parse((int) args.size(), argv.data(), out, LLAMA_EXAMPLE_SERVER);
}

// LLAMA_GLIMMER_DFLASH2=1: a plain start and -md of the same file end with the same drafting settings
static void test_glimmer_drafter_parity(void) {
    if (!common_arch_defaults_enabled()) {
        return;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("llama-glim-dr-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string model = (dir / "model.gguf").string();
    const std::string drafter = (dir / "dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf").string();
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "muse-glimmer");
        gguf_set_val_u32(g, "muse-glimmer.block_count", 52);
        gguf_set_val_u32(g, "muse-glimmer.embedding_length", 6656);
        assert(gguf_write_to_file(g, model.c_str(), false));
        gguf_free(g);
        g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "dflash");
        gguf_set_val_u32(g, "dflash.selector_top_k", 1);
        gguf_set_val_u32(g, "dflash.block_size", 8);
        const uint32_t layers[2] = {1, 2};
        gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_UINT32, layers, 2);
        assert(gguf_write_to_file(g, drafter.c_str(), false));
        gguf_free(g);
    }
    common_card_preset_test_gpus({24576});
    auto start = [&](std::vector<std::string> args) { // the parse and the two steps llama-server takes after it
        common_params p;
        assert(test_parse_server(args, p));
        common_models_handler handler = common_models_handler_init(p, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, p);
        assert(common_speculative_apply_model_default(p));
        return p;
    };
    const common_params named = start({"-m", model, "-md", drafter});
    setenv("LLAMA_GLIMMER_DFLASH2", "1", 1);
    const common_params found = start({"-m", model});
    unsetenv("LLAMA_GLIMMER_DFLASH2");
    const common_params off = start({"-m", model});
    assert(!off.speculative.has_dft());
    for (const common_params * p : {&named, &found}) {
        const auto & d = p->speculative.draft;
        assert(d.mparams.path == drafter);
        assert(d.n_max == 7 && d.probabilistic && d.draft_temp_scale == 0.85f && d.vocab_map == "auto:glim64h");
        assert(d.dflash2_glimmer_tune && d.cost_ema && p->sampling.spec_lossy);
    }
    common_card_preset_test_gpus({});
    std::filesystem::remove_all(dir);
}

// runs `body` with a config.ini of these lines as the user's config file
template <typename F> static void test_with_config(const std::filesystem::path & dir, const std::string & lines, F body) {
    std::filesystem::create_directories(dir / "llama.cpp");
    std::ofstream(dir / "llama.cpp" / "config.ini") << "[*]\n" << lines;
    const char * old = std::getenv("XDG_CONFIG_HOME");
    const std::string saved = old ? old : "";
    setenv("XDG_CONFIG_HOME", dir.string().c_str(), 1);
    body();
    if (old) {
        setenv("XDG_CONFIG_HOME", saved.c_str(), 1);
    } else {
        unsetenv("XDG_CONFIG_HOME");
    }
    std::filesystem::remove(dir / "llama.cpp" / "config.ini");
}

// every option of every card preset against a config.ini that sets it: the preset's value goes with the preset, another
// value does not, host, port, sampling and log excepted
static void test_preset_config_conflict(void) {
    std::string listed;
    try {
        common_card_preset_get("none-such");
    } catch (const std::invalid_argument & e) {
        listed = e.what(); // "unknown card preset: expected a, b, ..., or z"
    }
    listed = listed.substr(listed.find("expected ") + 9);
    int cards = 0, options = 0;
    std::istringstream names(listed);
    for (std::string name; names >> name;) {
        if (name == "or") {
            continue;
        }
        if (name.back() == ',') {
            name.pop_back();
        }
        const auto & card = common_card_preset_get(name);
        if (!card.pending.empty()) {
            continue;
        }
        cards++;
        for (const bool headless : {false, true}) {
            for (const auto & kv : card.options) {
                const std::string same = kv.second.empty() ? "true" : kv.second;
                const bool exempt = kv.first == "--temp" || kv.first == "--top-k" || kv.first == "--top-p" ||
                        kv.first == "--min-p" || kv.first == "--threads" || kv.first == "--parallel" || kv.first == "--host" || kv.first == "--port";
                std::map<std::string, std::string> config = {{kv.first, same}};
                assert(common_card_preset_config_conflict(card, headless, config).empty());
                config[kv.first] = kv.second.empty() ? "false" : kv.first == "--gpu-layers" ? std::string("10") : same + "7";
                const std::string got = common_card_preset_config_conflict(card, headless, config);
                if (got != (exempt ? "" : kv.first)) {
                    printf("preset-conflict | %s %s: got '%s'\n", name.c_str(), kv.first.c_str(), got.c_str());
                    fflush(stdout);
                }
                assert(got == (exempt ? "" : kv.first));
                options++;
            }
        }
        // a repeated default of an option the preset leaves alone is no conflict
        for (const auto & def : std::vector<std::pair<std::string, std::string>>{
                {"--kv-offload", "true"}, {"--n-cpu-moe", "0"}, {"--moe-cache", "auto"}, {"--fit", "on"}, {"--port", "1"}}) {
            assert(common_card_preset_config_conflict(card, false, {def}).empty());
        }
    }
    printf("preset-conflict | %d presets, %d option cases\n", cards, options);
    assert(cards == 16);
}

static void test_preset_auto_config(void) {
    printf("test-arg-parser: --preset auto keeps what a config.ini says\n\n");
    if (!common_arch_defaults_enabled()) {
        return;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("llama-preset-cfg-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string model = test_write_inkling_header(dir);
    common_card_preset_test_gpus({10240});
    common_params plain;
    assert(test_parse_server({"-m", model, "--preset", "auto"}, plain));
    assert(plain.card_preset == "10ink" && plain.n_ctx == 262144 && plain.n_ubatch == 1024);
    // a memory or placement value the preset would set differently: no preset, the value is kept
    for (const char * line : {"ctx-size = 32768", "cache-type-k = f16", "cache-type-v = f16", "batch-size = 1024",
            "ubatch-size = 256", "gpu-layers = 10", "n-cpu-moe = 4", "override-tensor = blk=CPU", "moe-cache = off",
            "fit = off", "fit-target = 500", "fit-ctx = 4096", "parallel = 2", "flash-attn = off",
            "spec-type = draft-mtp", "spec-draft-ngl = 0", "mmproj-host-weights = 0", "kv-unified = true",
            "no-kv-offload = true", "cpu-moe = false"}) {
        test_with_config(dir, std::string(line) + "\n", [&]() {
            common_params ini;
            assert(test_parse_server({"-m", model, "--preset", "auto"}, ini));
            printf("preset-auto | config.ini %-26s | %s\n", line, ini.card_preset.empty() ? "no preset" : ini.card_preset.c_str());
            fflush(stdout);
            assert(ini.card_preset.empty());
        });
    }
    // the same value as the preset's, and values that are not about memory: the preset stays
    for (const char * line : {"ctx-size = 262144", "ubatch-size = 1024", "gpu-layers = 99", "fit = on", "flash-attn = on", "port = 1234", "temp = 0.5", "top-k = 40", "threads = 4", "cache-ram = 0",
            "kv-offload = true", "n-cpu-moe = 0",  "gpu-layers = 999", "moe-cache = auto"}) {
        test_with_config(dir, std::string(line) + "\n", [&]() {
            common_params ini;
            assert(test_parse_server({"-m", model, "--preset", "auto"}, ini));
            printf("preset-auto | config.ini %-26s | %s\n", line, ini.card_preset.empty() ? "no preset" : ini.card_preset.c_str());
            fflush(stdout);
            assert(ini.card_preset == "10ink");
        });
    }
    unsetenv("LLAMA_ARG_THREADS"); // left by a case above
    common_params t3;
    assert(test_parse_server({"-m", model, "--preset", "auto", "-t", "3"}, t3));
    printf("preset-auto | threads: plain %d, -t 3 %d\n", plain.cpuparams.n_threads, t3.cpuparams.n_threads);
    fflush(stdout);
    // a config.ini that repeats the preset's own values leaves the preset's handling on: context that may shrink, its
    // margin rule, its KV defaults
    test_with_config(dir, "ctx-size = 262144\ncache-type-k = sjkvarn4\ncache-type-v = sjkvarn4\nfit-target = 1024\n"
            "ubatch-size = 1024\nthreads = 3\n", [&]() {
        common_params ini;
        assert(test_parse_server({"-m", model, "--preset", "auto"}, ini));
        printf("preset-auto | repeat: card %s threads %d ctx %d kv %d fit %d ub %d\n", ini.card_preset.c_str(), ini.cpuparams.n_threads,
                ini.card_preset_ctx_default, ini.card_preset_kv_default, ini.card_preset_fit_target, ini.n_ubatch_auto);
        fflush(stdout);
        assert(ini.card_preset == "10ink" && ini.cpuparams.n_threads == 3);
        assert(ini.card_preset_ctx_default == plain.card_preset_ctx_default && ini.card_preset_ctx_default);
        assert(ini.card_preset_kv_default == plain.card_preset_kv_default && ini.card_preset_kv_default);
        assert(ini.card_preset_fit_target == plain.card_preset_fit_target && ini.card_preset_fit_target);
        assert(ini.n_ubatch_auto == plain.n_ubatch_auto);
    });
    // the command line wins over the config.ini, and keeps the preset as before
    test_with_config(dir, "ctx-size = 32768\n", [&]() {
        common_params ini;
        assert(test_parse_server({"-m", model, "--preset", "auto", "-c", "65536"}, ini));
        assert(ini.card_preset == "10ink" && ini.n_ctx == 65536);
    });
    // config.ini parallel = 2 is taken as -np 2: the multi-user row on a 24 GB card
    common_card_preset_test_gpus({24576});
    common_params by_cli;
    assert(test_parse_server({"-m", model, "--preset", "auto", "-np", "2"}, by_cli));
    test_with_config(dir, "parallel = 2\n", [&]() {
        common_params ini;
        assert(test_parse_server({"-m", model, "--preset", "auto"}, ini));
        assert(by_cli.card_preset == "24ink-mu4" && ini.card_preset == by_cli.card_preset && ini.n_parallel == 2);
    });
    common_card_preset_test_gpus({10240, 10240});
    common_params one_of_two;
    assert(test_parse_server({"-m", model, "--preset", "auto", "-sm", "none"}, one_of_two));
    assert(one_of_two.card_preset == "10ink");
    test_with_config(dir, "split-mode = none\n", [&]() {
        common_params ini;
        assert(test_parse_server({"-m", model, "--preset", "auto"}, ini));
        assert(ini.card_preset == "10ink");
    });
    common_params two;
    assert(test_parse_server({"-m", model, "--preset", "auto"}, two));
    assert(two.card_preset.empty());
    common_card_preset_test_gpus({});
    std::filesystem::remove_all(dir);
}
#endif

#ifdef __linux__
static void test_qwen36_drafter_default(void) {
    printf("test-arg-parser: Qwen 3.6 MoE default drafter\n\n");
    if (!common_arch_defaults_enabled()) {
        return;
    }
    const auto path = (std::filesystem::temp_directory_path() / ("llama-qwen36-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qwen35moe");
    gguf_set_val_u32(g, "qwen35moe.nextn_predict_layers", 1);
    assert(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);

    const common_spec_card card3090 = {1, 24126, 23800}; // an empty RTX 3090
    const size_t iq4_xs = 17366;                          // MiB of the IQ4_XS file
    struct test_case { const char * name; std::function<void(common_params &)> set; common_spec_card card; size_t file; bool drafts; };
    const auto none = [](common_params &) {};
    for (const auto & c : std::vector<test_case>{
            {"plain",                 none, card3090, iq4_xs, true},
            {"four users, no -c",     [](common_params & p) { p.n_parallel = 4; }, card3090, iq4_xs, false},
            {"four users, -c",        [](common_params & p) { p.n_parallel = 4; p.n_ctx = 262144; }, card3090, iq4_xs, true},
            {"two users, -c",         [](common_params & p) { p.n_parallel = 2; p.n_ctx = 65536; }, card3090, iq4_xs, true},
            {"-fa off",               [](common_params & p) {
                p.sj_kvarn_bits_k = p.sj_kvarn_bits_v = 0;
                p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                common_ink_kv44_default(p);
            }, card3090, iq4_xs, false},
            {"LLAMA_INK_KV44=0",      [](common_params & p) {
                p.sj_kvarn_bits_k = p.sj_kvarn_bits_v = 0;
                setenv("LLAMA_INK_KV44", "0", 1);
                common_ink_kv44_default(p);
                unsetenv("LLAMA_INK_KV44");
            }, card3090, iq4_xs, false},
            {"eight users",           [](common_params & p) { p.n_parallel = 8; }, card3090, iq4_xs, false},
            {"file too large",        none, card3090, 22000, false},
            {"card half full",        none, {1, 24126, 12000}, iq4_xs, false},
            {"split file",            none, card3090, 0, false},
            // the free memory at which it turns on: file + 1300 + 8 per 1024 cells + 1024 (measured peaks with 4 users and
            // the drafter: 18902 MiB at 32768 cells, 20698 MiB at 262144, both below that less the 1024)
            {"262144 cells, enough",  none, {1, 24126, 21738}, iq4_xs, true},
            {"262144 cells, 1 short", none, {1, 24126, 21737}, iq4_xs, false},
            {"32768 cells, enough",   [](common_params & p) { p.n_ctx = 32768; }, {1, 24126, 19946}, iq4_xs, true},
            {"32768 cells, 1 short",  [](common_params & p) { p.n_ctx = 32768; }, {1, 24126, 19945}, iq4_xs, false},
            {"16 GB card",            none, {1, 16380, 16000}, 9000, false},
            {"two GPUs",              none, {2, 24126, 23800}, iq4_xs, false},
            {"-ngl 99",               [](common_params & p) { p.n_gpu_layers = 99; }, card3090, iq4_xs, false},
            {"--fit off",             [](common_params & p) { p.fit_params = false; }, card3090, iq4_xs, false},
            {"-ot / --cpu-moe",       [](common_params & p) { p.tensor_buft_overrides.push_back({"x", nullptr}); }, card3090, iq4_xs, false},
            {"--n-cpu-moe auto",      [](common_params & p) { p.n_cpu_moe_auto = true; }, card3090, iq4_xs, false},
            {"-sm tensor",            [](common_params & p) { p.split_mode = LLAMA_SPLIT_MODE_TENSOR; }, card3090, iq4_xs, false},
            {"--mmproj",              [](common_params & p) { p.mmproj.path = "m.gguf"; }, card3090, iq4_xs, false},
            {"-ctk set",              [](common_params & p) { p.kv_cache_type_explicit = true; }, card3090, iq4_xs, false}}) {
        common_params p;
        p.model.path = path;
        p.sj_kvarn_bits_k = p.sj_kvarn_bits_v = 4; // the default cache, as argument parsing leaves it
        c.set(p);
        const bool got = common_speculative_qwen36_plain(p, c.card, c.file);
        printf("qwen36 | %-20s | drafter %s\n", c.name, got ? "on" : "off");
        assert(got == c.drafts);
    }
    // through the whole step: on as the row says, off as without the row, --spec-type is not asked
    common_params on;
    on.model.path = path;
    on.sj_kvarn_bits_k = on.sj_kvarn_bits_v = 4;
    assert(common_speculative_apply_model_default(on, &card3090));
    assert(on.speculative.auto_family_default && on.speculative.draft.n_max == 3 && on.speculative.draft.n_min_adaptive == 3);
    common_params off;
    off.model.path = path;
    off.sj_kvarn_bits_k = off.sj_kvarn_bits_v = 4;
    off.n_gpu_layers = 99;
    const common_params was = off;
    assert(common_speculative_apply_model_default(off, &card3090));
    assert(!off.speculative.auto_family_default && off.speculative.types == was.speculative.types &&
           off.speculative.draft.n_max == was.speculative.draft.n_max && off.sampling.spec_lossy == was.sampling.spec_lossy);
    std::filesystem::remove(path);
}

// a plain start of a dense file made for a preset (map beside it, MTP block, fits the card) takes that preset
static void test_small_dense_preset(void) {
    printf("test-arg-parser: plain start of a dense file with its sparse-attention map\n\n");
    if (!common_arch_defaults_enabled()) {
        return;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("llama-small-dense-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    int32_t n_layer = 0, n_embd = 0;
    std::string row;
    assert(common_arch_shape("qwen35", n_layer, n_embd, row));
    const auto write = [&](const char * name, uint32_t nextn) {
        const std::string path = (dir / name).string();
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_u32(g, "qwen35.block_count", n_layer + nextn);
        gguf_set_val_u32(g, "qwen35.embedding_length", n_embd);
        gguf_set_val_u32(g, "qwen35.nextn_predict_layers", nextn);
        assert(gguf_write_to_file(g, path.c_str(), false));
        gguf_free(g);
        return path;
    };
    const std::string model = write("m.gguf", 1);
    const std::string no_mtp = write("no-mtp.gguf", 0);
    const auto pick = [&](const std::string & path, size_t mib) {
        common_card_preset_auto_input in;
        std::string why;
        in.model_path = path;
        in.arch = "qwen35";
        in.n_layer = n_layer;
        in.n_embd = n_embd;
        in.gpu_mib = {mib};
        return common_card_preset_small_moe(in, why);
    };
    assert(pick(model, 10240).empty()); // no map beside it
    std::ofstream(dir / "lsa-qwen38-27b-d2048.gguf") << "map";
    assert(pick(model, 7859).empty()); // 8dense also names an overlay file: without it a plain start stays plain
    std::ofstream(dir / "mtp-dm.gguf") << "overlay";
    assert(pick(model, 7859) == "8dense" && pick(model, 9871) == "10dense" && pick(model, 11909) == "12dense");
    assert(pick(model, 15950).empty() && pick(model, 24126).empty());
    assert(pick(no_mtp, 9871).empty());

    // a launch of its own: no option left in the environment by the cases above or by the machine
    for (const auto & entry : common_small_moe_environment()) {
        if (entry.compare(0, 6, "LLAMA_") == 0 || entry.compare(0, 5, "GGML_") == 0) {
            unsetenv(entry.substr(0, entry.find('=')).c_str());
        }
    }
    common_card_preset_test_gpus({9871});
    common_params plain;
    assert(test_parse_server({"-m", model}, plain));
    // the plain start is the named preset: every value comes from the preset's own entry
    common_params named;
    assert(test_parse_server({"-m", model, "--preset", "10dense"}, named));
    assert(plain.card_preset == "10dense" && plain.card_preset_plain_start && plain.n_ctx > 0);
    assert(plain.n_ctx == named.n_ctx && plain.n_ubatch == named.n_ubatch && plain.cache_type_s == named.cache_type_s &&
           plain.speculative.types == named.speculative.types && plain.speculative.draft.n_max == named.speculative.draft.n_max);
    common_params own;
    assert(test_parse_server({"-m", model, "-ngl", "20"}, own));
    assert(own.card_preset.empty());
    common_card_preset_test_gpus({});

    // a file the card cannot hold (a sparse file: nothing is written)
    std::filesystem::resize_file(model, 20ull << 30);
    assert(pick(model, 9871).empty());

    // the embedding table stays in host memory and does not count, unless the output is built from it on the card
    const auto write_tensors = [&](const char * name, bool own_output) {
        const std::string path = (dir / name).string();
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_u32(g, "qwen35.block_count", n_layer + 1);
        gguf_set_val_u32(g, "qwen35.embedding_length", n_embd);
        gguf_set_val_u32(g, "qwen35.nextn_predict_layers", 1);
        ggml_context * c = ggml_init({ 8u << 20, nullptr, false });
        const auto add = [&](const char * tensor_name, int64_t n) {
            ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I8, n);
            ggml_set_name(t, tensor_name);
            std::memset(t->data, 0, n);
            gguf_add_tensor(g, t);
        };
        add("token_embd.weight", 4 << 20);
        if (own_output) {
            add("output.weight", 32);
        }
        assert(gguf_write_to_file(g, path.c_str(), false));
        gguf_free(g);
        ggml_free(c);
        std::filesystem::resize_file(path, (9871ull + 2) << 20); // 2 MiB over the card, 4 MiB of it the table
        return path;
    };
    assert(pick(write_tensors("embd.gguf", true), 9871) == "10dense");
    assert(pick(write_tensors("tied.gguf", false), 9871).empty());
    std::filesystem::remove_all(dir);
}

static void test_small_card_ub(void) {
    printf("test-arg-parser: LLAMA_UB_SMALL_CARD_CEILING\n\n");
    unsetenv("LLAMA_UB_SMALL_CARD_CEILING");
    assert(common_ub_small_card_ceiling(16384, 4096) == 0); // off by default
    for (const char * bad : {"", "0", "32", "-5", "2048x", "99999999"}) {
        setenv("LLAMA_UB_SMALL_CARD_CEILING", bad, true);
        assert(common_ub_small_card_ceiling(16384, 4096) == 0);
    }
    setenv("LLAMA_UB_SMALL_CARD_CEILING", "2048", true);
    assert(common_ub_small_card_ceiling(16384, 4096) == 2048);
    assert(common_ub_small_card_ceiling(8192, 1024) == 1024); // the model's own ceiling holds
    assert(common_ub_small_card_ceiling(24126, 4096) == 0);   // the 24 GB class has its table
    assert(common_ub_small_card_ceiling(0, 4096) == 0);       // no card
    unsetenv("LLAMA_UB_SMALL_CARD_CEILING");
}

static void test_small_moe_preset(void) {
    printf("test-arg-parser: LLAMA_SMALL_CARD_MOE_PRESET\n\n");
    if (!common_arch_defaults_enabled()) {
        return;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("llama-small-moe-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string model = test_write_inkling_header(dir);
    // a launch of its own: no option left in the environment by the cases above or by the machine
    for (const auto & entry : common_small_moe_environment()) {
        if (entry.compare(0, 6, "LLAMA_") == 0 || entry.compare(0, 5, "GGML_") == 0) {
            unsetenv(entry.substr(0, entry.find('=')).c_str());
        }
    }

    // the card: one Inkling card below the 16 GB class
    {
        std::string why, row;
        common_card_preset_auto_input in;
        in.arch = "inkling2";
        assert(common_arch_shape(in.arch, in.n_layer, in.n_embd, row));
        for (const auto & c : std::vector<std::pair<std::vector<size_t>, std::string>>{
                {{8192}, "8ink"}, {{10240}, "10ink"}, {{12288}, "12ink"}, {{16384}, ""}, {{24576}, ""}, {{6144}, ""},
                {{12288, 12288}, ""}}) {
            in.gpu_mib = c.first;
            assert(common_card_preset_small_moe(in, why) == c.second);
        }
        in.arch = "qwen4exp";
        assert(common_arch_shape(in.arch, in.n_layer, in.n_embd, row));
        in.gpu_mib = {10240};
        assert(common_card_preset_small_moe(in, why).empty());
    }

    common_card_preset_test_gpus({10240});
    setenv("LLAMA_SMALL_CARD_MOE_PRESET", "1", 1);
    common_params base;
    assert(test_parse_server({"-m", model}, base));
    assert(base.card_preset == "10ink" && base.card_preset_plain_start && base.n_ctx == 262144 && base.n_ubatch == 1024);
    common_params harmless;
    assert(test_parse_server({"-m", model, "--host", "0.0.0.0", "--port", "1234", "--temp", "0.5", "--jinja", "-v"}, harmless));
    assert(harmless.card_preset == "10ink");

    // several users: the context, users and placement stay today's; only the preset's prompt rows and upload variables
    {
        const auto users = [&](const std::vector<std::string> & args, int32_t ub, int32_t b, size_t n_env) {
            std::vector<std::string> argv = {"-m", model};
            argv.insert(argv.end(), args.begin(), args.end());
            common_params p;
            assert(test_parse_server(argv, p));
            printf("users-stream | %zu args, -np %d | rows %d, -b %d, %zu variables\n",
                    args.size(), p.n_parallel, p.users_stream_ubatch, p.users_stream_batch, p.users_stream_env.size());
            assert(p.users_stream_ubatch == ub && p.users_stream_batch == b && p.users_stream_env.size() == n_env);
            if (ub > 0) {
                assert(p.card_preset.empty() && !p.card_preset_plain_start && p.n_ubatch_auto && p.n_ubatch == 512);
                assert(p.card_preset_today->users_stream_ubatch == 0 && p.card_preset_today->n_parallel == p.n_parallel);
                assert(p.n_ctx == p.card_preset_today->n_ctx && p.cache_type_s == p.card_preset_today->cache_type_s);
                assert(getenv("LLAMA_PINHOST") == nullptr); // set by the load, not by parsing
            }
        };
        users({"-np", "2"}, 1024, 4096, 2);
        users({"-np", "4"}, 1024, 4096, 2);
        users({"-np", "2", "-c", "65536"}, 1024, 4096, 2);
        common_card_preset_test_gpus({11909});
        users({"-np", "2"}, 2048, 16384, 3);
        users({"-np", "4"}, 2048, 16384, 3);
        common_card_preset_test_gpus({7859});
        users({"-np", "2"}, 1024, 4096, 2);
        for (const size_t mib : {15950, 24126}) {
            common_card_preset_test_gpus({mib});
            users({"-np", "2"}, 0, 0, 0);
        }
        common_card_preset_test_gpus({10240, 10240});
        users({"-np", "2"}, 0, 0, 0);
        common_card_preset_test_gpus({10240});
        users({"-np", "1"}, 0, 0, 0);
        users({}, 0, 0, 0); // the one-user rule
        users({"-np", "2", "-ub", "1024"}, 0, 0, 0);
        users({"-np", "2", "-b", "4096"}, 0, 0, 0);
        users({"-np", "2", "-ngl", "99"}, 0, 0, 0);
        users({"-np", "2", "--cpu-moe"}, 0, 0, 0);
        common_params refused;
        assert(!test_parse_server({"-m", model, "-np", "2", "--preset", "10ink"}, refused)); // the preset still refuses users
        for (const auto & off : {std::pair<const char *, const char *>{"LLAMA_SMALL_CARD_MU_STREAM", "0"},
                {"LLAMA_SMALL_CARD_MOE_PRESET", "0"}, {"LLAMA_DEFAULTS", "legacy"}, {"LLAMA_PINHOST", "0"}}) {
            const char * was = getenv(off.first);
            const std::string keep = was ? was : "";
            setenv(off.first, off.second, 1);
            users({"-np", "2"}, 0, 0, 0);
            if (was) {
                setenv(off.first, keep.c_str(), 1);
            } else {
                unsetenv(off.first);
            }
        }

        // a load that fails with the streamer's rows is loaded again as today
        common_params p;
        assert(test_parse_server({"-m", model, "-np", "2"}, p) && p.users_stream_ubatch == 1024);
        int loads = 0;
        common_small_moe_load(p, [](const common_params &) { return true; }, [&](common_params & q) {
            if (++loads == 1) {
                assert(q.users_stream_ubatch == 1024 && std::string(getenv("LLAMA_PINHOST")) == "auto");
                return false;
            }
            assert(q.users_stream_ubatch == 0 && q.n_parallel == 2 && std::string(getenv("LLAMA_PINHOST") ? getenv("LLAMA_PINHOST") : "").empty());
            return true;
        });
        assert(loads == 2);
        unsetenv("LLAMA_PINHOST");
        unsetenv("LLAMA_INK_STREAM_DIRECT");
    }

    // a context size alone, at or below the preset's, is kept exactly and the rest is the preset's: from each source
    for (const std::string & ctx : {std::string("32768"), std::string("262144")}) {
        auto check = [&](const common_params & p) {
            assert(p.card_preset == "10ink" && p.card_preset_plain_start && p.n_ctx == std::stoi(ctx));
            assert(!p.card_preset_ctx_default && p.n_ubatch == 1024 && p.card_preset_kv_default);
            assert(p.card_preset_today && p.card_preset_today->n_ctx == std::stoi(ctx));
        };
        common_params by_cli, by_env, by_ini, more;
        assert(test_parse_server({"-m", model, "-c", ctx}, by_cli));
        check(by_cli);
        setenv("LLAMA_ARG_CTX_SIZE", ctx.c_str(), 1);
        assert(test_parse_server({"-m", model}, by_env));
        check(by_env);
        unsetenv("LLAMA_ARG_CTX_SIZE");
        test_with_config(dir, "ctx-size = " + ctx + "\n", [&]() {
            assert(test_parse_server({"-m", model}, by_ini));
            check(by_ini);
        });
        assert(test_parse_server({"-m", model, "-c", ctx, "-b", "1024"}, more));
        assert(more.card_preset.empty() && more.n_ctx == std::stoi(ctx));
    }

    // one line per option and source: each keeps today's start
    struct row { const char * arg; const char * value; const char * ini; };
    const std::vector<row> rows = {
        {"--ctx-size", "0", nullptr}, {"--ctx-size", "262145", nullptr}, {"--batch-size", "1024", nullptr}, {"--ubatch-size", "256", nullptr},
        {"--parallel", "1", nullptr}, {"--parallel", "-1", nullptr}, {"--slot-ctx", "8192", nullptr},
        {"--kv-unified-per-slot", "8192", nullptr}, {"--kv-unified", nullptr, nullptr}, {"--gpu-layers", "10", nullptr},
        {"--n-cpu-moe", "4", nullptr}, {"--cpu-moe", nullptr, nullptr}, {"--override-tensor", "blk=CPU", nullptr},
        {"--moe-cache", "off", nullptr}, {"--moe-cache-mib", "512", nullptr}, {"--op-offload", nullptr, nullptr},
        {"--cache-type-k", "q8_0", nullptr}, {"--cache-type-v", "q8_0", nullptr}, {"--no-kv-offload", nullptr, nullptr},
        {"--fit", "off", nullptr}, {"--fit-target", "500", nullptr}, {"--fit-ctx", "4096", nullptr},
        {"--split-mode", "none", nullptr}, {"--tensor-split", "1", nullptr}, {"--device", "none", nullptr},
        {"--main-gpu", "0", nullptr}, {"--spec-type", "none", nullptr}, {"--model-draft", "draft.gguf", nullptr},
        {"--spec-draft-ubatch", "32", nullptr}, {"--flash-attn", "on", nullptr}, {"--cache-ram", "0", nullptr},
        {"--swa-full", nullptr, nullptr},
    };
    common_params listing;
    const auto ctx_arg = common_params_parser_init(listing, LLAMA_EXAMPLE_SERVER);
    // the whole allow-list, over every option there is: nothing gets in unseen
    std::set<std::string> allowed;
    for (const auto & opt : ctx_arg.options) {
        for (const auto & names : {opt.args, opt.args_neg}) {
            for (const char * arg : names) {
                if (common_small_moe_harmless(arg)) {
                    allowed.insert(arg);
                }
            }
        }
    }
    std::string list;
    for (const auto & a : allowed) {
        list += a + " ";
    }
    printf("small-moe | allowed: %s\n", list.c_str());
    fflush(stdout);
    assert(list == "--alias --api-key --api-key-file --api-prefix --cache-disk-limit --cache-disk-path --chat-template --chat-template-file --chat-template-kwargs --frequency-penalty --hf-file --hf-repo --hf-token --host --jinja --log-colors --log-disable --log-file --log-prefix --log-timestamps --log-verbosity --metrics --min-p --model --n-predict --no-cache-disk --no-perf --offline --path --perf --port --predict --presence-penalty --reasoning --reasoning-format --repeat-penalty --seed --slots --temp --temperature --threads --threads-batch --threads-http --timeout --top-k --top-p --verbose --verbosity --webui ");
    int bad = 0;
    for (const auto & r : rows) {
        std::string env_name;
        for (const auto & opt : ctx_arg.options) {
            for (const auto & names : {opt.args, opt.args_neg}) {
                for (const char * arg : names) {
                    if (std::string(arg) == r.arg && opt.env) {
                        env_name = opt.env;
                        if (std::find(opt.args_neg.begin(), opt.args_neg.end(), arg) != opt.args_neg.end()) {
                            env_name = "LLAMA_ARG_NO_" + env_name.substr(strlen("LLAMA_ARG_"));
                        }
                    }
                }
            }
        }
        const std::string value = r.value ? r.value : "true";
        // 1 = today's start, 0 = the preset was taken, -1 = not accepted from this source
        auto run = [&](std::vector<std::string> args) {
            common_params p;
            try {
                if (!test_parse_server(args, p)) {
                    return -1;
                }
            } catch (const std::exception &) {
                return -1;
            }
            return p.card_preset.empty() && !p.card_preset_plain_start ? 1 : 0;
        };
        std::vector<std::string> cli = {"-m", model, r.arg};
        if (r.value) {
            cli.push_back(r.value);
        }
        const int by_cli = run(cli);
        int by_env = -1;
        if (!env_name.empty()) {
            setenv(env_name.c_str(), value.c_str(), 1);
            by_env = run({"-m", model});
            unsetenv(env_name.c_str());
        }
        int by_ini = -1;
        test_with_config(dir, std::string(r.arg + 2) + " = " + value + "\n", [&]() { by_ini = run({"-m", model}); });
        auto text = [](int v) { return v == 1 ? "today" : v == 0 ? "PRESET" : "n/a"; };
        printf("small-moe | %-22s %-8s | command line %-6s | environment %-6s | config.ini %-6s\n",
                r.arg, value.c_str(), text(by_cli), text(by_env), text(by_ini));
        bad += by_cli != 1 || by_ini != 1 || (!env_name.empty() && by_env != 1);
        fflush(stdout);
    }
    assert(bad == 0);
    setenv("LLAMA_SMALL_CARD_MOE_PRESET", "0", 1);
    common_params off;
    assert(test_parse_server({"-m", model}, off));
    assert(off.card_preset.empty() && !off.card_preset_plain_start);
    unsetenv("LLAMA_SMALL_CARD_MOE_PRESET");
    common_params by_default; // on without the variable
    assert(test_parse_server({"-m", model}, by_default));
    assert(by_default.card_preset == "10ink" && by_default.card_preset_plain_start);
    // -hf takes the same preset from the resolved file and stays -hf; a key file that can be read once (<(...)) is
    // read once, and the key is there both with the preset and in the parameters to fall back to
    common_card_preset_test_hf_file(model);
    for (const auto & how : {std::vector<std::string>{"-hf", "user/inkling"}, std::vector<std::string>{"-m", model}}) {
        int fd[2];
        assert(pipe(fd) == 0);
        assert(write(fd[1], "secret-key\n", 11) == 11);
        close(fd[1]);
        common_params keyed;
        std::vector<std::string> args = how;
        args.push_back("--api-key-file");
        args.push_back("/dev/fd/" + std::to_string(fd[0]));
        assert(test_parse_server(args, keyed));
        close(fd[0]);
        assert(keyed.card_preset == "10ink" && keyed.card_preset_plain_start && keyed.n_ctx == 262144);
        assert(keyed.api_keys == std::vector<std::string>{"secret-key"});
        assert(keyed.card_preset_today && keyed.card_preset_today->card_preset.empty());
        assert(keyed.card_preset_today->api_keys == keyed.api_keys);
        common_params back = *keyed.card_preset_today; // as the server does once -hf has named its file
        back.model.path = model;
        common_ink_kv44_default(back);
        assert(back.sj_kvarn_bits_k == 4 && back.sj_kvarn_bits_v == 4);
        if (how[0] == "-hf") {
            assert(keyed.model.path.empty() && keyed.model.hf_repo == "user/inkling");
        }
    }
    common_card_preset_test_hf_file("");
    setenv("LLAMA_DEFAULTS", "legacy", 1);
    for (const char * off_word : {"off", "false"}) {
        setenv("LLAMA_SMALL_CARD_MOE_PRESET", off_word, 1);
        common_params by_word;
        assert(test_parse_server({"-m", model}, by_word));
        assert(by_word.card_preset.empty() && !by_word.card_preset_plain_start);
    }
    unsetenv("LLAMA_SMALL_CARD_MOE_PRESET");
    common_params legacy;
    assert(test_parse_server({"-m", model}, legacy));
    assert(legacy.card_preset.empty() && !legacy.card_preset_plain_start);
    unsetenv("LLAMA_DEFAULTS");
    common_card_preset_test_gpus({});

    // the fallback, in this process: with the loader and the fit stood in
    {
        setenv("LLAMA_SMALL_CARD_MOE_PRESET", "1", 1);
        common_card_preset_test_gpus({10240});
        common_params chosen;
        assert(test_parse_server({"-m", model}, chosen));
        assert(chosen.card_preset == "10ink" && chosen.card_preset_today && chosen.card_preset_today->card_preset.empty());
        unsetenv("LLAMA_DEEPCTX_LADDER");
        struct kase { const char * name; bool fits; int first_load; }; // first_load: 1 loads, 0 fails, -1 throws
        for (const auto & k : std::vector<kase>{{"does not fit", false, 1}, {"context not created", true, 0},
                {"load throws", true, -1}, {"fits and loads", true, 1}}) {
            common_params p = chosen;
            std::vector<std::string> loads;
            common_card_preset_apply_env(p); // the server sets the preset's environment before it loads
            common_small_moe_load(p, [&](const common_params &) { return k.fits; }, [&](common_params & q) {
                loads.push_back(q.card_preset);
                if (!q.card_preset.empty() && k.first_load < 0) {
                    throw std::runtime_error("stand-in failure");
                }
                return q.card_preset.empty() || k.first_load == 1;
            });
            const std::string want = !k.fits ? "," : k.first_load == 1 ? "10ink," : "10ink,,";
            std::string got;
            for (const auto & l : loads) {
                got += l + ",";
            }
            printf("small-moe | fallback: %-20s | loads [%s] | ends with %s\n", k.name, got.c_str(),
                    p.card_preset.empty() ? "today's start" : "the preset");
            assert(got == want);
            assert(p.card_preset.empty() == (got != "10ink,"));
            assert((std::getenv("LLAMA_DEEPCTX_LADDER") == nullptr) == p.card_preset.empty());
            unsetenv("LLAMA_DEEPCTX_LADDER");
        }
        // the real loader on a file that cannot load: ends on today's parameters, no throw
        common_params real = chosen;
        try {
            common_init_from_params(real);
        } catch (const std::exception &) {
        }
        assert(real.card_preset.empty() && !real.card_preset_today);
        // a variable that is no option's own and may change memory keeps today's start
        setenv("LLAMA_KV_TIER_RESERVE_MIB", "1", 1);
        common_params raw;
        assert(test_parse_server({"-m", model}, raw));
        assert(raw.card_preset.empty());
        unsetenv("LLAMA_KV_TIER_RESERVE_MIB");
        unsetenv("LLAMA_SMALL_CARD_MOE_PRESET");
        common_card_preset_test_gpus({});
    }
    std::filesystem::remove_all(dir);
}

#endif

static void test(void) {
    common_params params;
    {
        const size_t MiB = 1024 * 1024;
        assert(common_fit_preset_target(9873 * MiB, 9542 * MiB, 1024 * MiB) == 693 * MiB);
        assert(common_fit_preset_target(9873 * MiB, 9542 * MiB, 500 * MiB) == 169 * MiB);
        assert(common_fit_preset_target(9873 * MiB, 9873 * MiB, 1024 * MiB) == 1024 * MiB);
        assert(common_fit_preset_target(8192 * MiB, 7000 * MiB, 500 * MiB) == 0);
        assert(common_fit_preset_target(0, 0, 500 * MiB) == 500 * MiB);
    }

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    {
        // -b 1 with MTP: the context raises n_batch to n_rs_seq + 2, and the output rows must follow it
        // (v0.6.3.6 sized them from -b and aborted on the first verify: n_outputs_max <= cparams.n_outputs_max)
        common_params b1;
        b1.n_batch = b1.n_ubatch = 1;
        b1.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        b1.speculative.draft.n_max = 4;
        assert(common_context_n_batch(b1) == 6);
        assert(common_context_params_to_llama(b1).n_batch == 6);
        assert_output_limits(common_context_n_batch(b1), 1, 4, 5, 5);
        b1.speculative.types.clear();
        assert(common_context_n_batch(b1) == 1);
    }
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }
    }

#ifndef _WIN32
    {
        const char * saved_env = std::getenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN");
        const bool had_env = saved_env != nullptr;
        const std::string saved = saved_env ? saved_env : "";
        common_params base;
        base.n_parallel = 1;
        base.n_batch = 4096;
        base.n_ubatch = 1024;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };
        unsetenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN");
        assert(common_base_params_to_speculative(base).n_ubatch == 1024);
        setenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN", "0", 1);
        assert(common_base_params_to_speculative(base).n_ubatch == 1024);
        setenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN", "1", 1);
        const auto draft = common_base_params_to_speculative(base);
        assert(draft.n_batch == 4096);
        assert(draft.n_ubatch == 64);
        assert(common_context_params_to_llama(draft).n_ubatch == 64);
        for (int width = 1; width <= 8; ++width) {
            base.n_ubatch = width;
            assert(common_base_params_to_speculative(base).n_ubatch == width);
        }
        base.n_ubatch = 0;
        assert(common_base_params_to_speculative(base).n_ubatch == 64);
        base.n_ubatch = 1024;
        // an explicit smaller --spec-draft-n-ubatch stays; a larger one is still capped at 64
        base.speculative.draft.n_ubatch = 8;
        assert(common_base_params_to_speculative(base).n_ubatch == 8);
        base.speculative.draft.n_ubatch = 512;
        assert(common_base_params_to_speculative(base).n_ubatch == 64);
        base.speculative.draft.n_ubatch = -1;
        base.n_parallel = 2;
        assert(common_base_params_to_speculative(base).n_ubatch == 1024);
        base.n_parallel = 1;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
        assert(common_base_params_to_speculative(base).n_ubatch == 1024);
        if (had_env) {
            setenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN", saved.c_str(), 1);
        } else {
            unsetenv("LLAMA_MTP_DRAFT_COMPUTE_LEAN");
        }
    }
#endif

    // DFUB: an auto DFlash draft ub is capped on small cards; an explicit -ubd, a 24 GB card and DSpark keep theirs
    {
        auto set_env = [](const char * k, const char * v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
        };
        const char * saved_env = std::getenv("LLAMA_DFLASH_DRAFT_UB");
        const bool had_env = saved_env != nullptr;
        const std::string saved = saved_env ? saved_env : "";
        set_env("LLAMA_DFLASH_DRAFT_UB", nullptr);
        common_params base;
        base.n_parallel  = 1;
        base.n_batch     = 2048;
        base.n_ubatch    = 512;
        base.card_preset = "10gb";
        base.speculative.draft.mparams.path = "dflash.gguf";
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        const auto draft = common_base_params_to_speculative(base);
        assert(draft.n_ubatch == 64 && draft.n_batch == 2048);
        assert(common_context_params_to_llama(draft).n_ubatch == 64);
        base.n_parallel = 2;
        assert(common_base_params_to_speculative(base).n_ubatch == 64);
        base.n_parallel = 4;
        assert(common_base_params_to_speculative(base).n_ubatch == 128);
        base.n_parallel = 1;
        base.n_ubatch = 32; // a smaller main ub stays
        assert(common_base_params_to_speculative(base).n_ubatch == 32);
        base.n_ubatch = 512;
        base.speculative.draft.n_ubatch = 256; // explicit -ubd wins
        assert(common_base_params_to_speculative(base).n_ubatch == 256);
        base.speculative.draft.n_ubatch = 0; // -ubd 0 = the main -ub
        assert(common_base_params_to_speculative(base).n_ubatch == 512);
        base.speculative.draft.n_ubatch = -1;
        base.card_preset = "24gb";
        assert(common_base_params_to_speculative(base).n_ubatch == 512);
        set_env("LLAMA_DFLASH_DRAFT_UB", "128");
        assert(common_base_params_to_speculative(base).n_ubatch == 128);
        base.card_preset = "10gb";
        set_env("LLAMA_DFLASH_DRAFT_UB", "0");
        assert(common_base_params_to_speculative(base).n_ubatch == 512);
        set_env("LLAMA_DFLASH_DRAFT_UB", nullptr);
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        assert(common_base_params_to_speculative(base).n_ubatch == 512);
        if (had_env) {
            set_env("LLAMA_DFLASH_DRAFT_UB", saved.c_str());
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    {
        const auto ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER);
        bool found = false;
        for (const auto & opt : ctx.options) {
            if (std::find(opt.args.begin(), opt.args.end(), std::string("--moe-skip-tail")) != opt.args.end()) {
                assert(opt.help.empty());
                assert(opt.env && std::string(opt.env) == "LLAMA_ARG_MOE_SKIP_TAIL");
                found = true;
            }
        }
        assert(found);
    }
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    // launcher RAM-only fit (LLAMA_LAUNCHER_FIT_RAM): applied before the CLI / LLAMA_ARG_FIT, which still win
    {
        const std::string saved_launcher = common_get_env("LLAMA_LAUNCHER_FIT_RAM");
        const std::string saved_fit = common_get_env("LLAMA_ARG_FIT");
        common_set_env("LLAMA_ARG_FIT", "");
        auto check_fit = [&](std::vector<std::string> args, bool device, bool ram, bool full) {
            common_params parsed;
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), parsed, LLAMA_EXAMPLE_SERVER));
            const llama_model_params mp = common_model_params_to_llama(parsed);
            assert(common_params_should_fit_device_memory(parsed) == device);
            assert(mp.fit_ram == ram);
            assert(mp.fit_ram_full_arena == full);
        };
        common_set_env("LLAMA_LAUNCHER_FIT_RAM", "1");
        check_fit({"binary_name"}, false, true, true);
        check_fit({"binary_name", "--fit", "on"}, true, true, false);
        check_fit({"binary_name", "-fit", "off"}, false, false, false);
        common_set_env("LLAMA_ARG_FIT", "on");
        check_fit({"binary_name"}, true, true, false);
        check_fit({"binary_name", "--fit", "off"}, false, false, false);
        common_set_env("LLAMA_ARG_FIT", "off");
        check_fit({"binary_name"}, false, false, false);
        check_fit({"binary_name", "--fit", "on"}, true, true, false);
        common_set_env("LLAMA_ARG_FIT", "");
        common_set_env("LLAMA_LAUNCHER_FIT_RAM", "0");
        check_fit({"binary_name"}, false, false, false);
        check_fit({"binary_name", "--fit", "on"}, true, true, false);
        common_set_env("LLAMA_LAUNCHER_FIT_RAM", "");
        check_fit({"binary_name"}, true, true, false);   // unset: base behaviour
        common_set_env("LLAMA_ARG_FIT", saved_fit);
        common_set_env("LLAMA_LAUNCHER_FIT_RAM", saved_launcher);
    }

    // v0.9.2.2 bug-bash targeted assertions: nemochonk single-slot, LLAMA_DEFAULTS=legacy arch-defaults, --decensor-strength
    {
        // server slot count when -np is not given: 1 for every model
        {
            common_params p;
            p.n_parallel = -1;
            assert(common_server_default_slots(p, /*legacy=*/false) == 1);
            assert(common_server_default_slots(p, /*legacy=*/true) == common_params::n_parallel_auto_slots);
            p.embedding = true;
            assert(common_server_default_slots(p, false) == common_params::n_parallel_auto_slots);
            p.embedding = false;
            p.kv_unified_set = true;
            assert(common_server_default_slots(p, false) == common_params::n_parallel_auto_slots);
            p.kv_unified_set = false;
            p.kv_unified_per_slot = 8192;
            assert(common_server_default_slots(p, false) == common_params::n_parallel_auto_slots);
            p.kv_unified_per_slot = 0;
            p.slot_ctx = { 4096, 4096 };
            assert(common_server_default_slots(p, false) == common_params::n_parallel_auto_slots);
            p.slot_ctx.clear();
            p.n_parallel = 1;
            assert(common_server_default_slots(p, true) == 1);
            p.n_parallel = 4;
            assert(common_server_default_slots(p, false) == 4);
        }

        assert( common_arch_defaults_enabled_from(nullptr, /*defaults_legacy=*/false));
        assert(!common_arch_defaults_enabled_from(nullptr, /*defaults_legacy=*/true));
        assert( common_arch_defaults_enabled_from("",      /*defaults_legacy=*/false));
        assert(!common_arch_defaults_enabled_from("",      /*defaults_legacy=*/true));
        assert(!common_arch_defaults_enabled_from("0",     /*defaults_legacy=*/false));
        assert( common_arch_defaults_enabled_from("1",     /*defaults_legacy=*/true));

        auto parse_ds = [&](const std::string & val, float & out_s) {
            common_params parsed;
            std::vector<std::string> args = { "binary_name", "--decensor-strength", val };
            const bool ok = common_params_parse(args.size(), list_str_to_char(args).data(), parsed, LLAMA_EXAMPLE_SERVER);
            out_s = parsed.decensor_strength;
            return ok;
        };
        float ds = -1.0f;
        assert(!parse_ds("nan",    ds));
        assert(!parse_ds("inf",    ds));
        assert(!parse_ds("-inf",   ds));
        assert(!parse_ds("-0.1",   ds));
        assert(!parse_ds("1.0abc", ds));
        assert(!parse_ds("",       ds));
        assert( parse_ds("0",      ds) && ds == 0.0f);
        assert( parse_ds("0.0",    ds) && ds == 0.0f);
        assert( parse_ds("1.5",    ds) && std::fabs(ds - 1.5f) < 1e-6f);
    }

    {
        auto parse_card = [&](std::vector<std::string> args, common_params & out, llama_example ex = LLAMA_EXAMPLE_SERVER) {
            args.insert(args.begin(), "test-arg-parser");
            return common_params_parse(args.size(), list_str_to_char(args).data(), out, ex);
        };
        {
            const std::string saved = common_get_env("LLAMA_SPEC_DRAFT_P_MIN");
            const std::string legacy = common_get_env("LLAMA_ARG_SPEC_DRAFT_P_MIN");
            common_set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN", "");
            common_set_env("LLAMA_SPEC_DRAFT_P_MIN", "0.25");
            common_params env;
            assert(parse_card({}, env));
            assert(env.speculative.draft.p_min == 0.0f);
            assert(!(env.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_P_MIN));
            auto draft = env.speculative.draft;
            assert(!common_speculative_mtp_head_confidence(draft, nullptr));
            assert(!common_speculative_mtp_head_confidence(draft, "other"));
            assert(draft.p_min == 0.0f);
            assert(common_speculative_mtp_head_confidence(draft, "nemochonk") && draft.p_min == 0.25f);

            common_set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN", "0.75");
            common_params both;
            assert(parse_card({}, both));
            assert(both.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_P_MIN);
            draft = both.speculative.draft;
            assert(!common_speculative_mtp_head_confidence(draft, "other") && draft.p_min == 0.75f);
            assert(common_speculative_mtp_head_confidence(draft, "nemochonk") && draft.p_min == 0.25f);
            for (const char * flag : {"--spec-draft-p-min", "--draft-p-min"}) {
                common_params cli;
                assert(parse_card({flag, "0"}, cli));
                assert(!common_speculative_mtp_head_confidence(cli.speculative.draft, "nemochonk"));
                assert(cli.speculative.draft.p_min == 0.0f);
            }
            for (const char * bad : {"-0.1", "1.01", "nan", "0.5x"}) {
                common_set_env("LLAMA_SPEC_DRAFT_P_MIN", bad);
                draft = both.speculative.draft;
                assert(common_speculative_mtp_head_confidence(draft, "nemochonk") && draft.p_min == 0.75f);
            }
            common_set_env("LLAMA_SPEC_DRAFT_P_MIN", "");
            common_params cli;
            assert(parse_card({"--spec-draft-p-min", "0.5x"}, cli));
            assert(cli.speculative.draft.p_min == 0.5f);
            common_set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN", legacy);
            common_set_env("LLAMA_SPEC_DRAFT_P_MIN", saved);
        }
        // --preset auto: size class and family -> preset name (pure part), and the errors of the resolver
        // Muse Glimmer: the 10 and 24 GB classes only; other cards get no preset
        assert(common_card_preset_auto_pick("glim", 24576) == "24glim");
        assert(common_card_preset_auto_pick("glim", 49152) == "24glim");
        assert(common_card_preset_auto_pick("glim", 10240) == "10glim");
        assert(common_card_preset_auto_pick("glim", 8192).empty());
        assert(common_card_preset_auto_pick("glim", 12288).empty());
        assert(common_card_preset_auto_pick("glim", 16384).empty());
        assert(common_card_preset_get("10glim").options.front().second == "250112");
        assert(common_card_preset_get("24glim").options.front().second == "131072");
        assert(common_card_preset_supports_multiuser("10glim") && common_card_preset_supports_multiuser("24glim"));
        assert(common_card_preset_auto_pick("ink", 24576) == "24ink");
        assert(common_card_preset_auto_pick("ink", 23552) == "24ink");
        assert(common_card_preset_auto_pick("ink", 16384) == "12ink"); // no 16ink: the next smaller class
        assert(common_card_preset_auto_pick("ink", 12288) == "12ink");
        assert(common_card_preset_auto_pick("ink", 10240) == "10ink");
        assert(common_card_preset_auto_pick("ink", 8192) == "8ink");
        assert(common_card_preset_auto_pick("dense", 24576) == "24dense");
        assert(common_card_preset_auto_pick("dense", 16384) == "16dense");
        assert(common_card_preset_auto_pick("dense", 12288) == "12dense");
        assert(common_card_preset_auto_pick("dense", 10240) == "10dense");
        assert(common_card_preset_auto_pick("dense", 8192) == "8dense");
        assert(common_card_preset_auto_pick("dense", 6144).empty());
        assert(common_card_preset_auto_pick("qwen4", 16384) == "16qwen4");
        assert(common_card_preset_auto_pick("qwen4", 12288) == "12qwen4");
        assert(common_card_preset_auto_pick("qwen4", 10240) == "10qwen4");
        assert(common_card_preset_auto_pick("qwen4", 8192) == "8qwen4");
        assert(common_card_preset_auto_pick("qwen4", 6144).empty());
        // Real-world CUDA driver/context reserve readings from physical RTX 30xx GPUs (325-379 MiB below nominal)
        assert(common_card_preset_auto_pick("qwen4", 7859) == "8qwen4");   // 8 GB RTX 3070
        assert(common_card_preset_auto_pick("dense", 7859) == "8dense");
        assert(common_card_preset_auto_pick("ink",   7859) == "8ink");
        assert(common_card_preset_auto_pick("qwen4", 9877) == "10qwen4");  // 10 GB RTX 3080
        assert(common_card_preset_auto_pick("dense", 9877) == "10dense");
        assert(common_card_preset_auto_pick("ink",   9877) == "10ink");
        assert(common_card_preset_auto_pick("qwen4", 11909) == "12qwen4"); // 12 GB RTX 3080 Ti (low)
        assert(common_card_preset_auto_pick("qwen4", 11930) == "12qwen4"); // 12 GB RTX 3060
        assert(common_card_preset_auto_pick("qwen4", 11963) == "12qwen4"); // 12 GB RTX 3080 Ti (high)
        assert(common_card_preset_auto_pick("dense", 11909) == "12dense");
        assert(common_card_preset_auto_pick("ink",   11909) == "12ink");
        assert(common_card_preset_auto_pick("qwen4", 15950) == "16qwen4"); // 16 GB with CUDA reserve
        assert(common_card_preset_auto_pick("dense", 15950) == "16dense");
        // Exact class floor boundaries (768 MiB below nominal for 8/10/12/16 GB; 23552 for 24 GB)
        assert(common_card_preset_auto_pick("qwen4", 7424) == "8qwen4");
        assert(common_card_preset_auto_pick("qwen4", 7423).empty());
        assert(common_card_preset_auto_pick("qwen4", 9472) == "10qwen4");
        assert(common_card_preset_auto_pick("qwen4", 9471) == "8qwen4");
        assert(common_card_preset_auto_pick("qwen4", 11520) == "12qwen4");
        assert(common_card_preset_auto_pick("qwen4", 11519) == "10qwen4");
        assert(common_card_preset_auto_pick("qwen4", 15616) == "16qwen4");
        assert(common_card_preset_auto_pick("qwen4", 15615) == "12qwen4");
        assert(common_card_preset_auto_pick("dense", 23552) == "24dense");
        assert(common_card_preset_auto_pick("dense", 23551) == "16dense");
        {
            // Regression: 16qwen4 preset + small-card classifier + dense preset env defaults
            const auto p16q = common_card_preset_get("16qwen4");
            assert(p16q.name == "16qwen4" && p16q.ub_cap == 4096);
            const auto p16qh = common_card_preset_get("16qwen4-headless");
            assert(p16qh.name == "16qwen4");
            common_params cp16;
            cp16.card_preset = "16qwen4";
            assert(!common_is_small_card_preset_or_gpu(cp16));
            common_params cp16d;
            cp16d.card_preset = "16dense";
            assert(!common_is_small_card_preset_or_gpu(cp16d));
            auto has_env = [](const common_card_preset & p, const char * k, const char * v) {
                for (const auto & kv : p.env) {
                    if (kv.first == k && (v == nullptr || kv.second == v)) { return true; }
                }
                return false;
            };
            for (const char * dn : { "8dense", "10dense", "12dense", "16dense" }) {
                const auto dp = common_card_preset_get(dn);
                assert(!has_env(dp, "LLAMA_LSA_GRAPH_REUSE", "0"));
                assert(has_env(dp, "GGML_CUDA_AIF_STAGED_GEMM", "1"));
                assert(has_env(dp, "LLAMA_LSA_SHARED", "1"));
                assert(has_env(dp, "LLAMA_LSA_REFINE", "128"));
            }
            const auto p8d = common_card_preset_get("8dense");
            assert(has_env(p8d, "LLAMA_LSA_ADAPT", "0"));
            assert(has_env(p8d, "LLAMA_LSA_KEEP", "16384"));
        }
        assert(common_card_preset_auto_pick("", 24576).empty());
        assert(common_card_preset_auto_pick("nosuch", 24576).empty());
        {
            // the resolver's refusals, by message: it must never pick a preset for a model or a machine it cannot match
            auto refuses = [](common_card_preset_auto_input in, const char * text) {
                std::string why;
                try {
                    common_card_preset_auto_resolve(in, why);
                } catch (const std::invalid_argument & e) {
                    if (std::string(e.what()).find(text) != std::string::npos) {
                        return true;
                    }
                    printf("--preset auto: wrong refusal: %s (wanted: %s)\n", e.what(), text);
                }
                return false;
            };
            common_card_preset_auto_input dense;
            dense.model_path = "m.gguf"; dense.arch = "qwen35"; dense.n_layer = 64; dense.n_embd = 5120; dense.gpu_mib = {24576};
            common_card_preset_auto_input ink = dense;
            ink.arch = "inkling2_loop"; ink.n_layer = 24; ink.n_embd = 2304;
            common_card_preset_auto_input q4 = dense;
            q4.arch = "qwen4exp"; q4.n_layer = 40; q4.n_embd = 2048; q4.gpu_mib = {12288};
            std::string why;
            assert(common_card_preset_auto_resolve(dense, why) == "24dense" && why.find("smallest 24576 MiB") != std::string::npos);
            assert(common_card_preset_auto_resolve(ink, why) == "24ink");
            ink.arch = "inkling2";
            assert(common_card_preset_auto_resolve(ink, why) == "24ink");
            // Muse Glimmer: found by its architecture name, 10 and 24 GB cards only
            common_card_preset_auto_input glim = dense;
            {
                common_arch_spec_default row; // the Glimmer drafter row: present, and off until asked for
                assert(common_arch_spec_default_get("muse-glimmer", row) && row.opt_in && row.single_slot);
                assert(row.type == "draft-dflash" && row.model == "dflash-Muse-Glimmer-1.5-30B-ATX-2.0bpw.gguf");
                unsetenv("LLAMA_GLIMMER_DFLASH2");
                assert(common_arch_spec_default_killed(row));
                setenv("LLAMA_GLIMMER_DFLASH2", "1", 1);
                assert(!common_arch_spec_default_killed(row));
                unsetenv("LLAMA_GLIMMER_DFLASH2");
            }
            glim.arch = "muse-glimmer"; glim.n_layer = 52; glim.n_embd = 6656;
            assert(common_card_preset_auto_resolve(glim, why) == "24glim");
            glim.gpu_mib = {9877};
            assert(common_card_preset_auto_resolve(glim, why) == "10glim");
            for (size_t mib : {size_t(7859), size_t(11930), size_t(15950)}) {
                glim.gpu_mib = {mib};
                assert(common_card_preset_auto_resolve(glim, why).empty() && why.find("no Muse Glimmer") == 0);
            }
            assert(common_card_preset_auto_resolve(q4, why) == "12qwen4");
            q4.gpu_mib = {10240};
            assert(common_card_preset_auto_resolve(q4, why) == "10qwen4");
            q4.gpu_mib = {8192};
            assert(common_card_preset_auto_resolve(q4, why) == "8qwen4");
            // Real-card CUDA reserve readings resolve to the true card class (no crash on 8 GB, no downgrade on 10/12 GB)
            q4.gpu_mib = {7859};
            assert(common_card_preset_auto_resolve(q4, why) == "8qwen4");
            q4.gpu_mib = {9877};
            assert(common_card_preset_auto_resolve(q4, why) == "10qwen4");
            for (size_t mib : {size_t(11909), size_t(11930), size_t(11963)}) {
                q4.gpu_mib = {mib};
                assert(common_card_preset_auto_resolve(q4, why) == "12qwen4");
            }

            // another model under the same architecture name (a small dense model loads as qwen35 too)
            auto other = dense; other.n_layer = 32; other.n_embd = 4096;
            assert(refuses(other, "m.gguf is not Qwen3.8 27B (24dense) (32 layers, embedding 4096; the *dense presets were made for 64 layers, embedding 5120)"));
            other = dense; other.n_layer = 65; // the MTP layer counted as a model layer
            assert(refuses(other, "65 layers, embedding 5120"));
            other = ink; other.n_embd = 5120;
            assert(refuses(other, "is not Inkling 2 Mini (24 layers, embedding 5120; the *ink presets were made for 24 layers, embedding 2304)"));
            other = dense; other.n_layer = 0; other.n_embd = 0; // header without the keys
            assert(refuses(other, "0 layers, embedding 0"));
            other = dense; other.arch = "qwen35moe"; // a table row without a card preset
            assert(refuses(other, "no card preset for architecture 'qwen35moe'"));
            other = dense; other.arch = "llama";
            assert(refuses(other, "no card preset for architecture 'llama'"));
            other = dense; other.arch = "";
            assert(refuses(other, "no card preset for architecture ''"));
            other = dense; other.table_on = false;
            assert(refuses(other, "LLAMA_ARCH_DEFAULTS=0 turns off"));

            // cards
            other = dense; other.gpu_mib = {};
            assert(refuses(other, "no GPU found"));
            other = dense; other.gpu_mib = {24576, 8192};
            assert(refuses(other, "the visible GPUs differ in size (8192 and 24576 MiB); name the card(s) to use with --device"));
            other.device_given = true; // both named: no one-card preset
            assert(common_card_preset_auto_resolve(other, why).empty() && why.find("2 GPUs") != std::string::npos);
            other.gpu_mib = {24576}; // --device picked the 24 GB card of the pair
            assert(common_card_preset_auto_resolve(other, why) == "24dense");
            other = dense; other.gpu_mib = {24576, 24564}; // two 24 GB cards of different make: one class, no --device needed
            assert(common_card_preset_auto_resolve(other, why) == "24dense"); // as before from 24 GB up
            other = dense; other.gpu_mib = {24576, 24576};
            assert(common_card_preset_auto_resolve(other, why) == "24dense");
            for (size_t mib : {size_t(8192), size_t(10240), size_t(12288), size_t(16384)}) {
                other = dense; other.gpu_mib = {mib, mib};
                assert(common_card_preset_auto_resolve(other, why).empty() && why.find("2 GPUs") != std::string::npos);
            }
            auto q4_two = q4; q4_two.gpu_mib = {24576, 24576}; // there is no 24qwen4: as before, 16qwen4
            assert(common_card_preset_auto_resolve(q4_two, why) == "16qwen4");
            other = dense; other.gpu_mib = {6144};
            assert(refuses(other, "6144 MiB, below the 8 GB class"));

            // file access: no -m, and a path that is not a file
            for (const char * path : {"", "/nonexistent/x.gguf"}) {
                bool ok = false;
                try {
                    common_card_preset_auto(path, "", why);
                } catch (const std::invalid_argument & e) {
                    ok = std::string(e.what()).find("needs a local model file (-m FILE)") != std::string::npos;
                }
                assert(ok);
            }
            common_params none;
            assert(!parse_card({"--preset", "auto"}, none));
            assert(!parse_card({"--preset", "auto-headless", "-m", "/nonexistent/x.gguf"}, none));
            assert(!parse_card({"--preset", "auto", "headless", "-m", "/nonexistent/x.gguf"}, none));
        }
        for (const auto & args : std::vector<std::vector<std::string>>{
                {"--preset", "16qwen4"}, {"16qwen4"}, {"--preset", "16qwen4", "headless"},
                {"16qwen4", "headless"}, {"16qwen4-headless"}, {"--preset", "16qwen4-headless"}}) {
            common_params selected;
            assert(parse_card(args, selected));
            const bool headless = args.back() == "headless" || string_ends_with(args.back(), "-headless");
            assert(selected.card_preset == "16qwen4" && selected.card_preset_ctx_default && selected.fit_params);
            assert(selected.card_preset_headless == headless && selected.n_ctx == 262144);
            assert(!common_is_small_card_preset_or_gpu(selected));
            assert(common_default_draft_window_cap(1, common_is_small_card_preset_or_gpu(selected)) == 249856);
        }
        for (const std::string name : {"24dense", "16dense", "12dense", "10dense", "8dense"}) {
            for (const auto & args : std::vector<std::vector<std::string>>{
                    {"--preset", name}, {name}, {"--preset", name, "headless"},
                    {name, "headless"}, {name + "-headless"}, {"--preset", name + "-headless"},
                    {name, "headed"}, {"--preset", name, "headed"}}) {
                common_params selected;
                assert(parse_card(args, selected));
                const bool headless = name == "8dense" || args.back() == "headless" || string_ends_with(args.back(), "-headless");
                assert(selected.card_preset == name && selected.card_preset_ctx_default && selected.fit_params);
                assert(selected.card_preset_headless == headless);
                const int expected_ctx = name == "8dense" ? 204800 : name == "10dense" ?
                        (headless ? 212992 : 180224) : 262144;
                assert(selected.n_ctx == expected_ctx);
                if (name != "24dense") {
                    assert(selected.speculative.draft.vocab_map == "auto:65536");
                    assert(selected.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP);
                }
                assert(selected.fit_params_target_explicit);
                assert(selected.card_preset_fit_target);
                assert(selected.sampling.temp == 1.0f && selected.sampling.top_k == 20);
                assert(selected.sampling.top_p == 0.95f && selected.sampling.min_p == 0.0f);
                assert(selected.sampling.spec_lossy);
                for (size_t target : selected.fit_params_target) {
                    assert(target == size_t(headless ? 500 : 1024) * 1024 * 1024);
                }
                for (bool preset_first : {false, true}) {
                    std::vector<std::string> combined = {"-c", "8192", "-fitt", "768", "-fit", "off",
                            "--temperature", "0.7", "--top-k", "32", "--top-p", "0.9", "--min-p", "0.1", "--spec-mb-mtp",
                            "--spec-draft-vocab-map", "none"};
                    combined.insert(preset_first ? combined.begin() : combined.end(), args.begin(), args.end());
                    common_params overridden;
                    assert(parse_card(combined, overridden));
                    assert(overridden.n_ctx == 8192 && !overridden.card_preset_ctx_default && !overridden.fit_params);
                    assert(overridden.fit_params_target.front() == size_t(768) * 1024 * 1024);
                    assert(!overridden.card_preset_fit_target && overridden.fit_params_target_explicit);
                    assert(overridden.sampling.temp == 0.7f && overridden.sampling.top_k == 32);
                    assert(overridden.sampling.top_p == 0.9f && overridden.sampling.min_p == 0.1f);
                    assert(overridden.sampling.spec_lossy);
                    assert(overridden.speculative.draft.vocab_map == "none");
                }
            }
        }
        for (const std::string & name : std::vector<std::string>{"12qwen4", "10qwen4", "8qwen4"}) {
            for (const auto & args : std::vector<std::vector<std::string>>{
                    {"--preset", name}, {name}, {"--preset", name, "headless"},
                    {name, "headless"}, {name + "-headless"}, {"--preset", name + "-headless"}}) {
                common_params selected;
                assert(parse_card(args, selected));
                const bool headless = args.back() == "headless" || string_ends_with(args.back(), "-headless");
                assert(selected.card_preset == name && selected.card_preset_ctx_default && selected.fit_params);
                assert(selected.card_preset_headless == headless);
                assert(selected.n_ctx == (name == "8qwen4" ? 212992 : 262144));
                assert(selected.n_parallel == 1 && selected.n_ubatch == 512 && selected.n_batch == 4096);
                for (size_t target : selected.fit_params_target) {
                    assert(target == size_t(headless ? 500 : 1024) * 1024 * 1024);
                }
            }
        }
        common_params no_card;
        assert(!parse_card({"headless"}, no_card));
        assert(!parse_card({"headed"}, no_card));
        common_params plain_fit;
        assert(parse_card({"-fitt", "1024"}, plain_fit));
        assert(!plain_fit.card_preset_fit_target && plain_fit.fit_params_target_explicit);
        const char * fit_env = std::getenv("LLAMA_ARG_FIT_TARGET");
        const bool had_fit_env = fit_env != nullptr;
        const std::string saved_fit_env = fit_env ? fit_env : "";
        common_params reused_fit;
        assert(parse_card({"10dense", "headless"}, reused_fit));
        assert(reused_fit.card_preset_fit_target);
        reused_fit.n_gpu_layers = -1; // A CPU-only parse sets this to 0; parser init requires a negative default.
        assert(parse_card({"-fitt", "500"}, reused_fit));
        assert(!reused_fit.card_preset_fit_target && reused_fit.fit_params_target.front() == size_t(500) * 1024 * 1024);
        common_params reused_env_fit;
        assert(parse_card({"10dense", "headless"}, reused_env_fit));
        assert(reused_env_fit.card_preset_fit_target);
        setenv("LLAMA_ARG_FIT_TARGET", "500", 1);
        common_params env_fit;
        assert(parse_card({"10dense"}, env_fit));
        assert(!env_fit.card_preset_fit_target && env_fit.fit_params_target.front() == size_t(500) * 1024 * 1024);
        reused_env_fit.n_gpu_layers = -1;
        assert(parse_card({}, reused_env_fit));
        assert(!reused_env_fit.card_preset_fit_target && reused_env_fit.fit_params_target.front() == size_t(500) * 1024 * 1024);
        if (had_fit_env) {
            setenv("LLAMA_ARG_FIT_TARGET", saved_fit_env.c_str(), 1);
        } else {
            unsetenv("LLAMA_ARG_FIT_TARGET");
        }
        common_params cli_headless;
        assert(parse_card({"8dense-headless", "-m", "model_file.gguf"}, cli_headless, LLAMA_EXAMPLE_CLI));
        assert(cli_headless.fit_params_target.front() == size_t(500) * 1024 * 1024);
        common_params full_context;
        assert(parse_card({"--preset", "8dense", "-c", "0"}, full_context));
        // fork (DFIT): 8/10/12ink with the drafter on default the draft ubatch to 64; drafter off and -ubd keep theirs
        for (const std::string name : {"8ink", "10ink", "12ink"}) {
            common_params ink_off;
            assert(parse_card({"--preset", name, "-m", "model.gguf"}, ink_off));
            assert(!ink_off.speculative.has_dft() && ink_off.speculative.draft.n_ubatch == -1);
            common_params ink_on;
            assert(parse_card({"--preset", name, "-m", "model.gguf", "--spec-draft-model", "draft.gguf"}, ink_on));
            assert(ink_on.speculative.has_dft() && ink_on.speculative.draft.n_ubatch == 64);
            common_params ink_ubd;
            assert(parse_card({"--preset", name, "-m", "model.gguf", "--spec-draft-model", "draft.gguf", "-ubd", "256"}, ink_ubd));
            assert(ink_ubd.speculative.draft.n_ubatch == 256);
        }
        assert(full_context.n_ctx == 0 && !full_context.card_preset_ctx_default);
        for (const auto & name : {"24dense", "16dense", "12dense", "10dense", "8dense"}) {
            common_params selected;
            assert(parse_card({"--preset", name}, selected));
            common_params bare;
            assert(parse_card({name}, bare));
            assert(selected.card_preset == name && bare.card_preset == name);
            assert(selected.n_ctx == bare.n_ctx && selected.n_parallel == 1);
            assert(!selected.card_preset_flags.empty());
            for (const auto & entry : common_card_preset_get(name).env) {
                assert(entry.first != "LLAMA_SPEC_COPY");
            }
            const uint32_t bits = selected.card_preset == "8dense" ? 3 : 4;
            assert(selected.cache_type_k == GGML_TYPE_F16 && selected.cache_type_v == GGML_TYPE_F16);
            assert(selected.sj_kvarn_bits_k == bits && selected.sj_kvarn_bits_v == bits);
            assert(bare.sj_kvarn_bits_k == bits && bare.sj_kvarn_bits_v == bits);
            if (selected.card_preset == "24dense") {
                assert(selected.cache_type_s == GGML_TYPE_F32);
            }
            for (bool preset_first : {false, true}) {
                std::vector<std::string> args = {"-c", "8192", "-ub", "128", "--spec-type", "none", "--no-spec-mb-mtp"};
                args.insert(preset_first ? args.begin() : args.end(), {"--preset", name});
                common_params overrides;
                assert(parse_card(args, overrides));
                assert(overrides.n_ctx == 8192 && overrides.n_ubatch == 128);
                assert(!overrides.sampling.spec_lossy);
                assert(std::find(overrides.speculative.types.begin(), overrides.speculative.types.end(),
                                 COMMON_SPECULATIVE_TYPE_DRAFT_MTP) == overrides.speculative.types.end());
                assert(std::find(overrides.speculative.types.begin(), overrides.speculative.types.end(),
                                 COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) == overrides.speculative.types.end());
            }
        }
        // 8-10 GB small-card presets still require -np 1
        for (const auto & name : {"10dense", "8dense", "10qwen4", "8qwen4", "12ink", "10ink", "8ink"}) {
            for (int slots : {2, 3, 4, -1}) {
                common_params invalid;
                assert(!parse_card({"-np", std::to_string(slots), "--preset", name}, invalid));
                assert(invalid.card_preset.empty());
            }
        }
        // 12-16 GB dense/qwen4 presets default to -np 1, support explicit -np 2..4 and --slot-ctx, and reject > 4 / -1
        for (const std::string name : {"12dense", "16dense", "12qwen4", "16qwen4"}) {
            assert(common_card_preset_supports_multiuser(name));
            for (int bad_slots : {5, -1}) {
                common_params invalid;
                assert(!parse_card({"-np", std::to_string(bad_slots), "--preset", name}, invalid));
                assert(invalid.card_preset.empty());
            }
            for (int slots : {2, 3, 4}) {
                common_params multi;
                assert(parse_card({"-np", std::to_string(slots), "--preset", name}, multi));
                assert(multi.card_preset == name);
                assert(multi.n_parallel == slots);
                assert(multi.kv_unified);
                assert(multi.gdn_replay);
                assert(multi.card_preset_fit_target);
                assert(multi.fit_params_target.front() == size_t(1024) * 1024 * 1024);
                if (name == "12dense" || name == "16dense") {
                    assert(multi.speculative.draft.attn_window == 2048);
                }
                // Headless keeps 500 MiB margin
                common_params multi_hl;
                assert(parse_card({"-np", std::to_string(slots), "--preset", name + "-headless"}, multi_hl));
                assert(multi_hl.card_preset == name && multi_hl.card_preset_headless);
                assert(multi_hl.n_parallel == slots && multi_hl.kv_unified && multi_hl.gdn_replay);
                assert(multi_hl.fit_params_target.front() == size_t(500) * 1024 * 1024);
            }
            // --slot-ctx without explicit -np infers slot count and enables kv-unified + gdn-replay
            common_params slot_mu;
            assert(parse_card({"--preset", name, "--slot-ctx", "65536,65536"}, slot_mu));
            assert(slot_mu.card_preset == name && slot_mu.n_parallel == 2 && slot_mu.kv_unified && slot_mu.gdn_replay);
            assert(slot_mu.slot_ctx.size() == 2 && slot_mu.slot_ctx[0] == 65536 && slot_mu.slot_ctx[1] == 65536);
            // Explicit --no-kv-unified and --no-gdn-replay still win
            common_params explicit_off;
            assert(parse_card({"--preset", name, "-np", "2", "--no-kv-unified"}, explicit_off));
            assert(explicit_off.n_parallel == 2 && !explicit_off.kv_unified);
        }
        for (int slots : {2, 3, 4}) {
            common_params multi;
            assert(parse_card({"-np", std::to_string(slots), "--preset", "24dense"}, multi));
            assert(multi.n_parallel == slots && multi.kv_unified && multi.speculative.draft.n_min == 4);
            // DRAFTCAP default budget on 24dense (unless a cap env is set): 2u=49152/slot (96K), 3u=21504/slot, 4u=16384/slot (64K);
            // the fit may step down to strictly smaller rungs: 16384 (for >16384), then the preset's 4096
            const bool cap_env = !common_get_env("LLAMA_DRAFT_WINDOW_CAP").empty() || !common_get_env("LLAMA_PRESET_MU_WIN0").empty();
            const int want_w = slots == 2 ? 49152 : (slots == 3 ? 21504 : 16384);
            const std::vector<int32_t> want_l = slots <= 3 ? std::vector<int32_t>({16384, 4096}) : std::vector<int32_t>({4096});
            assert(cap_env || (multi.speculative.draft.attn_window == want_w &&
                               multi.draft_window_ladder == want_l));
            assert(multi.gdn_replay);
            assert(multi.speculative.draft.n_max == 5 && multi.speculative.draft.n_min_adaptive == 4);
            assert(multi.n_ubatch == 1024);
            assert(!(multi.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP));
        }
        {
            // DRAFTCAP default drafter KV budget across slots: 1u=250K (249856), 2u=300K (149504/u), 3u=350K (116736/u),
            // 4+u=192K/np (49152/u at 4u, 24576/u at 8u, floor 4096). A window >= slot ctx is kept as 0 (full).
            // LLAMA_DRAFT_WINDOW_CAP=N sets the cap, =off/0/false/no (or LLAMA_PRESET_MU_WIN0=off) keeps pre-cap windows.
            const std::string cap_saved  = common_get_env("LLAMA_DRAFT_WINDOW_CAP");
            const std::string win0_saved = common_get_env("LLAMA_PRESET_MU_WIN0");
            auto window = [&](std::vector<std::string> args) {
                common_params p;
                assert(parse_card(args, p));
                return p;
            };
            using L = std::vector<int32_t>;
            common_set_env("LLAMA_DRAFT_WINDOW_CAP", "");
            common_set_env("LLAMA_PRESET_MU_WIN0", "");
            for (int slots : {2, 3, 4}) {
                const common_params p = window({"-np", std::to_string(slots), "--preset", "24dense"});
                const int want_w = slots == 2 ? 49152 : (slots == 3 ? 21504 : 16384);
                const L want_l = slots <= 3 ? L({16384, 4096}) : L({4096});
                assert(p.speculative.draft.attn_window == want_w && p.draft_window_ladder == want_l);
                assert(p.gdn_replay && p.kv_unified && p.n_ubatch == 1024);
            }
            // one-slot 24dense already drafts with full attention: nothing changes, no ladder
            assert(window({"--preset", "24dense"}).speculative.draft.attn_window == 0);
            assert(window({"--preset", "24dense"}).draft_window_ladder.empty());
            // small-card presets keep their 2048 / 20480 windows for MS7 (the fit does not count the larger draft KV yet)
            {
                const common_params p10 = window({"--preset", "10dense"});
                assert(p10.speculative.draft.attn_window == 2048 && p10.draft_window_ladder.empty());
                const common_params p8 = window({"--preset", "8dense"});
                assert(p8.speculative.draft.attn_window == 20480 && p8.draft_window_ladder.empty());
                const common_params p12 = window({"--preset", "12dense"});
                assert(p12.speculative.draft.attn_window == 2048 && p12.draft_window_ladder.empty());
                const common_params p16 = window({"--preset", "16dense"});
                assert(p16.speculative.draft.attn_window == 2048 && p16.draft_window_ladder.empty());
                const common_params pq12_1 = window({"--preset", "12qwen4"});
                assert(pq12_1.speculative.draft.attn_window == 0 && pq12_1.draft_window_ladder.empty()); // resolved in common.cpp to 16384 for qwen4exp
                const common_params pq16_2 = window({"--preset", "16qwen4", "-np", "2"});
                assert(pq16_2.speculative.draft.attn_window == 0 && pq16_2.draft_window_ladder.empty());
            }
            // a slot ctx above the cap gives the per-slot budget window (still larger than the old 4096: ladder kept); one slot on a
            // SJ-KVaRN trunk keeps full attention (the SJ-KVaRN draft cache takes no window)
            {
                const common_params big = window({"-np", "2", "--preset", "24dense", "-c", "400000"});
                assert(big.speculative.draft.attn_window == 49152 && big.draft_window_ladder == L({16384, 4096}));
                const common_params big1 = window({"--preset", "24dense", "-c", "400000"});
                assert(big1.speculative.draft.attn_window == 0 && big1.draft_window_ladder.empty());
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "100000");
                const common_params c100 = window({"-np", "2", "--preset", "24dense"});
                assert(c100.speculative.draft.attn_window == 100000 && c100.draft_window_ladder == L({65536, 16384, 4096}));
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "");
            }
            for (const char * on : {"on", "true", "yes", "ON"}) {
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", on);
                assert(window({"-np", "2", "--preset", "24dense"}).speculative.draft.attn_window == 49152);
            }
            for (const char * off : {"off", "0", "false", "no", "OFF"}) {
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", off);
                const common_params p = window({"-np", "4", "--preset", "24dense"});
                assert(p.speculative.draft.attn_window == 4096 && p.draft_window_ladder.empty());
                assert(window({"--preset", "10dense"}).speculative.draft.attn_window == 2048);
            }
            common_set_env("LLAMA_DRAFT_WINDOW_CAP", "");
            common_set_env("LLAMA_PRESET_MU_WIN0", "off");   // the old kill switch still works
            assert(window({"-np", "4", "--preset", "24dense"}).speculative.draft.attn_window == 4096);
            common_set_env("LLAMA_PRESET_MU_WIN0", "");
            // the cap touches only the MTP head: a draft file (even with an MTP spec type) or no drafter keeps its window, no ladder
            {
                const common_params dft = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "-c", "400000", "-np", "2", "--kv-unified",
                                                  "--spec-type", "draft-mtp"});
                assert(dft.speculative.draft.attn_window == 0 && dft.draft_window_ladder.empty());
                const common_params none = window({"-m", "model_file.gguf", "-c", "400000", "-np", "2", "--kv-unified"});
                assert(none.speculative.draft.attn_window == 0 && none.draft_window_ladder.empty());
                const common_params mtp2 = window({"-m", "model_file.gguf", "-c", "400000", "-np", "2", "--kv-unified",
                                                   "--spec-type", "draft-mtp"});
                assert(mtp2.speculative.draft.attn_window == 149504 && mtp2.draft_window_ladder.empty());
                const common_params mtp4 = window({"-m", "model_file.gguf", "-c", "1228800", "-np", "4",
                                                   "--spec-type", "draft-mtp-adaptive"});
                assert(mtp4.speculative.draft.attn_window == 49152 && mtp4.draft_window_ladder.empty());
                const common_params mtp8 = window({"-m", "model_file.gguf", "-c", "1048576", "-np", "8",
                                                   "--spec-type", "draft-mtp-adaptive"});
                assert(mtp8.speculative.draft.attn_window == 24576 && mtp8.draft_window_ladder.empty());
                const common_params mtp4_small = window({"-m", "model_file.gguf", "-c", "131072", "-np", "4",
                                                         "--spec-type", "draft-mtp-adaptive"});
                assert(mtp4_small.speculative.draft.attn_window == 0 && mtp4_small.draft_window_ladder.empty());
                const common_params mtp4_expl = window({"-m", "model_file.gguf", "-c", "1228800", "-np", "4",
                                                        "--spec-type", "draft-mtp-adaptive", "--spec-draft-window", "65536"});
                assert(mtp4_expl.speculative.draft.attn_window == 65536 && mtp4_expl.draft_window_ladder.empty());
            }
            // DSpark and an MTP draft file: capped only above per-slot budget (full otherwise), no ladder
            {
                const common_params ds = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark",
                                                 "-c", "400000", "-np", "1"});
                assert(ds.speculative.draft.dspark_window == 249856 && ds.draft_window_ladder.empty());
                const common_params ds_256k = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark",
                                                      "-c", "262144", "-np", "1"});
                assert(ds_256k.speculative.draft.dspark_window == 0);
                const common_params ds_small = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark",
                                                       "-c", "200000", "-np", "1"});
                assert(ds_small.speculative.draft.dspark_window == 0);
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "131072");
                assert(window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark", "-c", "262144", "-np", "1"})
                           .speculative.draft.dspark_window == 131072);
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "");
                const common_params ds_expl = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark",
                                                      "-c", "400000", "-np", "1", "--spec-dspark-window", "8192"});
                assert(ds_expl.speculative.draft.dspark_window == 8192);
                const common_params mf = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-mtp",
                                                 "-c", "400000", "-np", "1"});
                assert(mf.speculative.draft.file_mtp_window == 249856 && mf.speculative.draft.attn_window == 0);
                llama_context_params cp = llama_context_default_params();
                common_speculative_mtp_file_cparams(mf, cp);
                assert(cp.draft_attn_window == 249856 && cp.draft_attn_sink == 128);
                const common_params mf_small = window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-mtp",
                                                       "-c", "200000", "-np", "1"});
                assert(mf_small.speculative.draft.file_mtp_window == 0);
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "off");
                assert(window({"-m", "model_file.gguf", "-md", "draft_file.gguf", "--spec-type", "draft-dspark", "-c", "400000", "-np", "1"})
                           .speculative.draft.dspark_window == 0);
                common_set_env("LLAMA_DRAFT_WINDOW_CAP", "");
            }
            // an explicit window wins (no ladder)
            const common_params expl = window({"-np", "4", "--preset", "24dense", "--spec-draft-window", "4096"});
            assert(expl.speculative.draft.attn_window == 4096 && expl.draft_window_ladder.empty());
            common_set_env("LLAMA_DRAFT_WINDOW_CAP", cap_saved);
            common_set_env("LLAMA_PRESET_MU_WIN0", win0_saved);
        }
        {
            common_params one;
            assert(parse_card({"--preset", "24dense"}, one));
            assert(one.n_parallel == 1 && one.speculative.draft.attn_window == 0 && !one.gdn_replay);
            assert(one.speculative.draft.vocab_map == "auto" &&
                   !(one.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP));
            assert(one.speculative.draft.n_max == 7 && one.speculative.draft.n_min_adaptive == 3);
            assert(one.n_batch == 4096 && one.n_ubatch == 2048);
            common_params ub_kept;
            assert(parse_card({"--preset", "24dense", "-ub", "1024"}, ub_kept));
            assert(ub_kept.n_ubatch == 1024);
            common_params multi_large;
            assert(parse_card({"-np", "2", "-b", "8192", "--preset", "24dense"}, multi_large));
            assert(multi_large.n_ubatch == 1024);
            setenv("LLAMA_ARG_UBATCH", "1024", 1);
            common_params ub_env;
            assert(parse_card({"--preset", "24dense"}, ub_env));
            unsetenv("LLAMA_ARG_UBATCH");
            assert(ub_env.n_ubatch == 1024);
            common_params kept;
            assert(parse_card({"--preset", "24dense", "--spec-draft-window", "4096", "--gdn-replay"}, kept));
            assert(kept.speculative.draft.attn_window == 4096 && kept.gdn_replay);
        }
        common_params depth;
        assert(parse_card({"--spec-draft-n-max", "3", "--preset", "24dense"}, depth));
        assert(depth.speculative.draft.n_max == 3 && depth.speculative.draft.n_min_adaptive == 3);
        common_params depth_max;
        assert(parse_card({"--preset", "24dense", "--spec-draft-n-max", "6"}, depth_max));
        assert(depth_max.speculative.draft.n_max == 6 && depth_max.speculative.draft.n_min_adaptive == 4);
        common_params fixed_depth;
        assert(parse_card({"--preset", "24dense", "--spec-type", "draft-mtp"}, fixed_depth));
        assert(fixed_depth.speculative.draft.n_max == 5);
        for (bool preset_first : {false, true}) {
            std::vector<std::string> args = {"--spec-draft-n-min-adaptive", "6"};
            args.insert(preset_first ? args.begin() : args.end(), {"--preset", "24dense"});
            common_params minimum;
            assert(parse_card(args, minimum));
            assert(minimum.speculative.draft.n_min_adaptive == 6 && minimum.speculative.draft.n_max == 6);
        }
        common_params conflict;
        assert(!parse_card({"--preset", "24dense", "--spec-draft-n-min-adaptive", "6",
                           "--spec-draft-n-max", "5"}, conflict));
        common_params batch;
        assert(parse_card({"--preset", "24dense", "-b", "128"}, batch));
        assert(batch.n_batch == 128 && batch.n_ubatch == 128);
        common_params large_batch;
        assert(parse_card({"-b", "8192", "--preset", "24dense"}, large_batch));
        assert(large_batch.n_batch == 8192 && large_batch.n_ubatch == 2048);
        for (const auto & name : {"10dense", "12dense", "16dense"}) {
            common_params plain_mtp;
            assert(parse_card({"--preset", name, "--spec-draft-n-min-adaptive", "6"}, plain_mtp));
            assert(plain_mtp.speculative.draft.n_max == 4 && plain_mtp.speculative.draft.n_min_adaptive == 6);
        }
        common_params min_depth;
        assert(parse_card({"--preset", "24dense", "--spec-draft-n-max", "3"}, min_depth));
        assert(min_depth.speculative.draft.n_min == 3);
        common_params explicit_min;
        assert(parse_card({"--spec-draft-n-min", "1", "--preset", "24dense"}, explicit_min));
        assert(explicit_min.speculative.draft.n_min == 1);
        common_params kv;
        assert(parse_card({"-ctk", "q8_0", "-ctv", "q8_0", "--preset", "10dense"}, kv));
        assert(kv.cache_type_k == GGML_TYPE_Q8_0 && kv.cache_type_v == GGML_TYPE_Q8_0 && !kv.card_preset_kv_default);
        common_params asym;
        assert(parse_card({"--slot-ctx", "262144,0,0", "--preset", "24dense", "-np", "3", "-c", "352256"}, asym));
        assert(asym.slot_ctx == std::vector<int32_t>({262144, 0, 0}) && asym.n_ctx == 352256);
        common_params derived;
        assert(parse_card({"--preset", "24dense", "--slot-ctx", "65536,32768,32768", "-np", "3"}, derived));
        assert(derived.n_ctx == 0);
        common_params per_slot;
        assert(parse_card({"--kv-unified-per-slot", "65536", "--preset", "24dense", "-np", "4"}, per_slot));
        assert(per_slot.n_ctx == 0 && per_slot.kv_unified_per_slot == 65536);
        for (const auto & literal : {"24dense", "--preset", "8dense", "headless", "headed"}) {
            common_params prompt;
            assert(parse_card({"-m", "model_file.gguf", "-p", literal}, prompt, LLAMA_EXAMPLE_CLI));
            assert(prompt.prompt == literal && prompt.card_preset.empty());
            common_params with_preset;
            assert(parse_card({"--preset", "24dense", "-m", "model_file.gguf", "-p", literal}, with_preset, LLAMA_EXAMPLE_CLI));
            assert(with_preset.prompt == literal && with_preset.card_preset == "24dense");
        }
        common_params adapter;
        assert(parse_card({"--lora-scaled", "24dense:0.5", "--preset", "24dense"}, adapter));
        assert(adapter.lora_adapters.size() == 1);
        assert(adapter.lora_adapters.front().path == "24dense" && adapter.lora_adapters.front().scale == 0.5f);
        common_params invalid;
        assert(!parse_card({"--preset", "unknown"}, invalid));
        assert(!parse_card({"--preset"}, invalid));
        assert(!parse_card({"24dense", "--preset", "10dense"}, invalid));
        common_params tiny;
        assert(parse_card({"--preset", "8dense"}, tiny));
        assert(tiny.n_ctx == 204800 && tiny.n_ubatch == 384);
        assert(tiny.cache_type_k == GGML_TYPE_F16 && tiny.cache_type_v == GGML_TYPE_F16);
        assert(tiny.sj_kvarn_bits_k == 3 && tiny.sj_kvarn_bits_v == 3);
        assert(tiny.sj_kvarn_body_type == GGML_TYPE_I16);
        assert(tiny.speculative.draft.n_max == 3 && tiny.speculative.draft.n_ubatch == 8);
        assert(tiny.speculative.n_rs_seq_override == 3);
        // 8dense keeps the RAM + disk prompt cache defaults and turns warm-prefill on; the kill switches still win
        assert(tiny.warm_prefill && tiny.cache_disk && tiny.cache_disk_async && tiny.cache_ram_mib == COMMON_CACHE_RAM_AUTO && !tiny.cache_ram_explicit);
        common_params tiny_off;
        assert(parse_card({"--preset", "8dense", "--no-warm-prefill", "--cache-ram", "0", "--no-cache-disk", "--no-cache-disk-async"}, tiny_off));
        assert(!tiny_off.warm_prefill && !tiny_off.cache_disk && !tiny_off.cache_disk_async && tiny_off.cache_ram_mib == 0);
        common_params tiny_async_on;
        assert(parse_card({"--preset", "8dense", "--no-cache-disk-async", "--cache-disk-async"}, tiny_async_on) && tiny_async_on.cache_disk_async);
        common_params tiny_off_first;
        assert(parse_card({"--no-warm-prefill", "8dense"}, tiny_off_first) && !tiny_off_first.warm_prefill);
#ifndef _WIN32
        const char * old_ctx = std::getenv("LLAMA_ARG_CTX_SIZE");
        const bool had_ctx = old_ctx != nullptr;
        const std::string saved_ctx = old_ctx ? old_ctx : "";
        setenv("LLAMA_ARG_CTX_SIZE", "16384", 1);
        common_params env;
        assert(parse_card({"--preset", "24dense"}, env) && env.n_ctx == 16384);
        common_params cli;
        assert(parse_card({"-c", "8192", "--preset", "24dense"}, cli) && cli.n_ctx == 8192);
        if (had_ctx) {
            setenv("LLAMA_ARG_CTX_SIZE", saved_ctx.c_str(), 1);
        } else {
            unsetenv("LLAMA_ARG_CTX_SIZE");
        }

        std::set<std::string> env_keys;
        std::map<std::string, std::string> saved_env;
        for (const auto & name : {"24dense", "16dense", "12dense", "10dense", "8dense"}) {
            for (const auto & entry : common_card_preset_get(name).env) {
                env_keys.insert(entry.first);
            }
        }
        for (const auto & key : env_keys) {
            if (const char * value = std::getenv(key.c_str())) {
                saved_env[key] = value;
            }
            unsetenv(key.c_str());
        }
        common_params no_preset;
        assert(common_card_preset_apply_env(no_preset).empty());
        // 8dense loads the mtp-dm.gguf overlay from the model directory: give it a model dir that has one.
        const auto tiny_dir = std::filesystem::temp_directory_path() /
                ("test-arg-parser-8dense-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(tiny_dir);
        const std::string tiny_model = (tiny_dir / "AI2M10-iw.gguf").string();
        const std::string tiny_overlay = (tiny_dir / "mtp-dm.gguf").string();
        std::ofstream(tiny_model).put('x');
        std::ofstream(tiny_overlay).put('x');
        for (const std::string name : {"12dense", "16dense"}) {
            for (bool headless : {false, true}) {
                common_params medium_env;
                assert(parse_card({name, headless ? "headless" : "headed"}, medium_env));
                common_card_preset_apply_env(medium_env);
                assert(std::getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr);
                assert(std::string(std::getenv("GGML_CUDA_GRAPH_MAX_ROWS")) == "16");
                if (name == "16dense") {
                    assert(std::getenv("LLAMA_LSA_RESIDENT_MIB") == nullptr);
                    assert(std::getenv("GGML_CUDA_LSA_RESIDENT_STAGE") == nullptr);
                } else if (name == "12dense") {
                    assert(std::string(std::getenv("LLAMA_LSA_RESIDENT_MIB")) == (headless ? "300.0" : "180.0"));
                }
                for (const auto & key : env_keys) {
                    unsetenv(key.c_str());
                }
            }
        }
        for (const auto & name : {"24dense", "16dense", "12dense", "10dense", "8dense"}) {
            common_params dynamic;
            assert(parse_card({"--preset", name, "-m", tiny_model}, dynamic));
            const auto enabled = common_card_preset_apply_env(dynamic);
            assert(enabled.find(" LLAMA_DEEPCTX_LADDER=1") != std::string::npos);
            setenv("LLAMA_DEEPCTX_LADDER", "0", 1);
            const auto disabled = common_card_preset_apply_env(dynamic);
            assert(disabled.find(" LLAMA_DEEPCTX_LADDER=0") != std::string::npos);
            for (const auto & key : env_keys) {
                unsetenv(key.c_str());
            }
        }
        { // 8D-NGRAM15: 8dense caps the n-gram relay span at 6; a shell value (kill switch 15 or 31) wins
            common_params ngram;
            assert(parse_card({"--preset", "8dense", "-m", tiny_model}, ngram));
            common_card_preset_apply_env(ngram);
            assert(std::string(std::getenv("LLAMA_SPEC_HYBRID_NGRAM_MAX")) == "6");
            for (const auto & key : env_keys) {
                unsetenv(key.c_str());
            }
            setenv("LLAMA_SPEC_HYBRID_NGRAM_MAX", "31", 1);
            common_card_preset_apply_env(ngram);
            assert(std::string(std::getenv("LLAMA_SPEC_HYBRID_NGRAM_MAX")) == "31");
            for (const auto & key : env_keys) {
                unsetenv(key.c_str());
            }
            common_params ngram12;
            assert(parse_card({"--preset", "12dense", "-m", tiny_model}, ngram12));
            common_card_preset_apply_env(ngram12);
            assert(std::getenv("LLAMA_SPEC_HYBRID_NGRAM_MAX") == nullptr);
            for (const auto & key : env_keys) {
                unsetenv(key.c_str());
            }
        }
        common_params small_env;
        assert(parse_card({"--preset", "10dense", "-m", "/models/public-AI2.gguf"}, small_env));
        setenv("LLAMA_LSA_RESIDENT_MIB", "123", 1);
        const auto applied = common_card_preset_apply_env(small_env);
        assert(std::string(std::getenv("LLAMA_LSA_MAP")) == "/models/lsa-qwen38-27b-d2048.gguf");
        assert(std::string(std::getenv("LLAMA_LSA_RESIDENT_MIB")) == "123");
        assert(std::string(std::getenv("LLAMA_LSA_MODE")) == "key");
        assert(applied.find(" LLAMA_LSA_RESIDENT_MIB=123") != std::string::npos);
        for (const auto & key : env_keys) {
            unsetenv(key.c_str());
        }
        common_params explicit_env;
        assert(parse_card({"--attn-sparse", "none", "--attn-sparse-map", "/explicit/map.gguf",
                           "--preset", "10dense"}, explicit_env));
        common_card_preset_apply_env(explicit_env);
        assert(std::string(std::getenv("LLAMA_LSA_MODE")) == "none");
        assert(std::string(std::getenv("LLAMA_LSA_MAP")) == "/explicit/map.gguf");
        for (const auto & key : env_keys) {
            unsetenv(key.c_str());
        }
        common_card_preset_apply_env(kv);
        for (const auto & key : env_keys) {
            if (key.compare(0, 10, "LLAMA_LSA_") == 0 || key == "GGML_CUDA_LSA_RESIDENT_STAGE" || key == "GGML_SJKVARN_TILE_SKIP") {
                assert(!std::getenv(key.c_str()));
            }
            unsetenv(key.c_str());
        }
        // 8dense loads the mtp-dm.gguf drafter overlay beside the model and no D1 head; a missing overlay stops with a hint.
        const std::string saved_overlay = std::getenv("LLAMA_MODEL_OVERLAY_PATCH") ? std::getenv("LLAMA_MODEL_OVERLAY_PATCH") : "";
        const std::string saved_d1 = std::getenv("LLAMA_D1_HEAD") ? std::getenv("LLAMA_D1_HEAD") : "";
        unsetenv("LLAMA_MODEL_OVERLAY_PATCH");
        unsetenv("LLAMA_D1_HEAD");
        common_params tiny_missing;
        assert(parse_card({"8dense", "-m", "/models/tiny-missing/AI2M10-iw.gguf"}, tiny_missing));
        bool missing_threw = false;
        try {
            common_card_preset_apply_env(tiny_missing);
        } catch (const std::runtime_error & e) {
            missing_threw = std::string(e.what()).find("/models/tiny-missing/mtp-dm.gguf") != std::string::npos;
        }
        assert(missing_threw);
        for (const auto & key : env_keys) {
            unsetenv(key.c_str());
        }
        common_params tiny_env;
        assert(parse_card({"8dense", "-m", tiny_model}, tiny_env));
        const auto tiny_applied = common_card_preset_apply_env(tiny_env);
        assert(std::string(std::getenv("LLAMA_MODEL_OVERLAY_PATCH")) == tiny_overlay && !std::getenv("LLAMA_D1_HEAD"));
        assert(tiny_applied.find(" LLAMA_MODEL_OVERLAY_PATCH=" + tiny_overlay) != std::string::npos);
        assert(tiny_applied.find("D1_HEAD") == std::string::npos);
        assert(tiny_env.sampling.spec_lossy);
        assert(std::string(std::getenv("LLAMA_LSA_MAP")) == (tiny_dir / "lsa-qwen38-27b-d2048.gguf").string());
        // FIT8: the preset's LSA map is not in tiny_dir -> named as missing; present -> empty
        assert(common_card_preset_lsa_map_missing() == (tiny_dir / "lsa-qwen38-27b-d2048.gguf").string());
        // the map of the presets comes with a link, a file of the user's own choice does not
        assert(common_card_preset_lsa_map_hint(common_card_preset_lsa_map_missing()).find("https://huggingface.co/jakeatx/") != std::string::npos);
        assert(common_card_preset_lsa_map_hint("/x/other.gguf").find("https://") == std::string::npos);
        assert(common_card_preset_lsa_map_hint("/x/other.gguf").find("/x/other.gguf") != std::string::npos);
        std::ofstream((tiny_dir / "lsa-qwen38-27b-d2048.gguf").string()).put('x');
        assert(common_card_preset_lsa_map_missing().empty());
        std::filesystem::remove(tiny_dir / "lsa-qwen38-27b-d2048.gguf");
        assert(std::string(std::getenv("LLAMA_LSA_MEAN_CHUNKS")) == "1");
        assert(std::string(std::getenv("LLAMA_LSA_ADAPT")) == "0");
        assert(std::string(std::getenv("LLAMA_LSA_MEAN_Q8")) == "1");
        assert(std::string(std::getenv("LLAMA_LSA_FUSED_COMP")) == "1");
        assert(std::string(std::getenv("LLAMA_LSA_RING_ROWS")) == "256");
        assert(std::string(std::getenv("LLAMA_RESERVE_VERIFY_ROWS")) == "7");
        assert(!std::getenv("GGML_CUDA_DISABLE_GRAPHS"));
        assert(std::string(std::getenv("GGML_ALLOC_GROW_PCT")) == "1");
        for (const auto & key : env_keys) {
            unsetenv(key.c_str());
        }
        // shell values win; an empty overlay value selects the file's own MTP layer and skips the file check
        setenv("LLAMA_MODEL_OVERLAY_PATCH", "", 1);
        setenv("LLAMA_LSA_MEAN_CHUNKS", "0", 1);
        setenv("LLAMA_LSA_ADAPT", "1", 1);
        setenv("LLAMA_RESERVE_VERIFY_ROWS", "9", 1);
        setenv("GGML_CUDA_DISABLE_GRAPHS", "0", 1);
        setenv("GGML_ALLOC_GROW_PCT", "5", 1);
        common_card_preset_apply_env(tiny_missing);
        assert(std::string(std::getenv("LLAMA_MODEL_OVERLAY_PATCH")).empty() && !std::getenv("LLAMA_D1_HEAD"));
        assert(std::string(std::getenv("LLAMA_LSA_MEAN_CHUNKS")) == "0");
        assert(std::string(std::getenv("LLAMA_LSA_ADAPT")) == "1");
        assert(std::string(std::getenv("LLAMA_RESERVE_VERIFY_ROWS")) == "9");
        assert(std::string(std::getenv("GGML_CUDA_DISABLE_GRAPHS")) == "0");
        assert(std::string(std::getenv("GGML_ALLOC_GROW_PCT")) == "5");
        for (const auto & key : env_keys) {
            unsetenv(key.c_str());
        }
        std::filesystem::remove_all(tiny_dir);
        common_params large_env;
        assert(parse_card({"--preset", "24dense"}, large_env));
        common_card_preset_apply_env(large_env);
        assert(std::string(std::getenv("LLAMA_GDN_REPLAY_LANES")) == "1");
        // the copy-first controller is opt-in: no card profile sets it (the server reads it at model load, see server-context.cpp)
        for (const auto & name : {"24ink", "24ink-headless", "12ink", "10ink", "8ink", "24dense"}) {
            bool copyctl = false;
            for (const auto & entry : common_card_preset_get(name).env) {
                copyctl = copyctl || (entry.first == "LLAMA_RTB_COPYCTL" && entry.second == "1");
            }
            assert(!copyctl);
        }
        for (const auto & key : env_keys) {
            if (saved_env.count(key)) {
                setenv(key.c_str(), saved_env.at(key).c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
        if (!saved_overlay.empty()) {
            setenv("LLAMA_MODEL_OVERLAY_PATCH", saved_overlay.c_str(), 1);
        }
        if (!saved_d1.empty()) {
            setenv("LLAMA_D1_HEAD", saved_d1.c_str(), 1);
        }
#endif
    }

    printf("test-arg-parser: test invalid usage\n\n");

    {
        // --moe-skip-tail: 0..9, default 0 (exact)
        common_params defaults;
        assert(defaults.moe_cache.skip_tail == 0);
        std::vector<std::string> args_skip = {"binary_name", "--moe-skip-tail", "7"};
        common_params skip;
        assert(common_params_parse(args_skip.size(), list_str_to_char(args_skip).data(), skip, LLAMA_EXAMPLE_SERVER));
        assert(skip.moe_cache.skip_tail == 7);
        assert(common_context_params_to_llama(skip).moe_skip_tail == 7);
        for (const char * value : {"10", "-1", "x"}) {
            args_skip = {"binary_name", "--moe-skip-tail", value};
            common_params invalid;
            assert(!common_params_parse(args_skip.size(), list_str_to_char(args_skip).data(), invalid, LLAMA_EXAMPLE_SERVER));
        }
        assert(llama_context_default_params().moe_skip_tail == 0);
    }

    {
        // The budget has its own enable; no implicit route-rank cutoff.
        common_params defaults;
        assert(defaults.moe_cache.skip_budget == 0.0f);
        assert(defaults.moe_cache.skip_rank_floor == -1);
        unsetenv("GGML_MOE_SKIP_RANK_FLOOR");
        unsetenv("GGML_MOE_SKIP_POLICY");
        unsetenv("GGML_MOE_SKIP_THRESHOLD");
        assert(common_context_params_to_llama(defaults).moe_skip_tail == 0);
        assert(!common_context_params_to_llama(defaults).moe_skip_mass);
        assert(getenv("GGML_MOE_SKIP_POLICY") == nullptr);
        assert(getenv("GGML_MOE_SKIP_RANK_FLOOR") == nullptr);
        std::vector<std::string> args_budget = {"binary_name", "--moe-skip-budget", "0.2"};
        common_params budget;
        assert(common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), budget, LLAMA_EXAMPLE_SERVER));
        assert(budget.moe_cache.skip_budget == 0.2f);
        assert(common_context_params_to_llama(budget).moe_skip_tail == 0);
        assert(common_context_params_to_llama(budget).moe_skip_mass);
        assert(std::string(getenv("GGML_MOE_SKIP_POLICY")) == "cumulative");
        assert(std::string(getenv("GGML_MOE_SKIP_THRESHOLD")) == "0.2");
        args_budget = {"binary_name", "--moe-skip-budget", "0.15", "--moe-skip-tail", "8"};
        common_params with_tail;
        assert(common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), with_tail, LLAMA_EXAMPLE_SERVER));
        assert(common_context_params_to_llama(with_tail).moe_skip_tail == 8);
        assert(common_context_params_to_llama(with_tail).moe_skip_mass);
        assert(std::string(getenv("GGML_MOE_SKIP_THRESHOLD")) == "0.15");
        for (const char * value : {"0", "1", "5", "10"}) {
            args_budget = {"binary_name", "--moe-skip-budget", "0.15", "--moe-skip-rank-floor", value};
            common_params floor;
            assert(common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), floor, LLAMA_EXAMPLE_SERVER));
            assert(floor.moe_cache.skip_rank_floor == std::stoi(value));
            assert(common_context_params_to_llama(floor).moe_skip_tail == 0);
            assert(common_context_params_to_llama(floor).moe_skip_mass);
            assert(std::string(getenv("GGML_MOE_SKIP_RANK_FLOOR")) == value);
        }
        for (const char * value : {"-1", "11", "x"}) {
            args_budget = {"binary_name", "--moe-skip-rank-floor", value};
            common_params invalid;
            assert(!common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), invalid, LLAMA_EXAMPLE_SERVER));
        }
        for (bool tail_first : {false, true}) {
            args_budget = tail_first ? std::vector<std::string>{"binary_name", "--moe-skip-tail", "0", "--moe-skip-budget", "0.15"}
                                     : std::vector<std::string>{"binary_name", "--moe-skip-budget", "0.15", "--moe-skip-tail", "0"};
            common_params exact;
            assert(common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), exact, LLAMA_EXAMPLE_SERVER));
            assert(common_context_params_to_llama(exact).moe_skip_tail == 0);
            assert(common_context_params_to_llama(exact).moe_skip_mass);
        }
        unsetenv("GGML_MOE_SKIP_RANK_FLOOR");
        setenv("GGML_MOE_SKIP_POLICY", "threshold", 1);
        bool threw = false;
        try { common_context_params_to_llama(budget); } catch (const std::invalid_argument &) { threw = true; }
        assert(threw);
        unsetenv("GGML_MOE_SKIP_POLICY");
        unsetenv("GGML_MOE_SKIP_THRESHOLD");
        for (const char * value : {"0.3", "-0.1", "x", "0.2x", "nan"}) {
            args_budget = {"binary_name", "--moe-skip-budget", value};
            common_params invalid;
            assert(!common_params_parse(args_budget.size(), list_str_to_char(args_budget).data(), invalid, LLAMA_EXAMPLE_SERVER));
        }
    }

    {
        // MOECACHE-OFF-IGNORED: an explicit --moe-cache off wins over every cache size at the same or a lower layer
        // (config < env < CLI), in any order; auto/on/unset unchanged. common_set_env("") unsets (also on Windows).
        const char * mc_env[] = {"LLAMA_ARG_MOE_CACHE", "LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_MOE_CACHE_DEV_MIB",
                                 "LLAMA_MOE_CACHE_SLOTS", "LLAMA_MOE_CACHE_DRAFT_MIB"};
        auto clear_env = [&]() { for (const char * e : mc_env) { common_set_env(e, ""); } };
        clear_env();
        auto parse_mc = [&](std::vector<std::string> args, common_params & out) {
            args.insert(args.begin(), "binary_name");
            return common_params_parse(args.size(), list_str_to_char(args).data(), out, LLAMA_EXAMPLE_SERVER);
        };
        const size_t MAXS = std::numeric_limits<size_t>::max();
        const size_t MiB4096 = 4096ull << 20;
        {   // default: unset mode, size 0 = context auto-size (unchanged)
            common_params p; assert(parse_mc({}, p));
            assert(!p.moe_cache.user_off && p.moe_cache_size == 0);
            const auto c = common_context_params_to_llama(p);
            assert(c.moe_cache_mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED && c.moe_cache_size == 0);
        }
        for (const char * off : {"off", "0"}) {
            common_params p; assert(parse_mc({"--moe-cache", off}, p));
            assert(p.moe_cache.user_off && p.moe_cache_size == MAXS);
            const auto c = common_context_params_to_llama(p);
            assert(c.moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF && c.moe_cache_size == MAXS);
            // CLI off + a CLI size, both orders: off wins (also dev-mib / slots, which build the cache)
            for (const std::vector<std::string> & sz : std::vector<std::vector<std::string>>{
                    {"--moe-cache-mib", "4096"}, {"--moe-cache-dev-mib", "2048"}, {"--moe-cache-slots", "64"}}) {
                for (bool off_first : {true, false}) {
                    std::vector<std::string> a = {"--moe-cache", off};
                    if (off_first) { a.insert(a.end(), sz.begin(), sz.end()); } else { a.insert(a.begin(), sz.begin(), sz.end()); }
                    common_params q; assert(parse_mc(a, q));
                    assert(q.moe_cache.user_off && q.moe_cache_size == MAXS);
                    assert(common_context_params_to_llama(q).moe_cache_size == MAXS);
                    assert(common_moe_cache_effective_size(q) == MAXS);
                    clear_env();
                }
            }
            // CLI off beats a size from the environment (LLAMA_ARG_MOE_CACHE_MIB)
            common_set_env("LLAMA_ARG_MOE_CACHE_MIB", "4096");
            common_params q; assert(parse_mc({"--moe-cache", off}, q));
            assert(q.moe_cache.user_off && q.moe_cache_size == MAXS);
            clear_env();
        }
        {   // env off + env size: same layer, off wins
            common_set_env("LLAMA_ARG_MOE_CACHE", "off");
            common_set_env("LLAMA_ARG_MOE_CACHE_MIB", "4096");
            common_params p; assert(parse_mc({}, p));
            assert(p.moe_cache.user_off && p.moe_cache_size == MAXS);
            clear_env();
        }
        {   // env off + CLI size: the CLI size wins (normal precedence), mode stays off, cache is sized as before
            common_set_env("LLAMA_ARG_MOE_CACHE", "off");
            common_params p; assert(parse_mc({"--moe-cache-mib", "4096"}, p));
            assert(!p.moe_cache.user_off && p.moe_cache_size == MiB4096);
            const auto c = common_context_params_to_llama(p);
            assert(c.moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF && c.moe_cache_size == MiB4096);
            common_params p2; assert(parse_mc({"--moe-cache-slots", "64"}, p2));
            assert(!p2.moe_cache.user_off && p2.moe_cache_size != MAXS && p2.moe_cache_size > 0);
            common_params p3; assert(parse_mc({"--moe-cache", "on", "--moe-cache-mib", "4096"}, p3));
            assert(!p3.moe_cache.user_off && p3.moe_cache_size == MiB4096);
            common_params p4; assert(parse_mc({}, p4)); // env off alone
            assert(p4.moe_cache.user_off && p4.moe_cache_size == MAXS);
            clear_env();
        }
        {   // env size + CLI off: CLI off wins; env size + env nothing + CLI auto: size stays
            common_set_env("LLAMA_ARG_MOE_CACHE_MIB", "4096");
            common_params p; assert(parse_mc({"--moe-cache", "off"}, p));
            assert(p.moe_cache.user_off && p.moe_cache_size == MAXS);
            common_params q; assert(parse_mc({"--moe-cache", "auto"}, q));
            assert(!q.moe_cache.user_off && q.moe_cache_size == MiB4096);
            clear_env();
        }
        for (const char * mode : {"auto", "on", "soft"}) {   // not off: sizes pass through, size 0 stays auto
            common_params p; assert(parse_mc({"--moe-cache", mode, "--moe-cache-mib", "4096"}, p));
            assert(!p.moe_cache.user_off && p.moe_cache_size == MiB4096);
            common_params q; assert(parse_mc({"--moe-cache", mode}, q));
            assert(!q.moe_cache.user_off && q.moe_cache_size == 0 && common_context_params_to_llama(q).moe_cache_size == 0);
        }
        {   // --moe-cache off, then auto: last one wins, user_off cleared
            common_params p; assert(parse_mc({"--moe-cache", "off", "--moe-cache", "auto", "--moe-cache-mib", "1024"}, p));
            assert(!p.moe_cache.user_off && p.moe_cache_size == 1024ull << 20);
        }
        {   // --moe-cache-mib alone (no mode): unchanged; 0 = off as before
            common_params p; assert(parse_mc({"--moe-cache-mib", "2048"}, p));
            assert(!p.moe_cache.user_off && p.moe_cache_size == 2048ull << 20);
            common_params q; assert(parse_mc({"--moe-cache-mib", "0"}, q));
            assert(!q.moe_cache.user_off && q.moe_cache_size == MAXS);
        }
        {   // the draft model's own cache (LLAMA_MOE_CACHE_DRAFT_MIB) is skipped under an explicit off, kept otherwise
            common_params p; assert(parse_mc({"--moe-cache", "off", "--moe-cache-draft-mib", "512"}, p));
            common_params n; assert(parse_mc({"--moe-cache-draft-mib", "512"}, n));
            p.speculative.draft.mparams.path = "draft.gguf";
            n.speculative.draft.mparams.path = "draft.gguf";
            assert(common_context_params_to_llama(common_base_params_to_speculative(n)).moe_cache_size == 512ull << 20); // unchanged
            assert(common_context_params_to_llama(common_base_params_to_speculative(p)).moe_cache_size == MAXS);
            // an off from the environment does not beat a draft cache asked for on the command line
            clear_env();
            common_set_env("LLAMA_ARG_MOE_CACHE", "off");
            common_params e; assert(parse_mc({"--moe-cache-draft-mib", "512"}, e));
            assert(e.moe_cache.user_off && !e.moe_cache.user_off_draft); // main: off still applies; draft: CLI size is higher
            e.speculative.draft.mparams.path = "draft.gguf";
            assert(common_context_params_to_llama(common_base_params_to_speculative(e)).moe_cache_size == 512ull << 20);
            // MINOR-A: env off + env main size + CLI draft size: the CLI draft size must not cancel the off for the MAIN cache
            common_set_env("LLAMA_ARG_MOE_CACHE_MIB", "4096");
            common_params f; assert(parse_mc({"--moe-cache-draft-mib", "512"}, f));
            assert(f.moe_cache.user_off && f.moe_cache_size == MAXS && !f.moe_cache.user_off_draft);
            assert(common_context_params_to_llama(f).moe_cache_size == MAXS);
            f.speculative.draft.mparams.path = "draft.gguf";
            assert(common_context_params_to_llama(common_base_params_to_speculative(f)).moe_cache_size == 512ull << 20);
            // and the other way: env off + CLI main size + env draft size: main kept, draft off
            clear_env();
            common_set_env("LLAMA_ARG_MOE_CACHE", "off");
            common_set_env("LLAMA_MOE_CACHE_DRAFT_MIB", "512"); // not a flag: no layer, off applies
            common_params g; assert(parse_mc({"--moe-cache-mib", "4096"}, g));
            assert(!g.moe_cache.user_off && g.moe_cache.user_off_draft && g.moe_cache_size == MiB4096);
            g.speculative.draft.mparams.path = "draft.gguf";
            assert(common_context_params_to_llama(common_base_params_to_speculative(g)).moe_cache_size == MAXS);
        }
        clear_env();
        {   // config.ini layer (layer 0): a config off loses to an env or CLI size; a config size loses to an env or CLI off
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() / ("moecache_cfg_" + std::to_string((unsigned long long) std::random_device{}()));
            fs::create_directories(root / "llama.cpp");
#ifdef _WIN32
            const char * cfg_env = "APPDATA";
#else
            const char * cfg_env = "XDG_CONFIG_HOME";
#endif
            const char * old_cfg = getenv(cfg_env);
            const std::string saved_cfg = old_cfg ? old_cfg : "";
            auto write_ini = [&](const std::string & body) { std::ofstream(root / "llama.cpp" / "config.ini") << body; };
            common_set_env(cfg_env, root.string());
            write_ini("moe-cache = off\n");
            { common_params p; assert(parse_mc({}, p)); assert(p.moe_cache.user_off && p.moe_cache_size == MAXS); }
            { common_params p; assert(parse_mc({"--moe-cache-mib", "4096"}, p)); assert(!p.moe_cache.user_off && p.moe_cache_size == MiB4096); }
            common_set_env("LLAMA_ARG_MOE_CACHE_MIB", "4096");
            { common_params p; assert(parse_mc({}, p)); assert(!p.moe_cache.user_off && p.moe_cache_size == MiB4096); }
            clear_env();
            write_ini("moe-cache-mib = 4096\n");
            { common_params p; assert(parse_mc({}, p)); assert(!p.moe_cache.user_off && p.moe_cache_size == MiB4096); }
            { common_params p; assert(parse_mc({"--moe-cache", "off"}, p)); assert(p.moe_cache.user_off && p.moe_cache_size == MAXS); }
            common_set_env("LLAMA_ARG_MOE_CACHE", "off");
            { common_params p; assert(parse_mc({}, p)); assert(p.moe_cache.user_off && p.moe_cache_size == MAXS); }
            clear_env();
            common_set_env(cfg_env, saved_cfg);
            std::error_code ec; fs::remove_all(root, ec);
        }
    }

    {
        auto parse_skip = [&](std::vector<std::string> args) {
            common_params parsed;
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), parsed, LLAMA_EXAMPLE_SERVER));
            return parsed;
        };
        auto preset = parse_skip({"binary_name", "--moe-skip"});
        assert(preset.moe_cache.skip_tail == 0);
        assert(preset.moe_cache.skip_budget == 0.15f && preset.moe_cache.skip_rank_floor == 5);
        assert(common_context_params_to_llama(preset).moe_skip_mass);
        // Omitted value must not eat the next option; mapping is used by presets too.
        auto next = parse_skip({"binary_name", "--moe-skip", "--ctx-size", "4096"});
        assert(next.n_ctx == 4096 && next.moe_cache.skip_budget == 0.15f);
        std::vector<std::string> args = {"binary_name", "--moe-skip", "--ctx-size", "4096"};
        std::map<common_arg, std::string> mapped;
        assert(common_params_to_map(args.size(), list_str_to_char(args).data(), LLAMA_EXAMPLE_SERVER, mapped));
        for (const auto & entry : mapped) {
            if (std::string(entry.first.args.front()) == "--moe-skip") { assert(entry.second == "on"); }
        }
        for (const char * name : {"--moe-skip-budget", "--moe-skip-rank-floor", "--moe-skip-tail"}) {
            const std::string value = std::string(name) == "--moe-skip-budget" ? "0.1" : "8";
            for (bool first : {false, true}) {
                auto overridden = parse_skip(first ? std::vector<std::string>{"binary_name", name, value, "--moe-skip"}
                                                   : std::vector<std::string>{"binary_name", "--moe-skip", name, value});
                assert(overridden.moe_cache.skip_budget == (std::string(name) == "--moe-skip-budget" ? 0.1f : 0.15f));
                assert(overridden.moe_cache.skip_rank_floor == (std::string(name) == "--moe-skip-rank-floor" ? 8 : 5));
                assert(overridden.moe_cache.skip_tail == (std::string(name) == "--moe-skip-tail" ? 8 : 0));
            }
        }
        // An explicit zero budget overrides the preset too.
        for (bool first : {false, true}) {
            auto zero = parse_skip(first ? std::vector<std::string>{"binary_name", "--moe-skip-budget", "0", "--moe-skip"}
                                         : std::vector<std::string>{"binary_name", "--moe-skip", "--moe-skip-budget", "0"});
            assert(!common_context_params_to_llama(zero).moe_skip_mass);
        }
        auto off = parse_skip({"binary_name", "--moe-skip", "off"});
        assert(off.moe_cache.skip_budget == 0 && off.moe_cache.skip_rank_floor == 0);
        assert(!common_context_params_to_llama(off).moe_skip_mass && off.moe_cache.skip_tail == 0);
        auto legacy_off = parse_skip({"binary_name", "--moe-skip-tail", "7", "--moe-skip", "off"});
        assert(legacy_off.moe_cache.skip_tail == 0);
        setenv("LLAMA_ARG_MOE_SKIP", "on", 1);
        assert(parse_skip({"binary_name"}).moe_cache.skip_budget == 0.15f);
        assert(parse_skip({"binary_name", "--moe-skip", "off"}).moe_cache.skip_budget == 0);
        setenv("LLAMA_ARG_MOE_SKIP", "off", 1);
        assert(parse_skip({"binary_name"}).moe_cache.skip_budget == 0);
        assert(parse_skip({"binary_name", "--moe-skip"}).moe_cache.skip_budget == 0.15f);
        unsetenv("LLAMA_ARG_MOE_SKIP");
        args = {"binary_name", "--moe-skip", "bad"};
        common_params invalid;
        assert(!common_params_parse(args.size(), list_str_to_char(args).data(), invalid, LLAMA_EXAMPLE_SERVER));
        unsetenv("GGML_MOE_SKIP_POLICY");
        unsetenv("GGML_MOE_SKIP_THRESHOLD");
        unsetenv("GGML_MOE_SKIP_RANK_FLOOR");
    }

#ifndef _WIN32
    {
        const char * prev = getenv("LLAMA_MOE_CPU_SHARE");
        const bool had_prev = prev != nullptr;
        const std::string saved = prev ? prev : "";
        auto parse_share = [&list_str_to_char](std::vector<std::string> args) {
            common_params p;
            return common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER);
        };
        unsetenv("LLAMA_MOE_CPU_SHARE");
        assert(parse_share({"binary_name"}));
        assert(getenv("LLAMA_MOE_CPU_SHARE") == nullptr);
        for (const char * value : {"0", "0.6", "0.8", "1"}) {
            assert(parse_share({"binary_name", "--moe-cpu-share", value}));
            assert(std::string(getenv("LLAMA_MOE_CPU_SHARE")) == value);
        }
        setenv("LLAMA_MOE_CPU_SHARE", "0.8", 1);
        assert(parse_share({"binary_name"}));
        assert(parse_share({"binary_name", "--moe-cpu-share", "0.6"}));
        assert(std::string(getenv("LLAMA_MOE_CPU_SHARE")) == "0.6");
        for (const char * value : {"-0.1", "1.1", "nan", "inf", "0.6junk", ""}) {
            unsetenv("LLAMA_MOE_CPU_SHARE");
            assert(!parse_share({"binary_name", "--moe-cpu-share", value}));
            setenv("LLAMA_MOE_CPU_SHARE", value, 1);
            if (*value) { assert(!parse_share({"binary_name"})); }
        }
        if (had_prev) { setenv("LLAMA_MOE_CPU_SHARE", saved.c_str(), 1); }
        else { unsetenv("LLAMA_MOE_CPU_SHARE"); }
    }
#endif

    // the service API is not in this server: refused, not taken and ignored
    argv = {"binary_name", "--service-sock", "/tmp/llama.sock"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
#ifndef _WIN32
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    setenv("LLAMA_ARG_SERVICE_SOCK", "/tmp/llama.sock", 1);
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    unsetenv("LLAMA_ARG_SERVICE_SOCK");
#endif

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    printf("test-arg-parser: test --cache-disk-min-free units\n\n");
    {
        struct mf_case { const char * v; bool ok; int32_t mib; float pct; };
        const mf_case cases[] = {
            { "2048",   true,  2048,  -1.0f }, // plain number = MiB (unchanged meaning)
            { "-1",     true,  -1,    -1.0f },
            { "0",      true,  0,     -1.0f },
            { "20G",    true,  20480, -1.0f },
            { "1.5GiB", true,  1536,  -1.0f },
            { "512M",   true,  512,   -1.0f },
            { "5%",     true,  -1,    5.0f  },
            { "0%",     true,  -1,    0.0f  },
            { "101%",   false, 0,     0.0f  },
            { "-2",     false, 0,     0.0f  },
            { "-1G",    false, 0,     0.0f  },
            { "abc",    false, 0,     0.0f  },
            { "10X",    false, 0,     0.0f  },
        };
        for (const auto & c : cases) {
            common_params mf;
            argv = {"binary_name", "--cache-disk-min-free", c.v};
            const bool ok = common_params_parse(argv.size(), list_str_to_char(argv).data(), mf, LLAMA_EXAMPLE_SERVER);
            if (ok != c.ok || (ok && (mf.cache_disk_min_free_mib != c.mib || mf.cache_disk_min_free_pct != c.pct))) {
                fprintf(stderr, "--cache-disk-min-free %s: ok=%d mib=%d pct=%g\n", c.v, ok, mf.cache_disk_min_free_mib, mf.cache_disk_min_free_pct);
                assert(false);
            }
        }
        // the later of two settings wins, whichever unit
        common_params mf;
        argv = {"binary_name", "--cache-disk-min-free", "5%", "--cache-disk-min-free", "100"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mf, LLAMA_EXAMPLE_SERVER));
        assert(mf.cache_disk_min_free_mib == 100 && mf.cache_disk_min_free_pct < 0.0f);
    }

    printf("test-arg-parser: test KV cache type names and aliases\n\n");
    {
        const std::vector<std::pair<std::string, ggml_type>> names = {
            // ggml type names
            {"f16",      GGML_TYPE_F16},      {"q8_0",     GGML_TYPE_Q8_0},
            {"turbo2",   GGML_TYPE_TURBO2_0}, {"turbo3",   GGML_TYPE_TURBO3_0},
            {"turbo4",   GGML_TYPE_TURBO4_0}, {"tq5_0",    GGML_TYPE_TQ5_0},
            {"tq6_0",    GGML_TYPE_TQ6_0},
            // aliases
            {"tq2",      GGML_TYPE_TURBO2_0},
            {"tq3",      GGML_TYPE_TURBO3_0}, {"tq3_0",    GGML_TYPE_TURBO3_0},
            {"tq4",      GGML_TYPE_TURBO4_0}, {"tq4_0",    GGML_TYPE_TURBO4_0},
            {"turbo5",   GGML_TYPE_TQ5_0},    {"tq5",      GGML_TYPE_TQ5_0},
            {"turbo6",   GGML_TYPE_TQ6_0},    {"tq6",      GGML_TYPE_TQ6_0},
            // case-insensitive
            {"Turbo5",   GGML_TYPE_TQ5_0},    {"TQ4",      GGML_TYPE_TURBO4_0},
        };
        for (const auto & [name, type] : names) {
            assert(common_kv_cache_type_from_name(name) == type);

            common_params kv_params;
            argv = {"binary_name", "-ctk", name, "-ctv", name, "-ctkd", name, "-ctvd", name};
            assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_SERVER));
            assert(kv_params.cache_type_k == type);
            assert(kv_params.cache_type_v == type);
            assert(kv_params.speculative.draft.cache_type_k == type);
            assert(kv_params.speculative.draft.cache_type_v == type);
        }

        // unknown names are rejected; tq2_0 is ggml's ternary weight type, and the
        // TurboQuant weight formats and a turbo5_0/turbo6_0 spelling are not cache types
        for (const std::string name : {"hello", "tq2_0", "tq1_0", "tq3_1s", "tq4_1s", "turbo5_0", "turbo6_0", "turbo7", "tq7"}) {
            assert(common_kv_cache_type_from_name(name) == GGML_TYPE_COUNT);

            common_params kv_params;
            argv = {"binary_name", "-ctk", name};
            assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_params, LLAMA_EXAMPLE_COMMON));
        }
    }

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    // speculative draft defaults and adaptive floor
    argv = {"binary_name", "-m", "model_file.gguf"};
    common_params spec_defaults;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), spec_defaults, LLAMA_EXAMPLE_SPECULATIVE));
    assert(spec_defaults.speculative.draft.n_max == 3);
    assert(spec_defaults.speculative.draft.n_min_adaptive == 3);

    for (const std::string type : {"draft-mtp", "draft-mtp-adaptive"}) {
        for (const std::string mode : {"default", "--spec-mb-mtp", "--no-spec-mb-mtp"}) {
            argv = {"binary_name", "--spec-type", type};
            if (mode != "default") { argv.push_back(mode); }
            common_params mb;
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), mb, LLAMA_EXAMPLE_SERVER));
            const bool enabled = mode != "--no-spec-mb-mtp";
            assert(mb.sampling.spec_lossy == enabled);
            assert(mb.sampling.spec_mb_kappa == 3.0f && mb.sampling.spec_mb_alpha == 1.0f);
            assert(mb.speculative.draft.n_max == (enabled ? 5 : 3));
            argv.insert(argv.end(), {"--spec-draft-n-max", "4", "--spec-mb-kappa", "0"});
            common_params explicit_depth;
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), explicit_depth, LLAMA_EXAMPLE_SERVER));
            assert(explicit_depth.speculative.draft.n_max == 4);
            assert(explicit_depth.sampling.spec_mb_kappa == 0.0f);
        }
    }

    {
        argv = {"binary_name", "-m", "model_file.gguf", "--no-spec-mb-mtp"};
        common_params exact;
        exact.sampling.spec_lossy = true;
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), exact, LLAMA_EXAMPLE_PERPLEXITY));
        assert(!exact.sampling.spec_lossy && exact.sampling.spec_lossy_explicit);
        assert(exact.speculative.types == std::vector<common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE});
    }

    // MTP drafter attention window: off by default, the default context params carry no window,
    // and the cparams helper leaves them untouched when the flags are absent
    assert(spec_defaults.speculative.draft.attn_window == 0);
    assert(spec_defaults.speculative.draft.attn_sink == -1);
    {
        llama_context_params cp = llama_context_default_params();
        assert(cp.draft_attn_window == 0 && cp.draft_attn_sink == 0);
        common_speculative_mtp_cparams(spec_defaults, cp);
        assert(cp.draft_attn_window == 0 && cp.draft_attn_sink == 0);
    }
    // DSPARKWIN: the DSpark drafter window is off by default, separate from the MTP window, and its helper only
    // writes the draft context params when it is set
    assert(spec_defaults.speculative.draft.dspark_window == 0);
    assert(spec_defaults.speculative.draft.dspark_window_sink == -1);
    {
        llama_context_params cp = llama_context_default_params();
        common_speculative_dspark_cparams(spec_defaults, cp);
        assert(cp.draft_attn_window == 0 && cp.draft_attn_sink == 0);
    }
    for (const auto & ex : {LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}) {
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-dspark-window", "8192"};
        common_params dw;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dw, ex));
        assert(dw.speculative.draft.dspark_window == 8192 && dw.speculative.draft.attn_window == 0);
        llama_context_params cp = llama_context_default_params();
        common_speculative_mtp_cparams(dw, cp);
        assert(cp.draft_attn_window == 0); // the MTP helper ignores the DSpark window
        common_speculative_dspark_cparams(dw, cp);
        assert(cp.draft_attn_window == 8192 && cp.draft_attn_sink == 128);

        argv = {"binary_name", "-m", "model_file.gguf", "--spec-dspark-window", "4096", "--spec-dspark-window-sink", "0"};
        common_params dws;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dws, ex));
        cp = llama_context_default_params();
        common_speculative_dspark_cparams(dws, cp);
        assert(cp.draft_attn_window == 4096 && cp.draft_attn_sink == 0);
    }
    for (const auto & ex : {LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}) {
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-window", "8192"};
        common_params window_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), window_params, ex));
        assert(window_params.speculative.draft.attn_window == 8192);
        llama_context_params cp = llama_context_default_params();
        common_speculative_mtp_cparams(window_params, cp);
        assert(cp.draft_attn_window == 8192 && cp.draft_attn_sink == 128); // default sink

        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-window", "4096", "--spec-draft-window-sink", "0"};
        common_params sink_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), sink_params, ex));
        cp = llama_context_default_params();
        common_speculative_mtp_cparams(sink_params, cp);
        assert(cp.draft_attn_window == 4096 && cp.draft_attn_sink == 0);

        // a negative window is clamped to 0 (off)
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-window", "-5"};
        common_params neg_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), neg_params, ex));
        assert(neg_params.speculative.draft.attn_window == 0);
    }

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-n-min-adaptive", "5"};
    common_params adaptive_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), adaptive_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(adaptive_params.speculative.draft.n_min_adaptive == 5);

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-chain", "8"};
    common_params chain_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), chain_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(chain_params.speculative.draft.chain);
    assert(chain_params.speculative.draft.n_max == 8);

    chain_params.n_batch = 8;
    chain_params.n_ubatch = 8;
    chain_params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    const llama_context_params chain_ctx_params = common_context_params_to_llama(chain_params);
    assert(chain_ctx_params.n_rs_seq == 8);
    assert(chain_ctx_params.n_batch == 10);
    assert(chain_ctx_params.n_ubatch == 10);

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-chain", "0"};
    common_params no_chain_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), no_chain_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(!no_chain_params.speculative.draft.chain);
    assert(no_chain_params.speculative.draft.n_max == 3);

    // draft KV cache types inherit the main -ctk/-ctv unless --spec-draft-type-k/-v is given (GGML_TYPE_COUNT = not set),
    // K and V independently; an explicit f16 stays explicit
    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "q8_0", "-ctv", "q4_0"};
    common_params dkv_inherit;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_inherit, LLAMA_EXAMPLE_SPECULATIVE));
    assert(dkv_inherit.speculative.draft.cache_type_k == GGML_TYPE_COUNT);
    assert(dkv_inherit.speculative.draft.cache_type_v == GGML_TYPE_COUNT);
    {
        const auto draft = common_base_params_to_speculative(dkv_inherit);
        assert(draft.cache_type_k == GGML_TYPE_Q8_0);
        assert(draft.cache_type_v == GGML_TYPE_Q4_0);
    }

    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "q8_0", "-ctv", "q4_0", "-ctkd", "f16"};
    common_params dkv_k_only;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_k_only, LLAMA_EXAMPLE_SPECULATIVE));
    assert(dkv_k_only.speculative.draft.cache_type_k == GGML_TYPE_F16);
    assert(dkv_k_only.speculative.draft.cache_type_v == GGML_TYPE_COUNT);
    {
        const auto draft = common_base_params_to_speculative(dkv_k_only);
        assert(draft.cache_type_k == GGML_TYPE_F16);
        assert(draft.cache_type_v == GGML_TYPE_Q4_0);
    }

    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "q8_0", "-ctv", "q4_0",
            "--spec-draft-type-k", "q5_0", "--spec-draft-type-v", "f16"};
    common_params dkv_both;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_both, LLAMA_EXAMPLE_SPECULATIVE));
    assert(dkv_both.speculative.draft.cache_type_k == GGML_TYPE_Q5_0);
    assert(dkv_both.speculative.draft.cache_type_v == GGML_TYPE_F16);
    {
        const auto draft = common_base_params_to_speculative(dkv_both);
        assert(draft.cache_type_k == GGML_TYPE_Q5_0);
        assert(draft.cache_type_v == GGML_TYPE_F16);
    }

    // a SJ-KVaRN trunk cannot be inherited: unset draft types default to tq5_0 K / turbo4 V, explicit ones win
    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
    common_params dkv_sj_kvarn;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn, LLAMA_EXAMPLE_SPECULATIVE));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn);
        assert(draft.cache_type_k == COMMON_SJKVARN_MTP_DRAFT_KV[0]);
        assert(draft.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
        assert(draft.speculative.draft.cache_type_sj_kvarn_default);
        assert(draft.sj_kvarn_bits_k == 0 && draft.sj_kvarn_bits_v == 0);
    }
    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "-ctkd", "f16", "-ctvd", "tq6_0"};
    common_params dkv_sj_kvarn_pin;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_pin, LLAMA_EXAMPLE_SPECULATIVE));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_pin);
        assert(draft.cache_type_k == GGML_TYPE_F16);
        assert(draft.cache_type_v == GGML_TYPE_TQ6_0);
    }
    {
        const auto draft = common_base_params_to_speculative(dkv_inherit);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }
    // one side explicit, the other takes the SJ-KVaRN default
    argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "-ctkd", "q8_0"};
    common_params dkv_sj_kvarn_k;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_k, LLAMA_EXAMPLE_SPECULATIVE));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_k);
        assert(draft.cache_type_k == GGML_TYPE_Q8_0);
        assert(draft.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
    }
    // a separate draft model with no MTP type keeps the plain cache the SJ-KVaRN trunk flags leave behind
    argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
    common_params dkv_sj_kvarn_md;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_md, LLAMA_EXAMPLE_SPECULATIVE));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_md);
        assert(draft.cache_type_k == dkv_sj_kvarn_md.cache_type_k);
        assert(draft.cache_type_v == dkv_sj_kvarn_md.cache_type_v);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }
    // a separate-file MTP head (ctx_type MTP) is an MTP drafter: unset types take tq5_0/turbo4
    argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft.gguf", "--spec-type", "draft-mtp-adaptive",
            "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
    common_params dkv_sj_kvarn_md_mtp;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_md_mtp, LLAMA_EXAMPLE_SERVER));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_md_mtp);
        assert(draft.cache_type_k == COMMON_SJKVARN_MTP_DRAFT_KV[0]);
        assert(draft.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
        assert(draft.speculative.draft.cache_type_sj_kvarn_default);
        assert(draft.sj_kvarn_bits_k == 0 && draft.sj_kvarn_bits_v == 0);
    }
    // explicit f16 still wins on that separate MTP file
    argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft.gguf", "--spec-type", "draft-mtp-adaptive",
            "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "-ctkd", "f16", "-ctvd", "f16"};
    common_params dkv_sj_kvarn_md_mtp_f16;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_md_mtp_f16, LLAMA_EXAMPLE_SERVER));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_md_mtp_f16);
        assert(draft.cache_type_k == GGML_TYPE_F16);
        assert(draft.cache_type_v == GGML_TYPE_F16);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }
    // EAGLE3 is a separate draft but not MTP, so it keeps the plain SJ-KVaRN cache
    argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft.gguf", "--spec-type", "draft-eagle3",
            "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
    common_params dkv_sj_kvarn_eagle;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_eagle, LLAMA_EXAMPLE_SERVER));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_eagle);
        assert(draft.cache_type_k == dkv_sj_kvarn_eagle.cache_type_k);
        assert(draft.cache_type_v == dkv_sj_kvarn_eagle.cache_type_v);
        assert(draft.cache_type_k == GGML_TYPE_F16);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }
    // a quantized trunk stays quantized for a separate MTP file; it is not left at f16
    argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft.gguf", "--spec-type", "draft-mtp",
            "-ctk", "q8_0", "-ctv", "q8_0"};
    common_params dkv_q8_md_mtp;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_q8_md_mtp, LLAMA_EXAMPLE_SERVER));
    {
        const auto draft = common_base_params_to_speculative(dkv_q8_md_mtp);
        assert(draft.cache_type_k == GGML_TYPE_Q8_0);
        assert(draft.cache_type_v == GGML_TYPE_Q8_0);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }

    // SJ-KVaRN default Q8 staging + tail_max 4864, explicit opt-outs, sink-only compat, C API & kill switches
    {
        const char * prev_q8 = getenv("LLAMA_SJKVARN_Q8_STAGING");
        const std::string saved_q8 = prev_q8 ? prev_q8 : "";
        struct q8_env_guard {
            std::string saved;
            ~q8_env_guard() { common_set_env("LLAMA_SJKVARN_Q8_STAGING", saved); }
        } guard{saved_q8};

        common_set_env("LLAMA_SJKVARN_Q8_STAGING", "");
        common_set_env("LLAMA_SJKVARN_3TIER", "");
        common_set_env("LLAMA_SJKVARN_F16_SINK", "");
        common_set_env("LLAMA_SJKVARN_TAIL_MAX", "");
        std::vector<std::string> sj_def_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
        common_params sj_def;
        assert(common_params_parse(sj_def_argv.size(), list_str_to_char(sj_def_argv).data(), sj_def, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_def);
        assert(sj_def.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(sj_def.sj_kvarn_sink_type == GGML_TYPE_COUNT);
        assert(sj_def.sj_kvarn_tail == 4096 && sj_def.sj_kvarn_tail_max == 4864);

        const llama_context_params capi_def = llama_context_default_params();
        assert(capi_def.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(capi_def.sj_kvarn_sink_type == GGML_TYPE_COUNT);
        assert(capi_def.sj_kvarn_tail_max == 4864);

        // LLAMA_SJKVARN_3TIER=1: Q8 rows + F16 sink + 8192 ceiling
        common_set_env("LLAMA_SJKVARN_3TIER", "1");
        common_params sj_3t;
        assert(common_params_parse(sj_def_argv.size(), list_str_to_char(sj_def_argv).data(), sj_3t, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_3t);
        assert(sj_3t.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(sj_3t.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(sj_3t.sj_kvarn_tail_max == 8192);
        const llama_context_params capi_3t = llama_context_default_params();
        assert(capi_3t.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(capi_3t.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(capi_3t.sj_kvarn_tail_max == 8192);
        common_set_env("LLAMA_SJKVARN_3TIER", "");

        // LLAMA_SJKVARN_TAIL_MAX: the same ceiling for the server and the C API, with and without LLAMA_SJKVARN_3TIER; --sjkvarn-tail-max wins, what is no
        // multiple of 128 does not count, a ceiling under the tail is the tail, 0 a fixed tail
        const auto tail_max = [&](const char * value, const char * tier3, std::vector<std::string> more) {
            common_set_env("LLAMA_SJKVARN_TAIL_MAX", value);
            common_set_env("LLAMA_SJKVARN_3TIER", tier3);
            auto argv = sj_def_argv;
            argv.insert(argv.end(), more.begin(), more.end());
            common_params p;
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), p, LLAMA_EXAMPLE_SERVER));
            common_sjkvarn_tail_default_apply(p);
            return p.sj_kvarn_tail_max;
        };
        for (const char * tier3 : { "", "1" }) {
            assert(tail_max("6144", tier3, {}) == 6144);
            assert(llama_context_default_params().sj_kvarn_tail_max == 6144);
            assert(tail_max("6144", tier3, { "--sjkvarn-tail-max", "5120" }) == 5120);
            assert(tail_max("6144", tier3, { "--sjkvarn-staging-type", "tq6_0" }) == 6144);
            assert(tail_max("100", tier3, {}) == (tier3[0] ? 8192u : 4864u));
            assert(tail_max("128", tier3, {}) == 4096);
            assert(tail_max("0", tier3, {}) == 0);
        }
        common_set_env("LLAMA_SJKVARN_TAIL_MAX", "");
        common_set_env("LLAMA_SJKVARN_3TIER", "");

        // Explicit --sjkvarn-staging-type tq6_0 selects f16 sink and 8192 adaptive ceiling
        std::vector<std::string> sj_tq6_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-staging-type", "tq6_0"};
        common_params sj_tq6;
        assert(common_params_parse(sj_tq6_argv.size(), list_str_to_char(sj_tq6_argv).data(), sj_tq6, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_tq6);
        assert(sj_tq6.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(sj_tq6.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(sj_tq6.sj_kvarn_tail_max == 8192);

        // Explicit --sjkvarn-sink-type f16 keeps the Q8_0 staging and its 4864 ceiling
        std::vector<std::string> sj_f16sink_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-sink-type", "f16"};
        common_params sj_f16sink;
        assert(common_params_parse(sj_f16sink_argv.size(), list_str_to_char(sj_f16sink_argv).data(), sj_f16sink, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_f16sink);
        assert(sj_f16sink.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(sj_f16sink.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(sj_f16sink.sj_kvarn_tail_max == 4864);

        // Env LLAMA_ARG_SJKVARN_STAGING_TYPE=tq6_0 overridden by CLI --sjkvarn-staging-type q8_0 restores the q8_0 sink and the 4864 ceiling
        const char * prev_stg_env = getenv("LLAMA_ARG_SJKVARN_STAGING_TYPE");
        const std::string saved_stg_env = prev_stg_env ? prev_stg_env : "";
        common_set_env("LLAMA_ARG_SJKVARN_STAGING_TYPE", "tq6_0");
        std::vector<std::string> sj_env_cli_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-staging-type", "q8_0"};
        common_params sj_env_cli;
        assert(common_params_parse(sj_env_cli_argv.size(), list_str_to_char(sj_env_cli_argv).data(), sj_env_cli, LLAMA_EXAMPLE_SERVER));
        common_set_env("LLAMA_ARG_SJKVARN_STAGING_TYPE", saved_stg_env);
        common_sjkvarn_tail_default_apply(sj_env_cli);
        assert(sj_env_cli.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(sj_env_cli.sj_kvarn_sink_type == GGML_TYPE_COUNT);
        assert(sj_env_cli.sj_kvarn_tail_max == 4864);

        // Argument-order invariance: LLAMA_ARG_SJKVARN_TAIL=6144 with CLI --sjkvarn-staging-type q8_0 --sjkvarn-tail 4096 (both orders) -> 4864
        {
            const char * prev_tail_env = getenv("LLAMA_ARG_SJKVARN_TAIL");
            const std::string saved_tail_env = prev_tail_env ? prev_tail_env : "";
            common_set_env("LLAMA_ARG_SJKVARN_TAIL", "6144");
            std::vector<std::string> ord1 = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                    "--sjkvarn-staging-type", "q8_0", "--sjkvarn-tail", "4096"};
            std::vector<std::string> ord2 = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                    "--sjkvarn-tail", "4096", "--sjkvarn-staging-type", "q8_0"};
            common_params p_ord1, p_ord2;
            assert(common_params_parse(ord1.size(), list_str_to_char(ord1).data(), p_ord1, LLAMA_EXAMPLE_SERVER));
            assert(common_params_parse(ord2.size(), list_str_to_char(ord2).data(), p_ord2, LLAMA_EXAMPLE_SERVER));
            common_set_env("LLAMA_ARG_SJKVARN_TAIL", saved_tail_env);
            common_sjkvarn_tail_default_apply(p_ord1);
            common_sjkvarn_tail_default_apply(p_ord2);
            assert(p_ord1.sj_kvarn_tail == 4096 && p_ord1.sj_kvarn_tail_max == 4864);
            assert(p_ord2.sj_kvarn_tail == 4096 && p_ord2.sj_kvarn_tail_max == 4864);
        }

        // LLAMA_SJKVARN_Q8_STAGING=0 restores legacy TQ6 + F16 sink + max(8192, tail) across common and C API
        common_set_env("LLAMA_SJKVARN_Q8_STAGING", "0");
        common_params sj_off;
        assert(common_params_parse(sj_def_argv.size(), list_str_to_char(sj_def_argv).data(), sj_off, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_off);
        assert(sj_off.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(sj_off.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(sj_off.sj_kvarn_tail_max == 8192);

        // Explicit --sjkvarn-sink-type staging under rollback keeps inheriting sink while rolling staging back to tq6_0
        std::vector<std::string> sj_inh_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-sink-type", "staging"};
        common_params sj_inh;
        assert(common_params_parse(sj_inh_argv.size(), list_str_to_char(sj_inh_argv).data(), sj_inh, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_inh);
        assert(sj_inh.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(sj_inh.sj_kvarn_sink_type == GGML_TYPE_COUNT);
        assert(sj_inh.sj_kvarn_tail_max == 8192);

        // Intermediate explicit tail 6144 under rollback restores 8192 (not 6144)
        std::vector<std::string> sj_tail6144_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-tail", "6144"};
        common_params sj_tail6144;
        assert(common_params_parse(sj_tail6144_argv.size(), list_str_to_char(sj_tail6144_argv).data(), sj_tail6144, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_tail6144);
        assert(sj_tail6144.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(sj_tail6144.sj_kvarn_tail == 6144 && sj_tail6144.sj_kvarn_tail_max == 8192);

        // Explicit --sjkvarn-staging-type q8_0 under LLAMA_SJKVARN_Q8_STAGING=0 keeps q8_0 and 4864 ceiling
        std::vector<std::string> sj_expl_q8_argv = {"binary_name", "-m", "model_file.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-staging-type", "q8_0"};
        common_params sj_expl_q8;
        assert(common_params_parse(sj_expl_q8_argv.size(), list_str_to_char(sj_expl_q8_argv).data(), sj_expl_q8, LLAMA_EXAMPLE_SERVER));
        common_sjkvarn_tail_default_apply(sj_expl_q8);
        assert(sj_expl_q8.sj_kvarn_staging_type == GGML_TYPE_Q8_0);
        assert(sj_expl_q8.sj_kvarn_sink_type == GGML_TYPE_COUNT);
        assert(sj_expl_q8.sj_kvarn_tail_max == 4864);

        const llama_context_params capi_off = llama_context_default_params();
        assert(capi_off.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(capi_off.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(capi_off.sj_kvarn_tail_max == 8192);
        common_set_env("LLAMA_SJKVARN_Q8_STAGING", "");
    }

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp-adaptive",
            "--spec-draft-sjkvarn", "-ctk", "sjkvarn3", "-ctv", "sjkvarn2", "--sjkvarn-body-type", "sjkvarn4t",
            "--sjkvarn-staging-type", "tq6_0", "--sjkvarn-sink-type", "f16", "--sjkvarn-tail", "4096",
            "--sjkvarn-tail-max", "8192", "--sjkvarn-flush-chunk", "4", "--parallel", "1"};
    common_params dkv_sj_kvarn_inh;
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), dkv_sj_kvarn_inh, LLAMA_EXAMPLE_SERVER));
    {
        const auto draft = common_base_params_to_speculative(dkv_sj_kvarn_inh);
        const auto cparams = common_context_params_to_llama(draft);
        assert(cparams.sj_kvarn_bits_k == 3 && cparams.sj_kvarn_bits_v == 2);
        assert(cparams.sj_kvarn_body_type == GGML_TYPE_I16);
        assert(cparams.sj_kvarn_staging_type == GGML_TYPE_TQ6_0);
        assert(cparams.sj_kvarn_sink_type == GGML_TYPE_F16);
        assert(cparams.sj_kvarn_tail == 4096 && cparams.sj_kvarn_tail_max == 8192);
        assert(cparams.sj_kvarn_flush_chunk == 4 && cparams.sj_kvarn_edge_layers == 0);
        assert(cparams.type_k == GGML_TYPE_TQ6_0 && cparams.type_v == GGML_TYPE_TQ6_0);

        auto invalid = [](const common_params & p) {
            bool rejected = false;
            try {
                common_base_params_to_speculative(p);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            assert(rejected);
        };
        auto bad = dkv_sj_kvarn_inh;
        bad.speculative.draft.cache_type_k = GGML_TYPE_Q8_0;
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.speculative.draft.cache_type_v = GGML_TYPE_F16;
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.n_parallel = 2;
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.sj_kvarn_bits_k = 0;
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.speculative.draft.mparams.path = "draft.gguf";
        invalid(bad);
        bad = dkv_sj_kvarn_inh;
        bad.sj_kvarn_tail = 0;
        invalid(bad);
        for (int width = 1; width <= 8; ++width) {
            auto p = dkv_sj_kvarn_inh;
            p.n_ctx = 262144;
            p.speculative.draft.n_max = width;
            assert(common_context_params_to_llama(common_base_params_to_speculative(p)).sj_kvarn_tail == 4096);
        }
        bad = dkv_sj_kvarn_inh;
        bad.speculative.draft.sj_kvarn = false;
        const auto plain = common_base_params_to_speculative(bad);
        assert(plain.sj_kvarn_bits_k == 0 && plain.sj_kvarn_bits_v == 0);
        assert(plain.sj_kvarn_tail_max == 0 && plain.sj_kvarn_flush_chunk == 0);
        assert(plain.cache_type_k == COMMON_SJKVARN_MTP_DRAFT_KV[0] && plain.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
        assert(plain.speculative.draft.cache_type_sj_kvarn_default);
        assert(!draft.speculative.draft.cache_type_sj_kvarn_default);
    }

    {
        auto automatic = dkv_sj_kvarn_inh;
        automatic.speculative.draft.sj_kvarn = false;
        automatic.speculative.draft.sj_kvarn_explicit = false;
        automatic.speculative.draft.attn_window = 0;
        assert(common_speculative_draft_sj_kvarn_error(automatic) == nullptr);
        const auto draft = common_base_params_to_speculative(automatic);
        assert(draft.speculative.draft.sj_kvarn);
        assert(draft.sj_kvarn_bits_k == automatic.sj_kvarn_bits_k);
        assert(draft.sj_kvarn_bits_v == automatic.sj_kvarn_bits_v);
        assert(draft.cache_type_k == automatic.sj_kvarn_staging_type);
        assert(draft.cache_type_v == automatic.sj_kvarn_staging_type);
        assert(draft.speculative.draft.vocab_map == "auto:rm24h" && draft.speculative.draft.vocab_hot == 0);

        auto window = automatic;
        window.speculative.draft.attn_window = 4096;
        window.speculative.draft.attn_sink = 64;
        for (bool explicit_choice : { false, true }) {
            window.speculative.draft.sj_kvarn_explicit = explicit_choice;
            assert(common_speculative_draft_sj_kvarn_error(window) != nullptr);
            const auto fallback = common_base_params_to_speculative(window);
            assert(!fallback.speculative.draft.sj_kvarn);
            assert(fallback.sj_kvarn_bits_k == 0 && fallback.sj_kvarn_bits_v == 0);
            assert(fallback.cache_type_k == COMMON_SJKVARN_MTP_DRAFT_KV[0]);
            assert(fallback.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
            assert(fallback.speculative.draft.cache_type_sj_kvarn_default);
            assert(fallback.speculative.draft.vocab_map == "auto");
            auto cparams = common_context_params_to_llama(fallback);
            common_speculative_mtp_cparams(fallback, cparams);
            assert(cparams.sj_kvarn_bits_k == 0 && cparams.sj_kvarn_bits_v == 0);
            assert(cparams.draft_attn_window == 4096 && cparams.draft_attn_sink == 64);
        }
        window.speculative.draft.sj_kvarn = true;
        bool rejected = false;
        try {
            common_base_params_to_speculative(window);
        } catch (const std::invalid_argument & e) {
            rejected = true;
            assert(std::string(e.what()).find("--spec-draft-window") != std::string::npos);
        }
        assert(rejected);

        for (int mode = 0; mode < 9; ++mode) {
            auto unsupported = automatic;
            switch (mode) {
                case 0: unsupported.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE }; break;
                case 1: unsupported.speculative.draft.mparams.path = "draft.gguf"; break;
                case 2: unsupported.n_parallel = 2; break;
                case 3: unsupported.sj_kvarn_bits_k = 0; break;
                case 4: unsupported.sj_kvarn_bits_v = 0; break;
                case 5: unsupported.speculative.draft.cache_type_k = GGML_TYPE_F16; break;
                case 6: unsupported.speculative.draft.cache_type_v = GGML_TYPE_Q8_0; break;
                case 7: unsupported.sj_kvarn_tail = unsupported.speculative.draft.n_max; break;
                case 8: unsupported.speculative.draft.n_max = -1; break;
            }
            assert(common_speculative_draft_sj_kvarn_error(unsupported) != nullptr);
            if (mode == 2) {
                const std::string saved_rm24h = common_get_env("LLAMA_MTP_MULTI_RM24H");
                common_set_env("LLAMA_MTP_MULTI_RM24H", "");
                const auto fallback_def = common_base_params_to_speculative(unsupported);
                assert(!fallback_def.speculative.draft.sj_kvarn && fallback_def.speculative.draft.vocab_map == "auto:rm24h");
                common_set_env("LLAMA_MTP_MULTI_RM24H", "0");
                const auto fallback_off = common_base_params_to_speculative(unsupported);
                assert(!fallback_off.speculative.draft.sj_kvarn && fallback_off.speculative.draft.vocab_map == "auto");
                common_set_env("LLAMA_MTP_MULTI_RM24H", "");
                // one slot picked by the server keeps the shortlist of the auto slots; an explicit -np 1 does not
                auto one_slot = unsupported;
                one_slot.sj_kvarn_bits_k = 0; // no SJ-KVaRN trunk, so one slot takes the plain drafter path too
                one_slot.n_parallel = 1;
                one_slot.n_parallel_defaulted = false;
                assert(common_base_params_to_speculative(one_slot).speculative.draft.vocab_map == "auto");
                one_slot.n_parallel_defaulted = true;
                assert(common_base_params_to_speculative(one_slot).speculative.draft.vocab_map == "auto:rm24h");
                // SJ-KVaRN trunk: one slot (server-picked or -np 1) keeps the drafter SJ-KVaRN and takes rm24h like 4 slots do;
                // with a draft window the drafter is plain, and only the server-picked slot keeps the auto slots' list
                for (const bool defaulted : { false, true }) {
                    auto sj = unsupported;
                    sj.n_parallel = 1;
                    sj.n_parallel_defaulted = defaulted;
                    const auto sj_out = common_base_params_to_speculative(sj);
                    assert(sj_out.speculative.draft.sj_kvarn && sj_out.speculative.draft.vocab_map == "auto:rm24h");
                    sj.speculative.draft.attn_window = 4096;
                    const auto windowed = common_base_params_to_speculative(sj);
                    assert(!windowed.speculative.draft.sj_kvarn);
                    assert(windowed.speculative.draft.vocab_map == (defaulted ? "auto:rm24h" : "auto"));
                    sj.n_parallel = 4;
                    assert(common_base_params_to_speculative(sj).speculative.draft.vocab_map == "auto:rm24h");
                }
                common_set_env("LLAMA_MTP_MULTI_RM24H", saved_rm24h);
            } else {
                const auto fallback = common_base_params_to_speculative(unsupported);
                assert(!fallback.speculative.draft.sj_kvarn && fallback.speculative.draft.vocab_map == "auto");
            }
        }
        for (int mode = 0; mode < 4; ++mode) {
            auto overridden = automatic;
            switch (mode) {
                case 0: overridden.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP; break;
                case 1: overridden.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT; break;
                case 2: overridden.speculative.draft.vocab_map = "custom.txt"; break;
                case 3: overridden.speculative.draft.vocab_hot = 17; break;
            }
            const auto kept = common_base_params_to_speculative(overridden);
            assert(kept.speculative.draft.vocab_map == overridden.speculative.draft.vocab_map);
            assert(kept.speculative.draft.vocab_hot == overridden.speculative.draft.vocab_hot);
        }
        automatic.sj_kvarn_tail = automatic.speculative.draft.n_max + 1;
        assert(common_speculative_draft_sj_kvarn_error(automatic) == nullptr);
        automatic.speculative.draft.sj_kvarn_explicit = true;
        const auto disabled = common_base_params_to_speculative(automatic);
        assert(!disabled.speculative.draft.sj_kvarn);
        assert(disabled.sj_kvarn_bits_k == 0 && disabled.sj_kvarn_bits_v == 0);
        assert(disabled.cache_type_k == COMMON_SJKVARN_MTP_DRAFT_KV[0]);
        assert(disabled.cache_type_v == COMMON_SJKVARN_MTP_DRAFT_KV[1]);
        assert(disabled.speculative.draft.vocab_map == "auto");

        for (bool enabled : { false, true }) {
            argv = {"binary_name", enabled ? "--no-spec-draft-sjkvarn" : "--spec-draft-sjkvarn",
                    enabled ? "--spec-draft-sjkvarn" : "--no-spec-draft-sjkvarn",
                    "--spec-draft-vocab-map", "auto", "--spec-draft-vocab-hot", "0"};
            common_params parsed;
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), parsed, LLAMA_EXAMPLE_SERVER));
            assert(parsed.speculative.draft.sj_kvarn == enabled);
            assert(parsed.speculative.draft.sj_kvarn_explicit);
            assert(parsed.speculative.draft.vocab_map == "auto" && parsed.speculative.draft.vocab_hot == 0);
            assert(parsed.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP);
            assert(parsed.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT);
        }
    }

    assert(common_params().speculative.ngram_cache.hot_frac == 0.0f);
    argv = {"binary_name", "-m", "model_file.gguf", "--spec-ngram-cache-hot-frac", "0.25"};
    common_params hot_params;
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), hot_params, LLAMA_EXAMPLE_SERVER));
    assert(hot_params.speculative.ngram_cache.hot_frac == 0.25f);
    for (const auto * bad_frac : {"-0.1", "1.1", "nan", "inf", "0.25x"}) {
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-ngram-cache-hot-frac", bad_frac};
        common_params invalid_hot;
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), invalid_hot, LLAMA_EXAMPLE_SERVER));
    }

    // n-gram drafters request recurrent-state snapshots for in-place rollback (draft width, capped at 8);
    // --spec-n-rs-seq overrides, 0 = checkpoint restore on every partial acceptance
    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "ngram-cache", "--spec-ngram-cache-n-max", "7"};
    common_params ngram_rs_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), ngram_rs_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(ngram_rs_params.speculative.need_n_rs_seq() == 7);
    assert(!ngram_rs_params.speculative.ngram_cache.adaptive);
    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "ngram-cache", "--spec-ngram-cache-adaptive",
            "--spec-ngram-cache-n-max", "7", "--spec-ngram-cache-n-min-adaptive", "4"};
    common_params ngram_depth_params;
    assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), ngram_depth_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(ngram_depth_params.speculative.ngram_cache.adaptive);
    assert(ngram_depth_params.speculative.ngram_cache.n_min_adaptive == 4);
    assert(ngram_depth_params.speculative.need_n_rs_seq() == 7);
    for (const char * floor : {"0", "1025"}) {
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-ngram-cache-n-min-adaptive", floor};
        common_params invalid_ngram_depth;
        assert(!common_params_parse(argv.size(), list_str_to_char(argv).data(), invalid_ngram_depth, LLAMA_EXAMPLE_SPECULATIVE));
    }

    ngram_rs_params.speculative.ngram_cache.n_max = 0;
    assert(ngram_rs_params.speculative.need_n_rs_seq() == 8);   // the drafter's built-in default width
    ngram_rs_params.speculative.ngram_cache.n_max = 32;
    assert(ngram_rs_params.speculative.need_n_rs_seq() == 8);   // capped
    ngram_rs_params.n_batch = 4;
    ngram_rs_params.n_ubatch = 4;
    const llama_context_params ngram_rs_ctx_params = common_context_params_to_llama(ngram_rs_params);
    assert(ngram_rs_ctx_params.n_rs_seq == 8);
    assert(ngram_rs_ctx_params.n_batch == 10);
    assert(ngram_rs_ctx_params.n_ubatch == 10);

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "ngram-cache", "--spec-n-rs-seq", "0"};
    common_params ngram_rs0_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), ngram_rs0_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(ngram_rs0_params.speculative.need_n_rs_seq() == 0);

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp", "--spec-n-rs-seq", "-2"};
    common_params ngram_rs_bad_params;
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), ngram_rs_bad_params, LLAMA_EXAMPLE_SPECULATIVE));

    // the adaptive MTP type parses to the dedicated enum value
    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp-adaptive"};
    common_params spec_params;
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), spec_params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(std::find(spec_params.speculative.types.begin(), spec_params.speculative.types.end(),
                     COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != spec_params.speculative.types.end());

    argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp-adaptive", "--spec-draft-n-max", "2"};
    common_params invalid_adaptive_params;
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), invalid_adaptive_params, LLAMA_EXAMPLE_SPECULATIVE));

    // per-family speculative defaults (spec-defaults.h): qwen35 with an MTP head gets the adaptive MTP drafter
    // with the production settings unless --spec-type was given; explicit --spec-draft-* values are kept
    {
        const std::vector<enum common_speculative_type> types_none     = { COMMON_SPECULATIVE_TYPE_NONE };
        const std::vector<enum common_speculative_type> types_adaptive = { COMMON_SPECULATIVE_TYPE_NONE, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE };

        assert(common_speculative_family_default_find("qwen35", 1) != nullptr);
        assert(common_speculative_family_default_find("qwen35", 0) == nullptr);
        assert(common_speculative_family_default_find("llama",  1) == nullptr);
        assert(!common_speculative_family_defaults_str().empty());

        // qwen35 + nextn=1 -> the production settings, the same parameters as the explicit flags
        argv = {"binary_name", "-m", "model_file.gguf"};
        common_params auto_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), auto_params, LLAMA_EXAMPLE_SERVER));
        assert(auto_params.speculative.user_set == 0);
        assert(common_speculative_apply_family_default(auto_params.speculative, "qwen35", 1) != nullptr);
        assert(auto_params.speculative.types == types_adaptive);
        assert(auto_params.speculative.draft.n_max == 4);
        assert(auto_params.speculative.draft.n_min_adaptive == 3);
        assert(auto_params.speculative.draft.p_min == 0.0f);
        assert(auto_params.speculative.draft.vocab_map == "auto");
        assert(auto_params.speculative.draft.cache_type_k == GGML_TYPE_COUNT);
        assert(auto_params.speculative.draft.cache_type_v == GGML_TYPE_COUNT);

        argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp-adaptive", "--spec-draft-n-max", "4",
                "--spec-draft-n-min-adaptive", "3", "--spec-draft-p-min", "0"};
        common_params explicit_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), explicit_params, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_apply_family_default(explicit_params.speculative, "qwen35", 1) == nullptr);
        assert(explicit_params.speculative.types                == auto_params.speculative.types);
        assert(explicit_params.speculative.draft.n_max          == auto_params.speculative.draft.n_max);
        assert(explicit_params.speculative.draft.n_min          == auto_params.speculative.draft.n_min);
        assert(explicit_params.speculative.draft.n_min_adaptive == auto_params.speculative.draft.n_min_adaptive);
        assert(explicit_params.speculative.draft.p_min          == auto_params.speculative.draft.p_min);
        assert(explicit_params.speculative.draft.vocab_map      == auto_params.speculative.draft.vocab_map);
        assert(explicit_params.speculative.draft.chain          == auto_params.speculative.draft.chain);
        assert(explicit_params.speculative.need_n_rs_seq()      == auto_params.speculative.need_n_rs_seq());

        // qwen35 without an MTP head, and other architectures -> none
        argv = {"binary_name", "-m", "model_file.gguf"};
        common_params no_head_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), no_head_params, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_apply_family_default(no_head_params.speculative, "qwen35", 0) == nullptr);
        assert(no_head_params.speculative.types == types_none);
        assert(common_speculative_apply_family_default(no_head_params.speculative, "llama", 1) == nullptr);
        assert(no_head_params.speculative.types == types_none);
        assert(no_head_params.speculative.draft.n_max == 3);

        // an explicit --spec-type none turns the default off
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "none"};
        common_params none_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), none_params, LLAMA_EXAMPLE_SERVER));
        assert(none_params.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_TYPE);
        assert(common_speculative_apply_family_default(none_params.speculative, "qwen35", 1) == nullptr);
        assert(std::find(none_params.speculative.types.begin(), none_params.speculative.types.end(),
                         COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) == none_params.speculative.types.end());

        // an explicit --spec-draft-n-max without --spec-type -> the auto type with that n-max (the floor follows it)
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-n-max", "2"};
        common_params n_max_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), n_max_params, LLAMA_EXAMPLE_SERVER));
        assert(n_max_params.speculative.user_set == COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX);
        assert(common_speculative_apply_family_default(n_max_params.speculative, "qwen35", 1) != nullptr);
        assert(n_max_params.speculative.types == types_adaptive);
        assert(n_max_params.speculative.draft.n_max == 2);
        assert(n_max_params.speculative.draft.n_min_adaptive == 2);

        // other explicit draft values are kept on top of the default
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-p-min", "0.5", "--spec-draft-vocab-map", "none",
                "--spec-draft-n-min-adaptive", "5"};
        common_params kept_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kept_params, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_apply_family_default(kept_params.speculative, "qwen35", 1) != nullptr);
        assert(kept_params.speculative.draft.p_min == 0.5f);
        assert(kept_params.speculative.draft.vocab_map == "none");
        assert(kept_params.speculative.draft.n_min_adaptive == 5);
        assert(kept_params.speculative.draft.n_max == 5);

        // an explicit --spec-draft-n-max 0 asks for no drafting
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-n-max", "0"};
        common_params n_max0_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), n_max0_params, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_apply_family_default(n_max0_params.speculative, "qwen35", 1) == nullptr);
        assert(n_max0_params.speculative.types == types_none);

        // a separate draft model turns the default off
        argv = {"binary_name", "-m", "model_file.gguf", "-md", "draft_file.gguf"};
        common_params draft_model_params;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), draft_model_params, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_apply_family_default(draft_model_params.speculative, "qwen35", 1) == nullptr);
        assert(draft_model_params.speculative.types == types_none);
        // nemochonk: <= 12 GB auto-disables built-in MTP by default in v0.9.4.1;
        // opt-in LLAMA_COMPACT_MOE_DRAFTER=auto keeps 10-12 GB ON (8 GB still skips); >= 16 GB stays ON
        unsetenv("LLAMA_DEFAULTS");
        unsetenv("LLAMA_ARG_SPEC_TYPE");
        unsetenv("LLAMA_COMPACT_MOE_DRAFTER");
        argv = {"binary_name", "-m", "model_file.gguf"};
        common_params nemo_auto;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nemo_auto, LLAMA_EXAMPLE_SERVER));
        for (size_t mib : { size_t(8192), size_t(10240), size_t(11900), size_t(12288), size_t(13312) }) {
            assert(common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, mib));
        }
        setenv("LLAMA_COMPACT_MOE_DRAFTER", "auto", 1);
        assert(common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, 8192));
        for (size_t mib : { size_t(10240), size_t(11900), size_t(12288), size_t(13312) }) {
            assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, mib));
        }
        unsetenv("LLAMA_COMPACT_MOE_DRAFTER");
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, 0));     // CPU-only
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, 16384)); // 16 GB
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, 24576)); // 24 GB
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 0, 12288)); // no MTP head
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "qwen35",    1, 12288)); // non-nemochonk
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "qwen4exp",  1, 12288)); // non-nemochonk

        // explicit opt-in via --spec-type draft-mtp-adaptive, --spec-type draft-mtp, LLAMA_ARG_SPEC_TYPE, or --spec-draft-n-max
        argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp-adaptive"};
        common_params nemo_optin_adapt;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nemo_optin_adapt, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_small_gpu(nemo_optin_adapt.speculative, "nemochonk", 1, 12288));

        argv = {"binary_name", "-m", "model_file.gguf", "--spec-type", "draft-mtp"};
        common_params nemo_optin_mtp;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nemo_optin_mtp, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_small_gpu(nemo_optin_mtp.speculative, "nemochonk", 1, 12288));

        setenv("LLAMA_ARG_SPEC_TYPE", "draft-mtp-adaptive", 1);
        argv = {"binary_name", "-m", "model_file.gguf"};
        common_params nemo_optin_env;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nemo_optin_env, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_small_gpu(nemo_optin_env.speculative, "nemochonk", 1, 12288));
        unsetenv("LLAMA_ARG_SPEC_TYPE");

        argv = {"binary_name", "-m", "model_file.gguf", "--spec-draft-n-max", "3"};
        common_params nemo_optin_nmax;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nemo_optin_nmax, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_small_gpu(nemo_optin_nmax.speculative, "nemochonk", 1, 12288));

        // LLAMA_DEFAULTS=legacy restores old behavior on <= 12 GB
        setenv("LLAMA_DEFAULTS", "legacy", 1);
        assert(!common_speculative_family_default_skip_small_gpu(nemo_auto.speculative, "nemochonk", 1, 12288));
        unsetenv("LLAMA_DEFAULTS");
        // nemochonk with -np > 1 and offloaded MoE experts skips auto-MTP (explicit --spec-type stays opt-in)
        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "--cpu-moe"};
        common_params nc_mu_cmoe;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_mu_cmoe, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_family_default_skip_mu_offload(nc_mu_cmoe, "nemochonk"));
        assert(!common_speculative_family_default_skip_mu_offload(nc_mu_cmoe, "qwen35"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "--n-cpu-moe", "12"};
        common_params nc_mu_ncmoe;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_mu_ncmoe, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_family_default_skip_mu_offload(nc_mu_ncmoe, "nemochonk"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "--n-cpu-moe", "auto"};
        common_params nc_mu_ncmoe_auto;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_mu_ncmoe_auto, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_family_default_skip_mu_offload(nc_mu_ncmoe_auto, "nemochonk"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "--moe-cache", "on"};
        common_params nc_mu_mcache;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_mu_mcache, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_family_default_skip_mu_offload(nc_mu_mcache, "nemochonk"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "-ngl", "0"};
        common_params nc_mu_ngl0;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_mu_ngl0, LLAMA_EXAMPLE_SERVER));
        assert(common_speculative_family_default_skip_mu_offload(nc_mu_ngl0, "nemochonk"));

        // single-slot, GPU-resident multi-slot, and --n-cpu-moe 0 keep auto-MTP enabled
        argv = {"binary_name", "-m", "model_file.gguf", "-np", "1", "--cpu-moe"};
        common_params nc_1u_cmoe;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_1u_cmoe, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_mu_offload(nc_1u_cmoe, "nemochonk"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2"};
        common_params nc_2u_gpu;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_2u_gpu, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_mu_offload(nc_2u_gpu, "nemochonk"));

        argv = {"binary_name", "-m", "model_file.gguf", "-np", "2", "--n-cpu-moe", "0"};
        common_params nc_2u_ncmoe0;
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), nc_2u_ncmoe0, LLAMA_EXAMPLE_SERVER));
        assert(!common_speculative_family_default_skip_mu_offload(nc_2u_ncmoe0, "nemochonk"));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    printf("test-arg-parser: test MoE cache and repack modes\n\n");

    {
        common_params mode_params;
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO);
        assert(mode_params.moe_cache.mode_explicit == false);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED);
    }

    const std::vector<std::vector<std::string>> invalid_moe_cache_args = {
        {"binary_name", "--moe-cache"},
        {"binary_name", "--moe-cache", "invalid"},
        {"binary_name", "--moe-cache", "-1"},
        {"binary_name", "--moe-cache", "1048577"},
        {"binary_name", "--moe-cache", "256x"},
        {"binary_name", "--moe-cache", "999999999999999999999999"},
    };
    for (auto invalid_argv : invalid_moe_cache_args) {
        common_params mode_params;
        assert(false == common_params_parse(
                invalid_argv.size(), list_str_to_char(invalid_argv).data(),
                mode_params, LLAMA_EXAMPLE_COMMON));
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "auto"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO);
        assert(mode_params.moe_cache.budget_mib == 0);
        assert(mode_params.moe_cache.mode_explicit == true);
        assert(mode_params.no_extra_bufts == false);
        const llama_context_params cparams = common_context_params_to_llama(mode_params);
        assert(cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_AUTO);
        assert(cparams.moe_cache_budget_mib == 0);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "on", "--repack"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON);
        assert(mode_params.moe_cache.budget_mib == 0);
        assert(mode_params.no_extra_bufts == true);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_ON);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--repack", "--moe-cache", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON);
        assert(mode_params.moe_cache.budget_mib == 256);
        assert(mode_params.no_extra_bufts == true);
        const llama_context_params cparams = common_context_params_to_llama(mode_params);
        assert(cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_ON);
        assert(cparams.moe_cache_budget_mib == 256);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "1048576"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON);
        assert(mode_params.moe_cache.budget_mib == 1048576);
        assert(mode_params.no_extra_bufts == true);
        assert(common_context_params_to_llama(mode_params).moe_cache_budget_mib == 1048576);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "256", "--moe-cache", "auto"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO);
        assert(mode_params.moe_cache.budget_mib == 0);
        assert(mode_params.no_extra_bufts == false);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_AUTO);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "off", "--repack"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF);
        assert(mode_params.moe_cache.budget_mib == 0);
        assert(mode_params.no_extra_bufts == false);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "-m", "model.gguf", "--moe-cache", "0"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF);
        assert(mode_params.moe_cache.budget_mib == 0);
        assert(mode_params.no_extra_bufts == false);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF);
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    for (const char * value : { "0", "1" }) {
        setenv("LLAMA_ARG_SPEC_DRAFT_SJKVARN", value, true);
        setenv("LLAMA_ARG_SPEC_DRAFT_VOCAB_MAP", "auto:24576", true);
        setenv("LLAMA_ARG_SPEC_DRAFT_VOCAB_HOT", "2048", true);
        common_params from_env;
        argv = {"binary_name"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), from_env, LLAMA_EXAMPLE_SERVER));
        assert(from_env.speculative.draft.sj_kvarn == (value[0] == '1'));
        assert(from_env.speculative.draft.sj_kvarn_explicit);
        assert(from_env.speculative.draft.vocab_map == "auto:24576" && from_env.speculative.draft.vocab_hot == 2048);
        assert(from_env.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP);
        assert(from_env.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT);
        common_params from_cli;
        argv = {"binary_name", value[0] == '1' ? "--no-spec-draft-sjkvarn" : "--spec-draft-sjkvarn",
                "--spec-draft-vocab-map", "auto", "--spec-draft-vocab-hot", "0"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), from_cli, LLAMA_EXAMPLE_SERVER));
        assert(from_cli.speculative.draft.sj_kvarn == (value[0] == '0'));
        assert(from_cli.speculative.draft.sj_kvarn_explicit);
        assert(from_cli.speculative.draft.vocab_map == "auto" && from_cli.speculative.draft.vocab_hot == 0);
    }
    unsetenv("LLAMA_ARG_SPEC_DRAFT_SJKVARN");
    unsetenv("LLAMA_ARG_SPEC_DRAFT_VOCAB_MAP");
    unsetenv("LLAMA_ARG_SPEC_DRAFT_VOCAB_HOT");
    setenv("LLAMA_ARG_SPEC_DRAFT_SJKVARN", "1", true);
    setenv("LLAMA_ARG_NO_SPEC_DRAFT_SJKVARN", "1", true);
    {
        common_params negated;
        argv = {"binary_name"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), negated, LLAMA_EXAMPLE_SERVER));
        assert(negated.speculative.draft.sj_kvarn_explicit && !negated.speculative.draft.sj_kvarn);
        argv = {"binary_name", "--spec-draft-sjkvarn"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), negated, LLAMA_EXAMPLE_SERVER));
        assert(negated.speculative.draft.sj_kvarn_explicit && negated.speculative.draft.sj_kvarn);
    }
    unsetenv("LLAMA_ARG_SPEC_DRAFT_SJKVARN");
    unsetenv("LLAMA_ARG_NO_SPEC_DRAFT_SJKVARN");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    unsetenv("LLAMA_ARG_LOAD_MODE");
    setenv("LLAMA_ARG_MOE_CACHE", "invalid", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MOE_CACHE", "on", true);
    {
        common_params mode_params;
        argv = {"binary_name"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON);
        assert(mode_params.moe_cache.mode_explicit == true);
        assert(mode_params.no_extra_bufts == true);
    }

    {
        common_params mode_params;
        argv = {"binary_name", "--moe-cache", "off"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), mode_params, LLAMA_EXAMPLE_COMMON));
        assert(mode_params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF);
        assert(mode_params.moe_cache.mode_explicit == true);
        assert(mode_params.no_extra_bufts == false);
        assert(common_context_params_to_llama(mode_params).moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF);
    }
    unsetenv("LLAMA_ARG_MOE_CACHE");

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    {
        printf("test-arg-parser: test --kv-stream-arena-mib\n\n");
        common_params kv_stream_params;
        assert(kv_stream_params.kv_stream_arena_mib == 0);

        argv = {"binary_name", "-m", "model.gguf", "--kv-stream-arena-mib", "4096"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_stream_params, LLAMA_EXAMPLE_COMMON));
        assert(kv_stream_params.kv_stream_arena_mib == 4096);

        // legacy alias must set the same field
        common_params kv_stream_alias_params;
        argv = {"binary_name", "-m", "model.gguf", "--kv-stream-stage-mib", "2048"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_stream_alias_params, LLAMA_EXAMPLE_COMMON));
        assert(kv_stream_alias_params.kv_stream_arena_mib == 2048);

        // negative values are rejected
        argv = {"binary_name", "--kv-stream-arena-mib", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_stream_params, LLAMA_EXAMPLE_COMMON));
        argv = {"binary_name", "--kv-stream-stage-mib", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_stream_params, LLAMA_EXAMPLE_COMMON));

        // 0 explicitly disables it and is not rejected
        common_params kv_stream_disabled_params;
        argv = {"binary_name", "-m", "model.gguf", "--kv-stream-arena-mib", "0"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_stream_disabled_params, LLAMA_EXAMPLE_COMMON));
        assert(kv_stream_disabled_params.kv_stream_arena_mib == 0);
    }

    {
        common_params kv_unified_default;
        argv = {"binary_name", "-m", "model.gguf"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_unified_default, LLAMA_EXAMPLE_SERVER));
        assert(!kv_unified_default.kv_unified_set && !kv_unified_default.kv_unified);

        common_params kv_unified_on;
        argv.push_back("-kvu");
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_unified_on, LLAMA_EXAMPLE_SERVER));
        assert(kv_unified_on.kv_unified_set && kv_unified_on.kv_unified);

        common_params kv_unified_off;
        argv.back() = "--no-kv-unified";
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), kv_unified_off, LLAMA_EXAMPLE_SERVER));
        assert(kv_unified_off.kv_unified_set && !kv_unified_off.kv_unified);

        // --slot-ctx and --kv-unified-per-slot enable unified KV unless explicitly disabled with --no-kv-unified
        common_params slot_ctx_auto_kvu;
        std::vector<std::string> a_sctx = {"binary_name", "-m", "model.gguf", "-np", "4", "--slot-ctx", "524288,131072,131072,131072"};
        assert(common_params_parse(a_sctx.size(), list_str_to_char(a_sctx).data(), slot_ctx_auto_kvu, LLAMA_EXAMPLE_SERVER));
        assert(!slot_ctx_auto_kvu.kv_unified_set && slot_ctx_auto_kvu.kv_unified);

        common_params slot_ctx_no_kvu;
        a_sctx.push_back("--no-kv-unified");
        assert(common_params_parse(a_sctx.size(), list_str_to_char(a_sctx).data(), slot_ctx_no_kvu, LLAMA_EXAMPLE_SERVER));
        assert(slot_ctx_no_kvu.kv_unified_set && !slot_ctx_no_kvu.kv_unified);

        common_params per_slot_auto_kvu;
        std::vector<std::string> a_per = {"binary_name", "-m", "model.gguf", "-np", "4", "--kv-unified-per-slot", "32768"};
        assert(common_params_parse(a_per.size(), list_str_to_char(a_per).data(), per_slot_auto_kvu, LLAMA_EXAMPLE_SERVER));
        assert(!per_slot_auto_kvu.kv_unified_set && per_slot_auto_kvu.kv_unified);

        common_params per_slot_no_kvu;
        a_per.push_back("--no-kv-unified");
        assert(common_params_parse(a_per.size(), list_str_to_char(a_per).data(), per_slot_no_kvu, LLAMA_EXAMPLE_SERVER));
        assert(per_slot_no_kvu.kv_unified_set && !per_slot_no_kvu.kv_unified);
    }

    {
        printf("test-arg-parser: test KVNP --kv-gpu-tokens default with several sequences\n\n");
        auto conv = [&](std::vector<std::string> a, int np, bool unified) {
            common_params p;
            assert(true == common_params_parse(a.size(), list_str_to_char(a).data(), p, LLAMA_EXAMPLE_COMMON));
            p.n_parallel = np; p.kv_unified = unified;
            return common_context_params_to_llama(p).kv_gpu_tokens;
        };
        const std::vector<std::string> sj = {"binary_name", "-m", "model.gguf", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4"};
        std::vector<std::string> sj_x = sj; sj_x.push_back("--kv-gpu-tokens"); sj_x.push_back("32768");
        assert(conv(sj, 1, false) == 32768);   // one sequence: default unchanged
        assert(conv(sj, 2, false) == 0);       // -np 2
        assert(conv(sj, 2, true)  == 0);       // -np 2 --kv-unified (SJ-KVaRN keeps one stream per sequence)
        assert(conv(sj, 4, false) == 0);       // server -np auto = 4 slots
        assert(conv(sj, 4, true)  == 0);       // server -np auto with --kv-unified
        assert(conv(sj_x, 2, false) == 32768); // explicit value kept (the kv cache still reports the error)
        assert(conv(sj_x, 1, false) == 32768);
    }

#ifndef _WIN32
    {
        printf("test-arg-parser: test the default KV cache for a draft model that shares it, one and several slots\n\n");
        const auto dir = std::filesystem::temp_directory_path() / "llama_test_shared_kv_draft";
        std::filesystem::create_directories(dir);
        const auto write = [&](const char * name, const std::string & arch) {
            const std::string p = (dir / name).string();
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", arch.c_str());
            for (const auto & e : std::vector<std::pair<std::string, uint32_t>>{ { "block_count", 60 }, { "attention.head_count_kv", 4 },
                    { "attention.key_length", 512 }, { "attention.value_length", 512 }, { "attention.sliding_window", 1024 },
                    { "attention.key_length_swa", 256 }, { "attention.value_length_swa", 256 } }) {
                gguf_set_val_u32(g, (arch + "." + e.first).c_str(), e.second);
            }
            assert(gguf_write_to_file(g, p.c_str(), true));
            gguf_free(g);
            return p;
        };
        const std::string g4 = write("g4.gguf", "gemma4"), dft = write("dft.gguf", "gemma4-assistant"), other = write("other.gguf", "qwen35");
        const char * old = getenv("LLAMA_INK_KV44");
        const std::string saved = old ? old : "";
        // "sj" = SJ-KVaRN 4/4, else the plain type; "K/V" when they differ. fetched: a draft model that a download brings
        const auto kv = [&](std::vector<std::string> args, const std::string & fetched = "") {
            args.insert(args.begin(), { "binary_name", "-m", g4 });
            common_params p;
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            if (!fetched.empty()) {
                assert(!p.speculative.draft.mparams.empty() && p.speculative.draft.mparams.path != fetched);
                p.speculative.draft.mparams.path = fetched;
                common_models_handler handler;
                common_models_handler_apply(handler, p);
            }
            const std::string k = p.sj_kvarn_bits_k > 0 ? "sj" : ggml_type_name(p.cache_type_k);
            const std::string v = p.sj_kvarn_bits_v > 0 ? "sj" : ggml_type_name(p.cache_type_v);
            return k == v ? k : k + "/" + v;
        };
        // as users start it: the default needs a CUDA GPU
        bool cuda = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            cuda = cuda || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_dev_get(i)))) == "CUDA";
        }
        unsetenv("LLAMA_INK_KV44");
        printf("test-arg-parser: %s\n", cuda ? "with a CUDA GPU" : "without a CUDA GPU: F16 is the default");
        assert(kv({}) == (cuda ? "sj" : "f16"));
        assert(kv({ "-np", "4" }) == (cuda ? "sj" : "f16"));
        assert(kv({ "-md", dft, "-np", "2" }) == (cuda ? "sj" : "f16"));
        assert(kv({ "-hfd", "org/repo", "-np", "2" }, dft) == (cuda ? "sj" : "f16"));
        assert(kv({ "-hfd", "org/repo", "-np", "2" }, other) == (cuda ? "sj" : "f16"));
        setenv("LLAMA_INK_KV44", "0", 1);
        assert(kv({ "-np", "4" }) == "f16");
        assert(kv({ "-md", dft, "-np", "4" }) == "f16");
        assert(kv({ "-hfd", "org/repo", "-np", "4" }, dft) == "f16");
        setenv("LLAMA_INK_KV44", "1", 1); // the default without a CUDA GPU
        assert(kv({ "-hfd", "org/repo" }, dft) == "sj");
        assert(kv({ "-hfd", "org/repo", "-np", "1" }, dft) == "sj");
        assert(kv({ "-hfd", "org/repo", "-np", "4" }, dft) == "sj");
        assert(kv({ "-hfd", "org/repo", "-np", "4" }, other) == "sj");
        assert(kv({ "-hfd", "org/repo", "-np", "4", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4" }, dft) == "sj");
        assert(kv({ "-md", dft, "-np", "4", "-ctk", "q8_0" }) == "q8_0/f16");  // one given: the other stays as it was
        assert(kv({ "-md", dft, "-np", "4", "-ctv", "q8_0" }) == "f16/q8_0");
        assert(kv({}) == "sj");
        assert(kv({ "-np", "4" }) == "sj");
        assert(kv({ "-md", dft }) == "sj");
        assert(kv({ "-md", dft, "-np", "1" }) == "sj");
        assert(kv({ "-md", dft, "-np", "2" }) == "sj");
        assert(kv({ "-np", "4", "-md", dft }) == "sj");
        assert(kv({ "-md", dft, "-np", "2", "-sm", "tensor" }) == "q8_0"); // a cache split by heads takes this drafter with one slot only
        assert(kv({ "-hfd", "org/repo", "-np", "4", "-sm", "tensor" }, dft) == "q8_0");
        assert(kv({ "-md", dft, "-np", "1", "-sm", "tensor" }) == "sj");
        setenv("LLAMA_SJMTP", "0", 1); // this drafter over SJ-KVaRN switched off
        assert(kv({ "-md", dft, "-np", "2" }) == "q8_0");
        unsetenv("LLAMA_SJMTP");
        assert(kv({ "-md", dft, "--kv-unified" }) == "sj");                          // four automatic slots
        assert(kv({ "-md", dft, "-np", "2", "--slot-ctx", "8192,4096" }) == "sj");
        assert(kv({ "-md", dft, "--kv-unified-per-slot", "8192" }) == "sj");         // four automatic slots
        assert(kv({ "-md", other, "-np", "4" }) == "sj");                              // a draft model with its own cache
        assert(kv({ "-md", dft, "-np", "4", "-ctk", "sjkvarn4", "-ctv", "sjkvarn4" }) == "sj");
        assert(kv({ "-md", dft, "-np", "4", "-ctk", "f16", "-ctv", "f16" }) == "f16");
        if (old) {
            setenv("LLAMA_INK_KV44", saved.c_str(), 1);
        } else {
            unsetenv("LLAMA_INK_KV44");
        }
        std::filesystem::remove_all(dir);
    }
#endif

    {
        printf("test-arg-parser: test a draft file that cannot be used\n\n");
        const auto dir = std::filesystem::temp_directory_path() / "llama_test_draft_file";
        std::filesystem::create_directories(dir);
        const std::string good = (dir / "good.gguf").string(), cut = (dir / "cut.gguf").string(), missing = (dir / "missing.gguf").string();
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen2");
        assert(gguf_write_to_file(g, good.c_str(), true));
        gguf_free(g);
        std::ofstream(cut, std::ios::binary) << "GGUF";
        const auto error = [&](const std::string & file, const std::string & type = "") {
            std::vector<std::string> args = { "binary_name", "-m", good };
            if (!file.empty()) {
                args.insert(args.end(), { "-md", file });
            }
            if (!type.empty()) {
                args.insert(args.end(), { "--spec-type", type });
            }
            common_params p;
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            return common_draft_file_error(p);
        };
        assert(error("").empty());
        assert(error(good).empty());
        assert(error(dir.string()).empty());
        assert(error(missing).find("opened") != std::string::npos);
        assert(error(cut).find("GGUF") != std::string::npos);
        assert(error(missing, "none").empty()); // the file is not used: a warning, as before
        assert(error(missing, "ngram-simple").empty());
        assert(!error(missing, "draft-simple").empty());
        common_params found; // named by a preset or found beside the model: a warning at most, as before
        found.speculative.draft.mparams.path = missing;
        assert(common_draft_file_error(found).empty());
        std::filesystem::remove_all(dir);
    }

    {
        printf("test-arg-parser: test qwen4exp SJ-KVaRN 4/4 default & server n_parallel_explicit\n\n");
        const auto tmp_dir = std::filesystem::temp_directory_path() / "llama_test_q4_kv44";
        std::filesystem::create_directories(tmp_dir);
        auto write_q4 = [&](const char * fname, uint32_t dk) {
            const std::string p = (tmp_dir / fname).string();
            struct gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "qwen4exp");
            gguf_set_val_u32(g, "qwen4exp.attention.key_length", dk);
            gguf_set_val_u32(g, "qwen4exp.attention.value_length", dk);
            gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
            gguf_free(g);
            return p;
        };
        const std::string q4_256 = write_q4("q4_d256.gguf", 256);
        const std::string q4_512 = write_q4("q4_d512.gguf", 512);
        const std::string q4_128 = write_q4("q4_d128.gguf", 128);

        common_params p_auto;
        std::vector<std::string> a256 = {"binary_name", "-m", q4_256};
        assert(common_params_parse(a256.size(), list_str_to_char(a256).data(), p_auto, LLAMA_EXAMPLE_SERVER));
        assert(p_auto.sj_kvarn_bits_k == 4 && p_auto.sj_kvarn_bits_v == 4);
        assert(p_auto.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED);
        assert(!p_auto.n_parallel_explicit && p_auto.n_parallel == -1);
        common_params p_auto_np1 = p_auto;
        p_auto_np1.n_parallel = 1; // as server_prepare_params sets for single-user Qwen4
        bool has_gpu_backend = false;
        bool has_cuda_qsa_backend = false;
        bool has_non_cuda_dgpu = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (!dev) {
                continue;
            }
            const auto dtype = ggml_backend_dev_type(dev);
            if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                has_gpu_backend = true;
                const bool dev_qsa = dtype == GGML_BACKEND_DEVICE_TYPE_GPU &&
                        ggml_backend_reg_get_proc_address(
                                ggml_backend_dev_backend_reg(dev),
                                "ggml_backend_cuda_qsa_resident_buffer_type") != nullptr;
                if (dev_qsa) {
                    has_cuda_qsa_backend = true;
                } else if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    has_non_cuda_dgpu = true;
                }
            }
        }
        const uint32_t expected_kv_gpu = (!has_gpu_backend || (has_cuda_qsa_backend && !has_non_cuda_dgpu)) ? 32768u : 0u;
        assert(common_context_params_to_llama(p_auto_np1).kv_gpu_tokens == expected_kv_gpu);

        common_params p_cpu_only;
        std::vector<std::string> a256_ngl0 = {"binary_name", "-m", q4_256, "-ngl", "0"};
        assert(common_params_parse(a256_ngl0.size(), list_str_to_char(a256_ngl0).data(), p_cpu_only, LLAMA_EXAMPLE_COMMON));
        assert(common_context_params_to_llama(p_cpu_only).kv_gpu_tokens == 0);

        common_params p_512;
        std::vector<std::string> a512 = {"binary_name", "-m", q4_512};
        assert(common_params_parse(a512.size(), list_str_to_char(a512).data(), p_512, LLAMA_EXAMPLE_COMMON));
        assert(p_512.sj_kvarn_bits_k == 4 && p_512.sj_kvarn_bits_v == 4);
        assert(p_512.kv_gpu_tokens == 0);
        assert(common_context_params_to_llama(p_512).kv_gpu_tokens == 0);

        common_params p_expl_np;
        std::vector<std::string> a256_np = {"binary_name", "-m", q4_256, "-np", "4"};
        assert(common_params_parse(a256_np.size(), list_str_to_char(a256_np).data(), p_expl_np, LLAMA_EXAMPLE_SERVER));

        // --preset 16qwen4 --fit off must still apply the 249856 non-DSJ MTP draft window cap
        {
            const std::string q4_mtp = (tmp_dir / "q4_mtp.gguf").string();
            struct ggml_context * gctx = ggml_init({ 2*ggml_tensor_overhead() + 512, nullptr, false });
            assert(gctx);
            struct gguf_context * gm = gguf_init_empty();
            gguf_set_val_str(gm, "general.architecture", "qwen4exp");
            gguf_set_val_u32(gm, "qwen4exp.block_count", 1);
            gguf_set_val_u32(gm, "qwen4exp.attention.key_length", 256);
            gguf_set_val_u32(gm, "qwen4exp.attention.value_length", 256);
            gguf_set_val_u32(gm, "qwen4exp.nextn_predict_layers", 1);
            gguf_set_val_u32(gm, "qwen4exp.context_length", 262144);
            struct ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 2, 2);
            ggml_set_name(t, "blk.0.nextn.eh_proj.weight");
            for (int i = 0; i < 4; ++i) { ((float *) t->data)[i] = 1.0f; }
            gguf_add_tensor(gm, t);
            assert(gguf_write_to_file(gm, q4_mtp.c_str(), /*only_meta=*/false));
            gguf_free(gm);
            ggml_free(gctx);

            common_params p_16fitoff;
            std::vector<std::string> a_16 = {"binary_name", "--preset", "16qwen4", "--fit", "off", "-ngl", "0", "-m", q4_mtp};
            assert(common_params_parse(a_16.size(), list_str_to_char(a_16).data(), p_16fitoff, LLAMA_EXAMPLE_SERVER));
            assert(common_speculative_apply_model_default(p_16fitoff));
            auto mp = common_model_params_to_llama(p_16fitoff);
            auto cp = common_context_params_to_llama(p_16fitoff);
            common_fit_apply(p_16fitoff, mp, cp);
            assert(p_16fitoff.speculative.draft.attn_window == 249856);
            assert(p_16fitoff.draft_window_ladder.empty());
        }
        assert(p_expl_np.n_parallel_explicit && p_expl_np.n_parallel == 4);

        common_params p_dummy;
        std::vector<std::string> a128 = {"binary_name", "-m", q4_128};
        assert(common_params_parse(a128.size(), list_str_to_char(a128).data(), p_dummy, LLAMA_EXAMPLE_COMMON));
        assert(p_dummy.sj_kvarn_bits_k == 0 && p_dummy.sj_kvarn_bits_v == 0);

        common_params p_expl_f16;
        std::vector<std::string> a256_f16 = {"binary_name", "-m", q4_256, "-ctk", "f16", "-ctv", "f16"};
        assert(common_params_parse(a256_f16.size(), list_str_to_char(a256_f16).data(), p_expl_f16, LLAMA_EXAMPLE_COMMON));
        assert(p_expl_f16.sj_kvarn_bits_k == 0 && p_expl_f16.sj_kvarn_bits_v == 0);
        assert(common_context_params_to_llama(p_expl_f16).kv_gpu_tokens == 0);

        common_params p_expl_q8;
        std::vector<std::string> a256_q8 = {"binary_name", "-m", q4_256, "-ctk", "q8_0", "-ctv", "q8_0"};
        assert(common_params_parse(a256_q8.size(), list_str_to_char(a256_q8).data(), p_expl_q8, LLAMA_EXAMPLE_COMMON));
        assert(common_context_params_to_llama(p_expl_q8).kv_gpu_tokens == 0);

        common_params p_q8_conflict;
        std::vector<std::string> a256_q8_kvgpu = {"binary_name", "-m", q4_256, "-ctk", "q8_0", "-ctv", "q8_0", "--kv-gpu-tokens", "32768"};
        assert(common_params_parse(a256_q8_kvgpu.size(), list_str_to_char(a256_q8_kvgpu).data(), p_q8_conflict, LLAMA_EXAMPLE_COMMON));
        {
            bool threw = false;
            try {
                common_context_params_to_llama(p_q8_conflict);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            assert(threw);
        }

        common_params p_nkvo;
        std::vector<std::string> a256_nkvo = {"binary_name", "-m", q4_256, "-nkvo"};
        assert(common_params_parse(a256_nkvo.size(), list_str_to_char(a256_nkvo).data(), p_nkvo, LLAMA_EXAMPLE_COMMON));
        assert(common_context_params_to_llama(p_nkvo).kv_gpu_tokens == 0);

        for (const char * bty : {"sjkvarn4t", "turbo4"}) {
            common_params p_body;
            std::vector<std::string> ab = {"binary_name", "-m", q4_256, "--sjkvarn-body-type", bty};
            assert(common_params_parse(ab.size(), list_str_to_char(ab).data(), p_body, LLAMA_EXAMPLE_COMMON));
            assert(common_context_params_to_llama(p_body).kv_gpu_tokens == 0);
        }

        for (const std::vector<std::string> & bad_kvgpu : {
                std::vector<std::string>{"binary_name", "-m", q4_256, "-nkvo", "--kv-gpu-tokens", "32768"},
                std::vector<std::string>{"binary_name", "-m", q4_256, "--sjkvarn-body-type", "turbo4", "--kv-gpu-tokens", "32768"},
                std::vector<std::string>{"binary_name", "-m", q4_256, "-ngl", "0", "--kv-gpu-tokens", "32768"},
        }) {
            std::vector<std::string> argv = bad_kvgpu;
            common_params p_bad;
            assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), p_bad, LLAMA_EXAMPLE_COMMON));
            bool threw = false;
            try {
                common_context_params_to_llama(p_bad);
            } catch (const std::invalid_argument &) {
                threw = true;
            }
            assert(threw);
        }

        common_params p_np2_fitoff;
        std::vector<std::string> anp2 = {"binary_name", "-m", q4_256, "-np", "2", "-c", "524288", "--fit", "off"};
        assert(common_params_parse(anp2.size(), list_str_to_char(anp2).data(), p_np2_fitoff, LLAMA_EXAMPLE_SERVER));
        assert(common_context_params_to_llama(p_np2_fitoff).kv_gpu_tokens == expected_kv_gpu);

        common_params p_tail16k;
        std::vector<std::string> atail = {"binary_name", "-m", q4_256, "--sjkvarn-tail-max", "16384"};
        assert(common_params_parse(atail.size(), list_str_to_char(atail).data(), p_tail16k, LLAMA_EXAMPLE_COMMON));
        assert(!p_tail16k.op_offload_explicit);
        const uint32_t expected_tail16k = expected_kv_gpu > 0 ? 36864u : 0u;
        assert(common_context_params_to_llama(p_tail16k).kv_gpu_tokens == expected_tail16k);

        common_params p_opoff_expl;
        std::vector<std::string> aopoff = {"binary_name", "-m", q4_256, "--no-op-offload"};
        assert(common_params_parse(aopoff.size(), list_str_to_char(aopoff).data(), p_opoff_expl, LLAMA_EXAMPLE_COMMON));
        assert(p_opoff_expl.op_offload_explicit && p_opoff_expl.no_op_offload);

        // config.ini cache-type and parallel must count as explicit and prevent zero-flag overrides
        {
            const auto cfg_root = tmp_dir / "xdg_cfg";
            std::filesystem::create_directories(cfg_root / "llama.cpp");
            {
                std::ofstream ini(cfg_root / "llama.cpp" / "config.ini");
                ini << "cache-type-k = f16\n";
                ini << "cache-type-v = f16\n";
                ini << "parallel = 2\n";
            }
#ifdef _WIN32
            const char * cfg_env = "APPDATA";
#else
            const char * cfg_env = "XDG_CONFIG_HOME";
#endif
            const char * old_cfg = getenv(cfg_env);
            const std::string saved_cfg = old_cfg ? old_cfg : "";
            common_set_env(cfg_env, cfg_root.string());
            common_params p_ini;
            std::vector<std::string> a_ini = {"binary_name", "-m", q4_256};
            assert(common_params_parse(a_ini.size(), list_str_to_char(a_ini).data(), p_ini, LLAMA_EXAMPLE_SERVER));
            common_set_env(cfg_env, saved_cfg);
            assert(p_ini.kv_cache_type_explicit);
            assert(p_ini.sj_kvarn_bits_k == 0 && p_ini.sj_kvarn_bits_v == 0);
            assert(p_ini.cache_type_k == GGML_TYPE_F16 && p_ini.cache_type_v == GGML_TYPE_F16);
            assert(p_ini.n_parallel_explicit && p_ini.n_parallel == 2);
        }

        // Generalized QSA CLOCK capability discovery across architectures (deepseek4, deepseek41, custom QSA metadata)
        {
            auto write_qsa = [&](const char * fname, const char * arch, uint32_t dk, const std::vector<uint32_t> * ratios, uint32_t top_k) {
                const std::string p = (tmp_dir / fname).string();
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", arch);
                gguf_set_val_u32(g, (std::string(arch) + ".attention.key_length").c_str(), dk);
                gguf_set_val_u32(g, (std::string(arch) + ".attention.value_length").c_str(), dk);
                if (ratios != nullptr) {
                    gguf_set_arr_data(g, (std::string(arch) + ".attention.compress_ratios").c_str(), GGUF_TYPE_UINT32, ratios->data(), ratios->size());
                }
                if (top_k > 0) {
                    gguf_set_val_u32(g, (std::string(arch) + ".attention.indexer_top_k").c_str(), top_k);
                }
                gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
                gguf_free(g);
                return p;
            };
            const std::vector<uint32_t> ratios_qsa   = {0, 0, 4, 4};
            const std::vector<uint32_t> ratios_mixed = {0, 2, 4, 4};
            const std::vector<uint32_t> ratios_none  = {0, 0, 0, 0};
            const std::string ds4_256     = write_qsa("ds4_256.gguf", "deepseek4", 256, &ratios_qsa, 2048);
            const std::string ds41_256    = write_qsa("ds41_256.gguf", "deepseek41", 256, nullptr, 0);
            const std::string custom_qsa  = write_qsa("custom_qsa.gguf", "futureqsa", 256, &ratios_qsa, 4096);
            const std::string mixed_qsa   = write_qsa("mixed_qsa.gguf", "futureqsa", 256, &ratios_mixed, 2048);
            const std::string q4_no_qsa   = write_qsa("q4_noqsa.gguf", "qwen4exp", 256, &ratios_none, 0);
            const std::string ds4_512     = write_qsa("ds4_512.gguf", "deepseek4", 512, &ratios_qsa, 2048);

            assert(common_gguf_qsa_clock_capable(common_get_gguf_info(ds4_256)));
            assert(common_gguf_qsa_clock_capable(common_get_gguf_info(ds41_256)));
            assert(common_gguf_qsa_clock_capable(common_get_gguf_info(custom_qsa)));
            assert(!common_gguf_qsa_clock_capable(common_get_gguf_info(mixed_qsa)));
            assert(!common_gguf_qsa_clock_capable(common_get_gguf_info(q4_no_qsa)));
            assert(!common_gguf_qsa_clock_capable(common_get_gguf_info(ds4_512)));
            assert(common_get_gguf_info(custom_qsa).indexer_top_k == 4096);

            // Multi-user (-np 4) CLOCK paged KV stays active on generalized QSA arches with SJ-KVaRN 4/4
            common_params p_ds4_mu;
            std::vector<std::string> a_ds4_mu = {"binary_name", "-m", ds4_256, "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "-np", "4", "-c", "524288"};
            assert(common_params_parse(a_ds4_mu.size(), list_str_to_char(a_ds4_mu).data(), p_ds4_mu, LLAMA_EXAMPLE_SERVER));
            assert(common_context_params_to_llama(p_ds4_mu).kv_gpu_tokens == expected_kv_gpu);

            // Custom QSA arch with indexer_top_k=4096 automatically raises minimum CLOCK cells above 32768
            // (with default tail_max=4864: 128 + 4864 + 257*128 = 37888 -> padded 40960; legacy tail_max=8192 -> 45056)
            common_params p_custom_mu;
            std::vector<std::string> a_custom_mu = {"binary_name", "-m", custom_qsa, "-ctk", "sjkvarn4", "-ctv", "sjkvarn4", "-np", "2", "-c", "524288"};
            assert(common_params_parse(a_custom_mu.size(), list_str_to_char(a_custom_mu).data(), p_custom_mu, LLAMA_EXAMPLE_SERVER));
            const uint32_t expected_custom_tok = expected_kv_gpu > 0
                ? common_qsa_clock_min_cells(p_custom_mu.sj_kvarn_sink, p_custom_mu.sj_kvarn_tail, p_custom_mu.sj_kvarn_tail_max, 4096)
                : 0u;
            assert(expected_custom_tok == (expected_kv_gpu > 0 ? 40960u : 0u));
            assert(common_context_params_to_llama(p_custom_mu).kv_gpu_tokens == expected_custom_tok);

            common_params p_custom_mu_legacy;
            std::vector<std::string> a_custom_mu_legacy = {"binary_name", "-m", custom_qsa, "-ctk", "sjkvarn4", "-ctv", "sjkvarn4",
                "--sjkvarn-tail-max", "8192", "-np", "2", "-c", "524288"};
            assert(common_params_parse(a_custom_mu_legacy.size(), list_str_to_char(a_custom_mu_legacy).data(), p_custom_mu_legacy, LLAMA_EXAMPLE_SERVER));
            const uint32_t expected_custom_legacy = expected_kv_gpu > 0
                ? common_qsa_clock_min_cells(p_custom_mu_legacy.sj_kvarn_sink, p_custom_mu_legacy.sj_kvarn_tail, p_custom_mu_legacy.sj_kvarn_tail_max, 4096)
                : 0u;
            assert(expected_custom_legacy == (expected_kv_gpu > 0 ? 45056u : 0u));
            assert(common_context_params_to_llama(p_custom_mu_legacy).kv_gpu_tokens == expected_custom_legacy);

            // Non-QSA qwen4exp (compress_ratios all 0) disables CLOCK paging cleanly
            common_params p_no_qsa;
            std::vector<std::string> a_no_qsa = {"binary_name", "-m", q4_no_qsa, "-np", "2", "-c", "524288"};
            assert(common_params_parse(a_no_qsa.size(), list_str_to_char(a_no_qsa).data(), p_no_qsa, LLAMA_EXAMPLE_SERVER));
            assert(common_context_params_to_llama(p_no_qsa).kv_gpu_tokens == 0);
        }

        std::filesystem::remove_all(tmp_dir);
    }

    {
        printf("test-arg-parser: test muse-glimmer SJ-KVaRN 4/4 default & global-only companion settings\n\n");
        const std::vector<std::pair<std::string, std::string>> sj44_env = {
            {"LLAMA_SJKV_GLIM_GLOBAL_ONLY", "1"}, {"LLAMA_SJKV_GLIM_HALF", "1"}, {"LLAMA_SJKV_PAIR_SPLIT", "0"},
            {"GGML_SJKVARN_DIRECT_GQA_SPLIT", "1"}, {"GGML_SJKVARN_GQA16H", "1"}, {"GGML_CUDA_INK_SJ_D128_GQA", "1"},
        };
        // every variable the parser reads here or common_arch_defaults_apply() can set for this arch
        std::vector<std::string> env_keys = {
            "LLAMA_INK_KV44", "LLAMA_DEFAULTS", "LLAMA_ARCH_DEFAULTS", "LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V", "LLAMA_ARG_FLASH_ATTN", "LLAMA_ARG_KV_STREAM_ARENA_MIB",
            "LLAMA_LEAN_PROMPT", "LLAMA_NANO_GPU_MASK", "GGML_CUDA_GPU_MASK",
            "LLAMA_G15_FUSE", "GGML_CUDA_MMQ_ACT_SHARE", "LLAMA_KQ_POSMASK", "LLAMA_G15_VERIFY_MMA", "LLAMA_G15_DRAFT_MMA", "LLAMA_SPEC_MU_PLAN",
            "GGML_CUDA_S4G64_VLDG", "GGML_CUDA_AI_FUSE_GLU", "GGML_CUDA_AI8H_SK_WIDE", "GGML_CUDA_AI8H_SK_MINU", "GGML_CUDA_AI8H_KV_FUSE",
            "LLAMA_G15_Q4U_S4", "LLAMA_G15_Q4U_S4_COMPACT", "LLAMA_G15_Q4U_S4_PF_STOCK", "LLAMA_G15_Q4U_S4_PF_STOCK_MIN", "LLAMA_G15_Q4U_S4_SKIP_HEAD",
            "LLAMA_DSPARK_DEV_INJECT_SCALED_HEADROOM",
        };
        for (const auto & kv : sj44_env) {
            env_keys.push_back(kv.first);
        }
        std::map<std::string, std::string> saved_env;
        for (const auto & key : env_keys) {
            if (const char * value = std::getenv(key.c_str())) {
                saved_env[key] = value;
            }
        }
        auto clear_env = [&]() {
            for (const auto & key : env_keys) {
                unsetenv(key.c_str());
            }
            common_arch_defaults_rearm();
        };

        const auto tmp_dir = std::filesystem::temp_directory_path() / "llama_test_glimmer_kv44";
        std::filesystem::create_directories(tmp_dir);
        auto write_glimmer = [&](const char * fname, uint32_t dk, uint32_t dv, uint32_t n_head_kv) {
            const std::string p = (tmp_dir / fname).string();
            struct gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "muse-glimmer");
            gguf_set_val_u32(g, "muse-glimmer.attention.key_length", dk);
            gguf_set_val_u32(g, "muse-glimmer.attention.value_length", dv);
            if (n_head_kv > 0) {
                gguf_set_val_u32(g, "muse-glimmer.attention.head_count_kv", n_head_kv);
            }
            assert(gguf_write_to_file(g, p.c_str(), /*only_meta=*/true));
            gguf_free(g);
            return p;
        };

        // parse with only `env` set, apply the arch row, then compare the KV cache and the companion variables
        auto check = [&](const std::string & model, const std::vector<std::pair<std::string, std::string>> & env,
                const std::vector<std::string> & extra, bool want_sj44, bool want_companions) {
            clear_env();
            for (const auto & kv : env) {
                setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
            std::vector<std::string> args = {"binary_name", "-m", model};
            args.insert(args.end(), extra.begin(), extra.end());
            common_params p;
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_COMMON));
            const int32_t want_bits = want_sj44 ? 4 : 0;
            assert(p.sj_kvarn_bits_k == want_bits && p.sj_kvarn_bits_v == want_bits);
            if (want_sj44) {
                assert(p.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED);
            } else {
                assert(p.cache_type_k == GGML_TYPE_F16 && p.cache_type_v == GGML_TYPE_F16);
            }
            common_arch_defaults_apply(p);
            for (const auto & kv : sj44_env) {
                assert(common_get_env(kv.first.c_str()) == (want_companions ? kv.second : ""));
            }
        };

        const std::string glim      = write_glimmer("glim.gguf",      128, 128, 4);
        const std::string glim_odd  = write_glimmer("glim_odd.gguf",  128, 128, 3);
        const std::string glim_nokv = write_glimmer("glim_nokv.gguf", 128, 128, 0);
        const std::string glim_k256 = write_glimmer("glim_k256.gguf", 256, 256, 4);
        const std::string glim_kv   = write_glimmer("glim_kv.gguf",   128, 64,  4);

        // the default needs a CUDA GPU, LLAMA_INK_KV44=1 does not
        bool cuda = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            cuda = cuda || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_dev_get(i)))) == "CUDA";
        }

        // default: 4/4 with all six companions
        check(glim, {}, {}, cuda, cuda);

        // opt-outs back to F16 leave every companion unset
        check(glim, {}, {"-ctk", "f16", "-ctv", "f16"}, false, false);
        check(glim, {}, {"-ctk", "f16"}, false, false);
        check(glim, {}, {"-fa", "off"}, false, false);
        check(glim, {}, {"--kv-stream-arena-mib", "256"}, false, false);
        check(glim, {{"LLAMA_INK_KV44", "0"}}, {}, false, false);
        check(glim, {{"LLAMA_DEFAULTS", "legacy"}}, {}, false, false);
        check(glim, {{"LLAMA_DEFAULTS", "legacy"}, {"LLAMA_INK_KV44", "0"}}, {}, false, false);

        // LLAMA_INK_KV44=1 overrides legacy, not an explicit -ctk/-ctv; the arch row stays off under legacy
        check(glim, {{"LLAMA_INK_KV44", "1"}}, {}, true, true);
        check(glim, {{"LLAMA_DEFAULTS", "legacy"}, {"LLAMA_INK_KV44", "1"}}, {}, true, false);
        check(glim, {{"LLAMA_INK_KV44", "1"}}, {"-ctk", "f16", "-ctv", "f16"}, false, false);
        check(glim, {{"LLAMA_ARCH_DEFAULTS", "0"}}, {}, cuda, false);

        // shapes the cache cannot hold stay F16, also with LLAMA_INK_KV44=1
        for (const auto & model : {glim_odd, glim_kv}) {
            check(model, {}, {}, false, false);
            check(model, {{"LLAMA_INK_KV44", "1"}}, {}, false, false);
        }
        // 256-wide heads need no pairs; without a KV head count the model has as many as heads
        for (const auto & model : {glim_nokv, glim_k256}) {
            check(model, {}, {}, cuda, cuda);
            check(model, {{"LLAMA_INK_KV44", "1"}}, {}, true, true);
        }

        // a companion the user set is kept
        {
            clear_env();
            setenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY", "0", 1);
            common_params p;
            std::vector<std::string> args = {"binary_name", "-m", glim};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_COMMON));
            common_arch_defaults_apply(p);
            assert(common_get_env("LLAMA_SJKV_GLIM_GLOBAL_ONLY") == "0");
            assert(common_get_env("GGML_SJKVARN_GQA16H") == (cuda ? "1" : ""));
        }

        clear_env();
        for (const auto & kv : saved_env) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
        std::filesystem::remove_all(tmp_dir);
    }

    // --spec-hybrid-ngram / --no-spec-hybrid-ngram / LLAMA_ARG_SPEC_HYBRID_NGRAM / LLAMA_SPEC_HYBRID_NGRAM
    {
        printf("test-arg-parser: test --spec-hybrid-ngram\n");
        unsetenv("LLAMA_ARG_SPEC_HYBRID_NGRAM");
        unsetenv("LLAMA_ARG_NO_SPEC_HYBRID_NGRAM");
        unsetenv("LLAMA_SPEC_HYBRID_NGRAM");
        {
            common_params p;
            std::vector<std::string> args = {"binary_name"};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            assert(p.speculative.hybrid_ngram == -1);
            assert(!(p.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_HYBRID_NGRAM));
        }
        {
            common_params p;
            std::vector<std::string> args = {"binary_name", "--spec-hybrid-ngram"};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            assert(p.speculative.hybrid_ngram == 1);
            assert(p.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_HYBRID_NGRAM);
        }
        {
            common_params p;
            std::vector<std::string> args = {"binary_name", "--no-spec-hybrid-ngram"};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            assert(p.speculative.hybrid_ngram == 0);
            assert(p.speculative.user_set & COMMON_PARAMS_SPECULATIVE_USER_HYBRID_NGRAM);
        }
        {
            common_set_env("LLAMA_ARG_SPEC_HYBRID_NGRAM", "1");
            common_params p;
            std::vector<std::string> args = {"binary_name"};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            assert(p.speculative.hybrid_ngram == 1);
            common_params p_off;
            std::vector<std::string> args_off = {"binary_name", "--no-spec-hybrid-ngram"};
            assert(common_params_parse(args_off.size(), list_str_to_char(args_off).data(), p_off, LLAMA_EXAMPLE_SERVER));
            assert(p_off.speculative.hybrid_ngram == 0);
            unsetenv("LLAMA_ARG_SPEC_HYBRID_NGRAM");
        }
        {
            common_set_env("LLAMA_SPEC_HYBRID_NGRAM", "0");
            common_params p;
            std::vector<std::string> args = {"binary_name"};
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), p, LLAMA_EXAMPLE_SERVER));
            assert(p.speculative.hybrid_ngram == -1); // resolved by speculative init via LLAMA_SPEC_HYBRID_NGRAM
            p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
            assert(common_speculative_hybrid_ngram_max(&p.speculative) == 0);
            common_params p_on;
            std::vector<std::string> args_on = {"binary_name", "--spec-hybrid-ngram"};
            assert(common_params_parse(args_on.size(), list_str_to_char(args_on).data(), p_on, LLAMA_EXAMPLE_SERVER));
            p_on.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
            assert(common_speculative_hybrid_ngram_max(&p_on.speculative) > 0);
            unsetenv("LLAMA_SPEC_HYBRID_NGRAM");
            // Default ON when unset
            assert(common_speculative_hybrid_ngram_max(&p.speculative) > 0);
        }
        {
            common_params p_def, p_auto, p_on, p_off, p_bad;
            std::vector<std::string> a_def  = {"binary_name"};
            std::vector<std::string> a_auto = {"binary_name", "--kv-tier", "auto"};
            std::vector<std::string> a_on   = {"binary_name", "--kv-tier", "on"};
            std::vector<std::string> a_off  = {"binary_name", "--kv-tier", "off"};
            std::vector<std::string> a_bad  = {"binary_name", "--kv-tier", "invalid"};
            assert(common_params_parse(a_def.size(),  list_str_to_char(a_def).data(),  p_def,  LLAMA_EXAMPLE_SERVER));
            assert(p_def.kv_tier_mode == -1);
            assert(common_params_parse(a_auto.size(), list_str_to_char(a_auto).data(), p_auto, LLAMA_EXAMPLE_SERVER));
            assert(p_auto.kv_tier_mode == 0);
            assert(common_params_parse(a_on.size(),   list_str_to_char(a_on).data(),   p_on,   LLAMA_EXAMPLE_SERVER));
            assert(p_on.kv_tier_mode == 1);
            assert(common_params_parse(a_off.size(),  list_str_to_char(a_off).data(),  p_off,  LLAMA_EXAMPLE_SERVER));
            assert(p_off.kv_tier_mode == 2);
            assert(!common_params_parse(a_bad.size(), list_str_to_char(a_bad).data(),  p_bad,  LLAMA_EXAMPLE_SERVER));
        }
    }

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

#ifdef __linux__
    test_preset_config_conflict();
    test_glimmer_drafter_parity();
    test_preset_auto_config();
    test_qwen36_drafter_default();
    test_small_dense_preset();
    test_small_card_ub();
    test_small_moe_preset();
#endif

    printf("test-arg-parser: all tests OK\n\n");
}



int main(void) {
    try {
        test_sjkvarn_unfit();
    test_fit_users_decision();
        test_sjkvarn_lost_by();
        test_glim_presets();
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
