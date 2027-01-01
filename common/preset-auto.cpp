#include "preset-auto.h"

#include "arch-defaults.h"
#include "common.h"
#include "fit.h"
#include "preset.h"
#include "log.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <filesystem>
#include <stdexcept>
#include <memory>
#ifndef _WIN32
#include <unistd.h>
extern char ** environ; // not in a macOS header
#endif

static void count_cards(common_card_preset_auto_input & in, const std::string & devices, bool cuda_only);

static std::vector<size_t> & test_gpu_mib() {
    static std::vector<size_t> mib;
    return mib;
}

void common_card_preset_test_gpus(const std::vector<size_t> & mib) {
    test_gpu_mib() = mib;
}

const std::vector<size_t> & common_card_preset_test_gpus_get() {
    return test_gpu_mib();
}

bool common_card_preset_config_harmless(const std::string & name) {
    static const char * const names[] = {"--host", "--port", "--temp", "--top-k", "--top-p", "--min-p", "--verbose",
        "--verbosity", "--threads",
        "--parallel"}; // handled as -np
    return name.compare(0, 6, "--log-") == 0 || std::find(std::begin(names), std::end(names), name) != std::end(names);
}

std::string common_card_preset_config_conflict(const common_card_preset & card, bool headless,
        const std::map<std::string, std::string> & config) {
    auto canon = [](const std::string & name, std::string v) { // one spelling for one effective value
        if (v == "on" || v == "true" || v == "enabled") {
            v = "1";
        } else if (v == "off" || v == "false" || v == "disabled") {
            v = "0";
        }
        if (name == "--gpu-layers" && (v == "all" || std::atoi(v.c_str()) >= 99)) {
            v = "99"; // every layer
        }
        return v;
    };
    std::map<std::string, std::string> wanted = { // placement and memory options at their defaults
        {"--kv-offload", "1"}, {"--n-cpu-moe", "0"}, {"--cpu-moe", "0"}, {"--fit", "on"}, {"--moe-cache", "auto"},
        {"--slot-ctx", ""}, {"--kv-unified-per-slot", ""}, {"--kv-unified", ""}, {"--override-tensor", ""},
        {"--fit-ctx", ""}, {"--spec-draft-model", ""}, {"--moe-cache-mib", ""}, {"--moe-cache-dev-mib", ""},
        {"--moe-cache-slots", ""}, {"--moe-cache-draft-mib", ""}, {"--sjkvarn-bits-k", ""}, {"--sjkvarn-bits-v", ""},
        {"--sjkvarn-body-type", ""}, {"--sjkvarn-staging-type", ""}, {"--sjkvarn-sink-type", ""}, {"--sjkvarn-sink", ""},
        {"--sjkvarn-tail", ""}, {"--sjkvarn-tail-max", ""},
    };
    for (const auto & kv : card.options) { // the preset's own values; a flag without one is on
        wanted[kv.first] = kv.second.empty() ? "1" : kv.second;
    }
    wanted["--fit-target"] = std::to_string(headless ? card.fit_margin_headless_mib : card.fit_margin_mib);
    for (const auto & kv : wanted) {
        auto found = config.find(kv.first);
        if (found != config.end() && !common_card_preset_config_harmless(kv.first) && canon(kv.first, found->second) != canon(kv.first, kv.second)) {
            return kv.first;
        }
    }
    return {};
}

std::string common_card_preset_auto_pick(const std::string & family, size_t gpu_total_mib) {
    // class floors in MiB: 24 GB as the arch table's 24 GB class (23,552); the others 768 MiB under the nominal size,
    // covering CUDA driver/context reserves (325-379+ MiB observed on real 8/10/12 GB cards) with zero class overlap
    // Muse Glimmer has presets for the 10 and 24 GB classes only; a card of another class gets no preset (empty), not the
    // next smaller one
    if (family == "glim") {
        if (gpu_total_mib >= 23552) {
            return "24glim";
        }
        return gpu_total_mib >= 9472 && gpu_total_mib < 11520 ? "10glim" : "";
    }
    static const struct { int gb; size_t floor_mib; } classes[] = {
        {24, 23552}, {16, 15616}, {12, 11520}, {10, 9472}, {8, 7424},
    };
    if (family.empty()) {
        return {};
    }
    for (const auto & c : classes) {
        if (gpu_total_mib < c.floor_mib) {
            continue;
        }
        const std::string name = std::to_string(c.gb) + family;
        try {
            if (common_card_preset_get(name).pending.empty()) {
                return name;
            }
        } catch (const std::invalid_argument &) {
            // this family has no preset of that size (for example 16ink): the next smaller class fits the card too
        }
    }
    return {};
}

std::string common_card_preset_auto_resolve(const common_card_preset_auto_input & in, std::string & why) {
    const std::string hint = "; name the card preset yourself (e.g. --preset 24dense) or run without --preset";
    if (!in.table_on) {
        throw std::invalid_argument("--preset auto reads the arch table, which LLAMA_ARCH_DEFAULTS=0 turns off" + hint);
    }
    // the table lists one preset per family and card class ("24ink", "12dense"): the family is the name without the size
    std::string family = common_arch_best_preset(in.arch, true);
    if (family.empty()) {
        family = common_arch_best_preset(in.arch, false);
    }
    family.erase(0, std::min(family.find_first_not_of("0123456789"), family.size()));
    if (family.empty()) {
        throw std::invalid_argument("--preset auto: no card preset for architecture '" + in.arch + "' (" + in.model_path + ")" + hint);
    }
    // the architecture name alone is not the model: other models load under the same name. The file must have the
    // shape of the model the presets were measured on.
    int32_t want_layer = 0, want_embd = 0;
    std::string row_name;
    if (!common_arch_shape(in.arch, want_layer, want_embd, row_name)) {
        throw std::invalid_argument("--preset auto: the arch table has no model shape for architecture '" + in.arch + "'" + hint);
    }
    if (in.n_layer != want_layer || in.n_embd != want_embd) {
        throw std::invalid_argument("--preset auto: " + in.model_path + " is not " + row_name + " (" + std::to_string(in.n_layer) +
                " layers, embedding " + std::to_string(in.n_embd) + "; the *" + family + " presets were made for " +
                std::to_string(want_layer) + " layers, embedding " + std::to_string(want_embd) + ")" + hint);
    }
    if (in.gpu_mib.empty()) {
        throw std::invalid_argument("--preset auto: no GPU found; the card presets need one");
    }
    const size_t lo = *std::min_element(in.gpu_mib.begin(), in.gpu_mib.end());
    const size_t hi = *std::max_element(in.gpu_mib.begin(), in.gpu_mib.end());
    if (!in.device_given && hi - lo > 1024) {
        throw std::invalid_argument("--preset auto: the visible GPUs differ in size (" + std::to_string(lo) + " and " + std::to_string(hi) +
                " MiB); name the card(s) to use with --device (see --list-devices), or name the card preset");
    }
    // the presets below 24 GB move parts of the model to RAM or cut the context for one small card, which several
    // cards may not need; from 24 GB up the choice stays as before (two 24 GB cards: the 24 GB preset)
    if (in.gpu_mib.size() > 1 && !in.one_card && lo < 23552) {
        why = std::to_string(in.gpu_mib.size()) + " GPUs and the " + row_name +
              " presets below 24 GB are made for one card (--device NAME picks one)";
        return {};
    }
    const std::string name = common_card_preset_auto_pick(family, lo);
    if (name.empty() && family == "glim") {
        why = "no " + row_name + " preset for a card of " + std::to_string(lo) + " MiB (presets: 10 and 24 GB)";
        return {};
    }
    if (name.empty()) {
        throw std::invalid_argument("--preset auto: the smallest GPU in use has " + std::to_string(lo) +
                                    " MiB, below the 8 GB class; no card preset fits");
    }
    why = row_name + " (architecture " + in.arch + "), " + std::to_string(in.gpu_mib.size()) + " GPU(s)" +
          (in.device_given ? " from --device" : "") + ", smallest " + std::to_string(lo) + " MiB";
    return name;
}

static bool small_moe_arch(const std::string & arch) {
    return common_arch_small_card_auto(arch);
}

// bytes of the embedding table that the preset leaves in host memory. A file without its own output matrix also
// builds the output from the table, on the card: then nothing is left out
static uint64_t small_host_embd_bytes(const std::string & model_path, const common_card_preset & card) {
    bool host = false;
    for (const auto & kv : card.options) {
        host = host || (kv.first == "--override-tensor" && kv.second.find("token_embd.weight=CPU") != std::string::npos);
    }
    if (!host) {
        return 0;
    }
    gguf_context_ptr g(llama_model_load_metadata(model_path.c_str()));
    if (!g || gguf_find_tensor(g.get(), "output.weight") < 0) {
        return 0;
    }
    const int64_t id = gguf_find_tensor(g.get(), "token_embd.weight");
    return id < 0 ? 0 : (uint64_t) gguf_get_tensor_size(g.get(), id);
}

// A dense file made for a card preset is known by the preset's sparse-attention map beside it. It also needs its MTP
// block (the preset drafts with it) and a size the card can hold. Every value comes from the preset's own entry
static bool small_dense_file(const common_card_preset_auto_input & in, const std::string & name) {
    if (!string_ends_with(name, "dense") || common_get_gguf_info(in.model_path).n_layer_nextn == 0) {
        return false;
    }
    std::error_code ec;
    const auto model = std::filesystem::u8path(in.model_path);
    const auto bytes = std::filesystem::file_size(model, ec);
    const common_card_preset card = common_card_preset_get(name);
    const uint64_t host = ec ? 0 : small_host_embd_bytes(in.model_path, card);
    if (ec || host > bytes || (bytes - host) / (1024 * 1024) > in.gpu_mib[0]) {
        return false;
    }
    // a preset refuses to start without a file it names beside the model: every one of them must be there
    bool        has_map = false;
    std::string missing;
    for (const auto & kv : card.env) {
        if (kv.second.compare(0, 7, "@model/") != 0) {
            continue;
        }
        if (!std::filesystem::is_regular_file(model.parent_path() / kv.second.substr(7), ec)) {
            missing = kv.second.substr(7);
        } else if (kv.first == "LLAMA_LSA_MAP") {
            has_map = true;
        }
    }
    if (has_map && !missing.empty()) {
        LOG_WRN("the %s preset is not used: %s is not beside the model\n", name.c_str(), missing.c_str());
    }
    return has_map && missing.empty();
}

std::string common_card_preset_small_moe(const common_card_preset_auto_input & in, std::string & why) {
    // one card below the 16 GB class (there is no 16ink to take for a 16 GB card)
    if (in.gpu_mib.size() != 1 || in.gpu_mib[0] >= 15616) {
        return {};
    }
    try {
        const std::string name = common_card_preset_auto_resolve(in, why);
        return small_moe_arch(in.arch) || small_dense_file(in, name) ? name : std::string();
    } catch (const std::exception &) {
        return {};
    }
}

bool common_small_moe_harmless(const std::string & arg) {
    static const char * const harmless[] = {
        "--model", "--hf-repo", "--hf-file", "--hf-token", "--offline", "--host", "--port", "--api-key", "--api-key-file", "--alias", "--api-prefix", "--path", "--timeout",
        "--threads", "--threads-batch", "--threads-http", "--metrics", "--slots", "--webui", "--jinja",
        "--chat-template", "--chat-template-file", "--chat-template-kwargs", "--reasoning", "--reasoning-format",
        "--temp", "--temperature", "--top-k", "--top-p", "--min-p", "--seed", "--predict", "--n-predict",
        "--repeat-penalty", "--presence-penalty", "--frequency-penalty", "--prompt", "--file", "--color",
        "--verbose", "--verbosity", "--log-verbosity", "--log-file", "--log-colors", "--log-disable", "--log-prefix",
        "--log-timestamps", "--cache-disk", "--no-cache-disk", "--cache-disk-limit", "--cache-disk-path", "--perf", "--no-perf",
    };
    return std::find(std::begin(harmless), std::end(harmless), arg) != std::end(harmless);
}

static std::string & test_hf_file() {
    static std::string file;
    return file;
}

void common_card_preset_test_hf_file(const std::string & file) {
    test_hf_file() = file;
}

const std::string & common_card_preset_test_hf_file() {
    return test_hf_file();
}

bool common_small_moe_card() {
    common_card_preset_auto_input in;
    count_cards(in, "", true);
    return in.gpu_mib.size() == 1 && in.gpu_mib[0] < 15616;
}

std::vector<std::string> common_small_moe_environment() {
#if defined(_WIN32)
    char ** block = _environ;
#else
    char ** block = environ;
#endif
    std::vector<std::string> env;
    for (char ** e = block; e && *e; ++e) {
        env.emplace_back(*e);
    }
    return env;
}

std::string common_small_moe_env_blocker(const std::vector<std::string> & env, const std::vector<std::string> & option_envs) {
    for (const auto & entry : env) {
        const std::string name = entry.substr(0, entry.find('='));
        if ((name.compare(0, 6, "LLAMA_") != 0 && name.compare(0, 5, "GGML_") != 0) ||
                name == "LLAMA_SMALL_CARD_MOE_PRESET" || name == "LLAMA_SMALL_CARD_MU_STREAM" || name == "LLAMA_CACHE" /* where -hf files are */ || name == "GGML_CUDA_VRAM_CAP_MIB" /* the card's size */ ||
                name.compare(0, 9, "LLAMA_LOG") == 0 ||
                std::find(option_envs.begin(), option_envs.end(), name) != option_envs.end()) {
            continue; // an option's own variable is judged as that option
        }
        return name;
    }
    return {};
}

void common_small_moe_load(common_params & params, const std::function<bool(const common_params &)> & fits,
        const std::function<bool(common_params &)> & load) {
    const std::shared_ptr<common_params> today = params.card_preset_today;
    const std::string name = params.card_preset;
    const std::vector<std::string> preset_env = params.card_preset_env_added;
    common_fit_env_snapshot fit_env; // what a fit and a load that then fails leave behind
    fit_env.save();
    common_card_preset_apply_env(params);
    for (const auto & kv : params.users_stream_env) {
        common_set_env(kv.first.c_str(), kv.second.c_str());
    }
    std::string why = "it does not fit with its memory margin";
    try {
        if (fits(params)) {
            if (load(params)) {
                return;
            }
            why = "the model or its context could not be created";
        }
    } catch (const std::exception & e) {
        why = e.what();
    }
    const std::string what = params.users_stream_ubatch > 0 ? "several-users prompt streaming" : "the " + name + " preset";
    LOG_WRN("%s is not used (%s): starting without it\n", what.c_str(), why.c_str());
    fit_env.restore();
    common_fit_set_elastic_keep_mib(common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB"));
    for (const auto & var : preset_env) {
        common_set_env(var, "");
    }
    params = *today;
    load(params);
}

// the cards of this run into in.gpu_mib (those `devices` names, else every one); a preset nobody named is for CUDA cards
static void count_cards(common_card_preset_auto_input & in, const std::string & devices, bool cuda_only) {
    ggml_backend_load_all();
    const char * cap_env = std::getenv("GGML_CUDA_VRAM_CAP_MIB");
    const size_t cap = cap_env && std::atoll(cap_env) > 0 ? (size_t) std::atoll(cap_env) : 0;
    auto add_dev = [&](ggml_backend_dev_t dev) {
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return;
        }
        // a preset nobody named is taken for CUDA cards only
        if (cuda_only && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            return;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        const size_t mib = total >> 20;
        in.gpu_mib.push_back(cap ? std::min(cap, mib) : mib);
    };
    in.device_given = !devices.empty();
    if (!test_gpu_mib().empty()) {
        in.gpu_mib = test_gpu_mib();
    } else if (in.device_given) {
        for (const auto & name : string_split<std::string>(devices, ',')) {
            if (name == "none") {
                continue; // no GPU: the resolver says so
            }
            auto * dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) {
                throw std::invalid_argument("--preset auto: unknown device '" + name + "' in --device (see --list-devices)");
            }
            add_dev(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            add_dev(ggml_backend_dev_get(i));
        }
    }
}

// `only_arch`: cards are counted only for these architectures (null = for every one)
static common_card_preset_auto_input common_card_preset_auto_read(const std::string & model_path, const std::string & devices,
        bool (*only_arch)(const std::string &) = nullptr) {
    std::error_code ec;
    if (model_path.empty() || !std::filesystem::is_regular_file(model_path, ec)) {
        throw std::invalid_argument("--preset auto needs a local model file (-m FILE) to read its architecture; "
                                    "with a download (-hf) name the card preset yourself, e.g. --preset 24dense");
    }
    common_card_preset_auto_input in;
    in.model_path = model_path;
    in.table_on   = common_arch_defaults_enabled();
    {
        gguf_context_ptr g(llama_model_load_metadata(model_path.c_str()));
        auto u32 = [&](const std::string & key) -> int32_t {
            const int64_t id = g ? gguf_find_key(g.get(), key.c_str()) : -1;
            return id >= 0 && gguf_get_kv_type(g.get(), id) == GGUF_TYPE_UINT32 ? (int32_t) gguf_get_val_u32(g.get(), id) : 0;
        };
        const int64_t arch_id = g ? gguf_find_key(g.get(), "general.architecture") : -1;
        if (arch_id >= 0 && gguf_get_kv_type(g.get(), arch_id) == GGUF_TYPE_STRING) {
            in.arch = gguf_get_val_str(g.get(), arch_id);
        }
        // as the model loader: the MTP layers at the end of the stack are not model layers
        in.n_layer = u32(in.arch + ".block_count") - u32(in.arch + ".nextn_predict_layers");
        in.n_embd  = u32(in.arch + ".embedding_length");
    }
    if (only_arch && !only_arch(in.arch)) {
        return in; // no device is touched for a model the caller has nothing for
    }
    count_cards(in, devices, only_arch != nullptr);
    return in;
}

std::string common_card_preset_auto(const std::string & model_path, const std::string & devices, std::string & why, bool one_card) {
    common_card_preset_auto_input in = common_card_preset_auto_read(model_path, devices);
    in.one_card = one_card;
    return common_card_preset_auto_resolve(in, why);
}

// the architectures the small-card rule may have a preset for
static bool small_rule_arch(const std::string & arch) {
    std::string name = common_arch_best_preset(arch, true);
    if (name.empty()) {
        name = common_arch_best_preset(arch, false);
    }
    return small_moe_arch(arch) || string_ends_with(name, "dense");
}

std::string common_card_preset_small_moe(const std::string & model_path, std::string & why) {
    try {
        return common_card_preset_small_moe(common_card_preset_auto_read(model_path, "", small_rule_arch), why);
    } catch (const std::exception &) {
        return {};
    }
}
