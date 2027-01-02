#include "arg.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "decensor.h"
#include "speculative-copy.h"
#include "download.h"
#include "http.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"
#include "ggml-defaults.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "log.h"
#include "loop-passes.h"
#include "sampling.h"
#include "speculative.h"
#include "spec-defaults.h"
#include "spec-xtree.h"
#include "preset.h"
#include "preset-auto.h"
#include "arch-defaults.h"
#include "../src/llama-ext.h" // llama_parse_moe_keep_map

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <numeric>
#include <regex>
#include <set>
#include <string>
#include <system_error>
#include <thread> // for hardware_concurrency
#include <vector>

#define LLAMA_MAX_URL_LENGTH 2084 // Maximum URL Length in Chrome: 2083

using json = common_json;
using namespace common_arg_utils;

static std::initializer_list<enum llama_example> mmproj_examples = {
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CLI,
    LLAMA_EXAMPLE_TTS,
};

static std::string read_file(const std::string & fname) {
    std::ifstream file(fname);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}

static const std::vector<common_arg> & get_common_arg_defs() {
    static const std::vector<common_arg> options = [] {
        common_params params;
        auto ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER, nullptr);
        return ctx.options;
    }();
    return options;
}

common_arg & common_arg::set_examples(std::initializer_list<enum llama_example> examples) {
    this->examples = examples;
    return *this;
}

common_arg & common_arg::set_excludes(std::initializer_list<enum llama_example> excludes) {
    this->excludes = excludes;
    return *this;
}

common_arg & common_arg::set_env(const char * env) {
    if (!help.empty()) {
        help = help + "\n(env: " + env + ")";
    }
    this->env = env;
    return *this;
}

common_arg & common_arg::set_sampling() {
    is_sampling = true;
    return *this;
}

common_arg & common_arg::set_spec() {
    is_spec = true;
    return *this;
}

common_arg & common_arg::set_preset_only() {
    is_preset_only = true;
    return *this;
}

bool common_arg::in_example(enum llama_example ex) {
    return examples.find(ex) != examples.end();
}

bool common_arg::is_exclude(enum llama_example ex) {
    return excludes.find(ex) != excludes.end();
}

bool common_arg::get_value_from_env(std::string & output) const {
    if (env == nullptr) return false;
    if (!args_neg.empty()) {
        // for compatibility, we need to check LLAMA_ARG_NO_ env as well (only when the derived name differs)
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        if (neg_env != env) {
            char * neg_value = std::getenv(neg_env.c_str());
            if (neg_value) {
                output = "0"; // falsey
                return true;
            }
        }
    }
    char * value = std::getenv(env);
    if (value) {
        output = value;
        return true;
    }
    return false;
}

bool common_arg::has_value_from_env() const {
    if (env != nullptr && !args_neg.empty()) {
        // for compatibility, we need to check LLAMA_ARG_NO_ env as well (only when the derived name differs)
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        if (neg_env != env && std::getenv(neg_env.c_str())) {
            return true;
        }
    }
    return env != nullptr && std::getenv(env);
}

static std::vector<std::string> break_str_into_lines(std::string input, size_t max_char_per_line) {
    std::vector<std::string> result;
    std::istringstream iss(input);
    std::string line;
    auto add_line = [&](const std::string& l) {
        if (l.length() <= max_char_per_line) {
            result.push_back(l);
        } else {
            std::istringstream line_stream(l);
            std::string word, current_line;
            while (line_stream >> word) {
                if (current_line.length() + !current_line.empty() + word.length() > max_char_per_line) {
                    if (!current_line.empty()) result.push_back(current_line);
                    current_line = word;
                } else {
                    current_line += (!current_line.empty() ? " " : "") + word;
                }
            }
            if (!current_line.empty()) result.push_back(current_line);
        }
    };
    while (std::getline(iss, line)) {
        add_line(line);
    }
    return result;
}

std::string common_arg::to_string() const {
    // params for printing to console
    const static int n_leading_spaces = 40;
    const static int n_char_per_line_help = 70; // TODO: detect this based on current console
    std::string leading_spaces(n_leading_spaces, ' ');

    std::ostringstream ss;
    auto all_args = get_args(); // also contains args_neg
    for (const auto & arg : all_args) {
        if (arg == all_args.front()) {
            if (all_args.size() == 1) {
                ss << arg;
            } else {
                // first arg is usually abbreviation, we need padding to make it more beautiful
                auto tmp = std::string(arg) + ", ";
                auto spaces = std::string(std::max(0, 7 - (int)tmp.size()), ' ');
                ss << tmp << spaces;
            }
        } else {
            ss << arg << (arg != all_args.back() ? ", " : "");
        }
    }
    if (value_hint) ss << " " << value_hint;
    if (value_hint_2) ss << " " << value_hint_2;
    if (ss.tellp() > n_leading_spaces - 3) {
        // current line is too long, add new line
        ss << "\n" << leading_spaces;
    } else {
        // padding between arg and help, same line
        ss << std::string(leading_spaces.size() - ss.tellp(), ' ');
    }
    const auto help_lines = break_str_into_lines(help, n_char_per_line_help);
    for (const auto & line : help_lines) {
        ss << (&line == &help_lines.front() ? "" : leading_spaces) << line << "\n";
    }
    return ss.str();
}

std::vector<std::string> common_arg::get_args() const {
    std::vector<std::string> result;
    for (const auto & arg : args) {
        result.push_back(std::string(arg));
    }
    for (const auto & arg : args_neg) {
        result.push_back(std::string(arg));
    }
    return result;
}

std::vector<std::string> common_arg::get_env() const {
    std::vector<std::string> result;
    if (env) {
        result.push_back(std::string(env));
    }
    if (!args_neg.empty() && env) {
        // for compatibility, we need to add LLAMA_ARG_NO_ variant (only when the derived name differs)
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        if (neg_env != env) {
            result.push_back(neg_env);
        }
    }
    return result;
}

//
// utils
//

// Helper function to parse tensor buffer override strings
static void parse_tensor_buffer_overrides(const std::string & value, std::vector<llama_model_tensor_buft_override> & overrides) {
    ggml_backend_load_all();

    std::map<std::string, ggml_backend_buffer_type_t> buft_list;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        auto * buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            buft_list[ggml_backend_buft_name(buft)] = buft;
        }
        // Also offer the device's pinned host buffer, so a tensor can deliberately be left in host
        // memory and read in place. Worth it only for a large tensor that is gathered from rather
        // than streamed; whether the backend will accept one as a kernel input is its own decision.
        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft) {
            buft_list[ggml_backend_buft_name(host_buft)] = host_buft;
        }
    }

    for (const auto & override : string_split<std::string>(value, ',')) {
        std::string::size_type pos = override.find('=');
        if (pos == std::string::npos) {
            throw std::invalid_argument("invalid value");
        }
        std::string tensor_name = override.substr(0, pos);
        std::string buffer_type = override.substr(pos + 1);

        if (buft_list.find(buffer_type) == buft_list.end()) {
            printf("Available buffer types:\n");
            for (const auto & it : buft_list) {
                printf("  %s\n", ggml_backend_buft_name(it.second));
            }
            throw std::invalid_argument("unknown buffer type");
        }
        // keep strings alive and avoid leaking memory by storing them in a static vector
        static std::list<std::string> buft_overrides;
        buft_overrides.push_back(tensor_name);
        overrides.push_back({buft_overrides.back().c_str(), buft_list.at(buffer_type)});
    }
}

static std::string clean_file_name(const std::string & fname) {
    std::string clean_fname = fname;
    string_replace_all(clean_fname, "\\", "_");
    string_replace_all(clean_fname, "/", "_");
    return clean_fname;
}

struct handle_model_result {
    bool found_mmproj = false;
    common_params_model mmproj;

    bool found_mtp = false;
    common_params_model mtp;

    bool found_preset = false;
    std::string preset_path;
};

const std::vector<ggml_type> kv_cache_types = {
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_TURBO2_0,
    GGML_TYPE_TURBO3_0,
    GGML_TYPE_TURBO4_0,
    GGML_TYPE_TQ5_0,
    GGML_TYPE_TQ6_0,
};

// Alternative spellings of the TurboQuant KV cache types, so that 2..6 bit all work
// as turboN and as tqN. The ggml type names (turbo2/3/4, tq5_0, tq6_0) stay the canonical
// ones printed in logs. tq2_0 is not an alias: it is ggml's ternary weight type.
static const struct {
    const char * name;
    ggml_type    type;
} kv_cache_type_aliases[] = {
    { "tq2",    GGML_TYPE_TURBO2_0 },
    { "tq3",    GGML_TYPE_TURBO3_0 },
    { "tq3_0",  GGML_TYPE_TURBO3_0 },
    { "tq4",    GGML_TYPE_TURBO4_0 },
    { "tq4_0",  GGML_TYPE_TURBO4_0 },
    { "turbo5", GGML_TYPE_TQ5_0    },
    { "tq5",    GGML_TYPE_TQ5_0    },
    { "turbo6", GGML_TYPE_TQ6_0    },
    { "tq6",    GGML_TYPE_TQ6_0    },
};

ggml_type common_kv_cache_type_from_name(const std::string & name) {
    std::string s = name;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    for (const auto & type : kv_cache_types) {
        if (ggml_type_name(type) == s) {
            return type;
        }
    }
    for (const auto & alias : kv_cache_type_aliases) {
        if (alias.name == s) {
            return alias.type;
        }
    }
    return GGML_TYPE_COUNT;
}

// "turbo5 (tq5_0)", "turbo3 (tq3_0)", "turbo2 (tq2)", or the plain ggml name for types without an alias
static std::string kv_cache_type_display_name(ggml_type type) {
    std::vector<std::string> names = { ggml_type_name(type) };
    for (const auto & alias : kv_cache_type_aliases) {
        if (alias.type == type) {
            names.push_back(alias.name);
        }
    }
    std::string turbo, tq; // prefer the tqN_0 spelling
    for (const auto & n : names) {
        if (n.rfind("turbo", 0) == 0) {
            turbo = n;
        } else if (n.rfind("tq", 0) == 0 && (tq.empty() || n.compare(n.size() - 2, 2, "_0") == 0)) {
            tq = n;
        }
    }
    return turbo.empty() || tq.empty() ? names[0] : turbo + " (" + tq + ")";
}

// "sjkvarnN" (N in 2..8) selects the SJ-KVaRN region-aware cache: the ring/sink use the staging type, the body is sealed at N bits
static bool sj_kvarn_bits_from_str(const std::string & s, uint32_t & bits) {
    if (s.size() != 8 || s.compare(0, 7, "sjkvarn") != 0 || s[7] < '2' || s[7] > '8') {
        return false;
    }
    bits = (uint32_t) (s[7] - '0');
    return true;
}

static std::string get_all_kv_cache_types() {
    std::ostringstream msg;
    for (const auto & type : kv_cache_types) {
        msg << kv_cache_type_display_name(type) << (&type == &kv_cache_types.back() ? "" : ", ");
    }
    return msg.str();
}

static ggml_type kv_cache_type_from_str(const std::string & s) {
    const ggml_type type = common_kv_cache_type_from_name(s);
    if (type != GGML_TYPE_COUNT) {
        return type;
    }
    std::string hint;
    if (s == "tq2_0" || s == "TQ2_0") {
        hint = " (tq2_0 is ggml's ternary weight type, not a KV cache type; the 2-bit cache is turbo2, also spelled tq2)";
    }
    throw std::runtime_error("Unsupported cache type: " + s + hint + "; allowed values: " + get_all_kv_cache_types());
}

static bool parse_bool_value(const std::string & value) {
    if (is_truthy(value)) {
        return true;
    } else if (is_falsey(value)) {
        return false;
    } else {
        throw std::invalid_argument("invalid boolean value");
    }
}

[[noreturn]] static void arg_removed(const std::string & msg) {
    throw std::invalid_argument("the argument has been removed. " + msg);
}

// fork: a card preset that cannot find its drafter runs at roughly 60% of its decode speed; say so loudly
static void common_card_drafter_missing_warning(const std::string & preset, const std::string & looked, const std::string & name) {
    LOG_WRN("\n");
    LOG_WRN("card preset %s: NO DRAFTER FOUND - speculative decoding is OFF, decode will be much slower\n", preset.c_str());
    LOG_WRN("  looked for: %s\n", looked.c_str());
    LOG_WRN("  fix: put %s beside the model (it is in the model's Hugging Face repo),\n", name.c_str());
    LOG_WRN("       or pass -md /path/to/%s\n", name.c_str());
    LOG_WRN("\n");
}

//
// common_models_handler
//

static std::string get_default_local_path(const std::string & url) {
    auto f = string_split<std::string>(url, '#').front();
    f = string_split<std::string>(f, '?').front();
    return fs_get_cache_file(string_split<std::string>(f, '/').back()).string();
}

static bool spec_types_is_default(const common_params & params) {
    return params.speculative.types == std::vector<enum common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE};
}

common_models_handler common_models_handler_init(const common_params & params, llama_example curr_ex) {
    common_download_hf_plan plan;
    common_download_hf_plan plan_spec;
    common_download_opts opts;

    const bool spec_type_draft_mtp = std::find(params.speculative.types.begin(),
                                        params.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                                     std::find(params.speculative.types.begin(),
                                        params.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();

    const bool spec_type_draft_dflash = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end();

    const bool spec_type_draft_eagle3 = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) != params.speculative.types.end();

    const bool spec_type_draft_dspark = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();

    // only download mmproj if the current example is using it
    bool use_mmproj = false;
    for (const auto & ex : mmproj_examples) {
        if (curr_ex == ex) {
            use_mmproj = true;
            break;
        }
    }
    if (curr_ex == LLAMA_EXAMPLE_DOWNLOAD) {
        use_mmproj = true;
    }

    opts.bearer_token    = params.hf_token;
    opts.offline         = params.offline;
    opts.download_mtp    = spec_type_draft_mtp;
    opts.download_eagle3 = spec_type_draft_eagle3;
    opts.download_dflash = spec_type_draft_dflash;
    opts.download_dspark = spec_type_draft_dspark;
    opts.download_mmproj = use_mmproj && !params.no_mmproj
                        && params.mmproj.path.empty() && params.mmproj.url.empty();

    if (!params.model.hf_repo.empty()) {
        plan = common_download_get_hf_plan(params.model, opts);
    }

    if (!params.speculative.draft.mparams.hf_repo.empty()) {
        // without a requested type, discover every sidecar the draft repo ships to infer the type later
        auto opts_spec = opts;
        if (spec_types_is_default(params)) {
            opts_spec.download_mtp    = true;
            opts_spec.download_dflash = true;
            opts_spec.download_eagle3 = true;
            opts_spec.download_dspark = true;
        }
        plan_spec = common_download_get_hf_plan(params.speculative.draft.mparams, opts_spec);
    }

    return common_models_handler{plan, plan_spec, opts};
}

bool common_models_handler_is_preset_repo(const common_models_handler & handler) {
    return !handler.plan.preset.url.empty();
}

static common_download_opts download_opts_for_url(const common_download_opts & opts, const std::string & url) {
    common_download_opts result = opts;
    try {
        const auto hf    = common_http_parse_url(common_get_model_endpoint());
        const auto parts = common_http_parse_url(url);

        if (parts.scheme == hf.scheme &&
            parts.host   == hf.host &&
            parts.port   == hf.port &&
            string_starts_with(result.bearer_token, "hf_")) {
            return result;
        }
    } catch (const std::exception &) {
    }
    result.bearer_token.clear();
    return result;
}

static std::vector<common_download_task> build_url_tasks(const common_params_model & model, common_download_opts opts) {
    opts = download_opts_for_url(opts, model.url);
    auto parts = common_download_get_all_parts(model.url);
    std::vector<common_download_task> tasks;

    // single-part: download straight to model.path if the user gave one (-m), else the cache default
    if (parts.size() == 1) {
        common_download_task task;
        task.url        = parts[0];
        task.local_path = model.path.empty() ? get_default_local_path(parts[0]) : model.path;
        task.opts       = opts;
        tasks.push_back(std::move(task));
        return tasks;
    }

    // multi-part: place each part under the user's -m directory (if given), else the cache default
    std::string base_dir;
    if (!model.path.empty()) {
        auto pos = model.path.rfind('/');
        base_dir = pos == std::string::npos ? std::string(".") : model.path.substr(0, pos);
    }

    for (const auto & part : parts) {
        common_download_task task;
        task.url  = part;
        task.opts = opts;

        std::string local = get_default_local_path(part);
        if (!base_dir.empty()) {
            auto pos = local.rfind('/');
            std::string name = pos == std::string::npos ? local : local.substr(pos + 1);
            local = base_dir + "/" + name;
        }
        task.local_path = local;
        tasks.push_back(std::move(task));
    }
    return tasks;
}

// SJ-KVaRN 4/4 is the default KV cache for every model it fits (common_sjkvarn_unfit_reason); the others keep F16 and say
// why. Applied here, once the model path is final and before anything reads the KV settings, so the default run is the
// same as -ctk sjkvarn4 -ctv sjkvarn4. Only when K/V are left at the default F16, no SJ-KVaRN bits are set and flash
// attention is not off. LLAMA_INK_KV44=0 (or LLAMA_DEFAULTS=legacy) = the plain F16 cache.
void common_ink_kv44_default(common_params & params) {
    // would this start have taken SJ-KVaRN 4/4 without the cache type / -fa arguments? Asked on a copy, which logs nothing;
    // a preset's own cache types are not the user's, and an SJ-KVaRN cache the user chose (any bits) is not a loss
    const bool fa_off = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.sj_kvarn_lost_by.clear();
    if ((params.kv_cache_type_explicit || fa_off) && !params.model.path.empty() && params.sj_kvarn_bits_k == 0 &&
            params.sj_kvarn_bits_v == 0 &&
            (params.card_preset.empty() || !params.card_preset_kv_default || !params.kv_cache_type_explicit)) {
        common_params probe = params;
        probe.kv_cache_type_explicit = false;
        probe.cache_type_k = probe.cache_type_v = GGML_TYPE_F16;
        probe.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        probe.sj_kvarn_logged = probe.model.path;
        common_ink_kv44_default(probe);
        if (probe.sj_kvarn_bits_k == 4 && probe.sj_kvarn_bits_v == 4) {
            if (params.kv_cache_type_explicit) {
                params.sj_kvarn_lost_by = std::string("-ctk/-ctv ") + ggml_type_name(params.cache_type_k) + "/" + ggml_type_name(params.cache_type_v);
            }
            if (fa_off) {
                params.sj_kvarn_lost_by += params.sj_kvarn_lost_by.empty() ? "-fa off" : " -fa off";
            }
        }
    }
    if (params.sj_kvarn_set_by_default && !params.kv_cache_type_explicit && common_drafter_shares_kv_of_slots(params)) {
        // the draft model came with a download (-hfd): its type was not known when the default was taken
        params.sj_kvarn_bits_k = params.sj_kvarn_bits_v = 0;
        params.sj_kvarn_default = params.sj_kvarn_set_by_default = false;
        params.sj_kvarn_logged.clear();
    }
    if (params.kv_cache_type_explicit || params.sj_kvarn_bits_k != 0 || params.sj_kvarn_bits_v != 0 ||
            params.model.path.empty() || params.cache_type_k != GGML_TYPE_F16 ||
            params.cache_type_v != GGML_TYPE_F16 ||
            params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        return;
    }
    const char * e = getenv("LLAMA_INK_KV44");
    if (e && atoi(e) == 0) {
        return;
    }
    const bool kv44_explicit_on = e && e[0] != '\0' && atoi(e) != 0;
    const common_gguf_info info = common_get_gguf_info(params.model.path);
    if (info.arch.empty()) {
        return; // no such file (yet)
    }
    // Inkling 2 and Qwen4 took this default before it became general and keep it under every condition below, as NemoChonk
    // does without a CUDA GPU
    const bool inkling = info.family == "inkling2" || info.family == "inkling2_loop";
    const bool prior   = inkling || info.family == "qwen4exp";
    std::string why;
    if (!prior && !kv44_explicit_on) {
        bool cuda = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            cuda = cuda || std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))) == "CUDA";
        }
        // legacy = what this engine did before SJ-KVaRN became general: Gemma 4 31B at one slot already had it
        if (ggml_defaults_legacy() && !(info.family == "gemma4" && info.head_k == 512 && info.head_v == 512 &&
                common_gemma4_one_slot_default(params))) {
            return;
        } else if (params.kv_default_plain || params.embedding) {
            return;
        } else if (info.family != "nemochonk" && (!cuda || params.n_gpu_layers == 0 || params.no_kv_offload)) {
            why = "the KV cache is not on a CUDA GPU";
        } else if (params.ctx_shift) {
            why = "--context-shift";
        } else if (params.kv_stream_arena_mib != 0) {
            why = "--kv-stream-arena-mib";
        }
    }
    if (why.empty() && !inkling) {
        why = common_sjkvarn_unfit_reason(params.model.path);
    }
    const bool say = params.sj_kvarn_logged != params.model.path; // the default is applied from two places
    params.sj_kvarn_logged = params.model.path;
    if (!why.empty()) {
        if (say) {
            LOG_INF("%s: F16 KV cache: SJ-KVaRN 4/4 does not fit (%s)\n", __func__, why.c_str());
        }
        return;
    }
    if (common_drafter_shares_kv_of_slots(params)) {
        // an SJ-KVaRN cache split by heads over the cards takes such a drafter with one slot only; q8_0 is the smallest plain cache both can read
        params.cache_type_k = params.cache_type_v = GGML_TYPE_Q8_0;
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (say) {
            LOG_INF("%s: q8_0 KV cache: the draft model reads the KV cache of the main model, SJ-KVaRN with -sm tensor allows that with "
                    "one slot only (-np 1, or no draft model = SJ-KVaRN 4/4)\n", __func__);
        }
        return;
    }
    params.sj_kvarn_bits_k = params.sj_kvarn_bits_v = 4;
    params.sj_kvarn_set_by_default = true;
    params.sj_kvarn_default = !prior && info.family != "nemochonk" && !kv44_explicit_on && !ggml_defaults_legacy();
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO && !inkling) {
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (info.family == "qwen4exp" &&
            (!common_gguf_qsa_clock_capable(info) || params.split_mode == LLAMA_SPLIT_MODE_TENSOR) && !params.kv_gpu_tokens_set) {
        params.kv_gpu_tokens = 0;
    }
    if (say) {
        LOG_INF("%s: SJ-KVaRN 4/4 KV cache (default; -ctk f16 -ctv f16 or LLAMA_INK_KV44=0 = F16)\n", __func__);
    }
}




void common_models_handler_apply(common_models_handler & handler, common_params & params, common_download_callback * callback) {
    std::vector<common_download_task> tasks;

    auto & plan      = handler.plan;
    auto & plan_spec = handler.plan_spec;

    auto opts = handler.opts; // copy
    opts.callback = callback;

    // another process may hold the cache lock during finalization:
    // let the download callback cancel that wait too
    auto finalize = [callback](const hf_cache::hf_file & f) {
        return hf_cache::finalize_file(f, [callback]() {
            return !(callback && callback->is_cancelled());
        });
    };

    // handle plain "url" if needed
    auto handle_url = [&](common_params_model & model) {
        if (!model.url.empty()) {
            if (model.path.empty()) {
                model.path = get_default_local_path(model.url);
            }
        }
    };
    handle_url(params.model);
    handle_url(params.mmproj);
    handle_url(params.speculative.draft.mparams);

    // optionally, if docker repo is set, resolve it
    if (!params.model.docker_repo.empty()) {
        params.model.url  = common_docker_resolve_model(params.model.docker_repo);
        params.model.path = get_default_local_path(params.model.url);
    }

    // handle plain "url" tasks (non-hf)
    if (!params.model.url.empty()) {
        auto url_tasks = build_url_tasks(params.model, opts);
        // the first part is what gets loaded, so point params.model.path at it
        if (!url_tasks.empty()) {
            std::string first_path = url_tasks.front().local_path;
            url_tasks.front().on_done = [&, first_path]() { params.model.path = first_path; };
        }
        for (auto & task : url_tasks) {
            tasks.push_back(std::move(task));
        }
    }
    if (!params.mmproj.url.empty()) {
        common_download_task task;
        task.url        = params.mmproj.url;
        task.local_path = params.mmproj.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
    }
    // an SJ-KVaRN transform given as a URL (e.g. a Hugging Face resolve link) is downloaded to the cache like --mmproj-url
    if (params.sj_kvarn_transform.rfind("https://", 0) == 0 || params.sj_kvarn_transform.rfind("http://", 0) == 0) {
        common_download_task task;
        task.url        = params.sj_kvarn_transform;
        task.local_path = get_default_local_path(task.url);
        task.opts       = opts;
        params.sj_kvarn_transform = task.local_path;
        tasks.push_back(task);
    }
    bool had_spec_url = false;
    if (!params.speculative.draft.mparams.url.empty()) {
        common_download_task task;
        task.url        = params.speculative.draft.mparams.url;
        task.local_path = params.speculative.draft.mparams.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
        had_spec_url = true;
    }

    // handle hf_plan tasks
    auto add_tasks = [&opts, &tasks, &finalize](const hf_cache::hf_files  & model_files,
                                    const hf_cache::hf_file    & primary,
                                    common_params_model        & model) {
        for (size_t i = 0; i < model_files.size(); ++i) {
            auto & model_file = model_files[i];
            bool is_primary = (model_file.path == primary.path);
            tasks.emplace_back(model_file, opts, [&, is_primary]() {
                if (is_primary) {
                    // the primary file is the first split (00001-of), use it as model path
                    model.path = finalize(model_file);
                } else {
                    finalize(model_file);
                }
            });
        }
    };

    // an explicit draft file selection (e.g. -md with -hfd) disables the sidecar resolution of the draft repo
    if (!params.speculative.draft.mparams.hf_file.empty()) {
        plan_spec.mtp    = {};
        plan_spec.dflash = {};
        plan_spec.eagle3 = {};
        plan_spec.dspark = {};
    }

    // infer the speculative type from the sidecar shipped by the draft repo when none is requested
    if (spec_types_is_default(params)) {
        if (!plan_spec.mtp.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            plan_spec.dspark = {};
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dspark.local_path.empty()) {
            // dspark outranks dflash, its sidecar carries the extra Markov head
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dflash.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
            plan_spec.eagle3 = {};
        } else if (!plan_spec.eagle3.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
        }
    }

    // infer the speculative type from the draft GGUF metadata when none is requested
    // note: reads only the first split - sharded drafts need an explicit --spec-type
    if (spec_types_is_default(params) && !params.speculative.draft.mparams.path.empty()) {
        const auto types_gguf = common_speculative_types_from_gguf(params.speculative.draft.mparams.path);
        if (!types_gguf.empty()) {
            params.speculative.types = types_gguf;
        }
    }
    // INKSPEC2: a DSpark drafter inferred from a sidecar or the draft GGUF gets the same mb + adaptive default as an
    // explicit --spec-type (both calls are idempotent)
    common_speculative_apply_mtp_sampling_default(params);
    common_speculative_apply_dspark_default(params);
    common_dflash_w78_default(params);

    // when a sidecar type is requested, the draft repo resolves to its sidecar instead of a full model
    const bool spec_sidecar_found = !plan_spec.mtp.local_path.empty() ||
                                    !plan_spec.dflash.local_path.empty() ||
                                    !plan_spec.eagle3.local_path.empty() ||
                                    !plan_spec.dspark.local_path.empty();
    if (!plan_spec.mtp.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.mtp, opts, [&]() {
            // only use the discovered MTP head when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.mtp);
            } else {
                finalize(plan_spec.mtp);
            }
        });
    }
    if (!plan_spec.dflash.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.dflash, opts, [&]() {
            // only use the discovered DFlash sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.dflash);
            } else {
                finalize(plan_spec.dflash);
            }
        });
    }
    if (!plan_spec.eagle3.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.eagle3, opts, [&]() {
            // only use the discovered Eagle3 sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.eagle3);
            } else {
                finalize(plan_spec.eagle3);
            }
        });
    }
    if (!plan_spec.dspark.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.dspark, opts, [&]() {
            // only use the discovered DSpark sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.dspark);
            } else {
                finalize(plan_spec.dspark);
            }
        });
    }

    // a wired draft sidecar counts as an explicit draft for the main plan fallback below
    if (spec_sidecar_found) {
        had_spec_url = true;
    }

    // handle plan_spec (e.g. --spec-draft-hf)
    if (!plan_spec.model_files.empty() && !had_spec_url && !spec_sidecar_found) {
        add_tasks(plan_spec.model_files, plan_spec.primary, params.speculative.draft.mparams);
        had_spec_url = true;
    }

    if (!plan.model_files.empty()) {
        add_tasks(plan.model_files, plan.primary, params.model);
    }
    if (!plan.mmproj.local_path.empty()) {
        tasks.emplace_back(plan.mmproj, opts, [&]() {
            params.mmproj.path = finalize(plan.mmproj);
        });
    }
    if (!plan.mtp.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.mtp, opts, [&]() {
            // only fall back to the discovered MTP head when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.mtp);
            } else {
                finalize(plan.mtp);
            }
        });
    }
    if (!plan.dflash.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.dflash, opts, [&]() {
            // only fall back to the discovered DFlash sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.dflash);
            } else {
                finalize(plan.dflash);
            }
        });
    }
    if (!plan.eagle3.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.eagle3, opts, [&]() {
            // only fall back to the discovered Eagle3 sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.eagle3);
            } else {
                finalize(plan.eagle3);
            }
        });
    }
    if (!plan.dspark.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.dspark, opts, [&]() {
            // only fall back to the discovered DSpark sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.dspark);
            } else {
                finalize(plan.dspark);
            }
        });
    }
    if (!plan.preset.local_path.empty()) {
        tasks.emplace_back(plan.preset, opts, [&]() {
            // if HF repo is a preset repo, we simply run server in router mode with the preset.ini file
            params.models_preset_hf = params.model.hf_repo; // only for showing a warning
            params.models_preset    = finalize(plan.preset);
            // clear the model so the server starts in router mode
            params.model.path.clear();
            params.model.hf_repo.clear();
            params.model.docker_repo.clear();
        });
    }

    // run all tasks in parallel
    if (!params.offline) {
        // if duplicated files are found, only download once (but still call on_done for each task)
        std::unordered_map<std::string, common_download_task *> unique_tasks;
        for (auto & task : tasks) {
            auto it = unique_tasks.find(task.local_path);
            if (it == unique_tasks.end()) {
                unique_tasks[task.local_path] = &task;
            }
        }
        std::vector<common_download_task> unique_tasks_vec;
        for (auto & pair : unique_tasks) {
            LOG_DBG("download task: %s -> %s\n", pair.second->url.c_str(), pair.second->local_path.c_str());
            unique_tasks_vec.push_back(*pair.second);
        }
        common_download_run_tasks(unique_tasks_vec);
    }

    // download successful, update params with the downloaded paths
    for (const auto & task : tasks) {
        if (task.on_done) {
            task.on_done();
        }
    }

    // fork: a card preset's -hf drafter that the repo does not have (or could not be fetched): no drafter, loudly
    if (!params.card_preset.empty() && !params.speculative.draft.mparams.hf_repo.empty() &&
            params.speculative.draft.mparams.path.empty() && !params.speculative.draft.mparams.hf_file.empty()) {
        common_card_drafter_missing_warning(params.card_preset, params.speculative.draft.mparams.hf_repo + "/" +
            params.speculative.draft.mparams.hf_file, params.speculative.draft.mparams.hf_file);
        params.speculative.draft.mparams = {};
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    }

    common_ink_kv44_default(params);
}

//
// CLI argument parsing functions
//

// apply config files (if present), a later file overrides an earlier one:
// 1. system-wide: /etc/llama.cpp/config.ini (%PROGRAMDATA%\llama.cpp\config.ini on windows)
// 2. user-level: ${XDG_CONFIG_HOME:-~/.config}/llama.cpp/config.ini (%APPDATA%\llama.cpp\config.ini on windows)
struct common_sys_config_flags {
    bool kv_cache_type_explicit = false;
    std::set<std::string> keys; // every option the config files set
    std::map<std::string, std::string> values; // and its value, under each of the option's names
};

static void common_params_apply_system_config(common_params & params, llama_example ex, common_sys_config_flags * sys_flags) {
    std::vector<std::filesystem::path> paths;

#if defined(_WIN32)
    const std::filesystem::path program_data = common_get_env("PROGRAMDATA");
    if (!program_data.empty()) {
        paths.push_back(program_data / "llama.cpp" / "config.ini");
    }
#else
    paths.push_back("/etc/llama.cpp/config.ini");
#endif

    try {
        paths.push_back(fs_get_config_directory() / "config.ini");
    } catch (const std::exception & e) {
        LOG_DBG("cannot read user-level config file, skipping: %s\n", e.what());
    }

    std::vector<std::filesystem::path> found;
    for (const auto & path : paths) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            found.push_back(path);
        }
    }
    if (found.empty()) {
        return;
    }

    auto record_explicit = [&](const common_preset & preset) {
        if (sys_flags == nullptr) {
            return;
        }
        for (const auto & kv : preset.options) {
            for (const char * arg : kv.first.args_neg) {
                sys_flags->keys.insert(arg);
                sys_flags->values[arg] = kv.second;
            }
            for (const char * arg : kv.first.args) {
                sys_flags->keys.insert(arg);
                sys_flags->values[arg] = kv.second;
                if (std::strcmp(arg, "--cache-type-k") == 0 ||
                        std::strcmp(arg, "--cache-type-v") == 0 ||
                        std::strcmp(arg, "--sjkvarn-bits-k") == 0 ||
                        std::strcmp(arg, "--sjkvarn-bits-v") == 0) {
                    sys_flags->kv_cache_type_explicit = true;
                }
            }
        }
    };

    common_preset_context ctx(ex);
    ctx.ignore_unknown_keys = true; // the same config file is shared by all programs
    for (const auto & path : found) {
        LOG_INF("using config file: %s\n", path.string().c_str());
        common_preset global;
        common_presets presets = ctx.load_from_ini(path, global);
        record_explicit(global);
        global.apply_to_params(params);
        auto it = presets.find(COMMON_PRESET_DEFAULT_NAME);
        if (it != presets.end()) {
            record_explicit(it->second);
            it->second.apply_to_params(params);
        }
    }
}

static bool common_params_parse_ex(int argc, char ** argv, common_params_context & ctx_arg,
        const std::vector<std::string> & launch_env) {
    common_params & params = ctx_arg.params;

    // setup log directly from params.verbosity: see tools/cli/cli.cpp
    common_log_set_verbosity_thold(params.verbosity);

    // config file applies first, so env variables and CLI arguments override it
    common_sys_config_flags sys_flags;
    params.kv_default_plain = ctx_arg.ex == LLAMA_EXAMPLE_EMBEDDING || ctx_arg.ex == LLAMA_EXAMPLE_PERPLEXITY ||
            ctx_arg.ex == LLAMA_EXAMPLE_IMATRIX || ctx_arg.ex == LLAMA_EXAMPLE_FINETUNE;
    // MOECACHE-OFF-IGNORED: start from clean layer state (a params object parsed twice must not keep the first parse's layers)
    params.moe_cache.parse_layer = 0;
    params.moe_cache.off_layer = params.moe_cache.size_layer = params.moe_cache.draft_layer = -1;
    params.moe_cache.user_off = params.moe_cache.user_off_draft = false;
    common_params_apply_system_config(params, ctx_arg.ex, &sys_flags);

    std::unordered_map<std::string, std::pair<common_arg *, bool>> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = {&opt, /* is_positive */ true};
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = {&opt, /* is_positive */ false};
        }
    }

    // fork: inspect option arities without running handlers; explicit aliases beat card defaults.
    std::set<const common_arg *> explicit_options;
    std::string card_name = params.card_preset;
    std::set<const common_arg *> cli_options;
    int card_selectors = 0;
    bool card_headless = false;
    bool card_headed = false;
    std::string card_auto_model; // --preset auto: the -m file whose architecture picks the preset
    std::string card_auto_devices; // --preset auto: the --device value, so the cards the run uses size the preset
    if (const char * env_model = std::getenv("LLAMA_ARG_MODEL")) {
        card_auto_model = env_model;
    }
    if (const char * env_device = std::getenv("LLAMA_ARG_DEVICE")) {
        card_auto_devices = env_device;
    }
    std::string card_split; // --preset auto: split mode none uses one card
    if (const char * env_split = std::getenv("LLAMA_ARG_SPLIT_MODE")) {
        card_split = env_split;
    }
    std::string card_remap; // fork (CONCFIX): preset name chosen from -np; the --preset/alias handlers reset it, so re-set after parsing
    std::string card_np; // fork (CONCFIX): -np / LLAMA_ARG_N_PARALLEL, so --preset 24ink -np 2..4 can take the 24ink-mu4 row
    if (const char * env_np = std::getenv("LLAMA_ARG_N_PARALLEL")) {
        card_np = env_np;
    }
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key.compare(0, 2, "--") == 0) {
            std::replace(key.begin(), key.end(), '_', '-');
        }
        auto found = arg_to_options.find(key);
        if (found == arg_to_options.end()) {
            throw std::invalid_argument("error: invalid argument: " + key);
        }
        const auto * opt = found->second.first;
        explicit_options.insert(opt);
        cli_options.insert(opt);
        std::string value;
        if (!opt->handler_void && !opt->handler_bool) {
            if (opt->value_optional_default && (i + 1 == argc || argv[i + 1][0] == '-')) {
                value = opt->value_optional_default;
            } else {
                if (++i >= argc) {
                    throw std::invalid_argument("expected value for argument " + key);
                }
                value = argv[i];
            }
            if (opt->handler_str_str && ++i >= argc) {
                throw std::invalid_argument("expected second value for argument " + key);
            }
        }
        if (key == "-m" || key == "--model") {
            card_auto_model = value;
        } else if (key == "-dev" || key == "--device") {
            card_auto_devices = value;
        } else if (key == "-sm" || key == "--split-mode") {
            card_split = value;
        } else if (key == "-np" || key == "--parallel") {
            card_np = value;
        }
        if (key == "headless") {
            card_headless = true;
        } else if (key == "headed") {
            card_headed = true;
        }
        const std::string card_key = string_ends_with(key, "-headless") ? key.substr(0, key.size() - 9) : key;
        if (key == "--preset" || card_key == "24dense" || card_key == "16dense" || card_key == "12dense" ||
            card_key == "10dense" || card_key == "8dense" ||
            card_key == "24ink" || card_key == "24ink-mu4" || card_key == "12ink" || card_key == "10ink" || card_key == "8ink" ||
            card_key == "16qwen4" || card_key == "12qwen4" || card_key == "10qwen4" || card_key == "8qwen4" ||
            card_key == "24glim" || card_key == "10glim") {
            if (++card_selectors > 1) {
                throw std::invalid_argument("select only one card preset");
            }
            card_name = key == "--preset" ? value : key;
        }
    }
    if (card_name == "auto" || card_name == "auto-headless") {
        // fork: one launch command for every card size (opt-in value; common/preset-auto.cpp)
        const bool auto_headless = card_name != "auto";
        // a config.ini number of slots counts as -np does (24ink with 2 to 4 takes the multi-user row)
        if (card_np.empty() && sys_flags.keys.count("--parallel")) {
            card_np = std::to_string(params.n_parallel);
        }
        // only the cards the run uses are counted: those a config.ini names, as with --device
        if (card_auto_devices.empty() && sys_flags.keys.count("--device")) {
            for (ggml_backend_dev_t dev : params.devices) {
                if (dev) {
                    card_auto_devices += (card_auto_devices.empty() ? "" : ",") + std::string(ggml_backend_dev_name(dev));
                }
            }
        }
        std::string why;
        if (params.card_preset_no_auto) {
            why = "a value of yours does not go with the preset";
            card_name.clear();
        } else {
            // what a config.ini says about the cards is already in params
            const bool one_card = card_split == "none" || (card_split.empty() && params.split_mode == LLAMA_SPLIT_MODE_NONE);
            card_name = common_card_preset_auto(card_auto_model, card_auto_devices, why, one_card);
            params.card_preset_from_auto = !card_name.empty();
        }
        if (card_name.empty()) {
            // a model with presets for some card sizes only: the plain start, as without --preset
            LOG_WRN("--preset auto: %s: starting without a preset\n", why.c_str());
            card_headless = card_headed = false;
            params.card_preset.clear();
            params.card_preset_auto_none = true;
        } else {
            LOG_INF("--preset auto: %s (%s)\n", card_name.c_str(), why.c_str());
        }
        if (auto_headless && !card_name.empty()) {
            card_name += "-headless";
        }
    }
    if ((card_headless || card_headed) && card_name.empty()) {
        throw std::invalid_argument("headed/headless requires a card preset");
    }
    // fork (CONCFIX): --preset 24ink with -np 2..4 runs the multi-user Inkling row (24ink-mu4: separate KV streams,
    // drafter off) in place of refusing to start; the one-slot 24ink settings only fit one user. -np 1 or no -np = 24ink.
    if ((card_name == "24ink" || card_name == "24ink-headless") && !card_np.empty()) {
        const int np = std::atoi(card_np.c_str());
        if (np >= 2 && np <= 4) {
            LOG_INF("--preset 24ink with -np %d: using the multi-user preset 24ink-mu4 (separate KV per user; the drafter "
                    "stays when its memory estimate fits at this -c)\n", np);
            card_name = card_name == "24ink" ? "24ink-mu4" : "24ink-mu4-headless";
            card_remap = "24ink-mu4";
        }
    }
    card_headless = card_headless || string_ends_with(card_name, "-headless");
    if (card_headless && card_headed) {
        throw std::invalid_argument("select only one headed/headless mode");
    }
    // --preset auto does not mix a config.ini's memory and placement values with the preset's fixed layers: a value
    // the preset would set differently (or not at all) means no preset, and the fit decides as usual
    if (params.card_preset_from_auto && !card_name.empty()) {
        const auto & card = common_card_preset_get(card_name, card_headless);
        std::map<std::string, std::string> config; // what the config.ini sets and nothing later overrides
        for (const auto & kv : sys_flags.values) {
            auto found = arg_to_options.find(kv.first);
            if (found != arg_to_options.end() && !found->second.first->has_value_from_env() &&
                    !cli_options.count(found->second.first)) {
                config.insert(kv);
            }
        }
        const std::string conflict = common_card_preset_config_conflict(card, card_headless, config);
        if (!conflict.empty()) {
            LOG_WRN("--preset auto: config.ini sets %s = %s, which the %s preset sets differently: starting without a preset\n",
                    conflict.c_str() + 2, config.at(conflict).c_str(), card.name.c_str());
            card_name.clear();
            card_remap.clear();
            params.card_preset.clear();
            params.card_preset_auto_none = true;
            params.card_preset_from_auto = false;
        } else {
            // What the preset sets and config.ini repeats is left to the preset: marked as the user's own it would turn
            // off the preset's own handling (context that may shrink, its margin rule, its sparse attention). Every
            // other config.ini value, and host, port, sampling, log, threads and parallel, wins as usual.
            for (const auto & kv : config) {
                const auto * opt = arg_to_options.at(kv.first).first;
                const bool preset_sets = opt == arg_to_options.at("--fit-target").first || std::any_of(card.options.begin(),
                        card.options.end(), [&](const auto & o) { return arg_to_options.at(o.first).first == opt; });
                bool harmless = false;
                for (const auto & names : {opt->args, opt->args_neg}) {
                    for (const char * arg : names) {
                        harmless = harmless || common_card_preset_config_harmless(arg);
                    }
                }
                if (!preset_sets || harmless) {
                    explicit_options.insert(opt);
                }
            }
        }
    }
    auto apply_card = [&]() {
        if (card_name.empty()) {
            return;
        }
        const auto & card = common_card_preset_get(card_name, card_headless);
        if (card.name == "8dense" && card_headed) {
            LOG_INF("8dense is headless-only; using the same 500 MiB margin and 204800 context defaults\n");
        }
        if (!card.pending.empty()) {
            throw std::invalid_argument(card.pending);
        }
        params.card_preset = card.name;
        params.card_preset_headless = card_headless || card.name == "8dense";
        params.card_preset_flags.clear();
        common_preset defaults;
        auto is_explicit = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            if (found == arg_to_options.end()) {
                return false;
            }
            const auto * opt = found->second.first;
            return explicit_options.count(opt) || opt->has_value_from_env();
        };
        params.card_preset_ctx_default = !is_explicit("--ctx-size") &&
                !is_explicit("--slot-ctx") && !is_explicit("--kv-unified-per-slot");
        if (!is_explicit("--fit-target")) {
            const std::string margin = std::to_string(card_headless ? card.fit_margin_headless_mib : card.fit_margin_mib);
            defaults.options[*arg_to_options.at("--fit-target").first] = margin;
            params.card_preset_flags += " --fit-target " + margin;
        }
        params.card_preset_kv_default = !is_explicit("--cache-type-k") && !is_explicit("--cache-type-v") &&
                !is_explicit("--sjkvarn-body-type");
        for (const auto & kv : card.options) {
            if (ctx_arg.ex == LLAMA_EXAMPLE_CLI &&
                (kv.first == "--kv-unified" || kv.first == "--cache-ram" || kv.first == "--no-cache-disk" ||
                 kv.first == "--warm-prefill")) {
                continue;
            }
            if (!params.card_preset_kv_default && (kv.first == "--cache-type-k" || kv.first == "--cache-type-v" ||
                kv.first.compare(0, 10, "--sjkvarn-") == 0)) {
                continue;
            }
            if (is_explicit(kv.first)) {
                continue;
            }
            if (kv.first == "--ctx-size" &&
                (is_explicit("--slot-ctx") || is_explicit("--kv-unified-per-slot"))) {
                continue;
            }
            if (kv.first == "--parallel" && is_explicit("--slot-ctx")) {
                continue;
            }
            const auto & opt = *arg_to_options.at(kv.first).first;
            defaults.options[opt] = kv.second;
            params.card_preset_flags += " " + kv.first;
            if (opt.value_hint) {
                params.card_preset_flags += " " + kv.second;
            }
        }
        defaults.apply_to_params(params);
        // SJTAIL: the preset's --sjkvarn-staging-type/--sjkvarn-sink-type are not the user's choice; the Gemma q8_0 tail
        // default may replace them (an env or CLI value parsed after this clears the flag again)
        params.sj_kvarn_tail_from_preset = params.sj_kvarn_staging_type_set || params.sj_kvarn_sink_type_set;
        params.card_preset_fit_target = !is_explicit("--fit-target");
    };
    apply_card();

    // handle environment variables
    params.moe_cache.parse_layer = 1;
    for (auto & opt : ctx_arg.options) {
        std::string value;
        if (opt.get_value_from_env(value)) {
            try {
                if (opt.handler_void && is_truthy(value)) {
                    opt.handler_void(params);
                }
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(value));
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, parse_bool_value(value));
                }
                if (opt.handler_string) {
                    opt.handler_string(params, value);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling environment variable \"%s\": %s\n\n", opt.env, e.what()));
            }
        }
    }

    // handle command line arguments
    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    auto parse_cli_args = [&]() {
        std::set<std::string> seen_args;

        for (int i = 1; i < argc; i++) {
            const std::string arg_prefix = "--";

            std::string arg = argv[i];
            if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
                std::replace(arg.begin(), arg.end(), '_', '-');
            }
            if (arg_to_options.find(arg) == arg_to_options.end()) {
                throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
            }
            if (!seen_args.insert(arg).second) {
                const bool skip = (arg == "--spec-type");

                if (!skip) {
                    LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
                }
            }
            auto & tmp = arg_to_options[arg];
            auto opt = *tmp.first;
            bool is_positive = tmp.second;
            if (opt.has_value_from_env()) {
                fprintf(stderr, "warn: %s environment variable is set, but will be overwritten by command line argument %s\n", opt.env, arg.c_str());
            }
            try {
                if (opt.handler_void) {
                    opt.handler_void(params);
                    continue;
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, is_positive);
                    continue;
                }

                // arg with single value
                std::string val;
                if (opt.value_optional_default && (i + 1 == argc || argv[i + 1][0] == '-')) {
                    val = opt.value_optional_default;
                } else {
                    check_arg(i);
                    val = argv[++i];
                }
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(val));
                    continue;
                }
                if (opt.handler_string) {
                    opt.handler_string(params, val);
                    continue;
                }

                // arg with 2 values
                check_arg(i);
                std::string val2 = argv[++i];
                if (opt.handler_str_str) {
                    opt.handler_str_str(params, val, val2);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling argument \"%s\": %s\n\n"
                    "usage:\n%s\n\nto show complete usage, run with -h",
                    arg.c_str(), e.what(), opt.to_string().c_str()));
            }
        }
    };

    // parse all CLI args now, so that -hf is available below for remote preset resolution
    params.moe_cache.parse_layer = 2;
    parse_cli_args();

    // fork: the small-card rule, on by default (LLAMA_SMALL_CARD_MOE_PRESET=0 or LLAMA_DEFAULTS=legacy = off), decided here, with the model file known: see preset-auto.h
    // taking it keeps today's parameters as they stand here: the arguments are read once (a key file may be a pipe)
    std::shared_ptr<common_params> today;
    const char * moe_env = std::getenv("LLAMA_SMALL_CARD_MOE_PRESET");
    const std::string moe_word = moe_env ? moe_env : "";
    if (moe_word != "0" && moe_word != "off" && moe_word != "false" && !ggml_defaults_legacy() && card_selectors == 0 &&
            (ctx_arg.ex == LLAMA_EXAMPLE_SERVER || ctx_arg.ex == LLAMA_EXAMPLE_CLI) &&
            (!params.model.path.empty() || !params.model.hf_repo.empty())) {
        std::string set_by_user; // the first option the user set that touches placement or memory, from any source
        const common_arg * user_ctx = nullptr; // a context size alone goes with the preset, see below
        bool users_set = false; // -np, judged below: several users keep today's start but for the prompt streamer's rows
        for (const auto & opt : ctx_arg.options) {
            bool set = explicit_options.count(&opt) || opt.has_value_from_env();
            bool harmless = false;
            for (const auto & names : {opt.args, opt.args_neg}) {
                for (const char * arg : names) {
                    set = set || sys_flags.keys.count(arg);
                    harmless = harmless || common_small_moe_harmless(arg);
                }
            }
            if (set && !harmless && std::strcmp(opt.args.back(), "--ctx-size") == 0) {
                user_ctx = &opt;
            } else if (set && !harmless && std::strcmp(opt.args.back(), "--parallel") == 0) {
                users_set = true;
            } else if (set && !harmless && set_by_user.empty()) {
                set_by_user = opt.args.back();
            }
        }
        if (set_by_user.empty()) {
            std::vector<std::string> option_envs;
            for (const auto & opt : ctx_arg.options) {
                if (opt.env) {
                    option_envs.emplace_back(opt.env);
                    if (std::strncmp(opt.env, "LLAMA_ARG_", 10) == 0) {
                        option_envs.push_back(std::string("LLAMA_ARG_NO_") + (opt.env + 10));
                    }
                }
            }
            set_by_user = common_small_moe_env_blocker(launch_env, option_envs);
        }
        // fork: several users (LLAMA_SMALL_CARD_MU_STREAM=0 = off) take only what arms the prompt expert streamer
        const char * mu_env = std::getenv("LLAMA_SMALL_CARD_MU_STREAM");
        const std::string mu_word = mu_env ? mu_env : "";
        const bool users_stream = users_set && params.n_parallel > 1 && ctx_arg.ex == LLAMA_EXAMPLE_SERVER &&
                mu_word != "0" && mu_word != "off" && mu_word != "false";
        if (users_set && !users_stream && set_by_user.empty()) {
            set_by_user = "--parallel";
        }
        // the cards are counted only for a start with nothing of the user's on placement or memory
        std::string why;
        std::string file = params.model.path;
        if (set_by_user.empty() && file.empty() && common_small_moe_card()) {
            // -hf: the rule reads the model file, so resolve (download) it now, on a copy; a later download finds it
            file = common_card_preset_test_hf_file();
            if (file.empty()) {
                try {
                    common_params probe = params;
                    common_models_handler handler = common_models_handler_init(probe, ctx_arg.ex);
                    if (!common_models_handler_is_preset_repo(handler)) {
                        common_models_handler_apply(handler, probe);
                        file = probe.model.path;
                    }
                } catch (const std::exception &) {
                    // the load's own download says what is wrong
                }
            }
        }
        const std::string name = set_by_user.empty() && !file.empty() ? common_card_preset_small_moe(file, why) : std::string();
        // a context size at or below the preset's, with nothing else of the kind, is kept exactly; the rest is the preset's
        if (!name.empty() && set_by_user.empty() && user_ctx) {
            int preset_ctx = 0;
            for (const auto & kv : common_card_preset_get(name).options) {
                if (kv.first == "--ctx-size") {
                    preset_ctx = std::atoi(kv.second.c_str());
                }
            }
            if (params.n_ctx <= 0 || params.n_ctx > preset_ctx) {
                set_by_user = "--ctx-size above the preset's";
            } else {
                explicit_options.insert(user_ctx);
            }
        }
        if (!name.empty() && set_by_user.empty() && users_stream) {
            // the preset's prompt rows and upload settings, only where it keeps experts in host memory; context, users
            // and placement stay as today's fit decides them (common_init raises the rows after the fit)
            const auto & card = common_card_preset_get(name);
            bool host_experts = false;
            int32_t ubatch = 0, batch = 0;
            for (const auto & kv : card.options) {
                host_experts = host_experts || kv.first == "--cpu-moe" || kv.first == "--n-cpu-moe";
                if (kv.first == "--ubatch-size") {
                    ubatch = std::atoi(kv.second.c_str());
                } else if (kv.first == "--batch-size") {
                    batch = std::atoi(kv.second.c_str());
                }
            }
            if (host_experts && ubatch > 0) {
                today = std::make_shared<common_params>(params);
                params.users_stream_ubatch = ubatch;
                params.users_stream_batch  = batch;
                for (const auto & kv : card.env) {
                    // the other variables of the preset change the fit or are already the default with several users
                    if (kv.first == "LLAMA_PINHOST" || kv.first == "LLAMA_INK_STREAM_DIRECT" || kv.first == "LLAMA_INK_B1") {
                        params.users_stream_env.push_back(kv);
                        params.card_preset_env_added.push_back(kv.first); // none was set: the env check above
                    }
                }
            }
        } else if (!name.empty() && set_by_user.empty()) {
            today = std::make_shared<common_params>(params);
            card_name = name;
            apply_card();
            params.card_preset_plain_start = true;
        }
    }
    // A small-card preset that keeps experts in host memory reads slower in total with several slots than one
    // request after another (measured on 8, 10 and 12 GB): say so at such a start, whatever settings it takes.
    // The rule reads the model file first and counts the cards only for an architecture it has a preset for
    if (params.n_parallel > 1 && ctx_arg.ex == LLAMA_EXAMPLE_SERVER && !params.model.path.empty()) {
        std::string why;
        const std::string name = common_card_preset_small_moe(params.model.path, why);
        bool host_experts = false;
        for (const auto & kv : name.empty() ? decltype(common_card_preset::options)() : common_card_preset_get(name).options) {
            host_experts = host_experts || kv.first == "--cpu-moe" || kv.first == "--n-cpu-moe";
        }
        if (host_experts) {
            LOG_WRN("experts in host memory on this card: one request at a time is faster in total than several at once: -np 1 (requests wait in line)\n");
        }
    }
    auto finish = [&]() {
    const auto p_min_opt = arg_to_options.find("--spec-draft-p-min");
    params.speculative.draft.p_min_cli = p_min_opt != arg_to_options.end() && explicit_options.count(p_min_opt->second.first);

    if (!(2 <= params.agent_loop_warn && params.agent_loop_warn <= params.agent_loop_block && params.agent_loop_block <= 64)) {
        throw std::invalid_argument(string_format(
            "agent loop guard needs 2 <= --agent-loop-warn <= --agent-loop-block <= 64 (got warn %d, block %d)",
            params.agent_loop_warn, params.agent_loop_block));
    }

    if (!card_remap.empty()) {
        params.card_preset = card_remap;
    }

    if (!params.card_preset.empty()) {
        auto explicit_or_env = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            return found != arg_to_options.end() &&
                (explicit_options.count(found->second.first) || found->second.first->has_value_from_env());
        };
        // fork (INKSMALL2): a card preset names its drafter "@model/<file>" (beside the model). Missing file: no drafter.
        const bool spec_off = explicit_or_env("--spec-type") && params.speculative.types.size() == 1 &&
            params.speculative.types[0] == COMMON_SPECULATIVE_TYPE_NONE;
        // fork (INKSMALL2): the *ink presets keep the drafter only where it measured faster: its ~1.4 GB of VRAM comes out
        // of the expert cache, which costs more than drafting gains on 8/10 GB (see common/preset.cpp)
        // 24ink keeps the model on the GPU, so its drafter stays on unless --card-drafter off
        const bool ink24 = params.card_preset == "24ink";
        // fork (INKMU2): 24ink-mu4 keeps the model on the GPU but its 4 x 106K context leaves no room for the drafter
        // (common/preset.cpp): drafter off unless --card-drafter on, as on the small cards
        const bool ink_card = string_ends_with(params.card_preset, "ink") || params.card_preset == "24ink-mu4";
        // fork (INKMU4X, default on since CONCFIX/MUREG 12-03) LLAMA_MU4_DRAFTER=0 turns it off: 24ink-mu4 (and 24ink -np 2..4)
        // keeps its drafter when the estimate says it fits at this -c and slot count (MUREG: drafter off cost ~11% at
        // 4 users x 3K). Estimate (MiB) = model file + 631 + 1,449 per 106,496 tokens of -c + drafter (600 + 500 per slot),
        // against 23,552 - 256. Fitted on RTX 3090 peaks at 4 x 106K with SJ-KVaRN 4/4: 4.4 bpw 2/3/4 slots 17,235 /
        // 18,545 / 20,133 without and 18,799 / 20,623 / 22,655 with the drafter; 5.4 bpw 4 slots 23,083 without. So at the
        // preset's 4 x 106K a 5.4 bpw file drops it (log says how small -c must be to keep it). No file size: off.
        bool mu4_fit = false;
        bool mu4_est = false; // the estimate ran (it, not a switch, decided the drafter)
        const char * mu4_env = std::getenv("LLAMA_MU4_DRAFTER");
        const bool   mu4_off = mu4_env && (std::string(mu4_env) == "0" || std::string(mu4_env) == "off" ||
                                           std::string(mu4_env) == "false");
        if (!mu4_off &&
                params.card_preset == "24ink-mu4" && params.card_drafter == "auto" && !spec_off &&
                params.speculative.has_dft() && !params.model.path.empty()) {
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(params.model.path, ec);
            if (!ec && params.n_ctx > 0 && params.n_parallel > 0) {
                const int64_t fixed = (int64_t) (bytes >> 20) + 631 + 600 + 500 * (int64_t) params.n_parallel;
                const int64_t est   = fixed + (int64_t) params.n_ctx * 1449 / 106496;
                const int64_t line  = 23552 - 256;
                mu4_fit = est <= line;
                mu4_est = true;
                const int64_t max_ctx = line > fixed ? (line - fixed) * 106496 / 1449 : 0;
                LOG_INF("card preset 24ink-mu4: drafter estimate %" PRId64 " MiB at %d slots x %d tokens (-c %d) vs %" PRId64
                        " MiB: %s (-c %" PRId64 " or less keeps it; LLAMA_MU4_DRAFTER=0 = always off)\n", est,
                        params.n_parallel, params.n_ctx / params.n_parallel, params.n_ctx, line,
                        mu4_fit ? "fits, drafter kept" : "does not fit, drafter off", max_ctx);
            }
        }
        if (ink_card && !mu4_fit && (ink24 ? params.card_drafter == "off" : params.card_drafter != "on")) {
            if (params.speculative.draft.mparams.path.compare(0, 7, "@model/") == 0) {
                const bool mu4 = params.card_preset == "24ink-mu4";
                LOG_INF("card preset %s: drafter off (%s; --card-drafter on forces it)\n", params.card_preset.c_str(),
                        params.card_drafter == "off" ? "--card-drafter off" :
                        mu4 ? (mu4_est ? "the estimate says its draft KV and compute buffer do not fit at this -c" :
                               mu4_off ? "LLAMA_MU4_DRAFTER=0" : "no fit estimate (model file size unknown)") :
                        "it measured slower at 100K depth on 8/10/12 GB: its VRAM comes out of the expert cache");
                params.speculative.draft.mparams.path.clear();
                params.speculative.draft.mparams.hf_file.clear();
                if (!explicit_or_env("--spec-type")) {
                    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
                    if (mu4 || params.card_drafter == "off") {
                        // a 24 GB card is above the arch table's drafter line: mark the choice made, so that
                        // common_speculative_apply_model_default does not add the drafter back (24ink-mu4, and
                        // --card-drafter off on any ink preset)
                        params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE;
                    }
                }
            } else if (params.speculative.has_dft() && (!card_remap.empty() || mu4_est)) {
                // fork (CONCFIX): --preset 24ink -np 2..4 runs 24ink-mu4; the -md in the 24ink command (README) is the
                // one-slot drafter and does not fit beside 2-4 KV streams, so it is dropped unless --card-drafter on
                LOG_INF("card preset 24ink-mu4%s: --model-draft dropped (%s)\n", card_remap.empty() ? "" : " (from 24ink -np N)",
                        mu4_est ? "it does not fit beside the KV streams at this -c; a smaller -c keeps it, see the estimate line" :
                        mu4_off ? "LLAMA_MU4_DRAFTER=0" : params.card_drafter == "off" ? "--card-drafter off" :
                        "no fit estimate (model file size unknown)");
                params.speculative.draft.mparams.path.clear();
                params.speculative.draft.mparams.hf_file.clear();
                params.speculative.draft.mparams.hf_repo.clear();
                if (!explicit_or_env("--spec-type")) {
                    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
                    params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE;
                }
            } else if (params.speculative.has_dft() && !ink24) {
                LOG_WRN("card preset %s: --model-draft given; %s, kept because you asked for it\n", params.card_preset.c_str(),
                        params.card_preset == "24ink-mu4" ? "4 x 106K of KV leaves no VRAM for the drafter (it may not fit)" :
                        "on this card size the drafter measured slower (its VRAM comes out of the expert cache)");
            }
        }
        if (params.speculative.draft.mparams.path.compare(0, 7, "@model/") == 0) {
            // fork: the published drafter name first, then the older local name of the same file
            const std::string name = params.speculative.draft.mparams.path.substr(7);
            std::vector<std::string> names = { name };
            if (name == "Inkling-2-Mini-ATX-Drafter-Q8_0.gguf") {
                names.push_back("Inkling-2-Mini-DSpark-Q8_0-fold.gguf");
            }
            std::string file;
            std::error_code ec;
            for (const auto & n : names) {
                const auto f = params.model.path.empty() ? std::string() : (std::filesystem::path(params.model.path).parent_path() / n).string();
                if (!f.empty() && std::filesystem::is_regular_file(f, ec)) {
                    file = f;
                    break;
                }
            }
            if (spec_off) {
                params.speculative.draft.mparams.path.clear(); // --spec-type none: no drafter, no drafter reserve
                params.speculative.draft.mparams.hf_file.clear();
            } else if (params.model.path.empty() && !params.model.hf_repo.empty()) {
                // -hf: fetch the drafter from the model's repo; a repo without it ends in the warning after the download
                params.speculative.draft.mparams.path.clear();
                params.speculative.draft.mparams.hf_repo = params.model.hf_repo;
                params.speculative.draft.mparams.hf_file = name;
                LOG_INF("card preset %s: drafter %s from %s\n", params.card_preset.c_str(), name.c_str(), params.model.hf_repo.c_str());
            } else if (!file.empty()) {
                params.speculative.draft.mparams.path    = file;
                params.speculative.draft.mparams.hf_file = file;
                LOG_INF("card preset %s: drafter %s\n", params.card_preset.c_str(), file.c_str());
            } else {
                common_card_drafter_missing_warning(params.card_preset, params.model.path.empty() ? std::string("(no local model path)") :
                    (std::filesystem::path(params.model.path).parent_path() / name).string(), name);
                params.speculative.draft.mparams.path.clear();
                params.speculative.draft.mparams.hf_file.clear();
                if (!explicit_or_env("--spec-type")) {
                    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
                }
            }
        }
        // fork (DFIT): 8/10/12ink with the drafter on: the DSpark drafter has no ub ladder (non-causal) and reserved its
        // compute at the target's -ub (12ink 2048: 4,164 MiB at ctx 240,640 -> boot OOM, ctx under the floor). Its prompt
        // pass is split into -ubd pieces, so take 24ink's 64 rows unless -ubd is given. Drafter off: nothing changes.
        if (ink_card && !ink24 && params.speculative.has_dft() && !explicit_or_env("--spec-draft-ubatch") &&
                !explicit_or_env("--spec-draft-n-ubatch")) {
            params.speculative.draft.n_ubatch = 64;
            params.card_preset_flags += " --spec-draft-ubatch 64";
            LOG_INF("card preset %s: drafter on, draft ubatch 64 (as 24ink; -ubd N sets it)\n", params.card_preset.c_str());
        }
        const bool adaptive_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
        if (adaptive_mtp && explicit_or_env("--spec-draft-n-max") && !explicit_or_env("--spec-draft-n-min-adaptive")) {
            params.speculative.draft.n_min_adaptive = std::min(params.speculative.draft.n_min_adaptive,
                    params.speculative.draft.n_max);
        }
        if (adaptive_mtp && explicit_or_env("--spec-draft-n-min-adaptive") && !explicit_or_env("--spec-draft-n-max")) {
            params.speculative.draft.n_max = std::max(params.speculative.draft.n_max,
                    params.speculative.draft.n_min_adaptive);
        }
        if (params.card_preset == "24dense" && explicit_or_env("--spec-draft-n-max") && !explicit_or_env("--spec-draft-n-min")) {
            params.speculative.draft.n_min = std::min(params.speculative.draft.n_min, params.speculative.draft.n_max);
        }
        if (explicit_or_env("--batch-size") && !explicit_or_env("--ubatch-size")) {
            params.n_ubatch = std::min(params.n_ubatch, params.n_batch);
        }
        // fork: 24dense draft window 4096 and GDN replay are multi-user values. One slot drafts with full attention
        // (which also makes the SJ-KVaRN draft cache + RM24H list eligible) and rolls back without replay; explicit
        // flags and environment still win. V07/SPEEDREG.
        if (params.card_preset == "24dense" && params.n_parallel == 1) {
            // the MTP head is the default drafter (as in 0.7.5); LLAMA_DSPINE_DEFAULT=1 opts in to DSpine beside the
            // model in its place at one slot (arch table "spec" row, opt-in: DSPEVID 11-27, not considerably faster)
            // (server and cli only: the other tools do not draft and keep the preset's fit)
            const bool file_drafter = (ctx_arg.ex == LLAMA_EXAMPLE_SERVER || ctx_arg.ex == LLAMA_EXAMPLE_CLI) &&
                    common_speculative_apply_preset_file_default(params, explicit_or_env);
            if (!explicit_or_env("--spec-draft-window")) {
                params.speculative.draft.attn_window = 0;
            }
            if (!explicit_or_env("--gdn-replay")) {
                params.gdn_replay = false;
            }
            // adaptive depth 3..7 at one user: +5.2% tok/s vs 4..5 (P76, 98,766 and 8K chat, 12 seed pairs, 11 faster);
            // floor 4 / max 5 are multi-user values (W3 split with 2+ users). V07/SPEEDREG, V07/MTPFLOOR_20261119.md.
            if (adaptive_mtp && !file_drafter && !explicit_or_env("--spec-draft-n-max") &&
                    !explicit_or_env("--spec-draft-n-min-adaptive") && !explicit_or_env("--spec-chain")) {
                params.speculative.draft.n_min_adaptive = 3;
                params.speculative.draft.n_max = 7;
            }
            // ub ceiling 2048 at one user (the deep-ctx ladder still steps down): 98,766 cold prefill +5.4%, full fill
            // 256,696 +3.3%, decode ms/round unchanged, full-fill peak 21,116 MiB on a 3090. Multi-user keeps 1024.
            if (!explicit_or_env("--ubatch-size")) {
                params.n_ubatch = std::min(2048, params.n_batch);
                const std::string preset_ub = " --ubatch-size 1024";
                const size_t pos = params.card_preset_flags.find(preset_ub);
                if (pos != std::string::npos) {
                    params.card_preset_flags.replace(pos, preset_ub.size(), " --ubatch-size " + std::to_string(params.n_ubatch));
                }
            }
            LOG_INF("card preset 24dense, one slot: draft window %d, gdn-replay %s, %s depth %d..%d, ubatch %d "
                    "(multi-user values apply with -np > 1)\n", params.speculative.draft.attn_window,
                    params.gdn_replay ? "on" : "off", file_drafter ? "file drafter" : "adaptive",
                    file_drafter ? params.speculative.draft.n_min : params.speculative.draft.n_min_adaptive,
                    params.speculative.draft.n_max,
                    params.n_ubatch);
        }
    }

    {
        auto opt_given = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            return found != arg_to_options.end() &&
                (explicit_options.count(found->second.first) || found->second.first->has_value_from_env());
        };
        params.gdn_replay_explicit        = opt_given("--gdn-replay");
        params.ubatch_size_explicit       = opt_given("--ubatch-size");
        params.batch_size_explicit        = opt_given("--batch-size");
        params.spec_draft_depth_explicit  = opt_given("--spec-draft-n-max") ||
                                            opt_given("--spec-draft-n-min-adaptive") ||
                                            opt_given("--spec-chain");
        params.spec_draft_window_explicit = opt_given("--spec-draft-window");
        params.speculative.draft.attn_window_set = params.spec_draft_window_explicit;
        if ((!params.slot_ctx.empty() || params.kv_unified_per_slot > 0) && !params.kv_unified_set) {
            params.kv_unified = true;
        }
        // When a card preset is launched with --slot-ctx N0,N1,... and no explicit -np, infer slot count from --slot-ctx
        if (!params.card_preset.empty() && !params.slot_ctx.empty() && !params.n_parallel_explicit && params.n_parallel <= 0) {
            params.n_parallel = (int32_t) params.slot_ctx.size();
            params.n_parallel_explicit = true;
        }
        // Multi-user on 12-16 GB dense/qwen4 presets: keep -np 1 default unchanged, and when explicit -np 2..4
        // (or --slot-ctx with 2..4 slots) is requested, auto-enable unified KV pool and GDN replay unless overridden.
        const bool sc_mu_preset = (params.card_preset == "12dense" || params.card_preset == "16dense" ||
                params.card_preset == "12qwen4" || params.card_preset == "16qwen4") && params.n_parallel > 1;
        if (sc_mu_preset) {
            if (!params.kv_unified_set) {
                params.kv_unified = true;
                params.card_preset_flags += " --kv-unified";
            }
            if (!params.gdn_replay_explicit) {
                params.gdn_replay = true;
                params.card_preset_flags += " --gdn-replay 1";
            }
            LOG_INF("card preset %s, %d slots: kv-unified %s, gdn-replay %s, draft window %d (fit enforces %s VRAM margin)\n",
                    params.card_preset.c_str(), params.n_parallel,
                    params.kv_unified ? "on" : "off", params.gdn_replay ? "on" : "off",
                    params.speculative.draft.attn_window,
                    params.card_preset_headless ? "headless 500 MiB" : "headed 1024 MiB");
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_REPLICA && params.replicas == 0) {
            throw std::invalid_argument("--split-mode replica cannot be combined with --replicas off");
        }
    }

    {
        auto kv_explicit = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            return found != arg_to_options.end() &&
                (explicit_options.count(found->second.first) || found->second.first->has_value_from_env());
        };
        params.kv_cache_type_explicit = sys_flags.kv_cache_type_explicit ||
                kv_explicit("--cache-type-k") || kv_explicit("--cache-type-v") ||
                kv_explicit("--sjkvarn-bits-k") || kv_explicit("--sjkvarn-bits-v");
        if (!params.model.path.empty()) { // with explicit cache types it only notes what they turned off
            common_ink_kv44_default(params);
        }
        // Under -sm tensor, QSA layers sit on a Meta device and do not use single-card resident KV;
        // clear the implicit --kv-gpu-tokens default so -sm tensor runs cleanly out of the box.
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !params.kv_gpu_tokens_set) {
            params.kv_gpu_tokens = 0;
        }
    }

    // fork (DRAFTCAP, Jake 12-04: "cap the drafter window at 256K ctx by default for all models, and iterate from there";
    // replaces MULTI08-WIN0): when the MTP head drafts (the only drafter --spec-draft-window acts on; a draft file or
    // DSpark is not touched), the default --spec-draft-window = min(slot ctx, common_default_draft_window_cap(np, small_card)),
    // with no preset or a 24 GB preset (small-card presets: see the scope note below). A window equal to the slot ctx is full attention, kept as 0 (the full-attention draft paths, e.g. the
    // SJ-KVaRN draft cache, need 0). A slot ctx above the cap gives a capped attention window (with several unified slots
    // the ring is still sized to n_ctx, so it masks, it does not save memory); one slot on a SJ-KVaRN trunk keeps 0 there,
    // since the 4-bit SJ-KVaRN draft cache is smaller than a plain ring and does not take a window. So 24dense with
    // several slots no longer defaults to 4096; 4096 (Jake 12-04 floor) is the last step of the fit's step-down (65536,
    // 16384, 4096), taken when the larger draft KV cannot keep the context and margin (common_init logs each step); fit off
    // or skipped keeps the old window. The small-card presets keep 2048 / 20480 for now (scope note below). An explicit --spec-draft-window
    // (flag or env) wins. LLAMA_DRAFT_WINDOW_CAP=N sets the cap; =off / 0 / false / no (or the old LLAMA_PRESET_MU_WIN0=off)
    // = the pre-cap windows. A slot ctx of 0 (auto, chosen by the fit later) keeps the old window. Evidence: 24dense
    // 2 users x 100K +12.93% (window 4096 -> full, Taichi, 6/6 seeds, MERGESWEEP7) and HOME +10.28%.
    {
        auto win_given = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            return found != arg_to_options.end() &&
                (explicit_options.count(found->second.first) || found->second.first->has_value_from_env());
        };
        auto lower = [](const char * e) {
            std::string v = e ? e : "";
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            return v;
        };
        auto is_off = [](const std::string & v) { return v == "off" || v == "0" || v == "false" || v == "no"; };
        const std::string cap_env = lower(std::getenv("LLAMA_DRAFT_WINDOW_CAP"));
        const bool off = is_off(cap_env) || is_off(lower(std::getenv("LLAMA_PRESET_MU_WIN0")));
        const bool auto_slots = ctx_arg.ex == LLAMA_EXAMPLE_SERVER && params.n_parallel < 0;
        const int  n_parallel = auto_slots ? common_server_default_slots(params, ggml_defaults_legacy()) : params.n_parallel;
        const bool small_card_lt16 = common_is_small_card_preset_or_gpu(params);
        const bool card_16g_mu     = !small_card_lt16 && n_parallel > 1 && string_starts_with(params.card_preset, "16");
        const bool small_card_budget = small_card_lt16 || card_16g_mu;
        const bool cap_auto = cap_env.empty() || cap_env == "on" || cap_env == "true" || cap_env == "yes";
        const int  cap = cap_auto
                         ? (card_16g_mu
                                 ? std::max(4096, ((65536 / std::max(1, n_parallel)) / 1024) * 1024)
                                 : common_default_draft_window_cap(n_parallel, small_card_lt16))
                         : std::max(0, std::atoi(cap_env.c_str()));
        // Dense 24 GB multi-user (24dense, np >= 2): 96K budget at 2u (49152/slot; +3.0% 3-seed win at 100K) and
        // 64K nominal at 3+u (21504 / 16384 / 8192, floor 4096; peak at 4u 50K), without affecting Qwen 4 (qwen4exp) or DSpark (24ink).
        const int  dense_budget = n_parallel == 2 ? 98304 : 65536;
        const int  dense_mu_cap = (cap_auto && n_parallel >= 2 && string_starts_with(params.card_preset, "24dense"))
                         ? std::max(4096, ((dense_budget / n_parallel) / 1024) * 1024)
                         : cap;
        const bool kv_unified = auto_slots ? params.kv_unified_for_auto_slots() : params.kv_unified;
        const int  n_slot = params.n_ctx <= 0 ? 0 : params.n_ctx / (kv_unified ? 1 : std::max(1, n_parallel));
        const int  prev = params.speculative.draft.attn_window;
        const bool mtp_head = !params.speculative.has_dft() && std::any_of(params.speculative.types.begin(),
                params.speculative.types.end(), [](common_speculative_type t) {
                    return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
                });
        const bool sj_draft_ok = params.n_parallel == 1 && params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_v > 0;
        // Scope: 24 GB presets and non-preset runs use the full budget ladder; small-card presets (8/10/12 GB)
        // cap down uncapped windows (prev == 0, e.g. 8/10/12qwen4) without ever touching calibrated small-card
        // preset windows (e.g. 8dense 20480, 10/12dense 2048) unless an explicit LLAMA_DRAFT_WINDOW_CAP=N is lower.
        const bool small_preset_cap_down = small_card_budget && !params.card_preset.empty() &&
                (prev == 0 || (!cap_auto && cap > 0 && prev > cap));
        const bool card_ok = params.card_preset.empty() || string_starts_with(params.card_preset, "24") ||
                string_starts_with(params.card_preset, "16qwen4") || small_preset_cap_down;
        // fork (ELASTICMEM): keep the floor draft window for --spec-draft-window-max only when the paged MU elastic
        // pool is active on a single GPU. It needs a unified KV: auto -np is unified only with --kv-unified / --slot-ctx /
        // --kv-unified-per-slot (kv_unified_for_auto_slots), since auto slots split the context per slot by default.
        const bool mu_pool_on = n_parallel > 1 && kv_unified &&
                params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_v > 0 &&
                llama_elastic_kv_mu_enabled();
        auto is_single_gpu = [&]() -> bool {
            if (params.no_kv_offload || params.split_mode == LLAMA_SPLIT_MODE_TENSOR) { return false; }
            std::vector<ggml_backend_dev_t> devs;
            if (!params.devices.empty()) {
                for (ggml_backend_dev_t d : params.devices) { if (d != nullptr) { devs.push_back(d); } }
            } else {
                ggml_backend_load_all();
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_dev_t d = ggml_backend_dev_get(i);
                    if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                    ggml_backend_dev_props p; ggml_backend_dev_get_props(d, &p);
                    const bool dup = p.device_id != nullptr && std::any_of(devs.begin(), devs.end(), [&](ggml_backend_dev_t e) {
                        ggml_backend_dev_props ep; ggml_backend_dev_get_props(e, &ep);
                        return ep.device_id != nullptr && strcmp(p.device_id, ep.device_id) == 0;
                    });
                    if (!dup) { devs.push_back(d); }
                }
            }
            if (params.split_mode == LLAMA_SPLIT_MODE_NONE) {
                return params.main_gpu >= 0 && (size_t) params.main_gpu < devs.size() &&
                        ggml_backend_dev_type(devs[params.main_gpu]) == GGML_BACKEND_DEVICE_TYPE_GPU;
            }
            return devs.size() == 1 && ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        if (!win_given("--spec-draft-window") && !(win_given("--spec-draft-window-max") && mu_pool_on && is_single_gpu()) && !off && dense_mu_cap > 0 && n_slot > 0 && mtp_head && card_ok) {
            const bool force_cap_down = small_preset_cap_down && prev > dense_mu_cap;
            const int target = (!force_cap_down && (n_slot <= dense_mu_cap || sj_draft_ok)) ? 0 : dense_mu_cap;   // 0 = full attention (= the slot ctx)
            const int eff    = target == 0 ? n_slot : target;     // positions the target window keeps
            const int eff_prev = prev == 0 ? n_slot : std::min(prev, n_slot);
            if (target != prev && eff != eff_prev) {
                params.draft_window_ladder.clear();
                if (eff > eff_prev) {
                    // larger draft KV than before: the fit may step down to these, smallest last (the old window)
                    // floor 4096 (Jake 12-04: "a floor of 4,000 token lookback for the parallel prediction configuration")
                    const int floor_w = std::max(prev, 4096);  // eff > eff_prev implies prev > 0
                    for (int w : {65536, 16384}) {
                        if (w < eff && w > floor_w) {
                            params.draft_window_ladder.push_back(w);
                        }
                    }
                    params.draft_window_ladder.push_back(floor_w);
                }
                const std::string old_flag = " --spec-draft-window " + std::to_string(prev);
                const size_t pos = params.card_preset_flags.find(old_flag);
                if (pos != std::string::npos) {
                    params.card_preset_flags.replace(pos, old_flag.size(), " --spec-draft-window " + std::to_string(target));
                }
                LOG_INF("draft window %d -> %d (cap min(slot ctx %d, %d)%s; LLAMA_DRAFT_WINDOW_CAP=off keeps %d)\n",
                        prev, target, n_slot, dense_mu_cap, target == 0 ? " = full attention" : "", prev);
                params.speculative.draft.attn_window = target;
            }
        } else if ((off || !card_ok) && !win_given("--spec-draft-window") && mtp_head) {
            LOG_INF("draft window %d kept (%s)\n", prev, off ? "draft window cap off" : "small-card preset: the cap waits for the fit to count the draft KV");
        }
        // DSpark (24ink etc.) and an MTP head shipped as a draft file: the same cap. Their default is full attention, so the cap
        // only ever shrinks the draft KV when the slot ctx is above the per-slot budget cap: no step-down needed.
        // An explicit --spec-dspark-window wins.
        if (!off && cap > 0 && n_slot > cap && params.speculative.has_dft()) {
            const bool dspark = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();
            const bool mtp_file = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                    [](common_speculative_type t) {
                        return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
                    });
            // On 24 GB+ 1-user runs, keep full DSpark attention up through 262144 (e.g. 24ink -c 262144):
            // capping 262144 -> 249856 saves only ~48 MiB while turning on a sliding-window base ring
            // that disables device-side mask generation and doubles draft latency.
            const int dspark_min_slot = (cap_auto && !small_card_budget && n_parallel <= 1) ? std::max(cap, 262144) : cap;
            if (dspark && !win_given("--spec-dspark-window") && params.speculative.draft.dspark_window == 0 && n_slot > dspark_min_slot) {
                params.speculative.draft.dspark_window = cap;
                LOG_INF("DSpark draft window 0 -> %d (cap min(slot ctx %d, %d); LLAMA_DRAFT_WINDOW_CAP=off keeps full)\n", cap, n_slot, cap);
            }
            if (mtp_file) {
                params.speculative.draft.file_mtp_window = cap;
                LOG_INF("MTP draft file window full -> %d (cap min(slot ctx %d, %d); LLAMA_DRAFT_WINDOW_CAP=off keeps full)\n", cap, n_slot, cap);
            }
        }
    }

    // fork (INKUB): 24ink one slot joins the auto ub ceiling (the preset -ub 1024 -b 2048 become the 24 GB rule:
    // inkling2 ceiling 2048, ladder steps down when the rows do not fit). LLAMA_INK_UBAUTO=0 = fixed -ub 1024.
    // fork UBDEFAULT (Jake 11-22): with no -ub/-b (flag or env), common_init picks the ub ceiling from the card
    // (4096 on a 24 GB-class card); small-card presets keep their measured ceilings, and so does multi-user 24dense.
    {
        auto given = [&](const std::string & key) {
            auto found = arg_to_options.find(key);
            return found != arg_to_options.end() &&
                (explicit_options.count(found->second.first) || found->second.first->has_value_from_env());
        };
        // fork (UBALL, Jake 12-03): every card preset takes the auto path too (its peak cap, common_init);
        // --no-ub-auto (LLAMA_ARG_UB_AUTO=0) = the v0.8.0.1 rule: presets keep their fixed -ub/-b, while no preset and
        // one-slot 24dense keep the 24 GB UBDEFAULT ceiling (LLAMA_UBDEFAULT=0 turns that off too). LLAMA_INK_UBAUTO=0
        // (INKUB) still pins 24ink alone.
        const char * ink_ubauto = std::getenv("LLAMA_INK_UBAUTO");
        const bool v0801_auto = params.card_preset.empty() || (params.card_preset == "24dense" && params.n_parallel == 1);
        params.all_logits_tool = params.embedding || ctx_arg.ex == LLAMA_EXAMPLE_PERPLEXITY || ctx_arg.ex == LLAMA_EXAMPLE_IMATRIX;
        params.n_ubatch_fixed_why =
            given("--ubatch-size") || given("--batch-size") ? "-ub/-b given" :
            !params.ub_auto && !v0801_auto ? "--no-ub-auto" :
            params.card_preset == "24ink" && ink_ubauto && ink_ubauto[0] == '0' ? "LLAMA_INK_UBAUTO=0" :
            params.all_logits_tool ?
                "embedding/perplexity/imatrix" : "";
        params.n_ubatch_auto = params.n_ubatch_fixed_why.empty();
    }

    common_dflash_w78_default(params);

    // Validate per-preset multi-user bounds: 24dense (any >= 1), 24ink-mu4 and 12/16 GB dense/qwen4 (-np 1..4),
    // smaller 8-10 GB / small ink presets (-np 1 only).
    if (!params.card_preset.empty()) {
        int32_t max_np = 1;
        const bool supports_mu = common_card_preset_supports_multiuser(params.card_preset, &max_np);
        if (!supports_mu && params.n_parallel != 1) {
            throw std::invalid_argument(params.card_preset == "24ink"
                    ? "24ink is one slot (--parallel 1); for 2 to 4 users use -np 2..4 (24ink-mu4 settings); for more, drop the preset and set -c"
                    : "small-card presets require --parallel 1 (one request at a time); multi-user is supported on 12/16dense, 12/16qwen4, and 24 GB presets");
        }
        if (supports_mu && max_np > 0 && (params.n_parallel < 1 || params.n_parallel > max_np)) {
            throw std::invalid_argument(params.card_preset == "24ink-mu4"
                    ? "24ink-mu4 sizes 4 slots (-np 1..4); for more users lower -c and drop the preset"
                    : string_format("%s supports -np 1..%d; for more users lower -c and drop the preset",
                            params.card_preset.c_str(), max_np));
        }
    }
    // fork (CONCFIX): a card preset runs one slot unless -np is given, so a second request waits for the first. Say so at
    // start, with the flag that gives several users, so "requests do not run at the same time" is not a silent default.
    if (ctx_arg.ex == LLAMA_EXAMPLE_SERVER && !params.card_preset.empty() && params.n_parallel == 1) {
        LOG_INF("card preset %s: 1 slot, requests run one at a time (the next waits for the current one); %s\n",
                params.card_preset.c_str(), common_card_preset_multiuser_hint(params.card_preset).c_str());
    }

    // an explicit --moe-cache off wins over every MoE cache size given at the same or a lower layer (--moe-cache-mib N,
    // --moe-cache-dev-mib, --moe-cache-slots, --moe-cache-draft-mib / their LLAMA_ARG_ env vars): config.ini < environment
    // < command line, as for every other option, so a size on the command line beats an off from the environment or the
    // config file (then the pre-existing behaviour stays: mode off for the scheduler cache, the sized cache is built).
    // The drafter cache is skipped in common_moe_cache_effective_size (used by common_context_params_to_llama).
    // main and draft sizes are judged apart: a lower-layer off still wins over a main size from the same or a lower layer
    // even when a higher layer asks for a draft cache, and the other way round. Router mode: models.ini options and
    // router command-line flags reach each child process as command-line flags (layer 2); the router's environment is inherited.
    if (params.moe_cache.off_layer >= 0) {
        params.moe_cache.user_off       = params.moe_cache.size_layer  <= params.moe_cache.off_layer;
        params.moe_cache.user_off_draft = params.moe_cache.draft_layer <= params.moe_cache.off_layer;
        if (!params.moe_cache.user_off && params.moe_cache.size_layer >= 0) {
            LOG_INF("%s: --moe-cache off came from a lower layer than an explicit MoE cache size: the size is kept\n", __func__);
        }
        if (!params.moe_cache.user_off_draft) {
            LOG_INF("%s: --moe-cache off came from a lower layer than --moe-cache-draft-mib: the draft cache is kept\n", __func__);
        }
        const char * draft = getenv("LLAMA_MOE_CACHE_DRAFT_MIB");
        if (params.moe_cache.user_off) {
            if (params.moe_cache_size != 0 && params.moe_cache_size != SIZE_MAX) {
                LOG_WRN("%s: --moe-cache off wins over the requested MoE cache size "
                        "(--moe-cache-mib / --moe-cache-dev-mib / --moe-cache-slots); the cache stays off\n", __func__);
            }
            params.moe_cache_size = SIZE_MAX;
        }
        if (params.moe_cache.user_off_draft && draft && atoll(draft) > 0) {
            LOG_WRN("%s: --moe-cache off wins over --moe-cache-draft-mib %s; the draft model gets no MoE cache\n", __func__, draft);
        }
    }

    if (params.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON && !params.no_extra_bufts) {
        LOG_INF("explicit MoE cache mode disables weight repacking\n");
        params.no_extra_bufts = true;
    }

    postprocess_cpu_params(params.cpuparams,       nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    postprocess_cpu_params(params.speculative.draft.cpuparams,       &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams_batch, &params.cpuparams_batch);

    // default the mmproj device to the global device selection if not set explicitly with -mmdev
    if (params.mmproj_use_gpu && params.mmproj_device == nullptr && !params.devices.empty()) {
        params.mmproj_device = params.devices.front();
        params.mmproj_use_gpu = params.mmproj_device != nullptr;
    }

    if (params.prompt_cache_all && (params.interactive || params.interactive_first)) {
        throw std::invalid_argument("error: --prompt-cache-all not supported in interactive mode yet\n");
    }

    if (common_chat_upstream_enabled() && params.sampling.ignore_eos && !common_grammar_value(params.sampling.grammar).empty()) {
        throw std::invalid_argument("error: --ignore-eos is not supported with --grammar or --json-schema\n");
    }

    const bool skip_model_download =
        // server will call common_params_handle_models() later, so we skip it here
        ctx_arg.ex == LLAMA_EXAMPLE_SERVER ||
        // download calls common_params_handle_models() itself and prints the paths
        ctx_arg.ex == LLAMA_EXAMPLE_DOWNLOAD ||
        // export_graph_ops loads only metadata
        ctx_arg.ex == LLAMA_EXAMPLE_EXPORT_GRAPH_OPS;

    if (!skip_model_download) {
        // handle model and download
        common_models_handler handler = common_models_handler_init(params, ctx_arg.ex);
        common_models_handler_apply(handler, params);

        // model is required (except for server)
        // TODO @ngxson : maybe show a list of available models in CLI in this case
        bool can_skip_model = params.usage || params.completion || !params.server_base.empty();
        if (!can_skip_model && params.model.path.empty()) {
            throw std::invalid_argument("error: --model or -hf is required\n");
        }
    }

    if (params.escape) {
        string_process_escapes(params.prompt);
        string_process_escapes(params.input_prefix);
        string_process_escapes(params.input_suffix);
        for (auto & antiprompt : params.antiprompt) {
            string_process_escapes(antiprompt);
        }
        for (auto & seq_breaker : params.sampling.dry_sequence_breakers) {
            string_process_escapes(seq_breaker);
        }
    }

    if (!params.kv_overrides.empty()) {
        params.kv_overrides.emplace_back();
        params.kv_overrides.back().key[0] = 0;
    }

    const bool mcp_enabled = !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty();
    if ((!params.server_tools.empty() || mcp_enabled || params.ui_mcp_proxy) && !params.cors_origins_explicit) {
        LOG_WRN("server tools, MCP servers or MCP proxy are enabled, using localhost as default CORS origin (change via --cors-origins)\n");
        params.cors_origins = "localhost";
    }

    if (params.n_cpu_moe_auto && (params.n_cpu_moe_set || !params.tensor_buft_overrides.empty())) {
        throw std::invalid_argument("--n-cpu-moe auto cannot be combined with -ot/--cpu-moe/--n-cpu-moe N");
    }

    // pad tensor_buft_overrides for llama_params_fit:
    const size_t ntbo = llama_max_tensor_buft_overrides();
    while (params.tensor_buft_overrides.size() < ntbo) {
        params.tensor_buft_overrides.push_back({nullptr, nullptr});
    }

    if (!params.speculative.draft.tensor_buft_overrides.empty()) {
        params.speculative.draft.tensor_buft_overrides.push_back({nullptr, nullptr});
    }

    if (!params.chat_template.empty() && !common_chat_verify_template(params.chat_template, params.use_jinja)) {
        throw std::runtime_error(string_format(
            "error: the supplied chat template is not supported: %s%s\n",
            params.chat_template.c_str(),
            params.use_jinja ? "" : "\nnote: llama.cpp was started without --jinja, we only support commonly used templates"
        ));
    }

    // if the preserve_reasoning kwarg was not specified explicitly, enable it by default
    if (!params.default_template_kwargs.count("preserve_reasoning")) {
        params.default_template_kwargs["preserve_reasoning"] = "true";
    }

    };
    if (today) {
        const common_params chosen = params;
        const std::string chosen_card = card_name;
        params = *today;
        card_name.clear();
        finish();
        *today = params;
        params = chosen;
        card_name = chosen_card;
    }
    finish();
    params.card_preset_today = today;

    return true;
}

static void common_params_print_usage(common_params_context & ctx_arg) {
    auto print_options = [](std::vector<common_arg *> & options) {
        for (common_arg * opt : options) {
            if (!opt->help.empty()) { printf("%s", opt->to_string().c_str()); }
        }
    };

    std::vector<common_arg *> common_options;
    std::vector<common_arg *> sampling_options;
    std::vector<common_arg *> spec_options;
    std::vector<common_arg *> specific_options;
    for (auto & opt : ctx_arg.options) {
        // in case multiple LLAMA_EXAMPLE_* are set, we prioritize the LLAMA_EXAMPLE_* matching current example
        if (opt.is_sampling) {
            sampling_options.push_back(&opt);
        } else if (opt.is_spec) {
            spec_options.push_back(&opt);
        } else if (opt.in_example(ctx_arg.ex)) {
            specific_options.push_back(&opt);
        } else {
            common_options.push_back(&opt);
        }
    }
    bool first = true;
    auto print_section = [&](const char * header, std::vector<common_arg *> & options) {
        if (options.empty()) {
            return;
        }
        printf("%s----- %s -----\n\n", first ? "" : "\n\n", header);
        first = false;
        print_options(options);
    };
    print_section("common params",           common_options);
    print_section("sampling params",         sampling_options);
    print_section("speculative params",      spec_options);
    print_section("example-specific params", specific_options);
}

static void common_params_print_completion(common_params_context & ctx_arg) {
    std::vector<common_arg *> common_options;
    std::vector<common_arg *> sampling_options;
    std::vector<common_arg *> spec_options;
    std::vector<common_arg *> specific_options;

    for (auto & opt : ctx_arg.options) {
        if (opt.is_sampling) {
            sampling_options.push_back(&opt);
        } else if (opt.is_spec) {
            spec_options.push_back(&opt);
        } else if (opt.in_example(ctx_arg.ex)) {
            specific_options.push_back(&opt);
        } else {
            common_options.push_back(&opt);
        }
    }

    printf("_llama_completions() {\n");
    printf("    local cur prev opts\n");
    printf("    COMPREPLY=()\n");
    printf("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n");
    printf("    prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n\n");

    printf("    opts=\"");
    auto print_options = [](const std::vector<common_arg *> & options) {
        for (const common_arg * opt : options) {
            if (opt->help.empty()) { continue; }
            for (const char * arg : opt->args) {
                printf("%s ", arg);
            }
        }
    };

    print_options(common_options);
    print_options(sampling_options);
    print_options(spec_options);
    print_options(specific_options);
    printf("\"\n\n");

    printf("    case \"$prev\" in\n");
    printf("        --model|-m)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.gguf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        --grammar-file)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.gbnf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        --chat-template-file)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.jinja' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        *)\n");
    printf("            COMPREPLY=( $(compgen -W \"${opts}\" -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("    esac\n");
    printf("}\n\n");

    std::set<std::string> executables = {
        "llama-batched",
        "llama-batched-bench",
        "llama-bench",
        "llama-cli",
        "llama-completion",
        "llama-convert-llama2c-to-ggml",
        "llama-cvector-generator",
        "llama-debug",
        "llama-diffusion-cli",
        "llama-embedding",
        "llama-eval-callback",
        "llama-export-lora",
        "llama-finetune",
        "llama-fit-params",
        "llama-gemma3-cli",
        "llama-gen-docs",
        "llama-gguf",
        "llama-gguf-hash",
        "llama-gguf-split",
        "llama-idle",
        "llama-imatrix",
        "llama-llava-cli",
        "llama-lookahead",
        "llama-lookup",
        "llama-lookup-create",
        "llama-lookup-merge",
        "llama-lookup-stats",
        "llama-minicpmv-cli",
        "llama-mtmd-cli",
        "llama-parallel",
        "llama-passkey",
        "llama-perplexity",
        "llama-q8dot",
        "llama-quantize",
        "llama-qwen2vl-cli",
        "llama-retrieval",
        "llama-save-load-state",
        "llama-server",
        "llama-simple",
        "llama-simple-chat",
        "llama-speculative",
        "llama-speculative-simple",
        "llama-tokenize",
        "llama-tts",
        "llama-vdot"
    };

    for (const auto& exe : executables) {
        printf("complete -F _llama_completions %s\n", exe.c_str());
    }
}

static std::vector<ggml_backend_dev_t> parse_device_list(const std::string & value) {
    std::vector<ggml_backend_dev_t> devices;
    auto dev_names = string_split<std::string>(value, ',');
    if (dev_names.empty()) {
        throw std::invalid_argument("no devices specified");
    }
    if (dev_names.size() == 1 && dev_names[0] == "none") {
        devices.push_back(nullptr);
    } else {
        ggml_backend_load_all();
        for (const auto & device : dev_names) {
            auto * dev = ggml_backend_dev_by_name(device.c_str());
            if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                throw std::invalid_argument(string_format("invalid device: %s", device.c_str()));
            }
            devices.push_back(dev);
        }
        devices.push_back(nullptr);
    }
    return devices;
}

void common_print_available_devices() {
    constexpr size_t MiB = 1024 * 1024;
    std::vector<ggml_backend_dev_t> devices;

    ggml_backend_load_all();

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            devices.push_back(dev);
        }
    }
    printf("Available devices:\n");

    if (devices.empty()) {
        printf("  (none)\n");
        return;
    }
    for (auto * dev : devices) {
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / MiB, free / MiB);
    }
}

static void add_rpc_devices(const std::string & servers) {
    auto rpc_servers = string_split<std::string>(servers, ',');
    if (rpc_servers.empty()) {
        throw std::invalid_argument("no RPC servers specified");
    }
    ggml_backend_load_all();
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (!rpc_reg) {
        throw std::invalid_argument("failed to find RPC backend");
    }
    typedef ggml_backend_reg_t (*ggml_backend_rpc_add_server_t)(const char * endpoint);
    ggml_backend_rpc_add_server_t ggml_backend_rpc_add_server_fn = (ggml_backend_rpc_add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (!ggml_backend_rpc_add_server_fn) {
        throw std::invalid_argument("failed to find RPC add server function");
    }
    for (const auto & server : rpc_servers) {
        auto reg = ggml_backend_rpc_add_server_fn(server.c_str());
        ggml_backend_register(reg);
    }
}

bool common_params_to_map(int argc, char ** argv, llama_example ex, std::map<common_arg, std::string> & out_map) {
    common_params dummy_params;
    common_params_context ctx_arg = common_params_parser_init(dummy_params, ex, nullptr);

    std::unordered_map<std::string, common_arg *> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = &opt;
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = &opt;
        }
    }

    // TODO @ngxson : find a way to deduplicate this code

    // handle command line arguments
    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    std::set<std::string> seen_args;

    for (int i = 1; i < argc; i++) {
        const std::string arg_prefix = "--";

        std::string arg = argv[i];
        if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
            std::replace(arg.begin(), arg.end(), '_', '-');
        }
        if (arg_to_options.find(arg) == arg_to_options.end()) {
            throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
        }
        if (!seen_args.insert(arg).second) {
            const bool skip = (arg == "--spec-type");

            if (!skip) {
                LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
            }
        }
        auto opt = *arg_to_options[arg];
        std::string val;
        if (opt.value_hint == nullptr && opt.value_hint_2 == nullptr) {
            // bool arg (need to reverse the meaning for negative args)
            bool is_neg = std::find(opt.args_neg.begin(), opt.args_neg.end(), arg) != opt.args_neg.end();
            val = is_neg ? "0" : "1";
        }
        if (opt.value_hint != nullptr) {
            // arg with single value
            if (opt.value_optional_default && (i + 1 == argc || argv[i + 1][0] == '-')) {
                val = opt.value_optional_default;
            } else {
                check_arg(i);
                val = argv[++i];
            }
        }
        if (opt.value_hint_2 != nullptr) {
            // TODO: support arg with 2 values
            throw std::invalid_argument("error: argument with 2 values is not yet supported\n");
        }
        out_map[opt] = val;
    }

    return true;
}

static void common_tensor_split_aux_stream_guard(bool tensor);

// --spec-type draft-self: adapter file, draft length and slot count
static void common_params_resolve_selfdraft(common_params & params) {
    auto & spec = params.speculative;
    if (!spec.uses_selfdraft()) {
        return;
    }
    for (const auto type : spec.types) {
        if (type >= COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE && type <= COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            throw std::invalid_argument("error: --spec-type draft-self cannot be combined with " + common_speculative_type_to_str(type));
        }
    }
    if (spec.selfdraft.adapter.empty()) {
        spec.selfdraft.adapter = spec.draft.mparams.path;
    }
    spec.draft.mparams = {}; // there is no draft model
    if (spec.selfdraft.adapter.empty()) {
        throw std::invalid_argument("error: --spec-type draft-self needs --spec-selfdraft-adapter FNAME");
    }
    if (!params.lora_adapters.empty()) {
        throw std::invalid_argument("error: --spec-type draft-self cannot be combined with --lora, merge the LoRA into the model first");
    }
    if (params.n_parallel > 1) {
        throw std::invalid_argument("error: --spec-type draft-self runs one slot only, use -np 1");
    }
    params.n_parallel = 1;

    if (!(spec.user_set & COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX)) {
        spec.draft.n_max = common_params_speculative_selfdraft::N_MAX_DEFAULT;
    } else if (spec.draft.n_max < 1 || spec.draft.n_max > common_params_speculative_selfdraft::N_MAX_LIMIT) {
        throw std::invalid_argument(string_format("error: --spec-draft-n-max must be in [1, %d] with --spec-type draft-self",
                common_params_speculative_selfdraft::N_MAX_LIMIT));
    }
}

bool common_params_parse(int argc, char ** argv, common_params & params, llama_example ex_kind, void(*print_usage)(int, char **)) {
    auto ctx_arg = common_params_parser_init(params, ex_kind, print_usage);
    const common_params params_org = ctx_arg.params; // the example can modify the default params

    const std::vector<std::string> launch_env = common_small_moe_environment(); // before parsing changes it

    try {
        if (!common_params_parse_ex(argc, argv, ctx_arg, launch_env)) {
            ctx_arg.params = params_org;
            return false;
        }
        // final say on the -sm tensor aux-stream guard (also covers a child that inherited it and runs without -sm)
        common_tensor_split_aux_stream_guard(params.split_mode == LLAMA_SPLIT_MODE_TENSOR);
        // Detailed settings win over the preset in either argument order.
        if (params.moe_cache.skip_preset >= 0) {
            const bool on = params.moe_cache.skip_preset != 0;
            if (!params.moe_cache.skip_budget_explicit) { params.moe_cache.skip_budget = on ? 0.15f : 0.0f; }
            if (params.moe_cache.skip_rank_floor < 0) { params.moe_cache.skip_rank_floor = on ? 5 : 0; }
            if (!on || !params.moe_cache.skip_tail_explicit) { params.moe_cache.skip_tail = 0; }
        }
        if (ctx_arg.params.usage) {
            common_params_print_usage(ctx_arg);
            if (ctx_arg.print_usage) {
                ctx_arg.print_usage(argc, argv);
            }
            common_log_flush(common_log_main());
            exit(0);
        }
        if (ctx_arg.params.completion) {
            common_params_print_completion(ctx_arg);
            exit(0);
        }

        auto defaults = [](common_params & params) {
        bool adaptive_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
        common_speculative_apply_mtp_sampling_default(params);
        const bool any_mtp = adaptive_mtp || std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
        // mb-MTP with no depth flags: adaptive depth 3..5 (as --spec-type draft-mtp-adaptive --spec-draft-n-min-adaptive 3
        // --spec-draft-n-max 5); an explicit --spec-draft-n-max or --spec-draft-n-min-adaptive keeps the user's depth
        if (any_mtp && params.sampling.spec_lossy &&
                !(params.speculative.user_set & (COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX | COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE))) {
            std::replace(params.speculative.types.begin(), params.speculative.types.end(),
                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);
            adaptive_mtp = true;
            params.speculative.draft.n_max          = 5;
            params.speculative.draft.n_min_adaptive = 3;
        }
        // INKSPEC2: mb + depth 4 by default with the Inkling DSpark drafter (see spec-defaults.cpp)
        common_speculative_apply_dspark_default(params);
        if (adaptive_mtp && (params.speculative.draft.n_min_adaptive < 1 || params.speculative.draft.n_min_adaptive > params.speculative.draft.n_max)) {
            throw std::invalid_argument("error: --spec-draft-n-min-adaptive must be in [1, --spec-draft-n-max]");
        }
        if (params.speculative.draft.depth_policy == "cdepth" && !adaptive_mtp) {
            throw std::invalid_argument("error: --spec-depth-policy cdepth needs --spec-type draft-mtp-adaptive");
        }
        common_params_resolve_selfdraft(params);
        params.lr.init();
        };
        defaults(ctx_arg.params);
        if (ctx_arg.params.card_preset_today) {
            defaults(*ctx_arg.params.card_preset_today);
        }
    } catch (const std::invalid_argument & ex) {
        // --preset auto is a suggestion: what it cannot go with starts without a preset (an error of the user's own
        // shows again there)
        if (ctx_arg.params.card_preset_from_auto) {
            LOG_WRN("--preset auto: %s: starting without a preset\n", ex.what());
            common_params plain = params_org;
            plain.card_preset_no_auto = true;
            const bool ok = common_params_parse(argc, argv, plain, ctx_arg.ex, print_usage);
            ctx_arg.params = ok ? plain : params_org;
            return ok;
        }
        fprintf(stderr, "%s\n", ex.what());
        ctx_arg.params = params_org;
        return false;
    } catch (std::exception & ex) {
        fprintf(stderr, "%s\n", ex.what());
        exit(1); // for other exceptions, we exit with status code 1
    }

    // a preset nobody named has today's parameters beside it, for common_init_from_params
    if (ctx_arg.params.card_preset_plain_start) {
        LOG_INF("small card: using the %s preset's settings (LLAMA_SMALL_CARD_MOE_PRESET=0 = off):%s\n",
                ctx_arg.params.card_preset.c_str(), ctx_arg.params.card_preset_flags.c_str());
        // noted here: the caller may set the preset's environment before the load decides
        ctx_arg.params.card_preset_env_added.clear();
        for (const auto & kv : common_card_preset_get(ctx_arg.params.card_preset, ctx_arg.params.card_preset_headless).env) {
            const std::string prefix = kv.first + "=";
            if (std::none_of(launch_env.begin(), launch_env.end(),
                    [&](const std::string & e) { return e.compare(0, prefix.size(), prefix) == 0; })) {
                ctx_arg.params.card_preset_env_added.push_back(kv.first);
            }
        }
    }

    return true;
}

static std::string list_builtin_chat_templates() {
    std::vector<const char *> supported_tmpl;
    int32_t res = llama_chat_builtin_templates(nullptr, 0);
    supported_tmpl.resize(res);
    res = llama_chat_builtin_templates(supported_tmpl.data(), supported_tmpl.size());
    std::ostringstream msg;
    for (auto & tmpl : supported_tmpl) {
        msg << tmpl << (&tmpl == &supported_tmpl.back() ? "" : ", ");
    }
    return msg.str();
}

bool common_arg_utils::is_truthy(const std::string & value) {
    return value == "on" || value == "enabled" || value == "true" || value == "1";
}

bool common_arg_utils::is_falsey(const std::string & value) {
    return value == "off" || value == "disabled" || value == "false" || value == "0";
}

bool common_arg_utils::is_autoy(const std::string & value) {
    return value == "auto" || value == "-1";
}

// Simple CSV parser that handles quoted fields and escaped quotes
// example:
//    input:  value1,"value, with, commas","value with ""escaped"" quotes",value4
//    output: [value1] [value, with, commas] [value with "escaped" quotes] [value4]
static std::vector<std::string> parse_csv_row(const std::string& input) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;

    for (size_t i = 0; i < input.length(); ++i) {
        char ch = input[i];

        if (ch == '"') {
            if (!in_quotes) {
                // start of quoted field (only valid if at beginning of field)
                if (!field.empty()) {
                    // quote appeared in middle of unquoted field, treat as literal
                    field += '"';
                } else {
                    in_quotes = true; // start
                }
            } else {
                if (i + 1 < input.length() && input[i + 1] == '"') {
                    // escaped quote: ""
                    field += '"';
                    ++i; // skip the next quote
                } else {
                    in_quotes = false; // end
                }
            }
        } else if (ch == ',') {
            if (in_quotes) {
                field += ',';
            } else {
                fields.push_back(std::move(field));
                field.clear();
            }
        } else {
            field += ch;
        }
    }

    // Add the last field
    fields.push_back(std::move(field));

    return fields;
}

// keep the CUDA Q4 aux stream off under -sm tensor unless the user set it (non-empty). Runs after the -sm handler and
// once more after all arguments are parsed (before any backend work). LLAMA_TSPLIT_AUX_GUARD=1 marks a value this guard
// set, so a child process that inherits it (router mode) and runs without -sm tensor gets the default back.
static void common_tensor_split_aux_stream_guard(bool tensor) {
    static bool set_by_us = false;
    const char * e = getenv("GGML_CUDA_Q4_AUX_STREAM");
    const char * g = getenv("LLAMA_TSPLIT_AUX_GUARD");
    if (!set_by_us && g && strcmp(g, "1") == 0 && e && strcmp(e, "0") == 0) {
        set_by_us = true;  // inherited from a parent's guard, not a user setting
    }
    if (tensor && !set_by_us && (e == nullptr || *e == '\0')) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_Q4_AUX_STREAM", "0");
        _putenv_s("LLAMA_TSPLIT_AUX_GUARD", "1");
#else
        setenv("GGML_CUDA_Q4_AUX_STREAM", "0", 1);
        setenv("LLAMA_TSPLIT_AUX_GUARD", "1", 1);
#endif
        set_by_us = true;
    } else if (!tensor && set_by_us) {  // a later -sm, or a child without -sm tensor, gets the default back
#ifdef _WIN32
        _putenv_s("GGML_CUDA_Q4_AUX_STREAM", "");
        _putenv_s("LLAMA_TSPLIT_AUX_GUARD", "");
#else
        unsetenv("GGML_CUDA_Q4_AUX_STREAM");
        unsetenv("LLAMA_TSPLIT_AUX_GUARD");
#endif
        set_by_us = false;
    }
}

common_params_context common_params_parser_init(common_params & params, llama_example ex, void(*print_usage)(int, char **)) {
    // per-example default params
    // we define here to make sure it's included in llama-gen-docs
    if (ex == LLAMA_EXAMPLE_COMPLETION) {
        params.use_jinja = false;   // disable jinja by default
    } else if (ex == LLAMA_EXAMPLE_MTMD) {
        params.use_jinja = false;   // disable jinja by default
        params.sampling.temp = 0.2; // lower temp by default for better quality
    } else if (ex == LLAMA_EXAMPLE_SERVER) {
        params.n_parallel = -1;     // auto by default
        // fork: LLAMA_LAUNCHER_FIT_RAM=1 (unset = off; set by the Flash-Next launcher only with FLASH_NEXT_FIT_RAM=1):
        // budget host RAM without device auto-fit. =0 turns both off. Applied before config, environment and CLI
        // options, so an explicit --fit / LLAMA_ARG_FIT still wins.
        const std::string fit_ram = common_get_env("LLAMA_LAUNCHER_FIT_RAM");
        if (fit_ram == "0" || fit_ram == "1") {
            params.fit_params   = false;
            params.fit_ram_only = fit_ram == "1";
        }
    } else if (ex == LLAMA_EXAMPLE_TOKENIZE) {
        params.parse_special = true; // parse special tokens by default, like the old tokenize tool
    } else if (ex == LLAMA_EXAMPLE_TTS) {
        params.out_file = "output.wav";
        params.sampling.penalty_repeat = 1.05f;
        params.sampling.penalty_last_n = -1;
    }

    params.use_color = tty_can_use_colors();

    common_params_context ctx_arg(params);
    ctx_arg.print_usage = print_usage;
    ctx_arg.ex          = ex;

    std::string sampler_type_chars;
    std::string sampler_type_names;
    for (const auto & sampler : params.sampling.samplers) {
        sampler_type_chars += common_sampler_type_to_chr(sampler);
        sampler_type_names += common_sampler_type_to_str(sampler) + ";";
    }
    if (!sampler_type_names.empty()) {
        sampler_type_names.pop_back(); // remove last semicolon
    }

    /**
     * filter options by example
     * rules:
     * - all examples inherit options from LLAMA_EXAMPLE_COMMON
     * - if LLAMA_EXAMPLE_* is set (other than COMMON), we only show the option in the corresponding example
     * - if both {LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_*,} are set, we will prioritize the LLAMA_EXAMPLE_* matching current example
     */
    auto add_opt = [&](common_arg arg) {
        // download only exposes the handful of args explicitly tagged for it
        const bool inherit_common = ex != LLAMA_EXAMPLE_DOWNLOAD;
        if ((arg.in_example(ex) || (inherit_common && arg.in_example(LLAMA_EXAMPLE_COMMON))) && !arg.is_exclude(ex)) {
            ctx_arg.options.push_back(std::move(arg));
        }
    };

    add_opt(common_arg(
        {"-h", "--help", "--usage"},
        "print usage and exit",
        [](common_params & params) {
            params.usage = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--version"},
        "show version and build info",
        [](common_params &) {
            llama_print_build_info(llama_version());
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"-cl", "--cache-list"},
        "show list of models in cache",
        [](common_params &) {
            auto models = common_list_cached_models();
            printf("number of models in cache: %zu\n", models.size());
            for (size_t i = 0; i < models.size(); i++) {
                printf("%4zu. %s\n", i + 1, models[i].to_string().c_str());
            }
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"--completion-bash"},
        "print source-able bash completion script for llama.cpp",
        [](common_params & params) {
            params.completion = true;
        }
    ));
    add_opt(common_arg(
        {"--server-base"}, "URL",
        string_format("connect to this server instead of starting a new one, example: 'http://localhost:9931' (default: none)"),
        [](common_params & params, const std::string & value) {
            params.server_base = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--verbose-prompt"},
        string_format("print a verbose prompt before generation (default: %s)", params.verbose_prompt ? "true" : "false"),
        [](common_params & params) {
            params.verbose_prompt = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--display-prompt"},
        {"--no-display-prompt"},
        string_format("whether to print prompt at generation (default: %s)", params.display_prompt ? "true" : "false"),
        [](common_params & params, bool value) {
            params.display_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-co", "--color"}, "[on|off|auto]",
        "Colorize output to distinguish prompt and user input from generations ('on', 'off', or 'auto', default: 'auto')\n"
        "'auto' enables colors when output is to a terminal",
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.use_color = true;
            } else if (is_falsey(value)) {
                params.use_color = false;
            } else if (is_autoy(value)) {
                params.use_color = tty_can_use_colors();
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --color: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP}));
    add_opt(common_arg(
        {"-t", "--threads"}, "N",
        string_format("number of CPU threads to use during generation (default: %d)", params.cpuparams.n_threads),
        [](common_params & params, int value) {
            params.cpuparams.n_threads = value;
            if (params.cpuparams.n_threads <= 0) {
                params.cpuparams.n_threads = std::thread::hardware_concurrency();
            }
        }
    ).set_env("LLAMA_ARG_THREADS"));
    add_opt(common_arg(
        {"-tb", "--threads-batch"}, "N",
        "number of threads to use during batch and prompt processing (default: same as --threads)",
        [](common_params & params, int value) {
            params.cpuparams_batch.n_threads = value;
            if (params.cpuparams_batch.n_threads <= 0) {
                params.cpuparams_batch.n_threads = std::thread::hardware_concurrency();
            }
        }
    ));
    add_opt(common_arg(
        {"-C", "--cpu-mask"}, "M",
        "CPU affinity mask: arbitrarily long hex. Complements cpu-range (default: \"\")",
        [](common_params & params, const std::string & mask) {
            params.cpuparams.mask_valid = true;
            if (!parse_cpu_mask(mask, params.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ));
    add_opt(common_arg(
        {"-Cr", "--cpu-range"}, "lo-hi",
        "range of CPUs for affinity. Complements --cpu-mask",
        [](common_params & params, const std::string & range) {
            params.cpuparams.mask_valid = true;
            if (!parse_cpu_range(range, params.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ));
    add_opt(common_arg(
        {"--cpu-strict"}, "<0|1>",
        string_format("use strict CPU placement (default: %u)\n", (unsigned) params.cpuparams.strict_cpu),
        [](common_params & params, const std::string & value) {
            params.cpuparams.strict_cpu = std::stoul(value);
        }
    ));
    add_opt(common_arg(
        {"--prio"}, "N",
        string_format("set process/thread priority : low(-1), normal(0), medium(1), high(2), realtime(3) (default: %d)\n", params.cpuparams.priority),
        [](common_params & params, int prio) {
            if (prio < GGML_SCHED_PRIO_LOW || prio > GGML_SCHED_PRIO_REALTIME) {
                throw std::invalid_argument("invalid value");
            }
            params.cpuparams.priority = (enum ggml_sched_priority) prio;
        }
    ));
    add_opt(common_arg(
        {"--poll"}, "<0...100>",
        string_format("use polling level to wait for work (0 - no polling, default: %u)\n", (unsigned) params.cpuparams.poll),
        [](common_params & params, const std::string & value) {
            params.cpuparams.poll = std::stoul(value);
        }
    ));
    add_opt(common_arg(
        {"-Cb", "--cpu-mask-batch"}, "M",
        "CPU affinity mask: arbitrarily long hex. Complements cpu-range-batch (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_mask(mask, params.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ));
    add_opt(common_arg(
        {"-Crb", "--cpu-range-batch"}, "lo-hi",
        "ranges of CPUs for affinity. Complements --cpu-mask-batch",
        [](common_params & params, const std::string & range) {
            params.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_range(range, params.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ));
    add_opt(common_arg(
        {"--cpu-strict-batch"}, "<0|1>",
        "use strict CPU placement (default: same as --cpu-strict)",
        [](common_params & params, int value) {
            params.cpuparams_batch.strict_cpu = value;
        }
    ));
    add_opt(common_arg(
        {"--prio-batch"}, "N",
        string_format("set process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.cpuparams_batch.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.cpuparams_batch.priority = (enum ggml_sched_priority) prio;
        }
    ));
    add_opt(common_arg(
        {"--poll-batch"}, "<0|1>",
        "use polling to wait for work (default: same as --poll)",
        [](common_params & params, int value) {
            params.cpuparams_batch.poll = value;
        }
    ));
    add_opt(common_arg(
        {"-lcs", "--lookup-cache-static"}, "FNAME",
        "path to static lookup cache to use for lookup decoding (not updated by generation)",
        [](common_params & params, const std::string & value) {
            params.speculative.ngram_cache.lookup_cache_static = value;
        }
    ).set_examples({LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-lcd", "--lookup-cache-dynamic"}, "FNAME",
        "path to dynamic lookup cache to use for lookup decoding (updated by generation)",
        [](common_params & params, const std::string & value) {
            params.speculative.ngram_cache.lookup_cache_dynamic = value;
        }
    ).set_examples({LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--lookup-cache-dynamic-save"},
        string_format("write the dynamic lookup cache back to the file given by --lookup-cache-dynamic, so lookup decoding starts warm on the next run; the file then contains n-grams of the served conversations (default: %s)", params.speculative.ngram_cache.save_dynamic ? "true" : "false"),
        [](common_params & params) {
            params.speculative.ngram_cache.save_dynamic = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--lookup-cache-dynamic-save-interval"}, "N",
        string_format("seconds between checkpoints of the dynamic lookup cache, written in the background, 0 = only at shutdown (default: %d)", params.speculative.ngram_cache.save_dynamic_interval),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("lookup cache save interval must be >= 0");
            }
            params.speculative.ngram_cache.save_dynamic_interval = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--lookup-cache-dynamic-max-ngrams"}, "N",
        string_format("maximum n-gram keys learned in the live dynamic lookup cache and kept when saving; full caches still update existing keys, saves evict by utility, 0 = unlimited (default: %d)", params.speculative.ngram_cache.max_ngrams_dynamic),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("lookup cache max ngrams must be >= 0");
            }
            params.speculative.ngram_cache.max_ngrams_dynamic = value;
            params.speculative.ngram_cache.max_ngrams_dynamic_explicit = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-c", "--ctx-size"}, "N",
        string_format("size of the prompt context (default: %d, 0 = loaded from model)", params.n_ctx),
        [](common_params & params, int value) {
            params.n_ctx = value;
            if (value == 0) {
                // disable context reduction in llama_params_fit if the user explicitly requests the full context size:
                params.fit_params_min_ctx = UINT32_MAX;
            }
        }
    ).set_env("LLAMA_ARG_CTX_SIZE"));
    add_opt(common_arg(
        { "--kv-unified-per-slot" }, "N",
        "context limit per parallel slot (default: unset, behavior unchanged).\n"
        "when set without -c/--ctx-size, the shared KV pool is sized to n_parallel*N",
        [](common_params & params, int value) {
            params.kv_unified_per_slot = value;
        }
    ).set_env("LLAMA_ARG_KV_UNIFIED_PER_SLOT").set_examples({ LLAMA_EXAMPLE_SERVER }));
    add_opt(common_arg(
        { "--slot-ctx" }, "N0,N1,...",
        "reserved context per slot, one value per --parallel slot (default: unset, behavior unchanged).\n"
        "needs --kv-unified; the sum must fit the KV pool, which is sized to the sum when -c is not given.\n"
        "requests go to the smallest idle slot that fits; the largest slot is kept free for long requests.\n"
        "a value of 0 makes a shared slot: the shared slots take whatever the reserved slots leave of the pool (-c is required);\n"
        "LLAMA_SLOT_CTX_SHARE=0 turns shared slots off (0 is then refused)",
        [](common_params & params, const std::string & value) {
            params.slot_ctx.clear();
            const char * share_env = getenv("LLAMA_SLOT_CTX_SHARE");
            const bool share_on = !share_env || !(std::string(share_env) == "0" || std::string(share_env) == "off" ||
                                                  std::string(share_env) == "false" || std::string(share_env) == "no");
            for (const auto & item : string_split<std::string>(value, ',')) {
                size_t pos = 0;
                long long v = -1;
                try {
                    v = std::stoll(item, &pos);
                } catch (const std::exception &) {
                    pos = 0;
                }
                if (pos == 0 || pos != item.size() || v < (share_on ? 0 : 1) || v > INT32_MAX) {
                    throw std::invalid_argument(share_on ?
                        "--slot-ctx: every value must be a positive integer or 0 (shared), got '" + item + "'" :
                        "--slot-ctx: every value must be a positive integer (shared slots are off: LLAMA_SLOT_CTX_SHARE=0), got '" + item + "'");
                }
                params.slot_ctx.push_back((int32_t) v);
            }
            if (params.slot_ctx.empty()) {
                throw std::invalid_argument("--slot-ctx: empty list");
            }
        }
    ).set_env("LLAMA_ARG_SLOT_CTX").set_examples({ LLAMA_EXAMPLE_SERVER }));
    add_opt(common_arg(
        {"-n", "--predict", "--n-predict"}, "N",
        string_format(
            ex == LLAMA_EXAMPLE_COMPLETION
                ? "number of tokens to predict (default: %d, -1 = infinity, -2 = until context filled)"
                : "number of tokens to predict (default: %d, -1 = infinity)",
            params.n_predict),
        [](common_params & params, int value) {
            params.n_predict = value;
        }
    ).set_env("LLAMA_ARG_N_PREDICT"));
    add_opt(common_arg(
        {"-b", "--batch-size"}, "N",
        string_format("logical maximum batch size (default: %d)", params.n_batch),
        [](common_params & params, int value) {
            params.n_batch = value;
        }
    ).set_env("LLAMA_ARG_BATCH"));
    add_opt(common_arg(
        {"-ub", "--ubatch-size"}, "N",
        string_format("physical maximum batch size (default: %d)", params.n_ubatch),
        [](common_params & params, int value) {
            params.n_ubatch = value;
        }
    ).set_env("LLAMA_ARG_UBATCH"));
    add_opt(common_arg(
        {"--ub-auto"},
        {"--no-ub-auto"},
        string_format("dynamic ub ladder from the card preset's / model's peak cap when -ub/-b are not given\n"
                      "(--no-ub-auto: the v0.8.0.1 rule: presets run their fixed -ub/-b, except one-slot 24dense\n"
                      "and no preset, which keep the 24 GB per-arch ceiling; default: %s)",
                      params.ub_auto ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.ub_auto = value;
        }
    ).set_env("LLAMA_ARG_UB_AUTO"));
    add_opt(common_arg(
        {"--keep"}, "N",
        string_format("number of tokens to keep from the initial prompt (default: %d, -1 = all)", params.n_keep),
        [](common_params & params, int value) {
            params.n_keep = value;
        }
    ));
    add_opt(common_arg(
        {"--swa-full"},
        string_format("use full-size SWA cache (default: %s)\n"
            "[(more info)](https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)", params.swa_full ? "true" : "false"),
        [](common_params & params) {
            params.swa_full = true;
        }
    ).set_env("LLAMA_ARG_SWA_FULL"));
    add_opt(common_arg(
        {"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"}, "N",
        string_format("max number of context checkpoints to create per slot (default: %d)"
            "[(more info)](https://github.com/ggml-org/llama.cpp/pull/15293)", params.n_ctx_checkpoints),
        [](common_params & params, int value) {
            params.n_ctx_checkpoints = value;
        }
    ).set_env("LLAMA_ARG_CTX_CHECKPOINTS").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-cms", "--checkpoint-min-step"}, "N",
        string_format("minimum spacing between context checkpoints in tokens (default: %d, 0 = no minimum)", params.checkpoint_min_step),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("checkpoint-min-step must be non-negative");
            }
            params.checkpoint_min_step = value;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-cram", "--cache-ram"}, "N",
        "maximum RAM size of the prompt cache in MiB (default: sized from total host RAM: <16 GB 2048, 16 GB 4096, "
        "32 GB 8192, 64 GB 12288, 96 GB 16384, 128 GB+ 20480, at most half of the available memory at startup; --fit also reserves 5 GiB and shared RAM headroom; "
        "0 for decision models unless --cache-ram is given, -1 = half of the free host memory at startup, 0 = disable)"
        "[(more info)](https://github.com/ggml-org/llama.cpp/pull/16391)",
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("cache-ram must be -1, 0 or a size in MiB");
            }
            params.cache_ram_mib = value;
            params.cache_ram_explicit = true;
        }
    ).set_env("LLAMA_ARG_CACHE_RAM").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--cache-disk-path"}, "PATH",
        "directory of the prompt-cache disk tier: entries evicted from the RAM cache (and the cache at shutdown) are "
        "written here and restored on a later cache miss or after a restart instead of re-processing the prompt; "
        "created if missing (default: $XDG_CACHE_HOME/llamampere/prompt-cache, else ~/.cache/llamampere/prompt-cache)",
        [](common_params & params, const std::string & value) {
            params.cache_disk_path = value;
            params.cache_disk      = true;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_PATH").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--eval-cache"}, "DIR",
        "folder of pre-built prompt states for prompts that are sent again and again (evals, benchmarks); build it with "
        "tools/eval-cache/llama-eval-cache.py. A prompt that starts with a stored prompt skips the prefill of that part. "
        "The folder is tied to the model file and the KV-cache settings it was built with: the server refuses to start "
        "with other settings (default: off)",
        [](common_params & params, const std::string & value) {
            params.eval_cache_path = value;
        }
    ).set_env("LLAMA_ARG_EVAL_CACHE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--eval-cache-build"},
        "let requests that carry \"eval_cache_save_at\" write new entries to the --eval-cache folder (created if missing); "
        "used by the eval-cache builder, not needed to read a folder (default: off)",
        [](common_params & params) {
            params.eval_cache_build = true;
        }
    ).set_env("LLAMA_ARG_EVAL_CACHE_BUILD").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-limit"}, "N",
        string_format("size limit of the prompt-cache disk tier in MiB; the least recently written or restored entries are deleted first, "
            "and writes are skipped while the filesystem has less than 5%% of it (8-32 GiB) free "
            "(default: %d, -1 = no limit, the free-space guard still applies, 0 = disable the disk tier)", params.cache_disk_mib),
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("cache-disk-limit must be -1, 0 or a size in MiB");
            }
            params.cache_disk_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_LIMIT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-max-age"}, "N",
        string_format("delete prompt-cache disk tier entries that were not written or restored for N days, at startup and before each write (default: %d = no age limit)", params.cache_disk_max_age_days),
        [](common_params & params, int value) {
            if (value < 0 || value > 3650) {
                throw std::invalid_argument("cache-disk-max-age must be 0 (no limit) or a number of days up to 3650");
            }
            params.cache_disk_max_age_days = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_MAX_AGE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-min-free"}, "N",
        "free space the prompt-cache disk tier leaves on its filesystem; writes are skipped (with a warning, and "
        "counted in /metrics) below it. N = MiB, NG = GiB, N% = percent of the filesystem "
        "(default: -1 = 5% of the filesystem, at least 8 GiB and at most 32 GiB)",
        [](common_params & params, const std::string & value) {
            const auto bad = []() {
                return std::invalid_argument("cache-disk-min-free must be -1, a size in MiB, NG (GiB) or N% (0-100)");
            };
            std::string v = value;
            while (!v.empty() && isspace((unsigned char) v.back())) {
                v.pop_back();
            }
            double mul = 1.0;
            bool   pct = false;
            if (!v.empty() && v.back() == '%') {
                pct = true;
                v.pop_back();
            } else {
                std::string lo;
                for (char c : v) {
                    lo += (char) tolower((unsigned char) c);
                }
                for (const char * suf : { "gib", "gb", "g" }) {
                    const size_t n = strlen(suf);
                    if (lo.size() > n && lo.compare(lo.size() - n, n, suf) == 0) {
                        mul = 1024.0;
                        v.resize(v.size() - n);
                        break;
                    }
                }
                if (mul == 1.0) {
                    for (const char * suf : { "mib", "mb", "m" }) {
                        const size_t n = strlen(suf);
                        if (lo.size() > n && lo.compare(lo.size() - n, n, suf) == 0) {
                            v.resize(v.size() - n);
                            break;
                        }
                    }
                }
            }
            size_t pos = 0;
            double x   = 0.0;
            try {
                x = std::stod(v, &pos);
            } catch (const std::exception &) {
                throw bad();
            }
            if (pos != v.size()) {
                throw bad();
            }
            if (pct) {
                if (x < 0.0 || x > 100.0) {
                    throw bad();
                }
                params.cache_disk_min_free_pct = (float) x;
                params.cache_disk_min_free_mib = -1;
                return;
            }
            if (x == -1.0 && mul == 1.0) {
                params.cache_disk_min_free_mib = -1;
                params.cache_disk_min_free_pct = -1.0f;
                return;
            }
            const double mib = x * mul;
            if (x < 0.0 || mib > (double) INT32_MAX) {
                throw bad();
            }
            params.cache_disk_min_free_mib = (int32_t) mib;
            params.cache_disk_min_free_pct = -1.0f;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_MIN_FREE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--heat-gate"}, "HIGH[,LOW]",
        "pause between prompt chunks while the GPU temperature is at or above HIGH (C), resume at or below LOW "
        "(default LOW = HIGH-5); reads NVML, loaded at run time. 0 = off (default: off)",
        [](common_params & params, const std::string & value) {
            // strict: whole decimal integers only ("80x", "80,-3", "80," are refused)
            auto parse_c = [](const std::string & t, int & out) {
                if (t.empty() || t.size() > 4 || t.find_first_not_of("0123456789") != std::string::npos) {
                    return false;
                }
                out = std::stoi(t);
                return true;
            };
            const size_t comma = value.find(',');
            int hi = 0, lo = -1;
            if (!parse_c(value.substr(0, comma), hi) || (comma != std::string::npos && !parse_c(value.substr(comma + 1), lo))) {
                throw std::invalid_argument("--heat-gate: expected HIGH[,LOW] as whole degrees C (0 = off)");
            }
            if (hi == 0) { // kill switch: --heat-gate 0 / LLAMA_ARG_HEAT_GATE=0
                params.heat_gate_high = 0;
                params.heat_gate_low  = 0;
                return;
            }
            if (lo < 0) {
                lo = std::max(0, hi - 5);
            }
            if (hi > 150 || lo >= hi) {
                throw std::invalid_argument("--heat-gate: need 0 <= LOW < HIGH <= 150 (HIGH 0 = off)");
            }
            params.heat_gate_high = hi;
            params.heat_gate_low  = lo;
        }
    ).set_env("LLAMA_ARG_HEAT_GATE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--heat-gate-device"}, "N",
        "GPU read by --heat-gate: index among the GPUs the server sees, in CUDA order after CUDA_VISIBLE_DEVICES "
        "(matched to NVML by PCI bus id; default: 0)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--heat-gate-device: need N >= 0");
            }
            params.heat_gate_device = value;
        }
    ).set_env("LLAMA_ARG_HEAT_GATE_DEVICE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-ram-checkpoints"}, "N",
        string_format("RAM prompt cache: context checkpoints (hybrid/recurrent models) kept per cached entry: the N newest "
            "plus one each time the distance from the end doubles; an edit between two kept checkpoints re-processes "
            "from the earlier one. The active slot keeps all of its checkpoints. 0 = all (default: %d)", params.cache_ram_ckpt),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-ram-checkpoints must be >= 0");
            }
            params.cache_ram_ckpt = value;
        }
    ).set_env("LLAMA_ARG_CACHE_RAM_CHECKPOINTS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--no-cache-disk"},
        "disable the prompt-cache disk tier (RAM cache only)",
        [](common_params & params) {
            params.cache_disk = false;
        }
    ).set_env("LLAMA_ARG_NO_CACHE_DISK").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-async"},
        {"--no-cache-disk-async"},
        "write entries evicted from the RAM prompt cache to the disk tier on a background thread "
        "(default: enabled when the disk tier is enabled; LLAMA_CACHE_DISK_ASYNC=0/1 overrides)",
        [](common_params & params, bool value) {
            params.cache_disk_async = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_ASYNC").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-kvu", "--kv-unified"},
        {"-no-kvu", "--no-kv-unified"},
        "use a single KV buffer shared across all sequences (default: disabled).\n"
        "enabled automatically with --slot-ctx, --kv-unified-per-slot, or auto slots using them unless explicitly disabled",
        [](common_params & params, bool value) {
            params.kv_unified = value;
            params.kv_unified_set = true;
        }
    ).set_env("LLAMA_ARG_KV_UNIFIED").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_BATCHED, LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL, LLAMA_EXAMPLE_SPECULATIVE}));
    add_opt(common_arg(
        {"--cache-idle-slots"},
        {"--no-cache-idle-slots"},
        "save idle slots to the prompt cache on new task, and clear them when using unified KV (default: enabled, requires cache-ram)",
        [](common_params & params, bool value) {
            params.cache_idle_slots = value;
        }
    ).set_env("LLAMA_ARG_CACHE_IDLE_SLOTS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--warm-prefill"},
        {"--no-warm-prefill"},
        "after a chat reply, prefill the part of the next request that is already known (history + reply + start of the next user turn) "
        "in the background on the same slot; any new request stops it at the next ubatch boundary (default: disabled)",
        [](common_params & params, bool value) {
            params.warm_prefill = value;
        }
    ).set_env("LLAMA_ARG_WARM_PREFILL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--context-shift"},
        {"--no-context-shift"},
        string_format("whether to use context shift on infinite text generation (default: %s)", params.ctx_shift ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.ctx_shift = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_PERPLEXITY}).set_env("LLAMA_ARG_CONTEXT_SHIFT"));
    add_opt(common_arg(
        {"--chunks"}, "N",
        string_format("max number of chunks to process (default: %d, -1 = all)", params.n_chunks),
        [](common_params & params, int value) {
            params.n_chunks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg({ "-fa", "--flash-attn" }, "[on|off|auto]",
                       string_format("set Flash Attention use ('on', 'off', or 'auto', default: '%s')",
                                     llama_flash_attn_type_name(params.flash_attn_type)),
                       [](common_params & params, const std::string & value) {
                           if (is_truthy(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                           } else if (is_falsey(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                           } else if (is_autoy(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                           } else {
                               throw std::runtime_error(
                                   string_format("error: unknown value for --flash-attn: '%s'\n", value.c_str()));
                           }
                       }).set_env("LLAMA_ARG_FLASH_ATTN"));
    add_opt(common_arg(
        {"-p", "--prompt"}, "PROMPT",
        "prompt to start generation with; for system message, use -sys",
        [](common_params & params, const std::string & value) {
            params.prompt = value;
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sys", "--system-prompt"}, "PROMPT",
        "system prompt to use with model (if applicable, depending on chat template)",
        [](common_params & params, const std::string & value) {
            params.system_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DIFFUSION, LLAMA_EXAMPLE_MTMD}));
    add_opt(common_arg(
        {"--perf"},
        {"--no-perf"},
        string_format("whether to enable internal libllama performance timings (default: %s)", params.no_perf ? "true" : "false"),
        [](common_params & params, bool value) {
            params.no_perf = !value;
            params.sampling.no_perf = !value;
        }
    ).set_env("LLAMA_ARG_PERF"));
    add_opt(common_arg(
        {"--show-timings"},
        {"--no-show-timings"},
        string_format("whether to show timing information after each response (default: %s)", params.show_timings ? "true" : "false"),
        [](common_params & params, bool value) {
            params.show_timings = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SHOW_TIMINGS"));
    add_opt(common_arg(
        {"-f", "--file"}, "FNAME",
        "a file containing the prompt (default: none)",
        [](common_params & params, const std::string & value) {
            params.prompt = read_file(value);
            // store the external file name in params
            params.prompt_file = value;
            if (!params.prompt.empty() && params.prompt.back() == '\n') {
                params.prompt.pop_back();
            }
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sysf", "--system-prompt-file"}, "FNAME",
        "a file containing the system prompt (default: none)",
        [](common_params & params, const std::string & value) {
            params.system_prompt = read_file(value);
            if (!params.system_prompt.empty() && params.system_prompt.back() == '\n') {
                params.system_prompt.pop_back();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DIFFUSION}));
    add_opt(common_arg(
        {"--in-file"}, "FNAME",
        "an input file (use comma-separated values to specify multiple files)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                std::ifstream file(item);
                if (!file) {
                    throw std::runtime_error(string_format("error: failed to open file '%s'\n", item.c_str()));
                }
                params.in_files.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"-bf", "--binary-file"}, "FNAME",
        "binary file containing the prompt (default: none)",
        [](common_params & params, const std::string & value) {
            std::ifstream file(value, std::ios::binary);
            if (!file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            // store the external file name in params
            params.prompt_file = value;
            std::ostringstream ss;
            ss << file.rdbuf();
            params.prompt = ss.str();
            fprintf(stderr, "Read %zu bytes from binary file %s\n", params.prompt.size(), value.c_str());
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-e", "--escape"},
        {"--no-escape"},
        string_format("whether to process escapes sequences (\\n, \\r, \\t, \\', \\\", \\\\) (default: %s)", params.escape ? "true" : "false"),
        [](common_params & params, bool value) {
            params.escape = value;
        }
    ));
    add_opt(common_arg(
        {"-ptc", "--print-token-count"}, "N",
        string_format("print token count every N tokens (default: %d)", params.n_print),
        [](common_params & params, int value) {
            params.n_print = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache"}, "FNAME",
        "file to cache prompt state for faster startup (default: none)",
        [](common_params & params, const std::string & value) {
            params.path_prompt_cache = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache-all"},
        "if specified, saves user input and generations to cache as well\n",
        [](common_params & params) {
            params.prompt_cache_all = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache-ro"},
        "if specified, uses the prompt cache but does not update it",
        [](common_params & params) {
            params.prompt_cache_ro = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-r", "--reverse-prompt"}, "PROMPT",
        "halt generation at PROMPT, return control in interactive mode\n",
        [](common_params & params, const std::string & value) {
            params.antiprompt.emplace_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sp", "--special"},
        string_format("special tokens output enabled (default: %s)", params.special ? "true" : "false"),
        [](common_params & params) {
            params.special = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-cnv", "--conversation"},
        {"-no-cnv", "--no-conversation"},
        "whether to run in conversation mode:\n"
        "- does not print special tokens and suffix/prefix\n"
        "- interactive mode is also enabled\n"
        "(default: auto enabled if chat template is available)",
        [](common_params & params, bool value) {
            params.conversation_mode = value ? COMMON_CONVERSATION_MODE_ENABLED : COMMON_CONVERSATION_MODE_DISABLED;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-st", "--single-turn"},
        "run conversation for a single turn only, then exit when done\n"
        "will not be interactive if first turn is predefined with --prompt\n"
        "(default: false)",
        [](common_params & params) {
            params.single_turn = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-i", "--interactive"},
        string_format("run in interactive mode (default: %s)", params.interactive ? "true" : "false"),
        [](common_params & params) {
            params.interactive = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-if", "--interactive-first"},
        string_format("run in interactive mode and wait for input right away (default: %s)", params.interactive_first ? "true" : "false"),
        [](common_params & params) {
            params.interactive_first = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-mli", "--multiline-input"},
        "allows you to write or paste multiple lines without ending each in '\\'",
        [](common_params & params) {
            params.multiline_input = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--in-prefix-bos"},
        "prefix BOS to user inputs, preceding the `--in-prefix` string",
        [](common_params & params) {
            params.input_prefix_bos = true;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--in-prefix"}, "STRING",
        "string to prefix user inputs with (default: empty)",
        [](common_params & params, const std::string & value) {
            params.input_prefix = value;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--in-suffix"}, "STRING",
        "string to suffix after user inputs with (default: empty)",
        [](common_params & params, const std::string & value) {
            params.input_suffix = value;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--warmup"},
        {"--no-warmup"},
        string_format("whether to perform warmup with an empty run (default: %s)", params.warmup ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.warmup = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--spm-infill"},
        string_format(
            "use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this. (default: %s)",
            params.spm_infill ? "enabled" : "disabled"
        ),
        [](common_params & params) {
            params.spm_infill = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--samplers"}, "SAMPLERS",
        string_format("samplers that will be used for generation in the order, separated by \';\'\n(default: %s)", sampler_type_names.c_str()),
        [](common_params & params, const std::string & value) {
            const auto sampler_names = string_split<std::string>(value, ';');
            params.sampling.samplers = common_sampler_types_from_names(sampler_names);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-s", "--seed"}, "SEED",
        string_format("RNG seed (default: %d, use random seed for %d)", params.sampling.seed, LLAMA_DEFAULT_SEED),
        [](common_params & params, const std::string & value) {
            params.sampling.seed = std::stoul(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--sampler-seq", "--sampling-seq"}, "SEQUENCE",
        string_format("simplified sequence for samplers that will be used (default: %s)", sampler_type_chars.c_str()),
        [](common_params & params, const std::string & value) {
            params.sampling.samplers = common_sampler_types_from_chars(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--ignore-eos"},
        "ignore end of stream token and continue generating (implies --logit-bias EOS-inf)",
        [](common_params & params) {
            params.sampling.ignore_eos = true;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--temp", "--temperature"}, "N",
        string_format("temperature (default: %.2f)", (double)params.sampling.temp),
        [](common_params & params, const std::string & value) {
            params.sampling.temp = std::stof(value);
            params.sampling.temp = std::max(params.sampling.temp, 0.0f);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
        }
    ).set_sampling().set_env("LLAMA_ARG_TEMPERATURE"));
    add_opt(common_arg(
        {"--top-k"}, "N",
        string_format("top-k sampling (default: %d, 0 = disabled)", params.sampling.top_k),
        [](common_params & params, int value) {
            params.sampling.top_k = value;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_K"));
    add_opt(common_arg(
        {"--top-p"}, "N",
        string_format("top-p sampling (default: %.2f, 1.0 = disabled)", (double)params.sampling.top_p),
        [](common_params & params, const std::string & value) {
            params.sampling.top_p = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_P"));
    add_opt(common_arg(
        {"--min-p"}, "N",
        string_format("min-p sampling (default: %.2f, 0.0 = disabled)", (double)params.sampling.min_p),
        [](common_params & params, const std::string & value) {
            params.sampling.min_p = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_MIN_P"));
    add_opt(common_arg(
        {"--top-nsigma", "--top-n-sigma"}, "N",
        string_format("top-n-sigma sampling (default: %.2f, -1.0 = disabled)", params.sampling.top_n_sigma),
        [](common_params & params, const std::string & value) {
            params.sampling.top_n_sigma = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--xtc-probability"}, "N",
        string_format("xtc probability (default: %.2f, 0.0 = disabled)", (double)params.sampling.xtc_probability),
        [](common_params & params, const std::string & value) {
            params.sampling.xtc_probability = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--xtc-threshold"}, "N",
        string_format("xtc threshold (default: %.2f, 1.0 = disabled)", (double)params.sampling.xtc_threshold),
        [](common_params & params, const std::string & value) {
            params.sampling.xtc_threshold = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--typical", "--typical-p"}, "N",
        string_format("locally typical sampling, parameter p (default: %.2f, 1.0 = disabled)", (double)params.sampling.typ_p),
        [](common_params & params, const std::string & value) {
            params.sampling.typ_p = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--repeat-last-n"}, "N",
        string_format("last n tokens to consider for penalize (default: %d, 0 = disabled)", params.sampling.penalty_last_n),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::runtime_error(string_format("error: invalid repeat-last-n = %d\n", value));
            }
            params.sampling.penalty_last_n = value;
            params.sampling.n_prev = std::max(params.sampling.n_prev, params.sampling.penalty_last_n);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--repeat-penalty"}, "N",
        string_format("penalize repeat sequence of tokens (default: %.2f, 1.0 = disabled)", (double)params.sampling.penalty_repeat),
        [](common_params & params, const std::string & value) {
            const float penalty_repeat = std::stof(value);
            if (!std::isfinite(penalty_repeat) ||
                penalty_repeat <= 0.0f ||
                !std::isfinite(1.0f/penalty_repeat)) {
                throw std::runtime_error("error: repeat-penalty must be finite and greater than 0\n");
            }
            params.sampling.penalty_repeat = penalty_repeat;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
        }
    ).set_sampling().set_env("LLAMA_ARG_REPEAT_PENALTY"));
    add_opt(common_arg(
        {"--presence-penalty"}, "N",
        string_format("repeat alpha presence penalty (default: %.2f, 0.0 = disabled)", (double)params.sampling.penalty_present),
        [](common_params & params, const std::string & value) {
            const float penalty_present = std::stof(value);
            if (!std::isfinite(penalty_present)) {
                throw std::runtime_error("error: presence-penalty must be finite\n");
            }
            params.sampling.penalty_present = penalty_present;
        }
    ).set_sampling().set_env("LLAMA_ARG_PRESENCE_PENALTY"));
    add_opt(common_arg(
        {"--frequency-penalty"}, "N",
        string_format("repeat alpha frequency penalty (default: %.2f, 0.0 = disabled)", (double)params.sampling.penalty_freq),
        [](common_params & params, const std::string & value) {
            const float penalty_freq = std::stof(value);
            if (!std::isfinite(penalty_freq)) {
                throw std::runtime_error("error: frequency-penalty must be finite\n");
            }
            params.sampling.penalty_freq = penalty_freq;
        }
    ).set_sampling().set_env("LLAMA_ARG_FREQUENCY_PENALTY"));
    add_opt(common_arg(
        {"--dry-multiplier"}, "N",
        string_format("set DRY sampling multiplier (default: %.2f, 0.0 = disabled)", (double)params.sampling.dry_multiplier),
        [](common_params & params, const std::string & value) {
            params.sampling.dry_multiplier = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-base"}, "N",
        string_format("set DRY sampling base value (default: %.2f)", (double)params.sampling.dry_base),
        [](common_params & params, const std::string & value) {
            float potential_base = std::stof(value);
            if (potential_base >= 1.0f)
            {
                params.sampling.dry_base = potential_base;
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-allowed-length"}, "N",
        string_format("set allowed length for DRY sampling (default: %d)", params.sampling.dry_allowed_length),
        [](common_params & params, int value) {
            params.sampling.dry_allowed_length = value;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-penalty-last-n"}, "N",
        string_format("set DRY penalty for the last n tokens (default: %d, 0 = disable)", params.sampling.dry_penalty_last_n),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::runtime_error(string_format("error: invalid dry-penalty-last-n = %d\n", value));
            }
            params.sampling.dry_penalty_last_n = value;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-sequence-breaker"}, "STRING",
        string_format("add sequence breaker for DRY sampling, clearing out default breakers (%s) in the process; use \"none\" to not use any sequence breakers\n",
            params.sampling.dry_sequence_breakers.empty() ? "none" :
            std::accumulate(std::next(params.sampling.dry_sequence_breakers.begin()),
                params.sampling.dry_sequence_breakers.end(),
                std::string("'") + (params.sampling.dry_sequence_breakers[0] == "\n" ? "\\n" : params.sampling.dry_sequence_breakers[0]) + "'",
                [](const std::string& a, const std::string& b) {
                    std::string formatted_b = (b == "\n") ? "\\n" : b;
                    return a + ", '" + formatted_b + "'";
                }).c_str()),
        [](common_params & params, const std::string & value) {
            static bool defaults_cleared = false;

            if (!defaults_cleared) {
                params.sampling.dry_sequence_breakers.clear();
                defaults_cleared = true;
            }

            if (value == "none") {
                params.sampling.dry_sequence_breakers.clear();
            } else {
                params.sampling.dry_sequence_breakers.emplace_back(value);
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--adaptive-target"}, "N",
        string_format("adaptive-p: select tokens near this probability (valid range 0.0 "
                      "to 1.0; negative = disabled) (default: %.2f)\n"
                      "[(more info)](https://github.com/ggml-org/llama.cpp/pull/17927)",
                      (double)params.sampling.adaptive_target),
        [](common_params & params, const std::string & value) {
            params.sampling.adaptive_target = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--adaptive-decay"}, "N",
        string_format("adaptive-p: decay rate for target adaptation over time. lower values "
                      "are more reactive, higher values are more stable.\n"
                      "(valid range 0.0 to 0.99) (default: %.2f)",
                      (double)params.sampling.adaptive_decay),
        [](common_params & params, const std::string & value) {
            params.sampling.adaptive_decay = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dynatemp-range"}, "N",
        string_format("dynamic temperature range (default: %.2f, 0.0 = disabled)", (double)params.sampling.dynatemp_range),
        [](common_params & params, const std::string & value) {
            params.sampling.dynatemp_range = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dynatemp-exp"}, "N",
        string_format("dynamic temperature exponent (default: %.2f)", (double)params.sampling.dynatemp_exponent),
        [](common_params & params, const std::string & value) {
            params.sampling.dynatemp_exponent = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat"}, "N",
        string_format("use Mirostat sampling.\nTop K, Nucleus and Locally Typical samplers are ignored if used.\n"
        "(default: %d, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)", params.sampling.mirostat),
        [](common_params & params, int value) {
            params.sampling.mirostat = value;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat-lr"}, "N",
        string_format("Mirostat learning rate, parameter eta (default: %.2f)", (double)params.sampling.mirostat_eta),
        [](common_params & params, const std::string & value) {
            params.sampling.mirostat_eta = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat-ent"}, "N",
        string_format("Mirostat target entropy, parameter tau (default: %.2f)", (double)params.sampling.mirostat_tau),
        [](common_params & params, const std::string & value) {
            params.sampling.mirostat_tau = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-l", "--logit-bias"}, "TOKEN_ID(+/-)BIAS",
        "modifies the likelihood of token appearing in the completion,\n"
        "i.e. `--logit-bias 15043+1` to increase likelihood of token ' Hello',\n"
        "or `--logit-bias 15043-1` to decrease likelihood of token ' Hello'",
        [](common_params & params, const std::string & value) {
            std::stringstream ss(value);
            llama_token key;
            char sign;
            std::string value_str;
            try {
                if (ss >> key && ss >> sign && std::getline(ss, value_str) && (sign == '+' || sign == '-')) {
                    const float bias = std::stof(value_str) * ((sign == '-') ? -1.0f : 1.0f);
                    params.sampling.logit_bias.push_back({key, bias});
                } else {
                    throw std::invalid_argument("invalid input format");
                }
            } catch (const std::exception&) {
                throw std::invalid_argument("invalid input format");
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--grammar"}, "GRAMMAR",
        "BNF-like grammar to constrain generations (see samples in grammars/ dir)",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, value};
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--grammar-file"}, "FNAME",
        "file to read grammar from",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, read_file(value)};
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-j", "--json-schema"}, "SCHEMA",
        "JSON schema to constrain generations (https://json-schema.org/), e.g. `{\"type\": \"object\"}` for any JSON object",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, json_schema_to_grammar(json::parse(value))};
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-jf", "--json-schema-file"}, "FILE",
        "File containing a JSON schema to constrain generations (https://json-schema.org/), e.g. `{\"type\": \"object\"}` for any JSON object",
        [](common_params & params, const std::string & value) {
            std::ifstream file(value);
            if (!file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            std::string schema;
            std::copy(
                std::istreambuf_iterator<char>(file),
                std::istreambuf_iterator<char>(),
                std::back_inserter(schema)
            );
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, json_schema_to_grammar(json::parse(schema))};
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-bs", "--backend-sampling"},
        "enable backend sampling (experimental) (default: disabled)",
        [](common_params & params) {
            params.sampling.backend_sampling = true;
        }
    ).set_sampling().set_env("LLAMA_ARG_BACKEND_SAMPLING"));
    add_opt(common_arg(
        {"--pooling"}, "{none,mean,cls,last,rank}",
        "pooling type for embeddings, use model default if unspecified",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "none") { params.pooling_type = LLAMA_POOLING_TYPE_NONE; }
            else if (value == "mean") { params.pooling_type = LLAMA_POOLING_TYPE_MEAN; }
            else if (value == "cls")  { params.pooling_type = LLAMA_POOLING_TYPE_CLS;  }
            else if (value == "last") { params.pooling_type = LLAMA_POOLING_TYPE_LAST; }
            else if (value == "rank") { params.pooling_type = LLAMA_POOLING_TYPE_RANK; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}).set_env("LLAMA_ARG_POOLING"));
    add_opt(common_arg(
        {"--attention"}, "{causal,non-causal}",
        "attention type for embeddings, use model default if unspecified",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "causal") { params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL; }
            else if (value == "non-causal") { params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--rope-scaling"}, "{none,linear,yarn}",
        "RoPE frequency scaling method, defaults to linear unless specified by the model",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "none") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE; }
            else if (value == "linear") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR; }
            else if (value == "yarn") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_ROPE_SCALING_TYPE"));
    add_opt(common_arg(
        {"--rope-scale"}, "N",
        "RoPE context scaling factor, expands context by a factor of N",
        [](common_params & params, const std::string & value) {
            params.rope_freq_scale = 1.0f / std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_SCALE"));
    add_opt(common_arg(
        {"--rope-freq-base"}, "N",
        "RoPE base frequency, used by NTK-aware scaling (default: loaded from model)",
        [](common_params & params, const std::string & value) {
            params.rope_freq_base = std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_FREQ_BASE"));
    add_opt(common_arg(
        {"--rope-freq-scale"}, "N",
        "RoPE frequency scaling factor, expands context by a factor of 1/N",
        [](common_params & params, const std::string & value) {
            params.rope_freq_scale = std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_FREQ_SCALE"));
    add_opt(common_arg(
        {"--yarn-orig-ctx"}, "N",
        string_format("YaRN: original context size of model (default: %d = model training context size)", params.yarn_orig_ctx),
        [](common_params & params, int value) {
            params.yarn_orig_ctx = value;
        }
    ).set_env("LLAMA_ARG_YARN_ORIG_CTX"));
    add_opt(common_arg(
        {"--yarn-ext-factor"}, "N",
        string_format("YaRN: extrapolation mix factor (default: %.2f, 0.0 = full interpolation)", (double)params.yarn_ext_factor),
        [](common_params & params, const std::string & value) {
            params.yarn_ext_factor = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_EXT_FACTOR"));
    add_opt(common_arg(
        {"--yarn-attn-factor"}, "N",
        string_format("YaRN: scale sqrt(t) or attention magnitude (default: %.2f)", (double)params.yarn_attn_factor),
        [](common_params & params, const std::string & value) {
            params.yarn_attn_factor = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_ATTN_FACTOR"));
    add_opt(common_arg(
        {"--yarn-beta-slow"}, "N",
        string_format("YaRN: high correction dim or alpha (default: %.2f)", (double)params.yarn_beta_slow),
        [](common_params & params, const std::string & value) {
            params.yarn_beta_slow = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_BETA_SLOW"));
    add_opt(common_arg(
        {"--yarn-beta-fast"}, "N",
        string_format("YaRN: low correction dim or beta (default: %.2f)", (double)params.yarn_beta_fast),
        [](common_params & params, const std::string & value) {
            params.yarn_beta_fast = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_BETA_FAST"));
    add_opt(common_arg(
        {"-gan", "--grp-attn-n"}, "N",
        string_format("group-attention factor (default: %d)", params.grp_attn_n),
        [](common_params & params, int value) {
            params.grp_attn_n = value;
        }
    ).set_env("LLAMA_ARG_GRP_ATTN_N").set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_PASSKEY}));
    add_opt(common_arg(
        {"-gaw", "--grp-attn-w"}, "N",
        string_format("group-attention width (default: %d)", params.grp_attn_w),
        [](common_params & params, int value) {
            params.grp_attn_w = value;
        }
    ).set_env("LLAMA_ARG_GRP_ATTN_W").set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-kvo", "--kv-offload"},
        {"-nkvo", "--no-kv-offload"},
        string_format("whether to enable KV cache offloading (default: %s)", params.no_kv_offload ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_kv_offload = !value;
        }
    ).set_env("LLAMA_ARG_KV_OFFLOAD"));
    add_opt(common_arg(
        {"--kv-stream-arena-mib", "--kv-stream-stage-mib"}, "N",
        string_format("shared CUDA arena for block-streaming KV and phase compute buffers in MiB; 0 disables it (default: %u)", params.kv_stream_arena_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("KV stream arena size must be non-negative");
            }
            params.kv_stream_arena_mib = value;
        }
    ).set_env("LLAMA_ARG_KV_STREAM_ARENA_MIB"));
    add_opt(common_arg(
        {"--repack"},
        {"-nr", "--no-repack"},
        string_format("whether to enable weight repacking (default: %s)", params.no_extra_bufts ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_extra_bufts = !value;
        }
    ).set_env("LLAMA_ARG_REPACK"));
    add_opt(common_arg(
        {"--no-host"},
        "bypass host buffer allowing extra buffers to be used",
        [](common_params & params) {
            params.no_host = true;
        }
    ).set_env("LLAMA_ARG_NO_HOST"));
    add_opt(common_arg(
        {"-ctk", "--cache-type-k"}, "TYPE",
        string_format(
            "KV cache data type for K\n"
            "allowed values: %s, sjkvarn4 (SJ-KVaRN region-aware cache, pair with -ctv sjkvarn4)\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.cache_type_k)
        ),
        [](common_params & params, const std::string & value) {
            if (sj_kvarn_bits_from_str(value, params.sj_kvarn_bits_k)) {
                params.cache_type_k = GGML_TYPE_F16;
                return;
            }
            params.sj_kvarn_bits_k = 0;
            params.cache_type_k = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_K"));
    add_opt(common_arg(
        {"-ctv", "--cache-type-v"}, "TYPE",
        string_format(
            "KV cache data type for V\n"
            "allowed values: %s, sjkvarn4 (SJ-KVaRN region-aware cache, pair with -ctk sjkvarn4)\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.cache_type_v)
        ),
        [](common_params & params, const std::string & value) {
            if (sj_kvarn_bits_from_str(value, params.sj_kvarn_bits_v)) {
                params.cache_type_v = GGML_TYPE_F16;
                return;
            }
            params.sj_kvarn_bits_v = 0;
            params.cache_type_v = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_V"));
    add_opt(common_arg(
        {"-cts", "--cache-type-s"}, "TYPE",
        string_format(
            "recurrent state cache data type for gated delta-net layers (Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Kimi Linear);\n"
            "bf16 and f16 halve the state memory, q8_0 cuts it to 8.5 bits per value (0.27x);\n"
            "the recurrence itself still runs in f32, only the stored state is rounded;\n"
            "f16 keeps 3 more mantissa bits than bf16 but becomes inf/nan if a state value exceeds 65504\n"
            "allowed values: f32, bf16, f16, q8_0\n"
            "(default: %s)",
            ggml_type_name(params.cache_type_s)
        ),
        [](common_params & params, const std::string & value) {
            if (value == "f32") {
                params.cache_type_s = GGML_TYPE_F32;
            } else if (value == "bf16") {
                params.cache_type_s = GGML_TYPE_BF16;
            } else if (value == "f16") {
                params.cache_type_s = GGML_TYPE_F16;
            } else if (value == "q8_0") {
                params.cache_type_s = GGML_TYPE_Q8_0;
            } else {
                throw std::runtime_error("Unsupported recurrent state cache type: " + value + " (f32, bf16, f16, q8_0)");
            }
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_S"));
    add_opt(common_arg(
        {"--sjkvarn-staging-type"}, "TYPE",
        "SJ-KVaRN tail (and sink) storage: q8_0, tq6_0 or f16 (default: q8_0 with sink inheriting q8_0 and tail-max 4864; LLAMA_SJKVARN_3TIER=1 = q8_0 with f16 sink and tail-max 8192; LLAMA_SJKVARN_Q8_STAGING=0 restores legacy tq6_0 + f16 sink + tail-max 8192; tq6 = tq6_0)",
        [](common_params & params, const std::string & value) {
            if (value != "f16" && value != "q8_0" && value != "tq6_0" && value != "tq6") {
                throw std::invalid_argument("SJ-KVaRN staging type must be f16, q8_0 or tq6_0");
            }
            params.sj_kvarn_staging_type = kv_cache_type_from_str(value == "tq6" ? std::string("tq6_0") : value);
            params.sj_kvarn_staging_type_set = true;
            // a card preset's f16 sink is not the user's choice either: re-derive it
            const bool sink_from_preset = params.sj_kvarn_tail_from_preset;
            params.sj_kvarn_tail_from_preset = false; // a card preset sets it back after its own apply
            // the default F16 sink exists only beside TQ6 staging; other staging types inherit unless --sjkvarn-sink-type was given
            if (!params.sj_kvarn_sink_type_set || sink_from_preset) {
                params.sj_kvarn_sink_type = params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
                params.sj_kvarn_sink_type_set = false;
            }
            if (!params.sj_kvarn_tail_max_set && params.sj_kvarn_tail_max != 0) {
                const uint32_t target_max = params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 ? 8192u : 4864u;
                params.sj_kvarn_tail_max = std::max<uint32_t>(target_max, params.sj_kvarn_tail);
            }
        }
    ).set_env("LLAMA_ARG_SJKVARN_STAGING_TYPE"));
    add_opt(common_arg(
        {"--sjkvarn-sink-type"}, "TYPE",
        "SJ-KVaRN sink storage: staging or f16 (default: f16 with tq6_0 staging, staging otherwise)",
        [](common_params & params, const std::string & value) {
            if (value != "staging" && value != "f16") {
                throw std::invalid_argument("SJ-KVaRN sink type must be staging or f16");
            }
            params.sj_kvarn_sink_type = value == "f16" ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
            params.sj_kvarn_sink_type_set = true;
            params.sj_kvarn_tail_from_preset = false;
        }
    ).set_env("LLAMA_ARG_SJKVARN_SINK_TYPE"));
    add_opt(common_arg(
        {"--sjkvarn-body-type"}, "TYPE",
        "Sealed body codec: sjkvarn4 (scalar), sjkvarn4t (trellis-coded payload with the built-in trained codebooks; 4-bit, or the low-bit pairs 3/3, 3/2, 2/2 with -ctk sjkvarn3|sjkvarn2 -ctv sjkvarn3|sjkvarn2), "
        "auto (trellis for the 3/3, 3/2 and 2/2 pairs, scalar otherwise) or turbo4 (default: sjkvarn4)",
        [](common_params & params, const std::string & value) {
            if (value != "sjkvarn4" && value != "sjkvarn4t" && value != "auto" && value != "turbo4") {
                throw std::invalid_argument("SJ-KVaRN body type must be sjkvarn4, sjkvarn4t, auto or turbo4");
            }
            params.sj_kvarn_body_type = value == "turbo4" ? GGML_TYPE_TURBO4_0 : value == "sjkvarn4t" ? GGML_TYPE_I16 : value == "auto" ? GGML_TYPE_COUNT : GGML_TYPE_F32;
        }
    ).set_env("LLAMA_ARG_SJKVARN_BODY_TYPE"));
    add_opt(common_arg(
        {"--tiered-tq"},
        "Tiered TQ cache: FP16 sink 128, sealed Turbo4 body, TQ6 tail 8192",
        [](common_params & params) {
            params.sj_kvarn_bits_k = params.sj_kvarn_bits_v = 4;
            params.sj_kvarn_body_type = GGML_TYPE_TURBO4_0;
            params.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
            params.sj_kvarn_staging_type_set = true;
            params.sj_kvarn_tail_from_preset = false;
            params.sj_kvarn_sink_type = GGML_TYPE_F16;
            params.sj_kvarn_sink = 128;
            params.sj_kvarn_tail = 8192;
            params.sj_kvarn_tail_max = 0;
        }
    ));
    add_opt(common_arg(
        {"--sjkvarn-tail"}, "N",
        string_format("SJ-KVaRN cache: number of most recent positions kept unsealed (multiple of 128, default: %u)", params.sj_kvarn_tail),
        [](common_params & params, int value) {
            params.sj_kvarn_tail = (uint32_t) value;
            // recompute implicit adaptive ceiling from the current staging type and tail; explicit --sjkvarn-tail-max or fixed tail (0) is kept
            if (!params.sj_kvarn_tail_max_set && params.sj_kvarn_tail_max != 0) {
                const uint32_t target_max = params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 ? 8192u : 4864u;
                params.sj_kvarn_tail_max = std::max<uint32_t>(target_max, params.sj_kvarn_tail);
            }
        }
    ).set_env("LLAMA_ARG_SJKVARN_TAIL"));
    add_opt(common_arg(
        {"--sjkvarn-tail-max"}, "N",
        string_format("SJ-KVaRN adaptive tail: grow to N positions, then batch compression toward --sjkvarn-tail; server idle compression discards prompt checkpoints; 0 = fixed tail (default: %u)", params.sj_kvarn_tail_max),
        [](common_params & params, int value) {
            if (value < 0 || value % 128 != 0) {
                throw std::invalid_argument("SJ-KVaRN maximum tail must be nonnegative and a multiple of 128");
            }
            params.sj_kvarn_tail_max = (uint32_t) value;
            params.sj_kvarn_tail_max_set = true;
        }
    ).set_env("LLAMA_ARG_SJKVARN_TAIL_MAX"));
    add_opt(common_arg(
        {"--sjkvarn-edge-layers"}, "N",
        "SJ-KVaRN tiered body: KV layers within the first N and last N model layers (blocks of any type) seal their body at --sjkvarn-edge-bits instead of the -ctk/-ctv bits; one eighth of the layer count per end holds a quarter of the model (default: 0 = uniform)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("SJ-KVaRN edge layer count must be nonnegative");
            }
            params.sj_kvarn_edge_layers = (uint32_t) value;
        }
    ).set_env("LLAMA_ARG_SJKVARN_EDGE_LAYERS"));
    add_opt(common_arg(
        {"--sjkvarn-edge-bits"}, "K/V",
        "SJ-KVaRN tiered body: body bits for the edge layers, e.g. 4/4 (default: 4/4); the codec follows --sjkvarn-body-type (auto: trellis only for 3/3, 3/2, 2/2)",
        [](common_params & params, const std::string & value) {
            unsigned k = 0, v = 0;
            char sep = 0;
            if (sscanf(value.c_str(), "%u%c%u", &k, &sep, &v) != 3 || (sep != '/' && sep != ',') || k < 2 || k > 8 || v < 2 || v > 8) {
                throw std::invalid_argument("SJ-KVaRN edge bits must be K/V with K and V in 2..8");
            }
            params.sj_kvarn_edge_bits_k = k;
            params.sj_kvarn_edge_bits_v = v;
        }
    ).set_env("LLAMA_ARG_SJKVARN_EDGE_BITS"));
    add_opt(common_arg(
        {"--sjkvarn-flush-chunk"}, "N",
        "SJ-KVaRN adaptive tail: when the tail reaches --sjkvarn-tail-max, seal at most N groups (128 positions each) per "
        "decode step and drain the rest over the following steps instead of in one pause; prefill-sized ubatches "
        "still flush at once; 0 = one flush (default: 0)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("SJ-KVaRN flush chunk must be nonnegative");
            }
            params.sj_kvarn_flush_chunk = (uint32_t) value;
        }
    ).set_env("LLAMA_ARG_SJKVARN_FLUSH_CHUNK"));
    add_opt(common_arg(
        {"--kv-gpu-tokens"}, "N",
        "QSA layers with SJ-KVaRN: number of KV cells kept in GPU memory; older cells are sealed into pinned RAM and "
        "fetched on demand; 0 = keep every cell on the GPU (default: 32768; QSA CLOCK models: every cell on the GPU when the fit "
        "proves it fits, else auto-sized from leftover VRAM across single- and multi-user slots while preserving GPU expert cache; "
        "LLAMA_KVGPU_AUTO=0 or LLAMA_KVGPU_AUTO_SIZE=0 disables)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("resident KV cell count must be nonnegative");
            }
            params.kv_gpu_tokens = (uint32_t) value;
            params.kv_gpu_tokens_set = true;
            params.kv_gpu_tokens_explicit = true;
        }
    ).set_env("LLAMA_ARG_KV_GPU_TOKENS"));
    add_opt(common_arg(
        {"--kv-tier"}, "auto|on|off",
        "Dynamic Tiered KV cache for SJ-KVaRN: 'auto' (default) keeps standard all-VRAM KV when the requested context "
        "fits in GPU memory and automatically enables tiered VRAM+host-RAM spillover only when the requested context "
        "exceeds available VRAM (or a sub-context GPU KV ceiling is active); 'on' forces tiered VMM KV even when context "
        "fits; 'off' disables dynamic tiered KV",
        [](common_params & params, const std::string & value) {
            std::string v = value;
            for (char & ch : v) {
                ch = (char) std::tolower(static_cast<unsigned char>(ch));
            }
            if (v == "auto") {
                params.kv_tier_mode = 0;
            } else if (v == "on" || v == "1" || v == "true" || v == "force") {
                params.kv_tier_mode = 1;
            } else if (v == "off" || v == "0" || v == "false") {
                params.kv_tier_mode = 2;
            } else {
                throw std::invalid_argument("invalid --kv-tier mode (expected auto, on, or off)");
            }
        }
    ).set_env("LLAMA_ARG_KV_TIER"));
    add_opt(common_arg(
        {"--sjkvarn-transform"}, "FILE|URL",
        "SJ-KVaRN cache: per-layer, per-KV-head K/V transform file (SJWU format, calibrated for one model) applied in place "
        "of the Hadamard on the layers it lists; an http(s) URL is downloaded to the cache; disables the fused write "
        "rotation on those layers; saved states record its hash (default: none)",
        [](common_params & params, const std::string & value) {
            params.sj_kvarn_transform = value;
        }
    ).set_env("LLAMA_ARG_SJKVARN_TRANSFORM"));
    add_opt(common_arg(
        {"--sjkvarn-sink"}, "N",
        string_format("SJ-KVaRN cache: number of leading positions kept unsealed (multiple of 64, default: %u)", params.sj_kvarn_sink),
        [](common_params & params, int value) {
            params.sj_kvarn_sink = (uint32_t) value;
        }
    ).set_env("LLAMA_ARG_SJKVARN_SINK"));
    add_opt(common_arg(
        {"--hellaswag"},
        "compute HellaSwag score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.hellaswag = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--hellaswag-tasks"}, "N",
        string_format("number of tasks to use when computing the HellaSwag score (default: %zu)", params.hellaswag_tasks),
        [](common_params & params, int value) {
            params.hellaswag_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--winogrande"},
        "compute Winogrande score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.winogrande = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--winogrande-tasks"}, "N",
        string_format("number of tasks to use when computing the Winogrande score (default: %zu)", params.winogrande_tasks),
        [](common_params & params, int value) {
            params.winogrande_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--multiple-choice"},
        "compute multiple choice score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.multiple_choice = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--multiple-choice-tasks"}, "N",
        string_format("number of tasks to use when computing the multiple choice score (default: %zu)", params.multiple_choice_tasks),
        [](common_params & params, int value) {
            params.multiple_choice_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--kl-divergence"},
        "computes KL-divergence to logits provided via --kl-divergence-base",
        [](common_params & params) {
            params.kl_divergence = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--save-all-logits", "--kl-divergence-base"}, "FNAME",
        "set logits file",
        [](common_params & params, const std::string & value) {
            params.logits_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--ppl-stride"}, "N",
        string_format("stride for perplexity calculation (default: %d)", params.ppl_stride),
        [](common_params & params, int value) {
            params.ppl_stride = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--ppl-output-type"}, "<0|1>",
        string_format("output type for perplexity calculation (default: %d)", params.ppl_output_type),
        [](common_params & params, int value) {
            params.ppl_output_type = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    if (ex == LLAMA_EXAMPLE_SERVER) {
        // this is to make sure this option appears in the server-specific section of the help message
        add_opt(common_arg(
            {"-np", "--parallel"}, "N",
            string_format("number of server slots (default: %d, -1 = auto)", params.n_parallel),
            [](common_params & params, int value) {
                if (value == 0) {
                    throw std::invalid_argument("error: invalid value for n_parallel\n");
                }
                params.n_parallel = value;
                params.n_parallel_explicit = value > 0;
            }
        ).set_env("LLAMA_ARG_N_PARALLEL").set_examples({LLAMA_EXAMPLE_SERVER}));
    } else {
        add_opt(common_arg(
            {"-np", "--parallel"}, "N",
            string_format("number of parallel sequences to decode (default: %d)", params.n_parallel),
            [](common_params & params, int value) {
                params.n_parallel = value;
                params.n_parallel_explicit = true;
            }
        ).set_env("LLAMA_ARG_N_PARALLEL"));
    }
    add_opt(common_arg(
        {"-ns", "--sequences"}, "N",
        string_format("number of sequences to decode (default: %d)", params.n_sequences),
        [](common_params & params, int value) {
            params.n_sequences = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-cb", "--cont-batching"},
        {"-nocb", "--no-cont-batching"},
        string_format("whether to enable continuous batching (a.k.a dynamic batching) (default: %s)", params.cont_batching ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cont_batching = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONT_BATCHING"));
    add_opt(common_arg(
        {"-mm", "--mmproj"}, "FILE",
        "path to a multimodal projector file. see tools/mtmd/README.md\n"
        "note: if -hf is used, this argument can be omitted",
        [](common_params & params, const std::string & value) {
            params.mmproj.path = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ"));
    add_opt(common_arg(
        {"-mmu", "--mmproj-url"}, "URL",
        "URL to a multimodal projector file. see tools/mtmd/README.md",
        [](common_params & params, const std::string & value) {
            params.mmproj.url = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_URL"));
    add_opt(common_arg(
        {"--mmproj-auto"},
        {"--no-mmproj", "--no-mmproj-auto"},
        string_format("whether to use multimodal projector file (if available), useful when using -hf (default: %s)", params.no_mmproj ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_mmproj = !value;
        }
    ).set_examples({LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DOWNLOAD}).set_env("LLAMA_ARG_MMPROJ_AUTO"));
    add_opt(common_arg(
        {"--mmproj-offload"},
        {"--no-mmproj-offload"},
        string_format("whether to enable GPU offloading for multimodal projector (default: %s)", params.mmproj_use_gpu ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_use_gpu = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_OFFLOAD"));
    add_opt(common_arg(
        {"--mmproj-vram-swap"},
        string_format("encode images on the GPU even when the projector does not fit alongside the model: "
                "release the idle compute buffers for the duration of the encode, then reclaim them "
                "(default: %s, requires --no-mmproj-offload)", params.mmproj_vram_swap ? "enabled" : "disabled"),
        [](common_params & params) {
            params.mmproj_vram_swap = true;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_VRAM_SWAP"));
    add_opt(common_arg(
        {"--mmproj-rotate"},
        {"--no-mmproj-rotate"},
        string_format("keep the multimodal projector on the GPU only while the memory is free: the dynamic prompt ubatch "
                "ladder evicts it when a larger prompt chunk needs the space, and the next image re-uploads it "
                "(default: %s; env LLAMA_MMPROJ_ROTATE=0 forces it off, =1 forces it on)", params.mmproj_rotate ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_rotate = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MMPROJ_ROTATE"));
    add_opt(common_arg(
        {"--mmproj-rotate-min-tokens"}, "N",
        string_format("with --mmproj-rotate: move the projector off the card only when the prompt still to be read has at "
                "least N tokens; a shorter prompt keeps it on the card (smaller prompt chunks, no reload for the next image). "
                "0 = always move it off (default: %d)", params.mmproj_rotate_min_tokens),
        [](common_params & params, int value) {
            params.mmproj_rotate_min_tokens = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MMPROJ_ROTATE_MIN_TOKENS"));
    add_opt(common_arg(
        {"--mmproj-dynamic"},
        {"--no-mmproj-dynamic"},
        string_format("keep the vision projector at 0 MiB GPU VRAM on text turns; on image arrival, query exact "
                "needed VRAM for the image batch, cooperatively borrow temporary VRAM from the LLM if needed "
                "without dropping active prompt KV, encode on GPU, and immediately return the VRAM (safe CPU "
                "fallback if VRAM cannot be borrowed; default: %s; --no-mmproj-dynamic or env LLAMA_VISION_DYNAMIC=0 "
                "forces it off to pin vision in VRAM)", params.mmproj_dynamic ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_dynamic = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_VISION_DYNAMIC"));
    add_opt(common_arg(
        {"--mmproj-host-weights"},
        {"--no-mmproj-host-weights"},
        string_format("keep multimodal projector weights in pinned host RAM, run the projector on the GPU anyway\n"
                      "frees the projector's VRAM; image encoding gets slower (default: %s)",
                      params.mmproj_host_weights ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_host_weights = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_HOST_WEIGHTS"));
    add_opt(common_arg(
        {"--mmproj-on-demand"},
        {"--no-mmproj-on-demand"},
        string_format("hold 0 B of projector GPU memory between media turns: with --mmproj-host-weights the weights stay "
                      "in pinned host RAM and the GPU compute buffers are released after every encode; otherwise the "
                      "projector is loaded on the GPU for each image encode and freed right after; the memory fit "
                      "reserves no projector weights (default: %s)",
                      params.mmproj_on_demand ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_on_demand = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_ON_DEMAND"));
    add_opt(common_arg(
        {"--mmproj-stream"},
        {"--no-mmproj-stream"},
        string_format("keep multimodal projector weights in pinned host RAM and stream them layer by layer through a small "
                      "GPU buffer while an image is encoded, no projector GPU memory is held between images\n"
                      "takes the place of --mmproj-dynamic, --mmproj-on-demand and --mmproj-rotate (default: %s)",
                      params.mmproj_stream ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_stream = value;
        }
    ).set_examples({LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_MMPROJ_STREAM"));
    add_opt(common_arg(
        // note: "-mmdev" must sort after "--rpc" in the preset map, else RPC devices are not registered yet
        {"-mmdev", "--mmproj-device"}, "DEVICE",
        "device to use for multimodal projector (none = don't offload, default: follows --device)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            params.mmproj_device_explicit = true;
            if (value == "none") {
                params.mmproj_use_gpu = false;
                params.mmproj_device  = nullptr;
                return;
            }
            auto devices = parse_device_list(value);
            // parse_device_list pushes nullptr at back so devices is length 2 for single device.
            if (devices.size() > 2) {
                throw std::invalid_argument("only one device may be specified for mmproj");
            }
            params.mmproj_use_gpu = true;
            params.mmproj_device  = devices.front();
        }
    ).set_examples(mmproj_examples).set_env("MTMD_BACKEND_DEVICE")); // no LLAMA_ARG_ prefix for backward compatibility reason
    add_opt(common_arg(
        {"--image", "--audio", "--video"}, "FILE",
        "path to an image, audio, or video file. use with multimodal models, use comma-separated values for multiple files\n",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.image.emplace_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--image-min-tokens"}, "N",
        "minimum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)",
        [](common_params & params, int value) {
            params.image_min_tokens = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_IMAGE_MIN_TOKENS"));
    add_opt(common_arg(
        {"--image-max-tokens"}, "N",
        "maximum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)",
        [](common_params & params, int value) {
            params.image_max_tokens = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_IMAGE_MAX_TOKENS"));
    add_opt(common_arg(
        {"--mtmd-batch-max-tokens"}, "N",
        string_format("maximum number of image tokens per batch when encoding images (default: %d)", params.mtmd_batch_max_tokens),
        [](common_params & params, int value) {
            params.mtmd_batch_max_tokens = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MTMD_BATCH_MAX_TOKENS"));
    add_opt(common_arg(
        {"--mmproj-reuse"},
        {"--no-mmproj-reuse"},
        string_format("a picture that an earlier request had is not decoded and resized again to count its tokens, only if it has "
                      "to be encoded (default: %s)", params.mmproj_reuse ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_reuse = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MMPROJ_REUSE"));
    add_opt(common_arg(
        {"--mmproj-cache-mib"}, "N",
        string_format("host memory in MiB for encoder outputs of pictures, so that a picture that has to be read again (edited "
                      "message, other slot) is not encoded again; taken only as pictures come in; 0 = off, -1 = up to %d, less or none when "
                      "little RAM is free at start (default: %d)", COMMON_MMPROJ_CACHE_MAX_MIB, params.mmproj_cache_mib),
        [](common_params & params, int value) {
            if (value < COMMON_MMPROJ_CACHE_AUTO) {
                throw std::invalid_argument("--mmproj-cache-mib must be -1 (auto), 0 (off) or more");
            }
            params.mmproj_cache_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MMPROJ_CACHE_MIB"));
    add_opt(common_arg(
        {"--video-fps"}, "N",
        string_format("target video frame rate (default: %.1f)", params.video_fps),
        [](common_params & params, const std::string & value) {
            params.video_fps = std::stof(value);
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_FPS"));
    add_opt(common_arg(
        {"--video-timestamp-interval"}, "N",
        string_format("interval in milliseconds between text timestamps (default: %" PRId64 ")", params.video_timestamp_interval_ms),
        [](common_params & params, int value) {
            params.video_timestamp_interval_ms = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_TIMESTAMP_INTERVAL"));
    add_opt(common_arg(
        {"--video-ffmpeg-dir"}, "DIR",
        "path to the directory containing ffmpeg and ffprobe (default: search in PATH)",
        [](common_params & params, const std::string & value) {
            params.video_ffmpeg_bin_dir = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_FFMPEG_DIR"));
    add_opt(common_arg(
        {"--rpc"}, "SERVERS",
        "comma-separated list of RPC servers (host:port)",
        [](common_params & params, const std::string & value) {
            if (!llama_supports_rpc()) {
                throw std::invalid_argument("RPC not supported in this build");
            }
            add_rpc_devices(value);
            GGML_UNUSED(params);
        }
    ).set_env("LLAMA_ARG_RPC"));
    add_opt(common_arg(
        {"-lm", "--load-mode"}, "MODE",
        "model loading mode (default: auto)\n"
        "- auto: mmap, unless a device does not support it\n"
        "- none: no special loading mode\n"
        "- mmap: memory-map model (if mmap disabled, slower load but may reduce pageouts if not using mlock)\n"
        "- mlock: force system to keep model in RAM rather than swapping or compressing\n"
        "- mmap+mlock: mmap + force system to keep model in RAM rather than swapping or compressing\n"
        "- dio: use DirectIO if available\n",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "auto")       { params.load_mode = LLAMA_LOAD_MODE_AUTO;       }
            else if (value == "none")       { params.load_mode = LLAMA_LOAD_MODE_NONE;       }
            else if (value == "mmap")       { params.load_mode = LLAMA_LOAD_MODE_MMAP;       }
            else if (value == "mlock")      { params.load_mode = LLAMA_LOAD_MODE_MLOCK;      }
            else if (value == "mmap+mlock") { params.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK; }
            else if (value == "dio")        { params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;  }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_LOAD_MODE"));
    add_opt(common_arg(
        {"-lzm", "--lazy-mode"}, "MODE",
        "on-demand reading of certain tensors, for example per-layer embeddings (default: auto)\n"
        "- on: read the rows of such tensors from disk on demand instead of keeping them resident (requires mmap)\n"
        "- auto: on, but only for tensors larger than 4 GiB\n"
        "- off: always keep them resident",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "on")   { params.lazy_mode = LLAMA_LAZY_MODE_ON;   }
            else if (value == "auto") { params.lazy_mode = LLAMA_LAZY_MODE_AUTO; }
            else if (value == "off")  { params.lazy_mode = LLAMA_LAZY_MODE_OFF;  }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_LAZY_MODE"));
    add_opt(common_arg(
        {"--repack-cache"}, "DIR",
        "persist prepared host safetensors weights in a dedicated directory outside the model (Linux only; opt-in, may use tens of GiB)",
        [](common_params & params, const std::string & value) {
            if (value.empty()) {
                throw std::invalid_argument("repack cache directory must not be empty");
            }
            params.repack_cache = value;
        }
    ));
    add_opt(common_arg(
        {"--numa"}, "TYPE",
        "attempt optimizations that help on some NUMA systems\n"
        "- distribute: spread execution evenly over all nodes\n"
        "- isolate: only spawn threads on CPUs on the node that execution started on\n"
        "- numactl: use the CPU map provided by numactl\n"
        "- tp: tensor parallelism, split large CPU weights into node-local shards that are computed by the threads of their node (uses extra RAM, disables weight repacking)\n"
        "if run without this previously, it is recommended to drop the system page cache before using this\n"
        "see https://github.com/ggml-org/llama.cpp/issues/1437",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "distribute" || value == "") { params.numa = GGML_NUMA_STRATEGY_DISTRIBUTE; }
            else if (value == "isolate") { params.numa = GGML_NUMA_STRATEGY_ISOLATE; }
            else if (value == "numactl") { params.numa = GGML_NUMA_STRATEGY_NUMACTL; }
            else if (value == "tp") { params.numa = GGML_NUMA_STRATEGY_TP; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_NUMA"));
    add_opt(common_arg(
        {"-dev", "--device"}, "<dev1,dev2,..>",
        "comma-separated list of devices to use for offloading (none = don't offload)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            params.devices = parse_device_list(value);
        }
    ).set_env("LLAMA_ARG_DEVICE"));
    add_opt(common_arg(
        {"--list-devices"},
        "print list of available devices and exit",
        [](common_params &) {
            common_print_available_devices();
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"-ot", "--override-tensor"}, "<tensor name pattern>=<buffer type>,...",
        "override tensor buffer type", [](common_params & params, const std::string & value) {
            parse_tensor_buffer_overrides(value, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_OVERRIDE_TENSOR"));
    add_opt(common_arg(
        {"-cmoe", "--cpu-moe"},
        "keep Mixture of Experts (MoE) weights in the CPU (retains always-resident _exps_hot GPU buckets; use -ot to override)",
        [](common_params & params) {
            params.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
        }
    ).set_env("LLAMA_ARG_CPU_MOE"));
    add_opt(common_arg(
        {"-ncmoe", "--n-cpu-moe"}, "N|auto",
        "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU\n"
        "'auto': keep as many expert layers on the GPU as fit next to the KV cache and the compute buffers of the\n"
        "chosen -c/-ub (per --fit-target margin), the rest in the CPU; replaces -ngl and the MoE cache placement",
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.n_cpu_moe_auto = true;
                return;
            }
            const int n = std::stoi(value);
            if (n < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.n_cpu_moe_set = true;
            llm_add_n_cpu_ffn_overrides(n, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_N_CPU_MOE"));
    add_opt(common_arg(
        {"--moe-prefetch"}, "off|auto|1|2|3",
        "predict future MoE routes on the GPU and stage uncached experts behind demand copies (default: off)",
        [](common_params & params, const std::string & value) {
            if (value == "off") {
                params.moe_prefetch = 0;
            } else if (value == "auto") {
                params.moe_prefetch = -1;
            } else if (value == "1" || value == "2" || value == "3") {
                params.moe_prefetch = value[0] - '0';
            } else {
                throw std::invalid_argument("moe-prefetch must be off, auto, 1, 2, or 3");
            }
        }
    ).set_env("LLAMA_ARG_MOE_PREFETCH"));
    add_opt(common_arg(
        {"--moe-arena"}, "on|off",
        "store expert gate/up/down blocks together in pinned RAM (default: on when it fits with 7 GiB startup headroom)",
        [](common_params &, const std::string & value) {
            if (value != "on" && value != "off") { throw std::invalid_argument("expected on or off"); }
            common_set_env("LLAMA_MOE_ARENA", value);
        }
    ));
    add_opt(common_arg(
        {"--moe-ram-mib"}, "off|auto|N",
        "bounded hot-expert RAM tier budget in MiB for host MoE experts exceeding RAM (default: auto — engages only when host experts exceed usable RAM; off/0 disables; N sets an explicit MiB cap)",
        [](common_params &, const std::string & value) {
            if (value == "off" || value == "0" || value == "auto") {
                common_set_env("LLAMA_MOE_RAM_MIB", value);
                return;
            }
            char * end = nullptr;
            errno = 0;
            const long long mib = strtoll(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || mib <= 0 || mib > 16ll * 1024 * 1024) {
                throw std::invalid_argument("expected off, 0, auto, or a positive MiB budget");
            }
            common_set_env("LLAMA_MOE_RAM_MIB", value);
        }
    ).set_env("LLAMA_MOE_RAM_MIB"));
    add_opt(common_arg(
        {"--moe-ram-headroom-mib"}, "N",
        "RAM headroom in MiB left free when auto-sizing --moe-ram-mib (default: host RAM headroom)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const long long mib = strtoll(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || mib < 0 || mib > 16ll * 1024 * 1024) {
                throw std::invalid_argument("expected a non-negative MiB value");
            }
            common_set_env("LLAMA_MOE_RAM_TIER_HEADROOM_MIB", value);
        }
    ).set_env("LLAMA_MOE_RAM_TIER_HEADROOM_MIB"));
    add_opt(common_arg(
        {"--moe-ram-reserve-mib"}, "N",
        "extra page-cache reserve in MiB for non-expert host tensors (e.g. PLE table) when auto-sizing --moe-ram-mib (default: 0)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const long long mib = strtoll(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || mib < 0 || mib > 16ll * 1024 * 1024) {
                throw std::invalid_argument("expected a non-negative MiB value");
            }
            common_set_env("LLAMA_MOE_RAM_RESERVE_MIB", value);
        }
    ).set_env("LLAMA_MOE_RAM_RESERVE_MIB"));
    add_opt(common_arg(
        {"--moe-mirror-dir"}, "DIR",
        "directory holding a second-NVMe mirror copy of model shard files for dual-NVMe direct-I/O cold-expert striping "
        "(shards matched by basename and exact byte size; falls back to primary-only if absent)",
        [](common_params & params, const std::string & value) {
            params.moe_mirror_dir = value;
            common_set_env("LLAMA_MOE_MIRROR_DIR", value);
        }
    ).set_env("LLAMA_MOE_MIRROR_DIR"));
    add_opt(common_arg(
        {"--moe-cache-prior"}, "FLOAT",
        "decode-only additive router prior bonus for VRAM-cached MoE experts (default: 0 = off; 0.04 on Mistral 5 Nano, 0.10 fast opt-in, 0 = exact unbiased; prompt processing stays 100% unbiased)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const float v = strtof(value.c_str(), &end);
            if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
                throw std::invalid_argument("expected a finite float in [0, 10]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_BONUS", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_BONUS"));
    add_opt(common_arg(
        {"--moe-cache-prior-ram"}, "FLOAT",
        "decode-only additive router prior bonus for warm Host RAM-tier MoE experts (default: 0 = off; prompt processing stays 100% unbiased)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const float v = strtof(value.c_str(), &end);
            if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
                throw std::invalid_argument("expected a finite float in [0, 10]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_RAM_BONUS", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_RAM_BONUS"));
    add_opt(common_arg(
        {"--moe-cache-prior-protect-top"}, "N",
        "decode-only Cache-Prior protection: always keep the top N experts from unbiased router scores and apply prior bias only to remaining tail slots (default: 0 = off)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const long v = strtol(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || v < 0 || v > 64) {
                throw std::invalid_argument("expected an integer in [0, 64]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP"));
    add_opt(common_arg(
        {"--moe-cache-prior-code-dyn"}, {"--no-moe-cache-prior-code-dyn"},
        "decode-only dynamic token-detected coding-mode Cache-Prior protection with exponential decay (default: off; requires --moe-cache-prior > 0)",
        [](common_params &, bool value) {
            common_set_env("LLAMA_MOE_CACHE_PRIOR_CODE_DYN", value ? "1" : "0");
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_CODE_DYN"));
    add_opt(common_arg(
        {"--moe-cache-prior-code-prot-low"}, "N",
        "protect_top value used outside detected coding/JSON mode when --moe-cache-prior-code-dyn is on (default: 0)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const long v = strtol(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || v < 0 || v > 64) {
                throw std::invalid_argument("expected an integer in [0, 64]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_LOW", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_LOW"));
    add_opt(common_arg(
        {"--moe-cache-prior-code-prot-high"}, "N",
        "protect_top value used inside detected coding/JSON mode when --moe-cache-prior-code-dyn is on (default: 4)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const long v = strtol(value.c_str(), &end, 10);
            if (errno != 0 || end == value.c_str() || *end != '\0' || v < 0 || v > 64) {
                throw std::invalid_argument("expected an integer in [0, 64]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_HIGH", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_CODE_PROT_HIGH"));
    add_opt(common_arg(
        {"--moe-cache-prior-code-scale"}, "FLOAT",
        "effective Cache-Prior scale multiplier at full detected coding mode in [0, 1] (default: 1.0; smoothly lerped from prose scale)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const float v = strtof(value.c_str(), &end);
            if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 1.0f) {
                throw std::invalid_argument("expected a finite float in [0, 1]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_CODE_SCALE_CODE", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_CODE_SCALE_CODE"));
    add_opt(common_arg(
        {"--moe-cache-prior-layer-scale"}, "SPEC",
        "per-layer multiplier schedule for decode-only Cache-Prior bonus: comma-separated L floats in [0, 4], lo-hi:scale ranges, or file path (default: unset = uniform 1.0)",
        [](common_params &, const std::string & value) {
            if (value.empty()) {
                throw std::invalid_argument("expected non-empty float list, lo-hi:scale ranges, or file path");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE"));
    add_opt(common_arg(
        {"--moe-cache-prior-margin-tau"}, "FLOAT",
        "decode-only Cache-Prior token boundary margin gate: apply bonus only when unbiased p_(K) - p_(K+1) < tau (default: 0 = off)",
        [](common_params &, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const float v = strtof(value.c_str(), &end);
            if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
                throw std::invalid_argument("expected a finite float in [0, 10]");
            }
            common_set_env("LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU", value);
        }
    ).set_env("LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU"));
    add_opt(common_arg(
        {"--moe-profile"}, "FILE",
        "warm the startup card hot set from measured expert usage (fn/fast profile format)",
        [](common_params &, const std::string & value) { common_set_env("GGML_MOE_CACHE_PROFILE_LOAD", value); }
    ));
    add_opt(common_arg(
        {"--moe-cpu-split"}, {"--no-moe-cpu-split"},
        "host CPU threads compute part of each layer's experts that are not in VRAM, instead of copying their "
        "weights over PCIe (expert cache with hit-first only; default: on for Flash-Next models)",
        [](common_params &, bool value) { common_set_env("GGML_MOE_CPU_SPLIT", value ? "1" : "0"); }
    ));
    add_opt(common_arg(
        {"--embd-host"}, {"--embd-gpu", "--no-embd-host"},
        "keep untied token_embd.weight pinned in host RAM and serve small GET_ROWS lookups directly on CUDA "
        "via zero-copy mapped host memory (default: on; safely declines tied embeddings)",
        [](common_params &, bool value) { common_set_env("LLAMA_EMBD_HOST", value ? "1" : "0"); }
    ).set_env("LLAMA_EMBD_HOST"));
    add_opt(common_arg(
        {"--moe-cpu-share"}, "F",
        "force the CPU share of missed expert projections (0..1, rounded up per layer, within CPU work caps; "
        "requires CPU split, includes partial experts; default: auto)",
        [](common_params &, const std::string & value) {
            size_t end = 0;
            const float share = std::stof(value, &end);
            if (end != value.size() || !(share >= 0.0f && share <= 1.0f)) {
                throw std::invalid_argument("--moe-cpu-share must be a number in [0, 1]");
            }
            common_set_env("LLAMA_MOE_CPU_SHARE", value);
        }
    ).set_env("LLAMA_MOE_CPU_SHARE"));
    add_opt(common_arg(
        {"--moe-cache"}, "MODE",
        "adaptively cache the hottest CPU-resident MoE experts in spare VRAM "
        "(default: auto; auto = preserve weight repacking; on = automatic budget without weight repacking; "
        "soft = try spare VRAM first, evict experts only as needed; "
        "off/0 = disabled; N = VRAM budget in MiB per device without weight repacking). "
        "off also disables the expert cache sizes (--moe-cache-mib, --moe-cache-dev-mib, --moe-cache-slots, --moe-cache-draft-mib) "
        "given at the same or a lower layer (config file < environment < command line): a command-line off beats everything, "
        "a size given on the command line beats an off from the environment or config file (main and draft sizes are judged apart). "
        "Router mode: models.ini options and router command-line flags reach each model process as command-line flags",
        [](common_params & params, const std::string & value) {
            params.moe_cache.mode_explicit = true;
            params.moe_cache.fit_selected = false;
            params.moe_cache.user_off = value == "off" || value == "0"; // last one wins; resolved after parsing (see below)
            params.moe_cache.off_layer = params.moe_cache.user_off ? params.moe_cache.parse_layer : -1;

            if (value == "off" || value == "0") {
                params.moe_cache.mode       = COMMON_MOE_CACHE_MODE_OFF;
                params.moe_cache.budget_mib = 0;
            } else if (value == "auto") {
                params.moe_cache.mode       = COMMON_MOE_CACHE_MODE_AUTO;
                params.moe_cache.budget_mib = 0;
            } else if (value == "soft") {
                params.moe_cache.mode       = COMMON_MOE_CACHE_MODE_SOFT;
                params.moe_cache.budget_mib = 0;
            } else if (value == "on") {
                params.moe_cache.mode       = COMMON_MOE_CACHE_MODE_ON;
                params.moe_cache.budget_mib = 0;
            } else {
                char * end = nullptr;
                errno = 0;
                const long long budget_mb = strtoll(value.c_str(), &end, 10);
                if (errno != 0 || end == value.c_str() || *end != '\0' ||
                    budget_mb <= 0 || budget_mb > 1024 * 1024) {
                    throw std::invalid_argument("expected auto, on, off, 0, or a positive MiB budget");
                }
                params.moe_cache.mode       = COMMON_MOE_CACHE_MODE_ON;
                params.moe_cache.budget_mib = (size_t)budget_mb;
            }
        }
    ).set_env("LLAMA_ARG_MOE_CACHE"));
    add_opt(common_arg(
        {"--spec-moe-keep"}, "N",
        "MTP draft only: experts the router picks at rank >= N run only when they are already resident in VRAM "
        "(--moe-cache); the others are left out of the draft. The verify pass is unchanged, so output is unchanged; "
        "only the draft acceptance can move (default: -1, off)",
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("expected -1 (off) or N >= 0");
            }
            params.moe_draft_keep = value;
        }
    ).set_env("LLAMA_ARG_SPEC_MOE_KEEP"));
    add_opt(common_arg(
        {"--moe-keep-map"}, "MAP",
        "LOSSY, changes answers: main-model experts at route rank >= N that are not resident in VRAM are left out. "
        "MAP = N (every layer) or a list of L:N, A-B:N, *:N (e.g. 0-11:10,12-47:5); unlisted layers keep every expert "
        "(default: off)",
        [](common_params & params, const std::string & value) {
            int32_t keep_default = -1;
            std::vector<int32_t> keep_layer;
            std::string error;
            if (!llama_parse_moe_keep_map(value.c_str(), 65536, keep_default, keep_layer, error)) {
                throw std::invalid_argument(error);
            }
            params.moe_keep_map = value;
        }
    ).set_env("LLAMA_ARG_MOE_KEEP_MAP"));
    common_arg skip_preset(
        {"--moe-skip"}, "[on|off]",
        "LOSSY: skip the lightest experts that are not in VRAM (recommended settings). "
        "Bare flag: budget 0.15, rank floor 5; off disables skipping. Detailed flags override the preset.",
        [](common_params & params, const std::string & value) {
            if (value != "on" && value != "off") {
                throw std::invalid_argument("--moe-skip expects on or off");
            }
            params.moe_cache.skip_preset = value == "on" ? 1 : 0;
        });
    skip_preset.value_optional_default = "on";
    add_opt(skip_preset.set_env("LLAMA_ARG_MOE_SKIP"));
    add_opt(common_arg(
        {"--moe-skip-tail"}, "N", "", // legacy scripts only; deliberately absent from help
        [](common_params & params, int value) {
            if (value < 0 || value > 9) {
                throw std::invalid_argument("--moe-skip-tail must be in [0, 9]");
            }
            params.moe_cache.skip_tail = value;
            params.moe_cache.skip_tail_explicit = true;
        }
    ).set_env("LLAMA_ARG_MOE_SKIP_TAIL"));
    add_opt(common_arg(
        {"--moe-skip-budget"}, "F",
        "LOSSY, changes answers: in a single-sequence decode or verify window, leave out the lightest experts that are "
        "not resident in VRAM while their summed router weight stays at or below F; resident experts are always "
        "computed and the remaining weights are not renormalized. Prompt processing is never affected. "
        "0 = off, max 0.25 (default: 0)",
        [](common_params & params, const std::string & value) {
            char * end = nullptr;
            const float budget = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end != 0 || !std::isfinite(budget) || budget < 0.0f || budget > 0.25f) {
                throw std::invalid_argument("--moe-skip-budget must be a number in [0, 0.25]");
            }
            params.moe_cache.skip_budget = budget;
            params.moe_cache.skip_budget_explicit = true;
        }
    ).set_env("LLAMA_ARG_MOE_SKIP_BUDGET"));
    add_opt(common_arg(
        {"--moe-skip-rank-floor"}, "N",
        "Protect the first N ranked experts when using a cumulative --moe-skip-budget (0..10, default: 0)",
        [](common_params & params, int value) {
            if (value < 0 || value > 10) {
                throw std::invalid_argument("--moe-skip-rank-floor must be in [0, 10]");
            }
            params.moe_cache.skip_rank_floor = value;
        }
    ).set_env("LLAMA_ARG_MOE_SKIP_RANK_FLOOR"));
    add_opt(common_arg(
        {"--moe-cache-mib"}, "N",
        "GPU cache size in MiB for the MoE experts kept in the CPU. with multiple GPUs, it is split among them with surplus redistribution (default: auto-size per GPU from free VRAM, LLAMA_MOE_CACHE_AUTO=0 or LLAMA_MOE_CACHE_AUTO_MULTI=0 = off; 0 = off; ignored under --moe-cache off from the same or a lower layer)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.moe_cache_size = value == 0 ? SIZE_MAX : (size_t) value*1024*1024; // fork (INKSMALL2): explicit 0 = off, not auto
            params.moe_cache.size_layer = std::max(params.moe_cache.size_layer, params.moe_cache.parse_layer);
        }
    ).set_env("LLAMA_ARG_MOE_CACHE_MIB"));
    add_opt(common_arg(
        {"--moe-cache-cpu-share"}, "F",
        string_format("share of the MoE cache misses that the CPU computes from the host experts instead of uploading them to the GPU once the cache is full, from 0 to 1 (default: %.2f)", (double) params.moe_cache_cpu_share),
        [](common_params & params, const std::string & value) {
            const float share = std::stof(value);
            if (share < 0.0f || share > 1.0f) {
                throw std::invalid_argument("invalid value");
            }
            params.moe_cache_cpu_share = share;
        }
    ).set_env("LLAMA_ARG_MOE_CACHE_CPU_SHARE"));
    // fork (INKCACHEUX) GS1/GS4/#249: expert-cache controls, each sets the env var the cache reads (src/llama-moe-cache-policy.h)
    {
        add_opt(common_arg(
            {"--moe-cache-dev-mib"}, "A,B,..",
            "MoE cache MiB per GPU (one value applies to every GPU); replaces the --moe-cache-mib total and its split",
            [](common_params & params, const std::string & value) {
                if (value.empty()) {
                    throw std::invalid_argument("invalid MiB list");
                }
                double total = 0;
                for (const char * p = value.c_str(); *p; ) {
                    char * end = nullptr;
                    const double v = strtod(p, &end);
                    if (end == p || !std::isfinite(v) || v < 0.0 || (*end != ',' && *end != '\0') || (*end == ',' && end[1] == '\0')) {
                        throw std::invalid_argument("invalid MiB list");
                    }
                    total += v;
                    p = *end == ',' ? end + 1 : end;
                }
                if (params.moe_cache_size == 0 || params.moe_cache_size == SIZE_MAX) {
                    params.moe_cache_size = (size_t) std::max(1.0, total)*1024*1024; // build the cache; the list sets the sizes
                }
                params.moe_cache.size_layer = std::max(params.moe_cache.size_layer, params.moe_cache.parse_layer);
                common_set_env("LLAMA_MOE_CACHE_DEV_MIB", value);
            }
        ));
        add_opt(common_arg(
            {"--moe-cache-slots"}, "N",
            "MoE cache: a fixed number of expert slots per layer group instead of a byte budget (wins over --moe-cache-dev-mib)",
            [](common_params & params, int value) {
                if (value <= 0) {
                    throw std::invalid_argument("invalid value");
                }
                if (params.moe_cache_size == 0 || params.moe_cache_size == SIZE_MAX) {
                    params.moe_cache_size = 1024*1024; // build the cache; LLAMA_MOE_CACHE_SLOTS sets the slot count
                }
                params.moe_cache.size_layer = std::max(params.moe_cache.size_layer, params.moe_cache.parse_layer);
                common_set_env("LLAMA_MOE_CACHE_SLOTS", std::to_string(value));
            }
        ));
        add_opt(common_arg(
            {"--moe-cache-layers"}, "LIST",
            "MoE cache: only cache these layers, e.g. 0,4-20 (default: every layer with host experts)",
            [](common_params &, const std::string & value) {
                common_set_env("LLAMA_MOE_CACHE_LAYERS", value);
            }
        ));
        add_opt(common_arg(
            {"--moe-cache-stats"},
            "MoE cache: log hits, misses and uploads for each request",
            [](common_params &) {
                common_set_env("LLAMA_MOE_CACHE_REQ_STATS", "1");
            }
        ));
        add_opt(common_arg(
            {"--moe-cache-draft-mib"}, "N",
            "MoE cache for a separate draft model, in MiB (default: off; --moe-cache off disables it too, see --moe-cache)",
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("invalid value");
                }
                params.moe_cache.draft_layer = std::max(params.moe_cache.draft_layer, params.moe_cache.parse_layer);
                common_set_env("LLAMA_MOE_CACHE_DRAFT_MIB", std::to_string(value));
            }
        ));
        add_opt(common_arg(
            {"--moe-cache-heat"}, "FNAME",
            "MoE cache: expert heat profile, loaded at start to warm the cache and saved at exit and when idle",
            [](common_params &, const std::string & value) {
                common_set_env("LLAMA_MOE_CACHE_HEAT", value);
            }
        ));
        add_opt(common_arg(
            {"--moe-warmboot-profile"}, "PATH|auto|off",
            "MoE cache: persistent hot-expert warm-boot profile (default: auto; disabled when LLAMA_ARG_NO_CACHE_DISK=1 unless explicitly set; PATH selects a profile file, off disables)",
            [](common_params &, const std::string & value) {
                common_set_env("LLAMA_MOE_WARMBOOT_PROFILE", value);
            }
        ).set_env("LLAMA_MOE_WARMBOOT_PROFILE"));
        add_opt(common_arg(
            {"--moe-cache-split"}, "minimax|sched",
            "MoE cache: choose the CPU/PCIe split of the misses from measured costs (needs --moe-cache-cpu-share > 0)",
            [](common_params &, const std::string & value) {
                if (value != "minimax" && value != "sched") {
                    throw std::invalid_argument("invalid value, must be minimax or sched");
                }
                common_set_env("LLAMA_MOE_CACHE_SPLIT", value);
            }
        ));
    }
    add_opt(common_arg(
        {"-ncffn", "--n-cpu-ffn"}, "N",
        "keep the dense FFN weights of the first N layers in the CPU\n"
        "(dense models; for MoE expert weights use --n-cpu-moe)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            llm_add_n_cpu_ffn_overrides(value, LLM_FFN_DENSE_REGEX, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_N_CPU_FFN"));
    GGML_ASSERT(params.n_gpu_layers < 0); // string_format would need to be extended for a default >= 0
    add_opt(common_arg(
        {"-ngl", "--gpu-layers", "--n-gpu-layers"}, "N",
        string_format("max. number of layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)", params.n_gpu_layers == -1 ? "auto" : "all"),
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.n_gpu_layers = -1;
            } else if (value == "all") {
                params.n_gpu_layers = -2;
            } else {
                params.n_gpu_layers = std::stoi(value);
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: no usable GPU found, --gpu-layers option will be ignored\n");
                fprintf(stderr, "warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                fprintf(stderr, "warning: consult docs/build.md for compilation instructions\n");
            }
        }
    ).set_env("LLAMA_ARG_N_GPU_LAYERS"));
    add_opt(common_arg(
        {"-sm", "--split-mode"}, "{none,layer,row,tensor,replica}",
        "how to split the model across multiple GPUs, one of:\n"
        "- none: use one GPU only\n"
        "- layer (default): split layers and KV across GPUs (pipelined)\n"
        "- row: split weight across GPUs by rows (parallelized)\n"
        "- tensor: split weights and KV across GPUs (parallelized, EXPERIMENTAL)\n"
        "- replica: llama-server only, run one full model+KV replica per GPU for zero-PCIe multi-user throughput",
        [](common_params & params, const std::string & value) {
            params.split_mode_explicit = true;
            if (value == "none") {
                params.split_mode = LLAMA_SPLIT_MODE_NONE;
            } else if (value == "layer") {
                params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            } else if (value == "row") {
                params.split_mode = LLAMA_SPLIT_MODE_ROW;
            } else if (value == "tensor") {
                params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            } else if (value == "replica") {
                params.split_mode = LLAMA_SPLIT_MODE_REPLICA;
            } else {
                throw std::invalid_argument("invalid value");
            }
            // -sm tensor + the CUDA Q4 aux-stream overlap plan corrupts Qwen4 output with speculative decoding at -np >= 3
            // (missing fence between the side-stream runs and the tensor-split AllReduce; tracking: MCARD083 TSPFENCE).
            // Set here, at argument parsing, so it lands before ANY backend work (e.g. the --mmproj warm-up graph, which
            // fixes ggml-cuda's function-local statics). An explicit non-empty GGML_CUDA_Q4_AUX_STREAM wins.
            common_tensor_split_aux_stream_guard(params.split_mode == LLAMA_SPLIT_MODE_TENSOR);
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting the split mode has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_SPLIT_MODE"));
    add_opt(common_arg(
        {"--replicas"}, "{auto,off,N}",
        "multi-GPU replica mode in llama-server (default: auto, enable one full replica per GPU when n_parallel >= 2 "
        "and the model+KV fit on a single GPU; LLAMA_REPLICA_AUTO=0 disables auto-activation)",
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.replicas = -1;
            } else if (value == "off" || value == "0") {
                params.replicas = 0;
            } else {
                size_t pos = 0;
                const int n = std::stoi(value, &pos);
                if (pos != value.size() || n < 1) {
                    throw std::invalid_argument("expected auto, off, or positive integer >= 1");
                }
                params.replicas = n;
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_REPLICAS"));
    add_opt(common_arg(
        {"-ts", "--tensor-split"}, "N0,N1,N2,...",
        "fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1",
        [](common_params & params, const std::string & value) {
            std::string arg_next = value;

            // split string by , and /
            const std::regex regex{ R"([,/]+)" };
            std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
            std::vector<std::string> split_arg{ it, {} };
            if (split_arg.size() > llama_max_devices()) {
                throw std::invalid_argument(
                    string_format("got %zu input configs, but system only has %zu devices", split_arg.size(), llama_max_devices())
                );
            }
            for (size_t i = 0; i < llama_max_devices(); ++i) {
                if (i < split_arg.size()) {
                    params.tensor_split[i] = std::stof(split_arg[i]);
                } else {
                    params.tensor_split[i] = 0.0f;
                }
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting a tensor split has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_TENSOR_SPLIT"));
    add_opt(common_arg(
        {"-mg", "--main-gpu"}, "INDEX",
        string_format("the GPU to use for the model (with split-mode = none), or for intermediate results and KV (with split-mode = row) (default: %d)", params.main_gpu),
        [](common_params & params, int value) {
            params.main_gpu = value;
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting the main GPU has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_MAIN_GPU"));
    add_opt(common_arg(
        { "-fit", "--fit" }, "[on|off]",
        string_format("whether to adjust unset arguments to fit in device memory ('on' or 'off', default: '%s')", params.fit_params ? "on" : "off"),
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.fit_params = true;
            } else if (is_falsey(value)) {
                params.fit_params = false;
            } else {
                throw std::runtime_error(
                    string_format("error: unknown value for --fit: '%s'\n", value.c_str()));
            }
            params.fit_ram_only = false; // an explicit fit setting replaces the launcher RAM-only default
        }
    ).set_env("LLAMA_ARG_FIT"));
    add_opt(common_arg(
        { "-fitp", "--fit-print" }, "[on|off]",
        string_format("print the estimated required memory ('on' or 'off', default: '%s')", params.fit_params_print ? "on" : "off"),
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.fit_params_print = true;
            } else if (is_falsey(value)) {
                params.fit_params_print = false;
            } else {
                throw std::runtime_error(
                    string_format("error: unknown value for --fit-print: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_FIT_PARAMS}).set_env("LLAMA_ARG_FIT_ESTIMATE"));
    add_opt(common_arg(
        { "-fitt", "--fit-target" }, "MiB0,MiB1,MiB2,...",
        string_format("target margin per device for --fit, comma-separated list of values, "
            "single value is broadcast across all devices; automatic: 500 MiB headless, 800 MiB with a display or unknown display state; "
            "with cells of the KV cache in host memory (--kv-tier) the server may keep about 300 to 500 MiB less than asked"),
        [](common_params & params, const std::string & value) {
            std::string arg_next = value;

            // split string by , and /
            const std::regex regex{ R"([,/]+)" };
            std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
            std::vector<std::string> split_arg{ it, {} };
            if (split_arg.size() > llama_max_devices()) {
                throw std::invalid_argument(
                    string_format("got %zu input configs, but system only has %zu devices", split_arg.size(), llama_max_devices())
                );
            }
            std::vector<size_t> targets;
            for (const std::string & part : split_arg) {
                if (part.empty() || part.find_first_not_of("0123456789") != std::string::npos) {
                    throw std::invalid_argument("fit target must be a nonnegative whole number of MiB");
                }
                const uint64_t mib = std::stoull(part);
                if (mib > std::min<uint64_t>(SIZE_MAX, INT64_MAX) / (1024 * 1024)) {
                    throw std::invalid_argument("fit target exceeds the supported size");
                }
                targets.push_back(size_t(mib) * 1024 * 1024);
            }
            params.card_preset_fit_target = false;
            if (targets.size() == 1) {
                std::fill(params.fit_params_target.begin(), params.fit_params_target.end(), targets[0]);
                params.fit_params_target_explicit = true;
                return;
            }
            for (size_t i = 0; i < targets.size(); i++) {
                params.fit_params_target[i] = targets[i];
            }
            params.fit_params_target_explicit = true;
        }
    ).set_env("LLAMA_ARG_FIT_TARGET"));
    add_opt(common_arg(
        { "-fitc", "--fit-ctx" }, "N",
        string_format("minimum ctx size that can be set by --fit option, default: %" PRIu32, params.fit_params_min_ctx),
        [](common_params & params, int value) {
            params.fit_params_min_ctx = value;
        }
    ).set_env("LLAMA_ARG_FIT_CTX"));
    add_opt(common_arg(
        { "--min-free-vram-mib" }, "MiB",
        string_format("minimum free dedicated VRAM headroom in MiB after model, KV, and drafter load to prevent shared-memory spillover "
            "(default: %d MiB warning on this platform; explicit value or LLAMA_MIN_FREE_VRAM_MIB enforces refusal unless LLAMA_DEFAULTS=legacy; 0 disables)",
            common_default_min_free_vram_mib()),
        [](common_params & params, const std::string & value) {
            bool is_explicit = false;
            const int32_t mib = common_resolve_min_free_vram_mib(-1, value.c_str(), &is_explicit);
            if (!is_explicit) {
                throw std::invalid_argument("invalid --min-free-vram-mib value: expected a non-negative integer number of MiB (0 disables)");
            }
            params.min_free_vram_mib = mib;
        }
    ));
    add_opt(common_arg(
        {"--check-tensors"},
        string_format("check model tensor data for invalid values (default: %s)", params.check_tensors ? "true" : "false"),
        [](common_params & params) {
            params.check_tensors = true;
        }
    ));
    add_opt(common_arg(
        {"--override-kv"}, "KEY=TYPE:VALUE,...",
        "advanced option to override model metadata by key. to specify multiple overrides, either use comma-separated values.\n"
        "types: int, float, bool, str. example: --override-kv tokenizer.ggml.add_bos_token=bool:false,tokenizer.ggml.add_eos_token=bool:false",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                if (!string_parse_kv_override(item.c_str(), params.kv_overrides)) {
                    throw std::runtime_error(string_format("error: Invalid type for KV override: %s\n", item.c_str()));
                }
            }
        }
    ));
    add_opt(common_arg(
        {"--op-offload"},
        {"--no-op-offload"},
        string_format("whether to offload host tensor operations to device (default: %s)", params.no_op_offload ? "false" : "true"),
        [](common_params & params, bool value) {
            params.no_op_offload = !value;
            params.op_offload_explicit = true;
        }
    ));
    add_opt(common_arg(
        {"--lora"}, "FNAME",
        "path to LoRA adapter (use comma-separated values to load multiple adapters)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.lora_adapters.push_back({ item, 1.0, "", "", nullptr });
            }
        }
        // we define this arg on both COMMON and EXPORT_LORA, so when showing help message of export-lora, it will be categorized as "example-specific" arg
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA}));
    add_opt(common_arg(
        {"--lora-scaled"}, "FNAME:SCALE,...",
        "path to LoRA adapter with user defined scaling (format: FNAME:SCALE,...)\n"
        "note: use comma-separated values",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                auto parts = string_split<std::string>(item, ':');
                if (parts.size() != 2) {
                    throw std::invalid_argument("lora-scaled format: FNAME:SCALE");
                }
                params.lora_adapters.push_back({ parts[0], std::stof(parts[1]), "", "", nullptr });
            }
        }
        // we define this arg on both COMMON and EXPORT_LORA, so when showing help message of export-lora, it will be categorized as "example-specific" arg
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA}));
    add_opt(common_arg(
        {"--control-vector"}, "FNAME",
        "add a control vector\nnote: use comma-separated values to add multiple control vectors\n"
        "note: a GLP file is applied with the mode and the strength stored in the file",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.control_vectors.push_back({ 1.0f, item, /* scale_explicit */ false });
            }
        }
    ));
    add_opt(common_arg(
        {"--control-vector-scaled"}, "FNAME:SCALE,...",
        "add a control vector with user defined scaling SCALE\n"
        "note: use comma-separated values (format: FNAME:SCALE,...)\n"
        "note: SCALE replaces the default strength of a GLP file",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                auto parts = string_split<std::string>(item, ':');
                if (parts.size() != 2) {
                    throw std::invalid_argument("control-vector-scaled format: FNAME:SCALE");
                }
                params.control_vectors.push_back({ std::stof(parts[1]), parts[0], /* scale_explicit */ true });
            }
        }
    ));
    add_opt(common_arg(
        {"--control-vector-layer-range"}, "START", "END",
        "layer range to apply the control vector(s) to, start and end inclusive",
        [](common_params & params, const std::string & start, const std::string & end) {
            params.control_vector_layer_start = std::stoi(start);
            params.control_vector_layer_end = std::stoi(end);
        }
    ));
    add_opt(common_arg(
        {"--cvec-mode", "--control-vector-mode"}, "{add,project,project-pos}",
        "control vector application mode: add (default, x <- x + v), project (orthogonal projection, x <- x - s * sum_j (x.d_j) d_j), or project-pos (positive half-space projection, x <- x - s * sum_j max(0, x.d_j) d_j)",
        [](common_params & params, const std::string & value) {
            if (value == "add") {
                params.control_vector_mode = LLAMA_CVEC_MODE_ADD;
            } else if (value == "project") {
                params.control_vector_mode = LLAMA_CVEC_MODE_PROJECT;
            } else if (value == "project-pos") {
                params.control_vector_mode = LLAMA_CVEC_MODE_PROJECT_POS;
            } else {
                throw std::invalid_argument("control-vector-mode must be one of: add, project, project-pos");
            }
        }
    ).set_env("LLAMA_ARG_CVEC_MODE"));
    add_opt(common_arg(
        {"--cvec-think"}, "START[:DEADLINE]",
        "the control vector acts inside the thinking block only, on its tokens after the first START ones and up to token DEADLINE (default: to the end of the block), "
        "and only for requests with \"cvec_think\": true (default: off, it acts on every token of every request)",
        [](common_params & params, const std::string & value) {
            const auto parts = string_split<std::string>(value, ':');
            params.control_vector_think_start    = std::stoi(parts[0]);
            params.control_vector_think_deadline = parts.size() > 1 ? std::stoi(parts[1]) : -1;
            if (parts.size() > 2 || params.control_vector_think_start < 0 ||
                    (parts.size() == 2 && params.control_vector_think_deadline <= params.control_vector_think_start)) {
                throw std::invalid_argument("cvec-think format: START[:DEADLINE] with 0 <= START < DEADLINE");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cvec-think-all"},
        "with --cvec-think: also for requests that do not set \"cvec_think\" (default: off)",
        [](common_params & params) {
            params.control_vector_think_all = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    {
        common_arg decensor_opt(
            {"--decensor", "--auto-decensor"}, "[auto|off|pull[:FAMILY]|hf:REPO:FILE|PATH.gguf]",
            "runtime orthogonal-projection refusal removal (default: off; bare --decensor = auto, extracts once & caches to disk)\n"
            "note: PATH.gguf and hf:REPO:FILE can also be a GLP file",
            [](common_params & params, const std::string & value) {
                if (common_decensor_spec_is_off(value)) {
                    params.decensor_spec.clear();
                } else if (common_decensor_spec_is_auto(value)) {
                    params.decensor_spec = "auto";
                } else {
                    params.decensor_spec = value;
                }
            }
        );
        decensor_opt.value_optional_default = "auto";
        add_opt(decensor_opt.set_env("LLAMA_ARG_DECENSOR"));
    }
    add_opt(common_arg(
        {"--decensor-dir", "--auto-decensor-dir"}, "DIR",
        "directory for cached --decensor maps (default: platform cache dir or LLAMA_DECENSOR_CACHE)",
        [](common_params & params, const std::string & value) {
            params.decensor_dir = value;
        }
    ).set_env("LLAMA_DECENSOR_CACHE"));
    add_opt(common_arg(
        {"--decensor-repo"}, "REPO",
        "Hugging Face repo (owner/repo) for --decensor pull (default: LLAMA_DECENSOR_REPO)",
        [](common_params & params, const std::string & value) {
            params.decensor_repo = value;
        }
    ).set_env("LLAMA_DECENSOR_REPO"));
    add_opt(common_arg(
        {"--decensor-strength", "--auto-decensor-strength"}, "SCALE",
        "linear projection strength for --decensor (default: 1.0, or the strength stored in a GLP file)",
        [](common_params & params, const std::string & value) {
            char * end = nullptr;
            errno = 0;
            const float v = std::strtof(value.c_str(), &end);
            if (errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0f) {
                throw std::invalid_argument("expected a finite non-negative float for --decensor-strength");
            }
            params.decensor_strength = v;
            params.decensor_strength_explicit = true;
        }
    ).set_env("LLAMA_ARG_DECENSOR_STRENGTH"));
    add_opt(common_arg(
        {"-a", "--alias"}, "STRING",
        "set model name aliases, comma-separated (to be used by API)",
        [](common_params & params, const std::string & value) {
            for (auto & alias : string_split<std::string>(value, ',')) {
                alias = string_strip(alias);
                if (!alias.empty()) {
                    params.model_alias.insert(alias);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ALIAS"));
    add_opt(common_arg(
        {"--tags"}, "STRING",
        "set model tags, comma-separated (informational, not used for routing)",
        [](common_params & params, const std::string & value) {
            for (auto & tag : string_split<std::string>(value, ',')) {
                tag = string_strip(tag);
                if (!tag.empty()) {
                    params.model_tags.insert(tag);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TAGS"));
    add_opt(common_arg(
        {"-m", "--model"}, "FNAME",
        ex == LLAMA_EXAMPLE_EXPORT_LORA
            ? "model path from which to load base model"
            : "model path to load",
        [](common_params & params, const std::string & value) {
            params.model.path = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL"));
    add_opt(common_arg(
        {"--ple", "--shard"}, "FNAME,...",
        "extra GGUF shards for the model, comma separated; may be given more than once\n"
        "paths may live anywhere, including on different drives; --ple is an alias for --shard",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.model.shards.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON}).set_env("LLAMA_ARG_SHARD"));
    add_opt(common_arg(
        {"-mu", "--model-url"}, "MODEL_URL",
        "model download url (default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.url = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL_URL"));
    add_opt(common_arg(
        { "-dr", "--docker-repo" }, "[<repo>/]<model>[:quant]",
        "Docker Hub model repository. repo is optional, default to ai/. quant is optional, default to :latest.\n"
        "example: gemma3\n"
        "(default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.docker_repo = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_DOCKER_REPO"));
    add_opt(common_arg(
        {"-hf", "-hfr", "--hf-repo"}, "<user>/<model>[:quant]",
        "Hugging Face model repository; quant is optional, case-insensitive, default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M doesn't exist.\n"
        "mmproj is also downloaded automatically if available. to disable, add --no-mmproj\n"
        "example: ggml-org/GLM-4.7-Flash-GGUF:Q4_K_M\n"
        "(default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.hf_repo = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_HF_REPO"));
    add_opt(common_arg(
        {"-hff", "--hf-file"}, "FILE",
        "Hugging Face model file. If specified, it will override the quant in --hf-repo (default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.hf_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_HF_FILE"));
    add_opt(common_arg(
        {"-hft", "--hf-token"}, "TOKEN",
        "Hugging Face access token (default: value from HF_TOKEN environment variable)",
        [](common_params & params, const std::string & value) {
            params.hf_token = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("HF_TOKEN"));
    add_opt(common_arg(
        {"--mtp"},
        "also download the multi-token prediction (MTP) head, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--dflash"},
        "also download the DFlash sidecar, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--eagle3"},
        "also download the Eagle3 sidecar, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--context-file"}, "FNAME",
        "file to load context from (use comma-separated values to specify multiple files)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                std::ifstream file(item, std::ios::binary);
                if (!file) {
                    throw std::runtime_error(string_format("error: failed to open file '%s'\n", item.c_str()));
                }
                params.context_files.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--chunk-size"}, "N",
        string_format("minimum length of embedded text chunks (default: %d)", params.chunk_size),
        [](common_params & params, int value) {
            params.chunk_size = value;
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--chunk-separator"}, "STRING",
        string_format("separator between chunks (default: '%s')", params.chunk_separator.c_str()),
        [](common_params & params, const std::string & value) {
            params.chunk_separator = value;
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--junk"}, "N",
        string_format("number of times to repeat the junk text (default: %d)", params.n_junk),
        [](common_params & params, int value) {
            params.n_junk = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PASSKEY, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"--pos"}, "N",
        string_format("position of the passkey in the junk text (default: %d)", params.i_pos),
        [](common_params & params, int value) {
            params.i_pos = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PASSKEY}));
    add_opt(common_arg(
        {"-o", "--output", "--output-file"}, "FNAME",
        string_format("output file (default: '%s')", params.out_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.out_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_CVECTOR_GENERATOR, LLAMA_EXAMPLE_EXPORT_LORA, LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_FINETUNE,
                    LLAMA_EXAMPLE_RESULTS, LLAMA_EXAMPLE_EXPORT_GRAPH_OPS, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-ofreq", "--output-frequency"}, "N",
        string_format("output the imatrix every N iterations (default: %d)", params.n_out_freq),
        [](common_params & params, int value) {
            params.n_out_freq = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--output-format"}, "{gguf,dat}",
        string_format("output format for imatrix file (default: %s)", params.imat_dat > 0 ? "dat" : "gguf"),
        [](common_params & params, const std::string & value) {
            /**/ if (value == "gguf") { params.imat_dat = -1; }
            else if (value == "dat")  { params.imat_dat = 1;  }
            else { throw std::invalid_argument("invalid output format"); }
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--save-frequency"}, "N",
        string_format("save an imatrix copy every N iterations (default: %d)", params.n_save_freq),
        [](common_params & params, int value) {
            params.n_save_freq = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--process-output"},
        string_format("collect data for the output tensor (default: %s)", params.process_output ? "true" : "false"),
        [](common_params & params) {
            params.process_output = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--nextn"},
        string_format("collect data for MTP/NextN layers (default: %s)", params.load_mtp ? "true" : "false"),
        [](common_params & params) {
            params.load_mtp = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--ppl"},
        {"--no-ppl"},
        string_format("whether to compute perplexity (default: %s)", params.compute_ppl ? "true" : "false"),
        [](common_params & params, bool value) {
            params.compute_ppl = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--chunk", "--from-chunk"}, "N",
        string_format("start processing the input from chunk N (default: %d)", params.i_chunk),
        [](common_params & params, int value) {
            params.i_chunk = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--show-statistics"},
        string_format("show imatrix statistics and then exit (default: %s)", params.show_statistics ? "true" : "false"),
        [](common_params & params) {
            params.show_statistics = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--parse-special"},
        string_format("parse special tokens (chat, tool, etc) (default: %s)", params.parse_special ? "true" : "false"),
        [](common_params & params) {
            params.parse_special = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--ids"},
        string_format("only print the token IDs, in a Python-parseable list form like [1, 2, 3] (default: %s)", params.tokenize_ids ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_ids = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--stdin"},
        string_format("read the prompt from stdin (takes precedence over -f/--file and -p/--prompt) (default: %s)", params.tokenize_stdin ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_stdin = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--no-bos"},
        string_format("do not add a BOS token to the prompt, even if the model normally uses one (default: %s)", params.tokenize_no_bos ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_no_bos = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--no-parse-special"},
        string_format("do not parse special tokens (chat, tool, etc) (default: %s)", !params.parse_special ? "true" : "false"),
        [](common_params & params) {
            params.parse_special = false;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--show-count"},
        string_format("print the total number of tokens (default: %s)", params.tokenize_show_count ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_show_count = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"-pps"},
        string_format("is the prompt shared across parallel sequences (default: %s)", params.is_pp_shared ? "true" : "false"),
        [](common_params & params) {
            params.is_pp_shared = true;
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-tgs"},
        string_format("is the text generation separated across the different sequences (default: %s)", params.is_tg_separate ? "true" : "false"),
        [](common_params & params) {
            params.is_tg_separate = true;
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-npp"}, "n0,n1,...",
        "number of prompt tokens",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_pp.insert(params.n_pp.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"-ntg"}, "n0,n1,...",
        "number of text generation tokens",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_tg.insert(params.n_tg.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"-npl"}, "n0,n1,...",
        "number of parallel prompts",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_pl.insert(params.n_pl.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"--embd-normalize"}, "N",
        string_format("normalisation for embeddings (default: %d) (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)", params.embd_normalize),
        [](common_params & params, int value) {
            params.embd_normalize = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--embd-output-format"}, "FORMAT",
        "empty = default, \"array\" = [[],[]...], \"json\" = openai style, \"json+\" = same \"json\" + cosine similarity matrix, \"raw\" = plain whitespace-delimited output (one embedding per line)",
        [](common_params & params, const std::string & value) {
            params.embd_out = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--embd-separator"}, "STRING",
        "separator of embeddings (default \\n) for example \"<#sep#>\"",
        [](common_params & params, const std::string & value) {
            params.embd_sep = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--cls-separator"}, "STRING",
        "separator of classification sequences (default \\t) for example \"<#seq#>\"",
        [](common_params & params, const std::string & value) {
            params.cls_sep = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--host"}, "HOST",
        string_format("IP addresses to listen on, comma-separated, or UNIX socket paths ending in .sock; with multiple TCP addresses, :: binds IPv6 only; overlapping addresses result in undefined behavior (default: %s)", params.hostnames[0].c_str()),
        [](common_params & params, const std::string & value) {
            params.hostnames.clear();
            for (auto & host : parse_csv_row(value)) {
                host = string_strip(host);
                if (!host.empty()) {
                    params.hostnames.push_back(host);
                }
            }
            if (params.hostnames.empty()) {
                throw std::invalid_argument("--host requires at least one address");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HOST"));
    add_opt(common_arg(
        {"--port"}, "PORT",
        string_format("port to listen (default: %d)", params.port),
        [](common_params & params, int value) {
            params.port = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PORT"));
    add_opt(common_arg(
        {"--reuse-port"},
        string_format("allow multiple sockets to bind to the same port (default: %s)", params.reuse_port ? "enabled" : "disabled"),
        [](common_params & params) {
            params.reuse_port = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_REUSE_PORT"));
    add_opt(common_arg(
        {"--path"}, "PATH",
        string_format("path to serve static files from (default: %s)", params.public_path.c_str()),
        [](common_params & params, const std::string & value) {
            params.public_path = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_STATIC_PATH"));
    add_opt(common_arg(
        {"--cors-origins"}, "ORIGINS",
        string_format(
            "comma-separated list of allowed origins for CORS (default: %s)\n"
            "if set to special value 'localhost', only allow same-origin requests (e.g. the built-in UI)",
        params.cors_origins.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_origins = value;
            params.cors_origins_explicit = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_ORIGINS"));
    add_opt(common_arg(
        {"--cors-methods"}, "METHODS",
        string_format("comma-separated list of allowed methods for CORS (default: %s)", params.cors_methods.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_methods = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_METHODS"));
    add_opt(common_arg(
        {"--cors-headers"}, "HEADERS",
        string_format("comma-separated list of allowed headers for CORS (default: %s)", params.cors_headers.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_headers = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_HEADERS"));
    add_opt(common_arg(
        {"--cors-credentials"},
        {"--no-cors-credentials"},
        string_format(
            "whether to allow credentials for CORS (default: %s)\n"
            "note: if this is enabled and --cors-origins is set to * (default), the Origin header will be echoed back, and credentials will always be allowed",
        params.cors_credentials ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cors_credentials = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_CREDENTIALS"));
    add_opt(common_arg(
        {"--api-prefix"}, "PREFIX",
        string_format("prefix path the server serves from, without the trailing slash (default: %s)", params.api_prefix.c_str()),
        [](common_params & params, const std::string & value) {
            params.api_prefix = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_API_PREFIX"));
    add_opt(common_arg(
        {"--ui-config", "--webui-config"}, "JSON",
        "JSON that provides default UI settings (overrides UI defaults)",
        [](common_params & params, const std::string & value) {
            params.ui_config_json = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_CONFIG"));
    add_opt(common_arg(
        {"--ui-config-file", "--webui-config-file"}, "PATH",
        "JSON file that provides default UI settings (overrides UI defaults)",
        [](common_params & params, const std::string & value) {
            params.ui_config_json = read_file(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_CONFIG_FILE"));
    add_opt(common_arg(
        {"--ui-mcp-proxy", "--webui-mcp-proxy"},
        {"--no-ui-mcp-proxy", "--no-webui-mcp-proxy"},
        "experimental: whether to enable MCP CORS proxy, for the Web UI to reach public MCP servers without CORS headers; local and private addresses are refused - do not enable in untrusted environments (default: disabled)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, bool value) {
            params.ui_mcp_proxy = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_MCP_PROXY"));
    add_opt(common_arg(
        {"--tools"}, "TOOL1,TOOL2,...",
        "experimental: whether to enable built-in tools for AI agents - do not enable in untrusted environments (default: no tools)\n"
        "specify \"all\" to enable all tools\n"
        "available tools: read_file, file_glob_search, grep_search, exec_shell_command, write_file, edit_file, get_info\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.server_tools = parse_csv_row(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOLS"));
    add_opt(common_arg(
        {"--tools-runtime"}, "OPTION",
        "experimental: run tools in a separate runtime environment (default: none, use host environment)\n"
        "available options:\n"
        "  'docker:<image>', 'podman:<image>': spin up a new container and reuse it for all invocations, clean up on server exit\n"
        "  'docker-container:<id>', 'podman-container:<id>': use an existing container by ID, won't stop on server exit\n"
        "  'ssh:<target>': run tools on a remote POSIX host over SSH, key-based auth and a trusted host key are required\n",
        [](common_params & params, const std::string & value) {
            params.server_tools_runtime = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOLS_RUNTIME"));
    add_opt(common_arg(
        {"--allow-unauthenticated-tools"},
        "allow server tools, MCP servers or MCP proxy on a non-loopback address without an API key - only for trusted networks (default: disabled)",
        [](common_params & params) {
            params.server_tools_allow_unauth = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS"));
    add_opt(common_arg(
        {"--mcp-servers-config"}, "PATH",
        "experimental: path to JSON file with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.mcp_servers_config = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MCP_SERVERS_CONFIG"));
    add_opt(common_arg(
        {"--mcp-servers-json"}, "JSON",
        "experimental: inline JSON with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.mcp_servers_json = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MCP_SERVERS_JSON"));
    add_opt(common_arg(
        {"-ag", "--agent"},
        {"-no-ag", "--no-agent"},
        "whether to enable CORS proxy and all built-in tools - do not enable in untrusted environments (default: disabled)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, bool value) {
            if (value) {
                params.server_tools = {"all"};
                params.ui_mcp_proxy = true;
            } else {
                params.server_tools.clear();
                params.ui_mcp_proxy = false;
            }
            // note: do not modify cors_origins here, as the options are not evaluated in order (user may explicitly set --cors-origins before --agent)
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_AGENT"));
    add_opt(common_arg(
        {"--ui-agent"},
        "deprecated and ignored: Llama Chat offers the browser's tools and MCP servers on any llama-server",
        [](common_params &) {
            LOG_WRN("DEPRECATED: --ui-agent is ignored, Llama Chat no longer needs it\n");
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_AGENT"));
    add_opt(common_arg(
        {"--ui", "--webui"},
        {"--no-ui", "--no-webui"},
        string_format("whether to enable the Web UI (default: %s)", params.ui ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.ui = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI"));
    add_opt(common_arg(
        {"--connect"},
        string_format("(experimental) open a peer-to-peer tunnel for server using llama-connect (default: %s)", params.server_connect ? "enabled" : "disabled"),
        [](common_params & params) {
            params.server_connect = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONNECT"));
    add_opt(common_arg(
        {"--connect-code"}, "CODE",
        "manually specify a 40-character code for --connect (default: generate a new one for each run)",
        [](common_params & params, const std::string & value) {
            std::string val = value;
            string_replace_all(val, "-", "");
            string_replace_all(val, " ", "");
            if (val.size() != 40) {
                throw std::invalid_argument(string_format("error: invalid connect code '%s', must be 40 characters\n", value.c_str()));
            }
            params.server_connect_code = val;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONNECT_CODE"));
    add_opt(common_arg(
        {"--embedding", "--embeddings"},
        string_format("restrict to only support embedding use case; use only with dedicated embedding models (default: %s)", params.embedding ? "enabled" : "disabled"),
        [](common_params & params) {
            params.embedding = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}).set_env("LLAMA_ARG_EMBEDDINGS"));
    add_opt(common_arg(
        {"--rerank", "--reranking"},
        string_format("enable reranking endpoint on server (default: %s)", "disabled"),
        [](common_params & params) {
            params.embedding = true;
            params.pooling_type = LLAMA_POOLING_TYPE_RANK;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RERANKING"));
    add_opt(common_arg(
        {"--api-key"}, "KEY",
        "API key to use for authentication, multiple keys can be provided as a comma-separated list (default: none)",
        [](common_params & params, const std::string & value) {
            for (const auto & key : parse_csv_row(value)) {
                if (!key.empty()) {
                    params.api_keys.push_back(key);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_API_KEY"));
    add_opt(common_arg(
        {"--api-key-file"}, "FNAME",
        "path to file containing API keys, one per line; lines starting with a hash are treated as comments (default: none)",
        [](common_params & params, const std::string & value) {
            std::ifstream key_file(value);
            if (!key_file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            std::string key;
            while (std::getline(key_file, key)) {
                if (!key.empty() && key[0] != '#') {
                    params.api_keys.push_back(key);
                }
            }
            key_file.close();
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_API_KEY_FILE"));
    add_opt(common_arg(
        {"--ssl-key-file"}, "FNAME",
        "path to file a PEM-encoded SSL private key",
        [](common_params & params, const std::string & value) {
            params.ssl_file_key = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSL_KEY_FILE"));
    add_opt(common_arg(
        {"--ssl-cert-file"}, "FNAME",
        "path to file a PEM-encoded SSL certificate",
        [](common_params & params, const std::string & value) {
            params.ssl_file_cert = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSL_CERT_FILE"));
    add_opt(common_arg(
        {"--chat-template-kwargs"}, "STRING",
        "sets additional params for the json template parser, must be a valid json object string, e.g. '{\"key1\":\"value1\",\"key2\":\"value2\"}'",
        [](common_params & params, const std::string & value) {
            auto parsed = json::parse(value);
            for (const auto & item : parsed.items()) {
                if (item.key() == "enable_thinking") {
                    LOG_WRN("Setting 'enable_thinking' via --chat-template-kwargs is deprecated. "
                            "Use --reasoning on / --reasoning off instead.\n");
                }
                if (item.key() == "preserve_reasoning") {
                    LOG_WRN("Setting 'preserve_reasoning' via --chat-template-kwargs is deprecated. "
                            "Use --reasoning-preserve / --no-reasoning-preserve instead.\n");
                }
                params.default_template_kwargs[item.key()] = item.value().dump();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_CHAT_TEMPLATE_KWARGS"));
    add_opt(common_arg(
        {"-to", "--timeout"}, "N",
        string_format("server read/write timeout in seconds (default: %d)", params.timeout_read),
        [](common_params & params, int value) {
            params.timeout_read  = value;
            params.timeout_write = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TIMEOUT"));
    add_opt(common_arg(
        {"--loop-guard-reps"}, "N",
        string_format("stop repeated output after N repeats (0 = disabled, default: %d); bulk repetitive data: send loop_guard:false or start with --loop-guard-reps 0", params.loop_guard_reps),
        [](common_params & params, int value) {
            if (value < 0) { throw std::invalid_argument("loop guard repeats must be non-negative"); }
            params.loop_guard_reps = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--loop-guard-span"}, "N",
        string_format("stop repeated output after N tokens with at least four repeats (default: %d)", params.loop_guard_span),
        [](common_params & params, int value) {
            if (value < 1) { throw std::invalid_argument("loop guard span must be positive"); }
            params.loop_guard_span = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--agent-loop-guard"}, "off|warn|block",
        "agent failure-loop protection on chat requests (default: off; a cycle of p calls can be seen at most 64/p times). warn: append a notice at the end of the prompt when the history shows the same tool call failing repeatedly; block: also drop such a call from a non-streaming reply. Per request: agent_loop_guard",
        [](common_params & params, const std::string & value) {
            if (value == "off") { params.agent_loop_mode = 0; }
            else if (value == "warn") { params.agent_loop_mode = 1; }
            else if (value == "block") { params.agent_loop_mode = 2; }
            else { throw std::invalid_argument("--agent-loop-guard expects off, warn or block"); }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--agent-loop-warn"}, "N",
        string_format("failing identical tool-call attempts before the warning (default: %d, min 2)", params.agent_loop_warn),
        [](common_params & params, int value) {
            if (value < 2) { throw std::invalid_argument("agent loop warn must be at least 2"); }
            params.agent_loop_warn = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--agent-loop-block"}, "N",
        string_format("failing identical tool-call attempts before a new identical call is blocked (default: %d)", params.agent_loop_block),
        [](common_params & params, int value) {
            if (value < 2) { throw std::invalid_argument("agent loop block must be at least 2"); }
            params.agent_loop_block = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--loop-effort-map"}, "SPEC",
        "map OpenAI reasoning_effort levels to loop-adapter pass counts (comma-separated key=N, keys: default,none,off,minimal,low,medium,high,xhigh,max; e.g. default=1,low=1,medium=1,high=2,xhigh=3)",
        [](common_params & params, const std::string & value) {
            common_loop_effort_map::parse(value);
            params.loop_effort_map = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_LOOP_EFFORT_MAP"));
    add_opt(common_arg(
        {"--sse-ping-interval"}, "N",
        string_format("server SSE ping interval in seconds (-1 = disabled, default: %d)", params.sse_ping_interval),
        [](common_params & params, int value) {
            params.sse_ping_interval = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSE_PING_INTERVAL"));
    add_opt(common_arg(
        {"--sse-ping-queued"},
        "keep-alive for queued streaming requests: when no slot has started the request within one SSE ping interval, "
        "send the HTTP 200 headers and pings while it waits; an error raised after that is sent as an SSE error event "
        "instead of an HTTP error status (default: disabled)",
        [](common_params & params) {
            params.sse_ping_queued = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSE_PING_QUEUED"));
    add_opt(common_arg(
        {"--slot-stall-timeout"}, "N",
        string_format("log a warning when a busy slot makes no progress (prompt or generated tokens) for N seconds while "
                      "no other slot progresses either, including a decode that does not return; set N above the longest "
                      "single batch (0 = disabled, default: %d)", params.slot_stall_timeout),
        [](common_params & params, int value) {
            params.slot_stall_timeout = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_STALL_TIMEOUT"));
    add_opt(common_arg(
        {"--slot-stall-cancel"},
        string_format("with --slot-stall-timeout, also fail the stalled request with an error so that its client is released; "
                      "the slot is freed once the main loop runs again (default: %s)", params.slot_stall_cancel ? "enabled" : "disabled"),
        [](common_params & params) {
            params.slot_stall_cancel = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_STALL_CANCEL"));
    add_opt(common_arg(
        {"--threads-http"}, "N",
        string_format("number of threads used to process HTTP requests (default: %d)", params.n_threads_http),
        [](common_params & params, int value) {
            params.n_threads_http = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_THREADS_HTTP"));
    add_opt(common_arg(
        {"--cache-prompt"},
        {"--no-cache-prompt"},
        string_format("whether to enable prompt caching (default: %s)", params.cache_prompt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_PROMPT"));
    add_opt(common_arg(
        {"--cache-reuse"}, "N",
        string_format(
            "min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching to be enabled (default: %d)\n"
            "[(card)](https://ggml.ai/f0.png)", params.n_cache_reuse
        ),
        [](common_params & params, int value) {
            params.n_cache_reuse = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_REUSE"));
    add_opt(common_arg(
        {"--cache-admission"},
        {"--no-cache-admission"},
        "restore a context checkpoint only when all of its state can be restored at its resume position "
        "(positions, target bytes, recurrent snapshot, draft state); every refusal and miss is logged with its "
        "reason (default: disabled)",
        [](common_params & params, bool value) {
            params.cache_admission = value;
        }
    ).set_env("LLAMA_ARG_CACHE_ADMISSION").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-evict"}, "{lru,value}",
        "eviction order of the RAM prompt cache when it is over budget: lru = oldest first, "
        "value = least prompt work saved per resident byte first, the newest entry last (default: lru); "
        "which one reads less depends on the chats, see 'Eviction order of the prompt cache'",
        [](common_params & params, const std::string & value) {
            if (value == "lru") {
                params.cache_evict_value = false;
            } else if (value == "value") {
                params.cache_evict_value = true;
            } else {
                throw std::invalid_argument("cache-evict must be lru or value");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_EVICT"));
    add_opt(common_arg(
        {"--metrics"},
        string_format("enable prometheus compatible metrics endpoint (default: %s)", params.endpoint_metrics ? "enabled" : "disabled"),
        [](common_params & params) {
            params.endpoint_metrics = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_METRICS"));
    add_opt(common_arg(
        {"--expert-stats"},
        string_format("expose live MoE expert routing statistics at GET /experts (default: %s); reads the router output of every MoE layer, which forces a sync per layer and disables CUDA graphs and fusion, so generation gets slower", params.endpoint_experts ? "enabled" : "disabled"),
        [](common_params & params) {
            params.endpoint_experts = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_EXPERT_STATS"));
    add_opt(common_arg(
        {"--props"},
        string_format("enable changing global properties via POST /props (default: %s)", params.endpoint_props ? "enabled" : "disabled"),
        [](common_params & params) {
            params.endpoint_props = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_PROPS"));
    add_opt(common_arg(
        {"--slots"},
        {"--no-slots"},
        string_format("expose slots monitoring endpoint (default: %s)", params.endpoint_slots ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.endpoint_slots = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_SLOTS"));
    add_opt(common_arg(
        {"--slot-save-path"}, "PATH",
        "path to save slot kv cache (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.slot_save_path = value;
            if (!fs_is_directory(params.slot_save_path)) {
                throw std::invalid_argument("not a directory: " + value);
            }
            // if doesn't end with DIRECTORY_SEPARATOR, add it
            if (!params.slot_save_path.empty() && params.slot_save_path[params.slot_save_path.size() - 1] != DIRECTORY_SEPARATOR) {
                params.slot_save_path += DIRECTORY_SEPARATOR;
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_SAVE_PATH"));
    add_opt(common_arg(
        {"--media-path"}, "PATH",
        "directory for loading local media files; files can be accessed via file:// URLs using relative paths (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.media_path = value;
            if (!fs_is_directory(params.media_path)) {
                throw std::invalid_argument("not a directory: " + value);
            }
            // if doesn't end with DIRECTORY_SEPARATOR, add it
            if (!params.media_path.empty() && params.media_path[params.media_path.size() - 1] != DIRECTORY_SEPARATOR) {
                params.media_path += DIRECTORY_SEPARATOR;
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--media-allow-private-urls"},
        "allow http(s) media URLs (e.g. image_url) that point to local or private addresses (default: disabled, only public addresses)",
        [](common_params & params) {
            params.media_allow_private_urls = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS"));
    add_opt(common_arg(
        {"--models-dir"}, "PATH",
        "directory containing models for the router server (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.models_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_DIR"));
    add_opt(common_arg(
        {"--models-preset"}, "PATH",
        "path to INI file containing model presets for the router server (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.models_preset = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_PRESET"));
    add_opt(common_arg(
        {"--models-max"}, "N",
        string_format("for router server, maximum number of models to load simultaneously (default: %d, 0 = unlimited)", params.models_max),
        [](common_params & params, int value) {
            params.models_max = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MAX"));
    add_opt(common_arg(
        {"--models-memory-margin"}, "N",
        string_format("for router server, MiB of device memory to keep free per device, unload LRU models until a new one fits (default: %d, 0 = disabled)", params.models_memory_margin),
        [](common_params & params, int value) {
            params.models_memory_margin = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MEMORY_MARGIN"));
    add_opt(common_arg(
        {"--service-sock"}, "PATH",
        "not available: this server has no service API and refuses to start with this option",
        [](common_params &, const std::string &) {
            // without this the option would be taken and nothing would listen on the socket
            throw std::invalid_argument("--service-sock (LLAMA_ARG_SERVICE_SOCK) is not available: this server has no service API. "
                    "Remove the option; models of a router are loaded and unloaded with POST /models/load and /models/unload");
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SERVICE_SOCK"));
    add_opt(common_arg(
        {"--models-autoload"},
        {"--no-models-autoload"},
        string_format("for router server, whether to automatically load models (default: %s)", params.models_autoload ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.models_autoload = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_AUTOLOAD"));
    add_opt(common_arg(
        {"--jinja"},
        {"--no-jinja"},
        string_format("whether to use jinja template engine for chat (default: %s)", params.use_jinja ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.use_jinja = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_MTMD}).set_env("LLAMA_ARG_JINJA"));
    add_opt(common_arg(
        {"--reasoning-format"}, "FORMAT",
        "controls whether thought tags are allowed and/or extracted from the response, and in which format they're returned; one of:\n"
        "- none: leaves thoughts unparsed in `message.content`\n"
        "- deepseek: puts thoughts in `message.reasoning_content`\n"
        "- deepseek-legacy: keeps `<think>` tags in `message.content` while also populating `message.reasoning_content`\n"
        "(default: auto)",
        [](common_params & params, const std::string & value) {
            params.reasoning_format = common_reasoning_format_from_name(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK"));
    add_opt(common_arg(
        {"-rea", "--reasoning"}, "[on|off|auto]",
        "Use reasoning/thinking in the chat ('on', 'off', or 'auto', default: 'auto' (detect from template))",
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.enable_reasoning = 1;
                params.default_template_kwargs["enable_thinking"] = "true";
            } else if (is_falsey(value)) {
                params.enable_reasoning = 0;
                params.default_template_kwargs["enable_thinking"] = "false";
            } else if (is_autoy(value)) {
                params.enable_reasoning = -1;
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --reasoning: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING"));
    add_opt(common_arg(
        {"--reasoning-effort"}, "LEVEL",
        "reasoning effort level given to the chat template: 'default' to keep the template default,\n"
        "or a level such as 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max' (default: default)",
        [](common_params & params, const std::string & value) {
            if (value == "default") {
                params.default_template_kwargs.erase("reasoning_effort");
            } else {
                params.default_template_kwargs["reasoning_effort"] = json(value).dump();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING_EFFORT"));
    add_opt(common_arg(
        {"--reasoning-budget"}, "N",
        "token budget for thinking: -1 for unrestricted, 0 for immediate end, N>0 for token budget (default: -1)",
        [](common_params & params, int value) {
            if (value < -1) { throw std::invalid_argument("invalid value"); }
            params.sampling.reasoning_budget_tokens = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK_BUDGET"));
    add_opt(common_arg(
        {"--anthropic-thinking"}, "MODE",
        "thinking for Anthropic API requests (/v1/messages): 'on-request' thinks only when the request has "
        "\"thinking\": {\"type\": \"enabled\"} (or \"adaptive\"), as the Anthropic API does; 'template' keeps the "
        "chat template's default; an explicit --reasoning or enable_thinking in --chat-template-kwargs wins (default: on-request)",
        [](common_params & params, const std::string & value) {
            if (value == "on-request") {
                params.anthropic_think_on_request = true;
            } else if (value == "template") {
                params.anthropic_think_on_request = false;
            } else {
                throw std::invalid_argument("invalid value: expected on-request or template");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ANTHROPIC_THINKING"));
    add_opt(common_arg(
        {"--reasoning-answer-reserve"}, "N",
        "close the think block early so N tokens stay for the answer when max_tokens or the context is near; "
        "-1 = auto (1/4 of the limit, at least min(512, limit/2), at most 2048), 0 = off (default: -1)",
        [](common_params & params, int value) {
            if (value < -1) { throw std::invalid_argument("invalid value"); }
            params.sampling.reasoning_answer_reserve = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_REASONING_ANSWER_RESERVE"));
    add_opt(common_arg(
        {"--reasoning-budget-message"}, "MESSAGE",
        "message injected before the end-of-thinking tag when reasoning budget is exhausted (default: none)",
        [](common_params & params, const std::string & value) {
            params.sampling.reasoning_budget_message = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK_BUDGET_MESSAGE"));
    add_opt(common_arg(
        {"--reasoning-preserve"},
        {"--no-reasoning-preserve"},
        "preserve reasoning trace in the full history, not just the last assistant message (default: enabled)\n"
        "compatible with certain templates having 'supports_preserve_reasoning' capability\n"
        "example: https://docs.z.ai/guides/capabilities/thinking-mode#preserved-thinking",
        [](common_params & params, bool value) {
            if (value) {
                params.default_template_kwargs["preserve_reasoning"] = "true";
            } else {
                params.default_template_kwargs["preserve_reasoning"] = "false";
            }
            params.preserve_reasoning_specified = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING_PRESERVE"));
    add_opt(common_arg(
        {"--chat-template"}, "JINJA_TEMPLATE",
        string_format(
            "set custom jinja chat template (default: template taken from model's metadata)\n"
            "if suffix/prefix are specified, template will be disabled\n"
            "only commonly used templates are accepted (unless --jinja is set before this flag):\n"
            "list of built-in templates:\n%s", list_builtin_chat_templates().c_str()
        ),
        [](common_params & params, const std::string & value) {
            params.chat_template = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD}).set_env("LLAMA_ARG_CHAT_TEMPLATE"));
    add_opt(common_arg(
        {"--chat-template-file"}, "JINJA_TEMPLATE_FILE",
        string_format(
            "set custom jinja chat template file (default: template taken from model's metadata)\n"
            "if suffix/prefix are specified, template will be disabled\n"
            "only commonly used templates are accepted (unless --jinja is set before this flag):\n"
            "list of built-in templates:\n%s", list_builtin_chat_templates().c_str()
        ),
        [](common_params & params, const std::string & value) {
            params.chat_template = read_file(value);
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CHAT_TEMPLATE_FILE"));
    add_opt(common_arg(
        {"--skip-chat-parsing"},
        {"--no-skip-chat-parsing"},
        string_format(
            "force a pure content parser, even if a Jinja template is specified; model will output everything "
            "in the content section, including any reasoning and/or tool calls (default: disabled)"
        ),
        [](common_params & params, bool value) {
            params.force_pure_content_parser = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SKIP_CHAT_PARSING"));
    add_opt(common_arg(
        {"--prefill-assistant"},
        {"--no-prefill-assistant"},
        string_format(
            "whether to prefill the assistant's response if the last message is an assistant message (default: prefill enabled)\n"
            "when this flag is set, if the last message is an assistant message then it will be treated as a full message and not prefilled\n"
        ),
        [](common_params & params, bool value) {
            params.prefill_assistant = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PREFILL_ASSISTANT"));
    add_opt(common_arg(
        {"-sps", "--slot-prompt-similarity"}, "SIMILARITY",
        string_format("how much the prompt of a request must match the prompt of a slot in order to use that slot (default: %.2f, 0.0 = disabled)\n", params.slot_prompt_similarity),
        [](common_params & params, const std::string & value) {
            params.slot_prompt_similarity = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--slot-cache-key-similarity"}, "SIMILARITY",
        string_format("how much the prompt of a cache_key request must match the cached slot prompt before reusing it (default: %.2f, 0.0 = disable ratio check)\n", params.slot_cache_key_similarity),
        [](common_params & params, const std::string & value) {
            params.slot_cache_key_similarity = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--slot-cache-key-min-prefix"}, "N",
        string_format("minimum common-prefix tokens required before reusing a cache_key slot (default: %d, 0 = disabled)\n", params.slot_cache_key_min_prefix),
        [](common_params & params, const std::string & value) {
            params.slot_cache_key_min_prefix = std::stoi(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--lora-init-without-apply"},
        string_format("load LoRA adapters without applying them (apply later via POST /lora-adapters) (default: %s)", params.lora_init_without_apply ? "enabled" : "disabled"),
        [](common_params & params) {
            params.lora_init_without_apply = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--sleep-idle-seconds"}, "SECONDS",
        string_format("number of seconds of idleness after which the server will sleep (default: %d; -1 = disabled)", params.sleep_idle_seconds),
        [](common_params & params, int value) {
            if (value == 0 || value < -1) {
                throw std::invalid_argument("invalid value: cannot be 0 or less than -1");
            }
            params.sleep_idle_seconds = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--keep-warm"}, "SECONDS",
        string_format("keep GPU clocks warm for SECONDS once every slot is idle after a request (main GPU only, not in multi-replica mode; default: %g; 0 = off)", params.keep_warm_seconds),
        [](common_params & params, const std::string & value) {
            size_t pos = 0;
            const double v = std::stod(value, &pos);
            while (pos < value.size() && std::isspace(static_cast<unsigned char>(value[pos]))) {
                ++pos;
            }
            if (pos != value.size() || !std::isfinite(v) || v < 0.0) {
                throw std::invalid_argument("invalid value: expected a non-negative number of seconds");
            }
            params.keep_warm_seconds = v;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_KEEP_WARM"));
    add_opt(common_arg(
        {"--simple-io"},
        "use basic IO for better compatibility in subprocesses and limited consoles",
        [](common_params & params) {
            params.simple_io = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--positive-file"}, "FNAME",
        string_format("positive prompts file, one prompt per line (default: '%s')", params.cvector_positive_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.cvector_positive_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--negative-file"}, "FNAME",
        string_format("negative prompts file, one prompt per line (default: '%s')", params.cvector_negative_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.cvector_negative_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--pca-batch"}, "N",
        string_format("batch size used for PCA. Larger batch runs faster, but uses more memory (default: %d)", params.n_pca_batch),
        [](common_params & params, int value) {
            params.n_pca_batch = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--pca-iter"}, "N",
        string_format("number of iterations used for PCA (default: %d)", params.n_pca_iterations),
        [](common_params & params, int value) {
            params.n_pca_iterations = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--method"}, "{pca, mean}",
        "dimensionality reduction method to be used (default: pca)",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "pca") { params.cvector_dimre_method = DIMRE_METHOD_PCA; }
            else if (value == "mean") { params.cvector_dimre_method = DIMRE_METHOD_MEAN; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--output-format"}, "{md,jsonl}",
        "output format for batched-bench results (default: md)",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "jsonl") { params.batched_bench_output_jsonl = true; }
            else if (value == "md") { params.batched_bench_output_jsonl = false; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"--log-disable"},
        "Log disable",
        [](common_params &) {
            common_log_pause(common_log_main());
        }
    ));
    add_opt(common_arg(
        {"--log-file"}, "FNAME",
        "Log to file",
        [](common_params &, const std::string & value) {
            common_log_set_file(common_log_main(), value.c_str());
        }
    ).set_env("LLAMA_ARG_LOG_FILE"));
    add_opt(common_arg(
        {"--log-jsonl"},
        {"--no-log-jsonl"},
        "Log as JSONL (one JSON object per line) to stdout, this also disables colored logging (default: disabled)",
        [](common_params &, bool value) {
            common_log_set_jsonl(value);
        }
    ).set_env("LLAMA_ARG_LOG_JSONL"));
    add_opt(common_arg(
        {"--log-prompts-dir"}, "PATH",
        "Log prompts to directory (auto-created if not present; only used for debugging, default: disabled)",
        [](common_params & params, const std::string & value) {
            params.path_prompts_log_dir = value;
            std::error_code ec;
            std::filesystem::create_directories(value, ec);
            if (ec) {
                fprintf(stderr, "warning: failed to create prompts-log-dir '%s': %s\n", value.c_str(), ec.message().c_str());
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--log-colors"}, "[on|off|auto]",
        "Set colored logging ('on', 'off', or 'auto', default: 'auto')\n"
        "'auto' enables colors when output is to a terminal",
        [](common_params &, const std::string & value) {
            if (is_truthy(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_ENABLED);
            } else if (is_falsey(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_DISABLED);
            } else if (is_autoy(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_AUTO);
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --log-colors: '%s'\n", value.c_str()));
            }
        }
    ).set_env("LLAMA_ARG_LOG_COLORS"));
    add_opt(common_arg(
        {"-v", "--verbose", "--log-verbose"},
        "Set verbosity level to infinity (i.e. log all messages, useful for debugging)",
        [](common_params & params) {
            params.verbosity = INT_MAX;
            common_log_set_verbosity_thold(INT_MAX);
        }
    ));
    add_opt(common_arg(
        {"--offline"},
        "Offline mode: forces use of cache, prevents network access",
        [](common_params & params) {
            params.offline = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_OFFLINE"));
    add_opt(common_arg(
        {"-lv", "--verbosity", "--log-verbosity"}, "N",
        string_format("Set the verbosity threshold. Messages with a higher verbosity will be ignored. Values:\n"
            " - 0: generic output\n"
            " - 1: error\n"
            " - 2: warning\n"
            " - 3: info\n"
            " - 4: trace (more info)\n"
            " - 5: debug\n"
            "(default: %d)\n", params.verbosity),
        [](common_params & params, int value) {
            params.verbosity = value;
            common_log_set_verbosity_thold(value);
        }
    ).set_env("LLAMA_ARG_LOG_VERBOSITY"));
    add_opt(common_arg(
        {"--log-prefix"},
        {"--no-log-prefix"},
        "Enable prefix in log messages",
        [](common_params &, bool value) {
            common_log_set_prefix(common_log_main(), value);
        }
    ).set_env("LLAMA_ARG_LOG_PREFIX"));
    add_opt(common_arg(
        {"--log-timestamps"},
        {"--no-log-timestamps"},
        "Enable timestamps in log messages",
        [](common_params &, bool value) {
            common_log_set_timestamps(common_log_main(), value);
        }
    ).set_env("LLAMA_ARG_LOG_TIMESTAMPS"));

    //
    // speculative parameters
    //

    add_opt(common_arg(
        {"--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"}, "<user>/<model>[:quant]",
        "Same as --hf-repo, but for the draft model (default: unused)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.mparams.hf_repo = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_HF_REPO"));
    add_opt(common_arg(
        {"--spec-draft-threads", "-td", "--threads-draft"}, "N",
        "number of threads to use during generation (default: same as --threads)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.n_threads = value;
            if (params.speculative.draft.cpuparams.n_threads <= 0) {
                params.speculative.draft.cpuparams.n_threads = std::thread::hardware_concurrency();
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-threads-batch", "-tbd", "--threads-batch-draft"}, "N",
        "number of threads to use during batch and prompt processing (default: same as --threads-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.n_threads = value;
            if (params.speculative.draft.cpuparams_batch.n_threads <= 0) {
                params.speculative.draft.cpuparams_batch.n_threads = std::thread::hardware_concurrency();
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-mask", "-Cd", "--cpu-mask-draft"}, "M",
        "Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.speculative.draft.cpuparams.mask_valid = true;
            if (!parse_cpu_mask(mask, params.speculative.draft.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-range", "-Crd", "--cpu-range-draft"}, "lo-hi",
        "Ranges of CPUs for affinity. Complements --cpu-mask-draft",
        [](common_params & params, const std::string & range) {
            params.speculative.draft.cpuparams.mask_valid = true;
            if (!parse_cpu_range(range, params.speculative.draft.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-strict", "--cpu-strict-draft"}, "<0|1>",
        "Use strict CPU placement for draft model (default: same as --cpu-strict)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.strict_cpu = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-prio", "--prio-draft"}, "N",
        string_format("set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.speculative.draft.cpuparams.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.cpuparams.priority = (enum ggml_sched_priority) prio;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-poll", "--poll-draft"}, "<0|1>",
        "Use polling to wait for draft model work (default: same as --poll)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.poll = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-mask-batch", "-Cbd", "--cpu-mask-batch-draft"}, "M",
        "Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.speculative.draft.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_mask(mask, params.speculative.draft.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-range-batch", "-Crbd", "--cpu-range-batch-draft"}, "lo-hi",
        "Ranges of CPUs for affinity. Complements --cpu-mask-batch-draft)",
        [](common_params & params, const std::string & range) {
            params.speculative.draft.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_range(range, params.speculative.draft.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE}));
    add_opt(common_arg(
        {"--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft"}, "<0|1>",
        "Use strict CPU placement for draft model (default: --cpu-strict-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.strict_cpu = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-prio-batch", "--prio-batch-draft"}, "N",
        string_format("set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.speculative.draft.cpuparams_batch.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.cpuparams_batch.priority = (enum ggml_sched_priority) prio;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-poll-batch", "--poll-batch-draft"}, "<0|1>",
        "Use polling to wait for draft model work (default: --poll-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.poll = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"}, "TYPE",
        string_format(
            "KV cache data type for K for the draft model\n"
            "allowed values: %s\n"
            "(default: SJ-KVaRN regions for eligible internal MTP; otherwise the main model's K cache type from -ctk, or %s for MTP over a SJ-KVaRN trunk; pass f16 to force f16)",
            get_all_kv_cache_types().c_str(), ggml_type_name(COMMON_SJKVARN_MTP_DRAFT_KV[0])
        ),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.cache_type_k = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"));
    add_opt(common_arg(
        {"--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"}, "TYPE",
        string_format(
            "KV cache data type for V for the draft model\n"
            "allowed values: %s\n"
            "(default: SJ-KVaRN regions for eligible internal MTP; otherwise the main model's V cache type from -ctv, or %s for MTP over a SJ-KVaRN trunk; pass f16 to force f16)",
            get_all_kv_cache_types().c_str(), ggml_type_name(COMMON_SJKVARN_MTP_DRAFT_KV[1])
        ),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.cache_type_v = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"));
    add_opt(common_arg(
        {"--spec-draft-sjkvarn"},
        {"--no-spec-draft-sjkvarn"},
        "inherit the trunk's SJ-KVaRN body, sink, staging and tail for MTP (default: on for single-sequence internal MTP with a SJ-KVaRN trunk, no -ctkd/-ctvd and sufficient tail)",
        [](common_params & params, bool value) {
            params.speculative.draft.sj_kvarn = value;
            params.speculative.draft.sj_kvarn_explicit = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_SJKVARN"));
    add_opt(common_arg(
        {"--spec-draft-override-tensor", "-otd", "--override-tensor-draft"}, "<tensor name pattern>=<buffer type>,...",
        "override tensor buffer type for draft model", [](common_params & params, const std::string & value) {
            parse_tensor_buffer_overrides(value, params.speculative.draft.tensor_buft_overrides);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-moe", "-cmoed", "--cpu-moe-draft"},
        "keep all Mixture of Experts (MoE) weights in the CPU for the draft model",
        [](common_params & params) {
            params.speculative.draft.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_CPU_MOE"));
    add_opt(common_arg(
        {"--spec-draft-n-cpu-moe", "--spec-draft-ncmoe", "-ncmoed", "--n-cpu-moe-draft"}, "N",
        "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU for the draft model",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.speculative.draft.tensor_buft_overrides);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE"));
    add_opt(common_arg(
        {"--eagle3"},
        "use EAGLE3 speculative decoding with the draft model",
        [](common_params & params) {
            params.speculative.draft.eagle3 = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--dflash"},
        "use DFlash speculative decoding with the draft model",
        [](common_params & params) {
            params.speculative.draft.dflash = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--dflash-defer-injection"}, "<0|1>",
        "DFlash deferred encoder KV injection (default: 1, 0 = per-chunk injection for higher acceptance on some models)",
        [](common_params & params, int value) {
            params.speculative.draft.dflash_defer_injection = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_DFLASH_DEFER_INJECTION"));
    add_opt(common_arg(
        {"-cd", "--ctx-size-draft"}, "N",
        string_format("size of the prompt context for the draft model (default: %d, 0 = loaded from model)", params.speculative.draft.n_ctx),
        [](common_params & params, int value) {
            params.speculative.draft.n_ctx = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_CTX"));
    add_opt(common_arg(
        {"--spec-draft-ubatch", "-ubd", "--ubatch-size-draft"}, "N",
        "physical batch size of an MTP draft context; the prompt pass is split into pieces of at most N tokens, which shrinks the draft's\n"
        "compute buffer (default: -1 = 2048 for an MTP draft loaded with -md, the main -ub otherwise; 0 = always the main -ub)",
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.n_ubatch = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_UBATCH"));

    add_opt(common_arg(
        {"--spec-draft-n-max"}, "N",
        string_format("number of tokens to draft for speculative decoding (default: %d)", params.speculative.draft.n_max),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.n_max = value;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_MAX"));
    add_opt(common_arg(
        {"--spec-draft-n-min"}, "N",
        string_format("minimum number of draft tokens to use for speculative decoding (default: %d)", params.speculative.draft.n_min),
        [](common_params & params, int value) {
            params.speculative.draft.n_min = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_MIN"));
    add_opt(common_arg(
        {"--spec-draft-n-ubatch"}, "N",
        string_format("physical maximum batch size of the draft context, use a smaller value to spare VRAM; same field as --spec-draft-ubatch (default: %d = auto, 0 = same as --ubatch-size)", params.speculative.draft.n_ubatch),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.n_ubatch = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_UBATCH"));
    add_opt(common_arg(
        {"--spec-synth-len"}, "L",
        "target mean synthetic acceptance length, including the target token (benchmarking only)",
        [](common_params & params, const std::string & value) {
            const std::string text = string_strip(value);
            size_t pos = 0;
            const double length = std::stod(text, &pos);
            if (pos != text.size() || length == -1.0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.synth_len = length;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SYNTH_LEN"));
    add_opt(common_arg(
        {"--spec-synth-rates"}, "P0,P1,...",
        "comma-separated unconditional per-position synthetic acceptance probabilities (benchmarking only)",
        [](common_params & params, const std::string & value) {
            const auto values = string_split<std::string>(value, ',');
            std::vector<double> rates;
            rates.reserve(values.size());
            for (const auto & raw : values) {
                const std::string text = string_strip(raw);
                size_t pos = 0;
                const double rate = std::stod(text, &pos);
                if (pos != text.size()) {
                    throw std::invalid_argument("invalid value");
                }
                rates.push_back(rate);
            }
            params.speculative.synth_rates = std::move(rates);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SYNTH_RATES"));

    add_opt(common_arg(
        {"--spec-copy-tail"}, "N",
        string_format("copy mode: append up to N tokens looked up in the context after the model drafter's block, "
            "verified by exact match; scheduled only while a copy is running; capped at n_rs_seq on hybrid models "
            "(0 = off, max %d, default: auto = 0; LLAMA_SPEC_COPY=N opts in for one slot with the model's MTP head and no -md; 1/on/true/yes selects tail 8)",
            (int) common_speculative_copy_params::TAIL_MAX),
        [](common_params & params, int value) {
            if (value < 0 || value > common_speculative_copy_params::TAIL_MAX) {
                throw std::invalid_argument(string_format("error: --spec-copy-tail must be in [0, %d]",
                    (int) common_speculative_copy_params::TAIL_MAX));
            }
            params.speculative.copy_tail = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_TAIL"));

    add_opt(common_arg(
        {"--spec-copy-first"}, "N",
        string_format("copy-first: when the last tokens repeat earlier text of the request, verify up to N tokens read "
            "from there instead of the drafter's block (DFlash/DSpark drafters; the span starts small and doubles per "
            "full accept). 0 = off, max %d, default: auto = 32 with a DSpark drafter and one slot; "
            "LLAMA_SPEC_COPY_FIRST=N overrides auto (0 = kill switch)",
            (int) common_speculative_copy_params::FIRST_MAX),
        [](common_params & params, int value) {
            if (value < 0 || value > common_speculative_copy_params::FIRST_MAX) {
                throw std::invalid_argument(string_format("error: --spec-copy-first must be in [0, %d]",
                    (int) common_speculative_copy_params::FIRST_MAX));
            }
            params.speculative.copy_first = value;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_COPY_FIRST;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--spec-copy-rs"},
        "copy mode: keep one recurrent-state snapshot per tail token, so a wide round rolls back in place "
        "instead of restoring a checkpoint (more VRAM on hybrid models; default: off)",
        [](common_params & params) {
            params.speculative.copy_rs = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_RS"));

    add_opt(common_arg(
        {"--spec-copy-json"},
        "copy-first JSON-escape matcher: when exact token copy-first misses inside JSON strings (e.g. \\n, \\\", \\\\), "
        "match an 8-gram against unescaped prompt code and emit JSON-escaped tokens with lossless point-mass verify "
        "(LLAMA_SPEC_COPY_JSON=1; default: off)",
        [](common_params & params) {
            params.speculative.copy_json = true;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_COPY_JSON;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_JSON"));

    add_opt(common_arg(
        {"--spec-hybrid-ngram"},
        {"--no-spec-hybrid-ngram"},
        "hybrid 4-gram prompt-lookup relay ahead of DFlash2 / built-in MTP / DSpark drafters: per-slot isolated 4-gram "
        "index with AIMD span sizing, cooldown protection, and exact target verification "
        "(LLAMA_SPEC_HYBRID_NGRAM=0/1; default: on for DFlash2 / built-in MTP, opt-in for DSpark)",
        [](common_params & params, bool value) {
            params.speculative.hybrid_ngram = value ? 1 : 0;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_HYBRID_NGRAM;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_HYBRID_NGRAM"));

    add_opt(common_arg(
        {"--spec-draft-n-min-adaptive"}, "N",
        string_format("minimum adaptive MTP draft depth; the depth starts here and never drops below it (default: %d)", params.speculative.draft.n_min_adaptive),
        [](common_params & params, int value) {
            params.speculative.draft.n_min_adaptive = value;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MIN_ADAPTIVE;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_MIN_ADAPTIVE"));

    add_opt(common_arg(
        {"--spec-depth-policy"}, "streak|cdepth",
        "draft depth policy for --spec-type draft-mtp-adaptive: 'streak' = streak controller (default); "
        "'cdepth' = per-token confidence rule between --spec-draft-n-min-adaptive and --spec-draft-n-max (lossless)",
        [](common_params & params, const std::string & value) {
            if (value != "streak" && value != "cdepth") {
                throw std::invalid_argument("--spec-depth-policy must be 'streak' or 'cdepth'");
            }
            params.speculative.draft.depth_policy = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DEPTH_POLICY"));

    add_opt(common_arg(
        {"--spec-depth-model"}, "FILE",
        "CDEPTH coefficient file (default: built-in table)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.depth_model = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DEPTH_MODEL"));

    add_opt(common_arg(
        {"--spec-depth-theta"}, "X",
        string_format("CDEPTH: multiplier on the stop thresholds, above 1 stops earlier (default: %.2f)", (double) params.speculative.draft.depth_theta),
        [](common_params & params, const std::string & value) {
            const float x = std::stof(value);
            if (!(x > 0.0f && x < 100.0f)) {
                throw std::invalid_argument("--spec-depth-theta must be in (0, 100)");
            }
            params.speculative.draft.depth_theta = x;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DEPTH_THETA"));

    add_opt(common_arg(
        {"--spec-chain"}, "0|1|N",
        "chained MTP drafting: all draft tokens in one GPU decode (default: off). Use --spec-chain N to enable and set depth (e.g. --spec-chain 8).",
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.speculative.draft.chain = true;
            } else if (is_falsey(value)) {
                params.speculative.draft.chain = false;
            } else {
                int n = std::stoi(value);
                if (n < 1) throw std::invalid_argument("spec-chain depth must be >= 1");
                params.speculative.draft.chain = true;
                params.speculative.draft.n_max = n;
                params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_N_MAX;
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_CHAIN"));

    add_opt(common_arg(
        {"--gdn-replay"},
        "[EXPERIMENTAL] for Gated DeltaNet models (Qwen3.5/3.5-MoE) with MTP rollback enabled: "
        "record small per-token ingredients and replay them to reconstruct rolled-back state, "
        "instead of eagerly storing a full state snapshot for every retained draft position "
        "(default: off). Reduces VRAM and lets rollback avoid a full graph rebuild's worth of "
        "redundant snapshot bandwidth; only implemented for GDN/KDA recurrent layers and the "
        "CPU/CUDA backends so far.",
        [](common_params & params) {
            params.gdn_replay = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_GDN_REPLAY"));

    add_opt(common_arg(
        {"--spec-draft-p-split", "--draft-p-split"}, "P",
        string_format("speculative decoding split probability (default: %.2f)", (double)params.speculative.draft.p_split),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.p_split = std::stof(value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_P_SPLIT"));
    add_opt(common_arg(
        {"--spec-draft-p-min", "--draft-p-min"}, "P",
        string_format("stop before a draft below this probability (Nano MTP uses full-vocabulary top-1, 0 disables, default: %.2f)", (double)params.speculative.draft.p_min),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.p_min = std::stof(value);
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_P_MIN;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN"));
    add_opt(common_arg(
        {"--draft-temp-scale", "--spec-draft-temp-scale"}, "SCALE",
        string_format("scale DFlash-2 proposal temperature relative to target temperature when sampling (exact p/q, default: %.2f)", (double)params.speculative.draft.draft_temp_scale),
        [](common_params & params, const std::string & value) {
            const float v = std::stof(value);
            if (!std::isfinite(v) || v <= 0.0f) {
                throw std::invalid_argument("--draft-temp-scale must be a finite positive number");
            }
            params.speculative.draft.draft_temp_scale = v;
            params.speculative.draft.draft_temp_scale_set = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_DFLASH2_TSCALE"));
    add_opt(common_arg(
        {"--spec-grammar-forced"},
        "with a grammar (JSON schema, tool calls): cut each speculative draft after the first token the grammar rejects, "
        "and fill the draft up to its maximum length with the tokens the grammar forces; without a draft model these tokens are the "
        "whole draft, and only while one user is active (default: off)",
        [](common_params & params) {
            params.speculative.grammar_forced = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_GRAMMAR_FORCED"));
    add_opt(common_arg(
        {"--spec-draft-vocab-map"}, "{auto,auto:N,auto:TAG,none,FNAME}",
        "draft-only vocabulary shortlist for the MTP draft head; the target is unaffected. 'auto' uses the list compiled in for this "
        "model's tokenizer and architecture (every quant of a supported base model, e.g. Qwen3.8-27B), 'auto:N' the one of size N, "
        "FNAME a llama-mtp-vocab-v1 map, 'none' the full vocabulary (default: auto; a model with no built-in list "
        "drafts over the full vocabulary). With eligible DSJ and no map/hot overrides, compatible models use ordered RM24H with 2048 hot slots; explicit auto and hot 0 keep the prior shortlist. "
        "'auto:TAG' picks a tagged list with its own hot slots (Gemma 4: auto:enzh, English + Chinese + code, 65,536 ids, 4,096 hot); "
        "Gemma 4 'auto' uses auto:enzh only with LLAMA_TAGGED_VOCAB_AUTO=1",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.vocab_map = value;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_MAP;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_VOCAB_MAP"));
    add_opt(common_arg(
        {"--spec-draft-vocab-hot"}, "N",
        string_format("number of trailing entries of the draft vocabulary map that are adaptive hot slots, "
                      "repointed at token ids seen in recent requests (default: %d, 0 = fully static map)",
                      params.speculative.draft.vocab_hot),
        [](common_params & params, int value) {
            params.speculative.draft.vocab_hot = value;
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_VOCAB_HOT;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_VOCAB_HOT"));
    add_opt(common_arg(
        {"--spec-draft-vocab-bypass"}, "F",
        "server: the drafter scores the full head instead of the shortlist while more than this share (0..1) of a slot's "
        "recent tokens is outside the shortlist (text in a language the map does not cover); checked on the prompt's tail "
        "and then every 64 generated tokens, and the shortlist comes back when the share falls under half of F. "
        "Works for MTP, DSpine and DSpark drafters. Negative = never (default: -1)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.vocab_bypass = std::stof(value);
            if (params.speculative.draft.vocab_bypass > 1.0f) {
                throw std::invalid_argument("--spec-draft-vocab-bypass must be <= 1 (negative disables it)");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_DRAFT_VOCAB_BYPASS"));
    add_opt(common_arg(
        {"--spec-draft-window"}, "N",
        "[EXPERIMENTAL] MTP drafter attention window: the drafter attends only to its last N positions plus "
        "--spec-draft-window-sink sink positions; its KV cache becomes a ring of that size (default: min(slot ctx, 249856 / 149504 / 116736) "
        "for 1..3 slots or min(slot ctx, 196608/np) for 4+ slots on 24 GB+ / no preset (small-card presets keep their window), 0 = full attention; "
        "one slot on a SJ-KVaRN trunk and -c 0 keep their window; the fit steps down when it does not fit; LLAMA_DRAFT_WINDOW_CAP=off keeps the old preset windows)",
        [](common_params & params, int value) {
            params.speculative.draft.attn_window = std::max(0, value);
            params.speculative.draft.attn_window_set = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-window-sink"}, "N",
        "[EXPERIMENTAL] sink positions (the first N) kept with --spec-draft-window (default: 128)",
        [](common_params & params, int value) {
            params.speculative.draft.attn_sink = std::max(0, value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-window-max"}, "N",
        "[EXPERIMENTAL] draft window loan: with --spec-draft-window W > 0, several slots and a unified KV cache, the MTP "
        "drafter's window may grow at runtime from W up to N positions (-1 = the whole context) while the device has "
        "free memory, and gives it back when that memory is needed. The fit counts W only (default: 0 = fixed window)",
        [](common_params & params, int value) {
            params.speculative.draft.attn_window_max = value < 0 ? -1 : value;
        }
    ).set_env("LLAMA_ARG_SPEC_DRAFT_WINDOW_MAX").set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spec-dspark-window"}, "N",
        "[EXPERIMENTAL] DSpark drafter attention window: its full-attention layers attend only to the last N positions "
        "plus --spec-dspark-window-sink sink positions, and their KV cache becomes a ring of that size instead of the "
        "full context (default: 0 = full attention). Needs the plain draft cache (not --spec-draft-sjkvarn)",
        [](common_params & params, int value) {
            params.speculative.draft.dspark_window = std::max(0, value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DSPARK_WINDOW"));
    add_opt(common_arg(
        {"--spec-dspark-window-sink"}, "N",
        "[EXPERIMENTAL] sink positions (the first N) kept with --spec-dspark-window (default: 128)",
        [](common_params & params, int value) {
            params.speculative.draft.dspark_window_sink = std::max(0, value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DSPARK_WINDOW_SINK"));
    add_opt(common_arg(
        {"--spec-draft-backend-sampling"},
        {"--no-spec-draft-backend-sampling"},
        string_format("offload draft sampling to the backend (default: %s)",
                      params.speculative.draft.backend_sampling ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.speculative.draft.backend_sampling = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_BACKEND_SAMPLING"));
    add_opt(common_arg(
        {"--spec-draft-sampling"}, "{greedy,probabilistic}",
        string_format("how the draft is sampled: greedy takes its argmax, probabilistic samples it and has "
                      "the target verify by rejection sampling (default: %s)",
                      params.speculative.draft.probabilistic ? "probabilistic" : "greedy"),
        [](common_params & params, const std::string & value) {
            if (value == "greedy") {
                params.speculative.draft.probabilistic = false;
            } else if (value == "probabilistic") {
                params.speculative.draft.probabilistic = true;
                LOG_WRN("--spec-draft-sampling probabilistic: only DFlash2 drafts sample here; for the other drafters "
                        "the sampled-draft path is exact p/q drafting (LLAMA_SPEC_PQ=1)\n");
            } else {
                throw std::invalid_argument("invalid value, must be one of: greedy, probabilistic");
            }
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_DRAFT_SAMPLING;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_SAMPLING"));
    add_opt(common_arg(
        {"--spec-tree"},
        "exact tree speculation (default: off): a DFlash 2 draft is verified as a tree of 8..32 rows (drawn chain, "
        "lattice and prompt-match siblings, ancestor mask), with online draft-probability calibration; the output law "
        "is unchanged. Tuning via LLAMA_SPEC_XTREE_* (common/spec-xtree.h)",
        [](common_params &) {
            common_spec_xtree_force(true);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--attn-sparse"}, "{none,lsa,lsa-pos,lsa-oracle}",
        "EXPERIMENTAL, lossy: latent sparse attention quality probe (default: none). Needs --attn-sparse-map; tuning "
        "via LLAMA_LSA_KEEP/KEEP_FRAC/SINKS/WINDOW/MIN_POS/MAX_ROWS; LLAMA_LSA_FAST=1 attends over the kept cells only (see src/llama-lsa.h)",
        [](common_params &, const std::string & value) {
            if (value != "none" && value != "lsa" && value != "lsa-pos" && value != "lsa-oracle") {
                throw std::invalid_argument("invalid value, must be one of: none, lsa, lsa-pos, lsa-oracle");
            }
            const auto set_if_unset = [](const char * k, const char * v) {
                const char * cur = std::getenv(k);
                if (cur != nullptr && cur[0] != '\0') {
                    return;
                }
#ifdef _WIN32
                _putenv_s(k, v);
#else
                setenv(k, v, 0);
#endif
            };
#ifdef _WIN32
            _putenv_s("LLAMA_LSA_MODE", value.c_str());
#else
            setenv("LLAMA_LSA_MODE", value.c_str(), 1);
#endif
            if (value == "lsa" || value == "lsa-pos") {
                // Out-of-the-box defaults for SJ-KVaRN LSA (user env vars always win).
                set_if_unset("LLAMA_LSA_IDX_CACHE", "1");
                if (!std::getenv("LLAMA_LSA_IDX_Q4") && !std::getenv("LLAMA_LSA_IDX_Q8")) {
                    set_if_unset("LLAMA_LSA_IDX_Q4", "1");
                }
            }
        }
    ));
    add_opt(common_arg(
        {"--lsa-map", "--attn-sparse-map"}, "FNAME",
        "LSA index map sidecar GGUF (scripts/lsa_convert_map.py)",
        [](common_params &, const std::string & value) {
#ifdef _WIN32
            _putenv_s("LLAMA_LSA_MAP", value.c_str());
#else
            setenv("LLAMA_LSA_MAP", value.c_str(), 1);
#endif
        }
    ));
    add_opt(common_arg(
        {"--spec-mb-mtp"},
        {"--no-spec-mb-mtp"},
        "mb-MTP (mode-biased MTP) on by default with MTP or DSpark drafting; --no-spec-mb-mtp for exact sampling. Keep a rejected draft if p(draft) >= p(residual replacement), excluding EOG and stop tokens; "
        "--no-spec-mb-mtp keeps exact (lossless) acceptance (default: on with --spec-type draft-mtp, draft-mtp-adaptive or draft-dspark, otherwise off); with no depth flags MTP drafts at adaptive depth 3-5 and the Inkling DSpark drafter at depth 4 (LLAMA_DSPARK_MB_DEPTH=0 keeps --spec-draft-n-max)",
        [](common_params & params, bool value) {
            params.sampling.spec_lossy = value;
            params.sampling.spec_lossy_explicit = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_MB_MTP"));
    add_opt(common_arg(
        {"--spec-mb-kappa"}, "N",
        "mb-MTP likelihood-ratio cap: a rejected draft is kept with a probability that bounds the output law to "
        "p(x)/N <= p_mb(x) <= N*p(x) for every token (no support wipeout; with --spec-mb-pos-weight N is the geometric "
        "mean of the per-position caps, so early positions get a larger cap); <= 1 = classic unbounded rule (default: 3.0)",
        [](common_params & params, const std::string & value) {
            const float k = std::stof(value);
            if (!std::isfinite(k) || k < 0.0f) {
                throw std::invalid_argument("error: --spec-mb-kappa must be a finite number >= 0");
            }
            params.sampling.spec_mb_kappa = k;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_MB_KAPPA"));
    add_opt(common_arg(
        {"--spec-mb-alpha"}, "N",
        "mb-MTP rescue threshold: keep a rejected draft only if p(draft) >= N * p(replacement) (default: 1.0 = classic rule)",
        [](common_params & params, const std::string & value) {
            const float a = std::stof(value);
            if (!std::isfinite(a) || a < 0.0f) {
                throw std::invalid_argument("error: --spec-mb-alpha must be a finite number >= 0");
            }
            params.sampling.spec_mb_alpha = a;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_MB_ALPHA"));
    add_opt(common_arg(
        {"--spec-mb-pos-weight"},
        {"--no-spec-mb-pos-weight"},
        "with --spec-mb-kappa > 1: scale log(kappa) by the draft position's continuation value (looser early in the block, tighter at the end; default: off)",
        [](common_params & params, bool value) {
            params.sampling.spec_mb_pos_weight = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_MB_POS_WEIGHT"));
    add_opt(common_arg(
        {"--spec-mb-no-consec"},
        {"--no-spec-mb-no-consec"},
        "mb-MTP: verify exactly at the position right after a rescue within one draft round (default: off)",
        [](common_params & params, bool value) {
            params.sampling.spec_mb_no_consec = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_MB_NO_CONSEC"));
    add_opt(common_arg(
        {"--no-spec-mb-mtp"},
        "keep exact sampling for quality measurements",
        [](common_params & params) {
            params.sampling.spec_lossy = false;
            params.sampling.spec_lossy_explicit = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--spec-draft-device", "-devd", "--device-draft"}, "<dev1,dev2,..>",
        "comma-separated list of devices to use for offloading the draft model (none = don't offload, default: follows --device)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.devices = parse_device_list(value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    GGML_ASSERT(params.speculative.draft.n_gpu_layers < 0); // string_format would need to be extended for a default >= 0
    add_opt(common_arg(
        {"--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"}, "N",
        string_format("max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)",
            params.speculative.draft.n_gpu_layers == -1 ? "auto" : "all"),
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.speculative.draft.n_gpu_layers = -1;
            } else if (value == "all") {
                params.speculative.draft.n_gpu_layers = -2;
            } else {
                params.speculative.draft.n_gpu_layers = std::stoi(value);
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: no usable GPU found, --gpu-layers-draft option will be ignored\n");
                fprintf(stderr, "warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                fprintf(stderr, "warning: consult docs/build.md for compilation instructions\n");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_N_GPU_LAYERS_DRAFT"));
    add_opt(common_arg(
        {"--spec-draft-model", "-md", "--model-draft"}, "FNAME",
        "draft model for speculative decoding (default: unused)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.mparams.path = value;
            params.speculative.draft.mparams.hf_file = value; // will be used if --spec-draft-hf is set
            params.speculative.draft.named_file = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_IMATRIX}).set_env("LLAMA_ARG_SPEC_DRAFT_MODEL"));
    add_opt(common_arg(
        {"--spec-selfdraft-adapter"}, "FNAME",
        "suffix LoRA of --spec-type draft-self, with which the target drafts for itself (default: the --spec-draft-model file)",
        [](common_params & params, const std::string & value) {
            params.speculative.selfdraft.adapter = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SELFDRAFT_ADAPTER"));
    add_opt(common_arg(
        {"--spec-selfdraft-mode"}, "{one-pass,two-pass}",
        "one-pass: each verify decode also drafts the next round; two-pass: a separate draft decode per round (default: one-pass)",
        [](common_params & params, const std::string & value) {
            if (value != "one-pass" && value != "two-pass") {
                throw std::invalid_argument("invalid value, expected one-pass or two-pass");
            }
            params.speculative.selfdraft.mode = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SELFDRAFT_MODE"));
    add_opt(common_arg(
        {"--spec-type"}, common_speculative_all_types_str(),
        string_format("comma-separated list of types of speculative decoding to use (default: auto, i.e. the model's "
            "built-in drafter with its measured settings for %s, %s for other models; any explicit value, "
            "including none, turns auto off, explicit --spec-draft-* values are kept)\n",
            common_speculative_family_defaults_str().c_str(),
            common_speculative_type_name_str(params.speculative.types).c_str()),
        [](common_params & params, const std::string & value) {
            const auto types_str = string_split<std::string>(value, ',');
            auto types = common_speculative_types_from_names(types_str);
            params.speculative.types.insert(params.speculative.types.end(), types.begin(), types.end());
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_TYPE"));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-min"}, "N",
        string_format("minimum number of ngram tokens to use for ngram-based speculative decoding (default: %d)", params.speculative.ngram_mod.n_min),
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram n-min must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_min = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-max"}, "N",
        string_format("maximum number of ngram tokens to use for ngram-based speculative decoding (default: %d)", params.speculative.ngram_mod.n_max),
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram n-max must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-cache-n-max"}, "N",
        "maximum number of tokens to draft for ngram-cache speculative decoding, 0 = built-in default of 8 (default: 0)",
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram-cache n-max must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_cache.n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-cache-adaptive"},
        "ngram-cache adaptive draft depth: the per-round draft cap moves between --spec-ngram-cache-n-min-adaptive and "
        "--spec-ngram-cache-n-max with the acceptance history (the draft-mtp-adaptive controller) (default: off)",
        [](common_params & params) {
            params.speculative.ngram_cache.adaptive = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-cache-n-min-adaptive"}, "N",
        string_format("ngram-cache adaptive draft depth: lowest depth and starting depth (default: %d)", params.speculative.ngram_cache.n_min_adaptive),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram-cache n-min-adaptive must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_cache.n_min_adaptive = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-n-rs-seq"}, "N",
        "recurrent-state snapshots per sequence kept by the target context for in-place rollback of partial draft "
        "acceptances on GDN/SSM (hybrid) models, -1 = derive from the drafters: draft n-max for MTP/EAGLE3/DFlash/DSpark, "
        "the draft width capped at 8 for the n-gram drafters; 0 = none (every partial acceptance restores a checkpoint "
        "and replays the accepted tokens) (default: -1)",
        [](common_params & params, int value) {
            if (value < -1 || value > 1024) {
                throw std::invalid_argument("spec-n-rs-seq must be between -1 and 1024 inclusive");
            }
            params.speculative.n_rs_seq_override = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-cache-hot-frac"}, "F",
        string_format("ngram-cache hot list: fraction of static and read-only dynamic lookup cache files kept resident in RAM, highest-utility n-grams first; "
            "the rest stays on disk (only a 16-byte index entry each) and is read on first use; reduces steady-state RAM; writable dynamic caches stay fully resident; 0 = load the whole file (default: %.2f)",
            (double) params.speculative.ngram_cache.hot_frac),
        [](common_params & params, const std::string & value) {
            size_t end = 0;
            const float f = std::stof(value, &end);
            if (end != value.size() || !(f >= 0.0f && f <= 1.0f)) {
                throw std::invalid_argument("ngram-cache hot fraction must be between 0 and 1 inclusive");
            }
            params.speculative.ngram_cache.hot_frac = f;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-cache-n-min"}, "N",
        "minimum number of draft tokens for ngram-cache speculative decoding, shorter drafts are discarded so the next --spec-type drafts instead, 0 = keep every draft (default: 0)",
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram-cache n-min must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_cache.n_min = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-match"}, "N",
        string_format("ngram-mod lookup length (default: %d)", params.speculative.ngram_mod.n_match),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_match = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-simple-size-n"}, "N",
        string_format("ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_simple.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_simple.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-simple-size-m"}, "N",
        string_format("ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_simple.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_simple.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-simple-min-hits"}, "N",
        string_format("minimum hits for ngram-simple speculative decoding (default: %d)", params.speculative.ngram_simple.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_simple.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-map-k-size-n"}, "N",
        string_format("ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_map_k.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k-size-m"}, "N",
        string_format("ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_map_k.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k-min-hits"}, "N",
        string_format("minimum hits for ngram-map-k speculative decoding (default: %d)", params.speculative.ngram_map_k.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_map_k.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-map-k4v-size-n"}, "N",
        string_format("ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_map_k4v.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k4v.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k4v-size-m"}, "N",
        string_format("ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_map_k4v.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k4v.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k4v-min-hits"}, "N",
        string_format("minimum hits for ngram-map-k4v speculative decoding (default: %d)", params.speculative.ngram_map_k4v.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_map_k4v.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    //
    // removed params
    //

    add_opt(common_arg(
        {"--draft", "--draft-n", "--draft-max"}, "N",
        "the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use --spec-draft-n-max or --spec-ngram-mod-n-max");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_DRAFT_MAX"));
    add_opt(common_arg(
        {"--draft-min", "--draft-n-min"}, "N",
        "the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use --spec-draft-n-min or --spec-ngram-mod-n-min");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_DRAFT_MIN"));
    add_opt(common_arg(
        {"--spec-ngram-size-n"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-size-n or --spec-ngram-mod-n-match",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-size-n");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spec-ngram-size-m"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-size-m",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-size-m");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spec-ngram-min-hits"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-min-hits",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-min-hits");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));

    //
    // TTS params
    //

    add_opt(common_arg(
        {"--tts-lang"}, "FNAME",
        "language (ISO 639-1) for audio generation\n"
        "see tts/README.md for per-model usage notes",
        [](common_params & params, const std::string & value) {
            params.tts_lang = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--tts-voice"}, "VOICE",
        "voice for audio generation (model-dependent)\n"
        "see tts/README.md for per-model usage notes",
        [](common_params & params, const std::string & value) {
            params.tts_voice = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--tts-speaker-file"}, "FNAME",
        "speaker file path for audio generation",
        [](common_params & params, const std::string & value) {
            params.tts_speaker_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS}));

    //
    // diffusion params
    //

    add_opt(common_arg(
        {"--diffusion-steps"}, "N",
        string_format("number of diffusion steps (default: %d)", params.diffusion.steps),
        [](common_params & params, int value) { params.diffusion.steps = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-visual"},
        string_format("enable visual diffusion mode (show progressive generation) (default: %s)", params.diffusion.visual_mode ? "true" : "false"),
        [](common_params & params) { params.diffusion.visual_mode = true; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-eps"}, "F",
        string_format("epsilon for timesteps (default: %.6f)", (double) params.diffusion.eps),
        [](common_params & params, const std::string & value) { params.diffusion.eps = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-algorithm"}, "N",
        string_format(
            "diffusion algorithm: 0=DIFFUSION_ALGORITHM_ORIGIN, 1=DIFFUSION_ALGORITHM_ENTROPY_BASED, "
            "2=DIFFUSION_ALGORITHM_MARGIN_BASED, 3=DIFFUSION_ALGORITHM_RANDOM, "
            "4=DIFFUSION_ALGORITHM_CONFIDENCE_BASED (default: %d)", params.diffusion.algorithm),
        [](common_params & params, int value) { params.diffusion.algorithm = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-alg-temp"}, "F",
        string_format("dream algorithm temperature (default: %.3f)", (double) params.diffusion.alg_temp),
        [](common_params & params, const std::string & value) { params.diffusion.alg_temp = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-block-length"}, "N",
        string_format("llada block length for generation (default: %d)", params.diffusion.block_length),
        [](common_params & params, int value) { params.diffusion.block_length = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-cfg-scale"}, "F",
        string_format("llada classifier-free guidance scale (default: %.3f)", (double) params.diffusion.cfg_scale),
        [](common_params & params, const std::string & value) { params.diffusion.cfg_scale = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-add-gumbel-noise"}, "F",
        string_format("add gumbel noise to the logits if temp > 0.0 (default: %s)", params.diffusion.add_gumbel_noise ? "true" : "false"),
        [](common_params & params, const std::string & value) { params.diffusion.add_gumbel_noise = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        { "-lr", "--learning-rate" }, "ALPHA",
        string_format("adamw or sgd optimizer alpha (default: %.2g); note: sgd alpha recommended ~10x (no momentum)", (double) params.lr.lr0),
        [](common_params & params, const std::string & value) { params.lr.lr0 = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg({ "-lr-min", "--learning-rate-min" }, "ALPHA",
        string_format("(if >0) final learning rate after decay (if -decay-epochs is set, default=%.2g)",
            (double) params.lr.lr_min),
        [](common_params & params, const std::string & value) { params.lr.lr_min = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-decay-epochs", "--learning-rate-decay-epochs"}, "ALPHA",
        string_format("(if >0) decay learning rate to -lr-min after this many epochs (exponential decay, default=%.2g)", (double) params.lr.decay_epochs),
        [](common_params & params, const std::string & value) { params.lr.decay_epochs = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-wd", "--weight-decay"}, "WD",
        string_format("adamw or sgd optimizer weight decay (0 is off; recommend very small e.g. 1e-9) (default: %.2g).", (double) params.lr.wd),
        [](common_params & params, const std::string & value) { params.lr.wd = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-val-split", "--val-split"}, "FRACTION",
        string_format("fraction of data to use as validation set for training (default: %.2g).", (double) params.val_split),
        [](common_params & params, const std::string & value) { params.val_split = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-epochs", "--epochs"}, "N",
        string_format("optimizer max # of epochs (default: %d)", params.lr.epochs),
        [](common_params & params, int epochs) { params.lr.epochs = epochs; }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-opt", "--optimizer"}, "sgd|adamw", "adamw or sgd",
        [](common_params & params, const std::string & name) {
            params.optimizer = common_opt_get_optimizer(name.c_str());
            if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_COUNT) {
                throw std::invalid_argument("invalid --optimizer, valid options: adamw, sgd");
            }
        }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"--check"},
        string_format("check rather than generate results (default: %s)", params.check ? "true" : "false"),
        [](common_params & params) {
            params.check = true;
        }
    ).set_examples({LLAMA_EXAMPLE_RESULTS}));
    add_opt(common_arg(
        {"--save-logits"},
        string_format("save final logits to files for verification (default: %s)", params.save_logits ? "true" : "false"),
        [](common_params & params) {
            params.save_logits = true;
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--logits-output-dir"}, "PATH",
        string_format("directory for saving logits output files (default: %s)", params.logits_output_dir.c_str()),
        [](common_params & params, const std::string & value) {
            params.logits_output_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--tensor-filter"}, "REGEX",
        "filter tensor names for debug output (regex pattern, can be specified multiple times)",
        [](common_params & params, const std::string & value) {
            params.tensor_filter.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));

    // presets

    add_opt(common_arg({"headed", "headless"}, "card preset mode: headed leaves 1024 MiB free; headless leaves 500 MiB (8dense is headless-only)",
        [](common_params &) {}
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--preset"}, "auto|24dense|16dense|12dense|10dense|8dense|24ink|12ink|10ink|8ink|16qwen4|12qwen4|10qwen4|8qwen4|24glim|10glim",
        "card profile: auto = picked from the -m file (it must be a model the presets were made for) and the memory of "
        "the smallest GPU in use (--device, else all; cards of different sizes need --device); *dense = 27B dense, *ink = Inkling 2 Mini (8/10/12ink: experts in RAM, auto-sized VRAM expert cache, "
        "4/4 KV, drafter off unless --card-drafter on; 24ink: whole model on the GPU, 262K, DSpark drafter "
        "Inkling-2-Mini-ATX-Drafter-Q8_0.gguf from beside the model, or from the -hf repo), *qwen4 = Qwen4-35B-A3B small cards (8/10/12/16qwen4: auto-sized VRAM expert cache, 4/4 KV, built-in MTP on GPU), *glim = Muse Glimmer 1.5 (10 and 24 GB cards; auto on another size starts without a preset); append headless or "
        "-headless for a 500 MiB margin (default: 1024; 8dense: always 500); explicit flags override",
        [](common_params & params, const std::string & value) {
            if (value == "auto" || value == "auto-headless") {
                // resolved from the command line before the handlers run; nothing else can resolve it
                if (params.card_preset.empty() && !params.card_preset_auto_none) {
                    throw std::invalid_argument("--preset auto works on the command line only");
                }
                return;
            }
            params.card_preset = common_card_preset_get(value).name;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"24dense", "24dense-headless"}, "alias for --preset 24dense",
        [](common_params & params) { params.card_preset = "24dense"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"16dense", "16dense-headless"}, "alias for --preset 16dense (default 1 slot; supports -np 2..4)",
        [](common_params & params) { params.card_preset = "16dense"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"12dense", "12dense-headless"}, "alias for --preset 12dense (default 1 slot; supports -np 2..4)",
        [](common_params & params) { params.card_preset = "12dense"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"10dense", "10dense-headless"}, "alias for --preset 10dense (best known/recheck before ship; one slot)",
        [](common_params & params) { params.card_preset = "10dense"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"8dense", "8dense-headless"}, "alias for --preset 8dense (one slot)",
        [](common_params & params) { params.card_preset = "8dense"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--card-drafter"}, "auto|on|off",
        "*ink card presets: speculative DSpark drafter (default: auto = off: at 100K depth its ~1.4 GB of VRAM costs more "
        "expert cache than drafting gains on 8/10/12 GB; on = use it, e.g. for short-context 12 GB use, where it is +10-12%; "
        "24ink: auto = on, off drops it)",
        [](common_params & params, const std::string & value) {
            if (value != "auto" && value != "on" && value != "off") {
                throw std::invalid_argument("expected auto, on or off");
            }
            params.card_drafter = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_CARD_DRAFTER"));
    add_opt(common_arg({"24glim", "24glim-headless"}, "alias for --preset 24glim (Muse Glimmer 1.5, 24 GB card)",
        [](common_params & params) { params.card_preset = "24glim"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"10glim", "10glim-headless"}, "alias for --preset 10glim (Muse Glimmer 1.5, 10 GB card)",
        [](common_params & params) { params.card_preset = "10glim"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"24ink", "24ink-headless"}, "alias for --preset 24ink (Inkling 2 Mini, 24 GB card, one slot, DSpark drafter; with -np 2..4 it runs 24ink-mu4)",
        [](common_params & params) { params.card_preset = "24ink"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"24ink-mu4", "24ink-mu4-headless"}, "alias for --preset 24ink-mu4 (Inkling 2 Mini, 24 GB card, 4 users x 106K, separate KV streams, drafter kept when it fits at -c)",
        [](common_params & params) { params.card_preset = "24ink-mu4"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"12ink", "12ink-headless"}, "alias for --preset 12ink (Inkling 2 Mini, 12 GB card, one slot)",
        [](common_params & params) { params.card_preset = "12ink"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"10ink", "10ink-headless"}, "alias for --preset 10ink (Inkling 2 Mini, 10 GB card, one slot)",
        [](common_params & params) { params.card_preset = "10ink"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"8ink", "8ink-headless"}, "alias for --preset 8ink (Inkling 2 Mini, 8 GB card, one slot)",
        [](common_params & params) { params.card_preset = "8ink"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"16qwen4", "16qwen4-headless"}, "alias for --preset 16qwen4 (Qwen4-35B-A3B, 16 GB card, 256K ctx; default 1 slot, supports -np 2..4)",
        [](common_params & params) { params.card_preset = "16qwen4"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"12qwen4", "12qwen4-headless"}, "alias for --preset 12qwen4 (Qwen4-35B-A3B, 12 GB card, 256K ctx; default 1 slot, supports -np 2..4)",
        [](common_params & params) { params.card_preset = "12qwen4"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"10qwen4", "10qwen4-headless"}, "alias for --preset 10qwen4 (Qwen4-35B-A3B, 10 GB card, one slot, 256K ctx)",
        [](common_params & params) { params.card_preset = "10qwen4"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg({"8qwen4", "8qwen4-headless"}, "alias for --preset 8qwen4 (Qwen4-35B-A3B, 8 GB card, one slot, 208K ctx)",
        [](common_params & params) { params.card_preset = "8qwen4"; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--embd-gemma-default"},
        string_format("use default EmbeddingGemma model (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF";
            params.model.hf_file = "embeddinggemma-300M-qat-Q4_0.gguf";
            params.port = 8011;
            params.n_ubatch = 2048;
            params.n_batch = 2048;
            params.n_parallel = 32;
            params.n_ctx = 2048*params.n_parallel;
            params.verbose_prompt = true;
            params.embedding = true;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-1.5b-default"},
        string_format("use default Qwen 2.5 Coder 1.5B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-1.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-3b-default"},
        string_format("use default Qwen 2.5 Coder 3B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-3B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-3b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-7b-default"},
        string_format("use default Qwen 2.5 Coder 7B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-7b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-7b-spec"},
        string_format("use Qwen 2.5 Coder 7B + 0.5B draft for speculative decoding (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-7b-q8_0.gguf";
            params.speculative.draft.mparams.hf_repo = "ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF";
            params.speculative.draft.mparams.hf_file = "qwen2.5-coder-0.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-14b-spec"},
        string_format("use Qwen 2.5 Coder 14B + 0.5B draft for speculative decoding (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-14B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-14b-q8_0.gguf";
            params.speculative.draft.mparams.hf_repo = "ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF";
            params.speculative.draft.mparams.hf_file = "qwen2.5-coder-0.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-30b-default"},
        string_format("use default Qwen 3 Coder 30B A3B Instruct (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen3-Coder-30B-A3B-Instruct-Q8_0-GGUF";
            params.model.hf_file = "qwen3-coder-30b-a3b-instruct-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--gpt-oss-20b-default"},
        string_format("use gpt-oss-20b (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gpt-oss-20b-GGUF";
            params.model.hf_file = "gpt-oss-20b-mxfp4.gguf";
            params.port = 8013;
            params.n_ubatch = 2048;
            params.n_batch = 32768;
            params.n_parallel = 2;
            params.n_ctx = 131072*params.n_parallel;
            params.sampling.temp = 1.0f;
            params.sampling.top_p = 1.0f;
            params.sampling.top_k = 0;
            params.sampling.min_p = 0.01f;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--gpt-oss-120b-default"},
        string_format("use gpt-oss-120b (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gpt-oss-120b-GGUF";
            params.port = 8013;
            params.n_ubatch = 2048;
            params.n_batch = 32768;
            params.n_parallel = 2;
            params.n_ctx = 131072*params.n_parallel;
            params.sampling.temp = 1.0f;
            params.sampling.top_p = 1.0f;
            params.sampling.top_k = 0;
            params.sampling.min_p = 0.01f;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--vision-gemma-4b-default"},
        string_format("use Gemma 3 4B QAT (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gemma-3-4b-it-qat-GGUF";
            params.port = 8014;
            params.n_ctx = 0;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--vision-gemma-12b-default"},
        string_format("use Gemma 3 12B QAT (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gemma-3-12b-it-qat-GGUF";
            params.port = 8014;
            params.n_ctx = 0;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-default"},
        string_format("enable the n-gram speculative preset (--spec-type ngram-mod, n-match 24, n-min 48, n-max 64); "
            "this is not the per-family model default (e.g. the qwen35 MTP drafter), which it replaces like any explicit --spec-type"),
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
            params.speculative.user_set |= COMMON_PARAMS_SPECULATIVE_USER_TYPE;
            params.speculative.ngram_mod.n_match = 24;
            params.speculative.ngram_mod.n_min = 48;
            params.speculative.ngram_mod.n_max = 64;

            // TODO: not sure if this is a good config - explore more settings and potentially enable it
            //params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
            //params.speculative.ngram_map_k4v.size_n = 8;
            //params.speculative.ngram_map_k4v.size_m = 24;
            //params.speculative.ngram_map_k4v.min_hits = 2;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    return ctx_arg;
}

void common_params_add_preset_options(std::vector<common_arg> & args) {
    // arguments below won't be treated as CLI args, only preset options
    args.push_back(common_arg(
        {"load-on-startup"}, "NAME",
        "in server router mode, autoload this model on startup",
        [](common_params &, const std::string &) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_LOAD_ON_STARTUP).set_preset_only());

    args.push_back(common_arg(
        {"stop-timeout"}, "SECONDS",
        "in server router mode, force-kill model instance after this many seconds of graceful shutdown",
        [](common_params &, int) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_STOP_TIMEOUT).set_preset_only());

    args.push_back(common_arg(
        {"dedup-cache-models"}, "0|1",
        "in server router mode, hide a cached model from the model list when this preset resolves to the same model file",
        [](common_params &, const std::string &) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_DEDUP_CACHE_MODELS).set_preset_only());

    // args.push_back(common_arg(
    //     {"pin"},
    //     "in server router mode, do not unload this model if models_max is exceeded",
    //     [](common_params &) { /* unused */ }
    // ).set_preset_only());
}
