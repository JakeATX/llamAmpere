#pragma once

#include "common.h"
#include "arg.h"

#include <string>
#include <vector>
#include <map>
#include <set>

//
// INI preset parser and writer
//

constexpr const char * COMMON_PRESET_DEFAULT_NAME = "default";

struct common_card_preset {
    std::string name;
    std::string version;
    std::string status;
    std::string pending;
    std::vector<std::pair<std::string, std::string>> options;
    std::vector<std::pair<std::string, std::string>> env;
    size_t fit_margin_mib = 1024;
    size_t fit_margin_headless_mib = 500;
    // fork (UBALL): peak ub of the dynamic ub ladder (the default path; common_init). 0 = the model's 24 GB ceiling
    // (arch table, as with no preset). ub_cap_mu applies with -np > 1 (0 = ub_cap). The -ub/-b options above are the fixed values --no-ub-auto keeps.
    int32_t ub_cap    = 0;
    int32_t ub_cap_mu = 0;
};

const common_card_preset & common_card_preset_get(const std::string & name, bool headless = false);
std::string common_card_preset_apply_env(const common_params & params);
std::string common_card_preset_lsa_map_missing();
// for that path: what is missing, what it costs and, for the map the presets name, where to get it
std::string common_card_preset_lsa_map_hint(const std::string & missing);
// fork (CONCFIX): how to get several requests at once with this card preset (one line, for logs)
std::string common_card_preset_multiuser_hint(const std::string & preset);
// Whether a card preset accepts multi-user (-np > 1); max_parallel_out receives the preset ceiling (0 = unbounded, 1 = single-slot)
bool common_card_preset_supports_multiuser(const std::string & preset, int32_t * max_parallel_out = nullptr);

struct common_preset_context;

struct common_preset {
    std::string name;

    // options are stored as common_arg to string mapping, representing CLI arg and its value
    std::map<common_arg, std::string> options;

    // convert preset to CLI argument list
    std::vector<std::string> to_args(const std::string & bin_path = "") const;

    // convert preset to INI format string
    std::string to_ini() const;

    // TODO: maybe implement to_env() if needed

    // modify preset options where argument is identified by its env variable
    void set_option(const common_preset_context & ctx, const std::string & env, const std::string & value);

    // unset option by its env variable
    void unset_option(const std::string & env);

    // get option value by its env variable, return false if not found
    bool get_option(const std::string & env, std::string & value) const;

    // merge another preset into this one, overwriting existing options
    void merge(const common_preset & other);

    // merge the CLI arguments of the router into the preset of a model, overwriting existing options
    // has_own_decensor: the model's own section sets --decensor. That choice (with its strength) is kept when the router
    // only turns the feature on (--decensor without a map)
    void merge_router_args(const common_preset & router, bool has_own_decensor);

    // apply preset options to common_params
    // optionally specify handled_keys to only apply a subset of options (identified by their env), if empty, apply all options
    void apply_to_params(common_params & params, const std::set<std::string> & handled_keys = std::set<std::string>()) const;
};

// interface for multiple presets in one file
using common_presets = std::map<std::string, common_preset>;

// context for loading and editing presets
struct common_preset_context {
    common_params default_params; // unused for now
    common_params_context ctx_params;
    std::map<std::string, common_arg> key_to_opt;

    bool filter_allowed_keys = false;
    std::set<std::string> allowed_keys;

    // if true, options unknown to the current example are skipped instead of being an error
    // used for config files shared by all binaries, where each binary only knows a subset of options
    bool ignore_unknown_keys = false;

    // if only_remote_allowed is true, only accept whitelisted keys
    common_preset_context(llama_example ex);

    // load presets from INI file
    common_presets load_from_ini(const std::filesystem::path & path, common_preset & global) const;

    // generate presets from cached models
    common_presets load_from_cache() const;

    // generate presets from local models directory
    // for the directory structure, see "Using multiple models" in server/README.md
    common_presets load_from_models_dir(const std::string & models_dir) const;

    // generate one preset from CLI arguments
    common_preset load_from_args(int argc, char ** argv) const;

    // cascade multiple presets if exist on both: base < added
    // if preset does not exist in base, it will be added without modification
    common_presets cascade(const common_presets & base, const common_presets & added) const;

    // apply presets over a base preset (same idea as CSS cascading)
    common_presets cascade(const common_preset & base, const common_presets & presets) const;
};
