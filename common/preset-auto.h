#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

// fork: --preset auto, one launch command for every card size. The card preset is picked from the model file (its
// architecture AND its shape must be a row of the arch table, common/arch-defaults.cpp) and the memory of the GPU(s)
// the run uses. Opt-in: only the values "auto" / "auto-headless" reach this code; every other --preset value and a run
// without --preset are unchanged. It never guesses: anything it cannot match stops the launch with the reason.

// The preset for a family ("ink", "dense") on a card with gpu_total_mib of memory: the largest listed size class the
// card reaches (24, 16, 12, 10, 8 GB) that has a ready preset of that family. "" = none (card below the 8 GB class).
std::string common_card_preset_auto_pick(const std::string & family, size_t gpu_total_mib);

// The config.ini option (long name) that --preset auto's `card` would set differently; "" = none, and the preset goes
// with the config.ini. `config` holds the values the config.ini sets and nothing later overrides, under every name of
// their option. Every option a preset sets counts, unless it is host, port, sampling, log or threads; so does a placement or
// memory option the preset leaves at its default. A value equal to the preset's (or to that default) is no conflict.
bool common_card_preset_config_harmless(const std::string & name); // host, port, sampling, log, threads, parallel
std::string common_card_preset_config_conflict(const struct common_card_preset & card, bool headless,
        const std::map<std::string, std::string> & config);

// for the CPU tests: these card sizes stand in for the GPUs that common_card_preset_auto would read ({} = the GPUs)
void common_card_preset_test_gpus(const std::vector<size_t> & mib);
const std::vector<size_t> & common_card_preset_test_gpus_get();

// What the resolver knows about the launch (filled by common_card_preset_auto; a test fills it by hand).
struct common_params;

struct common_card_preset_auto_input {
    std::string         model_path;           // for messages only
    std::string         arch;                 // general.architecture ("" = unreadable)
    int32_t             n_layer = 0;          // block_count - nextn_predict_layers
    int32_t             n_embd  = 0;          // embedding_length
    std::vector<size_t> gpu_mib;              // total MiB of each GPU the run uses: the --device ones, else every GPU
    bool                device_given = false; // --device / LLAMA_ARG_DEVICE named the cards
    bool                one_card = false;     // split mode none: the run uses one card (devices named in a config.ini go through `devices`)
    bool                table_on = true;      // false under LLAMA_ARCH_DEFAULTS=0
};

// The decision, without file or device access. Throws std::invalid_argument with the reason when:
// the arch table is off; the architecture has no row or no card preset; the file's shape is not the row's (another
// model under the same architecture name); no GPU; GPUs of different sizes and no --device; a card below 8 GB.
// With --device the smallest named card counts. `why` gets one line for the log.
std::string common_card_preset_auto_resolve(const common_card_preset_auto_input & in, std::string & why);

// Resolve --preset auto for this launch: reads the model file's header and the GPU sizes (GGML_CUDA_VRAM_CAP_MIB, the
// fit-test cap, counts as each card's size when set), then common_card_preset_auto_resolve. `devices` is the
// --device value ("" = not given). Throws std::invalid_argument as above, and for a model that is not a local file.
std::string common_card_preset_auto(const std::string & model_path, const std::string & devices, std::string & why,
        bool one_card = false);

// The one place that decides "context against experts on the card" for a start that names no preset.
// On by default; LLAMA_SMALL_CARD_MOE_PRESET=0 or
// LLAMA_DEFAULTS=legacy turns it off. Enabled for Inkling 2 Mini on one 8, 10 or
// 12 GB card only: there a plain start keeps 1,048,576 tokens, has no expert cache and computes the prompt's experts on
// the CPU. It acts only when the user has set nothing that touches placement or memory, and a start that then fails is
// loaded again without it, in the same process. "" = no preset for this model and card; never throws.
std::string common_card_preset_small_moe(const common_card_preset_auto_input & in, std::string & why);
std::string common_card_preset_small_moe(const std::string & model_path, std::string & why);

// true for an option (by one of its command line names) that cannot touch placement or memory; anything not listed
// keeps today's start
bool common_small_moe_harmless(const std::string & arg);

// one CUDA card below the 16 GB class: the only case the small-card rule can act on, asked before a -hf model is resolved
bool common_small_moe_card();

// for the CPU tests: the file a -hf model resolves to, so that nothing is downloaded ("" = resolve it)
void common_card_preset_test_hf_file(const std::string & file);
const std::string & common_card_preset_test_hf_file();

// every variable of the environment, as NAME=value
std::vector<std::string> common_small_moe_environment();
// the first LLAMA_* / GGML_* variable of `env` that is no option's own name and may change placement or memory ("" =
// none): with one set the start stays as it is
std::string common_small_moe_env_blocker(const std::vector<std::string> & env, const std::vector<std::string> & option_envs);

// Loads with the preset's settings if `fits` says they fit with their margin and `load` succeeds; else frees nothing
// itself (load() does), takes back the preset's environment, puts params.card_preset_today back and loads that.
void common_small_moe_load(common_params & params, const std::function<bool(const common_params &)> & fits,
        const std::function<bool(common_params &)> & load);
