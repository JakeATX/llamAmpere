#pragma once

#include <functional>
#include "common.h"

#include <string>

// per-family speculative decoding defaults
//
// a model family that ships its own drafter (e.g. a built-in MTP head) gets that drafter on by default, with the
// measured production settings, when the user did not choose --spec-type; adding a family = adding a row to the
// table in spec-defaults.cpp

struct common_speculative_family_default {
    const char * arch;           // general.architecture of the target model
    bool         mtp_head;       // the row applies when <arch>.nextn_predict_layers > 0 (true) or == 0 (false)
    const char * drafter;        // name used in the log line, e.g. "MTP drafter"

    enum common_speculative_type type;

    int32_t      n_max;          // --spec-draft-n-max
    int32_t      n_min_adaptive; // --spec-draft-n-min-adaptive
    float        p_min;          // --spec-draft-p-min
    const char * vocab_map;      // --spec-draft-vocab-map
};

// the table row for this architecture and number of MTP (nextn) layers, nullptr if the family has no default
const common_speculative_family_default * common_speculative_family_default_find(const std::string & arch, uint32_t n_nextn);

// "qwen35 with an MTP head: draft-mtp-adaptive, ..." for help texts
std::string common_speculative_family_defaults_str();

// apply the family default to spec (pure: no model file, no logging)
// nothing is applied when the user chose the drafting explicitly: --spec-type of any value (including none),
// a draft model (-md or a resolved sidecar), --eagle3 or --dflash
// fields the user set explicitly (spec.user_set) keep their values; the result is the same parameter set as the
// explicit flags --spec-type <type> --spec-draft-n-max ... would give, except that a non-explicit
// n-min-adaptive is clamped to an explicit n-max and a non-explicit n-max is raised to an explicit n-min-adaptive
// returns the applied row, nullptr if nothing was applied (also for an explicit --spec-draft-n-max 0)
const common_speculative_family_default * common_speculative_apply_family_default(
        common_params_speculative & spec, const std::string & arch, uint32_t n_nextn);

// returns true when the built-in MTP auto-default is skipped on a small-VRAM GPU (e.g. nemochonk on <= 12 GB)
// unless the user explicitly requested speculative drafting or LLAMA_DEFAULTS=legacy is set
bool common_speculative_family_default_skip_small_gpu(
        const common_params_speculative & spec,
        const std::string & arch,
        uint32_t n_nextn,
        size_t min_gpu_mib);

// true when a model family's auto-MTP default must be skipped for multi-slot offloaded-MoE runs
// (currently nemochonk with -np > 1 and CPU/offloaded MoE experts; explicit --spec-type still opts in)
bool common_speculative_family_default_skip_mu_offload(const common_params & params, const std::string & arch);

// Minimum GPU-resident routed-expert share (%) for auto-enabled speculative drafting on offloaded MoE models.
// Defaults to 28, for nemochonk only; LLAMA_SPEC_MIN_EXPERT_COV_PCT=N sets it for every family (0 disables).
int32_t common_speculative_min_expert_coverage_pct();

// Returns true when an auto-defaulted drafter should be skipped because CPU-offloaded MoE experts are active
// and the GPU-resident routed-expert share (permanent GPU layers + allocated expert cache) is below the
// coverage threshold. Explicit user speculative flags always win.
bool common_speculative_should_skip_low_coverage(
        const common_params_speculative & spec,
        size_t host_expert_bytes,
        size_t total_expert_bytes,
        size_t cached_expert_bytes,
        bool cache_status_known,
        double * out_gpu_pct = nullptr);
// read general.architecture and <arch>.nextn_predict_layers from the GGUF header of params.model.path (no tensor
// data) and apply the family default, logging one INFO line when it fires
// call after the model path is resolved and before the model is loaded, so that -fit and the context sizing see
// the drafter exactly as with explicit flags
// returns false if the resulting settings are invalid (explicit flags that contradict each other)
// Qwen 3.6 MoE: its default drafter is only for the plain start, decided by arithmetic (no fit, nothing loaded)
struct common_spec_card {
    size_t n_gpus    = 0; // GPUs this run sees
    size_t total_mib = 0; // of the first
    size_t free_mib  = 0;
};
// one GPU for the base drafter's estimate: bytes the model, context and compute need there, bytes on top, bytes free
struct common_spec_card_need {
    size_t need  = 0;
    size_t extra = 0;
    size_t free  = 0;
};
// every card that holds something has room, each on its own; false with none
bool common_speculative_cards_hold(const std::vector<common_spec_card_need> & cards);
// takes a defaulted drafter out of the settings
void common_speculative_drop_default(common_params_speculative & spec);
// a defaulted drafter that the structural base's stop made deeper goes back to its own depth, without the stop. False: not deeper
bool common_speculative_shallow_default(common_params_speculative & spec);
// false: no default drafter. why (optional): the first condition that is not met
bool common_speculative_qwen36_plain(const common_params & params, const common_spec_card & card, size_t file_mib, const char ** why = nullptr);
// card: null = ask the devices
// base_env false: leave the environment alone (parameters that only stand by as a fallback)
bool common_speculative_apply_model_default(common_params & params, const common_spec_card * card = nullptr, bool base_env = true);
// test hook: the card size and the memory estimate of the structural MTP drafter (0 / null = the real ones)
void common_speculative_test_set_base_card(size_t mib, bool (*fits)(const common_params &));

// a card preset's file drafter from the arch table (24dense: DSpine, opt-in) in place of the preset's own drafter; `given`
// tells which flags the user set. Returns true when the drafter was swapped.
bool common_speculative_apply_preset_file_default(common_params & params, const std::function<bool(const std::string &)> & given);

// Apply after each drafter resolution; an explicit mb-MTP choice is kept.
void common_speculative_apply_mtp_sampling_default(common_params & params);

// INKSPEC2: with a DSpark drafter, mb on and no depth flags: adaptive depth 3..5 (n_max 5, n_min_adaptive 3), as the
// MTP mb default; an explicit --spec-draft-n-min-adaptive also turns the adaptive depth on. Idempotent.
void common_speculative_apply_dspark_default(common_params & params);

// [DSPINE4] Enable GGML_SJKVARN_COMPACT_W78=1 for DFlash drafters when unset in env (idempotent).
void common_dflash_w78_default(const common_params & params);
void common_qwen4_dflash2_runtime_defaults(common_params & params);

// Qwen4-35B-A3B (qwen4exp) companion DFlash 2 auto-discovery & fallback helpers.
bool common_speculative_qwen4_dflash2_killed();
std::string common_speculative_find_qwen4_dflash2_companion(const std::string & model_path, int32_t * out_block_size = nullptr);
bool common_speculative_apply_qwen4_dflash2_default(common_params & params, uint32_t n_nextn, size_t min_gpu_mib, size_t n_target_gpus = 0);
bool common_speculative_fallback_qwen4_mtp(common_params & params);

// Shared copy-tail / copy-first / copy-snap resolution used at load time and on DFlash 2 -> MTP fallback.
void common_speculative_resolve_copy(common_params & params, bool log = true);

// Plan Compact Partial MoE Drafter placement & VRAM cache budget from GGUF header metadata (no tensor allocation).
// Works generically for both built-in MoE MTP drafters and external -md MoE drafters on 10-12 GB cards.
bool common_speculative_plan_compact_moe(common_params & params);
