#pragma once

#include "common.h"

#include <string>
#include <utility>
#include <vector>

// fork DEFPATH: per-arch best-config reference (common/arch-defaults.cpp, one JSON row per model family).
//
// A new model or a new release must not inherit slow defaults without anyone seeing it. The table lists, per
// general.architecture, the measured best settings: drafter and its KV, ub ladder ceiling, lean prompt, KV type,
// the engine's default-ON switches and the flags still under gate. At boot:
//   - common_arch_defaults_apply() sets the table's env values the user did not set (LLAMA_LEAN_PROMPT, ...);
//   - common_arch_defaults_report() prints one WARN block: every lever, on/off/overridden, and why;
//   - an arch with no row gets a WARN that every lever is at the engine default.
// The gate script scripts/defpath/defpath_gate.py reads the same JSON from this file (between the ARCHJSON markers)
// and compares the default run with the best config row.
//
// fork DEFSYNC: this table is the ONE source of per-arch default settings. The 0.7.5 Inkling env defaults that sat in
// llama_model_load (src/llama.cpp) are its Inkling row's apply_env now; the switches that are default-ON in code are
// listed in env_on so the report shows them. Frontends that load or fit a model without common_init (llama-bench,
// batched-bench, llama-fit-params) call common_arch_defaults_apply() themselves, so they get the whole row (on a
// 24 GB card with Inkling that includes LLAMA_LEAN_PROMPT=0, as in the server). A program that links libllama alone
// (examples, bindings, tests) gets the engine defaults: every apply_env value unset.
//
// Kill switches: LLAMA_ARCH_DEFAULTS=0 (table applies nothing: no env, no auto drafter, no table ub ceiling),
// LLAMA_ARCH_BYNAME=0 (measurement only: no rows at all, and no other by-name default), LLAMA_ENGAGED_REPORT=0 (no report block). LLAMA_UBDEFAULT=0 is UBDEFAULT's own switch (see llama-context.cpp).

// false with LLAMA_ARCH_DEFAULTS=0 (or LLAMA_DEFAULTS=legacy when LLAMA_ARCH_DEFAULTS is unset)
bool common_arch_defaults_enabled();
bool common_arch_defaults_enabled_from(const char * env_val, bool defaults_legacy);

// fork V1-GENERIC: the architecture whose defaults a file takes. An architecture with its own table row keeps it. Any other one
// takes the row of its twin: the same structure in the header (the row's "structure": GGUF keys and block tensors it must and must
// not have) and, when the library has a builder for it, a builder of the same graph family (llama_arch_graph_family). No twin, or
// LLAMA_ARCH_TWIN=0: the name itself. `builder` is a test hook (nullptr = ask the library).
std::string common_arch_family_of_header(const struct gguf_context * gguf, const std::string & arch, const std::string * builder = nullptr);
// the base set (table "base"): applied with LLAMA_BASE_FAST=1 to every architecture without a row, on sm_80..sm_88 CUDA
bool common_arch_base_enabled(const std::string & arch);
// the base entries of the built-in next-token drafter ("builtin_head"), for a drafter of `type` that is about to be chosen:
// they have to hold before the draft depth is picked and before a memory estimate builds a context. They stay table values.
void common_arch_base_drafter_apply(const common_params & params, common_speculative_type type);
void common_arch_base_drafter_revert(); // no default drafter after all
void common_arch_base_drafter_stop_off(); // the deeper draft does not fit: no confidence stop for this start
// what _apply() set, so a trial that drops the drafter (common_fit_env_snapshot) can put it back
std::vector<std::pair<std::string, std::string>> common_arch_base_drafter_save();
void common_arch_base_drafter_restore(const std::vector<std::pair<std::string, std::string>> & saved);
void common_arch_test_set_ampere(int cards); // test hook: that many Ampere CUDA cards (0 = the real devices)
// true: the variable is set and the table (row or base) set it
bool common_arch_env_by_table(const char * name);
// Every base entry for the model of params.model.path on the given card class: blocked = "" when it is set (user env still wins).
// Entries carry the same conditions rows have (single_slot, single_card, small_skip, kv_sj44, ampere_only, sm86_only, ...) and
// "needs" / "not" structure tags from the header (moe, window, recurrent, latent, sparse_index, d128, d256).
struct common_arch_base_entry {
    std::string env;
    std::string value;
    std::string blocked;
    std::string with; // entry this one comes only with
    bool        builtin_head = false; // only where the model's own next-token layer drafts
};
std::vector<common_arch_base_entry> common_arch_base_decide(const common_params & params, bool all_ampere, bool all_sm86);
// sets what common_arch_base_decide() leaves unblocked and the environment does not hold yet (tests: the GPU class is given)
void common_arch_base_apply(const common_params & params, bool all_ampere, bool all_sm86);
// test hook: replaces llama_draft_list_known() for the entries that need a draft word list (nullptr = the library's)
void common_arch_test_set_draft_list(bool (*known)(const struct gguf_context *, const char *, bool));

// the row's presets below the 16 GB class are taken without --preset (row field "small_card_auto": measured preset data)
bool common_arch_small_card_auto(const std::string & arch);

// every architecture name of the table, for tests
std::vector<std::string> common_arch_table_names();

// the defaults family (common_gguf_info::family) of the GGUF header, i.e. general.architecture or its twin's (cached per path); empty if unreadable
std::string common_arch_of_model(const std::string & path);
// A twin takes switches only: memory and drafter values (ub ceiling, batch, preset caps, drafter, draft tuning) belong to the
// measured shape. Returns `family` for the row's own architecture and for a twin with the row's n_layer (MTP layers aside) and
// n_embd, else `arch` (no row: engine defaults).
std::string common_arch_memory_family(const std::string & arch, const std::string & family, uint32_t n_block, uint32_t n_nextn,
        uint32_t n_embd);
std::string common_arch_memory_of_model(const std::string & path);
// why the draft file the user named (-md) cannot be used: it does not open or is no model file ("" = usable, or no such
// file named, or a --spec-type that uses no draft model: a drafter that a preset, a download or the server itself found is not checked here)
std::string common_draft_file_error(const common_params & params);

// test hook: pretend the GPUs have this much total memory (MiB) for the spec env gate; (size_t) -1 = real devices
void common_arch_test_set_gpu_mib(size_t mib);

// DSpark FRNN device handoff: may the draft read its anchor f_rnn row straight from the device rows (and may a new injection
// of the same single sequence discard them)? Only while the pending rows are ONE sequence's: when a multi-sequence injection
// recorded per-row owners (n_row_seqs > 0) the device lookup (scalar pending sequence, position search) could pick another
// sequence's row, so those rows take the sequence-aware flush (T20-FIXES round 5).
bool common_frnn_dev_direct_ok(bool pending_valid, size_t n_rows, size_t n_row_seqs);

// smallest total memory (MiB) of the GPUs this run uses (params.devices, else all GPU devices); 0 = no GPU
size_t common_arch_min_gpu_total_mib(const common_params & params);

// the 24 GB-class auto ub ceiling for this arch (UBDEFAULT; 4096 for an arch without a row), and whether it only
// applies when -c is given. LLAMA_UB_CEILING still wins (caller).
int32_t common_arch_ub_ceiling_24g(const std::string & arch, bool * needs_ctx);

// the table's -b for a 24 GB-class card (0 = UBDEFAULT rule)
int32_t common_arch_batch_24g(const std::string & arch);
int32_t common_arch_preset_ub_cap(const std::string & arch, const std::string & preset); // UBALL: 0 = no per-model row

// the table's best card preset of this arch for a 24 GB-class card or a smaller one ("" = no row / no preset)
std::string common_arch_best_preset(const std::string & arch, bool card_24g);

// the model shape the arch row was measured on (layers without the MTP layers, embedding size) and the row's name;
// false = no row or no shape in it
bool common_arch_shape(const std::string & arch, int32_t & n_layer, int32_t & n_embd, std::string & name);
// the file at model_path is the arch row's measured model: same arch and <arch>.block_count == the row's shape n_layer
// (only for rows whose arch has no MTP layers in the trunk, e.g. gemma4); false = other file, no row or no shape
bool common_arch_model_matches_shape(const std::string & arch, const std::string & model_path);
// GEMDEF (REL083 row 6): the Gemma 4 31B defaults (one slot, SJ-KVaRN 4/4 KV) apply to this run. Only the measured
// 31B file (row shape), not --embedding, not with --kv-stream-arena-mib; slot count resolved to one: -np 1, a non-server
// tool (one sequence), or server auto slots with no --kv-unified / --slot-ctx / --kv-unified-per-slot and
// LLAMA_GEMMA4_ONE_SLOT not 0/off/false/no.
bool common_gemma4_one_slot_default(const common_params & params);
// the draft model reads the main model's KV cache in place (gemma4-assistant beside gemma4) and the server opens more than
// one slot (-np, --slot-ctx, auto slots) under -sm tensor or with LLAMA_SJMTP=0: an SJ-KVaRN cache refuses this, so the default cache is q8_0 then
bool common_drafter_shares_kv_of_slots(const common_params & params);
// the arch row's single-slot fit target in MiB (fit_target_mib; 0 = none: the fit's own floor rule)
int32_t common_arch_fit_target_mib(const std::string & arch);

// set the env values of the arch row that are not set yet (before the model load); remembers which were the user's
void common_arch_defaults_apply(const common_params & params);
// undo the once-per-process latch of common_arch_defaults_apply() after a caller that applied it early (an in-process
// fit probe) has put the environment back: the next apply decides again from the restored environment
void common_arch_defaults_rearm();
// LLAMA_NANO_DA_ANYCTX=1 (default off): the 163,840 reserved-context bound on the paired MTP draft-ahead trio is lifted (nemochonk)
bool common_arch_nano_da_anyctx();
bool common_arch_defaults_env_is_user(const char * name);
void common_arch_defaults_sync_spec(common_params & params);
size_t common_arch_target_gpu_count(const common_params & params);

// the speculative row of the arch (drafter file beside the model): fields for spec-defaults.cpp
struct common_arch_spec_default {
    std::string type;       // --spec-type, e.g. "draft-dspark"
    std::string model;      // draft GGUF file name beside the target model (the published name)
    std::vector<std::string> model_alt; // older names of the same file, tried after `model`
    int32_t     ngl = -1;   // --spec-draft-ngl
    int32_t     ubatch = 0; // --spec-draft-ubatch (0 = keep)
    std::string type_k;     // explicit draft KV types ("" = engine resolver)
    std::string type_v;
    size_t      min_gpu_mib = 0; // only on cards at least this large (small cards: the drafter costs expert cache)
    // preset rows (applied by arg.cpp for that card preset at one slot, in place of the preset's own drafter):
    std::string preset;     // "" = arch row for any run; else only under this --preset
    std::string kill_env;   // <env>=0 keeps the preset's own drafter
    bool        opt_in = false; // true: the row runs only with <kill_env>=1 (unset = the preset's own drafter)
    std::string sampling;   // --spec-draft-sampling ("" = keep)
    int32_t     n_max = -1; // --spec-draft-n-max (-1 = keep)
    int32_t     n_min = -1; // --spec-draft-n-min (-1 = keep)
    float       p_min = -1.0f; // --spec-draft-p-min (< 0 = keep)
    int32_t     mb_mtp = -1;   // --spec-mb-mtp: 1 on, 0 off, -1 keep
    std::string fit;        // --fit ("" = keep)
    bool        single_slot = false; // arch (non-preset) row: only at one slot (-np 1)
    bool        plain_only = false;  // arch row: only when no card preset is named
    bool        single_slot_tsplit = false; // the same rule under -sm tensor only
    bool        same_shape = false;  // arch row: only when the target is the row's measured model (common_arch_model_matches_shape)
    std::string why;
};
bool common_arch_spec_default_get(const std::string & arch, common_arch_spec_default & out);
// true when the row must not run: kill switch env set to 0, or (opt-in row) not set to 1
bool common_arch_spec_default_killed(const common_arch_spec_default & row);
// true when the row takes one slot (single_slot, or single_slot_tsplit under -sm tensor) and the run has several
bool common_arch_spec_default_needs_one_slot(const common_arch_spec_default & row, const common_params & params);
// the row's drafter file beside the model: `model` first, then each of `model_alt`; "" = none of them is there
std::string common_arch_spec_default_file(const common_arch_spec_default & row, const std::string & model_path);

// one WARN block after the main context is created
void common_arch_defaults_report(const common_params & params, const llama_model * model, const llama_context * ctx);
