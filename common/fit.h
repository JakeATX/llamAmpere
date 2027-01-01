#pragma once

#include "ggml.h"
#include "llama.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// fork: optional host memory, planned after required model/context allocations.
enum common_fit_ram_consumer {
    COMMON_FIT_RAM_EXPERTS,
    COMMON_FIT_RAM_STAGING,
    COMMON_FIT_RAM_PREFETCH,
    COMMON_FIT_RAM_PROMPT,
    COMMON_FIT_RAM_NGRAM,
    COMMON_FIT_RAM_EVAL,
    COMMON_FIT_RAM_COUNT,
};

struct common_fit_ram_request {
    uint64_t bytes = 0; // zero keeps an unused consumer off
    bool explicit_size = false;
};

struct common_fit_ram_result {
    bool floor_met = false;
    uint64_t available = 0;
    uint64_t floor = 5ull << 30;
    uint64_t automatic_budget = 0;
    std::array<uint64_t, COMMON_FIT_RAM_COUNT> bytes = {};
};

common_fit_ram_result common_fit_ram_plan(uint64_t available,
        const std::array<common_fit_ram_request, COMMON_FIT_RAM_COUNT> & requests);

size_t common_fit_vram_floor(bool display_attached); // least that must stay free (300 / 800 MiB), e.g. for compact verification
size_t common_fit_vram_margin_auto(size_t floor);    // what the fit keeps free without --fit-target: that floor, but 500 MiB or more
// The floor for the cards at these PCI addresses: only their own outputs count (drm_root = /sys/class/drm, "" = there is none), then what the
// driver says (display_active: 1 = in use for a screen, 0 = not, -1 = can't tell). Can't tell = the floor for a screen. No addresses: every output counts.
size_t common_fit_vram_floor_detect(const std::string & drm_root, bool display_session,
        const std::vector<std::string> & gpus = {}, const std::function<int(const std::string &)> & display_active = {});
bool common_fit_display_card_on(const char * value); // LLAMA_FIT_DISPLAY_CARD: only a screen on the model's own cards counts
int common_gpu_display_active(const std::string & pci); // the driver's answer (NVML), asked once per card
struct common_params;
std::vector<size_t> common_fit_vram_targets(const common_params & params, size_t floor, uint32_t n_seq_max = 1);
size_t common_fit_preset_target(size_t total, size_t free, size_t margin);
bool   common_fit_screen_line_on(); // LLAMA_FIT_SCREEN_LINE=1 with LLAMA_FIT_DISPLAY_CARD, and the user has set neither LLAMA_KV_TIER_RESERVE_MIB nor LLAMA_KV_TIER_HEADLESS
size_t common_fit_vram_margin_screen(size_t total, size_t free); // LLAMA_FIT_SCREEN_LINE: 1,024 MiB less what others (the screen) use, 500 MiB or more. total and free as the server reads them at its start
bool common_fit_verify_compact_margins(bool verified, const std::vector<size_t> & margins, size_t floor, bool preset_total_margin, size_t verified_free_min);
const char * common_fit_last_error();

uint64_t common_fit_eval_cache_ram_bytes(uint64_t available, bool fit);
uint64_t common_fit_eval_cache_load_bytes(uint64_t available, bool fit, uint64_t n_tokens);

struct common_params_speculative_ngram_cache;
void common_fit_ngram_cache_load_limits(uint64_t available, bool fit, common_params_speculative_ngram_cache & params, uint32_t n_seq = 1);

bool common_fit_eval_cache_save_fits(uint64_t available, bool fit, uint64_t n_tokens, uint64_t spec_bytes);

// Resolve the server prompt cache only after model, contexts and draft have loaded.
// Positive/zero limits and the explicit half-free setting keep their meaning.
int32_t common_fit_prompt_cache_ram_mib(uint64_t total, uint64_t available,
        int32_t requested_mib, bool fit, std::string & why, uint64_t explicit_free = 0);

// Host memory in MiB for kept encoder outputs of pictures (--mmproj-cache-mib auto): half of what the prompt cache leaves above
// the floor, at most COMMON_MMPROJ_CACHE_MAX_MIB, 0 when that is too little for a few pictures or free RAM is unknown (0).
int32_t common_fit_mmproj_cache_mib(uint64_t available, uint64_t prompt_cache_bytes, uint64_t floor_bytes = 5ull << 30);

struct common_moe_cache_params;

const char * common_moe_cache_tensor_override_pattern();
const char * common_moe_cache_all_exps_override_pattern();
bool         common_fit_should_offload_hot_exps(int64_t cold_only_surplus, int64_t all_exps_surplus);

struct common_moe_cache_fit_device_input {
    int physical_device = -1;
    int compute_capability = 0;
    int64_t free_bytes = 0;
    size_t used_bytes = 0;
    size_t margin_bytes = 0;
};

struct common_moe_cache_fit_shape_input {
    enum ggml_type type = GGML_TYPE_COUNT;
    size_t expert_size = 0;
    size_t tensor_bytes = 0;
    size_t scratch_bytes = 0;
    size_t pool_bytes = 0;
    bool cacheable = false;
};

struct common_moe_cache_fit_device {
    int physical_device = -1;
    int compute_capability = 0;
    int64_t free_bytes = 0;
    int64_t used_bytes = 0;
    size_t reserve_bytes = 0;
    size_t cache_bytes = 0;
};

struct common_moe_cache_fit_result {
    bool feasible = false;
    std::string reason;
    std::vector<common_moe_cache_fit_device> devices;
    size_t expert_bytes = 0;
    size_t cache_bytes = 0;
    size_t minimum_device_bytes = 0;
};

common_moe_cache_fit_result common_moe_cache_plan_fit(
        const std::vector<common_moe_cache_fit_device_input> & devices,
        const std::vector<common_moe_cache_fit_shape_input> & shapes,
        size_t reserve_bytes,
        size_t budget_bytes,
        int min_devices,
        size_t minimum_slab_bytes = 0);

// Multi-GPU MoE expert cache fit (issue #123): distribute `total_layers` (hp_ngl + 1) across devices
// proportionally to their positive spare-VRAM weights so every GPU owns a contiguous slice of layers
// and pools its free VRAM into its own per-layer MoE expert cache bank. Returns empty if no device has
// a positive weight or `total_layers == 0`.
std::vector<uint32_t> common_moe_cache_plan_layer_split(
        uint32_t total_layers,
        const std::vector<int64_t> & spare_weights);

// DeepSeek-V4.1 multi-GPU KV-source boundary snap: for 40-layer DeepSeek-V4.1 (L0..19 KV group 0,
// L20..39 KV group 1 + output at slot 40 = 41 total), snap a 2-active-GPU split to [20, 21] so
// GPU0 owns L0..19 and GPU1 owns L20..39 + output with zero cross-GPU compressed KV mirrors.
// Returns true when `layers` was adjusted.
bool common_moe_cache_snap_dsv41_layer_split(
        std::vector<uint32_t> & layers,
        uint32_t n_model_layers);

// [MC09-MTPGPU] last startup warning of the fit about experts that do not fit on the GPU (empty when none); copy, thread-safe
const std::string common_fit_moe_slow_warning();

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
    COMMON_PARAMS_FIT_STATUS_NO_ROOM = 3, // no allocation can fit, even with every layer's weights in system memory
};

// fork: classify measured allocations before treating requested margins as a proven fit.
common_params_fit_status common_fit_vram_margin_status(int64_t free_bytes, size_t used_bytes, size_t margin_bytes);
int64_t common_fit_vram_margin_surplus(int64_t free_bytes, const std::vector<int64_t> & margins);
struct common_fit_vram_layer_result {
    common_params_fit_status status;
    uint32_t step;
};
common_fit_vram_layer_result common_fit_vram_layer_step(uint32_t delta, int64_t low, int64_t high, int64_t target, int64_t free_bytes);

// fork (FIT-STEP-MIN): binary-halving search for the largest aligned context in [lo_ctx, hi_ctx] where fits(ctx) holds.
// Avoids linear-interpolation cliffs that drop straight to n_ctx_min when memory is non-linear in context size.
// Returns lo_ctx if even lo_ctx does not fit. When hi_known_fail is true, skips re-probing hi_ctx itself.
// left(ctx): bytes over (or, negative, short of) the limit at a context already measured, INT64_MIN if unknown. With it the next context is
// read off the straight line between the nearest measured ones (2-4 probes instead of about 12), after guess and the
// step above it when a guess is given; fits() still decides.
uint32_t common_fit_ctx_binary_search(
        uint32_t lo_ctx,
        uint32_t hi_ctx,
        uint32_t align,
        const std::function<bool(uint32_t)> & fits,
        bool hi_known_fail = true,
        const std::function<int64_t(uint32_t)> & left = {},
        uint32_t guess = 0);

// The largest context below n_asked, in steps of step, at which every layer stays on the card. left(n): bytes left over there (0 and up),
// negative: a layer had to leave. n_asked is known to be too large. 0 = no context from n_min on keeps them: the context is not the reason.
// enough(refined): asked before each further measurement, true = take the best context found so far; refined: the search is past its first halving.
uint32_t common_fit_ctx_all_layers(uint32_t n_asked, uint32_t n_min, uint32_t step, const std::function<int64_t(uint32_t)> & left,
        const std::function<bool(bool refined)> & enough = {});

// The line for a start at n_ctx that left layers in system memory; n_ctx_keep: the largest context found that keeps all of them on the card;
// full: n_ctx is the full context of -c 0, not a number the user gave.
std::string common_fit_layers_off_text(uint32_t n_ctx, bool full, int32_t n_gpu_layers, uint32_t n_layer, uint32_t n_ctx_keep);

// Several users, no -c: the total context the fit does not go under to make room for the expert cache.
uint32_t common_fit_users_ctx_floor(size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t n_ctx_min, uint32_t n_slots, bool kv_unified);

// What the fit keeps between its runs beside the environment. A run that only answers a question puts it back.
struct common_fit_kept_state {
    common_fit_kept_state();
    ~common_fit_kept_state();
    common_fit_kept_state(const common_fit_kept_state &) = delete;
    common_fit_kept_state & operator=(const common_fit_kept_state &) = delete;
private:
    std::string slow_warning, slow_last, pct_user, pct_written, keep_user, keep_written, last_error;
    uint32_t    nextn_layers;
    size_t      moe_keep_free; // llama_moe_cache_set_auto_keep_free
};

// While one lives, the fit keeps the models and the memory measurements it makes (LLAMA_FIT_PROBE_CACHE, fit.cpp). End it before the real load.
struct common_fit_probe_scope {
    common_fit_probe_scope();
    ~common_fit_probe_scope();
    common_fit_probe_scope(const common_fit_probe_scope &) = delete;
    common_fit_probe_scope & operator=(const common_fit_probe_scope &) = delete;
};
bool common_fit_probe_on(); // one lives and keeps

// fork: require a proven fit with at least `floor` (never below 300 MiB) left on every device.
bool common_fit_verify_compact_safe(bool complete, const std::vector<int64_t> & headroom, const std::vector<int64_t> & margins, int64_t floor = 300ll * 1024 * 1024);

// a second model that shares the devices of the main model, e.g. a draft model
//   - its context follows the context of the main model, so its memory is measured again whenever that context changes
//   - shares_model tells the fit that the weights are already counted in the main model, as for an MTP context
//   - shares_compute tells the fit that the context borrows the compute buffers of the main context, as an MTP context
//     does on a single device (LLAMA_SHARED_COMPUTE); it then adds its KV cache and only the growth of the shared
//     compute buffer beyond the main context's own need
struct common_fit_extra_model {
    std::vector<std::string> paths_model;
    llama_model_params * mparams;
    llama_context_params * cparams;
    bool shares_model;
    bool shares_compute;
};

// memory of the extra model on one device, in bytes
struct common_fit_extra_memory {
    size_t model;
    size_t context;
    size_t compute;
};

struct llama_device_memory_data;
// LLAMA_FIT_COUNT_GROWTH: the sparse attention index of the context being measured is real memory. It counts as context memory, and
// the free memory read while it was allocated is raised by the same amount, so a new measurement leaves exactly what a kept one leaves,
// whose free memory is read again after the context is gone.
void common_fit_count_held(llama_device_memory_data & d, size_t held);

// fork (FIT-SCRATCH): bytes the fit adds to one GPU's measured use for LLAMA_FIT_COUNT_SCRATCH=<value> (opt-in).
//   unset / empty / "0" / not a number / above 4096 -> 0 (off, the fit is unchanged)
//   "auto"   -> compute_bytes: one more copy of that device's measured compute buffer
//   "<MiB>"  -> that many MiB, fractions allowed, rounded up to a byte (146.68 = the 8dense measurement)
size_t common_fit_scratch_bytes(const char * value, size_t compute_bytes);

// memory the extra model adds to one device at context size n_ctx, from a measurement at n_ctx_measured:
//   - the weights do not depend on the context, the KV cache grows linearly with it (rounded up)
//   - a context that shares compute buffers grows the main context's buffer (compute_main) to the larger of the two
//     graphs (ggml_gallocr donor rule), so it adds max(0, measured compute - compute_main)
common_fit_extra_memory common_fit_extra_memory_at(
        const common_fit_extra_memory & measured,
                             uint32_t   n_ctx_measured,
                             uint32_t   n_ctx,
                               size_t   compute_main,
                                 bool   shares_compute);

enum common_fit_moe_mode {
    COMMON_FIT_MOE_DEFAULT,
    COMMON_FIT_MOE_AUTO,
    COMMON_FIT_MOE_EXPLICIT,
};

static constexpr int64_t COMMON_FIT_CELLS_WORK_BYTES = 256ll << 20; // work memory a long prompt takes after the start (measured 250 MiB, Glimmer 30B)

struct common_fit_moe_placement {
    uint32_t n_cpu_moe = 0; // length of the block prefix, including any dense blocks
    uint32_t n_host = 0;
    uint32_t n_layers = 0;
    size_t free_bytes = 0;
    bool kept_default_ctx = false;
    size_t host_expert_bytes = 0; // routed-expert bytes residing on host RAM under the verified placement
    int64_t kv_over = 0; // one GPU: bytes of a full tiered KV cache that do not fit next to the margin (<= 0: all of it fits, minus the bytes left over)
    bool has_moe_experts = false; // true when the model has routed MoE experts (hp_nex > 0)
    bool draft_in_host = false; // the experts of the model's own draft layers had to go to host RAM as well
    uint32_t room_rows = 0; // room is kept for prompt batches of this many rows (0 = the normal reserve)
    bool full_ctx = false;  // the whole context has room on the GPU beside the expert layers (LLAMA_MOEPLACE_CTX)
    uint64_t draft_host_by_size = 0; // they are there because they are large (common_fit_moe_keep_draft_layers): their bytes
    int64_t kv_grow = 0; // one GPU: bytes a tiered KV cache still grows by after the start
    int64_t left    = 0; // one GPU: bytes free after the start for the cells of that cache (common_fit_cells_lack)

    bool users_resident_majority = false; // several users: most expert layers would be in host memory without a cache
    bool users_all_host          = false; // and they were all put behind the cache instead
    void log() const;
};
struct llama_moe_tensor_info;
// #308: do the model's own draft (NextN) layers stay on the GPU while the experts of other layers move to host RAM? The same switches
// as in the model loader, which does not apply its rule to layers that are named one by one. Experts of more than
// COMMON_FIT_DRAFT_KEEP_MAX_BYTES move like those of any other layer, and the expert cache gets the room.
// LLAMA_MTP_KEEP_GPU=1 (keep_env) keeps them at any size, 0 at none
static constexpr uint64_t COMMON_FIT_DRAFT_KEEP_MAX_BYTES = 512ull << 20;
bool common_fit_moe_keep_draft_layers(bool load_mtp, int compact_draft_moe_mode, uint64_t draft_expert_bytes, const char * keep_env, const char * shared_env);
// the bytes of the routed experts in the layers [n_layer_main, n_layer)
uint64_t common_fit_moe_draft_expert_bytes(const std::vector<llama_moe_tensor_info> & moe_tensors, uint32_t n_layer_main, uint32_t n_layer);
// Off (the default): a fit that needs the draft layers in host RAM as well does not take that placement, it only notes that this one
// would have fitted (common_fit_draft_needs_host, of the last fit on this thread), so that a smaller draft window can be tried first
void common_fit_set_draft_may_leave(bool may_leave);
bool common_fit_draft_needs_host();
// how many of the sorted expert layers move before the draft layers do (all of them when these are not kept)
uint32_t common_fit_moe_main_layers(const std::vector<uint32_t> & expert_layers, uint32_t n_layer_main, bool keep_draft);

// The ubatch ceiling for a model whose sliding-window cache spills layers at ub_max (layers_max on the GPU). layers_at(ub)
// is the GPU layer count of a fit at ub (negative = failed). Returns ub_max when 512 rows gain no layer.
uint32_t common_fit_swa_ubatch(uint32_t ub_max, int64_t layers_max, const std::function<int64_t(uint32_t)> & layers_at);

// Several slots with a sliding-window cache: each slot holds window + ubatch cells in the window layers, so a high ubatch
// ceiling costs context in every slot. True = keep the high ceiling: it costs less than a quarter of the context per slot
// that the low one gives, and n_slots + 1 slots cannot get more per slot than these get. Contexts are per slot; ctx_full is
// the model's own limit. shared = one cache for all slots: the ubatch rows are held once, only the quarter counts.
bool common_fit_swa_keep_ubatch(uint32_t n_slots, uint32_t ctx_high, uint32_t ctx_low, uint32_t ctx_full, bool shared);

// Which partial placements the fit measures. Experts without a fast CPU kernel are served by the expert cache instead of
// a resident prefix (NONE with an explicit -c). Before a defaulted context would be cut, try every expert layer in host
// RAM with the context kept (ALL_HOST).
enum common_fit_moe_probe {
    COMMON_FIT_MOE_PROBE_NONE,
    COMMON_FIT_MOE_PROBE_PREFIX,
    COMMON_FIT_MOE_PROBE_ALL_HOST,
};
common_fit_moe_probe common_fit_moe_partial_probe_mode(bool explicit_auto, bool slow_cpu_experts, bool cache_available, bool ctx_auto);
// Partial expert placement moves whole expert layers to host RAM with the context kept. With some expert layer left on
// the card the expert cache stays off; with none left (one physical expert block, e.g. a looped model) the same
// placement runs with the expert cache on, so the free card memory holds experts. --n-cpu-moe auto: cache off.
enum common_fit_moe_partial_choice {
    COMMON_FIT_MOE_PARTIAL_CACHE_OFF, // resident expert layers, no expert cache
    COMMON_FIT_MOE_PARTIAL_CACHE_ON,  // every expert in host RAM, context kept, expert cache from what is left
};
// Prompts copy every expert that stays in host RAM to the card once per prompt batch, so larger batches read much faster, but their
// compute buffer then takes the room of expert layers. LLAMA_MOEPLACE_UB=<rows> (default 4096, 0 = off): keep room for batches
// of up to that many rows, then place the expert layers. The sizes to try in order, 0 = the normal 512-row reserve, always last;
// only that one when LLAMA_UB_FIT_ROWS sets the reserve. legacy = LLAMA_DEFAULTS=legacy: off when room_env is not set, also below.
std::vector<uint32_t> common_fit_moe_room_rows(const char * room_env, const char * fit_rows_env, uint32_t n_ubatch, bool legacy = false);
// A tiered KV cache takes its memory as the context fills, so the fit sees only its first part. Expert layers placed in the rest push
// the oldest cells to host memory later, and every reply after that is slow. So first look for a
// placement that leaves room for all of it. LLAMA_MOEPLACE_CTX=0 turns this off.
struct common_fit_moe_try {
    uint32_t room_rows = 0;     // as common_fit_moe_room_rows
    bool     full_ctx  = false; // leave room for the whole context
};
// The rules to try in order; {0, false}, the plain placement, is always the last one.
std::vector<common_fit_moe_try> common_fit_moe_tries(const std::vector<uint32_t> & room_rows, const char * ctx_env, bool legacy = false);
// The free memory a placement must leave: the margin, and with full_ctx also what the KV cache still grows by, above the line
// where it starts to move cells away (spill_line). kv_growth 0 (the whole cache is counted already) = the margin alone.
size_t common_fit_moe_need(size_t margin, size_t kv_growth, size_t spill_line, bool full_ctx);
// The fewest expert layers (first..last) in host RAM that pass, under the first rule that has an acceptable answer. The plain
// rule needs no acceptance. A probe that cannot be measured (STOP) leaves its rule without an answer. prefix 0 = none.
enum common_fit_moe_probe_result { COMMON_FIT_MOE_NO_ROOM, COMMON_FIT_MOE_FITS, COMMON_FIT_MOE_STOP };
struct common_fit_moe_pick {
    size_t             prefix = 0;
    common_fit_moe_try rule;
};
common_fit_moe_pick common_fit_moe_pick_prefix(const std::vector<common_fit_moe_try> & tries, size_t first, size_t last,
        const std::function<void(const common_fit_moe_try &)> & begin,
        const std::function<common_fit_moe_probe_result(const common_fit_moe_try &, size_t)> & probe,
        const std::function<bool(const common_fit_moe_try &, size_t)> & accept);
common_fit_moe_partial_choice common_fit_moe_partial_cache(uint32_t n_host, uint32_t n_layers, bool explicit_auto);

// several users, experts in host memory: the smallest expert cache for which the resident expert layers are given away (and the
// context lowered). It is the fit's own aim for that cache; a smaller one (777 MiB beside 2M tokens) does not make up for them.
// Less only where all experts in host memory are smaller than this
constexpr size_t COMMON_FIT_USERS_CACHE_MIN = size_t(1) << 30;

// what one fit of a start gives (common_fit_users_decide)
struct common_fit_users_meas {
    uint32_t n_ctx             = 0;     // in all
    uint32_t n_users           = 1;
    int32_t  ngl               = 0;     // layers on the card
    bool     cpu_unsupported   = false; // layers on the CPU hold weights it cannot run
    bool     experts_in_host   = false; // one card
    bool     cache_path        = false; // the automatic expert cache will be sized for this placement
    bool     cache_allowed     = false; // the user did not switch that cache off or size it
    bool     resident_majority = false; // common_fit_users_cache_over_resident: most expert layers in host memory, no cache
    bool     all_behind        = false; // that placement replaced: all experts in host memory behind the cache
    bool     kv_on_card        = true;
    bool     floor_holds       = false; // common_fit_ctx_floor gives this file the small-card floor
    size_t   gpu_total_mib     = 0;
    uint32_t n_ubatch          = 512;
    uint32_t floor             = 0;     // common_fit_users_ctx_floor
    int64_t  left              = 0;     // free memory less weights on the card, KV, context and compute buffer
    size_t   margin            = 0;
    size_t   compute           = 0;
    size_t   drafter           = 0;
    size_t   host_experts      = 0;
    uint32_t n_ctx_train       = 0;
};
struct common_fit_users_opt {
    bool     ctx_auto    = true;  // no -c (or a preset's ceiling)
    bool     reducible   = true;  // no preset ceiling, --fit-ctx not UINT32_MAX
    bool     cache_first = false; // LLAMA_FIT_USERS_CACHE_FIRST=1
    uint32_t n_ctx_min   = 4096;
    bool     cache_ctx   = false; // card below 23,552 MiB: the context gives way (one user), or the resident layers (several), for the expert cache
};
// the expert cache that results from a placement with all experts behind it
size_t common_fit_users_cache_bytes(const common_fit_users_meas & m);
// runs fit(ctx_try (0 = as asked), rule = put all experts behind the cache) until the start is decided; the last call is the
// one that stands. Throws to refuse, only if no fit stayed within the card. refusal_note: the advice while a retry runs
common_fit_users_meas common_fit_users_decide(const common_fit_users_opt & opt,
        const std::function<common_fit_users_meas(uint32_t ctx_try, bool rule)> & fit, std::string & refusal_note);
// the message with which a start is not loaded after its fits, or nullptr. Never for one user
const char * common_fit_load_refusal(bool fit_ok, uint32_t n_users, const std::vector<std::string> & errors);

// several users without -c: what the total context follows (LLAMA_FIT_USERS_CTX=0 = off)
enum common_fit_users_ctx_kind {
    COMMON_FIT_USERS_CTX_AS_BEFORE, // one user, -c given, --fit off, one context shared by the slots, switched off
    COMMON_FIT_USERS_CTX_CARD,      // every round reads every cell: what the card holds with its whole cache
    COMMON_FIT_USERS_CTX_SPARSE,    // sparse attention: COMMON_FIT_USERS_CTX_SPARSE_SLOT a user, the tiered cache takes the rest
};
constexpr uint32_t COMMON_FIT_USERS_CTX_SPARSE_SLOT = 262144;

struct common_fit_users_ctx_opt {
    uint32_t n_users     = 1;
    bool     ctx_given   = false; // -c, -c 0 or a preset's context
    bool     fit_on      = true;
    bool     kv_unified  = false;
    bool     enabled     = true;  // the switch
    bool     lsa_on      = false; // common_fit_lsa_on
    bool     sparse_arch = false; // common_fit_sparse_arch
    bool     tier_chosen = false; // --kv-tier or LLAMA_KV_TIER
    bool     tier_off    = false; // common_fit_kv_tier_off
};
common_fit_users_ctx_kind common_fit_users_ctx_rule(const common_fit_users_ctx_opt & opt);

// --kv-tier off, or LLAMA_KV_TIER says off and no --kv-tier was given (mode: common_params::kv_tier_mode)
bool common_fit_kv_tier_off(int32_t mode, const std::string & env);
// the least total context: COMMON_FIT_USERS_CTX_CARD does not hold 262,144 tokens on a card of 15,616 MiB or more (--fit-ctx, else 32,768 in
// all), the smaller cards keep common_fit_users_ctx_floor. COMMON_FIT_USERS_CTX_SPARSE: only --fit-ctx, 0 without it
uint32_t common_fit_users_ctx_least(common_fit_users_ctx_kind kind, size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t n_ctx_min, uint32_t n_users);
// the total that COMMON_FIT_USERS_CTX_SPARSE asks for first
uint32_t common_fit_users_ctx_sparse_want(uint32_t n_users, uint32_t n_ctx_train, uint32_t floor);
// LSA selects cells: a mode that needs no map, or one that does and has a readable map
bool common_fit_lsa_on(const std::string & mode, bool map_readable);
// the model has sparse attention of its own: an indexer, or layers with a 4-cell clock pool
bool common_fit_sparse_arch(uint32_t indexer_top_k, uint32_t indexer_n_head, bool has_qsa_clock_pool);

// Runs after the start's fit, which gave `now` tokens in all. fit(n_ctx (0 = as the fit decides), whole_cache) fits again with
// the drafter and ubatch of that start and returns the context, or 0 if the placement does not allow it (layers, and without
// sparse attention experts too, would leave the card).
// experts_stay (a default drafter is on): with sparse attention a refused 262,144 a user is followed by 131,072 a user.
// true: the last call of fit stands. false: the first fit stands, and the caller restores it after any call
bool common_fit_users_ctx_pick(common_fit_users_ctx_kind kind, uint32_t n_users, uint32_t n_ctx_train, uint32_t floor, uint32_t now,
        const std::function<uint32_t(uint32_t n_ctx, bool whole_cache)> & fit, bool experts_stay = false);

// no context given: true if a partial placement with more than half of the expert layers in host memory (which runs without
// the expert cache) may give way to all of them in host memory behind the cache
bool common_fit_users_cache_over_resident(bool ctx_left_to_fit, bool explicit_auto, uint32_t n_host, uint32_t n_layers);
// fits mparams and cparams to free device memory (assumes system memory is unlimited)
//   - returns true if the parameters could be successfully modified to fit device memory
//   - this function is NOT thread safe because it modifies the global llama logger state
//   - only parameters that have the same value as in llama_default_model_params are modified
//     with the exception of the context size which may be reduced when unset or bounded by n_ctx_preset_max
common_params_fit_status common_fit_params(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams,
                              float * tensor_split,          // writable buffer for tensor split, needs at least llama_max_devices elements
   llama_model_tensor_buft_override * tensor_buft_overrides, // writable buffer for overrides, needs at least llama_max_tensor_buft_overrides elements
           common_moe_cache_params * moe_cache,
                       const size_t * margins,               // margins of memory to leave per device in bytes
                           uint32_t   n_ctx_min,             // minimum context size to set when trying to reduce memory use
      const common_fit_extra_model * extra,                  // model to fit alongside the main one, nullptr if there is none
                     ggml_log_level   log_level,             // minimum log level to print during fitting, lower levels go to debug log
                               bool * margins_verified = nullptr,
                           uint32_t   n_ctx_preset_max = 0,
                               bool   preset_total_margin = false,
                             size_t * verified_free_min = nullptr,
                             size_t * extra_device_bytes = nullptr, // out: the extra model's GPU weights + KV + compute at
                                                                     // the fitted context (0 if not measured or shared)
                               bool   allow_kv_share_stepdown = true, // fork (ELASTICMEM): step elastic MU KV boot share down before ctx
                  common_fit_moe_mode   moe_mode = COMMON_FIT_MOE_DEFAULT,
             common_fit_moe_placement * moe_placement = nullptr,   // out: selected prefix, logged by the caller after any retries
                               bool   kv_gpu_tokens_explicit = false,
                               bool   op_offload_explicit = false,
                             size_t * verified_full_kv_past_margin = nullptr,
    std::vector<std::pair<std::string, size_t>> * extra_device_bytes_by_name = nullptr);

// Update LLAMA_ELASTIC_KV_KEEP_MIB from fitter-adjacent code (e.g. mmproj subtraction or probe/fallback restore)
// so a later common_fit_params() call does not mistake it for an explicit user override.
void common_fit_set_elastic_keep_mib(const std::string & value);

// print estimated memory to stdout
void common_fit_print(
     const std::vector<std::string> & paths_model,
                 llama_model_params * mparams,
               llama_context_params * cparams);

void common_memory_breakdown_print(const llama_context * ctx);

// one row of the memory breakdown: a device, the host or another buffer type
struct common_memory_breakdown_row {
    enum kind_t { DEVICE, HOST, BUFFER_TYPE };

    kind_t      kind = DEVICE;
    std::string name;        // device or buffer type name, "Host" for the host row
    std::string description; // device description, empty otherwise
    int64_t     total = 0;   // device memory in bytes, 0 unless kind == DEVICE
    int64_t     free  = 0;   // free device memory in bytes, 0 unless kind == DEVICE
    size_t      model   = 0; // bytes held by this context, by kind of buffer
    size_t      context = 0;
    size_t      compute = 0;
};

// memory a model needs at the min and max context --fit may pick
struct common_memory_reports {
    uint32_t n_ctx_train = 0;
    uint32_t n_ctx_max   = 0; // the largest context that fits the free device memory right now
    uint32_t n_ctx_min   = 0; // --fit-ctx (the smallest context --fit may pick), with the placement set in params
    std::vector<common_memory_breakdown_row> info_max; // breakdown at n_ctx_max
    std::vector<common_memory_breakdown_row> info_min; // breakdown at n_ctx_min
};

// rows of common_memory_breakdown_print: model devices first, then host
std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const llama_context * ctx);

// load model + context with no_alloc and return the memory breakdown, params are used as-is
// n_ctx_train and n_ctx are optional outputs; throws on failure
std::vector<common_memory_breakdown_row> common_fit_measure(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
                           uint32_t * n_ctx_train,
                           uint32_t * n_ctx,
                     ggml_log_level   log_level);

struct common_params;

// measure min and max without allocating, params may be modified as with --fit; throws on failure
common_memory_reports common_measure_memory(common_params & params);

struct common_device_memory_data {
    int64_t total;
    int64_t free;
    size_t  model;
    size_t  context;
    size_t  compute;
};

using common_device_memory_data_vec = std::vector<common_device_memory_data>;

// Load a model + context with no_alloc and return the per-device memory breakdown.
common_device_memory_data_vec common_get_device_memory_data(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level);

// Load a parent model + context with no_alloc, then return the per-device memory breakdown of a child model + context.
common_device_memory_data_vec common_get_device_memory_data_with_parent(
     const std::vector<std::string> & paths_model,
           const llama_model_params * mparams,
         const llama_context_params * cparams,
     const std::vector<std::string> & paths_parent,
           const llama_model_params * mparams_parent,
         const llama_context_params * cparams_parent,
    std::vector<ggml_backend_dev_t> & devs,
                           uint32_t & hp_ngl,
                           uint32_t & hp_ngl_skip,
                           uint32_t & hp_n_ctx_train,
                           uint32_t & hp_n_expert,
                     ggml_log_level   log_level,
                std::vector<size_t> * kv_tier_unmapped_out = nullptr);
