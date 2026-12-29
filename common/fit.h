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

size_t common_fit_vram_floor(bool display_attached);
size_t common_fit_vram_floor_detect(const std::string & drm_root, bool display_session);
struct common_params;
std::vector<size_t> common_fit_vram_targets(const common_params & params, size_t floor, uint32_t n_seq_max = 1);
size_t common_fit_preset_target(size_t total, size_t free, size_t margin);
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
uint32_t common_fit_ctx_binary_search(
        uint32_t lo_ctx,
        uint32_t hi_ctx,
        uint32_t align,
        const std::function<bool(uint32_t)> & fits,
        bool hi_known_fail = true);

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

struct common_fit_moe_placement {
    uint32_t n_cpu_moe = 0; // length of the block prefix, including any dense blocks
    uint32_t n_host = 0;
    uint32_t n_layers = 0;
    size_t free_bytes = 0;
    bool kept_default_ctx = false;
    size_t host_expert_bytes = 0; // routed-expert bytes residing on host RAM under the verified placement
    bool has_moe_experts = false; // true when the model has routed MoE experts (hp_nex > 0)
    bool draft_in_host = false; // the experts of the model's own draft layers had to go to host RAM as well

    void log() const;
};

// The ubatch ceiling for a model whose sliding-window cache spills layers at ub_max (layers_max on the GPU). layers_at(ub)
// is the GPU layer count of a fit at ub (negative = failed). Returns ub_max when 512 rows gain no layer.
uint32_t common_fit_swa_ubatch(uint32_t ub_max, int64_t layers_max, const std::function<int64_t(uint32_t)> & layers_at);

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
common_fit_moe_partial_choice common_fit_moe_partial_cache(uint32_t n_host, uint32_t n_layers, bool explicit_auto);
// Pure policy helpers for keeping built-in MTP (nextn) expert blocks GPU-resident during partial-MoE placement.
// Per-layer blk.<N>.ffn_*_exps.* CPU overrides bypass llama_ot_skipped_for_kept_mtp(), so fit must exclude nextn
// blocks unless MTP is unloaded, compact-draft-on-host is active, LLAMA_MTP_KEEP_GPU=0, or GGML_MOE_CACHE_MTP_SHARED=1.
struct llama_moe_tensor_info;

static constexpr uint64_t COMMON_FIT_MTP_GPU_MAX_EXPERT_BYTES = 512ull << 20; // #308: keep compact MTP (e.g. Qwen4 246 MiB) on GPU; allow huge draft layers (e.g. Nano 1.4 GiB) to spill unless LLAMA_MTP_KEEP_GPU=1

bool common_fit_moe_keep_mtp_gpu_policy(bool load_mtp, int compact_draft_moe_mode, const char * keep_env, const char * shared_env);
bool common_fit_moe_keep_mtp_gpu_for_size(bool load_mtp, int compact_draft_moe_mode, uint64_t draft_expert_bytes, const char * keep_env, const char * shared_env);
bool common_fit_moe_keep_mtp_gpu(bool load_mtp, int compact_draft_moe_mode);
uint64_t common_fit_moe_draft_expert_bytes(const std::vector<llama_moe_tensor_info> & moe_tensors, uint32_t n_trunk_layers, uint32_t hp_ngl);
std::vector<uint32_t> common_fit_moe_eligible_expert_layers(
        const std::vector<llama_moe_tensor_info> & moe_tensors,
        uint32_t hp_ngl,
        uint32_t n_trunk_layers,
        bool keep_mtp_gpu);
std::vector<uint32_t> common_fit_moe_evictable_layers(
        const std::vector<int64_t> & layer_bytes,
        uint32_t n_trunk_layers,
        bool keep_mtp_gpu);
// Off (the default): a fit that needs the draft layers in host RAM as well does not take that placement, it only notes that this one
// would have fitted (common_fit_draft_needs_host, of the last fit on this thread), so that a smaller draft window can be tried first.
void common_fit_set_draft_may_leave(bool may_leave);
bool common_fit_draft_needs_host();
// How many of the sorted expert layers move before the draft layers do (all of them when these are not kept).
uint32_t common_fit_moe_main_layers(const std::vector<uint32_t> & expert_layers, uint32_t n_trunk_layers, bool keep_mtp_gpu);
// Soft-mode eviction order placing trunk layers first (by ascending bytes) and draft layers last (when draft_may_leave is true),
// excluding the output sentinel (>= hp_ngl). When draft_may_leave is false, draft layers are excluded entirely.
std::vector<uint32_t> common_fit_moe_evictable_layers_draft_last(
        const std::vector<int64_t> & layer_bytes,
        uint32_t n_trunk_layers,
        uint32_t hp_ngl,
        bool keep_mtp_gpu,
        bool draft_may_leave);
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
