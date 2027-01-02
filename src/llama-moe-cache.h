#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct llama_layer;
struct llama_model;
struct llama_ubatch;
struct llama_moe_verify_armed;
struct llama_moe_verify_tx_tracker;
struct llama_moe_og_stats;

// Read-only VRAM residency snapshot for a single (up, down) expert bucket (zero eviction, zero LRU mutation).
struct llama_moe_cache_vram_view {
    ggml_tensor * bank_up   = nullptr;
    ggml_tensor * bank_down = nullptr;
    int32_t       n_slots   = 0;
    int32_t       n_expert  = 0;
    std::vector<int32_t> slot_of_expert; // [n_expert]: [0, n_slots) if VRAM-resident, else -1
};

// Layer selection scope for llama_moe_cache (isolates trunk MoE layers from built-in MTP drafter MoE layers).
enum llama_moe_cache_layer_scope {
    LLAMA_MOE_CACHE_SCOPE_ALL        = 0, // cache all host-expert layers (standalone model or external -md drafter)
    LLAMA_MOE_CACHE_SCOPE_TRUNK_ONLY = 1, // target context on a model with built-in MTP: only il < n_layer()
    LLAMA_MOE_CACHE_SCOPE_MTP_ONLY   = 2, // built-in MTP draft context: only il >= n_layer()
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // ploan: a prompt streamer will lend this cache (fork PLOAN: with LLAMA_INK_PLOAN=1 the banks go in a VMM buffer)
    // dev_budgets: optional per-device byte budgets (overrides total `size` splitting when non-empty; LLAMA_MOE_CACHE_DEV_MIB / _SLOTS still win)
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool ploan = false, int32_t moe_prefetch = 0,
                    const std::vector<std::pair<ggml_backend_dev_t, size_t>> & dev_budgets = {}, bool kv_lend_banks = false,
                    llama_moe_cache_layer_scope scope = LLAMA_MOE_CACHE_SCOPE_ALL, bool compact_drafter = false);
    ~llama_moe_cache();
#ifdef LLAMA_MOE_CACHE_TEST
    static LLAMA_API bool test_rejected_resize();
#endif

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // resolve the internal cache layer index for expert weight tensor w at logical model layer model_il:
    // returns -1 if w is uncached (never aliasing onto another bucket's layer), preserves model_il on
    // looped-layer revisits (never collapsing to canon[model_il]), and offsets by +n_model_layers for
    // host-cached cold buckets on B2 static 2-bucket split models.
    int32_t layer_for_experts(const ggml_tensor * w, int32_t model_il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const;
    int64_t       get_max_batch() const;
    bool          pp_direct_enabled() const;
    bool          pp_direct_eligible() const;
    bool          pp_fill_pending() const;
    size_t        pp_fill_pending_count() const;
    // True iff every cached MoE layer is 100% resident and PP-DIRECT bounds hold for n_tokens (> max_batch)
    // with zero pending cold PP-FILL reservations (safe for prefill-only pipeline overlap).
    bool          pp_direct_all_ready(int64_t n_tokens, int64_t n_expert_used) const;
    // Diagnostic helper: returns empty string when pp_direct_all_ready() would succeed, else the first blocker reason.
    std::string   pp_direct_not_ready_reason(int64_t n_tokens, int64_t n_expert_used) const;
    // On 100%-capacity eligible caches (PP-DIRECT + PP-FILL), directly uploads any missing experts from host
    // memory into empty slots (fill-only, zero eviction, ONEGRAPH-safe) so all layers reach 100% residency.
    bool          pp_direct_backfill_missing(int64_t n_tokens, int64_t n_expert_used);
    // Signature of per-layer [PP-DIRECT] readiness for large batches (> max_batch); returns 0 when n_tokens <= max_batch
    // or no layer is eligible/complete so decode graph reuse is unaffected and cold->warm->evict transitions always rebuild.
    uint64_t      pp_direct_sig(int64_t n_tokens, int64_t n_expert_used) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;
    // true if the cached view of w (get_experts) may be held channel-major for the exact-zero sparse ReLU^2 down
    bool          bank_is_sparse_down(const ggml_tensor * w) const;
    // true if host tensor w belongs to this cache regardless of suspend state
    bool owns(const ggml_tensor * w) const;

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);
    // for large batches on multi-GPU layer split: after uploading [first, last] of w into dst on backend's stream,
    // opportunistically copy them D2D into empty MoE cache slots (fill-only, never evicts). Commits an expert into
    // slot_map only once all projections of that layer have been copied into its reserved slot.
    void    fill_experts_from_dst(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t first, int64_t last);
    // fork (GS12 cached-gap row): the count copy_experts would return, read only (no copy, no stats)
    int64_t peek_experts(ggml_backend_t backend, const ggml_tensor * w, int64_t e, int64_t last);
    // Read-only snapshot of VRAM-resident expert slots for (w_up, w_down) (zero eviction, zero LRU mutation).
    bool    snapshot_vram_experts(const ggml_tensor * w_up, const ggml_tensor * w_down, llama_moe_cache_vram_view & out) const;

    size_t allocated_bytes() const;
    size_t total_slots() const;
    size_t total_host_experts() const;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // fork (INKSTREAM): free the device banks for a prompt that streams its experts (returns the bytes freed); the slot
    // maps and the LRU stay, and no graph may use the cache until resume(). resume() allocates the banks again and
    // uploads the experts the slots held (same experts in the same slots). false: no VRAM, still suspended.
    size_t suspend();
    // fork (REFILLPIPE): one bank upload of resume(); an uploader that returns true has copied the whole list
    struct copy_op {
        ggml_tensor * dst;
        size_t        offs;
        const void  * src;
        size_t        len;
    };
    using uploader = std::function<bool(const std::vector<copy_op> &)>;
    bool   resume(const uploader & up = nullptr);
    bool   suspended() const;
    // debug: compare every filled bank slot with its expert in host memory; returns the number that differ
    size_t debug_check_slots(size_t * n_checked);
    bool   elastic_capable() const; // true if elastic VMM banks are active or configured for resume()
    // fork (PLOAN, LLAMA_INK_PLOAN=1): like suspend(), but the first slots of each bank (about keep_bytes in all) stay
    // mapped with their experts (VMM banks, one device; else a full suspend). Returns the bytes freed. resume() then
    // maps the rest again and uploads only the slots that were dropped; suspend() frees the kept slots too.
    size_t suspend_keep(size_t keep_bytes);
    bool   partial() const;
    // while partial: the slot map of host experts w (expert e is kept iff slots[e] < *n_keep) and its bank; else nullptr
    const int32_t * kept_slots(const ggml_tensor * w, ggml_tensor ** bank, int32_t * n_keep) const;
    size_t kept_bytes() const; // mapped bank bytes while partial, else 0
    // with LLAMA_INK_PLOAN=1: the slots the last resume() uploaded, of the filled slots, their bytes, and the time it
    // spent mapping the lent pages again (partial) or allocating the banks (full)
    void   last_resume(int32_t * n_up, int32_t * n_filled, size_t * bytes, double * map_ms) const;
    // fork (CACHELOAN): while suspended, rebuild the banks for `size` bytes (keeps the hottest experts; resume()
    // uploads them). false: not possible here (several devices, CPU share, trace), nothing changed. size(): bank bytes.
    bool   resize(size_t size);
    size_t size() const;

    // fork (ING-S1, LLAMA_MOE_KVTAIL=1, off by default; llama-moe-kvtail.h): expert slots on the unwritten KV tail.
    // kvtail_arm(): after a grown refill (banks resumed), the slots above what a cache of floor_bytes would have become
    // tail slots; false with the flag unset or where it cannot work (several devices, plain banks, LLAMA_INK_PLOAN,
    // ONEGRAPH, trace). kvtail_drop(): retire tail slots and unmap their pages until `bytes` are free (the device is
    // synchronized first; the experts read as misses afterwards); returns the bytes freed, 0 when not armed or
    // suspended. kvtail_grow(): map retired slots again within `bytes`, empty; returns the bytes mapped.
    // The banks, views and graphs stay. resize() ends it. size() counts the live slots only.
    bool   kvtail_arm(size_t floor_bytes);
    // fork (ING-S1c item 1, LLAMA_MOE_KVTAIL_HEADROOM=1): on a suspended cache just resized past what fits, keep live only
    // the slots of live_bytes (the rest retired, mapped later by kvtail_grow); false: not here, nothing changed
    bool   kvtail_prearm(size_t floor_bytes, size_t live_bytes);
    size_t kvtail_drop(size_t bytes, bool * needs_graph_reset = nullptr);
    size_t kvtail_grow(size_t bytes);
    // a suspended cache whose tail the KV grew into: when the live slots no longer fit `free`, retire tail slots so that
    // the resume maps at most `free - margin` bytes (as far as the floor allows); returns the bytes the resume maps less
    // (0: they fit, nothing to retire, or not armed / suspended / partial)
    size_t kvtail_fit_suspended(size_t free, size_t margin);
    size_t kvtail_live_bytes() const; // bytes the live slots (+ pads) take when mapped, whether mapped now or not (0: not armed)
    size_t kvtail_droppable() const; // bytes kvtail_drop() can still free
    size_t kvtail_retired() const;   // bytes kvtail_grow() could map
    bool    kvtail_armed() const;
    bool    kvtail_supported() const;
    int32_t kvtail_live_slots() const;
    int32_t kvtail_total_slots() const;
    int32_t kvtail_floor_slots() const;
    size_t  kvtail_mapped_bytes() const;

    // fork (SURGE-PROMPT): whether the scheduler offloads large ops on host weights (cparams.op_offload). Only read by the
    // few-row CPU tier (LLAMA_MOE_CACHE_FEWROW_CPU): with it off, the CPU part of a prompt chunk stays on the CPU.
    void   set_op_offload(bool on);

    // fork (INKCACHEUX): see llama-moe-cache-policy.h. window_end(): a decode step was submitted (GS8,
    // LLAMA_MOE_CACHE_BOUNDARY=1; boundary() says whether it is on). request_end(): a request finished
    // (LLAMA_MOE_CACHE_REQ_STATS line, LLAMA_MOE_CACHE_HEAT periodic save). Both are no-ops with the flags unset.
    void   window_end();
    bool   boundary() const;
    bool   verify(int32_t root, int32_t width, int32_t kept);
    void   verify_batch(const std::vector<int32_t> & indices);
    void   request_end();
    // fork (ONEGRAPH, LLAMA_MOE_ONEGRAPH=1, llama-moe-onegraph.h): the GPU-side lookup of layer il for a decode ubatch
    // (<= 8 rows), nullptr when it is off or does not apply; og_prepare() runs before every graph of the context.
    ggml_tensor * og_slots(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used,
            ggml_tensor * skip_weights = nullptr, ggml_tensor * x_latent = nullptr) const;
    bool          og_cpu_split_layer_ok(int32_t il) const;
    ggml_tensor * og_cpu_join(ggml_context * ctx, ggml_tensor * experts, int32_t il, int64_t n_expert_used) const;
    bool          og_skip_enabled() const; // fork (ONEGRAPH skip, LLAMA_MOE_OG_SKIP=1 + LLAMA_MOE_SSD_SKIP_BUDGET): the device drops low-weight cold routes
    bool          og_joint_skip_ok(int32_t il_leader, int32_t il_partner) const;
    bool          og_skip_set_joint_leader(ggml_tensor * leader_og, ggml_tensor * partner_ids, int32_t il_leader, int32_t il_partner) const;
    bool          og_skip_set_joint_follower(ggml_tensor * follower_og, ggml_tensor * leader_og, int32_t follower_offset = 0) const;
    ggml_tensor * og_prefetch(ggml_context * ctx, ggml_tensor * pred_ids, int32_t tgt_il) const;
    bool          og_prefetch_active() const;
    bool          og_idle_prefetch_active() const;
    int32_t       og_id_limit() const;
    bool          og_nano_enabled() const;
    bool          og_early_demand() const;
    // PFPRIOR: true if prefetches of cache layers a and b would use the same tail slots of one bank group
    bool          og_prefetch_shares_tail(int32_t il_a, int32_t il_b) const;
    bool          needs_bucket_order(int32_t il) const;
    int32_t       og_prefetch_k() const;
    // fork (NANO-EXACT-PF, LLAMA_NANO_EXACT_PF=1): exact router-first overlapped miss copy (N=1, unified demand+prefetch)
    bool          og_exact_active(int32_t il) const;
    bool          og_exact_supports_layer(int32_t il, const ggml_tensor * up, const ggml_tensor * down, int64_t n_expert_used) const;
    ggml_tensor * og_exact_begin(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used, bool proj_pipe = false) const;
    ggml_tensor * og_exact_wait(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used, ggml_tensor * ids_keep = nullptr) const;
    ggml_tensor * og_exact_wait_up(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used, ggml_tensor * ids_keep = nullptr) const;
    ggml_tensor * og_exact_wait_down(ggml_context * ctx, ggml_tensor * up_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used) const;
    bool          og_exact_verify_enabled() const;
    bool          og_exact_verify_active(int32_t il) const;
    bool          og_exact_verify_preflight(int32_t n_tokens, int32_t n_skip_prefix, int32_t n_guaranteed,
            int32_t n_used_max, bool is_replay, int32_t & out_reject_reason) const;
    int32_t       og_exact_vstage_slots() const;
    int32_t       og_exact_min_live_slots() const;
    ggml_tensor * og_exact_verify(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used,
            int32_t n_guaranteed = 1, int32_t n_skip_prefix = 0, bool is_replay = false) const;
    void          og_exact_verify_submit(int32_t seq_id, uint64_t token, int32_t n_guaranteed, int32_t n_total,
            int32_t n_skip_prefix = 0, bool is_replay = false);
    bool          og_exact_verify_collect(int32_t seq_id, llama_moe_verify_armed & arm);
    void          og_exact_verify_detach(int32_t seq_id, uint64_t token);
    llama_moe_verify_tx_tracker & verify_tracker();
    void          og_exact_verify_cancel_all();
    bool          og_stats(int32_t il, llama_moe_og_stats & out);
    bool          og_exact_verify_commit(int32_t seq_id, uint64_t token, int32_t n_accepted_rows);
    void          og_exact_verify_note_unsupported(int32_t reason, int32_t n_tokens, int32_t n_guaranteed, int32_t n_used);
    void          og_prepare();
    void          og_check_result(); // fork (ONEGRAPH): abort on a timed-out lookup before results are read
    bool          og_enabled() const; // fork (ONEGRAPH): a ONEGRAPH worker is live on any device
    // [XBYTE] cumulative per-row decode miss counters (see llama_moe_cache_xbyte_row_stats); false when LLAMA_SPEC_XBYTE is off
    bool   xbyte_row_stats(uint64_t * misses, uint64_t * bytes, uint64_t * lookups, int32_t n_rows) const;

    // fork (SPLITCAL): boot timings of the CPU expert path and an upload for LLAMA_MOE_CACHE_SPLIT_CAL and
    // LLAMA_MOE_CACHE_FEWROW_CPU=auto (see llama-moe-cache-policy.h); a no-op with both unset
    void   calibrate(int32_t n_threads, int32_t n_threads_batch);

    // Cold-SSD low-weight expert skipping (LLAMA_MOE_SSD_SKIP_BUDGET > 0): decode only; prompt processing stays lossless.
    bool   ssd_skip_enabled() const;
    void   set_decode_weights(int32_t il, ggml_tensor * weights) const;

    // fork (EXPTRACE-REPLAY): LLAMA_MOE_CACHE_TRACE_SCORES is recording: the graph keeps the router's selection scores (the
    // argsort input) as an output so the lookup callback can write them; false (and nothing changes) when unset
    bool          trace_scores_enabled() const;

    // Decode-only Cache-Prior router bonus (LLAMA_MOE_CACHE_PRIOR_BONUS / _RAM_BONUS > 0, default OFF):
    // additive selection bonus [n_expert] F32 for VRAM / warm RAM-tier experts; prompt processing stays 100% unbiased.
    bool          cache_prior_enabled() const;
    bool          is_compact_drafter() const;
    int32_t       cache_prior_protect_top() const;
    bool          cache_prior_code_dyn_enabled() const;
    int32_t       cache_prior_protect_top_high() const;
    float         cache_prior_margin_tau() const;
    void          cache_prior_code_reset(int32_t seq_id = -1) const;
    ggml_tensor * get_cache_prior_bias(int32_t model_il) const;
    // Caller-supplied phase of the current llama_decode() (true = every row is a sampled/verify token, from the
    // GENERATION tag); the router prior is applied only then, never to prompt rows (also not to cropped or short prompts).
    void          cache_prior_set_decode(bool generation) const;
    // Called by the graph input before each compute: returns the scale (1/0) the router prior is multiplied by and
    // snapshots the residency the router will consume (accounting + ENGAGED use the snapshot, not later refreshes).
    float         cache_prior_exec_begin(int64_t n_tokens, const std::vector<int32_t> & attached_layers) const;
    // Extended entry point carrying token/sequence metadata for dynamic coding-mode stickiness (eff_scale in [0, 1],
    // plus optional binary prot_sel / prot_inv = 1 - prot_sel switching between protect_low and protect_high).
    float         cache_prior_exec_begin_ex(const llama_ubatch * ubatch, const std::vector<int32_t> & attached_layers,
                                            float * out_prot_sel, float * out_prot_inv) const;
    // true iff every cache bucket of model layer model_il admits this batch shape (else its refresh callback never runs)
    bool          cache_prior_admits(int32_t model_il, int64_t n_tokens, int64_t n_expert_used) const;

    // [EP2] DeepSeek-V4.1 expert-parallel MoE over P2P (LLAMA_DSV41_EP2=1, 2-card -sm tensor):
    // disjoint even/odd expert ownership across GPU 0 & GPU 1 with concurrent dual-GPU H2D uploads.
    bool          is_ep2() const;
    ggml_tensor * get_ep2_pass_map(int32_t il) const;
    bool          ep2_copy_expert(int dev_idx, ggml_backend_t simple_be, const ggml_tensor * w, ggml_tensor * simple_dst, int64_t e);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// fork (INKSMALL2): host expert bytes the MoE cache could hold (looped layers once); 0 = nothing to cache
size_t llama_moe_cache_host_expert_bytes(const llama_model & model, llama_moe_cache_layer_scope scope = LLAMA_MOE_CACHE_SCOPE_ALL);
// Bytes of a single routed expert (sum of projections) in the first host-resident MoE layer matching scope; 0 if none.
size_t llama_moe_cache_single_expert_bytes(const llama_model & model, llama_moe_cache_layer_scope scope = LLAMA_MOE_CACHE_SCOPE_ALL);

// Per-device host expert bytes for multi-GPU MoE cache auto-sizing (shared/looped tensors counted once by data pointer).
// Resolves both monolithic MoE layers and static 2-bucket hot/cold split layers independently per bucket; skips EXL3-NT
// tensors and honors optional layer selection (selected_layers == nullptr means every layer is selected).
LLAMA_API void llama_moe_cache_host_expert_bytes_by_dev(
        const llama_layer * layers,
        size_t n_layers,
        const size_t * layer_dev_idx,
        const uint8_t * selected_layers,
        size_t n_selected,
        size_t n_devices,
        size_t * out_dev_host_bytes);

// Pure cache-layer resolver used by llama_moe_cache::layer_for_experts() (unit-tested directly):
//   - binding_il < 0 (tensor not cached) -> -1 (no cross-bucket aliasing)
//   - binding_il >= 0 -> preserves model_il (including looped revisits where model_il != canon[model_il])
//     and adds bucket * n_model_layers for N-bucket static splits (bucket = binding_il / n_model_layers).
static inline int32_t llama_moe_cache_resolve_layer(int32_t binding_il, int32_t model_il, size_t n_model_layers) {
    if (binding_il < 0 || model_il < 0 || n_model_layers == 0 || (size_t) model_il >= n_model_layers) {
        return -1;
    }
    const int32_t bucket = (int32_t) ((size_t) binding_il / n_model_layers);
    return model_il + bucket * (int32_t) n_model_layers;
}

// Pure canonical-layer membership used by the Cache-Prior refresh (unit-tested directly): members[c] lists every cache
// layer whose canon[] is c (a looped layer's visits share expert tensors and LRU keys, each owns a prior tensor).
static inline std::vector<std::vector<int32_t>> llama_moe_cache_canon_members(const std::vector<int32_t> & canon) {
    std::vector<std::vector<int32_t>> members(canon.size());
    for (size_t c = 0; c < canon.size(); ++c) {
        if (canon[c] >= 0 && (size_t) canon[c] < members.size()) {
            members[(size_t) canon[c]].push_back((int32_t) c);
        }
    }
    return members;
}

// Pure deferred-upload drain (unit-tested directly): residency changes seen inside a compute only mark layers dirty; the
// uploads run here, at the next compute's input step, so no prior byte changes while a compute runs. Calls up(layer) once
// per dirty layer (every layer when `all`), then clears the marks. Returns the number of uploads.
template <typename F>
static inline int32_t llama_moe_cache_prior_drain(std::vector<uint8_t> & dirty, bool & all, F && up) {
    int32_t n = 0;
    for (size_t i = 0; i < dirty.size(); ++i) {
        if (all || dirty[i] != 0) {
            up((int32_t) i);
            n++;
        }
    }
    std::fill(dirty.begin(), dirty.end(), 0u);
    all = false;
    return n;
}

// Pure attach predicate shared by build_moe_ffn (unit-tested directly): the prior may only bias a router whose experts the
// cache really serves. experts_bound: the call's expert tensors resolve to a cache layer (the same lookup
// build_moe_cache_slots() does); extra_branch: a second expert branch fed by the same router logits (GroveMoE adjugate
// experts), which the cache never binds and whose selection must stay unbiased; admits: every bucket admits the batch shape.
static inline bool llama_moe_cache_prior_attach_ok(bool experts_bound, bool extra_branch, bool admits) {
    return experts_bound && !extra_branch && admits;
}

// Pure permanent-residency rule for an uncached B2 bucket (unit-tested directly): one flag per participating projection
// (merged gate_up or separate gate + up, and down; 1 = the tensor sits in a device buffer). The bucket earns the VRAM bonus
// only if it has projections and every one is device-resident (a mixed placement still needs host transfers).
static inline bool llama_moe_cache_prior_all_resident(const std::vector<uint8_t> & proj_on_device) {
    if (proj_on_device.empty()) {
        return false;
    }
    for (uint8_t f : proj_on_device) {
        if (f == 0) {
            return false;
        }
    }
    return true;
}

// Maximum rows in a single GENERATION-tagged decode/verify call/ubatch eligible for Cache-Prior.
// Covers multi-user decode and speculative verify batches (e.g. np=4 x 3..8 = 12..32, np=8 x 4..8 = 32..64).
// Prompt processing stays 100% unbiased via the mandatory GENERATION phase tag (prompt and mixed batches set
// generation_tag = false -> scale 0.0f) and n_tokens == n_outputs.
static constexpr int64_t LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS = 64;

// Pure call-level Cache-Prior gate (unit-tested directly): the 1..LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS row limit is on the
// WHOLE tagged llama_decode call (n_tokens_all), not on the microbatches it is split into, so -ub never changes which
// calls get the prior.
static inline bool llama_moe_cache_prior_call_ok(bool generation_tag, int64_t n_tokens_all) {
    return generation_tag && n_tokens_all >= 1 && n_tokens_all <= LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS;
}

// Pure Cache-Prior eligibility (production: llama_moe_cache::cache_prior_exec_begin): only a GENERATION-tagged call
// of 1..LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS rows. Position and output counts cannot tell a one-token prompt continuation
// from decode, the tag can.
static inline bool llama_moe_cache_prior_eligible(bool generation_tag, int64_t n_tokens) {
    return generation_tag && n_tokens >= 1 && n_tokens <= LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS;
}

// Pure graph attach used by build_moe_ffn (unit-tested directly): the bias is always multiplied by a graph-input
// scale (1 = decode, 0 = anything else), so the graph topology never depends on the phase and graph reuse is safe.
static inline ggml_tensor * llama_moe_cache_prior_apply(
        ggml_context * ctx, ggml_tensor * selection_probs, ggml_tensor * prior_b, ggml_tensor * scale) {
    return ggml_add(ctx, selection_probs, ggml_mul(ctx, prior_b, scale));
}

// Helper building top-K selection with the top `protect_top` picks taken from `unbiased` and the
// remaining `n_expert_used - protect_top` tail slots taken from `biased` strictly excluding the
// protected top-R indices. When `protect_top == 0`, returns top-K strictly from `biased`.
static inline ggml_tensor * llama_moe_cache_prior_protect_top_from_biased(
        ggml_context * ctx, ggml_tensor * unbiased, ggml_tensor * biased,
        int32_t n_expert_used, int32_t protect_top) {
    if (protect_top <= 0) {
        return ggml_cont(ctx, ggml_argsort_top_k(ctx, biased, n_expert_used));
    }
    const int64_t E = unbiased->ne[0];
    const int64_t T = unbiased->ne[1];
    ggml_tensor * top_r_c   = ggml_cont(ctx, ggml_argsort_top_k(ctx, unbiased, protect_top));
    ggml_tensor * biased_3d = ggml_reshape_3d(ctx, biased, 1, E, T);
    ggml_tensor * neg_inf   = ggml_fill(ctx, ggml_reshape_3d(ctx, ggml_cast(ctx, top_r_c, GGML_TYPE_F32), 1, protect_top, T), -INFINITY);
    ggml_tensor * masked_3d = ggml_set_rows(ctx, biased_3d, neg_inf, top_r_c);
    ggml_tensor * masked_2d = ggml_reshape_2d(ctx, masked_3d, E, T);
    ggml_tensor * tail_c    = ggml_cont(ctx, ggml_argsort_top_k(ctx, masked_2d, n_expert_used - protect_top));
    return ggml_concat(ctx, top_r_c, tail_c, 0);
}

// Top-rank-protected decode-only Cache-Prior selection:
// keeps the top `protect_top` experts from the UNBIASED router scores unchanged, fills the remaining
// `n_expert_used - protect_top` tail slots in order from `unbiased + scale * prior_b` strictly
// deduplicated against the protected top-R indices, and returns contiguous [n_expert_used, n_tokens] I32.
// Zero host syncs, CUDA-graph safe; when scale == 0 (prefill / PROMPT), yields unbiased top-K.
// Caller must ensure 1 <= protect_top < n_expert_used <= unbiased->ne[0].
static inline ggml_tensor * llama_moe_cache_prior_apply_protect_top(
        ggml_context * ctx, ggml_tensor * unbiased, ggml_tensor * prior_b, ggml_tensor * scale,
        int32_t n_expert_used, int32_t protect_top) {
    ggml_tensor * biased = llama_moe_cache_prior_apply(ctx, unbiased, prior_b, scale);
    return llama_moe_cache_prior_protect_top_from_biased(ctx, unbiased, biased, n_expert_used, protect_top);
}

// Shared dynamic selector blend from a precomputed `biased` [E, T] tensor.
static inline ggml_tensor * llama_moe_cache_prior_select_dyn_from_biased(
        ggml_context * ctx, ggml_tensor * unbiased, ggml_tensor * biased,
        ggml_tensor * prot_sel, ggml_tensor * prot_inv,
        int32_t n_expert_used, int32_t protect_low, int32_t protect_high) {
    ggml_tensor * sel_low  = llama_moe_cache_prior_protect_top_from_biased(ctx, unbiased, biased, n_expert_used, protect_low);
    ggml_tensor * sel_high = llama_moe_cache_prior_protect_top_from_biased(ctx, unbiased, biased, n_expert_used, protect_high);
    ggml_tensor * low_f    = ggml_mul(ctx, ggml_cast(ctx, sel_low,  GGML_TYPE_F32), prot_inv);
    ggml_tensor * high_f   = ggml_mul(ctx, ggml_cast(ctx, sel_high, GGML_TYPE_F32), prot_sel);
    return ggml_cast(ctx, ggml_add(ctx, low_f, high_f), GGML_TYPE_I32);
}

// Dynamic coding-mode Cache-Prior selection (fixed graph topology for CUDA graph reuse):
// selects between `protect_low` (prot_sel=0, prot_inv=1) and `protect_high` (prot_sel=1, prot_inv=0)
// sharing one `biased = unbiased + scale * prior_b`. Integer IDs (< 2^24) round-trip bit-exactly
// through F32 on CPU/unfused backends, and the CUDA router epilogue fuses the entire subgraph into
// one single-block kernel launch that reads `prot_sel` directly.
// Caller must ensure 0 <= protect_low < protect_high < n_expert_used <= unbiased->ne[0].
static inline ggml_tensor * llama_moe_cache_prior_apply_protect_top_dyn(
        ggml_context * ctx, ggml_tensor * unbiased, ggml_tensor * prior_b,
        ggml_tensor * scale, ggml_tensor * prot_sel, ggml_tensor * prot_inv,
        int32_t n_expert_used, int32_t protect_low, int32_t protect_high) {
    ggml_tensor * biased = llama_moe_cache_prior_apply(ctx, unbiased, prior_b, scale);
    return llama_moe_cache_prior_select_dyn_from_biased(
            ctx, unbiased, biased, prot_sel, prot_inv, n_expert_used, protect_low, protect_high);
}

// Per-token boundary-margin-gated Cache-Prior bias (default OFF, zero host syncs, CUDA-graph safe):
// computes each token's unbiased top-K boundary margin gap = p_(K) - p_(K+1) >= 0 and enables the
// additive bonus strictly when gap < margin_tau (using ggml_step(tau - gap), where step(x) = x > 0).
// Tokens whose K-th vs (K+1)-th router gap is >= margin_tau stay 100% unbiased (exact top-K set and
// order, even under a large bonus); crowded/uncertain tokens receive the full scaled bonus.
// Works orthogonally with protect_top, code_dyn, and per-layer scale.
// Caller must ensure margin_tau > 0 and 1 <= n_expert_used < unbiased->ne[0].
static inline ggml_tensor * llama_moe_cache_prior_apply_margin_gate(
        ggml_context * ctx, ggml_tensor * unbiased, ggml_tensor * prior_b, ggml_tensor * scale,
        int32_t n_expert_used, float margin_tau) {
    ggml_tensor * u          = ggml_is_contiguous(unbiased) ? unbiased : ggml_cont(ctx, unbiased);
    const int64_t E          = u->ne[0];
    const int64_t T          = u->ne[1];
    ggml_tensor * top_k1     = ggml_argsort_top_k(ctx, u, n_expert_used + 1);
    ggml_tensor * idx_pair   = ggml_cont(ctx, ggml_view_2d(
            ctx, top_k1, 2, T, top_k1->nb[1], (size_t) (n_expert_used - 1) * top_k1->nb[0]));
    ggml_tensor * u_3d       = ggml_reshape_3d(ctx, u, 1, E, T);
    ggml_tensor * pk_pair_3d = ggml_get_rows(ctx, u_3d, idx_pair);
    ggml_tensor * pk_pair    = ggml_reshape_2d(ctx, pk_pair_3d, 2, T);
    ggml_tensor * p_k        = ggml_cont(ctx, ggml_view_2d(ctx, pk_pair, 1, T, pk_pair->nb[1], 0));
    ggml_tensor * p_k1       = ggml_cont(ctx, ggml_view_2d(ctx, pk_pair, 1, T, pk_pair->nb[1], pk_pair->nb[0]));
    ggml_tensor * gap        = ggml_sub(ctx, p_k, p_k1);
    ggml_tensor * gate       = ggml_step(ctx, ggml_scale_bias(ctx, gap, -1.0f, margin_tau));
    ggml_tensor * scaled_b   = ggml_mul(ctx, prior_b, scale);
    ggml_tensor * b_rep      = ggml_repeat(ctx, scaled_b, u);
    ggml_tensor * b_gated    = ggml_mul(ctx, b_rep, gate);
    return ggml_add(ctx, u, b_gated);
}

// Pure decode-only Cache-Prior bonus builder (unit-tested directly):
// residency[e]: 0 = cold SSD (+0.0f), 1 = warm RAM tier (+ram_bonus), 2 = VRAM cache (+vram_bonus).
static inline void llama_moe_cache_prior_fill_bonus(
        const uint8_t * residency, int64_t n_expert, float vram_bonus, float ram_bonus, float * out_bonus) {
    if (residency == nullptr || out_bonus == nullptr || n_expert <= 0) {
        return;
    }
    const float vb = vram_bonus > 0.0f ? vram_bonus : 0.0f;
    const float rb = ram_bonus  > 0.0f ? ram_bonus  : 0.0f;
    for (int64_t e = 0; e < n_expert; ++e) {
        const uint8_t r = residency[e];
        out_bonus[e] = (r >= 2u) ? vb : (r == 1u ? rb : 0.0f);
    }
}

// Pure parser for LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE (unit-tested directly):
// Accepts either:
//   - a comma-separated list of exactly `n_layers` finite floats (e.g. "0.25,0.25,1.0,..."),
//   - `lo-hi:scale` / `idx:scale` ranges (unspecified layers default to 1.0; last range wins), or
//   - a file path containing either format (blank lines and '#' comments ignored).
// Finite values outside [0.0, 4.0] are clamped with a warning placed in `out_msg` (returns true).
// Malformed specs, NaN/Inf, out-of-range layer indices, mixed formats, or wrong float counts return false
// with an error description in `out_msg` and leave `out_scales` empty.
static inline bool llama_moe_cache_prior_parse_layer_scale(
        const char * spec, int32_t n_layers, std::vector<float> & out_scales, std::string & out_msg) {
    out_scales.clear();
    out_msg.clear();
    if (spec == nullptr || n_layers <= 0) {
        out_msg = "empty spec or invalid layer count";
        return false;
    }
    auto trim = [](const std::string & s) -> std::string {
        size_t a = 0;
        while (a < s.size() && std::isspace((unsigned char) s[a])) { ++a; }
        size_t b = s.size();
        while (b > a && std::isspace((unsigned char) s[b - 1])) { --b; }
        return s.substr(a, b - a);
    };
    auto parse_float_tok = [](const std::string & s, float & val, bool & clamped) -> bool {
        if (s.empty()) {
            return false;
        }
        char * end = nullptr;
        errno = 0;
        const float v = std::strtof(s.c_str(), &end);
        if (errno == ERANGE && !std::isfinite(v)) {
            return false;
        }
        if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) {
            return false;
        }
        clamped = (v < 0.0f || v > 4.0f);
        val = std::clamp(v, 0.0f, 4.0f);
        return true;
    };
    auto parse_idx = [](const char * p, const char ** next_p, long & val) -> bool {
        if (*p == '\0' || !std::isdigit((unsigned char) *p)) {
            return false;
        }
        char * end = nullptr;
        errno = 0;
        const long v = std::strtol(p, &end, 10);
        if (errno != 0 || end == p || v < 0) {
            return false;
        }
        *next_p = end;
        val = v;
        return true;
    };

    std::string text = trim(spec);
    if (text.empty()) {
        out_msg = "empty layer_scale spec";
        return false;
    }

    // If the spec has no ',' or ':' and is not a bare float, treat it as a file path when it opens.
    const bool has_sep = (text.find(',') != std::string::npos || text.find(':') != std::string::npos);
    bool from_file = false;
    if (!has_sep) {
        float tmp_v = 0.0f;
        bool tmp_c = false;
        if (!parse_float_tok(text, tmp_v, tmp_c)) {
            std::ifstream f(text);
            if (!f.is_open()) {
                out_msg = "invalid value or unreadable file '" + text + "'";
                return false;
            }
            std::string body, line;
            while (std::getline(f, line)) {
                const size_t hash = line.find('#');
                if (hash != std::string::npos) {
                    line.resize(hash);
                }
                if (!body.empty()) {
                    body.push_back(' ');
                }
                body += line;
            }
            text = trim(body);
            from_file = true;
            if (text.empty()) {
                out_msg = "layer_scale file contained no entries";
                return false;
            }
        }
    }

    // Split on commas, semicolons, and (for files) ASCII whitespace.
    std::vector<std::string> tokens;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (std::isspace((unsigned char) text[i]) || (from_file && text[i] == ';'))) {
            ++i;
        }
        if (i >= text.size()) {
            break;
        }
        size_t j = i;
        while (j < text.size() && text[j] != ',' && !(from_file && (text[j] == ';' || std::isspace((unsigned char) text[j])))) {
            ++j;
        }
        std::string tok = trim(text.substr(i, j - i));
        if (tok.empty()) {
            out_msg = "empty entry in layer_scale spec";
            return false;
        }
        tokens.push_back(std::move(tok));
        if (j < text.size() && text[j] == ',') {
            i = j + 1;
            if (i == text.size()) {
                out_msg = "trailing comma in layer_scale spec";
                return false;
            }
        } else {
            i = j;
        }
    }
    if (tokens.empty()) {
        out_msg = "empty layer_scale spec";
        return false;
    }

    size_t n_range = 0;
    for (const auto & tok : tokens) {
        if (tok.find(':') != std::string::npos) {
            ++n_range;
        }
    }
    if (n_range > 0 && n_range != tokens.size()) {
        out_msg = "cannot mix range entries (lo-hi:scale) with bare float list";
        return false;
    }

    bool any_clamped = false;
    if (n_range > 0) {
        std::vector<float> res((size_t) n_layers, 1.0f);
        for (const auto & tok : tokens) {
            const size_t colon = tok.find(':');
            if (colon == 0 || colon + 1 >= tok.size() || tok.find(':', colon + 1) != std::string::npos) {
                out_msg = "bad range entry '" + tok + "' (expected idx:scale or lo-hi:scale)";
                return false;
            }
            const std::string lhs = trim(tok.substr(0, colon));
            const std::string rhs = trim(tok.substr(colon + 1));
            const char * p = lhs.c_str();
            long lo = 0, hi = 0;
            if (!parse_idx(p, &p, lo)) {
                out_msg = "bad layer index in '" + tok + "'";
                return false;
            }
            hi = lo;
            if (*p == '-') {
                ++p;
                if (!parse_idx(p, &p, hi)) {
                    out_msg = "bad layer range end in '" + tok + "'";
                    return false;
                }
            }
            if (*p != '\0' || hi < lo || hi >= n_layers) {
                out_msg = "layer range out of bounds (0.." + std::to_string(n_layers - 1) + ") in '" + tok + "'";
                return false;
            }
            float val = 0.0f;
            bool clamped = false;
            if (!parse_float_tok(rhs, val, clamped)) {
                out_msg = "bad scale float in '" + tok + "'";
                return false;
            }
            any_clamped = any_clamped || clamped;
            for (long l = lo; l <= hi; ++l) {
                res[(size_t) l] = val;
            }
        }
        out_scales = std::move(res);
    } else {
        if ((int64_t) tokens.size() != (int64_t) n_layers) {
            out_msg = "expected " + std::to_string(n_layers) + " float values, got " + std::to_string(tokens.size());
            return false;
        }
        std::vector<float> res;
        res.reserve((size_t) n_layers);
        for (const auto & tok : tokens) {
            float val = 0.0f;
            bool clamped = false;
            if (!parse_float_tok(tok, val, clamped)) {
                out_msg = "bad scale float '" + tok + "'";
                return false;
            }
            any_clamped = any_clamped || clamped;
            res.push_back(val);
        }
        out_scales = std::move(res);
    }

    if (any_clamped) {
        out_msg = "clamped one or more layer_scale values to [0.0, 4.0]";
    }
    return true;
}
