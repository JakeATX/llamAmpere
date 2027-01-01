#pragma once

// Dynamic Tiered KV Cache (v0.9 Phase 3): unified 3-stage controller (Stage 1 Full-VRAM ->
// Stage 2 Graceful Cutover -> Stage 3 Steady-State Hybrid) and LSA/QSA plug-in helpers.
//
// The pure-function controller `llama_kv_tier_step()` has zero ggml/CUDA/I/O dependencies so
// `tests/test-kv-tier.cpp` can exhaustively verify 8/12/24 GB cards, 1-card & 2-card budgets,
// host RAM 5 GiB floor veto, hysteresis, 51,072-cell floor clamping, and Stage 3 -> Stage 1 reset.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../ggml/src/ggml-cuda/kv-tier-meta-plan.h"

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_backend_buffer_type;
struct ggml_backend_device;
struct ggml_tensor;

enum llama_kv_tier_stage : uint32_t {
    LLAMA_KV_TIER_STAGE1_FULL_VRAM = 0,
    LLAMA_KV_TIER_STAGE2_CUTOVER   = 1,
    LLAMA_KV_TIER_STAGE3_HYBRID    = 2,
};

enum llama_kv_tier_action : uint32_t {
    LLAMA_KV_TIER_ACT_NONE            = 0,
    LLAMA_KV_TIER_ACT_BEGIN_CUTOVER   = 1,
    LLAMA_KV_TIER_ACT_STEP_CUTOVER    = 2,
    LLAMA_KV_TIER_ACT_FINISH_CUTOVER  = 3,
    LLAMA_KV_TIER_ACT_RESET_TO_STAGE1 = 4,
    LLAMA_KV_TIER_ACT_HOST_RAM_VETO   = 5,
    LLAMA_KV_TIER_ACT_FALLBACK_STATIC = 6,
};

// ABI-compatible with ggml_kv_tier_spec in ggml/src/ggml-cuda/kv-tier-buf.cuh.
struct llama_kv_tier_spec {
    uint32_t unit_cells      = 128;
    uint32_t record_cells    = 128;
    uint32_t heads_local     = 1;
    size_t   record_stride   = 0;
    size_t   unit_head_bytes = 0;
    size_t   meta_head_bytes = 0;
    uint8_t  ptr_tag         = 2;
    bool     allow_stage     = true;
};

// ABI-compatible with ggml_kv_tier_cutover_params in ggml/src/ggml-cuda/kv-tier-buf.cuh.
struct llama_kv_tier_cutover_params {
    uint32_t       target_hot_units = 0;
    uint32_t       stage_units      = 0;
    uint32_t       sink_units       = 0;
    uint32_t       protect          = 1;
    uint32_t       n_sealed_records = 0;
    bool           admit_2hit       = false;
    uint32_t       imp_lookahead    = 4;
    ggml_backend * owning_be        = nullptr; // R5-M6: stream-scoped sync owner for initial VMM range reconciliation
    uint32_t       meta_records     = 0;       // records the per-record metadata must cover at once (the batch's need)
    uint32_t       probation_slots  = 0;       // probation ring slots per layer (0 = off)
    uint32_t       admit_win        = 0;       // 2-hit admission window in resolves (0 = max(2, protect + 1))
    bool           release_first    = false;   // emergency cutover: copy to host and unmap before the card allocations
};

// ABI-compatible with ggml_kv_tier_stats in ggml/src/ggml-cuda/kv-tier-buf.cuh.
struct llama_kv_tier_stats {
    uint32_t stage             = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    uint32_t active_slots      = 0;
    uint32_t stage_units       = 0;
    uint32_t n_layers          = 0;
    uint32_t mapped_groups     = 0;
    size_t   vmm_reserved      = 0;
    size_t   vmm_mapped        = 0;
    size_t   pinned_host_bytes = 0;
    size_t   meta_vram_bytes   = 0;
    size_t   evac_done_bytes   = 0;
    size_t   evac_total_bytes  = 0;
    uint64_t graph_generation  = 0;
    uint64_t pf_calls          = 0;
    uint64_t pf_assigned       = 0;
    uint64_t pf_hits           = 0;
    uint64_t own_resolves      = 0;
    bool     use_device_map    = false;
    bool     chunked_pin       = false;
    uint64_t demand_misses     = 0; // units the resolves read from the host master (hot copy, stage copy or in place)
    uint64_t promoted_hits     = 0; // prefetched units promoted from the stage to a hot slot
    uint64_t stage_overflow    = 0; // units read from the host master in place because the stage was full or absent
    uint32_t protect              = 0; // resolves a hot slot is safe from eviction after a hit
    uint32_t admit_win            = 0; // 2-hit admission window in effect
    uint32_t probation_slots      = 0; // probation ring slots per layer
    size_t   probation_bytes      = 0; // VRAM of the rings and their index over all layers
    uint64_t probation_hits       = 0; // missed units copied from probation instead of the host master
    uint64_t probation_promotions = 0; // the part of probation_hits that went to a hot slot
    uint64_t probation_inserts    = 0; // units saved
    uint64_t probation_evictions  = 0; // saved units overwritten by newer ones
    uint64_t xlayer_pf_issued = 0; // units staged ahead from an earlier layer's pick (LLAMA_LSA_J3_XLAYER)
    uint64_t xlayer_pf_hits   = 0; // of these, read by the target layer
    uint64_t xlayer_pf_waste  = 0; // and not read; issued - hits - waste units are still in flight
    uint64_t net_pcie_bytes   = 0; // host PCIe reads of the resolves and of every prefetch
    int64_t  net_pcie_delta   = 0; // the same minus the estimate without prefetch and probation (negative = saved)
    bool     parked           = false; // Stage 2: the cells are in host memory and the card allocations still have to be made
};

// ABI-compatible with ggml_kv_tier_budget_est in ggml/src/ggml-cuda/kv-tier-buf.cuh.
struct llama_kv_tier_budget_est {
    size_t vmm_growth_delta_bytes   = 0;
    size_t fixed_meta_bytes         = 0;
    size_t per_slot_meta_bytes      = 0;
    size_t vmm_hot_rounding_bytes   = 0;
    size_t cutover_peak_extra_bytes = 0;
    size_t pinned_host_total_bytes  = 0;
    size_t total_units_all_layers   = 0;
};

// Unified codec spec constructors (QSA 4-cell, LSA 16-cell 4/4 strip, LSA 128-cell low-bit, plain 16-cell).
static inline llama_kv_tier_spec llama_kv_tier_spec_qsa(uint32_t heads_local, size_t record_stride) {
    llama_kv_tier_spec s;
    s.unit_cells      = 4;
    s.record_cells    = 128;
    s.heads_local     = heads_local;
    s.record_stride   = record_stride;
    s.unit_head_bytes = 1048;
    s.meta_head_bytes = 1536;
    s.ptr_tag         = 3;
    s.allow_stage     = true;
    return s;
}

static inline llama_kv_tier_spec llama_kv_tier_spec_lsa_strip(uint32_t heads_local, size_t record_stride) {
    llama_kv_tier_spec s;
    s.unit_cells      = 16;
    s.record_cells    = 128;
    s.heads_local     = heads_local;
    s.record_stride   = record_stride;
    s.unit_head_bytes = 4192;
    s.meta_head_bytes = 1536;
    s.ptr_tag         = 2;
    s.allow_stage     = true;
    return s;
}

static inline llama_kv_tier_spec llama_kv_tier_spec_lsa_page(uint32_t heads_local, size_t record_stride) {
    llama_kv_tier_spec s;
    s.unit_cells      = 128;
    s.record_cells    = 128;
    s.heads_local     = heads_local;
    s.record_stride   = record_stride;
    s.unit_head_bytes = heads_local > 0 ? (record_stride / heads_local) : 0;
    s.meta_head_bytes = 0;
    s.ptr_tag         = 2;
    s.allow_stage     = true;
    return s;
}

static inline llama_kv_tier_spec llama_kv_tier_spec_plain(uint32_t heads_local, size_t record_stride, uint32_t unit_cells = 16) {
    llama_kv_tier_spec s;
    s.unit_cells      = unit_cells;
    s.record_cells    = 128;
    s.heads_local     = heads_local;
    s.record_stride   = record_stride;
    const uint32_t u_per_rec = unit_cells > 0 ? (128u / unit_cells) : 1u;
    s.unit_head_bytes = (heads_local > 0 && u_per_rec > 0) ? (record_stride / (size_t(heads_local) * u_per_rec)) : 0;
    s.meta_head_bytes = 0;
    s.ptr_tag         = 2;
    s.allow_stage     = true;
    return s;
}

// Bytes of one unit (strip) across the KV heads of this device: what one demand miss reads from the host master.
static inline size_t llama_kv_tier_strip_bytes(const llama_kv_tier_spec & spec) {
    return size_t(spec.heads_local) * spec.unit_head_bytes;
}

// LLAMA_KV_TIER_COMPACT_CUTOVER=1 (default off). A cutover whose peak does not fit then keeps a smaller stage instead of none.
static inline bool llama_kv_tier_compact_cutover_on(const char * env) {
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "off") == 0) {
        return false;
    }
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    return end == env || v != 0;
}

// Largest stage below `planned` for which fits(units) holds, 0 if none.
template <typename FitsFn>
static inline uint32_t llama_kv_tier_compact_stage(uint32_t planned, FitsFn && fits) {
    for (uint32_t units : { 4096u, 2048u, 1024u, 512u, 256u, 128u }) {
        if (units < planned && fits(units)) {
            return units;
        }
    }
    return 0;
}

// VRAM of a probation ring of `slots` units per layer (ggml_kv_tier_probation in kv-tier-policy.h): the data, an index entry per unit of the cache, six words per slot, and the 256-byte padding of nine arrays per layer.
static inline int64_t llama_kv_tier_probation_bytes(uint32_t slots, int64_t n_layers, int64_t total_units_all_layers, int64_t strip_bytes) {
    return slots == 0 ? 0 : n_layers * (int64_t(slots) * (strip_bytes + 24) + 9 * 256) + total_units_all_layers * 4;
}

// Probation slots per layer that fit into `spare_bytes`: `want`, then the largest of 256, 128, 64 below it, else 0. The caller passes only VRAM that neither the hot slots nor the stage use.
static inline uint32_t llama_kv_tier_probation_fit(uint32_t want, int64_t spare_bytes, int64_t n_layers, int64_t total_units_all_layers, int64_t strip_bytes) {
    for (uint32_t slots : { want, 256u, 128u, 64u }) {
        if (slots > 0 && slots <= want && llama_kv_tier_probation_bytes(slots, n_layers, total_units_all_layers, strip_bytes) <= spare_bytes) {
            return slots;
        }
    }
    return 0;
}

// Calibrated VRAM headroom band matching llama_lsa_adapt_vram_band() (feat/v09-lsa-adapt-floor):
//   - Enforces hard VRAM caps: 24 GB -> 23,552 MiB cap; small cards -> total - 1,024 MiB headed / total - 500 MiB headless.
//   - Subtracts CUDA temp-pool slack = min(256 MiB, baseline_free / 2) so first-prefill cuBLAS/pool growth does not false-trigger.
static inline int64_t llama_kv_tier_hard_reserve(int64_t total_vram_bytes, bool headless) {
    constexpr int64_t MiB = 1ll << 20;
    if (total_vram_bytes <= 0) {
        return 1024ll * MiB;
    }
    if (total_vram_bytes >= 20480ll * MiB && total_vram_bytes <= 26624ll * MiB) {
        // 24 GB-class card (e.g. RTX 3090 / 3090 Ti / 4090): hard cap = 23,552 MiB
        return std::max<int64_t>(512ll * MiB, total_vram_bytes - 23552ll * MiB);
    }
    // Small cards (8/10/12/16 GB) and >24 GB cards (32/48/80 GB, e.g. RTX 5090 / A100):
    // headed total - 1,024 MiB; headless total - 500 MiB
    return headless ? (500ll * MiB) : (1024ll * MiB);
}

// What a wish for free memory (--fit-target) asks beyond the reserve the tier keeps by itself. The tier never sees this part of
// the card: every limit below works on what is left, as on a card that is smaller by it.
static inline int64_t llama_kv_tier_keep_extra(int64_t keep_bytes, int64_t reserve_bytes, int64_t total_vram_bytes, bool headless) {
    return std::max<int64_t>(0, keep_bytes - std::max(reserve_bytes, llama_kv_tier_hard_reserve(total_vram_bytes, headless)));
}

// Host memory for the cells a cache may move there: true when `floor_bytes` stay free. Unknown memory (avail < 0) = no,
// as for the move itself. have_out: what the cells may take.
static inline bool llama_kv_tier_host_room(int64_t need_bytes, int64_t avail_bytes, int64_t inflight_bytes, int64_t floor_bytes, int64_t * have_out) {
    const int64_t have = avail_bytes < 0 ? -1 : std::max<int64_t>(0, avail_bytes - std::max<int64_t>(0, inflight_bytes) - std::max<int64_t>(0, floor_bytes));
    if (have_out) {
        *have_out = have;
    }
    return have >= need_bytes;
}

// ggml_backend_dev_memory() without that part, and without LLAMA_LATE_DRIVER_BYTES under LLAMA_FIT_CACHE_MARGIN. margin_off: a prompt
// needed the margin of this cache (entry::margin_off), so only the first part
void llama_kv_tier_dev_memory(ggml_backend_device * dev, size_t * free, size_t * total, bool margin_off = false);

static inline void llama_kv_tier_vram_band(
        int64_t reserve_bytes, int64_t span_bytes, int64_t baseline_free,
        int64_t total_vram_bytes, bool headless,
        int64_t * eff_reserve_out, int64_t * eff_span_out) {
    const int64_t hard_floor = llama_kv_tier_hard_reserve(total_vram_bytes, headless);
    int64_t eff_reserve = std::max<int64_t>(hard_floor, reserve_bytes);
    int64_t eff_span    = std::max<int64_t>(0, span_bytes);
    if (baseline_free > 0) {
        const int64_t raw_high   = eff_reserve <= INT64_MAX - eff_span ? eff_reserve + eff_span : INT64_MAX;
        const int64_t pool_slack = std::min<int64_t>(256ll << 20, baseline_free / 2);
        const int64_t adj_base   = std::max<int64_t>(0, baseline_free - pool_slack);
        const int64_t eff_high   = std::min(adj_base, raw_high);
        eff_reserve              = std::max(hard_floor, std::min(eff_reserve, eff_high / 2));
        eff_span                 = std::max<int64_t>(0, eff_high - eff_reserve);
    }
    if (eff_reserve_out) { *eff_reserve_out = eff_reserve; }
    if (eff_span_out)    { *eff_span_out    = eff_span; }
}

// Resolve headless override against platform auto-detection (pure helper for config + unit tests).
static inline bool llama_kv_tier_resolve_headless(const char * env_val, bool auto_headless) {
    if (env_val && env_val[0]) {
        return std::atoi(env_val) != 0;
    }
    return auto_headless;
}

// Calibrate effective VRAM reserve and Stage 1 reactive hysteresis for:
//   1. Explicit full-context GPU KV requests (--kv-gpu-tokens >= n_ctx): keep full KV on GPU and only
//      intervene as an OOM-danger safety valve (320 MiB reserve, 64 MiB hysteresis -> 384 MiB trigger).
//   2. Tight-margin / headless post-load boots where initial `baseline_free` is already below the
//      nominal reactive trigger (`eff_reserve + hyst`, e.g. 800-1,200 MiB free on headless/multi-GPU
//      12 GB cards): calibrate reserve and trigger relative to `baseline_free` (floor 320 MiB,
//      leaving >= min(256 MiB, baseline_free/4) workspace slack below `baseline_free`) so tight-margin
//      fits stay in Stage 1 and never panic-shrink hot KV down to floor on normal prefill/decode dips.
static inline void llama_kv_tier_calibrate_triggers(
        int64_t   eff_reserve_in,
        int64_t   hyst_in,
        int64_t   baseline_free,
        bool      explicit_full_gpu_kv,
        int64_t * eff_reserve_out,
        int64_t * eff_hyst_out,
        int64_t   keep_bytes = 0) { // llama_kv_tier_margin_floor: the reserve is not scaled below it
    constexpr int64_t MiB           = 1ll << 20;
    constexpr int64_t k_oom_reserve = 320ll * MiB;
    constexpr int64_t k_oom_hyst    =  64ll * MiB;
    int64_t eff_res  = std::max<int64_t>(0, eff_reserve_in);
    int64_t eff_hyst = std::max<int64_t>(0, hyst_in);
    if (explicit_full_gpu_kv) {
        eff_res  = std::min(eff_res, k_oom_reserve);
        eff_hyst = std::min(eff_hyst, k_oom_hyst);
    } else if (baseline_free > 0) {
        const int64_t nom_trigger = eff_res <= INT64_MAX - eff_hyst ? (eff_res + eff_hyst) : INT64_MAX;
        if (baseline_free < nom_trigger) {
            // Ultra-tight small-card boots (e.g. 8/10 GB headed where desktop + weights + compute already leave
            // < 1,024 MiB free): scale floor reserve to 128 MiB and workspace slack to max(256 MiB, baseline/2)
            // so Stage 1->2->3 cutover can use the real VRAM headroom instead of locking >50% of it unused.
            const bool    ultra_tight = baseline_free < (1024ll * MiB);
            const int64_t floor_res   = std::min<int64_t>(eff_res, ultra_tight ? (int64_t(128) * MiB) : k_oom_reserve);
            const int64_t work_slack  = ultra_tight
                    ? std::max<int64_t>(256ll * MiB, baseline_free / 2)
                    : std::min<int64_t>(256ll * MiB, baseline_free / 4);
            const int64_t tight_trig  = std::max(floor_res, baseline_free - work_slack);
            const int64_t tight_hyst  = std::min<int64_t>(eff_hyst, std::max<int64_t>(0, (tight_trig - floor_res) / 2));
            const int64_t nominal     = eff_res;
            eff_res  = std::max(floor_res, tight_trig - tight_hyst);
            eff_hyst = tight_hyst;
            if (std::min(keep_bytes, nominal) > eff_res) {
                eff_res  = std::min(keep_bytes, nominal);
                eff_hyst = std::min(eff_hyst, std::max<int64_t>(0, (baseline_free - eff_res) / 4));
            }
        }
    }
    if (eff_reserve_out) { *eff_reserve_out = eff_res; }
    if (eff_hyst_out)    { *eff_hyst_out    = eff_hyst; }
}

// LLAMA_FIT_CACHE_MARGIN=1: a cache that starts with little free memory scales its reserve down (llama_kv_tier_calibrate_triggers) and
// fills the card to 128 MiB, below the margin of the memory fit. With this the reserve stays at the margin, as far as the cells that have
// to be on the card (need_bytes) and work_bytes of prompt memory leave it. A prompt never fails for it: see kv_tier_drop_margin.
static inline int64_t llama_kv_tier_margin_floor(int64_t reserve_bytes, int64_t baseline_free, int64_t need_bytes, int64_t work_bytes) {
    if (baseline_free <= 0) {
        return 0;
    }
    return std::clamp<int64_t>(baseline_free - std::max<int64_t>(0, need_bytes) - std::max<int64_t>(0, work_bytes), 0, std::max<int64_t>(0, reserve_bytes));
}

// Overflow-safe saturating cell sum clamped to [0, cap_cells] (shared by placement, reservation, and evaluation).
static inline int64_t llama_kv_tier_sat_add_cells(int64_t a, int64_t b, int64_t cap_cells) {
    const int64_t cap = std::max<int64_t>(0, cap_cells);
    const int64_t ca  = std::min(cap, std::max<int64_t>(0, a));
    const int64_t cb  = std::min(cap, std::max<int64_t>(0, b));
    return cb >= cap - ca ? cap : (ca + cb);
}

static inline int64_t llama_kv_tier_sat_min_cells(
        int64_t floor_cells, int64_t sinks_cells, int64_t window_cells, int64_t cap_cells) {
    return llama_kv_tier_sat_add_cells(
            llama_kv_tier_sat_add_cells(floor_cells, sinks_cells, cap_cells),
            window_cells, cap_cells);
}

// The floor to plan with after a cutover was refused because the card holds fewer cells than the floor: three quarters
// of what the budget holds beside sinks and window, in whole records, at least 2,048 cells; the smallest when that is
// no less than the refused floor. 0 = no smaller floor.
static inline int64_t llama_kv_tier_smaller_floor(
        int64_t floor_cells, int64_t budget_cells, int64_t sinks_cells, int64_t window_cells, uint32_t record_cells) {
    constexpr int64_t k_min_floor = 2048;
    if (floor_cells <= k_min_floor) {
        return 0;
    }
    const int64_t rec  = std::max<int64_t>(1, int64_t(record_cells));
    const int64_t body = (budget_cells / 4 * 3 - std::max<int64_t>(0, sinks_cells) - std::max<int64_t>(0, window_cells)) / rec * rec;
    return body < floor_cells ? std::max<int64_t>(k_min_floor, body) : k_min_floor;
}

// The smallest floor a full card can end at: 2,048 cells for the default floor of a cache without sparse attention and without a ceiling
// (evaluate() plans again with llama_kv_tier_smaller_floor), otherwise the floor itself. A QSA layer has a floor of its own, which stays.
static inline int64_t llama_kv_tier_least_floor(int64_t floor_cells, int64_t cfg_floor_cells, bool floor_explicit, bool lsa_active, bool has_hot_ceiling) {
    return floor_explicit || lsa_active || has_hot_ceiling || floor_cells != cfg_floor_cells ? floor_cells : std::min<int64_t>(floor_cells, 2048);
}

// Device bytes the metadata of all layers still takes until every record of the context has some, when it covers `now` records: the
// growth itself, and the old buffer of one layer beside its last growth.
static inline size_t llama_kv_tier_meta_later_bytes(
        uint32_t records, uint32_t now, size_t n_layers, size_t heads, size_t meta_head_bytes, size_t page) {
    if (meta_head_bytes == 0 || heads == 0 || page == 0 || now >= records) {
        return 0;
    }
    auto bytes = [&](uint32_t cap) {
        return cap == 0 ? size_t(0) : (ggml_kv_tier_meta_buf_bytes(heads, meta_head_bytes, cap) + page - 1) / page * page;
    };
    uint32_t last = now;
    for (uint32_t cap = now; cap < records; ) {
        last = cap;
        cap  = ggml_kv_tier_meta_grow_cap(cap, cap + 1, records);
    }
    return n_layers * (bytes(records) - bytes(now)) + bytes(last);
}

// Device bytes a tiered cache holds at least once its context is full, for a fit before anything is allocated: the cells
// that never leave the card (min_cells, whole pages a layer), the metadata of every record, and the old metadata buffer of
// one layer beside its last growth. A cache that takes no more when all of it stays on the card (full_bytes) counts as that.
static inline size_t llama_kv_tier_least_bytes(
        uint32_t records, uint32_t record_cells, uint32_t unit_cells, size_t n_layers, size_t heads,
        size_t unit_head_bytes, size_t meta_head_bytes, int64_t min_cells, size_t page, size_t full_bytes) {
    if (records == 0 || n_layers == 0 || heads == 0 || unit_cells == 0 || page == 0) {
        return full_bytes;
    }
    auto pages = [&](size_t n) { return (n + page - 1) / page * page; };
    const uint64_t cells = std::min<uint64_t>(uint64_t(std::max<int64_t>(1, min_cells)), uint64_t(records) * record_cells);
    const uint64_t units = (cells + unit_cells - 1) / unit_cells;
    const size_t all  = size_t(records) * (record_cells / unit_cells);
    const size_t meta = llama_kv_tier_meta_later_bytes(records, 0, n_layers, heads, meta_head_bytes, page);
    // tables of kv_tier_meta_layout: 7 words a unit on the card, 20 bytes a unit and a record of the context, the page pool of 4-cell units
    const size_t slot = pages(size_t(units) * heads * unit_head_bytes) + size_t(units) * 7u * sizeof(uint32_t) +
        20u * (all + records) + (unit_cells == 4 ? 8u * (all + 1024u) + 2048u : 0u);
    return std::min(full_bytes, n_layers * slot + meta);
}

// What a fit counts for a tiered cache whose context it chooses. Two things must hold when the context is full:
//  - the cells that never leave the card and the metadata of every record fit (least_bytes)
//  - the cache begins with its whole free-memory line (reserve and hysteresis, line_bytes) beside the metadata of every record. With less it
//    scales its reserve down, to 128 MiB on a small card, and a full context then ends far below the reserve.
// covered_bytes: what the fit leaves free or counts elsewhere for the time after the start; 0 = the second part is not asked for.
// Never more than the whole cache (full_bytes): with that much all of it stays on the card and the covered bytes stay free.
static inline size_t llama_kv_tier_fit_bytes(size_t boot_bytes, size_t least_bytes, size_t meta_bytes, size_t line_bytes, size_t covered_bytes, size_t full_bytes) {
    if (covered_bytes == 0) {
        return std::max(boot_bytes, least_bytes);
    }
    // about 50 MiB of the free memory go to the start itself, where no buffer of the fit shows them, and 110 to 120 to the first prompt (27B,
    // 9,871 MiB). Before the cache takes its line both are gone: the metadata covers them where it is larger
    const size_t start = size_t(64) << 20, first = size_t(192) << 20;
    const size_t need  = std::max(boot_bytes, std::min(full_bytes, least_bytes + start));
    const size_t begin = boot_bytes + std::max(meta_bytes, first) + line_bytes;
    return begin <= covered_bytes ? need : std::max(need, std::min(full_bytes, begin - covered_bytes));
}

// Production per-layer floor resolver (shared by llama-kv-cache.cpp and unit tests):
// - Explicit LLAMA_KV_TIER_FLOOR_CELLS / LLAMA_LSA_KEEP_MIN_CELLS always wins.
// - QSA default: max(8192, 4 * indexer_top_k) -> min body cells = 8192 + 128 + 8192 = 16512 <= 24448 default ceiling.
// - LSA default: 51,072 cells (clamped down ONLY when an explicit absolute LLAMA_LSA_KEEP is the active policy
//   for this layer: keep_set && !adapt && layer_keep_frac <= 0 && !has_keep_sched).
static inline int64_t llama_kv_tier_resolve_layer_floor(
        int64_t cfg_floor_cells, bool cfg_floor_explicit,
        bool is_qsa, int64_t indexer_top_k,
        bool lsa_active, bool lsa_keep_set, int64_t lsa_keep,
        bool lsa_adapt, double layer_keep_frac, bool lsa_has_keep_sched) {
    if (cfg_floor_explicit) {
        return std::max<int64_t>(0, cfg_floor_cells);
    }
    if (is_qsa && !lsa_active) {
        const int64_t tk = std::max<int64_t>(0, std::min<int64_t>(indexer_top_k, 1ll << 24));
        return std::max<int64_t>(8192, tk * 4ll);
    }
    if (lsa_active && lsa_keep_set && lsa_keep > 0 && lsa_keep < cfg_floor_cells &&
            !lsa_adapt && layer_keep_frac <= 0.0 && !lsa_has_keep_sched) {
        return lsa_keep;
    }
    return std::max<int64_t>(0, cfg_floor_cells);
}

// Merge per-layer Dynamic Tiered KV budget into a shared per-buffer-type entry (M2-R3 + M1-R13):
// preserves the winning complete (floor_cells, window_cells) pair with the largest saturating (floor + window)
// so shared-buffer aggregation NEVER invents a cross-layer sum exceeding every validated layer,
// while keeping the tightest (minimum positive) explicit ceiling.
static inline void llama_kv_tier_merge_budget(
        int64_t & floor_cells, int64_t & window_cells, int64_t & hot_ceiling_cells,
        int64_t layer_floor_cells, int64_t layer_window_cells, int64_t layer_ceiling_cells,
        int64_t cap_cells = INT64_MAX) {
    const int64_t cur_sum = llama_kv_tier_sat_add_cells(floor_cells, window_cells, cap_cells);
    const int64_t new_sum = llama_kv_tier_sat_add_cells(layer_floor_cells, layer_window_cells, cap_cells);
    if (new_sum > cur_sum || (new_sum == cur_sum && layer_floor_cells > floor_cells)) {
        floor_cells  = layer_floor_cells;
        window_cells = layer_window_cells;
    }
    if (layer_ceiling_cells > 0) {
        hot_ceiling_cells = (hot_ceiling_cells > 0)
                ? std::min(hot_ceiling_cells, layer_ceiling_cells)
                : layer_ceiling_cells;
    }
}

// Overflow-safe live adaptive keep interpolation clamped to [0, kv_cells] (M4-R3).
static inline int64_t llama_kv_tier_interp_keep_cells(
        int64_t floor_cells, int64_t cfg_keep_cells, int64_t kv_cells, double min_frac) {
    const int64_t cap = std::max<int64_t>(0, kv_cells);
    const int64_t lo  = std::max<int64_t>(0, std::min<int64_t>(floor_cells, cap));
    const int64_t hi  = std::max<int64_t>(lo, std::min<int64_t>(cfg_keep_cells, cap));
    if (hi <= lo) {
        return lo;
    }
    const double f = std::max(0.0, std::min(1.0, min_frac));
    const int64_t span  = hi - lo;
    const int64_t delta = std::max<int64_t>(0, std::min<int64_t>(span, int64_t(f * double(span))));
    return lo + delta;
}

// Per-entry effective window cells (M1-R12): LSA entries include max(lsa_window, tail_window),
// while non-LSA entries (e.g. QSA layers) use strictly tail_window so mixed caches never cross-contaminate!
static inline int64_t llama_kv_tier_entry_window_cells(
        bool entry_lsa_active, int64_t tail_window_cells, int64_t lsa_window_cells) {
    const int64_t tw = std::max<int64_t>(0, tail_window_cells);
    return entry_lsa_active ? std::max<int64_t>(tw, std::max<int64_t>(0, lsa_window_cells)) : tw;
}

// Stage 1 physical growth admission guard (M1-R3 + GH #233): enforces hard VRAM headroom always, and
// enforces hot_ceiling_cells when the ceiling is explicit (or enforce_ceiling is true). When Stage 2
// host-RAM spill is vetoed/unavailable and hot_ceiling_cells came only from an auto/default soft cap
// (e.g. QSA default 32K page cache), Stage 1 may grow past the soft ceiling within hard VRAM headroom.
static inline bool llama_kv_tier_stage1_growth_allowed(
        int64_t target_records, uint32_t record_cells, int64_t hot_ceiling_cells,
        int64_t next_growth_bytes, int64_t headroom_bytes,
        bool enforce_ceiling = true) {
    if (enforce_ceiling && hot_ceiling_cells > 0 && record_cells > 0 &&
        target_records > hot_ceiling_cells / int64_t(record_cells)) {
        return false;
    }
    return next_growth_bytes <= headroom_bytes;
}

// Pure helper for Windows host RAM availability (mirrors Linux /proc/meminfo MemAvailable semantics):
// GlobalMemoryStatusEx().ullAvailPhys counts Free + Zero + Standby but excludes clean, read-only,
// file-backed MapViewOfFile pages (e.g. GGUF weights and --ple shards) residing in our own process
// Working Set. Because WorkingSetSize = PrivateWS + ShareableWS and PrivateUsage >= PrivateWS,
// (WorkingSetSize - PrivateUsage) minus any VirtualLock'd (--mlock) bytes is a conservative lower
// bound on clean reclaimable file-backed pages in our Working Set. Bounded by total_phys and
// avail_pagefile (commit headroom required by cudaHostAlloc).
static inline int64_t llama_kv_tier_win_avail_bytes(
        uint64_t total_phys,
        uint64_t avail_phys,
        uint64_t avail_pagefile,
        uint64_t proc_working_set,
        uint64_t proc_private_usage,
        uint64_t proc_mlock_bytes = 0) {
    uint64_t reclaimable_ws = 0;
    if (proc_working_set > proc_private_usage) {
        const uint64_t shareable_lb = proc_working_set - proc_private_usage;
        reclaimable_ws = (shareable_lb > proc_mlock_bytes) ? (shareable_lb - proc_mlock_bytes) : 0;
    }
    uint64_t est = (reclaimable_ws <= UINT64_MAX - avail_phys) ? (avail_phys + reclaimable_ws) : UINT64_MAX;
    if (total_phys > 0 && est > total_phys) {
        est = total_phys;
    }
    if (est > avail_pagefile) {
        est = avail_pagefile;
    }
    return est > uint64_t(INT64_MAX) ? INT64_MAX : int64_t(est);
}

// Total-RAM-aware default host RAM floor (in MiB) for Dynamic Tiered KV pinned host master:
// - >= 44 GiB (~48 GB physical RAM) hosts: keep the full 5,120 MiB (5 GiB) floor unchanged.
// - 16-32 GiB consumer hosts: scale to total_ram / 16 clamped to [1,536, 5,120] MiB
//   (32 GiB -> 2,048 MiB, 16-24 GiB -> 1,536 MiB) so a ~1.35 GiB Qwen4 cold tier composes cleanly
//   with PINHOST's 4 GiB headroom while still preventing host OOM.
// - Unknown total RAM (<= 0): fail conservative at 5,120 MiB.
static inline int64_t llama_kv_tier_default_host_floor_mib(int64_t total_ram_bytes) {
    constexpr int64_t kFloorHighMib = 5120;
    constexpr int64_t kFloorMinMib  = 1536;
    constexpr int64_t kLargeHost    = 44ll << 30;
    if (total_ram_bytes <= 0 || total_ram_bytes >= kLargeHost) {
        return kFloorHighMib;
    }
    const int64_t total_mib = total_ram_bytes >> 20;
    return std::max<int64_t>(kFloorMinMib, std::min<int64_t>(kFloorHighMib, total_mib / 16));
}

// GH #237: the eager pinned-host-master paths (explicit QSA --kv-gpu-tokens, LSA resident) used a hard 5 GiB
// free-RAM floor, which is stricter than the tiered Stage 2 floor above and made `--kv-tier off` unbootable on a
// 32 GiB host. Both now use ONE rule: LLAMA_KV_TIER_HOST_FLOOR_MIB if set (clamped to >= 1,024 MiB), else the
// total-RAM-scaled default above. Pure helper; `source_out` (optional) is 0 = scaled/default, 1 = env override.
static inline int64_t llama_kv_resident_host_floor_bytes(int64_t total_ram_bytes, int64_t env_override_mib, int * source_out = nullptr) {
    if (env_override_mib >= 0) {
        if (source_out) { *source_out = 1; }
        return std::max<int64_t>(1024, env_override_mib) << 20;
    }
    if (source_out) { *source_out = 0; }
    return llama_kv_tier_default_host_floor_mib(total_ram_bytes) << 20;
}

// Decide whether LLAMA_KV_TIER=auto should engage on a physical GPU device:
// - Engage when a sub-context GPU KV cap is active (e.g. QSA 32K GPU page cache at 262K ctx).
// - Otherwise engage ONLY when full requested KV bytes (body + exact rings) exceed available VRAM
//   headroom above the card's calibrated hard reserve + hysteresis (accounting for pending GPU model
//   weights during no_alloc fit). Stay off/inert when full KV already fits comfortably in VRAM.
static inline bool llama_kv_tier_auto_needed(
        int64_t full_kv_bytes,
        int64_t free_vram_bytes,
        int64_t pending_model_vram_bytes,
        int64_t total_vram_bytes,
        int64_t reserve_bytes,
        int64_t hysteresis_bytes,
        bool    headless,
        bool    has_sub_ctx_cap) {
    if (has_sub_ctx_cap) {
        return true;
    }
    if (full_kv_bytes <= 0 || free_vram_bytes < 0) {
        return false;
    }
    const int64_t eff_free = std::max<int64_t>(0, free_vram_bytes - std::max<int64_t>(0, pending_model_vram_bytes));
    const int64_t hard_res = std::max<int64_t>(llama_kv_tier_hard_reserve(total_vram_bytes, headless),
                                               std::max<int64_t>(0, reserve_bytes));
    const int64_t hyst     = std::max<int64_t>(0, hysteresis_bytes);
    const int64_t guard    = (hard_res <= INT64_MAX - hyst) ? (hard_res + hyst) : INT64_MAX;
    const int64_t avail_for_kv = std::max<int64_t>(0, eff_free - guard);
    return full_kv_bytes > avail_for_kv;
}

// Strongly-typed ceiling policy for llama_kv_tier_runtime::attach() (prevents trailing-bool ambiguity across merges).
enum class llama_kv_tier_ceiling_kind : uint8_t {
    auto_soft     = 0, // auto/default soft ceiling (e.g. QSA 32K default; relaxes on Stage 2 veto/failure)
    user_explicit = 1, // user-explicit --kv-gpu-tokens cap (hard ceiling even on Stage 2 veto/failure)
};

// Shared unit-aligned floor-vs-ceiling feasibility check (M1-R5):
// Returns true iff ceil(min_cells / unit_cells) <= floor(hot_ceiling_cells / unit_cells) (or ceiling <= 0).
static inline bool llama_kv_tier_ceiling_fits_floor(
        int64_t min_cells, int64_t hot_ceiling_cells, uint32_t unit_cells, int64_t total_units) {
    if (hot_ceiling_cells <= 0 || total_units <= 0) {
        return true;
    }
    const int64_t uc = std::max<int64_t>(1, int64_t(unit_cells));
    const int64_t mc = std::max<int64_t>(0, min_cells);
    const int64_t s_min_units = std::max<int64_t>(1, std::min(total_units, (mc + uc - 1) / uc));
    const int64_t max_allowed = std::min(total_units, hot_ceiling_cells / uc);
    return max_allowed >= s_min_units;
}

// Cap initial/reset Stage 1 boot groups to an optional explicit hot_ceiling_cells (M2-R4).
// Note: base_boot_groups == 0 means "all total_records" (matching map_groups(0) semantics).
static inline uint32_t llama_kv_tier_boot_groups_capped(
        uint32_t base_boot_groups, uint32_t total_records,
        uint32_t record_cells, int64_t hot_ceiling_cells) {
    if (total_records == 0) {
        return 0;
    }
    uint32_t g = (base_boot_groups > 0) ? std::min(base_boot_groups, total_records) : total_records;
    if (hot_ceiling_cells > 0 && record_cells > 0) {
        const int64_t ceil_groups = hot_ceiling_cells / int64_t(record_cells);
        const int64_t clamped_ceil = std::max<int64_t>(1, std::min<int64_t>(ceil_groups, int64_t(total_records)));
        g = std::min<uint32_t>(g, uint32_t(clamped_ceil));
    }
    return g;
}

// Compute exact physical record extent and projected needed groups for paged SJ-KVaRN (H1-R6 + M2-R6):
// - `sealed_out` = physical high-water mark `physical_hw` (never double-counts seq_cp() shared references!).
// - Mandatory demand pops `alloc_count` physical IDs from the back of `free_stack`.
// - When `exact_demand == false` (live batch prep), adds speculative lookahead up to 4 entries ONLY without
//   crossing `ceil_groups` (when `ceil_groups > 0` and mandatory demand itself fits within `ceil_groups`).
static inline void llama_kv_tier_project_paged_groups(
        uint32_t physical_hw,
        const std::vector<int32_t> & free_stack,
        uint32_t alloc_count,
        uint32_t min_groups_needed,
        bool exact_demand,
        uint32_t ceil_groups,
        uint32_t & sealed_out,
        uint32_t & need_out) {
    sealed_out = physical_hw;
    uint32_t mandatory = std::max(physical_hw, min_groups_needed);
    const size_t take_m = std::min<size_t>(alloc_count, free_stack.size());
    for (size_t i = free_stack.size() - take_m; i < free_stack.size(); ++i) {
        if (free_stack[i] >= 0) {
            mandatory = std::max(mandatory, uint32_t(free_stack[i]) + 1u);
        }
    }
    need_out = mandatory;
    if (!exact_demand) {
        const size_t take_s = std::min<size_t>(std::max<size_t>(alloc_count, 4u), free_stack.size());
        for (size_t i = free_stack.size() - take_s; i < free_stack.size() - take_m; ++i) {
            if (free_stack[i] >= 0) {
                const uint32_t cand = uint32_t(free_stack[i]) + 1u;
                if (ceil_groups == 0 || mandatory > ceil_groups || cand <= ceil_groups) {
                    need_out = std::max(need_out, cand);
                }
            }
        }
    }
}

// Multi-ubatch paged SJ-KVaRN projection (for `kv_tier_ub_headroom()`):
// Accounts for popping `alloc_count` mandatory records across earlier ubatches PLUS up to 4 additional
// speculative lookahead records evaluated by a subsequent ubatch or post-seal `kv_tier_evaluate_live()`.
static inline void llama_kv_tier_project_paged_groups_batch(
        uint32_t physical_hw,
        const std::vector<int32_t> & free_stack,
        uint32_t alloc_count,
        uint32_t ceil_groups,
        uint32_t & sealed_out,
        uint32_t & need_out) {
    sealed_out = physical_hw;
    uint32_t mandatory = physical_hw;
    const size_t take_m = std::min<size_t>(alloc_count, free_stack.size());
    for (size_t i = free_stack.size() - take_m; i < free_stack.size(); ++i) {
        if (free_stack[i] >= 0) {
            mandatory = std::max(mandatory, uint32_t(free_stack[i]) + 1u);
        }
    }
    need_out = mandatory;
    const size_t rem_free = free_stack.size() - take_m;
    const size_t look     = std::min<size_t>(4u, rem_free);
    for (size_t i = rem_free - look; i < rem_free; ++i) {
        if (free_stack[i] >= 0) {
            const uint32_t cand = uint32_t(free_stack[i]) + 1u;
            if (ceil_groups == 0 || mandatory > ceil_groups || cand <= ceil_groups) {
                need_out = std::max(need_out, cand);
            }
        }
    }
}

// Pure-function 3-stage controller input & output.
struct llama_kv_tier_step_in {
    uint32_t stage                       = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    bool     vmm_available               = true;
    bool     clear_requested             = false;
    bool     headless                    = false;

    // Physical card VRAM state
    int64_t  free_vram_bytes             = -1; // live ggml_backend_dev_memory free (< 0 = unknown)
    int64_t  total_vram_bytes            = 24576ll << 20;
    int64_t  baseline_free_bytes         = -1; // sampled post-compute free baseline
    int64_t  reserve_bytes               = 1024ll << 20;
    int64_t  pressure_span_bytes         = 1024ll << 20;
    int64_t  hysteresis_bytes            = 256ll << 20; // Stage 1 -> Stage 2 hysteresis above eff_reserve
    int64_t  next_vmm_growth_bytes       = 0;  // proactive next VMM page-map batch or new -np slot growth
    int64_t  logical_growth_bytes        = 0;  // R7-H1: logical seal growth rate (survives preallocated hot arena where VMM delta == 0!)
    int64_t  stage2_free_runway_bytes    = 0;  // R7-H1: total Stage 2 growth runway (headroom + preallocated unconsumed VMM slack)

    // Shared host RAM safety gate (accumulated across all cards on the host)
    int64_t  host_avail_bytes            = -1; // /proc/meminfo MemAvailable (-1 = unknown)
    int64_t  host_pinned_committed_bytes = 0;  // already-committed pinned bytes across all cards
    int64_t  host_floor_bytes            = 5ll << 30; // hard 5 GiB host RAM floor

    // Tiered KV geometry for this physical card
    int64_t  kv_size_cells               = 0;
    int64_t  n_kv_cells                  = 0;
    int64_t  n_sealed_records            = 0;
    int64_t  next_needed_records         = 0; // projected required records for the upcoming batch (M1-R3)
    int64_t  total_records               = 0;
    uint32_t record_cells                = 128;
    uint32_t unit_cells                  = 128;
    int64_t  record_bytes_total          = 0; // bytes of 1 record across all tiered layers on this card
    int64_t  unit_slot_bytes_total       = 0; // bytes of 1 hot unit slot across all tiered layers on this card
    int64_t  per_slot_meta_bytes_total   = 0; // per-slot GPU metadata across all tiered layers (tags/stamp/ref/imp16/miss)
    int64_t  fixed_meta_bytes_total      = 0; // fixed per-record metadata + tables across all tiered layers on this card
    int64_t  vmm_page_rounding_bytes     = 0; // per-layer 2 MiB VMM rounding overhead for hot slot pool
    int64_t  cutover_peak_extra_bytes    = 0; // meta_pool + stage_buf + head VMM growth coexisting during cutover
    int64_t  keep_bytes                  = 0; // llama_kv_tier_margin_floor
    int64_t  exact_pinned_host_bytes     = 0; // exact packed pinned host bytes (0 = derive from total_records * record_bytes_total)
    int64_t  stage_unit_bytes            = 0; // bytes of 1 unit in shared stage (1 layer)
    int64_t  stage_copies                = 1; // 1 or 2 (double-buffered shared stage)
    int64_t  stage_max_units             = 4096;
    int64_t  vmm_mapped_bytes            = 0; // currently mapped VMM bytes on this card
    uint32_t current_active_slots        = 0; // live Stage 3 active hot slots per layer (for M1 policy preservation)
    uint32_t n_layers                    = 1; // tiered layers on this physical card (for R4-H4 page-aligned shrink)
    int64_t  vmm_page_bytes              = 2ll << 20; // physical VMM page granularity (2 MiB)
    bool     in_place_codec              = false; // true for 128-cell low-bit (seals go directly to host_dev in Stage 2)
    bool     late_cutover                = false; // LLAMA_KV_TIER_LATE_CUTOVER: leave Stage 1 only when its next step no longer fits
    int64_t  late_peak_bytes             = 0; // late cutover: memory the move itself takes, planned a growth step ahead

    // Sparsity / floor / multi-user policy
    int64_t  sinks_cells                 = 128;
    int64_t  window_cells                = 8192;
    int64_t  keep_floor_cells            = 51072; // hard 51,072-cell floor (LLAMA_KV_TIER_FLOOR_CELLS)
    int64_t  keep_cur_cells              = 0;     // current LSA/QSA sparse keep cells (0 = keep_floor_cells)
    int64_t  hot_ceiling_cells           = 0;     // optional ceiling override (e.g., QSA --kv-gpu-tokens minus sink+tail)
    bool     has_hot_ceiling             = false; // R4-H2: true when a hot ceiling was configured (distinguishes <=0 exhausted from unlimited)
    bool     hot_ceiling_explicit        = true;  // GH #233: true iff user explicitly set --kv-gpu-tokens (false = auto/default soft ceiling)
    bool     explicit_full_gpu_kv        = false; // GH #230: true when --kv-gpu-tokens >= n_ctx explicitly requests full-VRAM KV residency
    uint32_t n_active_streams            = 1;     // drives protect = max(1, n_active_streams)

    // Stage 2 evacuation progress
    int64_t  quantum_bytes               = 32ll << 20; // default 32 MiB/step D2H quantum
    int64_t  evac_remaining_bytes        = 0;
};

struct llama_kv_tier_step_out {
    uint32_t    next_stage          = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    uint32_t    action              = LLAMA_KV_TIER_ACT_NONE;
    uint32_t    target_hot_units    = 0;     // S_target per layer (in unit_cells)
    int64_t     target_hot_cells    = 0;     // target_hot_units * unit_cells
    uint32_t    stage_units         = 0;     // shared on-card staging units (0 if not needed)
    uint32_t    protect             = 1;     // max(1, n_active_streams)
    bool        enable_admit_2hit   = false; // auto-enabled when S_target < 1.25 * one_step_read_set
    bool        host_ram_vetoed     = false; // true when < 5 GiB host floor (or unknown RAM) blocks pinned alloc
    bool        urgent_evac         = false; // true when headroom < eff_reserve/2 or repacked growth cannot fit
    bool        floor_clamped       = false; // true when S_target hit the 51,072-cell floor
    bool        budget_infeasible   = false; // true when physical VRAM cannot hold even the hard floor
    int64_t     budget_cells        = 0;     // cells the VRAM budget of a Stage 1 -> 2 cutover would hold
    int64_t     slot_budget_bytes   = 0;     // VRAM of that budget for the hot slots (with their metadata), the stage and probation
    int64_t     evac_quantum_bytes  = 0;     // D2H bytes to evacuate this step
    int64_t     eff_reserve_bytes   = 0;     // calibrated VRAM reserve floor
    int64_t     planned_pinned_bytes = 0;    // total_records * record_bytes_total
    std::string why;
};

// Shared Stage 1 logical growth calculation used by BOTH `llama_kv_tier_runtime::evaluate()` and
// `llama_kv_tier_runtime::ub_headroom_bytes()` so proactive runway inputs stay 100% identical!
static inline int64_t llama_kv_tier_stage1_logical_growth(
        uint32_t n_sealed_records,
        uint32_t last_sealed_recs,
        uint32_t clamped_need,
        int64_t  rec_bytes_total,
        int64_t  next_growth_bytes) {
    const uint32_t delta_sealed = (n_sealed_records > last_sealed_recs) ? (n_sealed_records - last_sealed_recs) : 0u;
    const uint32_t pending_recs = (clamped_need > n_sealed_records) ? (clamped_need - n_sealed_records) : 0u;
    const uint32_t logical_recs = std::max(delta_sealed, pending_recs);
    const int64_t  logical_bytes = (rec_bytes_total > 0 && int64_t(logical_recs) <= INT64_MAX / rec_bytes_total)
            ? (int64_t(logical_recs) * rec_bytes_total)
            : (logical_recs > 0 ? INT64_MAX : 0);
    return std::max<int64_t>(logical_bytes, std::max<int64_t>(0, next_growth_bytes));
}

// Pure-function per-stream pending token allocator for `llama_kv_cache::kv_tier_ub_headroom()`:
// Maps per-seq_id batch token counts onto physical KV streams (skipping inactive streams with 0 tokens),
// or assigns fallback `pending_tokens` to ONLY the single stream with the largest live `stream_n` (never all streams!).
static inline std::vector<uint32_t> llama_kv_tier_stream_pending_tokens(
        uint32_t                        n_stream,
        const std::vector<uint32_t>   & seq_to_stream,
        const std::vector<uint32_t>   & stream_n,
        uint32_t                        pending_tokens,
        const uint32_t                * seq_pending,
        size_t                          n_seq_pending) {
    std::vector<uint32_t> out(n_stream, 0u);
    if (n_stream == 0) {
        return out;
    }
    if (seq_pending != nullptr && n_seq_pending > 0) {
        for (size_t sid = 0; sid < n_seq_pending && sid < seq_to_stream.size(); ++sid) {
            if (seq_pending[sid] == 0) {
                continue;
            }
            const uint32_t s = seq_to_stream[sid];
            if (s < n_stream) {
                out[s] = (seq_pending[sid] > UINT32_MAX - out[s]) ? UINT32_MAX : (out[s] + seq_pending[sid]);
            }
        }
        return out;
    }
    if (pending_tokens > 0) {
        uint32_t best_s = 0;
        uint32_t best_n = 0;
        for (uint32_t s = 0; s < n_stream && s < stream_n.size(); ++s) {
            if (stream_n[s] > best_n) {
                best_n = stream_n[s];
                best_s = s;
            }
        }
        out[best_s] = pending_tokens;
    }
    return out;
}

// Split-independent upper bound on SJ-KVaRN sealed boundary B after processing `rem` tokens on one stream
// starting at `pos_start` (shared by `llama_kv_cache::kv_tier_ub_headroom()` and unit tests):
// Valid for EVERY ubatch partition (split_simple, split_equal, split_seq, allow_seq_gap, n_keep_tail,
// rsplit, ragged verify, and split_pos_grid): every ubatch has nt >= 1, so its starting position satisfies
// pos0 <= pos_start + rem - 1. Because G(pos0) and target(G) in sj_kvarn_step_seal() are monotonically
// non-decreasing in pos0, evaluating at last_pos = pos_start + rem - 1 bounds B_out across ALL splits
// (and is exact to the cell on 1-token decode where pos0 == pos_start == last_pos).
static inline uint32_t llama_kv_tier_max_seal_B(
        uint32_t B_in,
        bool     draining_in,
        uint32_t pos_start,
        uint32_t rem,
        uint32_t sink,
        uint32_t tail,
        uint32_t tail_max,
        uint32_t group,
        uint32_t split_grid) {
    if (rem == 0 || group == 0) {
        return B_in;
    }
    const uint32_t last_pos = (rem - 1u > UINT32_MAX - pos_start) ? UINT32_MAX : (pos_start + (rem - 1u));
    const uint32_t G_max    = (split_grid > 0) ? (last_pos - last_pos % split_grid) : last_pos;
    const bool due_max      = (tail_max == 0) || draining_in || (G_max > B_in && (G_max - B_in) >= tail_max);
    const uint32_t min_seal = (tail > UINT32_MAX - sink) ? UINT32_MAX : (sink + tail);
    if (!due_max || G_max <= min_seal) {
        return B_in;
    }
    const uint32_t target = sink + group * ((G_max - min_seal) / group);
    return std::max(B_in, target);
}

// Pure-function Dynamic Tiered KV headroom requirements for dynamic prompt ubatch sizing (`ub_fit_rows`):
// ensures promoted prompt ubatches (rows > floor) never force an active Stage 1 full-VRAM KV cache into
// Stage 2/3 host-RAM spill (or shrink a Stage 3 hot pool).
struct llama_kv_tier_ub_headroom_in {
    uint32_t stage                    = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    bool     headless                 = false;
    bool     in_place_codec           = false;
    int64_t  total_vram_bytes         = 24576ll << 20;
    int64_t  baseline_free_bytes      = -1;
    int64_t  reserve_bytes            = 1024ll << 20;
    int64_t  pressure_span_bytes      = 1024ll << 20;
    int64_t  hysteresis_bytes         = 256ll << 20;
    int64_t  total_records            = 0;
    int64_t  n_sealed_records         = 0;
    uint32_t record_cells             = 128;
    int64_t  record_bytes_total       = 0;
    uint32_t n_layers                 = 1;
    int64_t  vmm_page_bytes           = 2ll << 20;
    int64_t  vmm_mapped_bytes         = 0;
    int64_t  vmm_page_rounding_bytes  = 0;
    int64_t  cutover_peak_extra_bytes = 0;
    int64_t  next_vmm_growth_bytes    = 0; // actual VMM page delta for upcoming batch (from est_fn)
    int64_t  projected_growth_bytes   = 0; // max(next_vmm_growth_bytes, logical_growth_bytes) for upcoming batch
    int64_t  quantum_bytes            = 32ll << 20;
    int64_t  hot_ceiling_cells        = 0;
    bool     has_hot_ceiling          = false;
    bool     explicit_full_gpu_kv     = false;
    int64_t  keep_bytes               = 0; // llama_kv_tier_margin_floor
    bool     late_cutover             = false; // as in llama_kv_tier_step_in; the peak above is late_peak_bytes then
};

struct llama_kv_tier_ub_headroom_out {
    int64_t eff_reserve_bytes          = 0;
    int64_t max_remaining_vmm_bytes    = 0;
    int64_t proactive_slack_bytes      = 0; // next_vmm_growth + cutover_peak_extra + repacked_runway (Stage 1)
    int64_t min_headroom_bytes         = 0; // minimum free VRAM to avoid reactive/proactive cutover (Stage 1) or shrink (Stage 3)
    int64_t full_stage1_headroom_bytes = 0; // free VRAM needed so Stage 1 holds 100% of KV without proactive cutover (0 if N/A)
};

static inline llama_kv_tier_ub_headroom_out llama_kv_tier_ub_headroom(const llama_kv_tier_ub_headroom_in & in) {
    auto sat_add = [](int64_t a, int64_t b) -> int64_t {
        if (a <= 0) { return std::max<int64_t>(0, b); }
        if (b <= 0) { return a; }
        return b > INT64_MAX - a ? INT64_MAX : (a + b);
    };
    llama_kv_tier_ub_headroom_out out;
    int64_t eff_reserve = 0, eff_span = 0;
    llama_kv_tier_vram_band(in.reserve_bytes, in.pressure_span_bytes, in.baseline_free_bytes,
            in.total_vram_bytes, in.headless, &eff_reserve, &eff_span);
    const int64_t rec_c_pre  = std::max<int64_t>(1, int64_t(in.record_cells));
    const int64_t kv_cap_pre = std::max<int64_t>(0, in.total_records) * rec_c_pre;
    const bool    full_gpu_req = in.explicit_full_gpu_kv ||
            (in.has_hot_ceiling && kv_cap_pre > 0 && in.hot_ceiling_cells >= kv_cap_pre);
    int64_t eff_hyst = std::max<int64_t>(0, in.hysteresis_bytes);
    llama_kv_tier_calibrate_triggers(eff_reserve, eff_hyst, in.baseline_free_bytes, full_gpu_req,
            &eff_reserve, &eff_hyst, in.keep_bytes);
    out.eff_reserve_bytes = eff_reserve;

    if (in.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
        const int64_t s2_growth = (in.stage == LLAMA_KV_TIER_STAGE2_CUTOVER && !in.in_place_codec)
                ? std::max<int64_t>(0, in.next_vmm_growth_bytes)
                : 0;
        out.proactive_slack_bytes      = s2_growth;
        out.min_headroom_bytes         = sat_add(eff_reserve, s2_growth);
        out.full_stage1_headroom_bytes = 0;
        return out;
    }

    const int64_t hyst    = eff_hyst;
    const int64_t peak    = std::max<int64_t>(0, in.cutover_peak_extra_bytes);
    const int64_t n_l_s1  = std::max<int64_t>(1, int64_t(in.n_layers));
    const int64_t page_s1 = std::max<int64_t>(1, in.vmm_page_bytes);
    const int64_t rec_c   = std::max<int64_t>(1, int64_t(in.record_cells));
    const bool    ceiling_caps_stage1 = (in.has_hot_ceiling || in.hot_ceiling_cells != 0) &&
            (in.hot_ceiling_cells <= 0 || in.total_records > in.hot_ceiling_cells / rec_c);

    const int64_t next_vmm    = std::max<int64_t>(0, in.next_vmm_growth_bytes);
    const int64_t eff_growth  = std::max<int64_t>(next_vmm, std::max<int64_t>(0, in.projected_growth_bytes));
    int64_t raw_remaining_vmm = INT64_MAX;
    bool    rem_valid         = false;
    if (in.total_records > 0 && in.record_bytes_total > 0 &&
            in.total_records <= INT64_MAX / in.record_bytes_total &&
            n_l_s1 <= INT64_MAX / page_s1) {
        const int64_t raw_total   = in.total_records * in.record_bytes_total;
        const int64_t vmm_round_0 = std::max<int64_t>(0, in.vmm_page_rounding_bytes);
        const int64_t page_pad    = n_l_s1 * page_s1;
        if (vmm_round_0 <= INT64_MAX - raw_total &&
                page_pad <= INT64_MAX - (raw_total + vmm_round_0)) {
            const int64_t total_upper = raw_total + vmm_round_0 + page_pad;
            const int64_t rem = std::max<int64_t>(0, total_upper - std::max<int64_t>(0, in.vmm_mapped_bytes));
            raw_remaining_vmm = std::max<int64_t>(next_vmm, rem);
            rem_valid         = true;
        }
    }
    const bool    has_full_stage1   = !ceiling_caps_stage1 && rem_valid;
    const int64_t max_remaining_vmm = has_full_stage1 ? raw_remaining_vmm : 0;

    // Exact 1:1 mirror of llama_kv_tier_step() Stage 1 proactive_growth / proactive_peak:
    // repacked_runway applies ONLY when !in_place_codec && n_sealed_records > 0 && eff_growth > 0!
    int64_t repacked_runway = 0;
    if (!in.late_cutover && !in.in_place_codec && in.n_sealed_records > 0 && eff_growth > 0) {
        constexpr int64_t k_max_nonurgent_quantum = 256ll << 20;
        const int64_t base_quantum = std::min<int64_t>(k_max_nonurgent_quantum, std::max<int64_t>(1ll << 20, in.quantum_bytes));
        const int64_t s1_pace_target = (eff_growth > (64ll << 20))
                ? k_max_nonurgent_quantum
                : std::min<int64_t>(k_max_nonurgent_quantum, std::max<int64_t>(base_quantum, 128ll << 20));
        const int64_t eff_drain = (eff_growth < s1_pace_target)
                ? (s1_pace_target - eff_growth)
                : s1_pace_target;
        const int64_t rec_b = std::max<int64_t>(1, in.record_bytes_total);
        int64_t growth_during_drain = INT64_MAX / 4;
        if (in.n_sealed_records <= INT64_MAX / rec_b) {
            const int64_t sealed_bytes   = in.n_sealed_records * rec_b;
            const int64_t steps_to_drain = (sealed_bytes + eff_drain - 1) / eff_drain;
            growth_during_drain = (steps_to_drain > 0 && eff_growth <= INT64_MAX / steps_to_drain)
                    ? (steps_to_drain * eff_growth)
                    : (INT64_MAX / 4);
        }
        const int64_t g4 = eff_growth <= INT64_MAX / 4 ? (eff_growth * 4) : (INT64_MAX / 4);
        const int64_t raw_runway = std::max<int64_t>(g4, std::max<int64_t>(256ll << 20, growth_during_drain));
        repacked_runway = rem_valid ? std::min<int64_t>(raw_runway, raw_remaining_vmm) : raw_runway;
    }
    // With the late cutover Stage 1 asks for its next step and the room of the move (stage1_step_fits in
    // llama_kv_tier_step), never for more than the rest of the cache: large prompt batches run until the cache needs their
    // room, then the ladder steps down, and cells move last.
    const int64_t proactive_slack = in.late_cutover ? sat_add(next_vmm, peak) : (eff_growth > 0)
            ? sat_add(sat_add(next_vmm, peak), repacked_runway)
            : peak;

    out.max_remaining_vmm_bytes    = max_remaining_vmm;
    out.proactive_slack_bytes      = proactive_slack;
    out.min_headroom_bytes         = sat_add(eff_reserve, std::max(hyst, proactive_slack));
    out.full_stage1_headroom_bytes = has_full_stage1
            ? sat_add(eff_reserve, std::max(hyst, max_remaining_vmm))
            : 0;
    if (in.late_cutover && has_full_stage1) {
        out.min_headroom_bytes = std::min(out.min_headroom_bytes, out.full_stage1_headroom_bytes);
    }
    return out;
}

// Production Stage 1/2/3 batch headroom evaluator (shared by llama_kv_tier_runtime::ub_headroom_bytes()
// and unit tests):
// - Uses actual `cur_sealed` (never clamps upward to stale `last_sealed_recs` after Stage 1 suffix truncation).
// - Covers pre-seal, EVERY intermediate ubatch, and post-seal evaluate() calls in closed form:
//   `repacked_runway(s, g)` is non-decreasing in `s` and piecewise-increasing in `g` on `(0, 64 MiB]`,
//   `(64 MiB, 256 MiB)`, and `[256 MiB, inf)`, so evaluating at `max_g` plus the two pacing knees
//   (`64 MiB` when `max_g > 64 MiB`, and `256 MiB - 1` when `max_g >= 256 MiB`) gives an exact upper bound
//   across all possible intermediate ubatch states.
// - Includes post-growth reactive hysteresis (`next_vmm_growth + hyst`) in both `min_headroom_bytes` and
//   `full_stage1_headroom_bytes` so mapping `next_vmm_growth` never leaves free headroom below `hyst`.
static inline llama_kv_tier_ub_headroom_out llama_kv_tier_ub_headroom_batch(
        const llama_kv_tier_ub_headroom_in & base_in,
        uint32_t cur_sealed,
        uint32_t proj_sealed,
        uint32_t last_sealed_recs,
        uint32_t clamped_need,
        int64_t  s2_growth_rate) {
    const int64_t next_g = std::max<int64_t>(0, base_in.next_vmm_growth_bytes);
    const int64_t rec_b  = std::max<int64_t>(0, base_in.record_bytes_total);
    int64_t base_res = 0, base_span = 0;
    llama_kv_tier_vram_band(base_in.reserve_bytes, base_in.pressure_span_bytes, base_in.baseline_free_bytes,
            base_in.total_vram_bytes, base_in.headless, &base_res, &base_span);
    const int64_t rec_c_b  = std::max<int64_t>(1, int64_t(base_in.record_cells));
    const int64_t kv_cap_b = std::max<int64_t>(0, base_in.total_records) * rec_c_b;
    const bool    full_gpu_b = base_in.explicit_full_gpu_kv ||
            (base_in.has_hot_ceiling && kv_cap_b > 0 && base_in.hot_ceiling_cells >= kv_cap_b);
    int64_t hyst = std::max<int64_t>(0, base_in.hysteresis_bytes);
    llama_kv_tier_calibrate_triggers(base_res, hyst, base_in.baseline_free_bytes, full_gpu_b,
            &base_res, &hyst, base_in.keep_bytes);
    auto sat_add = [](int64_t a, int64_t b) -> int64_t {
        if (a <= 0) { return std::max<int64_t>(0, b); }
        if (b <= 0) { return a; }
        return a > INT64_MAX - b ? INT64_MAX : (a + b);
    };

    const int64_t pre_logical = llama_kv_tier_stage1_logical_growth(
            cur_sealed, last_sealed_recs, clamped_need, rec_b, next_g);
    const int64_t post_logical_from_cur = llama_kv_tier_stage1_logical_growth(
            proj_sealed, cur_sealed, clamped_need, rec_b, 0);
    const int64_t post_logical_from_last = llama_kv_tier_stage1_logical_growth(
            proj_sealed, last_sealed_recs, clamped_need, rec_b, 0);

    llama_kv_tier_ub_headroom_in in_pre = base_in;
    in_pre.n_sealed_records       = int64_t(cur_sealed);
    in_pre.projected_growth_bytes = (base_in.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM)
            ? pre_logical
            : std::max<int64_t>(pre_logical, s2_growth_rate);
    llama_kv_tier_ub_headroom_out out = llama_kv_tier_ub_headroom(in_pre);

    if (base_in.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
        const int64_t post_growth_hyst = sat_add(next_g, hyst);
        auto merge_cand = [&](uint32_t sealed_recs, int64_t growth_g, int64_t mapped_b, int64_t next_vmm_g, int64_t vmm_offset) {
            llama_kv_tier_ub_headroom_in st_in = base_in;
            st_in.n_sealed_records       = int64_t(sealed_recs);
            st_in.vmm_mapped_bytes       = mapped_b;
            st_in.next_vmm_growth_bytes  = next_vmm_g;
            st_in.projected_growth_bytes = growth_g;
            const llama_kv_tier_ub_headroom_out cand = llama_kv_tier_ub_headroom(st_in);
            out.eff_reserve_bytes     = std::max(out.eff_reserve_bytes, cand.eff_reserve_bytes);
            out.proactive_slack_bytes = std::max(
                    out.proactive_slack_bytes,
                    sat_add(vmm_offset, cand.proactive_slack_bytes));
        };

        const int64_t post_mapped = sat_add(std::max<int64_t>(0, base_in.vmm_mapped_bytes), next_g);
        merge_cand(proj_sealed, post_logical_from_cur, post_mapped, 0, next_g);
        if (last_sealed_recs != cur_sealed) {
            merge_cand(proj_sealed, post_logical_from_last, post_mapped, 0, next_g);
        }

        constexpr int64_t k_pace_knee1 = 64ll << 20;
        constexpr int64_t k_pace_knee2 = (256ll << 20) - 1;
        const int64_t max_g = std::max(pre_logical, std::max(post_logical_from_cur, post_logical_from_last));
        if (proj_sealed > 0 && max_g > 0) {
            merge_cand(proj_sealed, max_g, base_in.vmm_mapped_bytes, 0, next_g);
            if (max_g > k_pace_knee1) {
                merge_cand(proj_sealed, k_pace_knee1, base_in.vmm_mapped_bytes, 0, next_g);
            }
            if (max_g > k_pace_knee2) {
                merge_cand(proj_sealed, k_pace_knee2, base_in.vmm_mapped_bytes, 0, next_g);
            }
        }

        out.min_headroom_bytes = sat_add(out.eff_reserve_bytes,
                std::max(post_growth_hyst, out.proactive_slack_bytes));
        if (out.full_stage1_headroom_bytes > 0) {
            out.full_stage1_headroom_bytes = sat_add(out.eff_reserve_bytes,
                    std::max(post_growth_hyst, out.max_remaining_vmm_bytes));
            if (base_in.late_cutover) {
                out.min_headroom_bytes = std::min(out.min_headroom_bytes, out.full_stage1_headroom_bytes);
            }
        }
    }
    return out;
}

// Per-device mixed-stage aggregator (shared by llama_kv_tier_runtime::ub_headroom_bytes() and unit tests):
// Combines simultaneous Stage 1, repacked Stage 2, and Stage 3 entries on one physical card into
// `full_stage1_bytes`, `min_headroom_bytes`, and `stage1_active`.
struct llama_kv_tier_ub_dev_entry {
    uint32_t stage              = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
    bool     in_place_codec     = false;
    int64_t  next_growth_bytes  = 0;
    llama_kv_tier_ub_headroom_out out;
};

static inline void llama_kv_tier_ub_headroom_aggregate(
        const llama_kv_tier_ub_dev_entry * entries,
        size_t                             n_entries,
        int64_t                            hysteresis_bytes,
        size_t                           * full_stage1_out,
        size_t                           * min_headroom_out,
        bool                             * stage1_active_out) {
    auto sat_add = [](int64_t a, int64_t b) -> int64_t {
        if (a <= 0) { return std::max<int64_t>(0, b); }
        if (b <= 0) { return a; }
        return b > INT64_MAX - a ? INT64_MAX : (a + b);
    };
    bool    any_stage1               = false;
    bool    any_stage1_full          = false;
    bool    any_stage1_unbounded_cap = false;
    int64_t max_eff_reserve          = 0;
    int64_t sum_rem_vmm              = 0;
    int64_t sum_peak_extra           = 0;
    int64_t sum_next_growth          = 0;
    int64_t sum_s2_growth            = 0;

    for (size_t i = 0; i < n_entries; ++i) {
        const auto & e = entries[i];
        max_eff_reserve = std::max(max_eff_reserve, e.out.eff_reserve_bytes);
        if (e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
            any_stage1      = true;
            sum_next_growth = sat_add(sum_next_growth, std::max<int64_t>(0, e.next_growth_bytes));
            sum_peak_extra  = sat_add(sum_peak_extra, e.out.proactive_slack_bytes);
            if (e.out.full_stage1_headroom_bytes > 0) {
                any_stage1_full = true;
                sum_rem_vmm     = sat_add(sum_rem_vmm, e.out.max_remaining_vmm_bytes);
            } else {
                any_stage1_unbounded_cap = true;
            }
        } else if (e.stage == LLAMA_KV_TIER_STAGE2_CUTOVER && !e.in_place_codec) {
            sum_s2_growth = sat_add(sum_s2_growth, e.out.proactive_slack_bytes);
        }
    }

    const int64_t hyst_bytes       = std::max<int64_t>(0, hysteresis_bytes);
    const int64_t post_growth_hyst = sat_add(sat_add(sum_next_growth, sum_s2_growth), hyst_bytes);
    int64_t min_h  = sat_add(max_eff_reserve, sum_s2_growth);
    int64_t full_h = 0;
    if (any_stage1) {
        min_h = sat_add(max_eff_reserve,
                std::max(post_growth_hyst, sat_add(sum_peak_extra, sum_s2_growth)));
        if (any_stage1_full && !any_stage1_unbounded_cap) {
            full_h = sat_add(max_eff_reserve,
                    std::max(post_growth_hyst, sat_add(sum_rem_vmm, sum_s2_growth)));
        }
    }
    if (full_stage1_out)   { *full_stage1_out   = full_h > 0 ? size_t(full_h) : 0; }
    if (min_headroom_out)  { *min_headroom_out  = min_h  > 0 ? size_t(min_h)  : 0; }
    if (stage1_active_out) { *stage1_active_out = any_stage1; }
}

// The part of the card the tier never sees (llama_kv_tier_keep_extra), added for a caller that compares with the whole card. A zero
// full_stage1 says that no cache has to stay whole on this card (a ceiling below the context, cells already in host memory): it stays zero,
// or llama_kv_tier_ub_select_headroom() takes the extra part alone for all the room the cache needs.
static inline void llama_kv_tier_ub_headroom_add(size_t extra_bytes, size_t * full_stage1, size_t * min_headroom) {
    if (full_stage1 && *full_stage1 > 0) { *full_stage1  += extra_bytes; }
    if (min_headroom)                    { *min_headroom += extra_bytes; }
}

// Pure-function post-margin fit headroom for optional boot promotions (e.g. 24ink ub 2048, GDN copy snapshots)
// when Dynamic Tiered KV maps only initial boot pages during no_alloc fit:
// - If full Stage 1 KV fits within the fit margin (`boot_free - unmapped_full_kv >= margin`),
//   deduct all `unmapped_full_kv` so optional promotions never sacrifice 100% GPU KV.
// - If the configured context genuinely exceeds VRAM even at fit's boot reserve (e.g. 1M ctx on 24 GB),
//   deduct at most the Stage 2 floor/cutover reserve (`min(unmapped_full_kv, floor_growth_reserve)`)
//   so genuinely tiered contexts keep their promoted ub ceiling and rely on runtime ub_fit_rows step-down.
static inline size_t llama_kv_tier_fit_headroom(
        size_t boot_free_bytes,
        size_t margin_bytes,
        size_t unmapped_full_kv_bytes,
        size_t floor_growth_reserve_bytes = (size_t(1024) << 20)) {
    if (boot_free_bytes <= margin_bytes) {
        return 0;
    }
    const size_t raw_past_margin = boot_free_bytes - margin_bytes;
    if (unmapped_full_kv_bytes == 0) {
        return raw_past_margin;
    }
    if (unmapped_full_kv_bytes <= raw_past_margin) {
        return raw_past_margin - unmapped_full_kv_bytes;
    }
    const size_t tier_deduct = std::min(unmapped_full_kv_bytes, floor_growth_reserve_bytes);
    return raw_past_margin > tier_deduct ? (raw_past_margin - tier_deduct) : 0;
}

// fork (KVMU27): a shared elastic KV pool stepped down to a boot share (< 100%) can only grow back into memory some
// lender gives it. A dense model has no lender (no expert cache, no KV-tail loan with several slots), so the unmapped
// part of the pool is memory the card does not have: the context it would serve is never reachable. Only a model
// with experts can lend the unmapped pool to its expert cache and take it back.
static inline bool llama_kv_pool_share_can_regrow(uint32_t n_expert) {
    return n_expert > 0;
}

// Context (cells) at which the pool fits in full with the margin, from the surplus (free after the fit minus the
// margin, bytes; negative = over) measured at two contexts c_lo < c_hi with the pool mapped at 100%. Memory is linear
// in the context apart from small steps, so the zero of the line is the answer; the caller measures it again and steps
// down (llama_kv_pool_ctx_step_down). Returns 0 when even c_lo is over.
static inline uint32_t llama_kv_pool_ctx_from_surplus(uint32_t c_lo, int64_t s_lo, uint32_t c_hi, int64_t s_hi, uint32_t align) {
    if (align == 0) { align = 1; }
    if (c_hi <= c_lo || s_lo < 0) { return 0; }
    uint64_t c = c_hi;
    if (s_hi < 0) {
        const double frac = (double) s_lo / (double) (s_lo - s_hi); // in (0, 1]
        c = (uint64_t) c_lo + (uint64_t) ((double) (c_hi - c_lo) * frac);
    }
    c = (c / align) * align;
    return c < c_lo ? c_lo : (uint32_t) c;
}

// one verification step down: 2% (at least one align step), kept on the align grid; never below lo
static inline uint32_t llama_kv_pool_ctx_step_down(uint32_t c, uint32_t lo, uint32_t align) {
    if (align == 0) { align = 1; }
    const uint32_t d = std::max<uint32_t>(align, (uint32_t) (((uint64_t) c / 50u / align) * align));
    return c > lo + d ? c - d : lo;
}

// fork (KVMU27): the margin the whole shared pool must keep, in the fit's units. The preset target counts the line from
// the card total (free target = line - (total - free)), runtime keeps the line from the free memory the process sees, so
// the difference is added back; `extra` is what is allocated after the fit and is not in its measurement.
static inline int64_t llama_kv_pool_margin(int64_t margin, int64_t total, int64_t free, bool preset_total_margin, int64_t extra) {
    const int64_t gap = preset_total_margin && total > free ? total - free : 0;
    return margin + gap + (extra > 0 ? extra : 0);
}

// prompt-buffer budget (ub_fit_rows) with the pool's still unmapped promise held back
static inline size_t llama_kv_pool_ub_avail(size_t avail, size_t pool_unmapped) {
    return avail > pool_unmapped ? avail - pool_unmapped : 0;
}

struct llama_kv_tier_ub_select_out {
    size_t tier_headroom_bytes = 0;
    bool   protect_full_stage1 = false;
};

// Pure-function rung headroom selector for `llama_context::ub_fit_rows()` (rows > floor):
// Separates actual floor Stage 1 feasibility (`floor_compute + max(base_headroom, full_stage1_req) <= avail`,
// WITHOUT adding promotion_cushion) from the promotion cushion applied to promoted rungs (`rows > floor`),
// eliminating any cliff where floor stays Stage 1 while a promoted rung drops to `min_headroom_req` and spills.
static inline llama_kv_tier_ub_select_out llama_kv_tier_ub_select_headroom(
        size_t full_stage1_req,
        size_t min_headroom_req,
        size_t promotion_cushion,
        size_t base_headroom,
        size_t floor_compute_bytes,
        size_t floor_extra_bytes,
        size_t avail_bytes,
        bool   have_floor_measure) {
    auto sat_add = [](size_t a, size_t b) -> size_t {
        return a > SIZE_MAX - b ? SIZE_MAX : (a + b);
    };
    llama_kv_tier_ub_select_out out;
    const size_t min_need  = min_headroom_req > 0 ? sat_add(min_headroom_req, promotion_cushion) : 0;
    const size_t full_need = full_stage1_req  > 0 ? sat_add(full_stage1_req,  promotion_cushion) : 0;
    out.tier_headroom_bytes = min_need;
    if (full_stage1_req > 0 && have_floor_measure) {
        const size_t floor_guard = sat_add(std::max(base_headroom, full_stage1_req), floor_extra_bytes);
        const size_t floor_need  = sat_add(floor_compute_bytes, floor_guard);
        if (floor_need <= avail_bytes) {
            out.protect_full_stage1 = true;
            // When full Stage 1 KV fits, llama_kv_tier_step() suppresses proactive_growth/proactive_peak,
            // so promoted rungs only need full_stage1_req + promotion_cushion (never extra proactive slack).
            out.tier_headroom_bytes = full_need;
        }
    }
    return out;
}

// Pure-function revalidation check for an existing promoted reserve or memo (`rows > fit_floor`):
// Returns true iff live free VRAM on a card has dropped below the active Dynamic Tiered KV guard + cushion,
// requiring `ub_fit_rows()` to re-evaluate and step down before KV-TIER spills to host RAM or shrinks Stage 3.
static inline bool llama_kv_tier_ub_should_revalidate(
        size_t free_vram_bytes,
        size_t full_stage1_req,
        size_t min_headroom_req,
        bool   stage1_active,
        bool   protect_full_stage1,
        size_t promotion_cushion) {
    // When protect_full_stage1 is true and full_stage1_req > 0, full_cache_fits_stage1 suppresses
    // proactive_growth/proactive_peak in llama_kv_tier_step(), so full_stage1_req is the exact guard.
    const size_t guard = (stage1_active && protect_full_stage1 && full_stage1_req > 0)
            ? full_stage1_req
            : min_headroom_req;
    if (guard == 0) {
        return false;
    }
    const size_t guard_pad = guard > SIZE_MAX - promotion_cushion
            ? SIZE_MAX : (guard + promotion_cushion);
    return free_vram_bytes < guard_pad;
}

// Pure-function KV-tail loan eligibility for ub_fit_rows(): requires exactly one physical non-Meta GPU
// (guards against single-GPU tensor-split Meta where n_gpu == 1 but gpu_idx == SIZE_MAX).
static inline bool llama_kv_tier_ub_can_loan_gpu(int n_gpu, size_t gpu_idx) {
    return n_gpu == 1 && gpu_idx != SIZE_MAX;
}

// Pure-function per-card pressure evaluator used by llama_context::kv_tier_ub_pressure() and unit tests:
// checks each physical GPU against its own membership in `protect_full_devs` (no cross-card global OR).
struct llama_kv_tier_ub_card_state {
    const void * dev              = nullptr;
    size_t       free_vram_bytes  = 0;
    size_t       full_stage1_req  = 0;
    size_t       min_headroom_req = 0;
    bool         stage1_active    = false;
};

template <typename DevPtrT>
static inline bool llama_kv_tier_ub_any_card_pressure(
        const std::vector<llama_kv_tier_ub_card_state> & cards,
        const std::vector<DevPtrT> & protect_full_devs,
        size_t promotion_cushion) {
    for (const auto & c : cards) {
        bool protect_full = false;
        for (const auto & pd : protect_full_devs) {
            if (static_cast<const void *>(pd) == c.dev) {
                protect_full = true;
                break;
            }
        }
        if (llama_kv_tier_ub_should_revalidate(
                c.free_vram_bytes, c.full_stage1_req, c.min_headroom_req,
                c.stage1_active, protect_full, promotion_cushion)) {
            return true;
        }
    }
    return false;
}

// Pure-function memo reuse gate for `prompt_buffers_resize()`:
// When Dynamic Tiered KV is active and a cached promoted rung (`memo_rows > fit_floor`) would change the
// active reserve (`memo_rows != sched_reserve_tokens`, e.g. stepping back up from floor) or live VRAM is
// under KV-tier pressure, refuse memo reuse so `ub_fit_rows()` remeasures against current headroom.
static inline bool llama_kv_tier_ub_memo_reuse_ok(
        uint32_t memo_rows,
        uint32_t fit_floor,
        uint32_t sched_reserve_tokens,
        bool     kv_tier_active,
        bool     kv_tier_pressure) {
    if (!kv_tier_active || memo_rows <= fit_floor) {
        return true;
    }
    return memo_rows == sched_reserve_tokens && !kv_tier_pressure;
}

static inline llama_kv_tier_step_out llama_kv_tier_step(const llama_kv_tier_step_in & in) {
    constexpr double MiB = 1024.0 * 1024.0;
    llama_kv_tier_step_out out;
    out.next_stage = in.stage;
    out.protect    = std::max<uint32_t>(1u, in.n_active_streams);

    int64_t eff_reserve = 0, eff_span = 0;
    llama_kv_tier_vram_band(in.reserve_bytes, in.pressure_span_bytes, in.baseline_free_bytes,
            in.total_vram_bytes, in.headless, &eff_reserve, &eff_span);
    const int64_t kv_cells_pre = in.kv_size_cells > 0
            ? in.kv_size_cells
            : (std::max<int64_t>(0, in.total_records) * int64_t(std::max<uint32_t>(1u, in.record_cells)));
    const bool full_gpu_req = in.explicit_full_gpu_kv ||
            (in.has_hot_ceiling && in.hot_ceiling_explicit && kv_cells_pre > 0 && in.hot_ceiling_cells >= kv_cells_pre);
    int64_t eff_hyst = std::max<int64_t>(0, in.hysteresis_bytes);
    llama_kv_tier_calibrate_triggers(eff_reserve, eff_hyst, in.baseline_free_bytes, full_gpu_req,
            &eff_reserve, &eff_hyst, in.keep_bytes);
    out.eff_reserve_bytes = eff_reserve;

    // 1. VMM availability guard (Windows / non-VMM fallback)
    if (!in.vmm_available) {
        out.next_stage = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        out.action     = LLAMA_KV_TIER_ACT_FALLBACK_STATIC;
        out.why        = "CUDA VMM unavailable: falling back to static init-time residency";
        return out;
    }

    // 2. Clean Stage 3/2 -> Stage 1 reset on clear() or empty cache reclamation
    if (in.clear_requested) {
        out.next_stage = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        out.action     = (in.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM)
                                 ? LLAMA_KV_TIER_ACT_RESET_TO_STAGE1
                                 : LLAMA_KV_TIER_ACT_NONE;
        out.why        = (in.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM)
                                 ? "clear requested: releasing pinned host master and resetting to Stage 1 full-VRAM"
                                 : "already in Stage 1";
        return out;
    }

    const uint32_t unit_cells   = std::max<uint32_t>(1u, in.unit_cells);
    const uint32_t record_cells = std::max<uint32_t>(unit_cells, in.record_cells);
    const uint32_t u_per_rec    = std::max<uint32_t>(1u, record_cells / unit_cells);
    const int64_t  total_units  = std::max<int64_t>(0, in.total_records) * int64_t(u_per_rec);
    const int64_t  kv_cells     = in.kv_size_cells > 0 ? in.kv_size_cells : (total_units * int64_t(unit_cells));
    const int64_t  planned_pin  = in.exact_pinned_host_bytes > 0
            ? in.exact_pinned_host_bytes
            : (std::max<int64_t>(0, in.total_records) * std::max<int64_t>(0, in.record_bytes_total));
    out.planned_pinned_bytes    = planned_pin;

    const int64_t  sinks      = std::min(kv_cells, std::max<int64_t>(0, in.sinks_cells));
    const int64_t  window     = std::min(kv_cells, std::max<int64_t>(0, in.window_cells));
    const int64_t  keep_floor = std::min(kv_cells, std::max<int64_t>(0, in.keep_floor_cells));
    const int64_t  min_cells  = llama_kv_tier_sat_min_cells(keep_floor, sinks, window, kv_cells);
    const int64_t  effective_min_global = total_units > 0
            ? std::max<int64_t>(1, std::min(total_units, (min_cells + int64_t(unit_cells) - 1) / int64_t(unit_cells)))
            : 0;
    // R4-H2 + M1-R5: Preserve distinction between unspecified (0, !has_hot_ceiling) and exhausted (<= 0 with has_hot_ceiling or < 0),
    // and use shared unit-aligned floor-division feasibility check so ceilings never exceed requested budget!
    const bool    ceiling_active = in.has_hot_ceiling || (in.hot_ceiling_cells != 0);
    const int64_t max_ceil_units = (ceiling_active && in.hot_ceiling_cells > 0)
            ? (in.hot_ceiling_cells / int64_t(unit_cells))
            : 0;
    if (ceiling_active && total_units > 0 &&
            (in.hot_ceiling_cells <= 0 || !llama_kv_tier_ceiling_fits_floor(min_cells, in.hot_ceiling_cells, unit_cells, total_units))) {
        out.budget_infeasible = true;
        out.floor_clamped     = true;
        out.target_hot_units  = 0;
        out.target_hot_cells  = 0;
        out.stage_units       = 0;
        out.action            = LLAMA_KV_TIER_ACT_NONE;
        out.why               = "explicit hot_ceiling_cells is incompatible with hard cell floor";
        return out;
    }

    // Helper: compute target hot-pool slots (S_target) and generalized shared staging buffer size.
    // R2-H5: Separate initial Stage 1->2 budgeting (which must pay for new meta_pool + stage_buf) from
    // Stage 3 live resizing (where meta_pool and stage_buf are ALREADY deducted from free_vram_bytes!).
    auto compute_target_pool = [&](bool stage3_live_resize) {
        if (total_units <= 0 || in.unit_slot_bytes_total <= 0) {
            out.target_hot_units = 0;
            out.target_hot_cells = 0;
            return;
        }
        const int64_t keep_cur = in.keep_cur_cells > 0 ? std::min(kv_cells, std::max(keep_floor, in.keep_cur_cells)) : keep_floor;

        // One-step read set (cells): sinks + window + current sparse keep (overflow-safe cap to kv_cells)
        const int64_t one_step_cells  = llama_kv_tier_sat_min_cells(keep_cur, sinks, window, kv_cells);
        const int64_t one_step_units  = std::min(total_units, (one_step_cells + int64_t(unit_cells) - 1) / int64_t(unit_cells));
        const int64_t safe_read_units = std::min(total_units, (int64_t) std::ceil(1.25 * double(one_step_units)));

        // Hard cell floor: max(keep_floor + sinks + window) clamped only to total_units (NEVER lowered by ceiling!).
        const int64_t effective_min = effective_min_global;

        // Apply optional explicit hot-cell ceiling (floor-rounded pages, already validated >= effective_min above).
        int64_t max_allowed_units = total_units;
        if (ceiling_active) {
            max_allowed_units = std::min(max_allowed_units, max_ceil_units);
        }

        const int64_t headroom = in.free_vram_bytes >= 0
                ? (in.free_vram_bytes - eff_reserve)
                : 0;

        if (stage3_live_resize) {
            // R3-M1: Always derive 2-hit admission from live active slots vs one-step read set even when headroom >= 0!
            const int64_t live_slots = in.current_active_slots > 0 ? int64_t(in.current_active_slots) : total_units;
            out.enable_admit_2hit    = (live_slots < safe_read_units);

            // R2-H5: In Stage 3, metadata & staging are ALREADY allocated (already absent from free_vram_bytes).
            // Never double-count them, and never shrink when headroom >= 0 (no external VRAM pressure)!
            if (headroom >= 0) {
                out.target_hot_units  = 0; // 0 = keep current active slots unchanged
                out.target_hot_cells  = 0;
                out.stage_units       = 0;
                out.budget_infeasible = false;
                return;
            }
            // R4-H4: Derive page-aligned target directly from required physical reclamation!
            // If full deficit cannot be satisfied, still shrink as far as effective_min permits AND report remaining deficit!
            const int64_t deficit_bytes = -headroom;
            const int64_t n_l           = std::max<int64_t>(1, int64_t(in.n_layers));
            const int64_t page          = std::max<int64_t>(1, in.vmm_page_bytes);
            const int64_t layer_u_bytes = std::max<int64_t>(1, in.unit_slot_bytes_total / n_l);
            const int64_t cur_pages     = (live_slots * layer_u_bytes + page - 1) / page;
            const int64_t min_pages     = (effective_min * layer_u_bytes + page - 1) / page;
            const int64_t need_reclaim  = (deficit_bytes + page * n_l - 1) / (page * n_l);
            const int64_t target_pages  = std::max(min_pages, cur_pages - need_reclaim);
            const int64_t slots_in_tgt  = (target_pages * page) / layer_u_bytes;
            int64_t s_target            = std::max(effective_min, std::min(max_allowed_units, std::min(live_slots, slots_in_tgt)));
            const int64_t new_pages     = (s_target * layer_u_bytes + page - 1) / page;
            const int64_t reclaimed     = std::max<int64_t>(0, cur_pages - new_pages) * page * n_l;

            if (reclaimed < deficit_bytes) {
                out.budget_infeasible = true;
                out.floor_clamped     = true;
            }
            if (s_target <= effective_min) {
                out.floor_clamped = true;
            }
            if (s_target < live_slots && new_pages < cur_pages) {
                out.target_hot_units  = uint32_t(std::min<int64_t>(INT32_MAX, s_target));
                out.target_hot_cells  = int64_t(out.target_hot_units) * int64_t(unit_cells);
                out.enable_admit_2hit = (s_target < safe_read_units);
            } else {
                out.target_hot_units  = 0;
                out.target_hot_cells  = 0;
            }
            return;
        }

        // Initial Stage 1->2 cutover budgeting (H5): account for fixed metadata, per-layer VMM rounding, and per-slot metadata!
        const int64_t eff_slot_bytes = in.unit_slot_bytes_total + std::max<int64_t>(0, in.per_slot_meta_bytes_total);
        const int64_t vram_budget_kv = std::max<int64_t>(0, in.vmm_mapped_bytes + headroom);
        const int64_t fixed_overhead = std::max<int64_t>(0, in.fixed_meta_bytes_total) +
                                       std::max<int64_t>(0, in.vmm_page_rounding_bytes);
        const int64_t vram_for_slots = std::max<int64_t>(0, vram_budget_kv - fixed_overhead);
        const int64_t budget_units   = vram_for_slots / eff_slot_bytes;
        out.budget_cells             = budget_units * int64_t(unit_cells);
        out.slot_budget_bytes        = vram_for_slots;

        // R2-H3: Enforce effective_min (51,072-cell hard floor + sinks + window) as a HARD admission constraint!
        // If physical VRAM cannot fit even the hard floor, reject cutover explicitly (target_hot_units = 0)!
        if (budget_units < effective_min) {
            out.budget_infeasible = true;
            out.floor_clamped     = true;
            out.target_hot_units  = 0;
            out.target_hot_cells  = 0;
            out.stage_units       = 0;
            return;
        }

        int64_t s_target = std::min(max_allowed_units, budget_units);
        if (s_target <= effective_min) {
            s_target          = effective_min;
            out.floor_clamped = true;
        }

        // If S_target < 1.25 * one_step_read_set, auto-size shared on-card staging buffer + enable 2-hit filter!
        // Strictly preserve s_target >= effective_min: staging ONLY uses VRAM above effective_min!
        int64_t stage_u = 0;
        if (s_target < safe_read_units && in.stage_unit_bytes > 0) {
            const int64_t sc = std::max<int64_t>(1, in.stage_copies);
            const int64_t min_hot = effective_min;
            const int64_t max_stage_budget = std::max<int64_t>(0, vram_for_slots - min_hot * eff_slot_bytes);
            const int64_t max_stage_fit = std::min(in.stage_max_units, max_stage_budget / (sc * in.stage_unit_bytes));
            int64_t ss = s_target;
            for (int it = 0; it < 3; ++it) {
                const int64_t excess = std::max<int64_t>(0, safe_read_units - ss);
                stage_u = std::min(max_stage_fit, std::max<int64_t>(0, excess));
                const int64_t stage_cost = stage_u * sc * in.stage_unit_bytes;
                const int64_t avail_after_stage = std::max<int64_t>(0, vram_for_slots - stage_cost);
                ss = std::max<int64_t>(min_hot, std::min(max_allowed_units, avail_after_stage / eff_slot_bytes));
            }
            if (stage_u > 0) {
                s_target = ss;
                if (s_target == effective_min) {
                    out.floor_clamped = true;
                }
            }
        }
        // GH #252: Do NOT enable 2-hit admission without an on-card staging buffer (stage_u == 0);
        // otherwise cold reads fall back to uncoalesced mapped host RAM reads over PCIe (~30 tok/s cliff).
        out.enable_admit_2hit = (stage_u > 0) && (s_target < safe_read_units);

        out.target_hot_units = uint32_t(std::min<int64_t>(INT32_MAX, std::max<int64_t>(effective_min, s_target)));
        out.target_hot_cells = int64_t(out.target_hot_units) * int64_t(unit_cells);
        out.stage_units      = uint32_t(std::min<int64_t>(INT32_MAX, std::max<int64_t>(0, stage_u)));
    };

    char buf[512];

    // 3. Stage 1 (Full-VRAM): monitor reactive VRAM pressure, proactive growth, cutover peak, and explicit ceiling
    if (in.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
        const int64_t hyst = eff_hyst;
        const int64_t trigger_line = eff_reserve <= INT64_MAX - hyst ? eff_reserve + hyst : INT64_MAX;
        const bool reactive = (in.free_vram_bytes >= 0) && (in.free_vram_bytes < trigger_line);
        const int64_t headroom = (in.free_vram_bytes >= 0) ? std::max<int64_t>(0, in.free_vram_bytes - eff_reserve) : INT64_MAX;
        // H5 + R5-H5 + R6-H2 + R7-H1 + R8-M2: Account for cutover peak (meta_pool + stage_buf + head VMM growth allocated before tail VMM unmapping).
        // For repacked codecs (!in_place_codec), couple Stage 1 runway to total sealed bytes and logical/VMM growth rate
        // so sustained context growth finishes Stage 2 within bounded non-urgent quanta (hard 256 MiB/step ceiling).
        constexpr int64_t k_max_nonurgent_quantum = 256ll << 20;
        const int64_t base_quantum        = std::min<int64_t>(k_max_nonurgent_quantum, std::max<int64_t>(1ll << 20, in.quantum_bytes));
        const int64_t peak_extra          = std::max<int64_t>(0, in.cutover_peak_extra_bytes);
        const int64_t eff_s1_growth       = std::max<int64_t>(in.next_vmm_growth_bytes, in.logical_growth_bytes);
        // Upper bound on all remaining Stage 1 VMM growth to fill 100% of total_records (including per-layer
        // 2 MiB VMM rounding). When the entire remaining KV cache fits inside `headroom` above `eff_reserve`,
        // Stage 1 will never breach the reserve, so proactive growth/peak cutover must NOT trigger!
        const int64_t n_l_s1  = std::max<int64_t>(1, int64_t(in.n_layers));
        const int64_t page_s1 = std::max<int64_t>(1, in.vmm_page_bytes);
        int64_t max_remaining_vmm = INT64_MAX;
        if (in.total_records > 0 && in.record_bytes_total > 0 &&
                in.total_records <= INT64_MAX / in.record_bytes_total &&
                n_l_s1 <= INT64_MAX / page_s1) {
            const int64_t raw_total   = in.total_records * in.record_bytes_total;
            const int64_t vmm_round_0 = std::max<int64_t>(0, in.vmm_page_rounding_bytes);
            const int64_t page_pad    = n_l_s1 * page_s1;
            if (vmm_round_0 <= INT64_MAX - raw_total &&
                    page_pad <= INT64_MAX - (raw_total + vmm_round_0)) {
                const int64_t total_upper = raw_total + vmm_round_0 + page_pad;
                const int64_t rem = std::max<int64_t>(0, total_upper - std::max<int64_t>(0, in.vmm_mapped_bytes));
                max_remaining_vmm = std::max<int64_t>(std::max<int64_t>(0, in.next_vmm_growth_bytes), rem);
            }
        }
        const bool full_cache_fits_stage1 = (in.free_vram_bytes >= 0) &&
                (max_remaining_vmm < INT64_MAX) && (max_remaining_vmm <= headroom);
        const int64_t s1_pace_target = (eff_s1_growth > (64ll << 20))
                ? k_max_nonurgent_quantum
                : std::min<int64_t>(k_max_nonurgent_quantum, std::max<int64_t>(base_quantum, 128ll << 20));
        int64_t repacked_runway = 0;
        if (!full_cache_fits_stage1 && !in.in_place_codec && in.n_sealed_records > 0 && eff_s1_growth > 0) {
            const int64_t rec_b = std::max<int64_t>(1, in.record_bytes_total);
            const int64_t eff_drain = (eff_s1_growth < s1_pace_target)
                    ? (s1_pace_target - eff_s1_growth)
                    : s1_pace_target;
            int64_t growth_during_drain = INT64_MAX / 4;
            if (in.n_sealed_records <= INT64_MAX / rec_b) {
                const int64_t sealed_bytes   = in.n_sealed_records * rec_b;
                const int64_t steps_to_drain = (sealed_bytes + eff_drain - 1) / eff_drain;
                growth_during_drain = (steps_to_drain > 0 && eff_s1_growth <= INT64_MAX / steps_to_drain)
                        ? (steps_to_drain * eff_s1_growth)
                        : (INT64_MAX / 4);
            }
            const int64_t g4 = eff_s1_growth <= INT64_MAX / 4 ? (eff_s1_growth * 4) : (INT64_MAX / 4);
            const int64_t raw_runway = std::max<int64_t>(g4, std::max<int64_t>(256ll << 20, growth_during_drain));
            repacked_runway = std::min<int64_t>(raw_runway, max_remaining_vmm);
        }
        const bool proactive_growth = !full_cache_fits_stage1 && (in.free_vram_bytes >= 0) && (eff_s1_growth > 0) &&
                                      (in.next_vmm_growth_bytes + peak_extra + repacked_runway > headroom);
        const bool proactive_peak   = !full_cache_fits_stage1 && (in.free_vram_bytes >= 0) && (peak_extra > 0) &&
                                      (peak_extra > headroom);
        // R4-H2 + M1-R3 + B1-R11: Explicit hot ceiling (e.g. QSA --kv-gpu-tokens) triggers Stage 1 -> Stage 2 cutover
        // strictly from projected logical records vs hot_ceiling_cells (never raw page-rounded physical VMM bytes,
        // which exceed repacked hot-slot bytes even below the ceiling!). Physical VMM bytes gate actual VRAM headroom.
        const int64_t proj_records = std::max(in.n_sealed_records, in.next_needed_records);
        const bool ceiling_exceeded = ceiling_active && (in.hot_ceiling_cells > 0) &&
                                      (proj_records > 0) &&
                                      (proj_records > in.hot_ceiling_cells / int64_t(record_cells));
        // LLAMA_KV_TIER_LATE_CUTOVER (default 1): Stage 1 keeps every cell on the card at full speed, so
        // leave it only when its next growth step no longer fits (or an explicit hot ceiling is crossed). The step and the
        // memory of the move after it (late_peak_bytes) must both fit above the reserve, unless the rest of the cache does:
        // the move never takes free VRAM below the reserve. External pressure that takes free VRAM under the reserve still
        // starts the cutover even with no growth pending. Off: the early trigger.
        const int64_t late_need = in.next_vmm_growth_bytes <= 0 ? 0 : full_cache_fits_stage1 ? in.next_vmm_growth_bytes :
                in.next_vmm_growth_bytes + std::max<int64_t>(0, in.late_peak_bytes);
        const bool stage1_step_fits = in.late_cutover && (in.free_vram_bytes >= eff_reserve) && (late_need <= headroom);
        const bool proactive = ceiling_exceeded || ((proactive_growth || proactive_peak) && !stage1_step_fits);

        // With the late cutover a transient dip below the trigger (prompt reading) does not end Stage 1 while no growth
        // is needed or the next growth step still fits. Off: stage1_step_fits is false and this is the old rule.
        if ((!reactive || stage1_step_fits) && !proactive) {
            out.next_stage = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
            out.action     = LLAMA_KV_TIER_ACT_NONE;
            out.why        = "Stage 1 full-VRAM: headroom above cutover hysteresis";
            return out;
        }

        // H4: Host RAM 5 GiB hard safety gate — FAIL CLOSED when host_avail_bytes < 0 (unknown)!
        if (in.host_avail_bytes < 0 ||
            (in.host_avail_bytes - in.host_pinned_committed_bytes - planned_pin) < in.host_floor_bytes) {
            out.next_stage      = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
            out.action          = LLAMA_KV_TIER_ACT_HOST_RAM_VETO;
            out.host_ram_vetoed = true;
            if (in.host_avail_bytes < 0) {
                snprintf(buf, sizeof(buf),
                        "Stage 2 vetoed (fail-closed): host MemAvailable unknown/unreadable; need %.0f MiB pinned; staying in Stage 1",
                        planned_pin / MiB);
            } else {
                const int64_t post_pin = in.host_avail_bytes - in.host_pinned_committed_bytes - planned_pin;
                snprintf(buf, sizeof(buf),
                        "Stage 2 vetoed by host RAM floor: need %.0f MiB pinned (committed %.0f MiB), "
                        "post-pin avail %.0f MiB (host avail %.0f MiB) < %.0f MiB floor; staying in Stage 1",
                        planned_pin / MiB, in.host_pinned_committed_bytes / MiB,
                        post_pin / MiB, in.host_avail_bytes / MiB, in.host_floor_bytes / MiB);
            }
            out.why = buf;
            return out;
        }

        compute_target_pool(/*stage3_live_resize=*/false);
        if (out.budget_infeasible || out.target_hot_units == 0) {
            // R2-H3: Explicitly reject infeasible VRAM budget that cannot hold the hard cell floor!
            out.next_stage = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
            out.action     = LLAMA_KV_TIER_ACT_NONE;
            snprintf(buf, sizeof(buf),
                    "Stage 2 cutover rejected: VRAM budget infeasible (cannot hold hard cell floor + metadata): "
                    "mapped %.0f + free %.0f - reserve %.0f MiB < floor %.0f MiB (%lld cells) + meta %.0f MiB",
                    in.vmm_mapped_bytes / MiB, in.free_vram_bytes / MiB, eff_reserve / MiB,
                    double(effective_min_global) * double(in.unit_slot_bytes_total + std::max<int64_t>(0, in.per_slot_meta_bytes_total)) / MiB,
                    (long long) min_cells,
                    double(std::max<int64_t>(0, in.fixed_meta_bytes_total) + std::max<int64_t>(0, in.vmm_page_rounding_bytes)) / MiB);
            out.why        = buf;
            return out;
        }
        out.next_stage         = LLAMA_KV_TIER_STAGE2_CUTOVER;
        out.action             = LLAMA_KV_TIER_ACT_BEGIN_CUTOVER;
        // H7: Only trigger urgent drain on true emergency (< eff_reserve/2) or repacked growth shortfall;
        // ordinary reactive/proactive cutovers run bounded quanta!
        out.urgent_evac        = (in.free_vram_bytes >= 0 && in.free_vram_bytes < eff_reserve / 2) ||
                                 (!in.in_place_codec && in.next_vmm_growth_bytes > headroom);
        out.evac_quantum_bytes = base_quantum;
        snprintf(buf, sizeof(buf),
                "Stage 1 -> Stage 2 cutover (%s): free %.0f MiB vs trigger %.0f MiB; target %u hot units (%lld cells), stage %u units%s",
                ceiling_exceeded ? (in.hot_ceiling_explicit ? "explicit ceiling" : "auto ceiling")
                                 : (proactive ? "proactive growth" : "reactive VRAM"),
                in.free_vram_bytes / MiB, trigger_line / MiB,
                out.target_hot_units, (long long) out.target_hot_cells, out.stage_units,
                out.enable_admit_2hit ? ", 2-hit admit ON" : "");
        out.why = buf;
        return out;
    }

    // 4. Stage 2 (Graceful Cutover): step incremental D2H evacuation quanta until complete
    if (in.stage == LLAMA_KV_TIER_STAGE2_CUTOVER) {
        compute_target_pool(/*stage3_live_resize=*/false);
        if (in.evac_remaining_bytes <= 0) {
            out.next_stage = LLAMA_KV_TIER_STAGE3_HYBRID;
            out.action     = LLAMA_KV_TIER_ACT_FINISH_CUTOVER;
            out.why        = "Stage 2 -> Stage 3 hybrid: D2H evacuation and tail VMM reclamation complete";
            return out;
        }
        const int64_t headroom = (in.free_vram_bytes >= 0) ? std::max<int64_t>(0, in.free_vram_bytes - eff_reserve) : INT64_MAX;
        // R8-M2: Hard unconditional 256 MiB/step ceiling on non-urgent Stage 2 quanta (~20 ms at 12 GB/s,
        // << 150 ms G4 cap) regardless of configured LLAMA_KV_TIER_QUANTUM_MIB; emergency urgent drain remains unbounded.
        constexpr int64_t k_max_nonurgent_quantum = 256ll << 20;
        const int64_t base_quantum        = std::min<int64_t>(k_max_nonurgent_quantum, std::max<int64_t>(1ll << 20, in.quantum_bytes));
        const int64_t max_bounded_quantum = k_max_nonurgent_quantum;
        // H7 + R6-H2 + R7-H1 + R8-M1: Only urgent-drain if VRAM is critically below eff_reserve/2 or repacked growth cannot fit in VMM.
        // During sustained repacked growth, pace bounded quanta inside [base_quantum, 256 MiB] using logical consumption
        // rate, post-enqueue backlog (in.evac_remaining_bytes), and total runway (headroom + preallocated VMM slack)!
        const bool urgent = (in.free_vram_bytes >= 0 && in.free_vram_bytes < eff_reserve / 2) ||
                            (!in.in_place_codec && in.next_vmm_growth_bytes > 0 && in.next_vmm_growth_bytes > headroom);
        const int64_t eff_rate   = std::max<int64_t>(in.next_vmm_growth_bytes, in.logical_growth_bytes);
        const int64_t eff_runway = (in.stage2_free_runway_bytes > 0) ? in.stage2_free_runway_bytes : headroom;
        int64_t step_quantum = base_quantum;
        if (!urgent && !in.in_place_codec && eff_rate > 0 && eff_runway < INT64_MAX) {
            // Exact CUDA queue-insertion pacing (R8-M1 + R9-M1 overflow-free): in.evac_remaining_bytes already
            // includes this step's newly sealed bytes, and the final non-urgent step still requires
            // headroom >= next_vmm_growth_bytes (otherwise `urgent` triggers on the last step!), so reserve
            // next_vmm_growth_bytes before dividing eff_runway into `future_steps` future growth steps.
            const int64_t avail_for_future = std::max<int64_t>(0, eff_runway - std::max<int64_t>(0, in.next_vmm_growth_bytes));
            const int64_t future_steps     = avail_for_future / eff_rate;
            const int64_t total_steps      = future_steps + 1;
            int64_t future_work = 0;
            if (future_steps > 0) {
                const int64_t room = INT64_MAX - in.evac_remaining_bytes;
                future_work = (eff_rate <= room / future_steps) ? (future_steps * eff_rate) : room;
            }
            const int64_t total_work = in.evac_remaining_bytes + future_work;
            const int64_t paced      = (total_work / total_steps) + ((total_work % total_steps) != 0 ? 1 : 0);
            step_quantum = std::max(base_quantum, std::min(max_bounded_quantum, paced));
        }
        out.next_stage         = LLAMA_KV_TIER_STAGE2_CUTOVER;
        out.action             = LLAMA_KV_TIER_ACT_STEP_CUTOVER;
        out.urgent_evac        = urgent;
        out.evac_quantum_bytes = urgent ? in.evac_remaining_bytes
                                        : std::min(in.evac_remaining_bytes, step_quantum);
        snprintf(buf, sizeof(buf),
                "Stage 2 step (%s): evacuating %.1f / %.1f MiB remaining",
                urgent ? "urgent drain" : "bounded quantum",
                out.evac_quantum_bytes / MiB, in.evac_remaining_bytes / MiB);
        out.why = buf;
        return out;
    }

    // 5. Stage 3 (Steady-State Hybrid): live resize only under external pressure, never double-counting meta/stage (R2-H5)
    compute_target_pool(/*stage3_live_resize=*/true);
    out.next_stage = LLAMA_KV_TIER_STAGE3_HYBRID;
    out.action     = LLAMA_KV_TIER_ACT_NONE;
    out.why        = "Stage 3 steady-state hybrid: hot VRAM pool + shared staging active";
    return out;
}

// The records the late cutover plans the move for: the batch's need and a growth after it, as large as this one and at least
// 256 records (32,768 cells), so that a much larger step than the last one (a saved chat that is restored) still finds room
// for the move. It costs the cache one more step of record metadata, which grows by 256 records.
static inline uint32_t llama_kv_tier_late_ahead(uint32_t need, uint32_t mapped, uint32_t total_records) {
    const uint32_t step = std::max<uint32_t>(256u, need > mapped ? need - mapped : 0u);
    return uint32_t(std::min<uint64_t>(uint64_t(need) + step, total_records));
}

// What comes onto the card behind a late move (the launches for a cache in two places, their buffers, the pool that was
// trimmed for the last prompt batch) was up to 92 MiB on a 24 GB card. The late move ends right at the reserve, so its hot
// part gives this many bytes back in whole pages of each layer, never below min_units.
static constexpr int64_t LLAMA_KV_TIER_LATE_BEHIND_BYTES = 128ll << 20;

static inline uint32_t llama_kv_tier_late_trim(uint32_t target_units, uint32_t min_units, size_t unit_bytes, uint32_t n_layers) {
    constexpr size_t page = size_t(2) << 20;
    if (unit_bytes == 0 || n_layers == 0 || target_units <= min_units) {
        return target_units;
    }
    const size_t pages = (size_t(target_units) * unit_bytes + page - 1) / page;
    const size_t less  = (size_t(LLAMA_KV_TIER_LATE_BEHIND_BYTES) / page + n_layers - 1) / n_layers;
    const size_t left  = pages > less ? (pages - less) * page / unit_bytes : 0;
    return std::max(min_units, uint32_t(std::min<size_t>(left, target_units)));
}

// Final Pass-2 cutover admission check (M3-R3): verifies transient cutover peak fits inside live VRAM headroom
// (trimming staging first via reest_no_stage if possible), then re-validates final mirror-inclusive pinned host RAM
// against the 5 GiB host floor.
// The part of the hard reserve the one-time cutover peak may borrow. The peak (pooled metadata, record metadata,
// staging, head VMM growth) is allocated while Stage 1 still holds its pages, and the Stage 1 pages it overlaps are
// released when they are repacked; the steady-state hot pool is still sized against the whole reserve
// (compute_target_pool), so after the cutover free VRAM is back above the reserve.
static inline int64_t llama_kv_tier_cutover_peak_borrow(int64_t eff_reserve_bytes) {
    return std::max<int64_t>(0, eff_reserve_bytes) / 2;
}

template <typename ReestFn>
static inline void llama_kv_tier_finalize_peak_admission(
        llama_kv_tier_step_out & dec,
        llama_kv_tier_budget_est & plan_est,
        int64_t free_vram_bytes,
        int64_t host_avail_bytes,
        int64_t host_pinned_inflight_bytes,
        int64_t host_floor_bytes,
        ReestFn && reest_no_stage,
        int64_t peak_reserve_borrow_bytes = 0) {
    if (dec.action != LLAMA_KV_TIER_ACT_BEGIN_CUTOVER) {
        return;
    }
    const int64_t borrow = std::min<int64_t>(std::max<int64_t>(0, peak_reserve_borrow_bytes),
                                             std::max<int64_t>(0, dec.eff_reserve_bytes));
    const int64_t raw_free_headroom = std::max<int64_t>(0, free_vram_bytes - (dec.eff_reserve_bytes - borrow));
    if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom && dec.stage_units > 0) {
        // Trim staging buffer so transient cutover peak fits cleanly within headroom!
        dec.stage_units = 0;
        dec.enable_admit_2hit = false; // GH #252: never enable 2-hit admission without staging buffer
        reest_no_stage(&plan_est);
    }
    if (int64_t(plan_est.cutover_peak_extra_bytes) > raw_free_headroom) {
        dec.action            = LLAMA_KV_TIER_ACT_NONE;
        dec.next_stage        = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        dec.budget_infeasible = true;
        dec.why               = "Stage 2 cutover rejected: transient cutover peak exceeds VRAM cap headroom";
        return;
    }
    // M3-R2: Re-validate and reserve the FINAL mirror-inclusive pinned_host_total_bytes
    // against the hard 5 GiB host floor after all staging adjustments!
    const int64_t final_pin = int64_t(plan_est.pinned_host_total_bytes);
    dec.planned_pinned_bytes = final_pin;
    if (host_avail_bytes < 0 ||
        (host_avail_bytes - host_pinned_inflight_bytes - final_pin) < host_floor_bytes) {
        dec.action          = LLAMA_KV_TIER_ACT_HOST_RAM_VETO;
        dec.next_stage      = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        dec.host_ram_vetoed = true;
        dec.why             = "Stage 2 vetoed by host RAM floor after final staging mirror estimate";
    }
}

// LLAMA_KV_TIER_EMERGENCY_CUTOVER (default 1; 0 with LLAMA_DEFAULTS=legacy): another program may take the memory the move
// was planned with. Stage 1 then still leaves, but only when a growth it needs fails: this path never moves on a shortage
// alone (the planned move in step() may), because after a move every reply is slower. Same for every cache, early or late
// cutover. A compute buffer that cannot grow asks for the move itself (llama_kv_tier_runtime::set_emergency_move).
static inline bool llama_kv_tier_emergency_should_cutover(bool enabled, uint32_t stage, bool growth_fails) {
    return enabled && stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM && growth_fails;
}

// After a failed emergency move (which may have copied the whole cache out and back), the next one waits until free
// memory has risen by a clear amount or a cool-down has passed. fail_us = 0: no failure to wait for.
static inline bool llama_kv_tier_emergency_retry_ok(
        int64_t fail_us, int64_t fail_free_bytes, int64_t now_us, int64_t free_vram_bytes) {
    constexpr int64_t rise     = 256ll << 20;
    constexpr int64_t cooldown = 30ll * 1000 * 1000;
    return fail_us == 0 || free_vram_bytes >= fail_free_bytes + rise || now_us - fail_us >= cooldown;
}

// Hot units per layer of an emergency move: the plan for the free memory of now (0 = it holds less than the floor, take
// the floor), never more than the pages Stage 1 holds, so the move maps nothing new. 0 = not even the floor is mapped.
static inline uint32_t llama_kv_tier_emergency_units(
        uint32_t planned_units, uint32_t floor_units, int64_t mapped_bytes, size_t layer_unit_bytes, uint32_t n_layers) {
    if (floor_units == 0 || layer_unit_bytes == 0 || n_layers == 0 || mapped_bytes <= 0) {
        return 0;
    }
    const uint64_t fit = uint64_t(mapped_bytes) / n_layers / layer_unit_bytes;
    if (fit < floor_units) {
        return 0;
    }
    return uint32_t(std::min<uint64_t>(std::max(planned_units, floor_units), fit));
}

// Bytes of Stage 1 pages a move with this many hot units gives back.
static inline int64_t llama_kv_tier_emergency_releasable(
        int64_t mapped_bytes, uint32_t hot_units, size_t layer_unit_bytes, uint32_t n_layers) {
    constexpr size_t page = size_t(2) << 20;
    const size_t hot = (size_t(hot_units) * layer_unit_bytes + page - 1) / page * page;
    return std::max<int64_t>(0, mapped_bytes - int64_t(hot) * int64_t(n_layers));
}

enum llama_kv_tier_emergency_mode : uint32_t {
    LLAMA_KV_TIER_EMERGENCY_REFUSED       = 0, // neither the card nor, or not, the host has room: the request fails as before
    LLAMA_KV_TIER_EMERGENCY_FROM_FREE     = 1, // the move's own memory fits in what is free (all of the reserve may be used)
    LLAMA_KV_TIER_EMERGENCY_RELEASE_FIRST = 2, // copy to host and unmap Stage 1 pages before allocating
};

static inline llama_kv_tier_emergency_mode llama_kv_tier_emergency_admit(
        int64_t peak_bytes, int64_t free_vram_bytes, int64_t releasable_bytes,
        int64_t host_avail_bytes, int64_t host_inflight_bytes, int64_t pinned_bytes, int64_t host_floor_bytes) {
    constexpr int64_t slack = 16ll << 20; // streams, events and allocation rounding
    if (host_avail_bytes < 0 || host_avail_bytes - host_inflight_bytes - pinned_bytes < host_floor_bytes) {
        return LLAMA_KV_TIER_EMERGENCY_REFUSED;
    }
    const int64_t free_b = std::max<int64_t>(0, free_vram_bytes);
    if (peak_bytes + slack <= free_b) {
        return LLAMA_KV_TIER_EMERGENCY_FROM_FREE;
    }
    return peak_bytes + slack <= free_b + releasable_bytes
            ? LLAMA_KV_TIER_EMERGENCY_RELEASE_FIRST : LLAMA_KV_TIER_EMERGENCY_REFUSED;
}

// ============================================================================
// Runtime Configuration & Controller Class (implemented in src/llama-kv-tier.cpp)
// ============================================================================

struct llama_kv_tier_config {
    bool     enabled          = true;  // LLAMA_KV_TIER=auto (default ON on Linux and Windows; kill switch: LLAMA_KV_TIER=off|0)
    bool     explicit_on      = false; // true when LLAMA_KV_TIER was explicitly set (auto|on|true|1|force)
    bool     force_on         = false; // true when LLAMA_KV_TIER=force|on|true|1 (overrides fixed static budgets)
    bool     floor_explicit   = false; // true when LLAMA_KV_TIER_FLOOR_CELLS or LLAMA_LSA_KEEP_MIN_CELLS was set
    int64_t  floor_cells      = 51072; // LLAMA_KV_TIER_FLOOR_CELLS (LSA default 51,072)
    int64_t  hysteresis_mib   = 256;   // LLAMA_KV_TIER_HYSTERESIS_MIB (default 256 MiB)
    int64_t  quantum_mib      = 32;    // LLAMA_KV_TIER_QUANTUM_MIB (default 32 MiB/step)
    int64_t  host_floor_mib   = 5120;  // LLAMA_KV_TIER_HOST_FLOOR_MIB (default 5 GiB)
    bool     host_floor_env   = false; // true when LLAMA_KV_TIER_HOST_FLOOR_MIB was set (log source)
    int64_t  reserve_mib      = 1024;  // LLAMA_KV_TIER_RESERVE_MIB (default 1,024 MiB)
    uint8_t  late_cutover     = 0;     // LLAMA_KV_TIER_LATE_CUTOVER (default 1): leave Stage 1 late, see late_cutover_on
    bool     emergency_cutover = true; // LLAMA_KV_TIER_EMERGENCY_CUTOVER (default 1): see llama_kv_tier_emergency_should_cutover
    bool     headless         = false; // LLAMA_KV_TIER_HEADLESS=1
    uint32_t probation_slots  = 0;     // LLAMA_KV_TIER_PROBATION_SLOTS (per layer, at most; 0 = off)
    uint32_t admit_win        = 0;     // LLAMA_KV_TIER_ADMIT_WIN (0 = unset: max(2, protect + 1))
};

// LLAMA_KV_TIER_ADMIT_WIN: 0 when unset or not a number, else the value clamped to at least 1. It only sets the 2-hit admission window; protect keeps following the active streams.
static inline uint32_t llama_kv_tier_parse_admit_win(const char * env) {
    if (env == nullptr || env[0] == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long long v = std::strtoll(env, &end, 10);
    return end == env ? 0u : uint32_t(std::min<long long>(1 << 20, std::max<long long>(1, v)));
}

// Dynamic Tiered KV defaults ON on both Linux and Windows (kill switch: LLAMA_KV_TIER=off|0).
static inline bool llama_kv_tier_default_enabled() {
    return true;
}

// Parse LLAMA_KV_TIER override against a caller-supplied platform default (pure helper for config + unit tests).
static inline void llama_kv_tier_resolve_enabled(
        const char * env_val,
        bool         default_enabled,
        bool       & enabled_out,
        bool       & explicit_on_out,
        bool       & force_on_out) {
    enabled_out     = default_enabled;
    explicit_on_out = false;
    force_on_out    = false;
    if (!env_val || !env_val[0]) {
        return;
    }
    auto eq_ci = [](const char * s, const char * lit) {
        while (*s && *lit) {
            if (std::tolower(static_cast<unsigned char>(*s)) != std::tolower(static_cast<unsigned char>(*lit))) {
                return false;
            }
            ++s;
            ++lit;
        }
        return *s == '\0' && *lit == '\0';
    };
    if (eq_ci(env_val, "auto")) {
        enabled_out     = true;
        explicit_on_out = true;
        force_on_out    = false;
    } else if (eq_ci(env_val, "on") || eq_ci(env_val, "true") || eq_ci(env_val, "force") || std::strcmp(env_val, "1") == 0) {
        enabled_out     = true;
        explicit_on_out = true;
        force_on_out    = true;
    } else if (eq_ci(env_val, "off") || eq_ci(env_val, "false") || std::strcmp(env_val, "0") == 0) {
        enabled_out     = false;
        explicit_on_out = false;
        force_on_out    = false;
    }
}

// Resolve per-context --kv-tier mode (-1 = inherit LLAMA_KV_TIER env, 0 = auto, 1 = on, 2 = off).
// Avoids Windows DLL env-cache hazards by prioritizing explicit context params over process env!
static inline void llama_kv_tier_resolve_mode(
        int32_t      ctx_mode,
        const char * env_val,
        bool         default_enabled,
        bool       & enabled_out,
        bool       & explicit_on_out,
        bool       & force_on_out) {
    if (ctx_mode == 0) {
        enabled_out     = true;
        explicit_on_out = true;
        force_on_out    = false;
        return;
    }
    if (ctx_mode == 1) {
        enabled_out     = true;
        explicit_on_out = true;
        force_on_out    = true;
        return;
    }
    if (ctx_mode == 2) {
        enabled_out     = false;
        explicit_on_out = false;
        force_on_out    = false;
        return;
    }
    llama_kv_tier_resolve_enabled(env_val, default_enabled, enabled_out, explicit_on_out, force_on_out);
}

// Default auto-engage rule (Jake 2026-12-15): under --kv-tier auto, stay on standard all-VRAM KV
// whenever the full requested context fits cleanly in available VRAM alongside weights + compute +
// hard VRAM reserve. Engage Dynamic Tiered KV ONLY when:
//   (1) full requested KV exceeds available post-weights VRAM minus reserve and compute slack, OR
//   (2) a sub-context GPU KV ceiling (--kv-gpu-tokens < n_ctx) was selected to preserve MoE expert cache, OR
//   (3) the memory fit, which keeps its own margin, found no room for the whole cache (llama_kv_tier_set_fit_short).
static inline bool llama_kv_tier_auto_needs_tier(
        int64_t full_kv_bytes,
        int64_t free_after_weights_bytes,
        int64_t hard_reserve_bytes,
        int64_t compute_slack_bytes,
        bool    has_sub_ctx_ceiling,
        bool    fit_short = false) {
    if (has_sub_ctx_ceiling) {
        return true;
    }
    if (full_kv_bytes <= 0 || free_after_weights_bytes < 0) {
        return false;
    }
    if (fit_short) {
        return true;
    }
    const int64_t res   = std::max<int64_t>(0, hard_reserve_bytes);
    const int64_t slack = std::max<int64_t>(0, compute_slack_bytes);
    const int64_t guard = (res > INT64_MAX - slack) ? INT64_MAX : (res + slack);
    const int64_t need  = (full_kv_bytes > INT64_MAX - guard) ? INT64_MAX : (full_kv_bytes + guard);
    return need > free_after_weights_bytes;
}

// GH #237: Drift margin above (cold_host_bytes + host_floor_bytes) required for --kv-tier auto to safely defer
// pinning the cold tier until mid-session Stage 2 cutover when an eager QSA CLOCK pinned-body fallback exists.
// Post-KV-init allocations (mmproj host weights, PLE warm cache, context checkpoints) plus OS/UI drift regularly
// consume 3-5 GiB on desktop machines; if remaining surplus is below max(4 GiB, cold_host_bytes), deferring Stage 2
// is highly likely to hit a host-RAM floor veto mid-session and dead-end at the Stage 1 VRAM cap.
static inline int64_t llama_kv_tier_auto_defer_drift_margin_bytes(int64_t cold_host_bytes) {
    constexpr int64_t kMinDriftMargin = 4096ll << 20; // 4 GiB
    return std::max<int64_t>(kMinDriftMargin, std::max<int64_t>(0, cold_host_bytes));
}

// GH #237: Decide whether --kv-tier auto should decline deferred Stage 1 VMM and commit the eager QSA CLOCK
// pinned host master at boot while host RAM is clean:
//   - Requires eager_qsa_fallback_ok (every eligible tier layer has a valid eager QSA CLOCK fallback),
//   - Requires known host_avail_bytes >= 0 and cold_host_bytes > 0,
//   - Requires the eager pin to pass the host RAM floor right now (avail - inflight - cold >= eff_floor),
//     so a dirty boot that cannot afford the eager pin stays on deferred Stage 1 instead of failing startup, AND
//   - Triggers iff the remaining post-pin surplus above eff_floor is below the drift margin.
static inline bool llama_kv_tier_auto_prefer_eager_qsa(
        int64_t cold_host_bytes,
        int64_t host_avail_bytes,
        int64_t host_inflight_bytes,
        int64_t host_floor_bytes,
        bool    eager_qsa_fallback_ok) {
    if (!eager_qsa_fallback_ok || cold_host_bytes <= 0 || host_avail_bytes < 0) {
        return false;
    }
    constexpr int64_t kEagerBootJitterGuard = 256ll << 20; // keep 256 MiB cushion above floor during 10-layer init
    const int64_t eff_floor = std::max<int64_t>(1ll << 30, host_floor_bytes);
    const int64_t inflight  = std::max<int64_t>(0, host_inflight_bytes);
    if (host_avail_bytes <= inflight) {
        return false;
    }
    const int64_t avail_net = host_avail_bytes - inflight;
    if (avail_net < cold_host_bytes) {
        return false;
    }
    const int64_t post_pin = avail_net - cold_host_bytes;
    if (post_pin < eff_floor + kEagerBootJitterGuard) {
        return false;
    }
    const int64_t surplus = post_pin - eff_floor;
    return surplus < llama_kv_tier_auto_defer_drift_margin_bytes(cold_host_bytes);
}

// GH #237: Structured refusal code when Dynamic Tiered KV rejects a batch (distinct from --ctx-size exhaustion).
enum llama_kv_tier_reject_code : int32_t {
    LLAMA_KV_TIER_REJECT_NONE               = 0,
    LLAMA_KV_TIER_REJECT_HOST_RAM_VETO_VRAM = 1, // Stage 2 vetoed by host RAM floor and Stage 1 hit VRAM cap
    LLAMA_KV_TIER_REJECT_VRAM_CAP           = 2, // Stage 1 VMM growth hit VRAM cap / OOM
    LLAMA_KV_TIER_REJECT_HOT_CEILING        = 3, // Explicit hot ceiling (--kv-gpu-tokens) reached and cutover unavailable
    LLAMA_KV_TIER_REJECT_META_OOM           = 4, // Stage 2/3 per-record metadata growth failed
    LLAMA_KV_TIER_REJECT_CUTOVER_FAILED     = 5, // Stage 2 cutover begin/step failed and Stage 1 fallback could not grow
};

static inline const char * llama_kv_tier_reject_default_message(llama_kv_tier_reject_code code) {
    switch (code) {
        case LLAMA_KV_TIER_REJECT_HOST_RAM_VETO_VRAM:
            return "KV cache tier capacity exhausted: GPU VRAM cap reached while host RAM spill is vetoed by the "
                   "host RAM safety floor (context is below --ctx-size). Free host RAM or VRAM, lower "
                   "LLAMA_KV_TIER_HOST_FLOOR_MIB, or restart with --kv-tier off.";
        case LLAMA_KV_TIER_REJECT_VRAM_CAP:
            return "KV cache tier capacity exhausted: GPU VRAM cap reached before --ctx-size. Free VRAM or "
                   "reduce context depth.";
        case LLAMA_KV_TIER_REJECT_HOT_CEILING:
            return "KV cache tier capacity exhausted: --kv-gpu-tokens hot ceiling reached while host spillover is "
                   "unavailable (context is below --ctx-size). Free host RAM, raise --kv-gpu-tokens, or restart "
                   "with --kv-tier off.";
        case LLAMA_KV_TIER_REJECT_META_OOM:
            return "KV cache tier capacity exhausted: failed to grow Stage 2/3 record metadata in GPU VRAM "
                   "(context is below --ctx-size).";
        case LLAMA_KV_TIER_REJECT_CUTOVER_FAILED:
            return "KV cache tier capacity exhausted: Stage 2 host-spill cutover failed and GPU VRAM cap was reached "
                   "(context is below --ctx-size). Free host RAM or VRAM, or restart with --kv-tier off.";
        case LLAMA_KV_TIER_REJECT_NONE:
        default:
            return "";
    }
}

// GH #237: Pure consistency predicate for preserving a server slot's intact cached prefix when a batch is rejected
// by Dynamic Tiered KV before compute (instead of calling prompt_clear() and destroying hundreds of thousands of
// already-decoded tokens). Returns true iff the slot's target (and optional draft) KV state exactly matches
// [0, target_pos) and keeping `n_keep` prompt tokens is safe.
static inline bool llama_kv_tier_slot_preserve_ok(
        bool    slot_eligible,
        int64_t target_pos,
        int64_t tgt_pos_max,
        bool    has_draft,
        int64_t dft_pos_max,
        size_t  n_keep,
        size_t  prompt_n_tokens) {
    if (!slot_eligible || target_pos <= 0 || tgt_pos_max < 0) {
        return false;
    }
    if (tgt_pos_max + 1 != target_pos) {
        return false;
    }
    if (has_draft && dft_pos_max != tgt_pos_max) {
        return false;
    }
    return n_keep > 0 && n_keep <= prompt_n_tokens;
}

// Stage 3 WDDM jitter debounce helper (pure helper for unit tests + llama_kv_tier_runtime::evaluate):
// Returns true iff Stage 3 should proceed with permanent hot-slot shrinking on this evaluation.
// Severe deficits (>= 256 MiB or free < eff_reserve/2) shrink immediately; small transient dips
// require `streak >= 2` consecutive evaluations so 1-step desktop/WDDM jitter never shrinks permanently.
static inline bool llama_kv_tier_stage3_should_shrink(
        int64_t  free_vram_bytes,
        int64_t  eff_reserve_bytes,
        uint32_t & pressure_streak) {
    if (free_vram_bytes < 0 || eff_reserve_bytes <= 0 || free_vram_bytes >= eff_reserve_bytes) {
        pressure_streak = 0;
        return false;
    }
    const int64_t deficit = eff_reserve_bytes - free_vram_bytes;
    ++pressure_streak;
    if (free_vram_bytes < eff_reserve_bytes / 2 || deficit >= (256ll << 20) || pressure_streak >= 2u) {
        pressure_streak = 0;
        return true;
    }
    return false;
}

const llama_kv_tier_config & llama_kv_tier_cfg();
// Test hook: override force_on without mutating env (-1 = use cfg, 0 = auto, 1 = force).
void llama_kv_tier_set_test_force_override(int mode);
// TEST-ONLY: 0 / 1 instead of LLAMA_FIT_CACHE_MARGIN, -1 = the environment
void llama_kv_tier_set_test_margin(int on);
bool llama_kv_tier_effective_force_on();

// Query live host RAM availability (/proc/meminfo MemAvailable on Linux; reclaimable-aware on Windows; -1 if unavailable).
int64_t llama_kv_tier_host_mem_available();
// Query total physical host RAM in bytes (-1 if unavailable).
int64_t llama_kv_tier_host_mem_total();
// Query current process-wide in-flight host RAM reservations (bytes) under the admission mutex.
int64_t llama_kv_tier_host_pinned_inflight();

    // Process-wide serialized host RAM reservation gate (H4): prevents concurrent contexts from
    // double-spending the configured host RAM floor (clamped to >= 1 GiB hard minimum).
// R3-M2: host_avail_override == INT64_MIN selects live /proc/meminfo probing; any negative value
// other than INT64_MIN (e.g., -1) injects an unreadable/unknown host RAM result (fails closed!).
bool llama_kv_tier_try_reserve_host_ram(int64_t bytes, int64_t floor_bytes, int64_t host_avail_override = INT64_MIN);
void llama_kv_tier_release_host_ram(int64_t bytes);

// GH #237: the resident (pinned host master) KV paths admit through ONE function: the scaled floor
// (llama_kv_resident_host_floor_bytes: 2 GiB on a 32 GiB host, LLAMA_KV_TIER_HOST_FLOOR_MIB overrides) plus a
// process-wide reservation, so two contexts built at the same time cannot both spend the same free RAM.
// The guard releases what it reserved when the constructor ends (allocated, or any throw).
struct llama_kv_resident_host_guard {
    int64_t reserved = 0;
    llama_kv_resident_host_guard() = default;
    llama_kv_resident_host_guard(const llama_kv_resident_host_guard &) = delete;
    llama_kv_resident_host_guard & operator=(const llama_kv_resident_host_guard &) = delete;
    ~llama_kv_resident_host_guard() { if (reserved > 0) { llama_kv_tier_release_host_ram(reserved); } }
};
int64_t llama_kv_resident_host_floor_now();
// true = admitted (reserved in `g`; host RAM unknown also admits, recorded) or false = floor veto. Measure, floor
// compare and reservation happen under one mutex.
// host_avail_override / floor_override are for tests (INT64_MIN / -1 = live / production floor).
bool llama_kv_resident_host_admit(int64_t bytes, llama_kv_resident_host_guard & g,
        int64_t host_avail_override = INT64_MIN, int64_t floor_override = -1);
// give back part of what `g` reserved (a provisional LSA-auto pick that was not used)
void llama_kv_resident_host_release(int64_t bytes, llama_kv_resident_host_guard & g);

// Query whether the device supports CUDA VMM tiered buffers, and build a single-device buffer type.
// Designed to compose cleanly with Phase 1's ggml_backend_meta_buffer_type_from_simple once merged.
bool llama_kv_tier_dev_vmm_available(ggml_backend_device * dev);
ggml_backend_buffer_type * llama_kv_tier_get_buffer_type(
        ggml_backend_device * dev, const llama_kv_tier_spec & spec);

// R6-M2: Pure restore-planning helper shared by llama_kv_cache::kv_tier_prepare_restore() and unit tests.
// Computes the exact physical sealed high-water mark across ALL live peer streams and the minimum
// physical group prefix needed to pop n_rec free records (descending-sorted free_list_desc) without
// discarding any peer stream's fragmented physical records!
template <typename RefT = uint16_t>
static inline bool llama_kv_tier_plan_restore_groups(
        bool                          paged,
        const std::vector<RefT>     & ref_counts,
        const std::vector<int32_t>  & free_list_desc,
        const std::vector<uint32_t> & stream_sealed_recs,
        uint32_t                      n_rec,
        uint32_t                    * out_groups_needed,
        uint32_t                    * out_live_sealed_recs) {
    uint32_t live_sealed_recs = 0;
    if (paged) {
        for (uint32_t r = 0; r < (uint32_t) ref_counts.size(); ++r) {
            if (ref_counts[r] > 0) {
                live_sealed_recs = r + 1u;
            }
        }
    } else {
        for (uint32_t sr : stream_sealed_recs) {
            live_sealed_recs = std::max(live_sealed_recs, sr);
        }
    }
    uint32_t groups_needed = std::max(live_sealed_recs, n_rec);
    if (paged) {
        if (n_rec > free_list_desc.size()) {
            return false;
        }
        uint32_t max_alloc_id = 0;
        for (size_t i = 0; i < n_rec; ++i) {
            const int32_t r = free_list_desc[free_list_desc.size() - 1u - i];
            if (r >= 0) {
                max_alloc_id = std::max(max_alloc_id, uint32_t(r) + 1u);
            }
        }
        groups_needed = std::max(live_sealed_recs, max_alloc_id);
    }
    if (out_groups_needed)    { *out_groups_needed    = groups_needed; }
    if (out_live_sealed_recs) { *out_live_sealed_recs = live_sealed_recs; }
    return true;
}

// Unified LSA/QSA importance-score plug-in: bind/unbind LSA unit-LSE or QSA indexer_score tensor.
void llama_kv_tier_bind_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells = 0, bool paged = false);
void llama_kv_tier_bind_qsa_scores(const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged,
        const ggml_tensor * pool_idxs, const ggml_tensor * pool_idxs_node, int pool_idxs_src,
        uint32_t n_kv_sentinel);
void llama_kv_tier_unbind_scores(ggml_backend_device * dev, const ggml_tensor * scores);

// Per-KV-cache runtime manager driving Stage 1 -> Stage 2 -> Stage 3 and Stage 3 -> Stage 1 reset.
class llama_kv_tier_runtime {
public:
    struct entry {
        ggml_backend_device * dev               = nullptr;
        ggml_backend        * owning_be         = nullptr; // M1: per-device owning backend for multi-GPU sync
        ggml_backend_buffer * buf               = nullptr;
        llama_kv_tier_spec    spec{};
        uint32_t              n_layers          = 0;
        uint32_t              total_records     = 0;
        uint32_t              mapped_groups     = 0;
        uint32_t              boot_groups       = 0;
        uint32_t              init_groups       = 0;
        uint32_t              stage             = LLAMA_KV_TIER_STAGE1_FULL_VRAM;
        int64_t               baseline_free       = -1;
        int64_t               synced_hard_reserve = 0;
        int64_t               total_vram          = 0;
        int64_t               hot_ceiling_cells    = 0;
        bool                  has_hot_ceiling      = false;
        bool                  hot_ceiling_explicit = true;  // GH #233: false for auto/default soft ceiling (relaxes on host veto)
        bool                  soft_ceiling_relaxed = false; // GH #233: true once soft ceiling relaxed on Stage 2 veto/failure
        bool                  explicit_full_gpu_kv = false; // GH #230: true when --kv-gpu-tokens >= n_ctx explicitly requests full GPU KV
        int64_t               floor_cells          = 0;     // per-entry floor override (0 = use cfg.floor_cells)
        bool                  draft_room_off       = false; // the card is too small to keep the draft model's room
        bool                  margin_off           = false; // LLAMA_FIT_CACHE_MARGIN: a prompt needed the margin, so the reserve is scaled as without it until the next reset
        bool                  tight_cutover        = false; // a cutover was refused: floor_cells may be a smaller one, the peak may borrow from the reserve
        int64_t               window_cells      = -1;    // M1-R13: winning per-entry window paired with floor_cells (-1 = use caller window)
        bool                  lsa_active        = false; // M1-R11: true iff at least one layer on this buffer uses LSA
        int64_t               pinned_committed  = 0;
        uint32_t              last_sealed_recs       = 0;  // R7-H1: tracks logical seal consumption rate across preallocated VMM intervals
        int64_t               s2_growth_rate         = 0;  // R7-H1: smoothed logical growth rate (bytes/step) in Stage 2
        uint32_t              stage3_pressure_streak = 0;  // WDDM jitter debounce counter for Stage 3 adaptive shrink
        int64_t               emergency_fail_us    = 0;       // time of the last failed emergency move (0 = none)
        int64_t               emergency_fail_free  = 0;       // free memory it was planned with
        bool                  host_veto_warned       = false;
        bool                  vmm_available          = false; // cached once in attach() to avoid per-step CUDA driver queries
        int64_t               last_probe_us          = 0;     // steady-state Stage 1 VRAM/host probe throttle timestamp
        bool                  last_headroom_ok       = false; // true when last Stage 1 probe had headroom > reserve + pressure span
        void                * stats_fn_cached        = nullptr; // cached ggml_backend_cuda_kv_tier_get_stats proc
    };

    ~llama_kv_tier_runtime();

    bool active() const { return !entries.empty(); }
    bool any_hybrid() const {
        for (const auto & e : entries) {
            if (e.stage != LLAMA_KV_TIER_STAGE1_FULL_VRAM) {
                return true;
            }
        }
        return false;
    }
    bool any_stage3_hybrid() const {
        for (const auto & e : entries) {
            if (e.stage == LLAMA_KV_TIER_STAGE3_HYBRID) {
                return true;
            }
        }
        return false;
    }
    // Live on-card pooled resident cells across Stage 3 entries (0 if all entries are in Stage 1/2).
    int64_t min_active_resident_cells() const;
    bool any_lsa_active() const {
        for (const auto & e : entries) {
            if (e.lsa_active) {
                return true;
            }
        }
        return false;
    }
    const std::vector<entry> & get_entries() const { return entries; }

    // Returns false if initial boot mapping failed (M2-R2: caller must fail construction cleanly).
    bool attach(ggml_backend_device * dev, ggml_backend_buffer * buf,
            const llama_kv_tier_spec & spec, uint32_t n_layers, uint32_t total_records,
            uint32_t initial_groups, int64_t hot_ceiling_cells = 0, bool has_hot_ceiling = false,
            int64_t floor_cells = 0, bool lsa_active = false, int64_t window_cells = -1,
            llama_kv_tier_ceiling_kind ceiling_kind = llama_kv_tier_ceiling_kind::user_explicit,
            bool explicit_full_gpu_kv = false);

    // Total host RAM bytes that Stage 1 entries will later pin upon Stage 2 cutover (0 once already pinned).
    size_t planned_deferred_host_bytes() const;

    // Extra VRAM headroom above currently boot-mapped VMM needed on `dev` so MoE expert cache
    // auto-sizing never starves Stage 2 cutover (controller hard VRAM margin gap + floor hot slots +
    // fixed meta + VMM rounding + hysteresis).
    size_t floor_reserve_extra_bytes(ggml_backend_device * dev, int64_t sinks_cells, int64_t tail_window_cells,
            int64_t moe_margin_bytes = 0, int64_t lsa_window_cells = 0, size_t * keep_part_out = nullptr) const;

    // VRAM headroom needed on `dev` so dynamic prompt ubatch sizing (`ub_fit_rows`) never forces an active
    // Stage 1 full-VRAM KV cache into Stage 2/3 host-RAM spill (or shrinks an active Stage 3 hot pool).
    // Accounts for actual pending sealed/group demand (`n_sealed_records`, `groups_needed`) matching `evaluate()`.
    // Returns true iff at least one tiered KV entry lives on `dev`.
    bool ub_headroom_bytes(ggml_backend_device * dev, int64_t sinks_cells, int64_t tail_window_cells,
            int64_t lsa_window_cells, uint32_t n_sealed_records, uint32_t groups_needed,
            size_t * full_stage1_out, size_t * min_headroom_out, bool * stage1_active_out) const;

    // M1: Associate each physical CUDA device with its owning ggml_backend for stream-scoped sync.
    void bind_backend(ggml_backend_device * dev, ggml_backend * be);

    // Returns the bytes on a device that the draft model's prompt buffer needs beyond what is allocated now.
    // evaluate() plans the move to host memory without them.
    void set_draft_room(std::function<int64_t(ggml_backend_device *, bool late)> fn) { draft_room_fn = std::move(fn); }

    // B2: Called at ubatch boundaries (prepare / update) outside graph capture.
    // Returns false if physical backing for `groups_needed` could NOT be secured (caller must reject ubatch!).
    bool evaluate(int64_t kv_size_cells, int64_t n_kv_cells, uint32_t n_sealed_records,
            uint32_t groups_needed, uint32_t n_active_streams,
            int64_t keep_cur_cells, int64_t sinks_cells, int64_t tail_window_cells,
            ggml_backend * fallback_be = nullptr, int64_t lsa_window_cells = 0);

    // B2: Allocation-time / seal-time backstop: verifies every Stage 1 buffer has at least `groups_needed` mapped
    // (or is in Stage 2/3 with host_dev backing). Returns false if mapping fails!
    bool ensure_groups(uint32_t groups_needed, ggml_backend * fallback_be = nullptr);
    // false: evaluate() starts no emergency move. For a caller that cannot refuse the batch.
    void set_emergency_allowed(bool allowed) { emergency_allowed_ = allowed; }
    // true: a compute buffer cannot grow. evaluate() moves every Stage 1 cache that can give back more than the move
    // takes, down to its floor (the size needed is not known), with no growth of its own pending, and finishes a move
    // in progress. No effect with LLAMA_KV_TIER_EMERGENCY_CUTOVER=0.
    void set_emergency_move(bool on) { emergency_move_ = on; }
    size_t stage3_count() const {
        return size_t(std::count_if(entries.begin(), entries.end(),
                [](const entry & e) { return e.stage == LLAMA_KV_TIER_STAGE3_HYBRID; }));
    }
    size_t stage1_count() const {
        return size_t(std::count_if(entries.begin(), entries.end(),
                [](const entry & e) { return e.stage == LLAMA_KV_TIER_STAGE1_FULL_VRAM; }));
    }

    // R4-H5 + R5-B1 + R5-H3: Plan restore residency BEFORE reading checkpoint body records:
    // preserves all `live_sealed_recs` across peer streams (zero-evac direct cutover ONLY when pool is empty!),
    // completes any pre-existing or newly entered Stage 2 evacuation to Stage 3, or stays in Stage 1 if it fits!
    bool prepare_restore(uint32_t groups_needed, uint32_t live_sealed_recs,
            int64_t kv_size_cells, int64_t n_kv_cells,
            int64_t sinks_cells, int64_t tail_window_cells, ggml_backend * fallback_be = nullptr,
            int64_t lsa_window_cells = 0);

    // Called on llama_kv_cache::clear() to cleanly reset Stage 3/2 -> Stage 1 and free pinned RAM.
    // Returns false if restoring Stage 1 boot mapping failed (surviving mapped prefix is still accurately tracked).
    bool reset(uint32_t initial_groups = 0, ggml_backend * fallback_be = nullptr);

    // Test hook: configure per-entry ceiling/floor and optional host/VRAM overrides (INT64_MIN = live probe).
    void set_test_overrides(int64_t ceiling_cells, int64_t floor_cells, int64_t host_avail_override = INT64_MIN,
            bool ceiling_explicit = true, int64_t free_vram_override = INT64_MIN);
    // TEST-ONLY: -1 = LLAMA_KV_TIER_LATE_CUTOVER from the environment, 0/1 = off/on for this runtime
    void set_test_late_cutover(int v) { late_cutover_test_ = v; }
    // 1: caches whose cells are all read (no LSA or QSA layers, no hot ceiling); 2: every cache.
    bool late_cutover_on(const entry & e) const;
    bool late_cutover_any() const; // one cache at least moves late

    // GH #237: Last batch rejection reason recorded by evaluate() / ensure_groups() (cleared at each call).
    void                      clear_last_reject() { last_reject_code_ = LLAMA_KV_TIER_REJECT_NONE; last_reject_msg_.clear(); }
    llama_kv_tier_reject_code last_reject_code() const { return last_reject_code_; }
    const char *              last_reject_message() const {
        if (!last_reject_msg_.empty()) { return last_reject_msg_.c_str(); }
        return llama_kv_tier_reject_default_message(last_reject_code_);
    }

    static void pause_push();
    static void pause_pop();
    static bool is_paused();

private:
    void set_last_reject(llama_kv_tier_reject_code code, const std::string & msg = {}) {
        if (last_reject_code_ == LLAMA_KV_TIER_REJECT_NONE && code != LLAMA_KV_TIER_REJECT_NONE) {
            last_reject_code_ = code;
            last_reject_msg_  = msg.empty() ? llama_kv_tier_reject_default_message(code) : msg;
        }
    }

    std::vector<entry>        entries;
    std::function<int64_t(ggml_backend_device *, bool)> draft_room_fn; // late: for layers that move late (late_cutover_on)
    bool                      emergency_allowed_   = true;
    bool                      emergency_move_      = false;
    int64_t                   host_avail_override_ = INT64_MIN;
    int64_t                   free_vram_override_  = INT64_MIN;
    int                       late_cutover_test_   = -1;
    llama_kv_tier_reject_code last_reject_code_    = LLAMA_KV_TIER_REJECT_NONE;
    std::string               last_reject_msg_;
};
