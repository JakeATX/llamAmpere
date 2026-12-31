#pragma once

// On-demand KV-to-MoE-Expert-Cache VRAM lending policy, configuration, and hysteresis controller (v0.9.3).
//
// Lets users boot SJ-KVaRN + host-MoE (`--cpu-moe`) models (such as Mistral 5 Nano or Inkling) with large
// reserved contexts (-c 524288 / -c 1048576) while physically backing only the active KV prefix (SJ-KVaRN
// sealed record groups + optional 8-bit indexer KV rows) in CUDA VMM buffers. The unmapped KV tail VRAM
// is immediately available to the MoE hot-expert cache at boot, and is reclaimed on demand BEFORE any KV
// write touches newly mapped pages:
//   1. Quiesce GPU / prefetch / ONEGRAPH worker & cancel pending verify snapshots.
//   2. Retire tail MoE expert slots [new_live, old_live) in slot maps & LRU/ARC, and cuMemUnmap their pages.
//   3. ONLY AFTER MoE tail pages are unmapped, map & zero-fill the newly needed KV VMM pages.
// When context shrinks (seq_rm / clear / ctx_shift), freed KV tail pages are unmapped (subject to hysteresis
// and cooldown to avoid VMM thrashing) and returned to the MoE cache as empty slots.
//
// Kill switch & controls:
//   LLAMA_KV_MOE_LEND=0            - disable completely (100% legacy static behavior)
//   LLAMA_KV_MOE_LEND=1            - force enable (including Windows WDDM opt-in when VMM is available)
//   LLAMA_DEFAULTS=legacy          - disables default-ON lending
//   LLAMA_KV_MOE_LEND_IDX=0        - disable 8-bit indexer KV lending independently (default ON with LEND)
//   LLAMA_KV_MOE_LEND_STEP=N       - KV mapping step in tokens (default 16384; honors LLAMA_ELASTIC_KV_STEP)
//   LLAMA_KV_MOE_LEND_HYST_STEPS=N - hysteresis margin in steps before shrinking KV / returning slots (default 2)
//   LLAMA_KV_MOE_LEND_COOLDOWN=N   - minimum decode calls after a reclaim before returning slots (default 8)
//
// Pure C++17 (no CUDA/ggml runtime dependencies) so tests/test-kv-moe-lend.cpp exercises the exact
// production controller and invariants on CPU.

#include "ggml-defaults.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Parse LLAMA_KV_MOE_LEND with explicit override support (used both from env and unit tests).
static inline bool llama_kv_moe_lend_enabled_from(
        const char * env_val,
        bool         defaults_legacy,
        bool         is_windows,
        bool       * explicit_out = nullptr) {
    if (explicit_out != nullptr) {
        *explicit_out = false;
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        if (explicit_out != nullptr) {
            *explicit_out = true;
        }
        return std::atoi(env_val) != 0;
    }
    if (defaults_legacy) {
        return false;
    }
    // Default-ON on both Linux and Windows WDDM (Win11 RTX 5070 s04 passed 6/6 incl. live reclaim);
    // LLAMA_KV_MOE_LEND=0 and LLAMA_DEFAULTS=legacy disable it.
    (void) is_windows;
    return true;
}

static inline bool llama_kv_moe_lend_enabled(bool * explicit_out = nullptr) {
#if defined(_WIN32)
    constexpr bool k_is_win = true;
#else
    constexpr bool k_is_win = false;
#endif
    return llama_kv_moe_lend_enabled_from(
            std::getenv("LLAMA_KV_MOE_LEND"),
            ggml_defaults_legacy(),
            k_is_win,
            explicit_out);
}

static inline bool llama_kv_moe_lend_idx_enabled() {
    if (!llama_kv_moe_lend_enabled()) {
        return false;
    }
    const char * e = std::getenv("LLAMA_KV_MOE_LEND_IDX");
    if (e != nullptr && e[0] != '\0') {
        return std::atoi(e) != 0;
    }
    return true;
}

static inline uint32_t llama_kv_moe_lend_step_pos() {
    const char * e = std::getenv("LLAMA_KV_MOE_LEND_STEP");
    if (e == nullptr || e[0] == '\0') {
        e = std::getenv("LLAMA_ELASTIC_KV_STEP");
    }
    if (e != nullptr && e[0] != '\0') {
        const long long v = std::strtoll(e, nullptr, 10);
        if (v >= 1024 && v <= 1048576) {
            return (uint32_t) v;
        }
    }
    return 16384u;
}

static inline uint32_t llama_kv_moe_lend_hyst_steps() {
    const char * e = std::getenv("LLAMA_KV_MOE_LEND_HYST_STEPS");
    if (e != nullptr && e[0] != '\0') {
        const long long v = std::strtoll(e, nullptr, 10);
        if (v >= 1 && v <= 64) {
            return (uint32_t) v;
        }
    }
    return 2u;
}

static inline uint32_t llama_kv_moe_lend_cooldown() {
    const char * e = std::getenv("LLAMA_KV_MOE_LEND_COOLDOWN");
    if (e != nullptr && e[0] != '\0') {
        const long long v = std::strtoll(e, nullptr, 10);
        if (v >= 0 && v <= 10000) {
            return (uint32_t) v;
        }
    }
    return 8u;
}

// Compute the safe MoE cache floor size at boot given:
//   moe_auto_bytes           : actual allocated MoE cache bytes (sized with kv_unmapped_at_boot_bytes free)
//   kv_unmapped_at_boot_bytes: total KV VMM bytes reserved but NOT mapped at boot (SJ-KVaRN body + indexer KV)
//   min_floor_bytes          : optional caller minimum floor (0 -> kvtail_arm enforces n_expert_used slots/group)
//
// Any byte of moe_auto_bytes above floor_bytes may sit on VRAM that reserved KV will later need;
// marking those slots as tail slots ensures KV can reclaim up to kv_unmapped_at_boot_bytes without
// rebuilding banks or violating the card's VRAM ceiling.
static inline size_t llama_kv_moe_lend_compute_floor_bytes(
        size_t moe_auto_bytes,
        size_t kv_unmapped_at_boot_bytes,
        size_t min_floor_bytes = 0) {
    if (moe_auto_bytes == 0 || kv_unmapped_at_boot_bytes == 0) {
        return moe_auto_bytes;
    }
    // Add a small 64 MiB page-rounding cushion so VMM 2 MiB granularity across KV layers never starves reclaim.
    constexpr size_t k_round_cushion = size_t(64) << 20;
    const size_t lend_with_pad = kv_unmapped_at_boot_bytes > SIZE_MAX - k_round_cushion
            ? SIZE_MAX
            : kv_unmapped_at_boot_bytes + k_round_cushion;
    const size_t raw_floor = moe_auto_bytes > lend_with_pad ? (moe_auto_bytes - lend_with_pad) : 0;
    const size_t clamped   = std::max(raw_floor, min_floor_bytes);
    return std::min(clamped, moe_auto_bytes);
}

// Round a requested KV cell/token count up to the mapping step, clamped to [min_cells, max_cells].
static inline uint32_t llama_kv_moe_lend_quantize_cells(
        uint32_t used_cells,
        uint32_t step_cells,
        uint32_t min_cells,
        uint32_t max_cells) {
    if (max_cells == 0) {
        return 0;
    }
    const uint32_t step = std::max<uint32_t>(1u, step_cells);
    const uint64_t q = used_cells == 0
            ? (uint64_t) min_cells
            : std::max<uint64_t>((uint64_t) min_cells, (((uint64_t) used_cells + step - 1u) / step) * step);
    return (uint32_t) std::min<uint64_t>(max_cells, q);
}

// Pure hysteresis & telemetry controller for on-demand KV <-> MoE cache lending.
struct llama_kv_moe_lender {
    bool     active            = false;
    uint32_t hyst_steps        = 2;     // minimum step drop before shrinking KV & returning slots
    uint32_t cooldown_calls    = 8;     // minimum prepare calls after a reclaim before returning slots
    uint32_t calls_since_drop  = 0;

    // Boot snapshot
    size_t   boot_kv_unmapped  = 0;
    size_t   boot_moe_bytes    = 0;
    size_t   boot_floor_bytes  = 0;
    int32_t  boot_live_slots   = 0;
    int32_t  boot_total_slots  = 0;
    int32_t  boot_floor_slots  = 0;

    // Runtime telemetry
    uint64_t n_reclaims        = 0;
    uint64_t n_returns         = 0;
    size_t   bytes_reclaimed   = 0;
    size_t   bytes_returned    = 0;
    uint32_t high_water_tokens = 0;
    size_t   high_water_kv_b   = 0;

    void init(
            size_t   kv_unmapped_boot,
            size_t   moe_bytes_boot,
            size_t   floor_bytes_boot,
            int32_t  live_slots_boot,
            int32_t  total_slots_boot,
            int32_t  floor_slots_boot,
            uint32_t hyst_steps_in     = 2u,
            uint32_t cooldown_calls_in = 8u) {
        active            = true;
        hyst_steps        = std::max<uint32_t>(1u, hyst_steps_in);
        cooldown_calls    = cooldown_calls_in;
        calls_since_drop  = cooldown_calls_in; // allow immediate return if caller clears right away
        boot_kv_unmapped  = kv_unmapped_boot;
        boot_moe_bytes    = moe_bytes_boot;
        boot_floor_bytes  = floor_bytes_boot;
        boot_live_slots   = live_slots_boot;
        boot_total_slots  = total_slots_boot;
        boot_floor_slots  = floor_slots_boot;
        n_reclaims        = 0;
        n_returns         = 0;
        bytes_reclaimed   = 0;
        bytes_returned    = 0;
        high_water_tokens = 0;
        high_water_kv_b   = 0;
    }

    void reset() {
        *this = llama_kv_moe_lender{};
    }

    void tick_call(uint32_t active_tokens, size_t kv_mapped_bytes) {
        if (!active) {
            return;
        }
        if (calls_since_drop < UINT32_MAX) {
            calls_since_drop++;
        }
        if (active_tokens > high_water_tokens) {
            high_water_tokens = active_tokens;
        }
        if (kv_mapped_bytes > high_water_kv_b) {
            high_water_kv_b = kv_mapped_bytes;
        }
    }

    void note_reclaim(size_t moe_freed_bytes, size_t kv_mapped_after, uint32_t active_tokens) {
        if (!active) {
            return;
        }
        calls_since_drop = 0;
        n_reclaims++;
        bytes_reclaimed += moe_freed_bytes;
        if (active_tokens > high_water_tokens) {
            high_water_tokens = active_tokens;
        }
        if (kv_mapped_after > high_water_kv_b) {
            high_water_kv_b = kv_mapped_after;
        }
    }

    void note_return(size_t moe_regrown_bytes) {
        if (!active) {
            return;
        }
        n_returns++;
        bytes_returned += moe_regrown_bytes;
    }

    // Hysteresis + cooldown decision for shrinking KV tail pages and returning them to MoE cache.
    //   have_units : currently mapped KV groups (or cells)
    //   want_units : required KV groups (or cells) for the current live context
    //   step_units : one KV mapping step in the same units
    //   boot_units : minimal boot floor in the same units
    //   full_reset : true when context was cleared / dropped back to <= boot_units
    bool should_shrink(
            uint32_t have_units,
            uint32_t want_units,
            uint32_t step_units,
            uint32_t boot_units,
            bool     full_reset = false) const {
        if (have_units <= want_units) {
            return false;
        }
        if (!active) {
            // Preserve legacy single-step shrink behavior when lender is not active.
            return true;
        }
        const bool is_reset = full_reset || want_units <= boot_units;
        if (is_reset) {
            // Full context clear / slot reset returns freed KV tail immediately without cooldown delay.
            return true;
        }
        if (calls_since_drop < cooldown_calls) {
            return false;
        }
        const uint64_t margin = (uint64_t) std::max<uint32_t>(1u, step_units) * std::max<uint32_t>(1u, hyst_steps);
        return (uint64_t) have_units >= (uint64_t) want_units + margin;
    }

    // Whether the MoE cache may regrow retired tail slots right now (e.g. after KV unmapped or clear()).
    bool can_return_to_moe(bool full_reset = false) const {
        if (!active) {
            return false;
        }
        return full_reset || calls_since_drop >= cooldown_calls;
    }
};

// Per-stream shrink planner for multi-stream elastic caches (e.g. 8-bit indexer KV):
// evaluates hysteresis & cooldown independently for each stream s, using boot_cells for stream 0
// and 0 for streams s > 0 so idle secondary streams can always unmap cleanly back to 0 MiB.
// Returns true if at least one stream shrinks; streams that do not qualify keep their current count.
static inline bool llama_kv_moe_lend_plan_stream_shrink(
        const llama_kv_moe_lender   & lender,
        const std::vector<uint32_t> & cur_cells,
        const std::vector<uint32_t> & want_cells,
        uint32_t                      step_cells,
        uint32_t                      boot_cells_s0,
        bool                          full_reset,
        std::vector<uint32_t>       & target_out) {
    target_out = cur_cells;
    bool any_shrink = false;
    const size_t ns = std::min(cur_cells.size(), want_cells.size());
    for (size_t s = 0; s < ns; ++s) {
        if (cur_cells[s] <= want_cells[s]) {
            continue;
        }
        const uint32_t boot_s = (s == 0 ? boot_cells_s0 : 0u);
        if (lender.should_shrink(cur_cells[s], want_cells[s], step_cells, boot_s, full_reset)) {
            target_out[s] = want_cells[s];
            any_shrink = true;
        }
    }
    return any_shrink;
}

// Decide whether a kvtail_drop() lowering a group's live slots from old_live -> new_live
// invalidates cached graphs / graph plans sized for batches up to max_batch.
static inline bool llama_kv_moe_lend_needs_graph_reset(
        int32_t old_live,
        int32_t new_live,
        int64_t max_batch,
        int64_t n_expert_used,
        int64_t ep_lim) {
    if (new_live >= old_live) {
        return false;
    }
    const int64_t batch_cap = (max_batch > 0 && n_expert_used > 0)
            ? std::min<int64_t>(max_batch * n_expert_used, ep_lim > 0 ? ep_lim : (max_batch * n_expert_used))
            : 0;
    return batch_cap > 0 && (int64_t) new_live < batch_cap;
}

// Compute post-resize re-arm decision (e.g. after B1 step-down resize() disarmed kvtail):
// returns true and writes new_floor_bytes if the cache still has bytes above the floor needed for
// remaining unmapped KV tail; returns false if the cache is already at or below that floor.
static inline bool llama_kv_moe_lend_rearm_floor(
        size_t   cur_moe_bytes,
        size_t   remaining_kv_unmapped_bytes,
        size_t & new_floor_bytes) {
    new_floor_bytes = cur_moe_bytes;
    if (cur_moe_bytes == 0 || remaining_kv_unmapped_bytes == 0) {
        return false;
    }
    new_floor_bytes = llama_kv_moe_lend_compute_floor_bytes(cur_moe_bytes, remaining_kv_unmapped_bytes, 0);
    return new_floor_bytes < cur_moe_bytes;
}

// Pure per-stream desired cell calculator for elastic contiguous 8-bit indexer KV caches.
// Shared directly between llama_kv_cache::elastic_idx_compute_want() and CPU regression tests:
//   - Merges per-stream used_max_p1 with optional batch extra_raw
//   - Applies pad_step rounding (nk_kv_pad_step) and step_cells quantization
//   - Retains source streams referenced by pending deferred seq_cp() chains (sc_ssrc -> sc_sdst)
//     so prepare/shrink never unmaps a pending copy source before update() runs
//   - Optionally applies active_sinfo n_kv across both explicit strm[] and [s0..s1]
static inline std::vector<uint32_t> llama_kv_moe_lend_compute_idx_want(
        uint32_t                      n_stream,
        uint32_t                      kv_rows,
        uint32_t                      pad_step,
        uint32_t                      step_cells,
        uint32_t                      boot_cells_s0,
        const std::vector<uint32_t> & used_p1,
        const std::vector<uint32_t> * extra_raw,
        const std::vector<uint32_t> & sc_ssrc,
        const std::vector<uint32_t> & sc_sdst,
        const std::vector<uint32_t> & sc_n_cells,
        uint32_t                      sinfo_n_kv,
        const std::vector<uint32_t> * sinfo_strms,
        uint32_t                      sinfo_s0,
        uint32_t                      sinfo_s1,
        bool                          has_sinfo_range,
        bool                        * full_reset_out = nullptr) {
    if (full_reset_out != nullptr) {
        *full_reset_out = true;
    }
    const uint32_t pad = std::max<uint32_t>(256u, pad_step);
    std::vector<uint32_t> want(n_stream, 0);
    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t used_end = s < used_p1.size() ? used_p1[s] : 0u;
        if (extra_raw != nullptr && s < extra_raw->size()) {
            used_end = std::max(used_end, (*extra_raw)[s]);
        }
        const uint32_t min_c = (s == 0 ? boot_cells_s0 : 0u);
        if (used_end > 0 || min_c > 0) {
            const uint32_t padded = used_end > 0
                    ? (uint32_t) std::min<uint64_t>(kv_rows, std::max<uint64_t>(pad, (((uint64_t) used_end + pad - 1u) / pad) * pad))
                    : 0u;
            want[s] = llama_kv_moe_lend_quantize_cells(padded, step_cells, min_c, kv_rows);
        }
    }
    // Retain source streams referenced by pending deferred seq_cp() chains (reverse order handles 0 -> 1 -> 2).
    {
        std::vector<uint32_t> chain_need = want;
        const size_t n_sc = std::min(sc_ssrc.size(), sc_sdst.size());
        for (size_t i = n_sc; i > 0; --i) {
            const size_t k = i - 1;
            const uint32_t ssrc = sc_ssrc[k];
            const uint32_t sdst = sc_sdst[k];
            if (ssrc < n_stream && sdst < n_stream) {
                const uint32_t copy_cells = (k < sc_n_cells.size())
                        ? sc_n_cells[k]
                        : (sdst < used_p1.size() ? used_p1[sdst] : 0u);
                const uint32_t need_cells = std::max(copy_cells, chain_need[sdst]);
                if (need_cells > 0) {
                    const uint32_t padded = (uint32_t) std::min<uint64_t>(kv_rows,
                            std::max<uint64_t>(pad, (((uint64_t) need_cells + pad - 1u) / pad) * pad));
                    const uint32_t q = llama_kv_moe_lend_quantize_cells(padded, step_cells, 0u, kv_rows);
                    chain_need[ssrc] = std::max(chain_need[ssrc], q);
                    want[ssrc]       = std::max(want[ssrc], q);
                }
            }
        }
    }
    if (sinfo_n_kv > 0) {
        if (sinfo_strms != nullptr) {
            for (const uint32_t s : *sinfo_strms) {
                if (s < n_stream) {
                    const uint32_t q = llama_kv_moe_lend_quantize_cells(sinfo_n_kv, step_cells, s == 0 ? boot_cells_s0 : 0u, kv_rows);
                    want[s] = std::max(want[s], q);
                }
            }
        }
        if (has_sinfo_range) {
            for (uint32_t s = sinfo_s0; s <= sinfo_s1 && s < n_stream; ++s) {
                const uint32_t q = llama_kv_moe_lend_quantize_cells(sinfo_n_kv, step_cells, s == 0 ? boot_cells_s0 : 0u, kv_rows);
                want[s] = std::max(want[s], q);
            }
        }
    }
    if (full_reset_out != nullptr) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            const uint32_t min_c = (s == 0 ? boot_cells_s0 : 0u);
            if (want[s] > min_c) {
                *full_reset_out = false;
                break;
            }
        }
    }
    return want;
}

// Raise per-stream shrink floors across streams spanned by a multi-stream batch so sync_idx_kv()
// never unmaps below the shared batch n_kv that vmm_preflight_sinfo() requires on the same turn.
// Leaves single-stream batches and full resets untouched so idle secondary streams still unmap to 0.
static inline void llama_kv_moe_lend_align_shared_batch_want(
        std::vector<uint32_t>      & want_cells,
        const std::vector<uint8_t> & in_batch,
        bool                         full_reset) {
    if (full_reset) {
        return;
    }
    const size_t ns = std::min(want_cells.size(), in_batch.size());
    size_t n_in = 0;
    size_t s0 = ns;
    size_t s1 = 0;
    uint32_t shared_max = 0;
    for (size_t s = 0; s < ns; ++s) {
        if (in_batch[s] != 0) {
            ++n_in;
            s0 = std::min(s0, s);
            s1 = std::max(s1, s);
            shared_max = std::max(shared_max, want_cells[s]);
        }
    }
    if (n_in <= 1 || shared_max == 0) {
        return;
    }
    for (size_t s = s0; s <= s1; ++s) {
        want_cells[s] = std::max(want_cells[s], shared_max);
    }
}

// Growth of the elastic KV that only the --fit-target margin refuses may eat into that margin, down to this much
// free VRAM. Windows keeps the margin used there with a display.
#ifdef _WIN32
static constexpr size_t LLAMA_KV_ELASTIC_HARD_FLOOR_MIB = 800;
#else
static constexpr size_t LLAMA_KV_ELASTIC_HARD_FLOOR_MIB = 500;
#endif

// The free VRAM a growth has to leave once nothing else can give room. `min_keep` (today's line) when nothing changes:
// switched off, or a --fit-target at or under `hard_floor`. Never under `margin` (the elastic KV's own margin).
static inline size_t llama_kv_elastic_soft_floor(size_t fit_floor, size_t min_keep, size_t margin, size_t hard_floor, bool on) {
    if (!on || fit_floor <= hard_floor) {
        return min_keep;
    }
    return std::min(min_keep, std::max(hard_floor, margin));
}

// Cap gate for elastic indexer KV mapping under a fit margin target:
// returns true when either no explicit fit floor is configured (fit_floor == 0) or
// dev_free retains at least min_keep bytes AFTER mapping `need + cushion` bytes.
static inline bool llama_kv_moe_lend_idx_fits_cap(
        size_t dev_free,
        size_t fit_floor,
        size_t min_keep,
        size_t need,
        size_t cushion = 0) {
    if (fit_floor == 0) {
        return true;
    }
    const size_t req = (SIZE_MAX - need < cushion) ? SIZE_MAX : (need + cushion);
    return dev_free >= min_keep && (dev_free - min_keep) >= req;
}

// Compute the maximum per-stream physical KV cell end after appending a batch.
// Used by non-paged elastic KV sizing so 2D/3D M-RoPE multi-image/video prompts
// (where physical KV cells run ahead of 1D temporal pos[0]) never under-map SJ-KVaRN VMM record groups.
static inline uint32_t llama_kv_moe_lend_body_cells_end(
        const std::vector<uint32_t> & stream_used_cells,
        const std::vector<uint32_t> & batch_stream_tokens) {
    uint64_t max_end = 0;
    const size_t ns = std::max(stream_used_cells.size(), batch_stream_tokens.size());
    for (size_t s = 0; s < ns; ++s) {
        const uint64_t cur = s < stream_used_cells.size()   ? (uint64_t) stream_used_cells[s]   : 0u;
        const uint64_t add = s < batch_stream_tokens.size() ? (uint64_t) batch_stream_tokens[s] : 0u;
        max_end = std::max(max_end, cur + add);
    }
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, max_end);
}

// Compute rounded-up SJ-KVaRN elastic VMM record group count covering physical cells [0, n_cells).
static inline uint32_t llama_kv_moe_lend_elastic_groups_for(
        uint32_t n_cells,
        uint32_t sink,
        uint32_t group,
        uint32_t elastic_step,
        uint32_t n_groups_max) {
    const uint64_t g = (n_cells > sink && group > 0)
            ? ((uint64_t) (n_cells - sink) + group - 1u) / group
            : 0u;
    const uint64_t r = elastic_step > 0 ? ((g + elastic_step - 1u) / elastic_step) * elastic_step : g;
    return (uint32_t) std::min<uint64_t>(n_groups_max, std::max<uint64_t>(r, elastic_step));
}
