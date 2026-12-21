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
    // Safe default-ON on Linux; opt-in on Windows WDDM (LLAMA_KV_MOE_LEND=1) until Windows VMM smoke passes.
    return !is_windows;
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
