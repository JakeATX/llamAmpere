#pragma once

// Exact router-first overlapped MoE miss copy for NemoChonk ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
//
// ===================================================================================================
// BYTE / TIME MATH (NemoChonk Nano 95B-A7B, RTX 3090 / 3090 Ti sm_86, N=1 decode, 25% VRAM cache)
// ===================================================================================================
// - 28 MoE layers x 512 experts, top-10 active, ungated MXFP4 (up: 768x4096, down: 4096x768).
// - Per-expert bytes = 2 * (768 * 4096 / 32 * 17) = 3,342,336 B (3.1875 MiB, 3.342 MB).
// - At 21 GB/s PCIe4: 1 missing expert = 0.159 ms; 2 misses = 0.318 ms; 3 misses = 0.478 ms.
// - At 25% cache: ~36.4 misses/tok @32K (121.7 MB, ~5.80 ms serial), ~49.7 misses/tok @100K (166.1 MB, ~7.91 ms serial).
// - Overlap window per layer (after exact shortcut router top-10, before routed MUL_MAT_ID):
//     * GDN mixer (20 layers): ~0.25 ms mixer + 0.03 ms hc + 0.06 ms shared (50.3 MB BF16) + 0.01 ms latent = ~0.35 ms
//     * DSA mixer ( 8 layers): ~0.40-0.65 ms mixer + 0.03 ms hc + 0.06 ms shared + 0.01 ms latent = ~0.50-0.75 ms
// - Unified single mechanism: no speculative tail slots, no separate demand copy, no duplicate PCIe copies.
//   Expected hidden miss latency: ~5.2-6.1 ms/tok at 100K (~60-71% of serial copy+doorbell time).
//   Invariant: copied_experts == misses, exact_hits == misses, still_missing == 0, copied_bytes == misses * 3,342,336 B.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#endif

// Env gate: LLAMA_NANO_EXACT_PF=1 (default OFF). Requires LLAMA_MOE_ONEGRAPH=1 (or NANOOG auto ONEGRAPH).
bool llama_moe_og_exact_enabled();

static inline bool llama_moe_og_exact_placement_ok(size_t devices, bool tensor_split, size_t layers) {
    return devices == 1 && !tensor_split && ggml_moe_og_exact_layer_fits(layers, 0);
}

// Projection-level pipelining requires LLAMA_NANO_EXACT_PF_PROJ=1 and the master gate.
bool llama_moe_og_exact_proj_enabled();

// Verify-aware admission for MTP verify batches (Review Section 9, B5/S1/S2):
// Default OFF even when LLAMA_NANO_EXACT_PF=1 (S1: zero VRAM staging tax on plain decode).
// Opt in explicitly with LLAMA_NANO_EXACT_PF=1 LLAMA_NANO_EXACT_PF_VERIFY=1.
bool llama_moe_og_exact_verify_enabled();

// Temporary verify staging slot count per layer group: LLAMA_NANO_EXACT_PF_VSTAGE (default 30, clamped [0, 64]).
// 30 slots = 95.63 MiB on Nano, covering worst-case 4-row MTP verify (30 speculative routes) with 0 permanent eviction.
int32_t llama_moe_og_exact_vstage_slots();

// Blocker #5: normalize the effective verification prefix to 0 when verify is disabled/ineligible/insufficient-staging,
// or to verify_guaranteed (1..n_tokens-1) when single-sequence verify is active and covered by staging capacity.
int32_t llama_moe_og_effective_verify_prefix(
        bool    verify_enabled,
        int32_t verify_guaranteed,
        int32_t n_tokens,
        int32_t n_seqs_unq,
        int32_t n_expert_used,
        int32_t vstage_slots,
        int32_t verify_skip_prefix = 0,
        bool    verify_is_replay   = false);

// True when LLAMA_NANO_EXACT_PF=1 AND LLAMA_NANO_EXACT_PF_PROFILE=1 (default OFF: omits per-layer 1-thread
// arrival markers and optional timing instrumentation so production decode incurs zero profiling launch overhead).
bool llama_moe_og_exact_profile_enabled();

// Optional copy CTA count override: LLAMA_NANO_EXACT_PF_BLOCKS (default 16, clamped to [1, 64]).
int32_t llama_moe_og_exact_blocks();

// Low-latency user-space spin pause for the ONEGRAPH host worker during active decode windows
// (avoids per-iteration sched_yield() syscall jitter identified in adversarial review Finding G).
static inline void llama_moe_og_exact_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#endif
}

// Build EXACT_BEGIN node (op_mode == 2): runs right after exact router top-k before attention.
// Forks high-priority copy stream, plans via host ClassLRU, validates complete non-overlapping projection
// coverage against attached bank tensors src[3..5] (down_bank, up_bank, optional gate_bank), copies ONLY
// non-resident experts into permanent cache slots, updates device map, writes begin_slots [n_ids], and
// records ev_done. When proj_pipe is true (op_params[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE), splits the copy
// phase into up/gate -> ev_up_done followed by down -> ev_done for projection-level pipelining (Section 7.3).
ggml_tensor * llama_moe_og_exact_build_begin(
        ggml_context * ctx,
        ggml_tensor  * ids,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * down_bank = nullptr,
        ggml_tensor  * up_bank   = nullptr,
        ggml_tensor  * gate_bank = nullptr,
        bool           proj_pipe = false);

// Build EXACT_WAIT node (op_mode == 3): runs right before routed MUL_MAT_ID (after mixer + shared expert).
// Waits on ev_done on the compute stream, verifies slots < n_slots, updates exact-PF counters,
// and emits final slot vector [n_ids].
// `ids_keep` (optional, attached as src[3]) pins the router top-k IDs tensor alive in ggml_gallocr
// across the entire overlap window so mixer/shared scratch can never overwrite it while the copy stream reads it.
ggml_tensor * llama_moe_og_exact_build_wait(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep = nullptr);

// Build EXACT_WAIT_UP node (op_mode == 4, Section 7.3): joins ev_up_done immediately before up/gate MUL_MAT_ID
// so up/gate + activation execute while down slices are still copying on the copy stream.
ggml_tensor * llama_moe_og_exact_build_wait_up(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep = nullptr);

// Build EXACT_WAIT_DOWN node (op_mode == 5, Section 7.3): joins ev_done immediately before down MUL_MAT_ID
// (after up/gate + activation), verifies slots < n_slots, and commits exact-PF counters.
ggml_tensor * llama_moe_og_exact_build_wait_down(
        ggml_context * ctx,
        ggml_tensor  * up_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms);

// Build EXACT_VERIFY node (op_mode == 6, Section 9, B5/S2): acceptance-aware MTP verify lookup.
// Publishes all raw route IDs with GGML_MOE_OG_REC_VERIFY and explicit n_guaranteed committed prefix rows
// (op_params[8]) so the host planner admits ONLY guaranteed-row misses permanently, stages ALL
// speculative-only misses into temporary tail slots [n_slots, n_slots + n_vstage) with ZERO permanent
// eviction, and defers permanent CRF/LRU/clock accounting to llama_moe_verify_commit_v2(n_accepted_rows).
ggml_tensor * llama_moe_og_exact_build_verify(
        ggml_context * ctx,
        ggml_tensor  * ids,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        int32_t        n_guaranteed  = 1,
        ggml_tensor  * down_bank     = nullptr,
        ggml_tensor  * up_bank       = nullptr,
        ggml_tensor  * gate_bank     = nullptr,
        int32_t        n_skip_prefix = 0,
        bool           is_replay     = false);

// Shape, stride, alignment, row bounds, ring pointer, ID divisibility, mode, and bank validator
// mirroring the CUDA backend supports_op / pre-launch contract (Should-Fix #2).
bool llama_moe_og_exact_validate_op(const ggml_tensor * op);

// Preflight BOTH the actual EXACT_VERIFY op AND cached MUL_MAT_ID ops against `be` before binding verify metadata.
bool llama_moe_og_exact_preflight_layer_ops(
        ggml_backend_t        be,
        ggml_context        * probe_ctx,
        const ggml_tensor   * probe_verify_op,
        ggml_tensor         * probe_ids_2d,
        ggml_tensor * const * cached_experts,
        const uint8_t       * expert_is_down,
        size_t                n_experts);

// Exact physical byte span covered by expert slices [0..ne[2]-1] of a 3D host expert tensor
// (matches page-lock registration span even when nb[2] has inter-expert padding).
static inline size_t llama_moe_og_tensor_span(const ggml_tensor * w) {
    if (!w || w->ne[2] <= 0) {
        return 0;
    }
    return (size_t) (w->ne[2] - 1) * (size_t) w->nb[2] + (size_t) w->nb[1] * (size_t) w->ne[1];
}

// Blocker #4: gate ONEGRAPH HEAT observation strictly on exact execution so flag-off ONEGRAPH
// remains byte-identical to base (never mutating MCH1 heat files or warm-start rankings).
static inline bool llama_moe_og_should_observe_heat(bool exact_exec, int64_t plan_tok) {
    return exact_exec && plan_tok >= 1 && plan_tok <= 8;
}

// Blocker #7: when reconciliation or rollback alters ANY slot `s` (fill OR eviction) while a bank group
// is partially suspended (`is_partial`, retained prefix `[0..keep_n_ig)`), shrink `keep_n_ig` to the lowest
// modified slot so `kept_slots()` NEVER exposes unmaterialized/stale weights and `resume()` refills `[keep_n_ig..n_slots)`.
static inline bool llama_moe_og_invalidate_kept_prefix(
        int32_t       & keep_n_ig,
        const int32_t * old_key_of,
        const int32_t * new_key_of,
        int32_t         n_slots) {
    if (keep_n_ig <= 0 || !old_key_of || !new_key_of || n_slots <= 0) {
        return false;
    }
    const int32_t lim = keep_n_ig < n_slots ? keep_n_ig : n_slots;
    for (int32_t s = 0; s < lim; ++s) {
        if (old_key_of[s] != new_key_of[s]) {
            keep_n_ig = s;
            return true;
        }
    }
    return false;
}

// Per-projection bank geometry for complete non-overlapping copy span & source-identity validation (Blocker #2/#3).
static constexpr int32_t LLAMA_MOE_OG_EXACT_MAX_BANKS = 3;

struct llama_moe_og_proj_geom {
    uint64_t bank_base          = 0;     // device address of projection bank tensor
    uint64_t bank_stride        = 0;     // bytes per expert slot in bank (== expert_size)
    int32_t  max_slots          = 0;     // total slots in bank (permanent + tail/staging)
    uint64_t host_base          = 0;     // device alias of host expert base (non-zero when !ram_tier)
    uint64_t host_stride        = 0;     // bytes per expert in host tensor (w->nb[2])
    uint64_t host_bytes         = 0;     // exact physical tensor span (llama_moe_og_tensor_span)
    bool     is_down            = false;
    int32_t  bank_slot_idx      = -1;    // op->src[3+k] index: 0=down, 1=up, 2=gate
    bool     ram_tier           = false; // true when source comes from bounded RAM tier / staging
    bool     host_alias_invalid = false; // fail-closed: non-RAM host_base failed map_alias()
};

struct llama_moe_og_layer_geom {
    int32_t                n_proj            = 0;
    uint64_t               group_row_mask[2] = { 0ULL, 0ULL }; // canonical map rows sharing this bank group
    llama_moe_og_proj_geom proj[LLAMA_MOE_OG_EXACT_MAX_BANKS];
    std::vector<int32_t>   group_rows;
};

struct llama_moe_og_expected_fill {
    int32_t  expert = -1;
    int32_t  slot   = -1;
    // Optional exact per-projection device-aliased source address (required when proj[p].ram_tier is true).
    uint64_t expected_src[LLAMA_MOE_OG_EXACT_MAX_BANKS] = {};
};

// Validate that `copies[0..n_copy)` provide complete, non-overlapping source and destination span coverage
// for every planned (expert, slot) in `fills[0..n_fills)` across every projection in `geom` (accounting for
// coalesced multi-slot runs). Enforces fail-closed source identity for BOTH direct host experts AND RAM-tier
// staged experts; rejects missing projections, duplicates, overlaps, wrong slots, and swapped sources.
bool llama_moe_og_validate_copy_coverage(
        const llama_moe_og_layer_geom    & geom,
        const llama_moe_og_expected_fill * fills,
        int32_t                            n_fills,
        const ggml_moe_og_copy           * copies,
        int32_t                            n_copy,
        bool                               require_split_phases = false);

// Full pre-publish response validator (Blocker #2): validates wire updates, active route inverse ownership,
// unchanged active hits, distinct slots for distinct active experts, unique wire update keys, explicit
// invalidation of every displaced pooled owner in `pre_table`, and complete copy/source coverage — WITHOUT
// mutating `pre_table`. Populates `out_fills[0..out_n_fills)` for planned misses when non-null.
bool llama_moe_og_validate_response(
        const ggml_moe_og_rec                 & rec,
        bool                                    is_verify,
        int32_t                                 vstage_slots,
        int32_t                                 n_expert,
        int32_t                                 n_rows,
        const int32_t                         * pre_table,
        const llama_moe_og_layer_geom         * layer_geom,
        const std::pair<int32_t, int32_t>     * raw_upd,
        size_t                                  n_raw_upd,
        int32_t                                 has_out_slots,
        const int32_t                         * out_slots_buf,
        const ggml_moe_og_copy                * copies,
        size_t                                  n_copies,
        const llama_moe_og_expected_fill      * ram_fills,
        int32_t                                 n_ram_fills,
        int32_t                               & out_reason,
        int32_t                               & out_bad_k,
        int32_t                               & out_bad_v);

// Per-expert verify execution classification (B5: separates execution residency from permanent learning).
enum llama_moe_og_verify_action : uint8_t {
    LLAMA_MOE_OG_VA_HIT_GUAR   = 0, // resident hit on guaranteed row [0..n_guaranteed): protect; CRF/LRU at commit
    LLAMA_MOE_OG_VA_HIT_SPEC   = 1, // resident hit on speculative rows only: protect; CRF/LRU ONLY if row accepted
    LLAMA_MOE_OG_VA_ADMIT_GUAR = 2, // non-resident miss on guaranteed row: permanent ClassLRU admission; CRF at commit
    LLAMA_MOE_OG_VA_STAGE_SPEC = 3, // non-resident miss on speculative rows only (any reuse): temporary staging slot ONLY
};

struct llama_moe_og_verify_entry {
    int32_t                    expert;
    int32_t                    first_row;
    int32_t                    row_count;
    uint64_t                   row_mask;
    llama_moe_og_verify_action action;
};

// Pure classifier for MTP verify batches (n_ids = n_tokens * n_used): preserves exact row_mask,
// row_count, first_row, and residency without mutating cache state. Speculative-only routes
// (first_row >= n_guaranteed) are NEVER permanently admitted during verify (even if reused across
// multiple speculative rows). Returns unique active expert count.
int32_t llama_moe_og_verify_classify(
        const int32_t             * ids,
        int32_t                     n_ids,
        int32_t                     n_used,
        int32_t                     n_expert,
        const int32_t             * slot_map_row,
        int32_t                     n_slots,
        int32_t                     n_guaranteed,
        llama_moe_og_verify_entry * out_entries,
        int32_t                     max_entries,
        int32_t                     n_skip_prefix = 0);

// Host counters for acceptance-aware verify admission (printed at exit under [NANO-EXACT-PF-VERIFY]).
// Ordinary fallback rounds are counted ONLY in unsupported_* and NEVER mixed into acceptance-aware stats.
struct llama_moe_og_verify_stats {
    uint64_t lookups            = 0;
    uint64_t total_rows         = 0;
    uint64_t replay_lookups     = 0;
    uint64_t committed_rounds   = 0;
    uint64_t committed_rows     = 0;
    uint64_t rejected_rows      = 0;
    uint64_t hits_guar          = 0;
    uint64_t hits_spec          = 0;
    uint64_t admit_guar         = 0;
    uint64_t staged_spec        = 0;
    uint64_t stage_overflow     = 0;
    uint64_t copied_bytes       = 0;
    uint64_t reconciled_slots   = 0;
    uint64_t reconciled_bytes   = 0;
    uint64_t unsupported_width  = 0; // n_tokens * n_used > GGML_MOE_OG_MAX_IDS (e.g. width 7-8 on Nano)
    uint64_t unsupported_vstage = 0; // worst-case speculative misses > vstage_slots (e.g. width 5-6 at default 30)
    uint64_t unsupported_other  = 0; // multi-sequence, split ubatch, max_batch, or insufficient layer slot cap
    uint64_t unsupported_graph  = 0; // graph-construction fallback after preflight passed
};

struct llama_moe_og_stats {
    ggml_moe_og_exact_stats exact = {};
    llama_moe_og_verify_stats verify;
    int32_t slots = 0;
    int32_t filled = 0;
    int64_t clock = 0;
    size_t misses = 0;
    uint64_t visits = 0;
    uint64_t evictions = 0;
};

// Should-Fix #1: exact per-layer capacity predicate shared by verify preflight and get_slot_map().
// Mirrors get_slot_map(): n_tokens <= max_batch && min(n_tokens * n_expert_used, ep_lim) <= n_cap,
// plus live permanent-slot headroom for guaranteed/replay rows.
static inline bool llama_moe_og_verify_layer_fits(
        int64_t n_tokens,
        int64_t n_expert_used,
        int64_t ep_lim,
        int32_t max_batch,
        int32_t n_cap,
        int32_t live_slots,
        int32_t vstage_slots,
        bool    is_replay) {
    if (n_tokens <= 0 || n_expert_used <= 0 || ep_lim <= 0 || max_batch <= 0 || n_cap <= 0 || live_slots <= 0) {
        return false;
    }
    if (n_tokens > max_batch) {
        return false;
    }
    const int64_t total_ids = n_tokens * n_expert_used;
    const int64_t needed    = std::min<int64_t>(total_ids, ep_lim);
    if (needed > n_cap) {
        return false;
    }
    const int64_t min_perm = is_replay
            ? needed
            : std::max<int64_t>(0, total_ids - std::max<int32_t>(0, vstage_slots));
    return min_perm <= live_slots;
}

// Blocker #5/#6: separate per-sequence armed verify/replay requests, active submitted owner, and detached
// pending transactions (each stamped with an explicit monotonic caller-held generation token).
struct llama_moe_verify_routes {
    int32_t layer;
    int32_t used;
    std::vector<int32_t> ids;
};

struct llama_moe_verify_armed {
    uint64_t token         = 0;
    int32_t  n_skip_prefix = 0;
    int32_t  n_guaranteed  = 0;
    int32_t  n_total       = 0;
    bool     is_replay     = false;
    int32_t  collected     = 0;
    std::vector<llama_moe_verify_routes> routes;

    bool append(const std::vector<llama_moe_verify_routes> & batch, const std::vector<int32_t> & rows) {
        if (batch.empty() || rows.empty() || rows.size() > (size_t) (n_total - collected)) {
            return false;
        }
        if (routes.empty()) {
            for (const auto & src : batch) {
                routes.push_back({ src.layer, src.used, {} });
            }
        }
        if (routes.size() != batch.size()) {
            return false;
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto & src = batch[i];
            auto & dst = routes[i];
            if (src.layer != dst.layer || src.used != dst.used || src.used < 1) {
                return false;
            }
            for (int32_t row : rows) {
                if (row < 0 || (size_t) row >= src.ids.size() / src.used) {
                    return false;
                }
                const auto start = src.ids.begin() + (size_t) row * src.used;
                dst.ids.insert(dst.ids.end(), start, start + src.used);
            }
        }
        collected += (int32_t) rows.size();
        return true;
    }
};

struct llama_moe_verify_submitted {
    bool     active        = false;
    int32_t  seq_id        = -1;
    uint64_t token         = 0;
    int32_t  n_skip_prefix = 0;
    int32_t  n_guaranteed  = 0;
    int32_t  n_total       = 0;
    bool     is_replay     = false;
};

enum llama_moe_verify_reject_reason : int32_t {
    LLAMA_MOE_VR_NONE   = 0,
    LLAMA_MOE_VR_WIDTH  = 1, // exceeds GGML_MOE_OG_MAX_IDS (64)
    LLAMA_MOE_VR_VSTAGE = 2, // exceeds temporary staging slot budget
    LLAMA_MOE_VR_OTHER  = 3, // multi-seq / multi-ubatch / shape / max_batch / per-layer slot cap mismatch
    LLAMA_MOE_VR_GRAPH  = 4, // graph-construction fallback despite preflight passing
};

struct llama_moe_verify_tx_tracker {
    std::unordered_map<int32_t, llama_moe_verify_armed>      armed_by_seq;
    llama_moe_verify_submitted                               pending_submit;
    llama_moe_verify_submitted                               submitted;
    std::unordered_map<uint64_t, llama_moe_verify_submitted> detached_by_token;
    uint64_t                                                 next_token = 1;

    // Blocker #6: extended arm supporting both speculative verify (is_replay=false) and checkpoint replay
    // (is_replay=true with leading already-accounted prefix rows [0..n_skip_prefix)).
    uint64_t arm_ex(int32_t seq_id, int32_t n_skip_prefix, int32_t n_guaranteed, int32_t n_total, bool is_replay,
                    std::vector<llama_moe_verify_submitted> * out_leaked = nullptr) {
        if (submitted.active && submitted.seq_id == seq_id) {
            if (out_leaked) { out_leaked->push_back(submitted); }
            submitted = {};
        }
        for (auto it = detached_by_token.begin(); it != detached_by_token.end(); ) {
            if (it->second.seq_id == seq_id) {
                if (out_leaked) { out_leaked->push_back(it->second); }
                it = detached_by_token.erase(it);
            } else {
                ++it;
            }
        }
        const bool valid_verify = !is_replay && n_skip_prefix >= 0 && n_guaranteed >= 1 &&
                (int64_t) n_skip_prefix + n_guaranteed < n_total;
        const bool valid_replay = is_replay && n_skip_prefix >= 0 && n_guaranteed >= 1 &&
                (int64_t) n_skip_prefix + n_guaranteed == n_total && (n_skip_prefix > 0 || n_guaranteed >= 2);
        if (valid_verify || valid_replay) {
            const uint64_t tok = next_token++;
            armed_by_seq[seq_id] = { tok, n_skip_prefix, n_guaranteed, n_total, is_replay, 0, {} };
            return tok;
        }
        armed_by_seq.erase(seq_id);
        return 0;
    }

    uint64_t arm(int32_t seq_id, int32_t n_guaranteed, int32_t n_total,
                 std::vector<llama_moe_verify_submitted> * out_leaked = nullptr) {
        return arm_ex(seq_id, 0, n_guaranteed, n_total, false, out_leaked);
    }

    bool needs_collection(const int32_t * seq_ids, int32_t count, bool eligible, int32_t rows) const {
        for (int32_t i = 0; seq_ids && i < count; ++i) {
            const auto it = armed_by_seq.find(seq_ids[i]);
            if (it != armed_by_seq.end() && (it->second.is_replay || it->second.n_skip_prefix > 0 || it->second.collected > 0) &&
                    (!eligible || it->second.collected > 0 || it->second.n_total != rows)) {
                return true;
            }
        }
        return false;
    }

    // Bind verification/replay strictly to a complete single-ubatch, single-sequence decode.
    // For checkpoint replay (`is_replay == true`), binds `out_pending` even for wide batches (> 8 rows or
    // > 64 IDs) so host `copy()` / `og_serve()` snapshot + sequential accepted-only commit still run, while
    // returning `n_guaranteed > 0` iff the batch ALSO fits `EXACT_VERIFY`.
    int32_t bind_ubatch(
            bool                         single_ubatch_decode,
            bool                         single_seq,
            const int32_t              * seq_ids_unq,
            int32_t                      n_seqs_unq,
            int32_t                      n_tokens,
            bool                         eligible_base,
            int32_t                      n_expert_used,
            int32_t                      vstage_slots,
            int32_t                      min_live_slots,
            llama_moe_verify_submitted & out_pending,
            int32_t                    & out_reject_reason,
            bool                         cache_preflight_ok     = true,
            int32_t                      cache_preflight_reason = LLAMA_MOE_VR_NONE) {
        out_pending       = {};
        out_reject_reason = LLAMA_MOE_VR_NONE;
        if (!single_ubatch_decode || !single_seq || n_seqs_unq != 1 || seq_ids_unq == nullptr) {
            if (seq_ids_unq != nullptr && n_seqs_unq > 0) {
                for (int32_t i = 0; i < n_seqs_unq; ++i) {
                    if (armed_by_seq.erase(seq_ids_unq[i]) > 0) {
                        out_reject_reason = LLAMA_MOE_VR_OTHER;
                    }
                }
            }
            return 0;
        }
        const int32_t seq = seq_ids_unq[0];
        const auto it = armed_by_seq.find(seq);
        if (it == armed_by_seq.end()) {
            return 0; // ordinary single-sequence batch (not armed)
        }
        const llama_moe_verify_armed armed = it->second;
        armed_by_seq.erase(it);

        if (armed.is_replay) {
            if (n_tokens != armed.n_total || armed.n_skip_prefix < 0 || armed.n_guaranteed < 1 ||
                    armed.n_skip_prefix + armed.n_guaranteed != n_tokens || n_expert_used < 1) {
                out_reject_reason = LLAMA_MOE_VR_OTHER;
                return 0;
            }
            out_pending.active        = true;
            out_pending.seq_id        = seq;
            out_pending.token         = armed.token;
            out_pending.n_skip_prefix = armed.n_skip_prefix;
            out_pending.n_guaranteed  = armed.n_guaranteed;
            out_pending.n_total       = armed.n_total;
            out_pending.is_replay     = true;
            const int64_t total_ids = (int64_t) n_tokens * n_expert_used;
            if (eligible_base && cache_preflight_ok && n_tokens >= 2 && n_tokens <= 8 && total_ids <= GGML_MOE_OG_MAX_IDS &&
                    vstage_slots > 0 && (min_live_slots < 0 || total_ids - vstage_slots <= min_live_slots)) {
                return armed.n_guaranteed; // fits narrow EXACT_VERIFY
            }
            return 0; // wide/fallback replay executes via host copy()/og_serve() and reconciles sequentially at commit
        }

        if (!eligible_base || n_tokens != armed.n_total || armed.n_skip_prefix < 0 || armed.n_guaranteed < 1 ||
                armed.n_skip_prefix + armed.n_guaranteed >= n_tokens ||
                n_tokens < 2 || n_tokens > 8 || n_expert_used < 1) {
            out_reject_reason = LLAMA_MOE_VR_OTHER;
            return 0;
        }
        const int64_t total_ids = (int64_t) n_tokens * n_expert_used;
        if (total_ids > GGML_MOE_OG_MAX_IDS) {
            out_reject_reason = LLAMA_MOE_VR_WIDTH;
            return 0;
        }
        const int64_t spec_max = (int64_t) (n_tokens - armed.n_guaranteed) * n_expert_used;
        if (vstage_slots <= 0 || spec_max > vstage_slots) {
            out_reject_reason = LLAMA_MOE_VR_VSTAGE;
            return 0;
        }
        if (min_live_slots >= 0 && total_ids - vstage_slots > min_live_slots) {
            out_reject_reason = LLAMA_MOE_VR_OTHER;
            return 0;
        }
        if (!cache_preflight_ok) {
            out_reject_reason = (cache_preflight_reason != LLAMA_MOE_VR_NONE)
                    ? cache_preflight_reason : LLAMA_MOE_VR_OTHER;
            return 0;
        }
        out_pending.active        = true;
        out_pending.seq_id        = seq;
        out_pending.token         = armed.token;
        out_pending.n_skip_prefix = armed.n_skip_prefix;
        out_pending.n_guaranteed  = armed.n_guaranteed;
        out_pending.n_total       = armed.n_total;
        out_pending.is_replay     = false;
        return armed.n_guaranteed;
    }

    void mark_submitted(const llama_moe_verify_submitted & pending) {
        submitted = pending;
    }

    // Blocker #5: NEVER infer acceptance when an intervening graph starts!
    // Detach the active submitted round into `detached_by_token` so the cache rolls back any temporary
    // execution-slot borrows (0 inferred credit) while preserving route rows for explicit caller commit/cancel.
    bool detach_submitted_for_intervening_graph(llama_moe_verify_submitted & out_detached) {
        if (!submitted.active) {
            out_detached = {};
            return false;
        }
        out_detached = submitted;
        detached_by_token[submitted.token] = submitted;
        submitted = {};
        return true;
    }

    // Require exact (seq_id, token) match to commit or cancel. Stale or mismatched tokens return false
    // without touching newer arms, the active submitted owner, or any detached transaction.
    // Returns true if (seq_id, token) matched:
    //   - armed-only (unsubmitted): out_sub.active == false
    //   - active submitted:         out_sub.active == true, out_was_detached == false
    //   - detached pending:         out_sub.active == true, out_was_detached == true
    bool take_commit(int32_t seq_id, uint64_t token, llama_moe_verify_submitted & out_sub, bool & out_was_detached) {
        out_sub          = {};
        out_was_detached = false;
        if (token == 0) {
            return false;
        }
        const auto ait = armed_by_seq.find(seq_id);
        if (ait != armed_by_seq.end() && ait->second.token == token) {
            armed_by_seq.erase(ait);
            return true;
        }
        if (submitted.active && submitted.seq_id == seq_id && submitted.token == token) {
            out_sub   = submitted;
            submitted = {};
            return true;
        }
        const auto dit = detached_by_token.find(token);
        if (dit != detached_by_token.end() && dit->second.seq_id == seq_id) {
            out_sub          = dit->second;
            out_was_detached = true;
            detached_by_token.erase(dit);
            return true;
        }
        return false;
    }

    // A detached commit must land outside any newer snapshot or its credit will be rolled back with that snapshot.
    bool prepare_commit(int32_t seq_id, uint64_t token, int32_t accepted,
                        llama_moe_verify_submitted & owner, llama_moe_verify_submitted & rollback) {
        rollback = {};
        const auto prior = detached_by_token.find(token);
        const auto & target = prior == detached_by_token.end() ? submitted : prior->second;
        if (accepted < 0 || (accepted > 0 && (!target.active || target.token != token ||
                accepted > target.n_total - target.n_skip_prefix))) {
            return false;
        }
        bool detached = false;
        if (!take_commit(seq_id, token, owner, detached)) {
            return false;
        }
        if (detached && accepted > 0) {
            detach_submitted_for_intervening_graph(rollback);
        }
        return true;
    }

    // Blocker #7: cancel all armed, active submitted, and detached verify transactions before cache suspension/resize.
    void cancel_all() {
        armed_by_seq.clear();
        pending_submit = {};
        submitted = {};
        detached_by_token.clear();
    }
};

// Should-Fix #3: overflow-safe tick-to-nanosecond conversion shared across CUDA (%globaltimer, clock_khz==0)
// and cycle-counter backends (HIP/MUSA clock64(), clock_khz > 0 in kHz = cycles/ms).
static inline uint64_t llama_moe_og_exact_ticks_to_ns(uint64_t delta_ticks, uint64_t clock_khz) {
    if (clock_khz == 0ULL) {
        return delta_ticks;
    }
    const uint64_t q = delta_ticks / clock_khz;
    const uint64_t r = delta_ticks % clock_khz;
    return q * 1000000ULL + (r * 1000000ULL) / clock_khz;
}

// Print exit summary of exact-PF counters (layers, cache hits, misses, exact_hits, still_missing,
// copied_experts, copied_bytes, overlap ratio, average window / plan / copy durations, errors).
void llama_moe_og_exact_log_summary(const ggml_moe_og_exact_stats * stats);

// Print exit summary of verify-aware admission counters (no-op if lookups == 0).
void llama_moe_og_verify_log_summary(const llama_moe_og_verify_stats & stats);
