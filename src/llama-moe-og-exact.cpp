// Exact router-first overlapped MoE miss copy for NemoChonk ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
// See src/llama-moe-og-exact.h and ggml/src/ggml-cuda/moe-og-exact.cu for full byte/time math and invariants.

#include "llama-moe-og-exact.h"
#include "llama-impl.h"

#include <cstdlib>
#include <cstring>

bool llama_moe_og_exact_enabled() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

bool llama_moe_og_exact_proj_enabled() {
    if (!llama_moe_og_exact_enabled()) {
        return false;
    }
    const char * e = getenv("LLAMA_NANO_EXACT_PF_PROJ");
    return e == nullptr || e[0] == '\0' || atoi(e) != 0;
}

bool llama_moe_og_exact_verify_enabled() {
    if (!llama_moe_og_exact_enabled()) {
        return false;
    }
    // S1: default OFF even when LLAMA_NANO_EXACT_PF=1 so plain decode reserves 0 staging slots (0 MiB VRAM tax).
    const char * e = getenv("LLAMA_NANO_EXACT_PF_VERIFY");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

int32_t llama_moe_og_exact_vstage_slots() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF_VSTAGE");
    if (!e || !e[0]) {
        return 30;
    }
    const int32_t v = (int32_t) atoi(e);
    return v < 0 ? 0 : (v > GGML_MOE_OG_MAX_IDS ? GGML_MOE_OG_MAX_IDS : v);
}

int32_t llama_moe_og_exact_blocks() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF_BLOCKS");
    if (!e || !e[0]) {
        return 16;
    }
    const int32_t v = (int32_t) atoi(e);
    return v < 1 ? 1 : (v > 64 ? 64 : v);
}

static ggml_tensor * build_exact_node(
        ggml_context * ctx,
        ggml_tensor  * src0,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        int32_t        op_mode,
        ggml_tensor  * src3 = nullptr) {
    if (!ctx || !src0 || !map || !ctrl || !ring_dev || !ggml_is_contiguous(src0) ||
            src0->type != GGML_TYPE_I32 || n_slots <= 0 || n_used <= 0) {
        return nullptr;
    }
    const int64_t n_ids = ggml_nelements(src0);
    if (n_ids < 1 || n_ids > GGML_MOE_OG_MAX_IDS) {
        return nullptr;
    }
    ggml_tensor * node = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    int32_t op_p[8] = { row, layer, n_slots, n_used, timeout_ms, op_mode, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
    memcpy(op_p + 6, &ring_i, sizeof(ring_i));
    memcpy(node->op_params, op_p, sizeof(op_p));
    node->op     = GGML_OP_MOE_OG_SLOTS;
    node->src[0] = src0;
    node->src[1] = map;
    node->src[2] = ctrl;
    node->src[3] = src3;
    return node;
}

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
        ggml_tensor  * down_bank) {
    return build_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_BEGIN, down_bank);
}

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
        ggml_tensor  * ids_keep) {
    return build_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT, ids_keep);
}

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
        ggml_tensor  * ids_keep) {
    return build_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT_UP, ids_keep);
}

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
        int32_t        timeout_ms) {
    return build_exact_node(ctx, up_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT_DOWN);
}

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
        int32_t        n_guaranteed) {
    ggml_tensor * node = build_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_VERIFY);
    if (node != nullptr) {
        const int32_t guar = n_guaranteed > 0 ? n_guaranteed : 1;
        memcpy((int32_t *) node->op_params + 8, &guar, sizeof(guar));
    }
    return node;
}

int32_t llama_moe_og_verify_classify(
        const int32_t             * ids,
        int32_t                     n_ids,
        int32_t                     n_used,
        int32_t                     n_expert,
        const int32_t             * slot_map_row,
        int32_t                     n_slots,
        int32_t                     n_guaranteed,
        llama_moe_og_verify_entry * out_entries,
        int32_t                     max_entries) {
    if (!ids || !out_entries || n_ids <= 0 || n_used <= 0 || n_expert <= 0 || max_entries <= 0) {
        return 0;
    }
    const int32_t guar = n_guaranteed > 0 ? n_guaranteed : 1;
    int32_t n_uniq = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) {
            continue;
        }
        const int32_t r = i / n_used;
        const uint64_t rbit = r < 64 ? (1ULL << r) : 0ULL;
        int32_t idx = -1;
        for (int32_t j = 0; j < n_uniq; ++j) {
            if (out_entries[j].expert == e) {
                idx = j;
                break;
            }
        }
        if (idx < 0) {
            if (n_uniq >= max_entries) {
                continue;
            }
            idx = n_uniq++;
            out_entries[idx].expert    = e;
            out_entries[idx].first_row = r;
            out_entries[idx].row_count = 1;
            out_entries[idx].row_mask  = rbit;
            out_entries[idx].action    = LLAMA_MOE_OG_VA_STAGE_SPEC;
        } else {
            if (r < out_entries[idx].first_row) {
                out_entries[idx].first_row = r;
            }
            if (rbit != 0ULL && (out_entries[idx].row_mask & rbit) == 0ULL) {
                out_entries[idx].row_mask  |= rbit;
                out_entries[idx].row_count += 1;
            }
        }
    }
    for (int32_t j = 0; j < n_uniq; ++j) {
        llama_moe_og_verify_entry & ent = out_entries[j];
        const bool resident = slot_map_row != nullptr && slot_map_row[ent.expert] >= 0 && slot_map_row[ent.expert] < n_slots;
        const bool guaranteed = ent.first_row < guar;
        if (resident) {
            ent.action = guaranteed ? LLAMA_MOE_OG_VA_HIT_GUAR : LLAMA_MOE_OG_VA_HIT_SPEC;
        } else if (guaranteed) {
            ent.action = LLAMA_MOE_OG_VA_ADMIT_GUAR;
        } else {
            // B5: speculative-only misses (even if reused across speculative rows) NEVER permanently admit during verify.
            ent.action = LLAMA_MOE_OG_VA_STAGE_SPEC;
        }
    }
    return n_uniq;
}

void llama_moe_og_exact_log_summary(const ggml_moe_og_exact_stats * stats) {
    if (stats == nullptr) {
        return;
    }
    const uint64_t layers = stats->layers_begun;
    if (layers == 0 && stats->misses == 0 && stats->errors == 0) {
        return;
    }
    const uint64_t total_routes  = stats->cache_hits + stats->misses;
    const double   hit_pct       = total_routes ? 100.0 * (double) stats->cache_hits / (double) total_routes : 0.0;
    const double   exact_cov_pct = stats->misses ? 100.0 * (double) stats->exact_hits / (double) stats->misses : 100.0;
    const double   mib           = (double) stats->copied_bytes / 1048576.0;
    const double   bytes_per_m   = stats->misses ? (double) stats->copied_bytes / (double) stats->misses : 0.0;
    const uint64_t miss_layers   = stats->layers_with_miss;
    const double   hidden_pct    = miss_layers ? 100.0 * (double) stats->ready_before_wait / (double) miss_layers : 100.0;
    const uint64_t up_tot        = stats->up_ready_before_wait + stats->up_waited_layers;
    const double   up_hidden_pct = up_tot ? 100.0 * (double) stats->up_ready_before_wait / (double) up_tot : 0.0;
    const double   avg_plan_us   = miss_layers ? ((double) stats->plan_wait_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_copy_us   = miss_layers ? ((double) stats->copy_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_win_us    = layers ? ((double) stats->overlap_window_ns / (double) layers) / 1000.0 : 0.0;
    const double   avg_stall_us  = miss_layers ? ((double) stats->wait_stall_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_ustall_us = up_tot ? ((double) stats->up_wait_stall_ns / (double) up_tot) / 1000.0 : 0.0;
    const double   eff_gbps      = stats->copy_ns ? ((double) stats->copied_bytes / (double) stats->copy_ns) : 0.0;

    LLAMA_LOG_WARN("llama_moe_og_exact: [NANO-EXACT-PF] layers=%llu (all_hit=%llu, miss_layers=%llu) "
            "cache_hits=%llu/%llu (%.2f%%) misses=%llu exact_hits=%llu/%llu (%.1f%%) still_missing=%llu "
            "copied_experts=%llu copied_descs=%llu copied_bytes=%llu (%.1f MiB, %.0f B/miss) "
            "hidden_layers=%llu/%llu (%.1f%% ready_before_wait, waited=%llu) "
            "up_hidden=%llu/%llu (%.1f%%) "
            "avg_us(window=%.1f, plan=%.1f, copy=%.1f, stall=%.1f, up_stall=%.1f, eff=%.1f GB/s) errors=%llu\n",
            (unsigned long long) layers,
            (unsigned long long) stats->layers_all_hit,
            (unsigned long long) miss_layers,
            (unsigned long long) stats->cache_hits,
            (unsigned long long) total_routes,
            hit_pct,
            (unsigned long long) stats->misses,
            (unsigned long long) stats->exact_hits,
            (unsigned long long) stats->misses,
            exact_cov_pct,
            (unsigned long long) stats->still_missing,
            (unsigned long long) stats->copied_experts,
            (unsigned long long) stats->copied_descs,
            (unsigned long long) stats->copied_bytes,
            mib,
            bytes_per_m,
            (unsigned long long) stats->ready_before_wait,
            (unsigned long long) miss_layers,
            hidden_pct,
            (unsigned long long) stats->waited_layers,
            (unsigned long long) stats->up_ready_before_wait,
            (unsigned long long) up_tot,
            up_hidden_pct,
            avg_win_us,
            avg_plan_us,
            avg_copy_us,
            avg_stall_us,
            avg_ustall_us,
            eff_gbps,
            (unsigned long long) stats->errors);
}

void llama_moe_og_verify_log_summary(const llama_moe_og_verify_stats & stats) {
    if (stats.lookups == 0) {
        return;
    }
    const uint64_t total_hits   = stats.hits_guar + stats.hits_spec;
    const uint64_t total_misses = stats.admit_guar + stats.staged_spec + stats.stage_overflow;
    const uint64_t total_uniq   = total_hits + total_misses;
    const double   hit_pct      = total_uniq ? 100.0 * (double) total_hits / (double) total_uniq : 0.0;
    const double   staged_pct   = total_misses ? 100.0 * (double) stats.staged_spec / (double) total_misses : 0.0;
    const double   avg_rows     = (double) stats.total_rows / (double) stats.lookups;
    const double   mib          = (double) stats.copied_bytes / 1048576.0;
    LLAMA_LOG_WARN("llama_moe_og_exact: [NANO-EXACT-PF-VERIFY] lookups=%llu avg_rows=%.2f "
            "commits=%llu (accepted_rows=%llu rejected_rows=%llu) "
            "uniq_hits=%llu/%llu (%.2f%%, guar=%llu spec=%llu) "
            "misses=%llu (admit_guar=%llu staged_spec=%llu [%.1f%%] overflow=%llu) "
            "copied_bytes=%llu (%.1f MiB)\n",
            (unsigned long long) stats.lookups,
            avg_rows,
            (unsigned long long) stats.committed_rounds,
            (unsigned long long) stats.committed_rows,
            (unsigned long long) stats.rejected_rows,
            (unsigned long long) total_hits,
            (unsigned long long) total_uniq,
            hit_pct,
            (unsigned long long) stats.hits_guar,
            (unsigned long long) stats.hits_spec,
            (unsigned long long) total_misses,
            (unsigned long long) stats.admit_guar,
            (unsigned long long) stats.staged_spec,
            staged_pct,
            (unsigned long long) stats.stage_overflow,
            (unsigned long long) stats.copied_bytes,
            mib);
}
