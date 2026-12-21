#pragma once

// Clean-room idle-window preemptible next-layer predictive MoE prefetch (LLAMA_MOE_IDLE_PREFETCH=1, default OFF).
//
// Design invariants (avoiding PCIe contention with exact demand copies):
//   1. Idle-window gating: speculative host->device copies start ONLY after layer L's exact demand copies complete
//      (demand_done_seq >= arm_seq) and while no new exact doorbell has fired (doorbell_seq == arm_seq).
//   2. Small-chunk preemption: each predicted missing expert is streamed in 512 KiB chunks (configurable 64..2048 KiB),
//      pacing at most one chunk in flight and checking the exact doorbell BEFORE every chunk. The instant layer L+1's
//      exact doorbell fires, streaming halts immediately and any partially copied slot is discarded (never published).
//   3. Zero-copy in-place takeover: experts that finished all chunks into the 16..32 slot staging ring (bank tail slots
//      [stage_base, stage_base + n_ring)) are marked READY and taken over in-place by slot index with 0 bytes copied.
//   4. Taken-slot protection: a TAKEN staging slot stays pinned while its consumer layer executes and is never reused
//      by the ring allocator until released.
//   5. Zero-alloc hot path: all predictor tables and staging-ring descriptors are flat arrays sized once at init().

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline bool llama_moe_idle_prefetch_enabled() {
    const char * e = getenv("LLAMA_MOE_IDLE_PREFETCH");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

// Staging ring slot count: default 24, clamped to [16, 32] and aligned to 4 ping-pong sets.
static inline int32_t llama_moe_idle_prefetch_slots() {
    const char * e = getenv("LLAMA_MOE_IDLE_PREFETCH_SLOTS");
    int32_t v = (e != nullptr && e[0] != '\0') ? atoi(e) : 24;
    if (v < 16) { v = 16; }
    if (v > 32) { v = 32; }
    return (v / 4) * 4;
}

// Chunk size in bytes: default 512 KiB (524288 B), clamped to [64 KiB, 2048 KiB].
static inline size_t llama_moe_idle_prefetch_chunk_bytes() {
    const char * e = getenv("LLAMA_MOE_IDLE_PREFETCH_CHUNK_KIB");
    int32_t kib = (e != nullptr && e[0] != '\0') ? atoi(e) : 512;
    if (kib < 64)   { kib = 64; }
    if (kib > 2048) { kib = 2048; }
    return (size_t) kib * 1024u;
}

// Max predicted missing experts per idle window: default 4, clamped to [1, 8].
static inline int32_t llama_moe_idle_prefetch_k() {
    const char * e = getenv("LLAMA_MOE_IDLE_PREFETCH_K");
    int32_t k = (e != nullptr && e[0] != '\0') ? atoi(e) : 4;
    if (k < 1) { k = 1; }
    if (k > 8) { k = 8; }
    return k;
}

enum moe_idle_slot_state : uint8_t {
    MOE_IDLE_SLOT_EMPTY   = 0,
    MOE_IDLE_SLOT_COPYING = 1, // in-flight chunks; NEVER eligible for takeover
    MOE_IDLE_SLOT_READY   = 2, // all chunks + projections complete; eligible for zero-copy takeover
    MOE_IDLE_SLOT_TAKEN   = 3, // claimed by active layer; protected from overwrite until release_layer()
};

struct moe_idle_staging_slot {
    moe_idle_slot_state state        = MOE_IDLE_SLOT_EMPTY;
    int32_t             layer        = -1;
    int32_t             expert       = -1;
    uint64_t            epoch        = 0;
    size_t              bytes_total  = 0;
    size_t              bytes_copied = 0;
};

struct moe_idle_prefetch_stats {
    uint64_t issued         = 0; // total expert prefetch starts
    uint64_t completed      = 0; // experts that completed all chunks into READY
    uint64_t taken          = 0; // READY experts taken over in-place (zero-copy)
    uint64_t wasted         = 0; // issued experts discarded on preemption or evicted unused from READY
    uint64_t preempted      = 0; // expert copies halted mid-flight or aborted before start by doorbell
    uint64_t chunks_copied  = 0; // individual chunk transfers executed
    uint64_t chunks_aborted = 0; // remaining chunks skipped upon preemption
    uint64_t bytes_copied   = 0; // total H2D bytes transferred by idle prefetch
    uint64_t bytes_saved    = 0; // total demand H2D bytes eliminated via zero-copy takeover
};

enum moe_idle_window_result : int32_t {
    MOE_IDLE_RES_DONE      = 0, // finished all predicted experts within idle window
    MOE_IDLE_RES_BUSY      = 1, // demand copies had not finished yet (0 chunks issued)
    MOE_IDLE_RES_PREEMPTED = 2, // halted immediately when exact doorbell advanced
    MOE_IDLE_RES_FULL      = 3, // all staging slots currently TAKEN by active compute
};

struct moe_idle_prefetch_engine {
    static constexpr int32_t MAX_LAST_ROUTES = 16;

    int32_t n_layer     = 0;
    int32_t n_expert    = 0;
    int32_t n_ring      = 0;
    int32_t stage_base  = 0;
    size_t  chunk_bytes = 524288u; // 512 KiB
    int32_t ring_cursor = 0;

    std::vector<moe_idle_staging_slot> ring;

    // Lightweight per-(layer, expert) recency/frequency predictor + optional router lookahead override.
    std::vector<float>   pred_score;       // [n_layer * n_expert] exponentially decayed selection score
    std::vector<int32_t> last_routes;      // [n_layer * MAX_LAST_ROUTES] most recent decode routes per layer
    std::vector<int32_t> last_route_count; // [n_layer]
    std::vector<int32_t> router_pred;      // [n_layer * MAX_LAST_ROUTES] optional router[L+1] lookahead experts
    std::vector<int32_t> router_pred_n;    // [n_layer]
    std::vector<uint64_t> router_pred_ep;  // [n_layer]

    moe_idle_prefetch_stats stats;

    void init(int32_t layers, int32_t experts, int32_t ring_slots, int32_t bank_stage_base, size_t chunk_sz = 524288u) {
        n_layer     = std::max<int32_t>(0, layers);
        n_expert    = std::max<int32_t>(0, experts);
        n_ring      = std::clamp<int32_t>(ring_slots, 16, 32);
        stage_base  = std::max<int32_t>(0, bank_stage_base);
        chunk_bytes = std::clamp<size_t>(chunk_sz, 64u * 1024u, 2048u * 1024u);
        ring_cursor = 0;

        ring.assign((size_t) n_ring, moe_idle_staging_slot{});
        const size_t n_keys = (size_t) n_layer * (size_t) n_expert;
        pred_score.assign(n_keys, 0.0f);
        last_routes.assign((size_t) n_layer * MAX_LAST_ROUTES, -1);
        last_route_count.assign((size_t) n_layer, 0);
        router_pred.assign((size_t) n_layer * MAX_LAST_ROUTES, -1);
        router_pred_n.assign((size_t) n_layer, 0);
        router_pred_ep.assign((size_t) n_layer, 0);
        stats = {};
    }

    // Record exact routed experts observed for layer il (decode step) to guide next-token temporal prediction.
    void observe_layer(int32_t il, const int32_t * ids, int32_t n_ids) {
        if (il < 0 || il >= n_layer || ids == nullptr || n_ids <= 0) {
            return;
        }
        float * scores = pred_score.data() + (size_t) il * (size_t) n_expert;
        // Mild decay of previously active routes only (O(n_ids) instead of O(n_expert)).
        const int32_t prev_n = last_route_count[il];
        int32_t * lr = last_routes.data() + (size_t) il * MAX_LAST_ROUTES;
        for (int32_t i = 0; i < prev_n; ++i) {
            const int32_t pe = lr[i];
            if (pe >= 0 && pe < n_expert) {
                scores[pe] *= 0.90f;
            }
        }
        int32_t n_rec = 0;
        for (int32_t i = 0; i < n_ids && n_rec < MAX_LAST_ROUTES; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            bool dup = false;
            for (int32_t j = 0; j < n_rec; ++j) {
                if (lr[j] == e) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                lr[n_rec++] = e;
                scores[e] = scores[e] * 0.95f + 1.0f;
            }
        }
        last_route_count[il] = n_rec;
    }

    // Optional router[L+1] lookahead hook: registers top predicted experts for tgt_il at given epoch.
    void set_router_prediction(int32_t tgt_il, const int32_t * experts, int32_t n_pred, uint64_t epoch) {
        if (tgt_il < 0 || tgt_il >= n_layer || experts == nullptr || n_pred <= 0) {
            return;
        }
        int32_t * dst = router_pred.data() + (size_t) tgt_il * MAX_LAST_ROUTES;
        int32_t cnt = 0;
        for (int32_t i = 0; i < n_pred && cnt < MAX_LAST_ROUTES; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            bool dup = false;
            for (int32_t j = 0; j < cnt; ++j) {
                if (dst[j] == e) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                dst[cnt++] = e;
            }
        }
        router_pred_n[tgt_il]  = cnt;
        router_pred_ep[tgt_il] = epoch;
    }

    bool is_staged_ready(int32_t il, int32_t expert) const {
        for (int32_t i = 0; i < n_ring; ++i) {
            if (ring[i].state == MOE_IDLE_SLOT_READY && ring[i].layer == il && ring[i].expert == expert) {
                return true;
            }
        }
        return false;
    }

    // Predict up to max_k non-resident experts for next_il (not in permanent cache and not already READY in staging).
    // Uses fresh router[next_il] prediction when available; otherwise falls back to last-step temporal routes ranked by score.
    int32_t predict_next_missing(
            int32_t         next_il,
            const int32_t * next_slot_map,
            int32_t         n_slots,
            int32_t         max_k,
            int32_t       * out_experts,
            uint64_t        min_router_epoch = 0) const {
        if (next_il < 0 || next_il >= n_layer || next_slot_map == nullptr || out_experts == nullptr || max_k <= 0) {
            return 0;
        }
        int32_t n_out = 0;
        auto try_add = [&](int32_t e) {
            if (n_out >= max_k || e < 0 || e >= n_expert) {
                return;
            }
            if (next_slot_map[e] >= 0 && next_slot_map[e] < n_slots) {
                return; // already resident in permanent VRAM cache
            }
            if (is_staged_ready(next_il, e)) {
                return; // already READY in staging ring
            }
            for (int32_t j = 0; j < n_out; ++j) {
                if (out_experts[j] == e) {
                    return;
                }
            }
            out_experts[n_out++] = e;
        };

        // 1. Fresh router[L+1] lookahead predictions take priority.
        if (router_pred_n[next_il] > 0 && router_pred_ep[next_il] >= min_router_epoch && min_router_epoch > 0) {
            const int32_t * rp = router_pred.data() + (size_t) next_il * MAX_LAST_ROUTES;
            for (int32_t i = 0; i < router_pred_n[next_il] && n_out < max_k; ++i) {
                try_add(rp[i]);
            }
            if (n_out >= max_k) {
                return n_out;
            }
        }

        // 2. Fallback: layer next_il's most recent routes ordered by descending decayed score.
        const int32_t n_last = last_route_count[next_il];
        if (n_last > 0) {
            const int32_t * lr = last_routes.data() + (size_t) next_il * MAX_LAST_ROUTES;
            const float   * sc = pred_score.data() + (size_t) next_il * (size_t) n_expert;
            int32_t order[MAX_LAST_ROUTES];
            for (int32_t i = 0; i < n_last; ++i) {
                order[i] = lr[i];
            }
            std::sort(order, order + n_last, [&](int32_t a, int32_t b) {
                return sc[a] != sc[b] ? sc[a] > sc[b] : a < b;
            });
            for (int32_t i = 0; i < n_last && n_out < max_k; ++i) {
                try_add(order[i]);
            }
        }
        return n_out;
    }

    // Allocate next usable staging slot in ring order, skipping TAKEN slots.
    // Evicting an unused READY slot counts as wasted. Returns -1 if every slot is TAKEN.
    int32_t alloc_slot() {
        for (int32_t step = 0; step < n_ring; ++step) {
            const int32_t idx = (ring_cursor + step) % n_ring;
            if (ring[idx].state == MOE_IDLE_SLOT_EMPTY) {
                ring_cursor = (idx + 1) % n_ring;
                return idx;
            }
        }
        for (int32_t step = 0; step < n_ring; ++step) {
            const int32_t idx = (ring_cursor + step) % n_ring;
            if (ring[idx].state == MOE_IDLE_SLOT_READY) {
                stats.wasted++;
                ring[idx] = moe_idle_staging_slot{};
                ring_cursor = (idx + 1) % n_ring;
                return idx;
            }
        }
        return -1;
    }

    // Stream predicted experts for next_il in chunk_bytes (512 KiB) slices ONLY after demand_done_seq >= arm_seq,
    // halting the instant doorbell_seq_fn() != arm_seq.
    //   copy_chunk_fn(bank_slot, layer, expert, byte_offset, nbytes) -> bool (true on success)
    template <typename DoorbellFn, typename CopyChunkFn>
    moe_idle_window_result run_idle_window(
            uint64_t        arm_seq,
            uint64_t        demand_done_seq,
            int32_t         next_il,
            const int32_t * pred_experts,
            int32_t         n_pred,
            size_t          expert_bytes,
            DoorbellFn &&   doorbell_seq_fn,
            CopyChunkFn &&  copy_chunk_fn) {
        if (n_pred <= 0 || expert_bytes == 0 || next_il < 0 || next_il >= n_layer) {
            return MOE_IDLE_RES_DONE;
        }
        // Invariant 1: NEVER issue a speculative copy while layer L's exact demand copies are still in flight.
        if (demand_done_seq < arm_seq) {
            return MOE_IDLE_RES_BUSY;
        }
        // Invariant 2: halt immediately if layer L+1's exact doorbell already fired before first chunk.
        if (doorbell_seq_fn() != arm_seq) {
            stats.preempted += (uint64_t) n_pred;
            const uint64_t chunks_per_exp = (expert_bytes + chunk_bytes - 1u) / chunk_bytes;
            stats.chunks_aborted += (uint64_t) n_pred * chunks_per_exp;
            return MOE_IDLE_RES_PREEMPTED;
        }

        const size_t total_chunks = (expert_bytes + chunk_bytes - 1u) / chunk_bytes;
        for (int32_t i = 0; i < n_pred; ++i) {
            const int32_t e = pred_experts[i];
            if (e < 0 || e >= n_expert || is_staged_ready(next_il, e)) {
                continue;
            }
            if (doorbell_seq_fn() != arm_seq) {
                stats.preempted++;
                stats.chunks_aborted += (uint64_t) (n_pred - i) * (uint64_t) total_chunks;
                return MOE_IDLE_RES_PREEMPTED;
            }
            const int32_t idx = alloc_slot();
            if (idx < 0) {
                return MOE_IDLE_RES_FULL;
            }

            moe_idle_staging_slot & sl = ring[idx];
            sl.state        = MOE_IDLE_SLOT_COPYING;
            sl.layer        = next_il;
            sl.expert       = e;
            sl.epoch        = arm_seq;
            sl.bytes_total  = expert_bytes;
            sl.bytes_copied = 0;
            stats.issued++;

            const int32_t bank_slot = stage_base + idx;
            bool aborted = false;
            for (size_t ci = 0; ci < total_chunks; ++ci) {
                // Check exact doorbell BEFORE every 512 KiB chunk.
                if (doorbell_seq_fn() != arm_seq) {
                    stats.preempted++;
                    stats.wasted++;
                    stats.chunks_aborted += (uint64_t) (total_chunks - ci) +
                                            (uint64_t) (n_pred - i - 1) * (uint64_t) total_chunks;
                    sl = moe_idle_staging_slot{}; // discard partial slot; NEVER mark READY
                    aborted = true;
                    break;
                }
                const size_t off = ci * chunk_bytes;
                const size_t len = std::min<size_t>(chunk_bytes, expert_bytes - off);
                if (!copy_chunk_fn(bank_slot, next_il, e, off, len)) {
                    stats.wasted++;
                    stats.chunks_aborted += (uint64_t) (total_chunks - ci);
                    sl = moe_idle_staging_slot{};
                    aborted = true;
                    break;
                }
                sl.bytes_copied += len;
                stats.chunks_copied++;
                stats.bytes_copied += len;
            }
            if (aborted) {
                return MOE_IDLE_RES_PREEMPTED;
            }
            // All chunks completed cleanly: atomically publish READY for zero-copy takeover.
            sl.state = MOE_IDLE_SLOT_READY;
            stats.completed++;
        }
        return MOE_IDLE_RES_DONE;
    }

    // In-place zero-copy takeover: succeeds ONLY if (il, expert) completed all chunks (MOE_IDLE_SLOT_READY).
    // Pins slot as TAKEN until release_layer(il) so the staging ring cannot overwrite it during MUL_MAT_ID.
    bool try_takeover(int32_t il, int32_t expert, int32_t & out_bank_slot) {
        out_bank_slot = -1;
        for (int32_t i = 0; i < n_ring; ++i) {
            moe_idle_staging_slot & sl = ring[i];
            if (sl.state == MOE_IDLE_SLOT_READY && sl.layer == il && sl.expert == expert) {
                sl.state      = MOE_IDLE_SLOT_TAKEN;
                out_bank_slot = stage_base + i;
                stats.taken++;
                stats.bytes_saved += sl.bytes_total;
                return true;
            }
        }
        return false;
    }

    // Release TAKEN slots owned by layer il once layer il's expert compute completes.
    void release_layer(int32_t il) {
        for (int32_t i = 0; i < n_ring; ++i) {
            if (ring[i].state == MOE_IDLE_SLOT_TAKEN && ring[i].layer == il) {
                ring[i] = moe_idle_staging_slot{};
            }
        }
    }

    // Reset all staging slots (e.g. on suspend/resize/teardown); counts unconsumed READY slots as wasted.
    void flush_all() {
        for (int32_t i = 0; i < n_ring; ++i) {
            if (ring[i].state == MOE_IDLE_SLOT_READY) {
                stats.wasted++;
            }
            ring[i] = moe_idle_staging_slot{};
        }
    }

    bool verify_invariants() const {
        if ((int32_t) ring.size() != n_ring || n_ring < 16 || n_ring > 32) {
            return false;
        }
        uint64_t ready_cnt = 0;
        for (int32_t i = 0; i < n_ring; ++i) {
            const auto & sl = ring[i];
            if (sl.state == MOE_IDLE_SLOT_COPYING) {
                return false; // COPYING must never escape run_idle_window
            }
            if (sl.state == MOE_IDLE_SLOT_READY) {
                if (sl.bytes_copied != sl.bytes_total || sl.bytes_total == 0 || sl.layer < 0 || sl.expert < 0) {
                    return false;
                }
                ready_cnt++;
                for (int32_t j = i + 1; j < n_ring; ++j) {
                    if (ring[j].state == MOE_IDLE_SLOT_READY &&
                            ring[j].layer == sl.layer && ring[j].expert == sl.expert) {
                        return false; // no duplicate READY entries
                    }
                }
            } else if (sl.state == MOE_IDLE_SLOT_TAKEN) {
                if (sl.bytes_copied != sl.bytes_total || sl.bytes_total == 0 || sl.layer < 0 || sl.expert < 0) {
                    return false;
                }
            }
        }
        // Conservation invariant: every issued expert is either taken, wasted, or still READY in the ring.
        return stats.issued == stats.taken + stats.wasted + ready_cnt;
    }

    int format_telemetry(char * buf, size_t buf_size) const {
        const double hit_pct = stats.issued > 0 ? 100.0 * (double) stats.taken / (double) stats.issued : 0.0;
        return snprintf(buf, buf_size,
                "[IDLE-PF] issued=%llu taken=%llu wasted=%llu preempted=%llu "
                "(hit=%.1f%% chunks=%llu aborted=%llu copied=%.1f MiB saved=%.1f MiB)",
                (unsigned long long) stats.issued,
                (unsigned long long) stats.taken,
                (unsigned long long) stats.wasted,
                (unsigned long long) stats.preempted,
                hit_pct,
                (unsigned long long) stats.chunks_copied,
                (unsigned long long) stats.chunks_aborted,
                (double) stats.bytes_copied / (1024.0 * 1024.0),
                (double) stats.bytes_saved / (1024.0 * 1024.0));
    }
};
