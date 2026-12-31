#pragma once

// Internal ClassLRU replacement state for llama_moe_cache (extracted so production planner,
// verify admission, and resize reconstruction can be tested directly under CPU ASan/UBSan).

#include "ggml.h"
#include "llama-moe-og-exact.h"
#include "llama-moe-lookahead-belady.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

// Opt-in scan-resistant ARC replacement for MoE expert cache (default OFF; ClassLRU stays default).
static inline bool llama_moe_cache_arc_enabled() {
    const char * e = getenv("LLAMA_MOE_CACHE_ARC");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

// O(1) bucketed evictor (LLAMA_MOE_CACHE_BUCKET_EVICT=1, default off: linear list scans; same victim).
static inline bool llama_moe_cache_bucket_evict_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_BUCKET_EVICT");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// Bounds check for direct in-place VRAM-cache prefill reads ([PP-DIRECT]):
// keeps bank expert dimension within ai4k::IDS_MAX_EXPERT (32768) and upper-bounds routing tiles <= 65534
// even at the narrowest BN=32 tile width (overflow-safe; reserves +1 for aif25v3 max_tiles boundary).
static inline bool llama_moe_cache_pp_direct_bounds_ok(
        int64_t bank_ne2, int64_t n_tokens, int64_t n_expert_used, int64_t max_batch) {
    if (bank_ne2 <= 0 || bank_ne2 > 32768 || n_tokens <= max_batch || n_expert_used <= 0) {
        return false;
    }
    if (n_tokens > INT64_MAX / n_expert_used) {
        return false;
    }
    const int64_t n_pairs = n_tokens * n_expert_used;
    return n_pairs / 32 <= 65534 - bank_ne2;
}

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class       = 8;      // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached
    // Optional per-layer expert count (<= n_expert) when layers with differing ne[2] share a bank group.
    // Empty = every layer uses n_expert.
    std::vector<int32_t> layer_n_expert;

    int32_t exp_limit(int32_t il) const {
        if (il >= 0 && (size_t) il < layer_n_expert.size() && layer_n_expert[(size_t) il] > 0 && layer_n_expert[(size_t) il] < n_expert) {
            return layer_n_expert[(size_t) il];
        }
        return n_expert;
    }

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t n_dead   = 0;         // fork (ING-S1, LLAMA_MOE_KVTAIL): retired slots (in no list, list_of -1); 0 unless armed

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // fork (INKMISS, R3 staged admission; LLAMA_MOE_CACHE_ROUND=1, off by default). Once the cache is full, a miss of a
    // decode ubatch is uploaded into one of n_stage staging slots (after the zero slots) and computed from there, unless
    // it is admitted: its CRF beats the decayed CRF of its victim by admit_margin, and the window's admission budget is
    // not spent. A staged expert does not enter the LRU and evicts nothing. admit_budget < 0: no admission control.
    int32_t n_stage      = 0;
    int32_t stage_base   = 0;     // first staging slot (n_slots + n_zero)
    float   admit_margin = 0.0f;  // S2-SWAP-POLICY pair swaps (LLAMA_MOE_CACHE_PAIR): hysteresis between candidate and victim
    int32_t admit_budget = -1;
    bool    declined_budget = false; // a miss beat its victim but was staged because the budget was spent
    std::vector<int32_t> declined;   // their keys (S2-NOWAIT promotes them in the background)
    // fork (INKMISS, S2-NOWAIT): busy[s] == busy_gen: slot s is being written on the copy stream, it is never a victim
    std::vector<uint32_t> busy;
    uint32_t busy_gen = 0;

    // Scan-resistant ARC replacement state (LLAMA_MOE_CACHE_ARC=1, default OFF).
    // Resident lists reuse head[]/tail[]/prev[]/next[]/list_of[]:
    //   ARC_LIST_FREE (0): empty live slots (compatible with kvtail revive into head[0])
    //   ARC_LIST_T1   (1): recency resident list (head = LRU victim end, tail = MRU end)
    //   ARC_LIST_T2   (2): frequency resident list (head = LRU victim end, tail = MRU end)
    // Ghost lists B1 (1) and B2 (2) are zero-alloc flat arrays indexed directly by expert key [0..n_layer*n_expert).
    static constexpr int ARC_LIST_FREE = 0;
    static constexpr int ARC_LIST_T1   = 1;
    static constexpr int ARC_LIST_T2   = 2;

    bool                 arc_enabled = false;
    int32_t              arc_target  = 0; // adaptive T1 target size p in [0, n_slots - n_dead]
    int32_t              arc_t1_len  = 0;
    int32_t              arc_t2_len  = 0;
    int32_t              arc_b1_head = -1;
    int32_t              arc_b1_tail = -1;
    int32_t              arc_b1_len  = 0;
    int32_t              arc_b2_head = -1;
    int32_t              arc_b2_tail = -1;
    int32_t              arc_b2_len  = 0;
    std::vector<int8_t>  arc_ghost_list;   // [n_layer*n_expert] 0=none, 1=B1, 2=B2
    std::vector<int32_t> arc_ghost_prev;   // [n_layer*n_expert] -1 at LRU head
    std::vector<int32_t> arc_ghost_next;   // [n_layer*n_expert] -1 at MRU tail
    std::vector<uint8_t> arc_is_scan_slot; // [n_slots] 1 = scan/unconfirmed cold fill (creates NO ghost on eviction)

    // ARC telemetry counters (updated only when arc_enabled == true)
    uint64_t arc_b1_hits      = 0;
    uint64_t arc_b2_hits      = 0;
    uint64_t arc_scan_batches = 0;
    uint64_t arc_scan_hits    = 0;
    uint64_t arc_scan_misses  = 0;
    mutable uint64_t arc_floor_saves = 0;

    // lookahead victim ordering, nullptr when off. belady_evicts counts the victim picks that differ from the baseline pick
    const llama_moe_belady_table * belady = nullptr;
    mutable uint64_t belady_evicts = 0;

    // O(1) bucketed victim index (orthogonal to head[]/tail[]/prev[]/next[]/list_of[] so all
    // existing list invariants and external readers stay 100% preserved).
    // Buckets:
    //   [0 .. n_class-1]           : plain resident slots in list c (ClassLRU class c / ARC T1,T2 plain)
    //   [n_class .. 2*n_class-1]   : prior-protected (soft/floor) resident slots in list c
    //   EVICT_BUCKET_FREE (2*n_class): live empty slots (key_of[s] < 0)
    static constexpr int EVICT_BUCKET_FREE = 2 * n_class;
    static constexpr int n_evict_buckets   = 2 * n_class + 1;
    mutable uint32_t             evict_mask      = 0;
    mutable int32_t              evict_head[n_evict_buckets];
    mutable int32_t              evict_tail[n_evict_buckets];
    mutable std::vector<int32_t> evict_prev;
    mutable std::vector<int32_t> evict_next;
    mutable std::vector<int8_t>  evict_bucket;
    mutable std::vector<int64_t> evict_seq;
    mutable int64_t              evict_seq_hi    = 1;
    mutable int64_t              evict_seq_lo    = 0;
    mutable int32_t              evict_n_live    = -1;
    mutable int32_t              evict_n_filled  = -1;
    mutable uint64_t             evict_prior_sig = 0;

    uint64_t evict_compute_prior_sig() const {
        uint64_t sig = (uint64_t) (uint32_t) prior_limit;
        sig = (sig * 1315423911ULL) ^ (uint64_t) (uint32_t) prior_class;
        uint32_t sm_bits = 0;
        static_assert(sizeof(sm_bits) == sizeof(prior_soft_mult), "float size");
        std::memcpy(&sm_bits, &prior_soft_mult, sizeof(sm_bits));
        sig = (sig * 1315423911ULL) ^ (uint64_t) sm_bits;
        sig = (sig * 1315423911ULL) ^ (uint64_t) (arc_enabled ? 1u : 0u);
        sig = (sig * 1315423911ULL) ^ (uint64_t) prior_rank.size();
        return sig ? sig : 1ULL;
    }

    int evict_bucket_for_slot(int32_t s) const {
        const int lst = list_of[s];
        if (lst < 0 || lst >= n_class) {
            return -1;
        }
        const int32_t key = key_of[s];
        if (key < 0) {
            return EVICT_BUCKET_FREE;
        }
        const bool prot = arc_enabled ? is_prior_floor(key) : (is_prior_soft(key) || is_prior_floor(key));
        return prot ? (n_class + lst) : lst;
    }

    void evict_unlink(int32_t s) const {
        const int b = evict_bucket[s];
        if (b < 0) {
            return;
        }
        const int32_t p = evict_prev[s];
        const int32_t n = evict_next[s];
        if (p >= 0) {
            evict_next[p] = n;
        } else {
            evict_head[b] = n;
        }
        if (n >= 0) {
            evict_prev[n] = p;
        } else {
            evict_tail[b] = p;
        }
        if (evict_head[b] < 0) {
            evict_mask &= ~(1u << b);
        }
        evict_prev[s]   = -1;
        evict_next[s]   = -1;
        evict_bucket[s] = -1;
        evict_n_live--;
        if (b < EVICT_BUCKET_FREE) {
            evict_n_filled--;
        }
    }

    void evict_link(int32_t s, int b, bool cold) const {
        if (b < 0 || b >= n_evict_buckets) {
            return;
        }
        if (cold) {
            evict_prev[s] = -1;
            evict_next[s] = evict_head[b];
            if (evict_head[b] >= 0) {
                evict_prev[evict_head[b]] = s;
            } else {
                evict_tail[b] = s;
            }
            evict_head[b] = s;
            evict_seq[s]  = --evict_seq_lo;
        } else {
            evict_prev[s] = evict_tail[b];
            evict_next[s] = -1;
            if (evict_tail[b] >= 0) {
                evict_next[evict_tail[b]] = s;
            } else {
                evict_head[b] = s;
            }
            evict_tail[b] = s;
            evict_seq[s]  = ++evict_seq_hi;
        }
        evict_bucket[s] = (int8_t) b;
        evict_mask |= (1u << b);
        evict_n_live++;
        if (b < EVICT_BUCKET_FREE) {
            evict_n_filled++;
        }
    }

    void evict_sync_slot(int32_t s, bool cold) const {
        if ((int32_t) evict_bucket.size() != n_slots || evict_n_live < 0) {
            return;
        }
        const int target = evict_bucket_for_slot(s);
        if (evict_bucket[s] >= 0) {
            evict_unlink(s);
        }
        if (target >= 0) {
            evict_link(s, target, cold);
        }
    }

    // Rebuild the secondary O(1) bucket index from the canonical head[]/next[] lists.
    // Runs on init, prior/ARC changes, snapshot restore, or if external code mutated head[] directly.
    void evict_rebuild() const {
        if (!llama_moe_cache_bucket_evict_enabled()) {
            return; // no index: evict_sync_slot returns at its size check
        }
        evict_mask = 0;
        for (int b = 0; b < n_evict_buckets; ++b) {
            evict_head[b] = -1;
            evict_tail[b] = -1;
        }
        evict_prev.assign(n_slots, -1);
        evict_next.assign(n_slots, -1);
        evict_bucket.assign(n_slots, -1);
        evict_seq.assign(n_slots, 0);
        evict_seq_hi   = 1;
        evict_seq_lo   = 0;
        evict_n_live   = 0;
        evict_n_filled = 0;
        for (int c = 0; c < n_class; ++c) {
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                if (s < 0 || s >= n_slots || list_of[s] != c) {
                    continue;
                }
                const int b = evict_bucket_for_slot(s);
                if (b >= 0) {
                    evict_link(s, b, false);
                }
            }
        }
        evict_prior_sig = evict_compute_prior_sig();
    }

    void evict_ensure_fresh() const {
        const int32_t expected_live = std::max<int32_t>(0, n_slots - n_dead);
        const uint64_t cur_sig = evict_compute_prior_sig();
        if ((int32_t) evict_bucket.size() != n_slots ||
                evict_n_live != expected_live ||
                evict_n_filled != n_filled ||
                evict_prior_sig != cur_sig) {
            evict_rebuild();
        }
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        prior_limit    = (int32_t) (prior_keep * n_slots);
        this->n_filled = 0;
        this->n_dead   = 0;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        if (n_slots > 0) {
            head[0] = 0;
            tail[0] = n_slots - 1;
        }
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        arc_reset_state((size_t) n_layer * (size_t) n_expert, n_slots);
        evict_rebuild();
    }

    void arc_reset_state(size_t n_keys, int32_t slots_n) {
        arc_target       = 0;
        arc_t1_len       = 0;
        arc_t2_len       = 0;
        arc_b1_head      = -1;
        arc_b1_tail      = -1;
        arc_b1_len       = 0;
        arc_b2_head      = -1;
        arc_b2_tail      = -1;
        arc_b2_len       = 0;
        arc_b1_hits      = 0;
        arc_b2_hits      = 0;
        arc_scan_batches = 0;
        arc_scan_hits    = 0;
        arc_scan_misses  = 0;
        arc_floor_saves  = 0;
        if (arc_enabled) {
            arc_ghost_list.assign(n_keys, 0);
            arc_ghost_prev.assign(n_keys, -1);
            arc_ghost_next.assign(n_keys, -1);
            arc_is_scan_slot.assign((size_t) std::max<int32_t>(0, slots_n), 0);
        } else {
            arc_ghost_list.clear();
            arc_ghost_prev.clear();
            arc_ghost_next.clear();
            arc_is_scan_slot.clear();
        }
    }

    void set_arc(bool on) {
        if (arc_enabled == on) {
            return;
        }
        arc_enabled = on;
        arc_reset_state(crf.size(), n_slots);
        if (arc_enabled) {
            // Migrate any already-resident slots into T1/T2 cleanly and empty slots into FREE (0).
            for (int32_t s = 0; s < n_slots; ++s) {
                if (list_of[s] < 0) {
                    continue;
                }
                if (key_of[s] >= 0) {
                    const int dst_list = (is_prior_floor(key_of[s]) || is_prior_soft(key_of[s]) || crf[key_of[s]] >= 2.0f) ? ARC_LIST_T2 : ARC_LIST_T1;
                    move(s, dst_list, false);
                } else if (list_of[s] != ARC_LIST_FREE) {
                    move(s, ARC_LIST_FREE, true);
                }
            }
            arc_sync_lengths_force();
        }
        evict_rebuild();
    }

    // [XBYTE]/[MOE-ARC] read-only: whether expert e of layer il is resident (no LRU, CRF, clock or slot change)
    bool resident(int32_t il, int32_t e) const {
        if (il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr || e < 0 || e >= exp_limit(il)) {
            return false;
        }
        const int32_t s = slot_map[il][e];
        return s >= 0 && s < n_slots && key_of[s] == make_key(il, e);
    }

    // [PP-DIRECT] read-only: true iff every logical expert [0, n_expert) of canonical layer il is resident
    // in [0, n_slots) with no retired (kvtail) slots, so large-batch prefill can read the VRAM banks directly
    // with zero copy_experts() D2D copies, zero eviction, and zero LRU mutation.
    bool layer_all_resident(int32_t il) const {
        if (n_slots <= 0 || n_expert <= 0 || n_dead != 0 ||
                il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr) {
            return false;
        }
        const int32_t lim = exp_limit(il);
        const int32_t * slots = slot_map[il];
        for (int32_t e = 0; e < lim; ++e) {
            const int32_t s = slots[e];
            if (s < 0 || s >= n_slots) {
                return false;
            }
        }
        return true;
    }

    bool is_prior_ranked(int32_t key) const {
        return prior_limit > 0 && key >= 0 && (size_t) key < prior_rank.size() &&
               prior_rank[key] > 0 && prior_rank[key] <= prior_limit;
    }

    bool is_prior_soft(int32_t key) const {
        return prior_soft_mult > 1.0f && is_prior_ranked(key);
    }

    bool is_prior_floor(int32_t key) const {
        return !(prior_soft_mult > 1.0f) && is_prior_ranked(key);
    }

    bool is_scan_batch(int64_t n_tokens, int32_t n_used, size_t n_uniq) const {
        if (n_tokens <= 1 || n_expert <= 0 || n_used <= 0) {
            return false;
        }
        if (n_tokens * (int64_t) n_used >= 3LL * (int64_t) n_expert) {
            return true;
        }
        // wide-burst rule only for prefill-sized chunks: 9..64-row multi-user / speculative-verify decode batches on
        // 128-expert models touch half the experts and must keep CRF updates and T2 promotion
        return n_tokens > 64 && (int64_t) n_uniq * 2 >= (int64_t) n_expert;
    }

    void arc_sync_lengths_force() {
        int32_t t1 = 0;
        int32_t t2 = 0;
        for (int32_t s = head[ARC_LIST_T1]; s >= 0; s = next[s]) {
            if (key_of[s] >= 0) {
                t1++;
            }
        }
        for (int32_t s = head[ARC_LIST_T2]; s >= 0; s = next[s]) {
            if (key_of[s] >= 0) {
                t2++;
            }
        }
        arc_t1_len = t1;
        arc_t2_len = t2;
        const int32_t live = std::max<int32_t>(0, n_slots - n_dead);
        if (arc_target > live) {
            arc_target = live;
        }
        while (arc_b1_len + arc_b2_len > live) {
            if (arc_b1_len > arc_b2_len && arc_b1_len > 0) {
                arc_ghost_pop_lru(1);
            } else if (arc_b2_len > 0) {
                arc_ghost_pop_lru(2);
            } else if (arc_b1_len > 0) {
                arc_ghost_pop_lru(1);
            } else {
                break;
            }
        }
    }

    // O(1) fast path: recounts only if kvtail_retire unlinked resident slots directly without calling move().
    void arc_sync_lengths() {
        const int32_t live = std::max<int32_t>(0, n_slots - n_dead);
        if (arc_t1_len + arc_t2_len != n_filled || arc_target > live || arc_b1_len + arc_b2_len > live) {
            arc_sync_lengths_force();
        }
        evict_rebuild();
    }

    void arc_ghost_remove(int32_t key) {
        if (key < 0 || (size_t) key >= arc_ghost_list.size()) {
            return;
        }
        const int8_t which = arc_ghost_list[key];
        if (which == 0) {
            return;
        }
        int32_t & g_head = (which == 1) ? arc_b1_head : arc_b2_head;
        int32_t & g_tail = (which == 1) ? arc_b1_tail : arc_b2_tail;
        int32_t & g_len  = (which == 1) ? arc_b1_len  : arc_b2_len;
        const int32_t p = arc_ghost_prev[key];
        const int32_t n = arc_ghost_next[key];
        if (p >= 0) {
            arc_ghost_next[p] = n;
        } else {
            g_head = n;
        }
        if (n >= 0) {
            arc_ghost_prev[n] = p;
        } else {
            g_tail = p;
        }
        arc_ghost_prev[key] = -1;
        arc_ghost_next[key] = -1;
        arc_ghost_list[key] = 0;
        g_len--;
    }

    int32_t arc_ghost_pop_lru(int8_t which) {
        const int32_t k = (which == 1) ? arc_b1_head : arc_b2_head;
        if (k >= 0) {
            arc_ghost_remove(k);
        }
        return k;
    }

    void arc_ghost_push_mru(int8_t which, int32_t key) {
        const int32_t live = std::max<int32_t>(0, n_slots - n_dead);
        if (live <= 0 || key < 0 || (size_t) key >= arc_ghost_list.size()) {
            return;
        }
        if (arc_ghost_list[key] != 0) {
            arc_ghost_remove(key);
        }
        // Maintain strict ghost cap |B1| + |B2| <= live (so |T1| + |T2| + |B1| + |B2| <= 2 * live).
        while (arc_b1_len + arc_b2_len >= live) {
            if (which == 1) {
                if (arc_b1_len > 0) {
                    arc_ghost_pop_lru(1);
                } else if (arc_b2_len > 0) {
                    arc_ghost_pop_lru(2);
                } else {
                    break;
                }
            } else {
                if (arc_b2_len > 0) {
                    arc_ghost_pop_lru(2);
                } else if (arc_b1_len > 0) {
                    arc_ghost_pop_lru(1);
                } else {
                    break;
                }
            }
        }
        if (arc_b1_len + arc_b2_len >= live) {
            return;
        }
        int32_t & g_head = (which == 1) ? arc_b1_head : arc_b2_head;
        int32_t & g_tail = (which == 1) ? arc_b1_tail : arc_b2_tail;
        int32_t & g_len  = (which == 1) ? arc_b1_len  : arc_b2_len;
        arc_ghost_prev[key] = g_tail;
        arc_ghost_next[key] = -1;
        if (g_tail >= 0) {
            arc_ghost_next[g_tail] = key;
        } else {
            g_head = key;
        }
        g_tail = key;
        arc_ghost_list[key] = which;
        g_len++;
    }

    // move slot s to the most recently used end of list c
    // Unconfirmed fills go to the victim end once the free slots have been used.
    void move(int32_t s, int c, bool cold = false) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        GGML_ASSERT(c >= 0 && c < n_class);
        const int from = list_of[s];
        GGML_ASSERT(from >= 0 && from < n_class);
        if (arc_enabled && from != c) {
            if (from == ARC_LIST_T1) { arc_t1_len--; }
            else if (from == ARC_LIST_T2) { arc_t2_len--; }
            if (c == ARC_LIST_T1) { arc_t1_len++; }
            else if (c == ARC_LIST_T2) { arc_t2_len++; }
        }
        if (arc_enabled && c != ARC_LIST_FREE && key_of[s] >= 0 && (size_t) key_of[s] < arc_ghost_list.size() &&
                arc_ghost_list[key_of[s]] != 0) {
            // a key made resident outside plan() (prefetch_next, stage_window, run_rounds, kvtail) leaves its ghost list;
            // otherwise verify_invariants() fails and the verify rollback/commit GGML_ASSERT aborts
            arc_ghost_remove(key_of[s]);
        }
        if (from == c && s == (cold ? head[from] : tail[from])) {
            evict_sync_slot(s, cold);
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        if (cold) {
            prev[s] = -1;
            next[s] = head[c];
            if (head[c] >= 0) {
                prev[head[c]] = s;
            } else {
                tail[c] = s;
            }
            head[c] = s;
            list_of[s] = (int8_t) c;
            evict_sync_slot(s, true);
            return;
        }
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = (int8_t) c;
        evict_sync_slot(s, false);
    }

    static constexpr int8_t list_pending = -2; // reserved by multi-GPU prefill fill-only before all projections finish

    // Pop one live empty slot from list 0 (FREE in both ClassLRU and ARC) without evicting any resident expert.
    // Returns -1 when no live empty slot remains; retired kvtail slots (list_of == -1) are never touched.
    int32_t pop_empty_slot() {
        const int32_t s = head[0];
        if (s < 0 || s >= n_slots || key_of[s] >= 0 || list_of[s] != 0) {
            return -1;
        }
        head[0] = next[s];
        if (next[s] >= 0) {
            prev[next[s]] = -1;
        } else {
            tail[0] = -1;
        }
        prev[s]    = -1;
        next[s]    = -1;
        list_of[s] = list_pending;
        evict_sync_slot(s, false);
        return s;
    }

    // Return a detached pending empty slot back to list 0 (FREE).
    void push_empty_slot(int32_t s) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        GGML_ASSERT(list_of[s] == list_pending && key_of[s] < 0);
        prev[s]    = -1;
        next[s]    = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0]    = s;
        list_of[s] = 0;
        evict_sync_slot(s, true);
    }

    // Commit a pending empty slot once all expert projections are copied into the device banks.
    // Inserts at the victim (cold) end so decode heat promotes real working-set experts naturally.
    void commit_empty_slot(int32_t s, int32_t il, int32_t e) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        GGML_ASSERT(list_of[s] == list_pending && key_of[s] < 0);
        GGML_ASSERT(il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr);
        GGML_ASSERT(e >= 0 && e < exp_limit(il) && slot_map[il][e] == empty);
        const int32_t key = make_key(il, e);
        push_empty_slot(s);
        key_of[s]       = key;
        slot_map[il][e] = s;
        n_filled++;
        if (crf[key] < 1.0f) {
            crf[key] = 1.0f;
        }
        if (last_use[key] < 0) {
            last_use[key] = clock[il];
        }
        const int dst_cls = class_of(key);
        // Keep live empty slots grouped at head[0] in ClassLRU (list 0 is shared with class-0 residents);
        // in ARC, ARC_LIST_FREE (0) is disjoint from T1/T2 so prefill fills always enter at the victim end.
        const bool cold = arc_enabled || (n_filled >= n_slots - n_dead);
        move(s, dst_cls, cold);
        if (arc_enabled && (size_t) s < arc_is_scan_slot.size()) {
            arc_is_scan_slot[s] = 1;
        }
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // fork (PFPRIOR): retain the ranking across resize so the floor covers the requested share of the new slots.
    std::vector<int32_t> prior_rank; // one-based, zero for unranked keys
    double prior_keep = 0;
    int32_t prior_limit = 0;
    int prior_class = 0;
    float prior_soft_mult = 1.0f; // > 1.0 enables soft eviction-decay multiplier instead of hard class floor

    // Centralized class-zero guard for uncredited / sub-1.0 / non-finite CRF keys before taking log2.
    // For any credited key (crf >= 1.0f), returns floor(log2(crf)) clamped to [0, n_class - 1].
    // With hard PFPRIOR active (prior_soft_mult == 1.0), ranked keys within prior_limit receive at least prior_class.
    // With soft PFPRIOR active (prior_soft_mult > 1.0), ClassLRU keeps the natural CRF class and scales victim age instead.
    // With ARC active, maps floor/soft/frequent keys to ARC_LIST_T2 and single-use keys to ARC_LIST_T1.
    int class_of(int32_t key) const {
        if (arc_enabled) {
            if (key < 0 || (size_t) key >= crf.size()) {
                return ARC_LIST_T1;
            }
            return (is_prior_floor(key) || is_prior_soft(key) || crf[key] >= 2.0f) ? ARC_LIST_T2 : ARC_LIST_T1;
        }
        if (key < 0 || (size_t) key >= crf.size()) {
            return 0;
        }
        int cls = 0;
        const float c = crf[key];
        if (c >= 1.0f) {
            if (!std::isfinite(c) || c >= (float) (1 << (n_class - 1))) {
                cls = n_class - 1;
            } else {
                cls = (int) std::log2(c);
                if (cls < 0) {
                    cls = 0;
                } else if (cls >= n_class) {
                    cls = n_class - 1;
                }
            }
        }
        if (is_prior_floor(key)) {
            cls = std::max(cls, prior_class);
        }
        return cls;
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        if (crf[key] <= 0.0f || last_use[key] < 0) {
            return 0.0f;
        }
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    bool is_busy(int32_t s) const {
        return busy_gen != 0 && s >= 0 && (size_t) s < busy.size() && busy[s] == busy_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s]) && !is_busy(s)) {
                return s;
            }
        }
        return -1;
    }

    // ARC victim picker with strict PFPRIOR eviction-floor preservation:
    //   1. Always take an empty live slot from ARC_LIST_FREE first.
    //   2. Pass 1 (skip_floor = true): pick LRU non-selected, non-busy, non-keep, NON-FLOOR slot from preferred
    //      ARC list (for_scan prefers T1; otherwise T1 iff t1_len > arc_target or (b2_hit && t1_len == arc_target)),
    //      falling back to the other resident list so floor experts are NEVER evicted while any non-floor slot exists.
    //   3. Pass 2 (skip_floor = false): only when every remaining evictable slot is a floor expert, pick the
    //      lowest-priority (highest prior_rank) LRU floor slot so we never spuriously abort.
    // Among the evictable non-floor slots, keep only those with the furthest next use and let the baseline policy
    // (base) break the tie. Empty slots come first; with only floor slots left, or all distances equal, the baseline decides.
    template <typename K, typename B>
    int32_t belady_victim(int32_t il, K && keep, B && base) const {
        int max_dist = -1;
        int all_min  = LLAMA_MOE_BELADY_DIST_UNKNOWN + 1;
        int all_max  = -1;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (list_of[s] < 0 || is_busy(s) || keep(s)) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s;
            }
            if (is_selected(il, key)) {
                continue;
            }
            const int d = belady->distance_by_key(key);
            all_min = std::min(all_min, d);
            all_max = std::max(all_max, d);
            if (!is_prior_floor(key)) {
                max_dist = std::max(max_dist, d);
            }
        }
        const int32_t plain = base(keep);
        // no non-floor candidate, or the hints do not tell any candidates apart: exactly the baseline pick
        if (max_dist < 0 || all_min == all_max) {
            return plain;
        }
        const int32_t res = base([&](int32_t s) {
            return keep(s) || (key_of[s] >= 0 && (is_prior_floor(key_of[s]) || belady->distance_by_key(key_of[s]) != max_dist));
        });
        if (res < 0) {
            return plain;
        }
        belady_evicts += res != plain ? 1 : 0;
        return res;
    }

    template <typename K>
    int32_t arc_victim_keep(int32_t il, bool b2_hit, bool for_scan, K && keep) const {
        if (belady != nullptr && belady->active) {
            return belady_victim(il, keep, [&](auto && k) { return arc_victim_base(il, b2_hit, for_scan, k); });
        }
        return arc_victim_base(il, b2_hit, for_scan, keep);
    }

    template <typename K>
    int32_t arc_victim_base(int32_t il, bool b2_hit, bool for_scan, K && keep) const {
        const bool prefer_t1 = for_scan
                ? (head[ARC_LIST_T1] >= 0)
                : (arc_t1_len > 0 && (arc_t1_len > arc_target || (b2_hit && arc_t1_len == arc_target)));
        const int order[2] = { prefer_t1 ? ARC_LIST_T1 : ARC_LIST_T2, prefer_t1 ? ARC_LIST_T2 : ARC_LIST_T1 };

        if (llama_moe_cache_bucket_evict_enabled()) {
            evict_ensure_fresh();
            if (evict_mask & (1u << EVICT_BUCKET_FREE)) {
                for (int32_t s = evict_head[EVICT_BUCKET_FREE]; s >= 0; s = evict_next[s]) {
                    if (!is_busy(s) && !keep(s)) {
                        return s;
                    }
                }
            }
            // Pass 1 (O(1) bucketed): inspect only plain (non-floor) ARC lists, skipping floor slots in O(1).
            for (int pass = 0; pass < 2; ++pass) {
                const int b  = order[pass];
                const int fb = n_class + b;
                const int32_t floor_head = (evict_mask & (1u << fb)) ? evict_head[fb] : -1;
                if ((evict_mask & (1u << b)) != 0) {
                    for (int32_t s = evict_head[b]; s >= 0; s = evict_next[s]) {
                        const int32_t key = key_of[s];
                        if (is_selected(il, key) || is_busy(s) || keep(s)) {
                            continue;
                        }
                        if (key < 0) {
                            return s;
                        }
                        if (is_prior_floor(key)) {
                            arc_floor_saves++;
                            continue;
                        }
                        if (floor_head >= 0 && evict_seq[floor_head] < evict_seq[s]) {
                            arc_floor_saves++;
                        }
                        return s;
                    }
                }
                if (floor_head >= 0) {
                    arc_floor_saves++;
                }
            }
            // Pass 2: every evictable slot is floor-ranked; evict lowest-priority (highest prior_rank) LRU floor slot.
            int32_t best_s    = -1;
            int32_t best_rank = -1;
            for (int pass = 0; pass < 2; ++pass) {
                const int b = n_class + order[pass];
                if ((evict_mask & (1u << b)) == 0) {
                    continue;
                }
                for (int32_t s = evict_head[b]; s >= 0; s = evict_next[s]) {
                    const int32_t key = key_of[s];
                    if (is_selected(il, key) || is_busy(s) || keep(s)) {
                        continue;
                    }
                    const int32_t r = (key >= 0 && (size_t) key < prior_rank.size()) ? prior_rank[key] : 0;
                    if (best_s < 0 || r > best_rank) {
                        best_s    = s;
                        best_rank = r;
                    }
                }
            }
            return best_s;
        }

        for (int32_t s = head[ARC_LIST_FREE]; s >= 0; s = next[s]) {
            if (!is_busy(s) && !keep(s)) {
                return s;
            }
        }

        // Pass 1: strictly preserve PFPRIOR floor experts.
        for (int pass = 0; pass < 2; ++pass) {
            const int lst = order[pass];
            for (int32_t s = head[lst]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (is_selected(il, key) || is_busy(s) || keep(s)) {
                    continue;
                }
                if (key < 0) {
                    return s;
                }
                if (is_prior_floor(key)) {
                    arc_floor_saves++;
                    continue;
                }
                return s;
            }
        }

        // Pass 2: every evictable slot is floor-ranked; evict the lowest-priority (highest prior_rank) LRU floor slot.
        int32_t best_s    = -1;
        int32_t best_rank = -1;
        for (int pass = 0; pass < 2; ++pass) {
            const int lst = order[pass];
            for (int32_t s = head[lst]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (is_selected(il, key) || is_busy(s) || keep(s)) {
                    continue;
                }
                const int32_t r = (key >= 0 && (size_t) key < prior_rank.size()) ? prior_rank[key] : 0;
                if (best_s < 0 || r > best_rank) {
                    best_s    = s;
                    best_rank = r;
                }
            }
        }
        return best_s;
    }

    template <typename K>
    int32_t class_lru_victim_keep(int32_t il, K && keep) const {
        if (belady != nullptr && belady->active) {
            return belady_victim(il, keep, [&](auto && k) { return class_lru_victim_base(il, k); });
        }
        return class_lru_victim_base(il, keep);
    }

    template <typename K>
    int32_t class_lru_victim_base(int32_t il, K && keep) const {
        int32_t res = -1;
        double res_score = -1.0;
        const bool use_soft = prior_soft_mult > 1.0f && prior_limit > 0;
        if (llama_moe_cache_bucket_evict_enabled()) {
            evict_ensure_fresh();
            // O(1) empty-slot check via dedicated FREE bucket.
            if (evict_mask & (1u << EVICT_BUCKET_FREE)) {
                for (int32_t s = evict_head[EVICT_BUCKET_FREE]; s >= 0; s = evict_next[s]) {
                    if (!is_busy(s) && !keep(s)) {
                        return s;
                    }
                }
            }
            // O(1) bucketed victim scan: inspect only non-empty plain/protected bucket heads.
            const uint32_t active_classes = (evict_mask | (evict_mask >> n_class)) & ((1u << n_class) - 1u);
            uint32_t cm = active_classes;
            while (cm != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward(&bit, cm);
                const int c = (int) bit;
#else
                const int c = __builtin_ctz(cm);
#endif
                cm &= cm - 1u;

                int32_t plain_s = -1;
                if (evict_mask & (1u << c)) {
                    for (int32_t s = evict_head[c]; s >= 0; s = evict_next[s]) {
                        if (!is_selected(il, key_of[s]) && !is_busy(s) && !keep(s)) {
                            plain_s = s;
                            break;
                        }
                    }
                }
                int32_t prot_s = -1;
                const int pb = n_class + c;
                if (evict_mask & (1u << pb)) {
                    for (int32_t s = evict_head[pb]; s >= 0; s = evict_next[s]) {
                        if (!is_selected(il, key_of[s]) && !is_busy(s) && !keep(s)) {
                            prot_s = s;
                            break;
                        }
                    }
                }

                if (!use_soft) {
                    // Exact match to combined-list head: earlier evict_seq was closer to head[c].
                    int32_t cand = -1;
                    if (plain_s >= 0 && prot_s >= 0) {
                        cand = (evict_seq[plain_s] <= evict_seq[prot_s]) ? plain_s : prot_s;
                    } else {
                        cand = (plain_s >= 0) ? plain_s : prot_s;
                    }
                    if (cand >= 0) {
                        const int32_t key = key_of[cand];
                        const int64_t age = clock[key_layer(key)] - last_use[key];
                        const double score = std::ldexp((double) age, -c);
                        if (score > res_score) {
                            res       = cand;
                            res_score = score;
                        }
                    }
                } else {
                    // Exact match to soft-decay dual scan: evaluate plain head and soft head in O(1)
                    // in exact list-encounter order (earlier evict_seq first) to preserve strict tie-breaks.
                    int32_t pair_s[2] = { plain_s, prot_s };
                    if (plain_s >= 0 && prot_s >= 0 && evict_seq[prot_s] < evict_seq[plain_s]) {
                        pair_s[0] = prot_s;
                        pair_s[1] = plain_s;
                    }
                    for (int idx = 0; idx < 2; ++idx) {
                        const int32_t s = pair_s[idx];
                        if (s < 0) {
                            continue;
                        }
                        const int32_t key   = key_of[s];
                        const bool    soft  = is_prior_soft(key);
                        const int64_t age   = clock[key_layer(key)] - last_use[key];
                        const double  base  = std::ldexp((double) age, -c);
                        const double  score = soft ? (base / (double) prior_soft_mult) : base;
                        if (score > res_score) {
                            res       = s;
                            res_score = score;
                        }
                    }
                }
            }
            return res;
        }
        for (int c = 0; c < n_class; ++c) {
            if (!use_soft) {
                for (int32_t s = head[c]; s >= 0; s = next[s]) {
                    if (is_selected(il, key_of[s]) || is_busy(s) || keep(s)) {
                        continue;
                    }
                    const int32_t key = key_of[s];
                    if (key < 0) {
                        return s;
                    }
                    const int64_t age   = clock[key_layer(key)] - last_use[key];
                    const double  score = std::ldexp((double) age, -c); // age/2^class
                    if (score > res_score) {
                        res       = s;
                        res_score = score;
                    }
                    break; // the least recently used candidate of the list, as candidate()
                }
                continue;
            }
            // Soft-decay mode: ranked keys within prior_limit decay prior_soft_mult times slower
            // (score = age / (2^c * prior_soft_mult)). Each class list is ordered oldest-first,
            // so inspect both the oldest eligible unranked slot and the oldest eligible soft-boosted slot.
            bool found_plain = false;
            bool found_soft  = false;
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (is_selected(il, key) || is_busy(s) || keep(s)) {
                    continue;
                }
                if (key < 0) {
                    return s;
                }
                const bool soft = is_prior_soft(key);
                if (soft && found_soft) {
                    continue;
                }
                if (!soft && found_plain) {
                    continue;
                }
                const int64_t age   = clock[key_layer(key)] - last_use[key];
                const double  base  = std::ldexp((double) age, -c);
                const double  score = soft ? (base / (double) prior_soft_mult) : base;
                if (score > res_score) {
                    res       = s;
                    res_score = score;
                }
                if (soft) {
                    found_soft = true;
                } else {
                    found_plain = true;
                }
                if (found_soft && found_plain) {
                    break;
                }
            }
        }
        return res;
    }

    int32_t victim(int32_t il) const {
        if (arc_enabled) {
            const int32_t s = arc_victim_keep(il, /*b2_hit=*/false, /*for_scan=*/false, [](int32_t) { return false; });
            if (s < 0) {
                GGML_ABORT("no MoE cache victim");
            }
            return s;
        }
        const int32_t res = class_lru_victim_keep(il, [](int32_t) { return false; });
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // fork (R4, NEXTPF): victim() that also skips the slots for which keep(s) is true; -1 if every slot is kept
    template <typename K>
    int32_t victim_keep(int32_t il, K && keep) const {
        if (arc_enabled) {
            return arc_victim_keep(il, /*b2_hit=*/false, /*for_scan=*/false, keep);
        }
        return class_lru_victim_keep(il, keep);
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // Structural invariant checker (class lists, doubly-linked pointers, slot_map <-> key_of bijection).
    bool verify_invariants() const {
        if (n_slots < 0 || n_expert < 0 || n_dead < 0 || n_dead > n_slots) {
            return false;
        }
        if ((int32_t) key_of.size() != n_slots || (int32_t) prev.size() != n_slots ||
                (int32_t) next.size() != n_slots || (int32_t) list_of.size() != n_slots) {
            return false;
        }
        std::vector<uint8_t> visited((size_t) n_slots, 0);
        int32_t n_live_walked = 0;
        for (int c = 0; c < n_class; ++c) {
            int32_t cur = head[c];
            int32_t p   = -1;
            while (cur >= 0) {
                if (cur >= n_slots || visited[cur] || list_of[cur] != c || prev[cur] != p) {
                    return false;
                }
                visited[cur] = 1;
                n_live_walked++;
                p   = cur;
                cur = next[cur];
            }
            if (p != tail[c]) {
                return false;
            }
        }
        int32_t dead_cnt = 0;
        int32_t fill_cnt = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (list_of[s] < 0) {
                if (list_of[s] != -1 || visited[s] || key_of[s] >= 0) {
                    return false;
                }
                dead_cnt++;
            } else {
                if (list_of[s] >= n_class || !visited[s]) {
                    return false;
                }
            }
            if (key_of[s] >= 0) {
                const int32_t il = key_layer(key_of[s]);
                const int32_t e  = key_expert(key_of[s]);
                if (il < 0 || il >= (int32_t) slot_map.size() || e < 0 || e >= exp_limit(il) ||
                        slot_map[il] == nullptr || slot_map[il][e] != s) {
                    return false;
                }
                fill_cnt++;
            }
        }
        if (dead_cnt != n_dead || n_live_walked + dead_cnt != n_slots || fill_cnt != n_filled) {
            return false;
        }
        for (int32_t il = 0; il < (int32_t) slot_map.size(); ++il) {
            if (slot_map[il] == nullptr) {
                continue;
            }
            const int32_t lim = exp_limit(il);
            for (int32_t e = 0; e < lim; ++e) {
                const int32_t s = slot_map[il][e];
                if (s >= 0 && s < n_slots) {
                    if (key_of[s] != make_key(il, e)) {
                        return false;
                    }
                }
            }
        }
        if (arc_enabled) {
            const int32_t live = n_slots - n_dead;
            if (arc_target < 0 || arc_target > live || arc_b1_len < 0 || arc_b2_len < 0 || arc_b1_len + arc_b2_len > live) {
                return false;
            }
            if (arc_ghost_list.size() != crf.size() || arc_ghost_prev.size() != crf.size() ||
                    arc_ghost_next.size() != crf.size() || (int32_t) arc_is_scan_slot.size() != n_slots) {
                return false;
            }
            int32_t t1_cnt = 0;
            int32_t t2_cnt = 0;
            for (int32_t s = 0; s < n_slots; ++s) {
                if (list_of[s] < 0) {
                    continue;
                }
                if (key_of[s] >= 0) {
                    if (list_of[s] == ARC_LIST_T1) {
                        t1_cnt++;
                    } else if (list_of[s] == ARC_LIST_T2) {
                        t2_cnt++;
                    } else {
                        return false; // resident slot must be in T1 or T2
                    }
                } else if (list_of[s] != ARC_LIST_FREE) {
                    return false; // empty live slot must be in FREE (0)
                }
            }
            if (t1_cnt != arc_t1_len || t2_cnt != arc_t2_len || t1_cnt + t2_cnt != n_filled) {
                return false;
            }
            const int32_t n_keys = (int32_t) arc_ghost_list.size();
            auto check_ghost = [&](int8_t which, int32_t g_head, int32_t g_tail, int32_t g_len) {
                int32_t walked = 0;
                int32_t cur = g_head;
                int32_t p   = -1;
                while (cur >= 0) {
                    if (cur >= n_keys || arc_ghost_list[cur] != which || arc_ghost_prev[cur] != p || walked > n_keys) {
                        return false;
                    }
                    const int32_t il = key_layer(cur);
                    const int32_t e  = key_expert(cur);
                    if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr &&
                            e >= 0 && e < exp_limit(il) && slot_map[il][e] >= 0 && slot_map[il][e] < n_slots) {
                        return false; // ghost key must never be resident
                    }
                    walked++;
                    p   = cur;
                    cur = arc_ghost_next[cur];
                }
                return p == g_tail && walked == g_len;
            };
            if (!check_ghost(1, arc_b1_head, arc_b1_tail, arc_b1_len) ||
                    !check_ghost(2, arc_b2_head, arc_b2_tail, arc_b2_len)) {
                return false;
            }
            int32_t total_ghost_marks = 0;
            for (int32_t k = 0; k < n_keys; ++k) {
                if (arc_ghost_list[k] != 0) {
                    if (arc_ghost_list[k] != 1 && arc_ghost_list[k] != 2) {
                        return false;
                    }
                    total_ghost_marks++;
                }
            }
            if (total_ghost_marks != arc_b1_len + arc_b2_len) {
                return false;
            }
        }
        return true;
    }

    // Evict current occupant of slot s under ARC, recording non-scan evictions in B1/B2 ghost lists.
    void arc_evict_slot(int32_t s, std::vector<std::pair<int32_t, int32_t>> * upd) {
        if (key_of[s] >= 0) {
            const int32_t old_k    = key_of[s];
            const int     old_list = list_of[s];
            const bool    was_scan = (size_t) s < arc_is_scan_slot.size() && arc_is_scan_slot[s] != 0;
            slot_map[key_layer(old_k)][key_expert(old_k)] = empty;
            if (upd) {
                upd->emplace_back(old_k, empty);
            }
            key_of[s] = -1;
            if (!was_scan) {
                const int8_t ghost_dst = (old_list == ARC_LIST_T2) ? 2 : 1;
                arc_ghost_push_mru(ghost_dst, old_k);
            }
        } else {
            n_filled++;
        }
    }

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    // few_rows > 0 (fork SURGE-PROMPT, LLAMA_MOE_CACHE_FEWROW_CPU): instead of n_cpu, the misses that this ubatch routes to
    // at most few_rows tokens are left to the CPU (lowest CRF first if the zero slots run out); the others are uploaded
    std::vector<int32_t> miss_rows; // [n_expert] tokens routed to each expert, only with few_rows > 0
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool advance = true, int32_t few_rows = 0,
            std::vector<std::pair<int32_t, int32_t>> * upd = nullptr, const int32_t * deferred = nullptr,
            int scan_hint = -1) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        const int32_t lim = exp_limit(il);
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            // [B2] Skipped routes (< 0 or sentinel >= layer's expert count) belong to the other bucket and do not touch cache slots.
            if (ids[i] < 0 || ids[i] >= lim) {
                continue;
            }
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) (n_slots - n_dead)) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // Protect the entire union from eviction during the lookup, but only promote confirmed rows.
        auto confirmed = [&](int32_t e) {
            if (!deferred) {
                return true;
            }
            for (int64_t i = 0; i < n_tokens; ++i) {
                const int32_t * row = ids + i*n_used;
                if (deferred[i] < 0 && std::find(row, row + n_used, e) != row + n_used) {
                    return true;
                }
            }
            return false;
        };

        const bool is_scan = arc_enabled && ((scan_hint > 0) || (scan_hint < 0 && is_scan_batch(n_tokens, n_used, uniq.size())));
        if (arc_enabled) {
            arc_sync_lengths();
            if (is_scan) {
                arc_scan_batches++;
            }
        }

        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            if (arc_enabled) {
                if (slots[e] < n_slots) {
                    n_hit++;
                    if (is_scan) {
                        // Scan hits do NOT promote T1 -> T2 and do NOT disturb T2 MRU order.
                        arc_scan_hits++;
                    } else if (confirmed(e)) {
                        use(il, key);
                        move(slots[e], ARC_LIST_T2, false);
                        arc_is_scan_slot[slots[e]] = 0;
                    }
                } else {
                    if (!is_scan && confirmed(e)) {
                        use(il, key);
                    }
                    misses.push_back(e);
                }
            } else {
                if (confirmed(e)) {
                    use(il, key);
                    if (slots[e] < n_slots) {
                        move(slots[e], class_of(key));
                    }
                }
                if (slots[e] < n_slots) {
                    n_hit++;
                } else {
                    misses.push_back(e);
                }
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = 0;
        if (few_rows > 0) {
            miss_rows.assign(n_expert, 0);
            for (size_t i = 0; i < n_ids; ++i) {
                if (ids[i] >= 0 && ids[i] < lim) {
                    miss_rows[ids[i]]++;
                }
            }
            for (int32_t e : misses) {
                n_c += miss_rows[e] <= few_rows ? 1 : 0;
            }
        } else {
            n_c = std::min(n_cpu(misses.size()), misses.size());
        }
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                if (few_rows > 0) {
                    const bool few_a = miss_rows[a] <= few_rows;
                    const bool few_b = miss_rows[b] <= few_rows;
                    if (few_a != few_b) {
                        return few_a; // the few-row misses first: only they go to the CPU
                    }
                }
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                if (upd) {
                    upd->emplace_back(make_key(il, e), n_slots + z);
                }
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        int32_t n_staged = 0;
        const int32_t live_cap = n_slots - n_dead;
        for (int32_t e : misses) {
            const int32_t key = make_key(il, e);
            if (arc_enabled) {
                const bool conf = confirmed(e);
                int8_t ghost = 0;
                bool b2_hit = false;
                if (is_scan) {
                    arc_scan_misses++;
                    if (arc_ghost_list[key] != 0) {
                        arc_ghost_remove(key);
                    }
                } else {
                    ghost = arc_ghost_list[key];
                    if (ghost == 1) {
                        arc_b1_hits++;
                        const int32_t delta = (arc_b1_len >= arc_b2_len) ? 1 : std::max<int32_t>(1, arc_b2_len / std::max<int32_t>(1, arc_b1_len));
                        arc_target = std::min<int32_t>(live_cap, arc_target + delta);
                        arc_ghost_remove(key);
                    } else if (ghost == 2) {
                        arc_b2_hits++;
                        b2_hit = true;
                        const int32_t delta = (arc_b2_len >= arc_b1_len) ? 1 : std::max<int32_t>(1, arc_b1_len / std::max<int32_t>(1, arc_b2_len));
                        arc_target = std::max<int32_t>(0, arc_target - delta);
                        arc_ghost_remove(key);
                    } else if (live_cap > 0 && arc_b1_len + arc_b2_len >= live_cap) {
                        if (arc_b1_len >= arc_b2_len && arc_b1_len > 0) {
                            arc_ghost_pop_lru(1);
                        } else if (arc_b2_len > 0) {
                            arc_ghost_pop_lru(2);
                        }
                    }
                }

                const int32_t s = arc_victim_keep(il, b2_hit, is_scan, [](int32_t) { return false; });
                if (s < 0) {
                    GGML_ABORT("no MoE cache victim");
                }
                if (admit_budget >= 0 && n_filled == live_cap) {
                    const int32_t old = key_of[s];
                    const bool better = old < 0 || ghost != 0 || crf[key] > decayed_crf(key_layer(old), old) + admit_margin;
                    const bool admit  = better && admit_budget > 0;
                    if (!admit && n_staged < n_stage) {
                        if (better) {
                            declined_budget = true;
                            declined.push_back(key);
                        }
                        slots[e] = stage_base + n_staged;
                        fills.push_back({ e, stage_base + n_staged });
                        if (upd) {
                            upd->emplace_back(key, stage_base + n_staged);
                        }
                        n_staged++;
                        continue;
                    }
                    if (admit) {
                        admit_budget--;
                    }
                }

                arc_evict_slot(s, upd);
                key_of[s] = key;
                slots[e]  = s;
                if (is_scan) {
                    if (is_prior_floor(key) || is_prior_soft(key)) {
                        move(s, ARC_LIST_T2, false);
                        arc_is_scan_slot[s] = 0;
                    } else {
                        // Scan miss inserts at T1 LRU head and leaves NO ghost entry when evicted.
                        move(s, ARC_LIST_T1, true);
                        arc_is_scan_slot[s] = 1;
                    }
                } else if (!conf) {
                    move(s, ARC_LIST_T1, n_filled == live_cap);
                    arc_is_scan_slot[s] = 1;
                } else if (ghost != 0 || is_prior_floor(key) || is_prior_soft(key)) {
                    move(s, ARC_LIST_T2, false);
                    arc_is_scan_slot[s] = 0;
                } else {
                    move(s, ARC_LIST_T1, false);
                    arc_is_scan_slot[s] = 0;
                }
                fills.push_back({ e, s });
                if (upd) {
                    upd->emplace_back(key, s);
                }
                continue;
            }

            const int32_t s = victim(il);
            if (admit_budget >= 0 && n_filled == n_slots - n_dead) {
                // fork (INKMISS, R3): admit, or stage while staging slots last
                const int32_t old = key_of[s];
                const bool better = old < 0 || crf[key] > decayed_crf(key_layer(old), old) + admit_margin;
                const bool admit  = better && admit_budget > 0;
                if (!admit && n_staged < n_stage) {
                    if (better) {
                        declined_budget = true;
                        declined.push_back(key);
                    }
                    slots[e] = stage_base + n_staged;
                    fills.push_back({ e, stage_base + n_staged });
                    if (upd) {
                        upd->emplace_back(make_key(il, e), stage_base + n_staged);
                    }
                    n_staged++;
                    continue;
                }
                if (admit) {
                    admit_budget--;
                }
            }
            if (key_of[s] >= 0) {
                const int32_t old_k = key_of[s];
                slot_map[key_layer(old_k)][key_expert(old_k)] = empty;
                if (upd) {
                    upd->emplace_back(old_k, empty);
                }
            } else {
                n_filled++;
            }
            key_of[s] = key;
            slots[e]  = s;
            if (confirmed(e)) {
                move(s, class_of(key));
            } else {
                move(s, 0, n_filled == n_slots - n_dead);
            }
            fills.push_back({ e, s });
            if (upd) {
                upd->emplace_back(key, s);
            }
        }
        if (advance) {
            clock[il] += deferred ? std::count(deferred, deferred + n_tokens, -1) : n_tokens; // fork (INKOFFLOAD): a looped layer's later visits do not age the clock again
        }
        return true;
    }

    // fork (NANO-EXACT-PF Blocker #7): pre-round policy snapshot so verify execution residency is
    // completely decoupled from permanent replacement state. Commit replays ONLY accepted rows
    // against this snapshot and reconciles physical bank contents + device maps before reuse.
    struct policy_snapshot {
        bool    valid    = false;
        int32_t n_filled = 0;
        int32_t head[n_class] = {};
        int32_t tail[n_class] = {};
        std::vector<int32_t> key_of;
        std::vector<int32_t> prev;
        std::vector<int32_t> next;
        std::vector<int8_t>  list_of;
        std::vector<float>   crf;
        std::vector<int64_t> last_use;
        std::vector<int64_t> clock;
        std::vector<int32_t> slot_maps; // [slot_map.size() * n_expert]
        // ARC snapshot fields (populated only when arc_enabled == true)
        bool                 arc_saved   = false;
        int32_t              arc_target  = 0;
        int32_t              arc_t1_len  = 0;
        int32_t              arc_t2_len  = 0;
        int32_t              arc_b1_head = -1;
        int32_t              arc_b1_tail = -1;
        int32_t              arc_b1_len  = 0;
        int32_t              arc_b2_head = -1;
        int32_t              arc_b2_tail = -1;
        int32_t              arc_b2_len  = 0;
        std::vector<int8_t>  arc_ghost_list;
        std::vector<int32_t> arc_ghost_prev;
        std::vector<int32_t> arc_ghost_next;
        std::vector<uint8_t> arc_is_scan_slot;
    };

    struct verify_replay_step {
        int32_t         ci            = -1;
        bool            advance       = true;
        int32_t         n_rows        = 0;
        int32_t         n_guaranteed  = 1;
        int32_t         n_used        = 0;
        const int32_t * ids           = nullptr;
        int32_t         n_skip_prefix = 0; // Blocker #6: leading already-accounted prefix rows (never credited)
    };

    struct bank_reconcile_op {
        int32_t il     = -1;
        int32_t expert = -1;
        int32_t slot   = -1;
    };

    void save_policy_snapshot(policy_snapshot & snap) const {
        snap.valid    = true;
        snap.n_filled = n_filled;
        for (int c = 0; c < n_class; ++c) {
            snap.head[c] = head[c];
            snap.tail[c] = tail[c];
        }
        snap.key_of   = key_of;
        snap.prev     = prev;
        snap.next     = next;
        snap.list_of  = list_of;
        snap.crf      = crf;
        snap.last_use = last_use;
        snap.clock    = clock;
        const size_t n_layers = slot_map.size();
        snap.slot_maps.assign(n_layers * (size_t) n_expert, empty);
        for (size_t il = 0; il < n_layers; ++il) {
            if (slot_map[il] != nullptr) {
                std::copy_n(slot_map[il], exp_limit((int32_t) il), snap.slot_maps.data() + il * (size_t) n_expert);
            }
        }
        snap.arc_saved = arc_enabled;
        if (arc_enabled) {
            snap.arc_target       = arc_target;
            snap.arc_t1_len       = arc_t1_len;
            snap.arc_t2_len       = arc_t2_len;
            snap.arc_b1_head      = arc_b1_head;
            snap.arc_b1_tail      = arc_b1_tail;
            snap.arc_b1_len       = arc_b1_len;
            snap.arc_b2_head      = arc_b2_head;
            snap.arc_b2_tail      = arc_b2_tail;
            snap.arc_b2_len       = arc_b2_len;
            snap.arc_ghost_list   = arc_ghost_list;
            snap.arc_ghost_prev   = arc_ghost_prev;
            snap.arc_ghost_next   = arc_ghost_next;
            snap.arc_is_scan_slot = arc_is_scan_slot;
        }
    }

    void restore_policy_snapshot(const policy_snapshot & snap) {
        GGML_ASSERT(snap.valid && snap.key_of.size() == (size_t) n_slots);
        n_filled = snap.n_filled;
        for (int c = 0; c < n_class; ++c) {
            head[c] = snap.head[c];
            tail[c] = snap.tail[c];
        }
        key_of   = snap.key_of;
        prev     = snap.prev;
        next     = snap.next;
        list_of  = snap.list_of;
        crf      = snap.crf;
        last_use = snap.last_use;
        clock    = snap.clock;
        const size_t n_layers = slot_map.size();
        for (size_t il = 0; il < n_layers; ++il) {
            if (slot_map[il] != nullptr) {
                std::copy_n(snap.slot_maps.data() + il * (size_t) n_expert, exp_limit((int32_t) il), slot_map[il]);
            }
        }
        if (arc_enabled && snap.arc_saved) {
            arc_target       = snap.arc_target;
            arc_t1_len       = snap.arc_t1_len;
            arc_t2_len       = snap.arc_t2_len;
            arc_b1_head      = snap.arc_b1_head;
            arc_b1_tail      = snap.arc_b1_tail;
            arc_b1_len       = snap.arc_b1_len;
            arc_b2_head      = snap.arc_b2_head;
            arc_b2_tail      = snap.arc_b2_tail;
            arc_b2_len       = snap.arc_b2_len;
            arc_ghost_list   = snap.arc_ghost_list;
            arc_ghost_prev   = snap.arc_ghost_prev;
            arc_ghost_next   = snap.arc_ghost_next;
            arc_is_scan_slot = snap.arc_is_scan_slot;
        }
        evict_rebuild();
    }

    // fork (NANO-EXACT-PF B5/Blocker #7, Section 9): execution-only verify planner (zero heap allocs).
    // Separates execution residency from permanent replacement state:
    //   - Protects every resident expert across all rows [0..n_rows) during verify execution.
    //   - When total misses <= n_vstage (common case), stages ALL misses (guaranteed + speculative) in
    //     [n_slots, n_slots + n_vstage) with ZERO permanent eviction and ZERO slot_map/key_of mutation.
    //   - When total misses > n_vstage (cold verify with n_spec <= n_vstage), stages ALL speculative-only
    //     misses plus as many guaranteed misses as fit, and borrows temporary permanent execution slots
    //     only for the remaining guaranteed misses (reconciled cleanly against pre_snap at commit time).
    //   - Never touches CRF, last_use, or clock during verify execution.
    bool plan_verify(int32_t il, const int32_t * ids, int32_t n_ids, int32_t n_used, int32_t n_guaranteed,
            int32_t n_vstage, std::vector<fill> & fills, int32_t * out_slots, size_t & n_hit,
            std::vector<std::pair<int32_t, int32_t>> * upd, llama_moe_og_verify_stats * vstats,
            int32_t n_skip_prefix = 0, bool is_replay = false, int32_t * vstage_cursor = nullptr) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }

        const int32_t lim = exp_limit(il);
        int32_t * slots = slot_map[il];
        llama_moe_og_verify_entry entries[GGML_MOE_OG_MAX_IDS];
        const int32_t n_uniq = llama_moe_og_verify_classify(
                ids, n_ids, n_used, lim, slots, n_slots, n_guaranteed, entries, GGML_MOE_OG_MAX_IDS, n_skip_prefix);

        for (int32_t i = 0; i < n_uniq; ++i) {
            seen[entries[i].expert] = seen_gen;
        }

        int32_t guar_misses[GGML_MOE_OG_MAX_IDS];
        int32_t spec_misses[GGML_MOE_OG_MAX_IDS];
        int32_t n_guar_m = 0;
        int32_t n_spec_m = 0;

        for (int32_t i = 0; i < n_uniq; ++i) {
            const llama_moe_og_verify_entry & ent = entries[i];
            const int32_t e = ent.expert;
            switch (ent.action) {
                case LLAMA_MOE_OG_VA_HIT_GUAR:
                    n_hit++;
                    if (vstats) { vstats->hits_guar++; }
                    break;
                case LLAMA_MOE_OG_VA_HIT_SPEC:
                    n_hit++;
                    if (vstats) { vstats->hits_spec++; }
                    break;
                case LLAMA_MOE_OG_VA_ADMIT_GUAR:
                    guar_misses[n_guar_m++] = e;
                    if (vstats) { vstats->admit_guar++; }
                    break;
                case LLAMA_MOE_OG_VA_STAGE_SPEC:
                    spec_misses[n_spec_m++] = e;
                    break;
            }
        }

        // B5: NEVER silently promote speculative-only misses into permanent cache slots on staging overflow.
        // For checkpoint replay (`is_replay == true`), there are zero speculative rows (only already-accounted
        // prefix + accepted rows, and commit ALWAYS restores pre_snap before replaying accepted rows sequentially),
        // so prefix misses may borrow temporary execution slots alongside accepted misses if total > n_vstage.
        if (!is_replay && n_spec_m > n_vstage) {
            if (vstats) { vstats->stage_overflow += (uint64_t) (n_spec_m - n_vstage); }
            return false;
        }

        std::sort(guar_misses, guar_misses + n_guar_m);
        std::sort(spec_misses, spec_misses + n_spec_m);

        // Prefer staging ALL misses when total misses fit in n_vstage so permanent bank residency stays 100%
        // untouched during verify/replay execution. Borrow temporary permanent execution slots only for excess
        // misses on cold rounds (restored from pre_snap and reconciled cleanly at commit time).
        const int32_t n_total_m = n_guar_m + n_spec_m;
        const int32_t n_borrow  = n_total_m > n_vstage ? (n_total_m - n_vstage) : 0;
        if ((!is_replay && n_borrow > n_guar_m) || n_hit + (size_t) n_borrow > (size_t) (n_slots - n_dead)) {
            return false;
        }

        int32_t borrow_list[GGML_MOE_OG_MAX_IDS];
        int32_t n_borrow_g = std::min(n_borrow, n_guar_m);
        int32_t n_borrow_s = n_borrow - n_borrow_g;
        for (int32_t i = 0; i < n_borrow_g; ++i) { borrow_list[i] = guar_misses[i]; }
        for (int32_t i = 0; i < n_borrow_s; ++i) { borrow_list[n_borrow_g + i] = spec_misses[i]; }

        for (int32_t i = 0; i < n_borrow; ++i) {
            const int32_t e = borrow_list[i];
            if (arc_enabled) {
                arc_sync_lengths();
            }
            const int32_t s = victim(il);
            const int32_t key = make_key(il, e);
            if (arc_enabled) {
                if (arc_ghost_list[key] != 0) {
                    arc_ghost_remove(key);
                }
                arc_evict_slot(s, upd);
                key_of[s] = key;
                slots[e]  = s;
                move(s, (is_prior_floor(key) || is_prior_soft(key)) ? ARC_LIST_T2 : ARC_LIST_T1, false);
                arc_is_scan_slot[s] = 0;
            } else {
                if (key_of[s] >= 0) {
                    const int32_t old_k = key_of[s];
                    slot_map[key_layer(old_k)][key_expert(old_k)] = empty;
                    if (upd) {
                        upd->emplace_back(old_k, empty);
                    }
                } else {
                    n_filled++;
                }
                key_of[s] = key;
                slots[e]  = s;
                move(s, class_of(key));
            }
            fills.push_back({ e, s });
            if (upd) {
                upd->emplace_back(key, s);
            }
        }

        int32_t stage_list[GGML_MOE_OG_MAX_IDS];
        int32_t n_stage_list = 0;
        for (int32_t i = n_borrow_g; i < n_guar_m; ++i) {
            stage_list[n_stage_list++] = guar_misses[i];
        }
        for (int32_t i = n_borrow_s; i < n_spec_m; ++i) {
            stage_list[n_stage_list++] = spec_misses[i];
        }
        std::sort(stage_list, stage_list + n_stage_list);

        int32_t staged_exp[GGML_MOE_OG_MAX_IDS];
        int32_t staged_slt[GGML_MOE_OG_MAX_IDS];
        int32_t n_staged = 0;
        const int32_t vs_base = (vstage_cursor != nullptr && n_vstage > 0)
                ? ((*vstage_cursor % n_vstage) + n_vstage) % n_vstage
                : 0;
        for (int32_t i = 0; i < n_stage_list; ++i) {
            const int32_t e  = stage_list[i];
            const int32_t vs = n_slots + ((vs_base + n_staged) % n_vstage);
            staged_exp[n_staged] = e;
            staged_slt[n_staged] = vs;
            n_staged++;
            fills.push_back({ e, vs });
        }
        if (vstage_cursor != nullptr && n_vstage > 0 && n_staged > 0) {
            *vstage_cursor = (vs_base + n_staged) % n_vstage;
        }
        if (vstats) {
            vstats->staged_spec += (uint64_t) n_spec_m;
        }

        if (out_slots != nullptr) {
            for (int32_t i = 0; i < n_ids; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= lim) {
                    out_slots[i] = -1;
                    continue;
                }
                int32_t s = slots[e];
                if (s >= n_slots) {
                    for (int32_t j = 0; j < n_staged; ++j) {
                        if (staged_exp[j] == e) {
                            s = staged_slt[j];
                            break;
                        }
                    }
                }
                out_slots[i] = s;
            }
        }

        if (vstats) {
            vstats->lookups++;
            vstats->total_rows += (uint64_t) (n_used > 0 ? n_ids / n_used : 1);
        }
        return true;
    }

    // Blocker #5: roll back any temporary permanent execution-slot borrows from a verify round to `pre_snap`
    // with ZERO inferred acceptance (pure-staging rounds leave key_of == pre_snap.key_of -> 0 ops, map unchanged).
    void rollback_verify_to_snapshot(
            const policy_snapshot          & pre_snap,
            std::vector<bank_reconcile_op> & out_ops,
            bool                           & out_map_changed) {
        out_ops.clear();
        const std::vector<int32_t> phys_key_of = key_of;
        const bool phys_changed = (phys_key_of != pre_snap.key_of);
        restore_policy_snapshot(pre_snap);
        out_map_changed = phys_changed;
        if (phys_changed) {
            for (int32_t s = 0; s < n_slots; ++s) {
                if (key_of[s] != phys_key_of[s] && key_of[s] >= 0) {
                    out_ops.push_back({ key_layer(key_of[s]), key_expert(key_of[s]), s });
                }
            }
            std::sort(out_ops.begin(), out_ops.end(), [](const bank_reconcile_op & a, const bank_reconcile_op & b) {
                if (a.il != b.il) { return a.il < b.il; }
                if (a.expert != b.expert) { return a.expert < b.expert; }
                return a.slot < b.slot;
            });
        }
        GGML_ASSERT(verify_invariants());
    }

    // Core sequential accepted-only replay: when `pre_snap != nullptr`, restores `pre_snap` first (fast direct commit);
    // when `pre_snap == nullptr`, replays on top of the current post-intervening-graph state (detached verify commit).
    void reconcile_verify_commit_impl(
            const policy_snapshot            * pre_snap,
            const verify_replay_step         * steps,
            size_t                             n_steps,
            int32_t                            n_accepted_rows,
            std::vector<bank_reconcile_op>   & out_ops,
            bool                             & out_map_changed) {
        out_ops.clear();
        const std::vector<int32_t> phys_key_of = key_of;
        bool phys_changed_during_verify = false;
        if (pre_snap != nullptr) {
            phys_changed_during_verify = (phys_key_of != pre_snap->key_of);
            restore_policy_snapshot(*pre_snap);
        }

        const int32_t n_acc_clamped = std::max<int32_t>(0, n_accepted_rows);
        int32_t max_k = 0;
        for (size_t i = 0; i < n_steps; ++i) {
            const int32_t pfx   = std::clamp(steps[i].n_skip_prefix, 0, steps[i].n_rows);
            const int32_t avail = steps[i].n_rows - pfx;
            const int32_t k     = std::clamp(n_acc_clamped, 0, avail);
            if (k > max_k) {
                max_k = k;
            }
        }

        std::vector<fill> dummy_fills, dummy_cpu;
        size_t dummy_hit = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        for (int32_t r = 0; r < max_k; ++r) {
            for (size_t i = 0; i < n_steps; ++i) {
                const verify_replay_step & st = steps[i];
                const int32_t pfx   = std::clamp(st.n_skip_prefix, 0, st.n_rows);
                const int32_t avail = st.n_rows - pfx;
                const int32_t k     = std::clamp(n_acc_clamped, 0, avail);
                if (r >= k || st.ci < 0 || st.ci >= (int32_t) slot_map.size() ||
                        slot_map[st.ci] == nullptr || st.n_used <= 0 || st.ids == nullptr) {
                    continue;
                }
                const bool ok = plan(st.ci, st.ids + (size_t) (pfx + r) * st.n_used, (size_t) st.n_used,
                        /*n_tokens=*/1, st.n_used, /*n_zero=*/0, no_cpu,
                        dummy_fills, dummy_cpu, dummy_hit, st.advance, /*few_rows=*/0, nullptr);
                GGML_ASSERT(ok && "accepted-only verify replay must fit live cache slots");
            }
        }

        out_map_changed = phys_changed_during_verify;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (key_of[s] != phys_key_of[s]) {
                out_map_changed = true;
                if (key_of[s] >= 0) {
                    out_ops.push_back({ key_layer(key_of[s]), key_expert(key_of[s]), s });
                }
            }
        }
        std::sort(out_ops.begin(), out_ops.end(), [](const bank_reconcile_op & a, const bank_reconcile_op & b) {
            if (a.il != b.il) { return a.il < b.il; }
            if (a.expert != b.expert) { return a.expert < b.expert; }
            return a.slot < b.slot;
        });
        GGML_ASSERT(verify_invariants());
    }

    // Blocker #7: restore pre-round policy snapshot, replay ONLY accepted rows [0..k_acc) via exact
    // single-row demand plan() (matching accepted-only demand bit-for-bit on CRF, clocks, replacement
    // order, slot_map, and key_of), and emit the minimal set of bank slot materializations needed to
    // reconcile physical GPU bank contents before the next graph runs.
    void reconcile_verify_commit(
            const policy_snapshot            & pre_snap,
            const verify_replay_step         * steps,
            size_t                             n_steps,
            int32_t                            n_accepted_rows,
            std::vector<bank_reconcile_op>   & out_ops,
            bool                             & out_map_changed) {
        reconcile_verify_commit_impl(&pre_snap, steps, n_steps, n_accepted_rows, out_ops, out_map_changed);
    }

    // Blocker #5: replay a detached verify round's accepted rows sequentially on top of the current
    // post-intervening-graph state (well-defined ordering: intervening demand first, then accepted rows).
    void reconcile_verify_commit_detached(
            const verify_replay_step         * steps,
            size_t                             n_steps,
            int32_t                            n_accepted_rows,
            std::vector<bank_reconcile_op>   & out_ops,
            bool                             & out_map_changed) {
        reconcile_verify_commit_impl(nullptr, steps, n_steps, n_accepted_rows, out_ops, out_map_changed);
    }

    // Legacy single-layer helper kept for direct unit tests (delegates credit-only when no snapshot exists).
    void commit_verify_rows(int32_t il, const int32_t * ids, int32_t n_used, int32_t n_accepted_rows, bool advance) {
        if (il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr || n_used <= 0 || n_accepted_rows <= 0) {
            return;
        }
        const int32_t lim = exp_limit(il);
        int32_t * slots = slot_map[il];
        for (int32_t r = 0; r < n_accepted_rows; ++r) {
            if (++seen_gen == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                seen_gen = 1;
            }
            const int32_t base = r * n_used;
            for (int32_t j = 0; j < n_used; ++j) {
                const int32_t e = ids[base + j];
                if (e < 0 || e >= lim || seen[e] == seen_gen) {
                    continue;
                }
                seen[e] = seen_gen;
                const int32_t key = make_key(il, e);
                use(il, key);
                if (slots[e] >= 0 && slots[e] < n_slots) {
                    if (arc_enabled) {
                        move(slots[e], ARC_LIST_T2, false);
                        arc_is_scan_slot[slots[e]] = 0;
                    } else {
                        move(slots[e], class_of(key));
                    }
                }
            }
            if (advance) {
                clock[il] += 1;
            }
        }
    }
};
