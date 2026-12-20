#pragma once

// Internal ClassLRU replacement state for llama_moe_cache (extracted so production planner,
// verify admission, and resize reconstruction can be tested directly under CPU ASan/UBSan).

#include "ggml.h"
#include "llama-moe-og-exact.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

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

    // [XBYTE] read-only: whether expert e of layer il is resident (no LRU, CRF, clock or slot change)
    bool resident(int32_t il, int32_t e) const {
        return il >= 0 && (size_t) il < slot_map.size() && slot_map[il] != nullptr && e >= 0 && e < n_expert &&
               slot_map[il][e] < n_slots;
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
    }

    // move slot s to the most recently used end of list c
    // Unconfirmed fills go to the victim end once the free slots have been used.
    void move(int32_t s, int c, bool cold = false) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        GGML_ASSERT(c >= 0 && c < n_class);
        const int from = list_of[s];
        GGML_ASSERT(from >= 0 && from < n_class);
        if (from == c && s == (cold ? head[from] : tail[from])) {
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

    // Centralized class-zero guard for uncredited / sub-1.0 / non-finite CRF keys before taking log2.
    // For any credited key (crf >= 1.0f), returns floor(log2(crf)) clamped to [0, n_class - 1].
    // With PFPRIOR active, ranked keys within prior_limit receive at least prior_class.
    int class_of(int32_t key) const {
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
        if (prior_limit > 0 && (size_t) key < prior_rank.size() &&
                prior_rank[key] > 0 && prior_rank[key] <= prior_limit) {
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

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // fork (R4, NEXTPF): victim() that also skips the slots for which keep(s) is true; -1 if every slot is kept
    template <typename K>
    int32_t victim_keep(int32_t il, K && keep) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                if (is_selected(il, key_of[s]) || is_busy(s) || keep(s)) {
                    continue;
                }
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                const double score = std::ldexp((double) (clock[key_layer(key)] - last_use[key]), -c);
                if (score > res_score) {
                    res       = s;
                    res_score = score;
                }
                break; // the least recently used candidate of the list, as candidate()
            }
        }
        return res;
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
                if (il < 0 || il >= (int32_t) slot_map.size() || e < 0 || e >= n_expert ||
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
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = slot_map[il][e];
                if (s >= 0 && s < n_slots) {
                    if (key_of[s] != make_key(il, e)) {
                        return false;
                    }
                }
            }
        }
        return true;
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
            std::vector<std::pair<int32_t, int32_t>> * upd = nullptr, const int32_t * deferred = nullptr) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            // [B2] Skipped routes (< 0 or sentinel == n_expert) belong to the other bucket and do not touch cache slots.
            if (ids[i] < 0 || ids[i] >= n_expert) {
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
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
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

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = 0;
        if (few_rows > 0) {
            miss_rows.assign(n_expert, 0);
            for (size_t i = 0; i < n_ids; ++i) {
                if (ids[i] >= 0 && ids[i] < n_expert) {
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
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (admit_budget >= 0 && n_filled == n_slots - n_dead) {
                // fork (INKMISS, R3): admit, or stage while staging slots last
                const int32_t key = make_key(il, e);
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
            const int32_t key = make_key(il, e);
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
                std::copy_n(slot_map[il], n_expert, snap.slot_maps.data() + il * (size_t) n_expert);
            }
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
                std::copy_n(snap.slot_maps.data() + il * (size_t) n_expert, n_expert, slot_map[il]);
            }
        }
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
            int32_t n_skip_prefix = 0, bool is_replay = false) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }

        int32_t * slots = slot_map[il];
        llama_moe_og_verify_entry entries[GGML_MOE_OG_MAX_IDS];
        const int32_t n_uniq = llama_moe_og_verify_classify(
                ids, n_ids, n_used, n_expert, slots, n_slots, n_guaranteed, entries, GGML_MOE_OG_MAX_IDS, n_skip_prefix);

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
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                const int32_t old_k = key_of[s];
                slot_map[key_layer(old_k)][key_expert(old_k)] = empty;
                if (upd) {
                    upd->emplace_back(old_k, empty);
                }
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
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
        for (int32_t i = 0; i < n_stage_list; ++i) {
            const int32_t e  = stage_list[i];
            const int32_t vs = n_slots + n_staged;
            staged_exp[n_staged] = e;
            staged_slt[n_staged] = vs;
            n_staged++;
            fills.push_back({ e, vs });
        }
        if (vstats) {
            vstats->staged_spec += (uint64_t) n_spec_m;
        }

        if (out_slots != nullptr) {
            for (int32_t i = 0; i < n_ids; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= n_expert) {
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
        int32_t * slots = slot_map[il];
        for (int32_t r = 0; r < n_accepted_rows; ++r) {
            if (++seen_gen == 0) {
                std::fill(seen.begin(), seen.end(), 0);
                seen_gen = 1;
            }
            const int32_t base = r * n_used;
            for (int32_t j = 0; j < n_used; ++j) {
                const int32_t e = ids[base + j];
                if (e < 0 || e >= n_expert || seen[e] == seen_gen) {
                    continue;
                }
                seen[e] = seen_gen;
                const int32_t key = make_key(il, e);
                use(il, key);
                if (slots[e] >= 0 && slots[e] < n_slots) {
                    move(slots[e], class_of(key));
                }
            }
            if (advance) {
                clock[il] += 1;
            }
        }
    }
};
