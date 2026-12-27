#pragma once

// Lookahead (Belady style) victim ordering hints for the MoE expert caches. Opt-in, default off.
//
// Environment:
//   LLAMA_MOE_BELADY_LOOKAHEAD=1      enable (default 0)
//   LLAMA_MOE_BELADY_HORIZON=N        max predicted distance, 1..254 (default 8)
//
// The table is indexed by the LRU key of llama_moe_cache_lru: phys_layer * n_expert + expert, where phys_layer is
// the cache layer index used by the LRU (the canonical visit of a looped layer, the cold bucket of a split layer is
// its own layer). Distances count advance_layer() calls of that layer. Not thread safe: one writer per table.

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

constexpr uint8_t LLAMA_MOE_BELADY_DIST_UNKNOWN    = 255;
constexpr uint8_t LLAMA_MOE_BELADY_DEFAULT_HORIZON = 8;

struct llama_moe_belady_config {
    bool    enabled = false;
    uint8_t horizon = LLAMA_MOE_BELADY_DEFAULT_HORIZON;

    static bool parse_int(const char * str, long & out) {
        if (str == nullptr || str[0] == '\0') {
            return false;
        }
        char * end = nullptr;
        errno = 0;
        const long v = strtol(str, &end, 10);
        if (end == str || *end != '\0' || errno == ERANGE) {
            return false;
        }
        out = v;
        return true;
    }

    static llama_moe_belady_config parse(const char * enabled_str, const char * horizon_str = nullptr) {
        llama_moe_belady_config cfg;
        long v = 0;
        if (parse_int(enabled_str, v)) {
            cfg.enabled = v != 0;
        }
        if (parse_int(horizon_str, v)) {
            cfg.horizon = (uint8_t) (std::min)((std::max)(v, 1L), 254L);
        }
        return cfg;
    }

    static llama_moe_belady_config from_env() {
        return parse(getenv("LLAMA_MOE_BELADY_LOOKAHEAD"), getenv("LLAMA_MOE_BELADY_HORIZON"));
    }
};

struct llama_moe_belady_table {
    bool active = false;
    std::vector<uint8_t> next_use; // [n_phys_layers*n_expert] 1..254 predicted steps to the next use, 255 unknown
    uint64_t hint_updates = 0;
    int32_t  n_phys_layers = 0;
    int32_t  n_expert      = 0;
    uint8_t  horizon       = LLAMA_MOE_BELADY_DEFAULT_HORIZON;

    void init(int32_t n_phys_layers_, int32_t n_expert_, bool enable, uint8_t max_horizon = LLAMA_MOE_BELADY_DEFAULT_HORIZON) {
        n_phys_layers = (std::max)(n_phys_layers_, 0);
        n_expert      = (std::max)(n_expert_, 0);
        horizon       = (uint8_t) (std::min)((std::max)((int) max_horizon, 1), 254);
        active        = enable && n_phys_layers > 0 && n_expert > 0;
        hint_updates  = 0;
        next_use.assign(active ? (size_t) n_phys_layers * (size_t) n_expert : 0, LLAMA_MOE_BELADY_DIST_UNKNOWN);
    }

    void clear() {
        std::fill(next_use.begin(), next_use.end(), LLAMA_MOE_BELADY_DIST_UNKNOWN);
    }

    void clear_layer(int32_t phys_layer) {
        if (!valid_layer(phys_layer)) {
            return;
        }
        const auto first = next_use.begin() + (ptrdiff_t) phys_layer * n_expert;
        std::fill(first, first + n_expert, LLAMA_MOE_BELADY_DIST_UNKNOWN);
    }

    uint8_t distance_by_key(int32_t key) const {
        return key >= 0 && (size_t) key < next_use.size() ? next_use[(size_t) key] : LLAMA_MOE_BELADY_DIST_UNKNOWN;
    }

    uint8_t distance(int32_t phys_layer, int32_t expert) const {
        if (!valid_layer(phys_layer) || expert < 0 || expert >= n_expert) {
            return LLAMA_MOE_BELADY_DIST_UNKNOWN;
        }
        return next_use[(size_t) phys_layer * (size_t) n_expert + (size_t) expert];
    }

    void set_min_distance(int32_t phys_layer, int32_t expert, uint8_t dist) {
        if (!valid_layer(phys_layer) || expert < 0 || expert >= n_expert || dist == LLAMA_MOE_BELADY_DIST_UNKNOWN) {
            return;
        }
        dist = (std::min)((std::max)(dist, (uint8_t) 1), horizon);
        uint8_t & cur = next_use[(size_t) phys_layer * (size_t) n_expert + (size_t) expert];
        if (dist < cur) {
            cur = dist;
            hint_updates++;
        }
    }

    // entries <= steps expire, so a stale prediction never keeps a dead slot resident
    void advance_layer(int32_t phys_layer, uint8_t steps = 1) {
        if (!valid_layer(phys_layer) || steps == 0) {
            return;
        }
        uint8_t * d = next_use.data() + (size_t) phys_layer * (size_t) n_expert;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (d[e] != LLAMA_MOE_BELADY_DIST_UNKNOWN) {
                d[e] = d[e] > steps ? (uint8_t) (d[e] - steps) : LLAMA_MOE_BELADY_DIST_UNKNOWN;
            }
        }
    }

    // expert_ids is [n_tokens][top_k]; ids outside [0, n_expert) are ignored
    void record_verify_window(int32_t phys_layer, const int32_t * expert_ids, int32_t n_tokens, int32_t top_k, bool is_loop_revisit) {
        if (!valid_layer(phys_layer) || expert_ids == nullptr || n_tokens <= 0 || top_k <= 0 ||
                (n_tokens < 2 && !is_loop_revisit)) {
            return;
        }
        first_tok.assign((size_t) n_expert, -1);
        recurs.assign((size_t) n_expert, 0);
        for (int32_t t = 0; t < n_tokens; ++t) {
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t e = expert_ids[(size_t) t * (size_t) top_k + (size_t) k];
                if (e < 0 || e >= n_expert) {
                    continue;
                }
                if (first_tok[e] < 0) {
                    first_tok[e] = t;
                } else if (first_tok[e] != t) {
                    recurs[e] = 1;
                }
            }
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            if (first_tok[e] < 0) {
                continue;
            }
            const int32_t d = is_loop_revisit || recurs[e] ? 1 : (std::min)((std::max)(first_tok[e], 1), (int32_t) horizon);
            set_min_distance(phys_layer, e, (uint8_t) d);
        }
    }

    // future_step_ids[s] holds the future_step_counts[s] experts this layer selects s + 1 steps ahead
    void record_exact_future_routes(int32_t phys_layer, const int32_t * const * future_step_ids, const int32_t * future_step_counts, int32_t n_future_steps) {
        if (!valid_layer(phys_layer) || future_step_ids == nullptr || future_step_counts == nullptr) {
            return;
        }
        for (int32_t s = 0; s < n_future_steps; ++s) {
            const uint8_t d = (uint8_t) (std::min)(s + 1, (int32_t) horizon);
            for (int32_t i = 0; future_step_ids[s] != nullptr && i < future_step_counts[s]; ++i) {
                set_min_distance(phys_layer, future_step_ids[s][i], d);
            }
        }
    }

private:
    std::vector<int32_t> first_tok; // scratch of record_verify_window
    std::vector<uint8_t> recurs;

    bool valid_layer(int32_t phys_layer) const {
        return active && phys_layer >= 0 && phys_layer < n_phys_layers;
    }
};
