#pragma once

// Expert-cache bank grouping and leftover-slot fill (host only, no device code).

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

// value of an opt-in switch: unset or empty is off
static inline bool llama_moe_cache_switch_on(const char * e) {
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

static inline bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b, bool merge_ne2 = false) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || a[i]->nb[1] != b[i]->nb[1] || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
        if (merge_ne2) {
            if (a[i]->ne[0] != b[i]->ne[0] || a[i]->ne[1] != b[i]->ne[1] || a[i]->ne[3] != b[i]->ne[3]) {
                return false;
            }
        } else if (!ggml_are_same_shape(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

// Recover fractional leftover bytes across groups on one device after proportional sizing.
// Iteratively awards +1 slot to the eligible group with the lowest residency fraction (n_slots + 1) / max_slots
// while cost <= remaining bytes (never exceeding max_slots or device budget).
template <typename GroupVec, typename CostFn>
static inline size_t llama_moe_cache_fill_leftover(
        const GroupVec & groups,
        int32_t dev_id,
        size_t cap_bytes,
        std::vector<int32_t> & slots,
        CostFn && alloc_cost) {
    size_t used = 0;
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        if (groups[ig].id == dev_id && slots[ig] > 0) {
            used += alloc_cost(groups[ig], slots[ig]);
        }
    }
    if (cap_bytes <= used) {
        return 0;
    }
    size_t rem = cap_bytes - used;
    size_t added = 0;
    for (;;) {
        size_t best_ig = groups.size();
        double best_frac = 2.0;
        size_t best_cost = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const auto & g = groups[ig];
            if (g.id != dev_id || slots[ig] <= 0 || g.max_slots_cap <= 0 || slots[ig] >= g.max_slots_cap) {
                continue;
            }
            const size_t cur_c = alloc_cost(g, slots[ig]);
            const size_t nxt_c = alloc_cost(g, slots[ig] + 1);
            const size_t cost  = nxt_c > cur_c ? (nxt_c - cur_c) : 0;
            if (cost > rem) {
                continue;
            }
            const double frac = (double) (slots[ig] + 1) / (double) g.max_slots_cap;
            if (best_ig == groups.size() || frac < best_frac || (frac == best_frac && cost < best_cost)) {
                best_ig   = ig;
                best_frac = frac;
                best_cost = cost;
            }
        }
        if (best_ig == groups.size()) {
            break;
        }
        slots[best_ig]++;
        rem -= best_cost;
        added++;
    }
    return added;
}
