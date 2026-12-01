#pragma once

// --cache-evict value (BC-65, default lru): pick the RAM prompt-cache entry that is cheapest to lose, by estimated
// recompute work saved per resident byte. Pure and header-only (no llama.h) so it is unit tested on its own.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace pc_evict {

struct evict_item {
    double   recompute = 0.0;   // prompt work the entry saves if it is kept (tokens, or ms when a rate is known)
    uint64_t bytes     = 0;     // resident bytes the entry holds
    bool     in_use    = false; // protected: picked only when nothing else is left
    uint64_t age       = 0;     // larger = older; breaks score ties toward the older entry
};

// work saved per resident byte; an entry without bytes costs nothing to keep
inline double evict_score(const evict_item & it) {
    if (it.bytes == 0) {
        return std::numeric_limits<double>::infinity();
    }
    return std::max(0.0, it.recompute) / (double) it.bytes;
}

// the next entry to evict: lowest score, then oldest, then lowest index; protected entries only as a last
// resort (so a caller's "while over the limit" loop always makes progress). -1 only for an empty list.
inline int64_t evict_pick(const std::vector<evict_item> & items) {
    int64_t best = -1;
    for (int pass = 0; pass < 2 && best < 0; ++pass) {
        for (size_t i = 0; i < items.size(); ++i) {
            if (pass == 0 && items[i].in_use) {
                continue;
            }
            if (best < 0) {
                best = (int64_t) i;
                continue;
            }
            const double s = evict_score(items[i]);
            const double b = evict_score(items[best]);
            if (s < b || (s == b && items[i].age > items[best].age)) {
                best = (int64_t) i;
            }
        }
    }
    return best;
}

// entries a value pick can really choose between (not protected). Below 2 the pick is forced (the only unprotected
// entry, or a protected one as the last resort), so it is not a value choice and is not logged as one.
inline size_t n_unprotected(const std::vector<evict_item> & items) {
    size_t n = 0;
    for (const auto & it : items) {
        n += it.in_use ? 0 : 1;
    }
    return n;
}

// BC-65 (port of 9f62fe068): tokens a context checkpoint saves over the next checkpoint below it. Restore takes the
// latest checkpoint at or before the resume, so dropping checkpoint i falls back to the one below (or to a full
// re-read). n_tokens in list order; the result is aligned with the input.
inline std::vector<int64_t> checkpoint_marginal_tokens(const std::vector<int64_t> & n_tokens) {
    std::vector<size_t> idx(n_tokens.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return n_tokens[a] < n_tokens[b]; });
    std::vector<int64_t> res(n_tokens.size(), 0);
    int64_t prev = 0;
    for (size_t k = 0; k < idx.size(); ++k) {
        const int64_t cur = std::max<int64_t>(0, n_tokens[idx[k]]);
        res[idx[k]] = std::max<int64_t>(0, cur - prev);
        prev = std::max(prev, cur);
    }
    return res;
}

} // namespace pc_evict
