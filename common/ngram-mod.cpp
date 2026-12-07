#include "ngram-mod.h"

#include <algorithm>

//
// common_ngram_mod
//

static constexpr uint64_t NGRAM_MOD_MUL = 6364136223846793005ULL;

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    uint64_t p = 1;
    for (size_t i = 0; i < this->n; ++i) {
        p *= NGRAM_MOD_MUL;
    }
    pow_n = p;

    reset();
}

size_t common_ngram_mod::idx(const entry_t * tokens) const {
    uint64_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*NGRAM_MOD_MUL + (uint64_t) tokens[i];
    }

    const size_t sz = entries.size();
    return (sz & (sz - 1)) == 0 ? (size_t) (res & (uint64_t) (sz - 1)) : (size_t) (res % sz);
}

void common_ngram_mod::add(const entry_t * tokens) {
    const size_t i = idx(tokens);

    if (entries[i] == EMPTY) {
        used++;
    }

    entries[i] = tokens[n];
}

void common_ngram_mod::add_range(const entry_t * tokens, size_t n_positions) {
    if (n_positions == 0 || n == 0 || entries.empty()) {
        return;
    }
    const size_t sz = entries.size();
    const bool pow2 = (sz & (sz - 1)) == 0;
    const uint64_t mask = (uint64_t) (sz - 1);

    uint64_t h = 0;
    for (size_t k = 0; k < n; ++k) {
        h = h*NGRAM_MOD_MUL + (uint64_t) tokens[k];
    }
    for (size_t p = 0; p < n_positions; ++p) {
        const size_t i = pow2 ? (size_t) (h & mask) : (size_t) (h % sz);
        if (entries[i] == EMPTY) {
            used++;
        }
        entries[i] = tokens[p + n];
        if (p + 1 < n_positions) {
            h = h*NGRAM_MOD_MUL + (uint64_t) tokens[p + n] - (uint64_t) tokens[p]*pow_n;
        }
    }
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    const size_t i = idx(tokens);

    return entries[i];
}

void common_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), EMPTY);
    used = 0;
}

size_t common_ngram_mod::get_n() const {
    return n;
}

size_t common_ngram_mod::get_used() const {
    return used;
}

size_t common_ngram_mod::size() const {
    return entries.size();
}

size_t common_ngram_mod::size_bytes() const {
    return entries.size() * sizeof(entries[0]);
}
