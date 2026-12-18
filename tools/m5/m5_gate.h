#pragma once

// Router gate mass tally shared by llama-m5-trace and its unit test (tests/test-encfix-a in tools/amp-quant).
// Per layer and ORIGINAL expert id: routed hits, sum of the final (normalised and scaled) gate weights, sum of their squares.
// Same quantities LLAMA_MOE_ROUTE_LOG records (commit 8deb780b3) and the .ampcal v4 gate-mass block stores.

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

struct M5GateTally {
    int64_t               n_expert = 0;
    uint64_t              events   = 0;      // routed (token, slot) pairs counted
    uint64_t              nonfinite = 0;     // gate weights skipped because NaN/Inf (a hard error for the caller)
    uint64_t              out_of_range = 0;  // expert ids outside [0, n_expert) (a hard error for the caller)
    std::vector<uint64_t> hits;
    std::vector<double>   sum;
    std::vector<double>   sq;

    void init(int64_t e) {
        n_expert = e;
        hits.assign((size_t) e, 0u);
        sum.assign((size_t) e, 0.0);
        sq.assign((size_t) e, 0.0);
    }
    // ids and w are [n_tok][n_used] row-major, same order.
    void add(const int32_t * ids, const float * w, int64_t n_used, int64_t n_tok) {
        for (int64_t i = 0; i < n_used * n_tok; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) { ++out_of_range; continue; }
            if (!std::isfinite(w[i])) { ++nonfinite; continue; }
            hits[(size_t) e] += 1u;
            sum[(size_t) e]  += (double) w[i];
            sq[(size_t) e]   += (double) w[i] * (double) w[i];
            ++events;
        }
    }
    double total_sum() const { double t = 0.0; for (double v : sum) t += v; return t; }
};

// 64-bit FNV-1a (offset basis 14695981039346656037, prime 1099511628211); known answer: fnv64("a") = 0xaf63dc4c8601ec8c.
inline uint64_t m5_fnv64_update(uint64_t h, const void * data, size_t n) {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static constexpr uint64_t M5_FNV64_BASIS = 14695981039346656037ull;
