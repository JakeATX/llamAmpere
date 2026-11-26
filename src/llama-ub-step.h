#pragma once

// fork (UBSTEP): pure pieces of the dynamic ub fit (LLAMA_UB_STEP_FINE=1, default off).
//   llama_ub_step_next : the next prompt rung below a rung that did not fit (fine: 4096 3072 2048 1536 1024 768 512)
//   llama_ub_loan_plan : how a rung's GPU compute buffer is split into equal chunks over the unused KV tails, with
//                        owned chunks topping up what the tails cannot hold (the loan covers the shortfall)
// No model, no GPU: tests/test-ub-step.cpp checks them.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

static inline bool llama_ub_step_fine_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_UB_STEP_FINE");
        return e && e[0] && atoi(e) != 0;
    }();
    return on;
}
// LLAMA_UB_STEP_FINE=2: one spare chunk instead of the base two (test arm: can reach a rung the 2-spare plan misses)
static inline size_t llama_ub_step_fine_slack() {
    static const size_t slack = [] { const char * e = getenv("LLAMA_UB_STEP_FINE"); return e && atoi(e) == 2 ? 1u : 2u; }();
    return slack;
}

// Next rung below `rows` (never below `floor`). Coarse (base): rows / 2. Fine: the largest value under `rows` of the
// form 2^k or 3 * 2^k that is a multiple of 256, so 4096 -> 3072 -> 2048 -> 1536 -> 1024 -> 768 -> 512.
static inline uint32_t llama_ub_step_next(uint32_t rows, uint32_t floor, bool fine) {
    if (rows <= floor) {
        return floor;
    }
    uint32_t next = rows / 2;
    if (fine) {
        uint32_t p = 1;
        while ((uint64_t) p * 2 < rows) {
            p *= 2;
        }
        // p = largest power of two below rows
        const uint64_t q = (uint64_t) p + p / 2;
        next = p;
        if (q < rows && q % 256 == 0) {
            next = (uint32_t) q;
        }
    }
    return next > floor ? next : floor;
}

// Floor of the reserve-error path with the fine ladder: never below 512 rows (or -ub when smaller), so only tested
// sizes are reachable (4096 3072 2048 1536 1024 768 512); the base path keeps its own floor.
static inline uint32_t llama_ub_fine_floor(uint32_t base_floor, uint32_t n_ubatch) {
    return std::min(n_ubatch, std::max(base_floor, 512u));
}

struct llama_ub_loan_plan_t {
    bool     ok        = false;
    size_t   chunk     = 0;  // bytes per chunk (aligned)
    size_t   n_total   = 0;  // chunks the compute is placed in (ceil(bytes / chunk) + 2 slack, as the base loan)
    size_t   n_kv      = 0;  // chunks lent from the KV tails
    size_t   n_owned   = 0;  // chunks allocated fresh (owned) to top up
    size_t   kv_bytes  = 0;  // sum of the KV tails (loanable)
    const char * why   = ""; // decline reason when !ok
};

static inline size_t llama_ub_align_up(size_t x, size_t a) { return a ? (x + a - 1) / a * a : x; }
static inline size_t llama_ub_align_down(size_t x, size_t a) { return a ? x / a * a : x; }

// bytes        : the rung's GPU compute buffer
// largest      : the largest single tensor of that buffer (a chunk holds at least 1.25x it, as the base loan)
// tails        : usable bytes of each KV tail region (what llama_kv_cache::scratch_tails reports)
// owned_budget : bytes that may be allocated fresh (free memory under the card line minus the headroom)
// max_chunks   : vbuffer chunk limit (16)
// Picks the chunk size with the fewest owned bytes; ties go to fewer chunks.
static inline llama_ub_loan_plan_t llama_ub_loan_plan(size_t bytes, size_t largest, size_t alignment,
        const std::vector<size_t> & tails, size_t owned_budget, size_t max_chunks = 16, size_t slack = 2) {
    llama_ub_loan_plan_t best;
    for (size_t t : tails) {
        best.kv_bytes += t;
    }
    if (bytes == 0 || largest == 0) {
        best.why = "empty compute graph";
        return best;
    }
    if (tails.empty() || best.kv_bytes == 0) {
        best.why = "no unused KV tail";
        return best;
    }
    const size_t min_chunk = llama_ub_align_up(largest + (largest >> 2), alignment);
    std::vector<size_t> cands;
    for (size_t t : tails) {
        for (size_t k = 1; k <= max_chunks; ++k) {
            const size_t c = llama_ub_align_down(t / k, alignment);
            if (c >= min_chunk) {
                cands.push_back(c);
            }
        }
    }
    for (size_t parts = 1; parts + slack <= max_chunks; ++parts) {
        cands.push_back(llama_ub_align_up(std::max(min_chunk, (bytes + parts - 1) / parts), alignment));
    }
    bool any_count = false;
    bool any_kv = false;
    size_t best_owned = SIZE_MAX;
    for (size_t c : cands) {
        if (c < min_chunk || c == 0) {
            continue;
        }
        const size_t n_total = (bytes + c - 1) / c + slack;
        if (n_total > max_chunks) {
            continue;
        }
        any_count = true;
        size_t fit = 0;
        for (size_t t : tails) {
            fit += t / c;
        }
        const size_t n_kv = std::min(fit, n_total);
        if (n_kv == 0) {
            continue;
        }
        any_kv = true;
        const size_t n_owned = n_total - n_kv;
        const size_t owned = n_owned * c;
        if (owned > owned_budget) {
            continue;
        }
        if (!best.ok || owned < best_owned || (owned == best_owned && n_total < best.n_total)) {
            best.ok = true;
            best.chunk = c;
            best.n_total = n_total;
            best.n_kv = n_kv;
            best.n_owned = n_owned;
            best_owned = owned;
        }
    }
    if (!best.ok) {
        best.why = !any_count ? "more than 16 chunks needed" :
                   !any_kv    ? "no KV tail holds one chunk" :
                                "KV tails + free memory short of the compute";
    }
    return best;
}
