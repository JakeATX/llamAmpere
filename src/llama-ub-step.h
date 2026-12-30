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
// LLAMA_UB_STEP_MID=1 (off until measured): when a rung does not fit, 3072, 1536 and 768 rows are tried between the powers
// of two; nothing else of LLAMA_UB_STEP_FINE changes (no cap, the same KV loan). A few missing MiB cost a quarter of the rows then, not half
static inline bool llama_ub_step_mid_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_UB_STEP_MID"); return e && *e && atoi(e) != 0; }();
    return on;
}
// LLAMA_UB_STEP_FINE=3: the loan of KV tails alone is tried first, the topped-up one when the tails cannot hold the chunks
// (many layers with a small tail each: a plain cache of a model with many layers). No cap on the rows.
static inline bool llama_ub_step_fine_second() {
    static const bool second = [] { const char * e = getenv("LLAMA_UB_STEP_FINE"); return e && atoi(e) == 3; }();
    return second;
}
// LLAMA_UB_STEP_FINE=2: one spare chunk instead of the base two (test arm: can reach a rung the 2-spare plan misses)
static inline size_t llama_ub_step_fine_slack() {
    static const size_t slack = [] { const char * e = getenv("LLAMA_UB_STEP_FINE"); return e && atoi(e) == 2 ? 1u : 2u; }();
    return slack;
}

// LLAMA_UB_STEP_FINE_MAX=<rows>: with the fine ladder on, prompt ubatch rows never exceed this (default 1536, the largest
// size with a passing teacher KLD vs 512 rows, E21 11-26: 768 +1.7e-5, 1536 +8.6e-5, 2048 +2.4e-4 FAIL). Below 512 -> 512.
static inline uint32_t llama_ub_fine_max_parse(const char * e, bool second = false) {
    long v = e && e[0] ? atol(e) : 0;
    if (v <= 0) {
        v = second ? 1 << 20 : 1536;
    }
    return (uint32_t) std::min<long>(std::max<long>(v, 512), 1 << 20);
}
static inline uint32_t llama_ub_fine_max() {
    static const uint32_t cap = llama_ub_fine_max_parse(getenv("LLAMA_UB_STEP_FINE_MAX"), llama_ub_step_fine_second());
    return cap;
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
    size_t   owned_chunk = 0; // bytes per owned chunk (== chunk for the equal plan)
    bool     mixed     = false; // KV chunks smaller than the largest tensor + one big owned chunk (llama_ub_loan_plan_mixed)
    size_t   big       = 0;  // mixed: least owned chunk (1.25x the largest tensor, aligned)
    size_t   need      = 0;  // mixed: bytes the chunks must hold (compute + slack x KV chunk)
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
            best.owned_chunk = c;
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

// Mixed plan (fine ladder, used when the equal plan above declines). The equal plan needs every chunk >= 1.25x the
// largest tensor; when that is bigger than every KV tail (HOME 24ink 1024 rung 11-26: largest 480 MiB -> 600 MiB chunk,
// tails ~230 MiB) no tail holds a chunk and the loan never engages, although the tails hold 1,844 of 1,847 MiB.
// Here the tails are cut into chunks of their own size (tail / k) and ONE owned chunk holds the big tensors: its size
// is max(1.25x largest, what the KV chunks leave of compute + slack x KV chunk). The allocator seeds each borrowed
// chunk with its own capacity, so the sizes may differ; anything that does not fit fails the reserve (caught, next
// rung). Picks the fewest owned bytes, then the fewest chunks. Owned bytes stay within owned_budget (free - headroom).
static inline llama_ub_loan_plan_t llama_ub_loan_plan_mixed(size_t bytes, size_t largest, size_t alignment,
        const std::vector<size_t> & tails, size_t owned_budget, size_t max_chunks = 16, size_t slack = 2,
        size_t min_owned = 0) {
    llama_ub_loan_plan_t best;
    best.mixed = true;
    for (size_t t : tails) {
        best.kv_bytes += t;
    }
    if (bytes == 0 || largest == 0 || tails.empty() || best.kv_bytes == 0 || max_chunks < 3) {
        best.why = bytes == 0 || largest == 0 ? "empty compute graph" : "no unused KV tail";
        return best;
    }
    const size_t big = llama_ub_align_up(std::max(largest + (largest >> 2), min_owned), alignment);
    size_t best_owned = SIZE_MAX;
    bool any_kv = false;
    for (size_t t : tails) {
        for (size_t k = 1; k <= max_chunks; ++k) {
            const size_t c = llama_ub_align_down(t / k, alignment);
            if (c == 0) {
                break;
            }
            size_t fit = 0;
            for (size_t u : tails) {
                fit += u / c;
            }
            const size_t need = bytes + slack * c;
            // KV chunks: no more than the tails hold, the owned chunk covers >= big, and at most max_chunks - 1 chunks
            // in all (the allocator seeds the last chunk slot as unbounded; keep it free so overflow reports cleanly)
            const size_t want_kv = need > big ? (need - big + c - 1) / c : 0;
            const size_t n_kv = std::min({ fit, max_chunks - 2, want_kv });
            if (n_kv == 0) {
                continue;
            }
            any_kv = true;
            const size_t rest = need > n_kv * c ? need - n_kv * c : 0;
            const size_t owned = std::max(big, llama_ub_align_up(rest, alignment));
            if (owned > owned_budget) {
                continue;
            }
            if (!best.ok || owned < best_owned || (owned == best_owned && n_kv + 1 < best.n_total)) {
                best.ok = true;
                best.chunk = c;
                best.n_kv = n_kv;
                best.n_owned = 1;
                best.n_total = n_kv + 1;
                best.owned_chunk = owned;
                best.big = big;
                best.need = need;
                best_owned = owned;
            }
        }
    }
    if (!best.ok) {
        best.why = !any_kv ? "no KV chunk needed or held" : "the owned chunk (largest live tensors or the rest) is over the owned budget";
    }
    return best;
}

// Raise a mixed plan's owned chunk floor (`big` and `owned_chunk`) after a dry-run allocation reports that
// `owned_need` bytes are required in the owned chunk. Keeps `regrade` from shrinking below `owned_need`.
// Returns false when the aligned requirement exceeds `owned_budget`.
static inline bool llama_ub_loan_mixed_fit_owned(llama_ub_loan_plan_t & p, size_t owned_need, size_t alignment,
        size_t owned_budget) {
    if (!p.ok || !p.mixed) {
        return p.ok;
    }
    // one unit to spare: a chunk filled to its last byte loses its last free block, and the allocator then searches it differently
    const size_t aligned = llama_ub_align_up(owned_need, alignment) + alignment;
    const size_t next_big = std::max(p.big, aligned);
    const size_t next_owned = std::max(p.owned_chunk, next_big);
    if (next_owned > owned_budget) {
        return false;
    }
    p.big = next_big;
    p.owned_chunk = next_owned;
    return true;
}

// After scratch_borrow gave `got` KV chunks: re-fit the owned part. Equal plan: the missing chunks become owned chunks of
// the same size. Mixed plan: the one owned chunk grows by what the missing KV chunks would have held.
// False when no KV chunk came back, the owned bytes exceed owned_budget, or the chunk limit is passed.
static inline bool llama_ub_loan_regrade(llama_ub_loan_plan_t & p, size_t got, size_t alignment, size_t owned_budget,
        size_t max_chunks = 16) {
    if (!p.ok || got == 0) {
        return false;
    }
    if (p.mixed) {
        p.n_kv = std::min(got, p.n_kv);
        const size_t rest = p.need > p.n_kv * p.chunk ? p.need - p.n_kv * p.chunk : 0;
        p.owned_chunk = std::max(p.big, llama_ub_align_up(rest, alignment));
        p.n_owned = 1;
        p.n_total = p.n_kv + 1;
    } else {
        p.n_kv = std::min(got, p.n_total);
        p.n_owned = p.n_total - p.n_kv;
        p.owned_chunk = p.chunk;
    }
    return p.n_total <= max_chunks && p.n_owned * p.owned_chunk <= owned_budget;
}
