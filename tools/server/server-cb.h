#pragma once

// CB-ONECARD-96U: continuous batching for many users (8-96) on one card.
// LLAMA_SERVER_CB=1 (default 0 = off, kill switch = unset/0; off = bit-identical to the base).
//
// What the base server already does (cont_batching, default on): new tasks are taken between update_slots() rounds, so a
// request joins the running batch at the next step, and a finished slot is released in the round it finishes. What it
// does not do at high -np:
//   - with --kv-unified every slot may grow to the whole pool, nothing checks that the running users fit together: the
//     pool fills, decode returns "no KV slot", the batch is halved down to 1 row, then every running slot gets
//     "Context size has been exceeded" (or, with the paged SJ-KVaRN pool, ELASTICMEM preempts the newest user);
//   - a deferred request is retried once per slot release, one task per release (FIFO order is lost when it is
//     deferred again);
//   - the drafter runs at every user count, also where the verify rows no longer pay (the batch is already wide).
// On:
//   - KV budget admission (unified KV only): a request starts only if its claim fits next to the busy slots' claims:
//       claim = min(pool, prompt + gen) + margin,  gen = n_predict if set, else GEN_RESERVE (capped to the pool)
//     a busy slot claims max(its admission claim, cells it holds now + margin). Idle slots' cached prefixes are not
//     counted: they are purged on demand (try_clear_idle_slots). With nothing running a request is always admitted
//     (a prompt larger than the pool gets the base error, it is never stuck in the queue);
//   - an active-user cap (MAX_ACTIVE, default -np);
//   - a FIFO wait queue: a request that does not fit waits; younger requests wait behind it (FIFO=0: they may pass);
//     every slot release re-tries every waiting request in arrival order; QUEUE_MAX > 0 answers 503 past that depth;
//   - draft gate: above SPEC_OFF_ABOVE generating users a fresh round is a plain step (no draft, no verify rows), back
//     on at SPEC_ON_AT or fewer (hysteresis). Verification is exact and the target samples one token per committed
//     position either way, so this changes only how many rows a round verifies, not what a user receives.
// Per-user math is unchanged: admission only moves a request's start time; the batch shape changes rounding only as
// any arrival-time difference does in the base server.
//
// Env (all integers):
//   LLAMA_SERVER_CB               1 = on
//   LLAMA_SERVER_CB_KV_BUDGET     pool cells to admit against (0 = auto: n_ctx of the unified pool, or the paged pool's
//                                 capacity if smaller)
//   LLAMA_SERVER_CB_GEN_RESERVE   cells reserved for the reply of a request without n_predict (default 1024); a reply
//                                 that grows past its reservation over-commits the pool (the base overflow path applies)
//   LLAMA_SERVER_CB_MARGIN        cells per user for one decode step (draft + verify rows) and a partial record group
//                                 (default 256)
//   LLAMA_SERVER_CB_MAX_ACTIVE    most users decoding or reading at once (0 = -np)
//   LLAMA_SERVER_CB_QUEUE_MAX     most requests waiting on the budget before new ones get 503 (0 = no limit)
//   LLAMA_SERVER_CB_FIFO          1 = strict arrival order (default), 0 = a smaller request may start ahead
//   LLAMA_SERVER_CB_SPEC_OFF_ABOVE  draft off when more users than this generate (0 = never)
//   LLAMA_SERVER_CB_SPEC_ON_AT      draft back on at this many or fewer (default SPEC_OFF_ABOVE - max(1, OFF/8))

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <set>

struct server_cb {
    // ---- config
    bool    on            = false;
    int64_t kv_budget     = 0;
    int32_t gen_reserve   = 1024;
    int32_t margin        = 256;
    int32_t max_active    = 0;
    int32_t queue_max     = 0;
    bool    fifo          = true;
    int32_t spec_off_above = 0;
    int32_t spec_on_at     = 0;

    // ---- state
    bool          spec_off = false;
    std::set<int> waiting;          // task ids waiting on the budget / active cap, arrival order = id order

    // ---- counters (log only)
    uint64_t n_admitted      = 0;
    uint64_t n_waited        = 0;   // admissions that waited at least once
    uint64_t n_wait_budget   = 0;   // deferrals for the budget
    uint64_t n_wait_active   = 0;   // deferrals for the active cap
    uint64_t n_wait_fifo     = 0;   // deferrals behind an older waiting request
    uint64_t n_rejected      = 0;   // 503 for a full queue
    uint64_t n_spec_off_rounds = 0;
    bool     engaged_logged  = false;

    enum verdict { ADMIT, WAIT_BUDGET, WAIT_ACTIVE, WAIT_FIFO, REJECT_FULL };

    static const char * verdict_name(verdict v) {
        switch (v) {
            case ADMIT:       return "admit";
            case WAIT_BUDGET: return "wait-budget";
            case WAIT_ACTIVE: return "wait-active";
            case WAIT_FIFO:   return "wait-fifo";
            case REJECT_FULL: return "reject-full";
        }
        return "?";
    }

    static int64_t env_i(const char * name, int64_t def) {
        const char * e = getenv(name);
        if (!e || !e[0]) {
            return def;
        }
        char * end = nullptr;
        const long long v = strtoll(e, &end, 10);
        if (end == e || *end != '\0' || v < 0) {
            return def;
        }
        return std::min<long long>(v, 1LL << 40);
    }

    static server_cb from_env() {
        server_cb c;
        c.on             = env_i("LLAMA_SERVER_CB", 0) != 0;
        c.kv_budget      = env_i("LLAMA_SERVER_CB_KV_BUDGET", 0);
        c.gen_reserve    = (int32_t) std::min<int64_t>(env_i("LLAMA_SERVER_CB_GEN_RESERVE", 1024), 1 << 30);
        c.margin         = (int32_t) std::min<int64_t>(env_i("LLAMA_SERVER_CB_MARGIN", 256), 1 << 20);
        c.max_active     = (int32_t) std::min<int64_t>(env_i("LLAMA_SERVER_CB_MAX_ACTIVE", 0), 1 << 20);
        c.queue_max      = (int32_t) std::min<int64_t>(env_i("LLAMA_SERVER_CB_QUEUE_MAX", 0), 1 << 20);
        c.fifo           = env_i("LLAMA_SERVER_CB_FIFO", 1) != 0;
        c.spec_off_above = (int32_t) std::min<int64_t>(env_i("LLAMA_SERVER_CB_SPEC_OFF_ABOVE", 0), 1 << 20);
        const int64_t on_at = env_i("LLAMA_SERVER_CB_SPEC_ON_AT", -1); // unset / invalid = -1 = default
        c.spec_on_at     = on_at < 0 ? default_spec_on_at(c.spec_off_above) : (int32_t) std::min<int64_t>(on_at, 1 << 20);
        c.spec_on_at     = std::min(c.spec_on_at, c.spec_off_above);
        return c;
    }

    static int32_t default_spec_on_at(int32_t off_above) {
        return off_above <= 0 ? 0 : std::max<int32_t>(0, off_above - std::max<int32_t>(1, off_above / 8));
    }

    // pool cells to admit against: the env override, else the unified pool (paged capacity if known and smaller)
    int64_t pool(int64_t n_ctx_pool, int64_t paged_capacity) const {
        if (kv_budget > 0) {
            return kv_budget;
        }
        return paged_capacity > 0 ? std::min(n_ctx_pool, paged_capacity) : n_ctx_pool;
    }

    // cells a request claims for its whole life: prompt + reply reservation (n_predict if set, else gen_reserve; none for
    // a request that does not sample), capped to the slot's context, plus the per-user margin
    int64_t claim(int64_t n_prompt, int64_t n_predict, bool sampling, int64_t n_ctx_cap) const {
        const int64_t gen  = !sampling ? 0 : (n_predict >= 0 ? n_predict : (int64_t) gen_reserve);
        const int64_t body = n_ctx_cap > 0 ? std::min(n_ctx_cap, n_prompt + gen) : n_prompt + gen;
        return std::max<int64_t>(0, body) + margin;
    }

    // a busy slot's claim: its admission claim, or what it holds now if that is more (a reply past its reservation)
    int64_t busy_claim(int64_t admit_claim, int64_t n_held) const {
        return std::max<int64_t>(admit_claim, n_held + margin);
    }

    // drop waiting ids that are no longer queued (cancelled / dropped); `exists` asks the task queue. Returns how many.
    size_t prune(const std::function<bool(int)> & exists, int current_id) {
        size_t n = 0;
        for (auto it = waiting.begin(); it != waiting.end();) {
            if (*it != current_id && !exists(*it)) {
                it = waiting.erase(it);
                ++n;
            } else {
                ++it;
            }
        }
        return n;
    }

    bool older_waiting(int id) const {
        return !waiting.empty() && *waiting.begin() < id;
    }

    // the admission decision for request `id` that claims `need` cells, next to busy claims summing `reserved` in a pool
    // of `pool_cells` (pool_cells <= 0 = no budget check: split KV, the per-slot context is the limit), with `n_active`
    // users running and at most `n_active_max` (0 = no cap); the request takes `n_new` slots (1 + its child tasks).
    // Updates the waiting set and counters.
    verdict decide(int id, int64_t need, int64_t reserved, int64_t pool_cells, int32_t n_active, int32_t n_active_max,
                   int32_t n_new = 1) {
        const bool was_waiting = waiting.count(id) > 0;
        verdict v = ADMIT;
        if (n_active <= 0) {
            v = ADMIT;                                              // never stuck: alone, a request always starts
        } else if (fifo && older_waiting(id)) {
            v = WAIT_FIFO;
        } else if (n_active_max > 0 && n_active + std::max<int32_t>(1, n_new) > n_active_max) {
            v = WAIT_ACTIVE;
        } else if (pool_cells > 0 && reserved + need > pool_cells) {
            v = WAIT_BUDGET;
        }
        if (v != ADMIT && !was_waiting && queue_max > 0 && (int64_t) waiting.size() >= queue_max) {
            ++n_rejected;
            return REJECT_FULL;
        }
        switch (v) {
            case ADMIT:
                ++n_admitted;
                if (was_waiting) {
                    ++n_waited;
                    waiting.erase(id);
                }
                break;
            case WAIT_BUDGET: ++n_wait_budget; waiting.insert(id); break;
            case WAIT_ACTIVE: ++n_wait_active; waiting.insert(id); break;
            case WAIT_FIFO:   ++n_wait_fifo;   waiting.insert(id); break;
            case REJECT_FULL: break;
        }
        return v;
    }

    // draft gate with hysteresis: true = this round may draft
    bool spec_allowed(int32_t n_generating) {
        if (spec_off_above <= 0) {
            spec_off = false;
            return true;
        }
        if (!spec_off && n_generating > spec_off_above) {
            spec_off = true;
        } else if (spec_off && n_generating <= spec_on_at) {
            spec_off = false;
        }
        if (spec_off) {
            ++n_spec_off_rounds;
        }
        return !spec_off;
    }
};
