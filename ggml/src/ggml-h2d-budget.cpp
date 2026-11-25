#include "ggml-h2d-budget.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>

// HOSTKV08-INK: see ggml-h2d-budget.h

namespace {

struct h2d_budget {
    std::mutex mu;
    bool   loaded  = false;
    size_t total   = 0;   // bytes per round; 0 = off
    int    lsa_pct = 50;

    size_t cap[GGML_H2D_CLASS_COUNT]       = {}; // this round: what the class may use
    size_t used[GGML_H2D_CLASS_COUNT]      = {};
    size_t remainder                       = 0;  // this round: total minus the previous round's demand
    size_t demand                          = 0;  // this round's demand so far
    bool   first                           = true;
    ggml_h2d_budget_stats stats            = {};

    void load_env() {
        if (loaded) {
            return;
        }
        loaded = true;
        const char * mib = getenv("GGML_H2D_BUDGET_MIB");
        const char * pct = getenv("GGML_H2D_BUDGET_LSA_PCT");
        const long long v = mib ? atoll(mib) : 0;
        total   = v > 0 ? (size_t) std::min<long long>(v, 1ll << 20) * 1024u * 1024u : 0;
        lsa_pct = pct && *pct ? std::min(std::max(atoi(pct), 0), 100) : 50;
        start(0, nullptr);
    }

    // caps of a new round from the previous round's demand and use (nullptr: nothing lent)
    void start(size_t prev_demand, const size_t * prev_used) {
        remainder = total > prev_demand ? total - prev_demand : 0;
        size_t base[GGML_H2D_CLASS_COUNT];
        base[GGML_H2D_CLASS_LSA_AHEAD]       = (size_t) ((unsigned long long) remainder * (unsigned) lsa_pct / 100u);
        base[GGML_H2D_CLASS_EXPERT_PREFETCH] = remainder - base[GGML_H2D_CLASS_LSA_AHEAD];
        for (int c = 0; c < GGML_H2D_CLASS_COUNT; ++c) {
            const int o = GGML_H2D_CLASS_COUNT - 1 - c;
            const size_t lent = prev_used && base[o] > prev_used[o] ? base[o] - prev_used[o] : 0;
            cap[c] = std::min(remainder, base[c] + lent);
        }
        for (size_t & u : used) {
            u = 0;
        }
        demand = 0;
    }
};

h2d_budget & budget() {
    static h2d_budget b;
    return b;
}

} // namespace

bool ggml_h2d_budget_on(void) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    b.load_env();
    return b.total > 0;
}

void ggml_h2d_budget_configure(size_t total_bytes, int lsa_pct) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    b.loaded  = true;
    b.total   = total_bytes;
    b.lsa_pct = std::min(std::max(lsa_pct, 0), 100);
    b.first   = true;
    b.stats   = {};
    b.start(0, nullptr);
}

void ggml_h2d_budget_round(void) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    b.load_env();
    if (b.total == 0) {
        return;
    }
    const size_t prev_used[GGML_H2D_CLASS_COUNT] = { b.used[0], b.used[1] };
    const size_t prev_demand = b.demand;
    b.start(prev_demand, b.first ? nullptr : prev_used);
    b.first = false;
    b.stats.rounds++;
}

size_t ggml_h2d_budget_take(enum ggml_h2d_class cls, size_t want, size_t unit) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    b.load_env();
    if (b.total == 0 || want == 0) {
        return want;
    }
    if (cls < 0 || cls >= GGML_H2D_CLASS_COUNT) {
        return 0;
    }
    unit = std::max<size_t>(unit, 1);
    const size_t all   = b.used[0] + b.used[1];
    const size_t left  = std::min(b.cap[cls] > b.used[cls] ? b.cap[cls] - b.used[cls] : 0,
                                  b.remainder > all ? b.remainder - all : 0);
    const size_t grant = std::min(want, left) / unit * unit;
    b.used[cls] += grant;
    b.stats.granted_bytes[cls] += grant;
    b.stats.refused_bytes[cls] += want - grant;
    return grant;
}

void ggml_h2d_budget_demand(size_t bytes) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    b.load_env();
    if (b.total == 0) {
        return;
    }
    b.demand += bytes;
    b.stats.demand_bytes += bytes;
}

void ggml_h2d_budget_get_stats(struct ggml_h2d_budget_stats * out) {
    h2d_budget & b = budget();
    std::lock_guard<std::mutex> lock(b.mu);
    if (out) {
        *out = b.stats;
    }
}

void ggml_h2d_budget_log(void) {
    ggml_h2d_budget_stats s;
    size_t total;
    int pct;
    {
        h2d_budget & b = budget();
        std::lock_guard<std::mutex> lock(b.mu);
        s     = b.stats;
        total = b.total;
        pct   = b.lsa_pct;
    }
    if (total == 0 || s.rounds == 0) {
        return;
    }
    const double mib = 1024.0 * 1024.0;
    GGML_LOG_WARN("H2D BUDGET: ENGAGED %.1f MiB/round (LSA %d%%), rounds=%llu, per round MiB: demand %.2f, "
        "LSA ahead granted %.2f refused %.2f, expert prefetch granted %.2f refused %.2f\n",
        total / mib, pct, (unsigned long long) s.rounds, s.demand_bytes / mib / s.rounds,
        s.granted_bytes[0] / mib / s.rounds, s.refused_bytes[0] / mib / s.rounds,
        s.granted_bytes[1] / mib / s.rounds, s.refused_bytes[1] / mib / s.rounds);
}
