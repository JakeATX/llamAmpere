#include "spec-xtree-planner.h"

#include <atomic>
#include <cmath>
#include <cstdlib>

static std::atomic<int> g_wide64_force{0};

void common_spec_wide64_force(bool on) {
    g_wide64_force.store(on ? 1 : 0);
}

bool common_spec_wide64_on() {
    static const bool env = [] {
        const char * e = std::getenv("LLAMA_SPEC_WIDE64");
        return e && std::atoi(e) != 0;
    }();
    return env || g_wide64_force.load() != 0;
}

//
// step cost
//

common_spec_step_cost common_spec_step_cost::default_1card() {
    // Verify step of the first wide64 kernels (single-slab, no fused wide GLU) measured at 95.6K context: Muse Glimmer
    // 5-bit, SJ-KVaRN 4/4, RTX 3090 at 300 W. Measured rows 1, 8, 16, 24, 32, 48, 64 = 31.488, 35.882, 42.663, 79.060,
    // 102.825, 179.617, 218.358 ms; the other buckets are interpolated linearly at their upper row bound. To be refreshed
    // from the 95.6K sweep of the current kernels.
    // The sweep includes the attention at that depth, which step_ms() adds on top: long-context steps are over-priced
    // until common_spec_learned_cost has seen a few dozen rounds.
    static const double verify[COMMON_SPEC_XTREE_WIDE_BUCKETS] = {
        0.0,
        33.4,  35.9,  39.3,  42.7,  //  1..16
        60.9,  79.1,  90.9,  102.8, // 17..32
        122.0, 141.2, 160.4, 179.6, // 33..48
        189.3, 199.0, 208.7, 218.4, // 49..64
    };
    static const double draft[COMMON_SPEC_XTREE_WIDE_MAX_USERS + 1] = {
        0.0, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5,
    };
    common_spec_step_cost c;
    std::copy(verify, verify + COMMON_SPEC_XTREE_WIDE_BUCKETS, c.verify_ms);
    std::copy(draft, draft + COMMON_SPEC_XTREE_WIDE_MAX_USERS + 1, c.draft_ms);
    // the context ramp of common_spec_xtree_cfg (0.35 ms per row at 16K, 1.10 at 131K) is ~0.0065 ms per row per 1K
    c.attn_ms_per_row_k      = 0.0065;
    c.attn_deep_ms_per_row_k = 0.0060;
    c.attn_free_rows         = 5;
    c.use_deep_attn          = true;
    return c;
}

double common_spec_step_cost::attn_user_ms(int32_t rows, double depth_k) const {
    if (rows <= 0 || !(depth_k > 0.0)) {
        return 0.0;
    }
    if (use_deep_attn) {
        return attn_deep_ms_per_row_k * (double) std::max(rows, attn_free_rows) * depth_k;
    }
    return attn_ms_per_row_k * (double) rows * depth_k;
}

double common_spec_step_cost::step_ms(int32_t rows, int32_t n_users, double total_depth_k) const {
    double ms = verify_at(rows) + draft_at(n_users);
    if (rows > 0 && total_depth_k > 0.0) {
        ms += attn_ms_per_row_k * (double) rows * total_depth_k / (double) std::max(1, n_users);
    }
    return ms;
}

double common_spec_step_cost::step_ms_per_user(int32_t rows, const int32_t * user_rows, const double * user_depth_k,
        int32_t n_users) const {
    double ms = verify_at(rows) + draft_at(n_users);
    for (int32_t u = 0; u < n_users; ++u) {
        ms += attn_user_ms(user_rows[u], user_depth_k[u]);
    }
    return ms;
}

//
// learned cost
//

common_spec_learned_cost::common_spec_learned_cost(const common_spec_step_cost & s) : seed(s) {
    std::fill(scale, scale + COMMON_SPEC_XTREE_WIDE_BUCKETS, 1.0);
}

void common_spec_learned_cost::teach(int32_t rows, double observed_base_ms) {
    if (rows < 1 || rows > COMMON_SPEC_XTREE_WIDE_MAX_ROWS || !std::isfinite(observed_base_ms) || !(observed_base_ms > 0.0)) {
        return;
    }
    const int32_t b    = common_spec_wide_bucket(rows);
    const double  pred = seed.verify_ms[b] * scale[b];
    if (!(pred > 0.0)) {
        return;
    }
    const double q = std::clamp(observed_base_ms / pred, RATIO_LO, RATIO_HI) - 1.0;
    for (int32_t j = 1; j < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++j) {
        scale[j] *= 1.0 + (j == b ? ALPHA_OWN : ALPHA_ALL) * q;
    }
    seen[b]++;
    taught++;
}

int32_t common_spec_learned_cost::nudge_at(uint64_t round, int32_t period) {
    if (period <= 0 || round == 0 || round % (uint64_t) period != 0) {
        return 0;
    }
    return (round / (uint64_t) period) % 2 ? 1 : -1;
}

int32_t common_spec_learned_cost::nudge() {
    return nudge_at(++rounds, explore_period);
}

double common_spec_learned_cost::verify_ms(int32_t rows) const {
    const int32_t b = common_spec_wide_bucket(rows);
    return seed.verify_ms[b] * scale[b];
}

common_spec_step_cost common_spec_learned_cost::effective_cost(const common_spec_step_cost & base) const {
    common_spec_step_cost c = base;
    for (int32_t b = 0; b < COMMON_SPEC_XTREE_WIDE_BUCKETS; ++b) {
        c.verify_ms[b] = base.verify_ms[b] * scale[b];
    }
    return c;
}

//
// rate
//

void common_spec_rate_ema::add_at(int32_t n_users, double tokens, double ms) {
    if (!std::isfinite(tokens) || tokens < 0.0 || !std::isfinite(ms) || !(ms > 0.0)) {
        return;
    }
    cell & c = of[std::clamp(n_users, 0, COMMON_SPEC_XTREE_WIDE_MAX_USERS)];
    c.tok = decay * c.tok + tokens;
    c.ms  = decay * c.ms + ms;
}

double common_spec_rate_ema::now_at(int32_t n_users) const {
    const cell & c = of[std::clamp(n_users, 0, COMMON_SPEC_XTREE_WIDE_MAX_USERS)];
    return c.ms > 0.0 ? c.tok / c.ms : 0.0;
}

//
// joint plan
//

common_spec_plan_result common_spec_plan_joint(std::vector<common_spec_plan_user> & users, const common_spec_step_cost & cost,
        const common_spec_plan_params & pp, common_spec_rate_ema * rate) {
    common_spec_plan_result res;
    const int32_t n_users = (int32_t) users.size();
    if (n_users == 0) {
        return res;
    }
    const int32_t step = std::max(1, pp.row_round_step);
    const int32_t cap  = std::clamp(pp.max_total_rows, 1, COMMON_SPEC_XTREE_WIDE_MAX_ROWS);

    std::vector<int32_t> rows(n_users);
    std::vector<double>  depth(n_users);
    int32_t base_total = 0;
    double  base_exp   = 0.0;
    for (int32_t u = 0; u < n_users; ++u) {
        rows[u]  = std::max(0, users[u].base_rows);
        depth[u] = std::max(0.0, users[u].depth_k);
        base_total += rows[u];
        base_exp   += users[u].base_exp;
    }

    // the verify size a total of rows pays for: the next multiple of step, at least min_total_rows, at most the budget
    auto verify_rows_of = [&](int32_t total) {
        const int32_t v = std::max((total + step - 1) / step * step, pp.min_total_rows);
        return std::min(v, std::max(cap, total));
    };
    auto attn_now = [&]() {
        double a = 0.0;
        for (int32_t u = 0; u < n_users; ++u) {
            a += cost.attn_user_ms(rows[u], depth[u]);
        }
        return a;
    };
    const double draft = cost.draft_at(n_users);
    auto ms_of = [&](int32_t total, double attn) {
        return cost.verify_at(verify_rows_of(total)) + draft + attn;
    };

    const double lam = (pp.use_lagrangian && rate != nullptr) ? std::max(0.0, rate->now_at(n_users)) : 0.0;
    res.lambda = lam;
    auto value = [&](double e, double ms) {
        return lam > 0.0 ? e - lam * ms : (ms > 0.0 ? e / ms : 0.0);
    };

    struct point {
        double e, ms, attn;
    };
    std::vector<point> pts;
    std::vector<common_spec_plan_candidate> taken;
    double  e     = base_exp;
    int32_t total = base_total;
    {
        const double a = attn_now();
        pts.push_back({ e, ms_of(total, a), a });
    }

    // best-first growth over all users; a row's worth is its gain less its own attention at the current price of time
    while (total < cap) {
        const double ms_now   = pts.back().ms;
        const double lam_pick = lam > 0.0 ? lam : (ms_now > 0.0 ? e / ms_now : 0.0);
        int32_t best   = -1;
        double  best_w = 0.0;
        float   best_g = 0.0f;
        for (int32_t u = 0; u < n_users; ++u) {
            const auto & us = users[u];
            if (rows[u] >= us.max_rows || !us.peek || !us.pop) {
                continue;
            }
            const float g = us.peek();
            if (!(g > 0.0f)) {
                continue;
            }
            const double d_attn = cost.attn_user_ms(rows[u] + 1, depth[u]) - cost.attn_user_ms(rows[u], depth[u]);
            const double w = (double) g - lam_pick * d_attn;
            if (best < 0 || w > best_w) {
                best   = u;
                best_w = w;
                best_g = g;
            }
        }
        // no row brings more than its attention costs; the step price can only add to that
        if (best < 0 || (best_w <= 0.0 && total >= pp.min_total_rows)) {
            break;
        }
        common_spec_plan_candidate c = users[best].pop();
        c.user_idx = best;
        c.gain     = best_g;
        e += best_g;
        rows[best]++;
        total++;
        taken.push_back(c);
        const double a = attn_now();
        pts.push_back({ e, ms_of(total, a), a });
    }

    // the best prefix over the whole step function (smaller on ties or within the margin)
    const int32_t n = (int32_t) taken.size();
    int32_t k_min = 0;
    while (k_min < n && base_total + k_min < pp.min_total_rows) {
        ++k_min;
    }
    auto better = [&](int32_t a, int32_t b) {
        const double va = value(pts[a].e, pts[a].ms);
        const double vb = value(pts[b].e, pts[b].ms);
        return lam > 0.0 ? va > vb + pp.margin * std::fabs(vb) : va > vb * (1.0 + pp.margin);
    };
    int32_t keep = k_min;
    for (int32_t k = k_min + 1; k <= n; ++k) {
        if (better(k, keep)) {
            keep = k;
        }
    }
    if (pp.nudge != 0) {
        // the best prefix of the verify size one step up or down, so sizes the plan never picks still get priced
        const int32_t want = verify_rows_of(base_total + keep) + (pp.nudge > 0 ? step : -step);
        int32_t pick = -1;
        for (int32_t k = k_min; k <= n; ++k) {
            if (verify_rows_of(base_total + k) == want && (pick < 0 || better(k, pick))) {
                pick = k;
            }
        }
        if (pick >= 0) {
            keep       = pick;
            res.nudged = pp.nudge > 0 ? 1 : -1;
        }
    }

    std::vector<int32_t> drop(n_users, 0);
    for (int32_t k = keep; k < n; ++k) {
        drop[taken[k].user_idx]++;
        rows[taken[k].user_idx]--;
    }
    for (int32_t u = 0; u < n_users; ++u) {
        if (drop[u] > 0 && users[u].rollback) {
            users[u].rollback(drop[u]);
        }
    }
    taken.resize(keep);

    res.total_rows  = base_total + keep;
    res.verify_rows = verify_rows_of(res.total_rows);
    res.kept        = keep;
    res.popped      = n;
    res.exp_tokens  = pts[keep].e;
    res.step_ms     = pts[keep].ms;
    res.attn_ms     = pts[keep].attn;
    res.user_rows   = std::move(rows);
    res.selected    = std::move(taken);
    if (pp.update_rate && rate != nullptr) {
        rate->add_at(n_users, res.exp_tokens, res.step_ms);
    }
    return res;
}

int32_t common_spec_plan_rows_single(int32_t base_rows, double base_exp, const float * gains, int32_t n_gains,
        double depth_k, const common_spec_step_cost & cost, const common_spec_plan_params & pp,
        const common_spec_rate_ema * rate) {
    int32_t next = 0;
    std::vector<common_spec_plan_user> users(1);
    auto & u = users[0];
    u.depth_k   = depth_k;
    u.base_rows = base_rows;
    u.base_exp  = (float) base_exp;
    u.max_rows  = COMMON_SPEC_XTREE_WIDE_MAX_ROWS;
    u.peek      = [&]() { return next < n_gains ? gains[next] : -1.0f; };
    u.pop       = [&]() { common_spec_plan_candidate c; c.id = next++; return c; };
    u.rollback  = [&](int32_t k) { next -= k; };

    common_spec_plan_params p = pp;
    p.update_rate = false;
    common_spec_rate_ema r;
    if (rate != nullptr) {
        r = *rate;
    }
    return common_spec_plan_joint(users, cost, p, rate != nullptr ? &r : nullptr).total_rows;
}

//
// standalone trees
//

namespace {

struct plan_tree_state {
    std::vector<float>                reach;
    std::vector<std::vector<int32_t>> kids;
    std::vector<uint8_t>              state; // 0 = locked, 1 = candidate, 2 = kept
    std::vector<int32_t>              stack;

    explicit plan_tree_state(const common_spec_plan_tree & t) {
        const int32_t n = (int32_t) t.nodes.size();
        reach.assign(n, 0.0f);
        kids.assign(n, {});
        state.assign(n, 0);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t p    = t.nodes[i].parent;
            const float   prob = std::clamp(t.nodes[i].prob, 0.0f, 1.0f);
            if (p < 0) {
                reach[i] = prob;
                state[i] = 1;
            } else if (p < i) {
                reach[i] = reach[p] * prob;
                kids[p].push_back(i);
            }
        }
    }

    int32_t best() const {
        int32_t b = -1;
        for (int32_t i = 0; i < (int32_t) reach.size(); ++i) {
            if (state[i] == 1 && reach[i] > 0.0f && (b < 0 || reach[i] > reach[b])) {
                b = i;
            }
        }
        return b;
    }

    int32_t take() {
        const int32_t i = best();
        if (i >= 0) {
            state[i] = 2;
            for (const int32_t c : kids[i]) {
                state[c] = 1;
            }
            stack.push_back(i);
        }
        return i;
    }

    void undo(int32_t n) {
        for (; n > 0 && !stack.empty(); --n) {
            const int32_t i = stack.back();
            stack.pop_back();
            for (const int32_t c : kids[i]) {
                state[c] = 0;
            }
            state[i] = 1;
        }
    }
};

} // namespace

common_spec_plan_result common_spec_plan_trees_simple(const std::vector<common_spec_plan_tree> & trees,
        const common_spec_step_cost & cost, const common_spec_plan_params & pp, common_spec_rate_ema * rate) {
    std::vector<plan_tree_state> st;
    st.reserve(trees.size());
    for (const auto & t : trees) {
        st.emplace_back(t);
    }
    std::vector<common_spec_plan_user> users(trees.size());
    for (size_t u = 0; u < trees.size(); ++u) {
        plan_tree_state * s = &st[u];
        users[u].depth_k   = trees[u].depth_k;
        users[u].base_rows = 1;
        users[u].base_exp  = 1.0f;
        users[u].max_rows  = trees[u].max_rows;
        users[u].peek      = [s]() { const int32_t i = s->best(); return i >= 0 ? s->reach[i] : -1.0f; };
        users[u].pop       = [s]() { common_spec_plan_candidate c; c.id = s->take(); return c; };
        users[u].rollback  = [s](int32_t n) { s->undo(n); };
    }
    return common_spec_plan_joint(users, cost, pp, rate);
}
