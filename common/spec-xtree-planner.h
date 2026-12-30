#pragma once
// Wide verify planner for tree speculation (LLAMA_SPEC_WIDE64=1, default off).
//
// A verify step of r rows costs about the same for every r inside one 4-row bucket (the IMMA verify kernels work on
// 8-column tiles and the weights are streamed once per step), so the size of a tree is a choice between buckets, not
// between single rows. This module prices a step (verify by bucket, draft by the number of active users, attention by
// each user's rows and context depth), learns the bucket prices online, and grows the trees of up to 8 users together
// most-probable-node first, then keeps the prefix of that growth with the best objective over the whole step function:
//   - tokens per ms (E / ms) until a throughput estimate exists,
//   - E - lambda * ms afterwards, lambda = the recent tokens per ms at the same number of active users.
// A user's first attn_free_rows rows hide behind the KV key-tile work of its attention; each row past them is charged
// attn_deep_ms_per_row_k * depth_k.
//
// Off (unset or 0): nothing calls into this module and common_spec_xtree keeps its 32-row behavior.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

constexpr int32_t COMMON_SPEC_XTREE_WIDE_MAX_ROWS    = 64;
constexpr int32_t COMMON_SPEC_XTREE_WIDE_MAX_USERS   = 8;
constexpr int32_t COMMON_SPEC_XTREE_WIDE_BUCKETS     = 17; // rows 0, 1..4, 5..8, ..., 61..64
constexpr int32_t COMMON_SPEC_XTREE_WIDE_BUCKET_ROWS = 4;

// LLAMA_SPEC_WIDE64=1 (or common_spec_wide64_force(true)). Read once; force before the first common_spec_xtree_get_cfg()
// call for the 64-row limit to apply.
bool common_spec_wide64_on();
void common_spec_wide64_force(bool on);

inline int32_t common_spec_wide_bucket(int32_t rows) {
    return std::clamp((rows + 3) / 4, 0, COMMON_SPEC_XTREE_WIDE_BUCKETS - 1);
}

struct common_spec_step_cost {
    double  verify_ms[COMMON_SPEC_XTREE_WIDE_BUCKETS]    = {}; // per verify step by 4-row bucket, short context
    double  draft_ms[COMMON_SPEC_XTREE_WIDE_MAX_USERS + 1] = {}; // per draft pass by active users 0..8
    double  attn_ms_per_row_k      = 0.0;  // linear model: ms per row per 1000 context tokens
    double  attn_deep_ms_per_row_k = 0.0;  // deep model: ms per billed row per 1000 context tokens
    int32_t attn_free_rows         = 5;    // deep model: a user is billed max(rows, attn_free_rows) rows
    bool    use_deep_attn          = true;

    // seed prior for one RTX 3090 (300 W) running a ~30B AIT5V model; online learning corrects it
    static common_spec_step_cost default_1card();

    double verify_at(int32_t rows) const { return verify_ms[common_spec_wide_bucket(rows)]; }
    double draft_at(int32_t n_users) const { return draft_ms[std::clamp(n_users, 0, COMMON_SPEC_XTREE_WIDE_MAX_USERS)]; }

    // attention of one user with rows verify rows at depth_k thousand context tokens (0 for rows <= 0)
    double attn_user_ms(int32_t rows, double depth_k) const;

    // rows = total verify rows; without per-user rows the attention uses the linear model with rows spread evenly
    double step_ms(int32_t rows, int32_t n_users, double total_depth_k) const;

    // rows = total verify rows (may include padding); attention billed per user from user_rows / user_depth_k
    double step_ms_per_user(int32_t rows, const int32_t * user_rows, const double * user_depth_k, int32_t n_users) const;
};

// Online bucket prices: a step of a size teaches that size (EMA 0.15) and, much less, every other size (0.02: the pace
// of the machine). The observed / predicted ratio is clamped to [0.5, 1.3] so an outlier (a graph capture, another
// process) moves the table little.
struct common_spec_learned_cost {
    static constexpr double ALPHA_OWN = 0.15;
    static constexpr double ALPHA_ALL = 0.02;
    static constexpr double RATIO_LO  = 0.5;
    static constexpr double RATIO_HI  = 1.3;

    common_spec_step_cost seed;
    double   scale[COMMON_SPEC_XTREE_WIDE_BUCKETS];
    uint32_t seen [COMMON_SPEC_XTREE_WIDE_BUCKETS] = {};
    int32_t  explore_period = 32; // every n-th round tries the size one bucket up or down (0 = never)
    uint64_t rounds = 0;
    uint64_t taught = 0;

    common_spec_learned_cost() : common_spec_learned_cost(common_spec_step_cost::default_1card()) {}
    explicit common_spec_learned_cost(const common_spec_step_cost & s);

    // observed_base_ms: the verify step without its context-dependent attention part (see step_cost.attn_user_ms)
    void teach(int32_t rows, double observed_base_ms);

    // 0 on most rounds; every explore_period-th round +1, then -1 on the next such round, alternating
    int32_t nudge();
    static int32_t nudge_at(uint64_t round, int32_t period);

    double verify_ms(int32_t rows) const;
    // base with each bucket price scaled as learned
    common_spec_step_cost effective_cost(const common_spec_step_cost & base) const;
    common_spec_step_cost current() const { return effective_cost(seed); }

    uint64_t round_count()  const { return rounds; }
    uint64_t taught_count() const { return taught; }
};

// Decayed tokens per ms, one cell per number of active users (0..8), so a 4-user rate never prices a lone user's rows.
struct common_spec_rate_ema {
    struct cell {
        double tok = 0.0;
        double ms  = 0.0;
    };
    cell    of[COMMON_SPEC_XTREE_WIDE_MAX_USERS + 1];
    double  decay = 0.95;
    int32_t users = 1;

    void   set_users(int32_t n) { users = std::clamp(n, 0, COMMON_SPEC_XTREE_WIDE_MAX_USERS); }
    void   add(double tokens, double ms) { add_at(users, tokens, ms); }
    double now() const { return now_at(users); }
    void   add_at(int32_t n_users, double tokens, double ms);
    double now_at(int32_t n_users) const;
};

struct common_spec_plan_candidate {
    int32_t user_idx = 0;    // 0..n_users-1
    int32_t id       = 0;    // caller-assigned node/option id
    float   gain     = 0.0f; // expected additional accepted tokens (marginal reach / take chance)
};

// One user of a joint plan. The caller owns the candidate order (a heap of pending tree options): peek() returns the
// gain of the best pending candidate (<= 0 = none), pop() takes that same candidate (the planner sets user_idx and gain
// from the peek), rollback(n) undoes the last n pops of this user. rollback may be empty when the caller discards
// everything after a plan anyway.
struct common_spec_plan_user {
    double  depth_k   = 0.0;  // context depth in thousands of tokens
    int32_t base_rows = 1;    // rows already committed (anchor = 1)
    float   base_exp  = 1.0f; // expected tokens already committed (anchor = 1.0)
    int32_t max_rows  = COMMON_SPEC_XTREE_WIDE_MAX_ROWS;

    std::function<float()>                      peek;
    std::function<common_spec_plan_candidate()> pop;
    std::function<void(int32_t)>                rollback;
};

struct common_spec_plan_params {
    int32_t max_total_rows = COMMON_SPEC_XTREE_WIDE_MAX_ROWS; // shared verify budget (<= 64)
    int32_t min_total_rows = 0;     // the step verifies at least this many rows (padding)
    int32_t row_round_step = COMMON_SPEC_XTREE_WIDE_BUCKET_ROWS; // verify sizes are multiples of this (4 or 8)
    double  margin         = 0.0;   // a larger prefix must beat the kept one by this relative amount
    bool    use_lagrangian = true;  // E - lambda * ms when the rate has data, else E / ms
    int32_t nudge          = 0;     // +1 / -1: keep the best prefix of the next verify size up / down instead
    bool    update_rate    = true;  // feed the planned (E, ms) to the rate; false when the caller feeds observed ones
};

struct common_spec_plan_result {
    int32_t total_rows  = 0;   // kept rows, base rows included
    int32_t verify_rows = 0;   // the verify size paid for (rounded up, min_total_rows applied)
    int32_t kept        = 0;   // candidates kept
    int32_t popped      = 0;   // candidates popped before the rollback
    int32_t nudged      = 0;   // the nudge that was applied (0 = none fit)
    double  exp_tokens  = 0.0;
    double  step_ms     = 0.0; // verify + draft + attention
    double  attn_ms     = 0.0;
    double  lambda      = 0.0; // tokens per ms used (0 = E / ms objective)
    std::vector<int32_t> user_rows;
    std::vector<common_spec_plan_candidate> selected; // in selection order
};

// Grow all users together and keep the best prefix (see the top of this file). Unkept pops are rolled back per user.
common_spec_plan_result common_spec_plan_joint(std::vector<common_spec_plan_user> & users, const common_spec_step_cost & cost,
        const common_spec_plan_params & pp, common_spec_rate_ema * rate);

// One user whose pending gains are known as a list (sorted by the caller, best first): the kept total rows.
int32_t common_spec_plan_rows_single(int32_t base_rows, double base_exp, const float * gains, int32_t n_gains,
        double depth_k, const common_spec_step_cost & cost, const common_spec_plan_params & pp,
        const common_spec_rate_ema * rate);

// Standalone trees (tests, offline sweeps): each user is a flat node list, parent = index of an earlier node or -1 for
// the anchor, prob = chance the walk takes the node given its parent is reached. A node becomes a candidate once its
// parent is kept; its gain is its reach (the product of probs up to the anchor). selected[].id = node index.
struct common_spec_plan_tree_node {
    int32_t parent = -1;
    float   prob   = 0.0f;
};

struct common_spec_plan_tree {
    double  depth_k  = 0.0;
    int32_t max_rows = COMMON_SPEC_XTREE_WIDE_MAX_ROWS;
    std::vector<common_spec_plan_tree_node> nodes;
};

common_spec_plan_result common_spec_plan_trees_simple(const std::vector<common_spec_plan_tree> & trees,
        const common_spec_step_cost & cost, const common_spec_plan_params & pp, common_spec_rate_ema * rate);
