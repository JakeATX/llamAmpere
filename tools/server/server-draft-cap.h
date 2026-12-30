#pragma once

// Multi-user concurrent draft-slot cap and verify-token budget scheduler.
//
// When N >= 2 server slots are decoding concurrently, allowing every slot to
// run speculative drafting simultaneously inflates verify batch width and
// drives MoE expert-union misses, PCIe traffic, and scratch pressure.
//
// This scheduler caps both:
//   1. The number of simultaneously drafting slots per round
//      (LLAMA_SERVER_MAX_DRAFT_SLOTS; 0/off = kill switch), and
//   2. The total verify-batch token count across all active slots
//      (LLAMA_SERVER_MAX_VERIFY_TOKENS; 0/off = uncapped).
//
// Active slots that are not selected to draft in a round still advance via a
// compact 0-draft plain batched step (1 row), so no slot starves. Slots that
// already hold a retained partial draft or replay keep it untouched to preserve
// exact lossless speculative verification.

#include <cstddef>
#include <cstdint>
#include <vector>

enum class server_draft_cap_policy : int {
    HYBRID       = 0, // expected marginal acceptance * fairness aging boost
    ROUND_ROBIN  = 1, // strict rotating window across active generating slots
    ALL_OR_PLAIN = 2, // draft when N <= max_draft_slots, else plain steps for all fresh slots
};

struct server_draft_cap_config {
    bool                    kill_switch          = false; // explicit 0/off disables cap completely
    bool                    explicit_slot_cap    = false; // true if LLAMA_SERVER_MAX_DRAFT_SLOTS > 0 was set
    int32_t                 max_draft_slots      = 0;     // 0 = auto (2 on offloaded MoE sweet spot)
    bool                    explicit_token_cap   = false; // true if LLAMA_SERVER_MAX_VERIFY_TOKENS was set
    int32_t                 max_verify_tokens    = 0;     // 0 = auto (8 on offloaded MoE sweet spot)
    server_draft_cap_policy policy               = server_draft_cap_policy::HYBRID;
    double                  fairness_age_weight  = 0.25;  // per-waited-round priority boost in HYBRID mode
    int32_t                 fairness_age_cap     = 16;    // max waited rounds counted in priority boost
};

struct server_draft_cap_slot_req {
    int32_t             slot_id         = 0;
    int32_t             requested_draft = 0;   // desired fresh draft tokens (>= 0)
    int32_t             retained_draft  = -1;  // >= 0 if slot holds an in-flight partial draft or replay
    int32_t             existing_cap    = -1;  // >= 0 if an earlier row budget already capped this slot
    std::vector<double> accept_prob;           // conditional acceptance probs per draft position (empty -> 0.85)
};

struct server_draft_cap_plan {
    bool                 engaged             = false;
    int32_t              effective_slot_cap  = 0;
    int32_t              effective_token_cap = 0;
    int32_t              n_drafting_slots    = 0;
    int32_t              total_verify_tokens = 0;
    std::vector<int32_t> draft_limits; // per input slot: >= 0 capped draft count, -1 = unconstrained
};

struct server_draft_cap {
    server_draft_cap_config cfg;

    // Fairness state across rounds
    size_t               rr_cursor = 0;
    std::vector<int32_t> wait_rounds; // indexed by slot_id

    // Telemetry counters
    uint64_t n_rounds             = 0;
    uint64_t n_capped_rounds      = 0;
    uint64_t n_plain_routed_slots = 0;
    bool     logged               = false;

    static server_draft_cap from_env();
    static server_draft_cap from_config(const server_draft_cap_config & config);
    static const char *     policy_name(server_draft_cap_policy policy);

    // Compute per-slot draft limits for one server decode round.
    // auto_moe_sweet_spot: true when offloaded MoE ONEGRAPH / expert-cache sweet spot is active
    // and legacy defaults are not forced.
    server_draft_cap_plan plan(
            const std::vector<server_draft_cap_slot_req> & reqs,
            bool auto_moe_sweet_spot = false);

    void reset_state();
};
