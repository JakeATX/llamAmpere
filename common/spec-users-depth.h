#pragma once

// LLAMA_SPEC_USERS_DEPTH=N (off without it): users who draft together with the model's own MTP layers (nextn layers in the
// target file, no drafter file) draft at most N tokens each. A user who drafts alone is not touched. Not the default: on a
// 27B with four users and new chats, N = 3 made replies slower (3K: 20 %, 25K: 13 % faster without), although a start with
// --spec-draft-n-max 3 had been faster. Also off: --spec-draft-n-max given, LLAMA_DEFAULTS=legacy.
// A separate drafter file keeps its depth. LLAMA_SPEC_ROW_COST=1 decides the depth itself, so the cap is not applied.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace common_spec_users_depth {

constexpr int DEPTH = 0;

// the cap of this drafter, 0 = none. env: LLAMA_SPEC_USERS_DEPTH; n_min_adaptive: 0 for a fixed-depth drafter
inline int configure(bool own_mtp_layers, bool user_n_max, bool legacy, const char * env, int n_min_adaptive) {
    const int v = env && env[0] ? std::atoi(env) : DEPTH;
    if (!own_mtp_layers || user_n_max || legacy || v <= 0) {
        return 0;
    }
    return std::max(v, n_min_adaptive);
}

// holds dparams[s].n_max of the users who draft in one round at the cap, and gives the values back after the drafts
struct round {
    int cap = 0; // of the round in flight, 0 = not capped
    std::vector<int32_t> n_max; // [n_seq] as the server gave it

    // n_min: a fixed-depth drafter drops a draft shorter than this, so no user is capped below it (0 = no such rule)
    template <class V>
    void begin(V & dparams, int cap_cfg, bool row_cost_decides, int n_min) {
        int n = 0;
        for (const auto & dp : dparams) {
            n += dp.drafting;
        }
        cap = cap_cfg > 0 && n >= 2 && !row_cost_decides ? cap_cfg : 0;
        n_max.clear();
        if (cap == 0) {
            return;
        }
        for (auto & dp : dparams) {
            n_max.push_back(dp.n_max);
            if (dp.drafting) {
                const int c = std::max({cap, n_min, (int) dp.n_min});
                if (dp.n_max <= 0 || dp.n_max > c) {
                    dp.n_max = c;
                }
            }
        }
    }

    template <class V>
    void end(V & dparams) {
        for (size_t s = 0; s < n_max.size(); ++s) {
            dparams[s].n_max = n_max[s];
        }
    }

    // a user whose own depth is above the cap: a capped round says nothing about the deeper drafts, so it must not move
    // the user's adaptive depth
    bool holds(int own_depth) const { return cap > 0 && own_depth > cap; }
};

} // namespace common_spec_users_depth
