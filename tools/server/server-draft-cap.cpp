#include "server-draft-cap.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr int32_t AUTO_MOE_DRAFT_SLOTS   = 2;
constexpr int32_t AUTO_MOE_VERIFY_TOKENS = 8;
constexpr int32_t MAX_ALLOWED_SLOTS      = 64;
constexpr int32_t MAX_ALLOWED_TOKENS     = 256;
constexpr double  DEFAULT_ACCEPT_PROB    = 0.85;

static std::string to_lower_trimmed(const char * raw) {
    if (raw == nullptr) {
        return {};
    }
    size_t b = 0;
    size_t e = std::strlen(raw);
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) {
        ++b;
    }
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) {
        --e;
    }
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    return out;
}

static bool is_disable_word(const std::string & s) {
    return s == "0" || s == "off" || s == "false" || s == "no" || s == "unlimited" || s == "none";
}

static bool parse_nonneg_int(const std::string & s, int32_t max_val, int32_t & out) {
    if (s.empty()) {
        return false;
    }
    char * end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || v < 0) {
        return false;
    }
    out = static_cast<int32_t>(std::min<long long>(v, max_val));
    return true;
}

static double prob_at(const std::vector<double> & probs, int32_t pos) {
    if (probs.empty()) {
        return DEFAULT_ACCEPT_PROB;
    }
    const size_t idx = static_cast<size_t>(pos) < probs.size() ? static_cast<size_t>(pos) : probs.size() - 1;
    const double p = probs[idx];
    if (!std::isfinite(p)) {
        return DEFAULT_ACCEPT_PROB;
    }
    return std::max(0.0, std::min(1.0, p));
}

static double joint_prob(const std::vector<double> & probs, int32_t pos) {
    double prod = 1.0;
    for (int32_t d = 0; d <= pos; ++d) {
        prod *= prob_at(probs, d);
    }
    return prod;
}

static double expected_draft_gain(const std::vector<double> & probs, int32_t max_depth) {
    double sum  = 0.0;
    double prod = 1.0;
    for (int32_t d = 0; d < max_depth; ++d) {
        prod *= prob_at(probs, d);
        sum += prod;
    }
    return sum;
}

} // namespace

const char * server_draft_cap::policy_name(server_draft_cap_policy policy) {
    switch (policy) {
        case server_draft_cap_policy::HYBRID:       return "hybrid";
        case server_draft_cap_policy::ROUND_ROBIN:  return "round_robin";
        case server_draft_cap_policy::ALL_OR_PLAIN: return "all_or_plain";
    }
    return "hybrid";
}

server_draft_cap server_draft_cap::from_env() {
    server_draft_cap_config c;

    if (const char * raw = std::getenv("LLAMA_SERVER_MAX_DRAFT_SLOTS"); raw != nullptr && raw[0] != '\0') {
        const std::string s = to_lower_trimmed(raw);
        if (is_disable_word(s)) {
            c.kill_switch = true;
        } else {
            int32_t v = 0;
            if (parse_nonneg_int(s, MAX_ALLOWED_SLOTS, v)) {
                if (v == 0) {
                    c.kill_switch = true;
                } else {
                    c.explicit_slot_cap = true;
                    c.max_draft_slots   = v;
                }
            }
        }
    }

    if (const char * raw = std::getenv("LLAMA_SERVER_MAX_VERIFY_TOKENS"); raw != nullptr && raw[0] != '\0') {
        const std::string s = to_lower_trimmed(raw);
        if (is_disable_word(s)) {
            c.explicit_token_cap = true;
            c.max_verify_tokens  = 0;
        } else {
            int32_t v = 0;
            if (parse_nonneg_int(s, MAX_ALLOWED_TOKENS, v)) {
                c.explicit_token_cap = true;
                c.max_verify_tokens  = v;
            }
        }
    }

    if (const char * raw = std::getenv("LLAMA_SERVER_DRAFT_CAP_POLICY"); raw != nullptr && raw[0] != '\0') {
        const std::string s = to_lower_trimmed(raw);
        if (s == "round_robin" || s == "rr" || s == "rotate") {
            c.policy = server_draft_cap_policy::ROUND_ROBIN;
        } else if (s == "all_or_plain" || s == "plain" || s == "cutoff") {
            c.policy = server_draft_cap_policy::ALL_OR_PLAIN;
        } else if (s == "hybrid" || s == "accept") {
            c.policy = server_draft_cap_policy::HYBRID;
        }
    }

    return from_config(c);
}

server_draft_cap server_draft_cap::from_config(const server_draft_cap_config & config) {
    server_draft_cap sched;
    sched.cfg = config;
    return sched;
}

void server_draft_cap::reset_state() {
    rr_cursor = 0;
    wait_rounds.clear();
    n_rounds             = 0;
    n_capped_rounds      = 0;
    n_plain_routed_slots = 0;
    logged               = false;
}

server_draft_cap_plan server_draft_cap::plan(
        const std::vector<server_draft_cap_slot_req> & reqs,
        bool auto_moe_sweet_spot) {
    server_draft_cap_plan out;
    out.draft_limits.assign(reqs.size(), -1);

    if (cfg.kill_switch || reqs.size() <= 1) {
        return out;
    }

    const int32_t slot_cap = cfg.explicit_slot_cap
        ? cfg.max_draft_slots
        : (auto_moe_sweet_spot ? AUTO_MOE_DRAFT_SLOTS : 0);

    const int32_t token_cap = cfg.explicit_token_cap
        ? cfg.max_verify_tokens
        : (auto_moe_sweet_spot ? AUTO_MOE_VERIFY_TOKENS : 0);

    if (slot_cap <= 0 && token_cap <= 0) {
        return out;
    }

    out.engaged             = true;
    out.effective_slot_cap  = slot_cap;
    out.effective_token_cap = token_cap;

    const size_t n = reqs.size();
    const size_t start = rr_cursor % n;

    int32_t max_slot_id = 0;
    for (const auto & r : reqs) {
        if (r.slot_id > max_slot_id) {
            max_slot_id = r.slot_id;
        }
    }
    if (static_cast<size_t>(max_slot_id) + 1 > wait_rounds.size()) {
        wait_rounds.resize(static_cast<size_t>(max_slot_id) + 1, 0);
    }

    std::vector<int32_t> eff_wish(n, 0);
    int32_t used_draft_slots = 0;
    int32_t used_tokens      = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto & r = reqs[i];
        if (r.retained_draft >= 0) {
            // Never truncate an in-flight partial draft or replay: exact lossless verification.
            out.draft_limits[i] = r.retained_draft;
            if (r.retained_draft > 0) {
                ++used_draft_slots;
            }
            used_tokens += 1 + r.retained_draft;
        } else {
            out.draft_limits[i] = 0;
            used_tokens += 1; // Every active slot always keeps its base token (no starvation).
            int32_t w = std::max<int32_t>(0, r.requested_draft);
            if (r.existing_cap >= 0) {
                w = std::min(w, r.existing_cap);
            }
            eff_wish[i] = w;
        }
    }

    int32_t rem_slots = (slot_cap > 0)
        ? std::max<int32_t>(0, slot_cap - used_draft_slots)
        : static_cast<int32_t>(n);

    int32_t rem_tokens = (token_cap > 0)
        ? std::max<int32_t>(0, token_cap - used_tokens)
        : INT32_MAX;

    if (cfg.policy == server_draft_cap_policy::ALL_OR_PLAIN && slot_cap > 0 && static_cast<int32_t>(n) > slot_cap) {
        rem_slots = 0;
    }

    std::vector<size_t> selected;
    const int32_t pick_limit = std::min(rem_slots, rem_tokens);

    if (pick_limit > 0) {
        if (cfg.policy == server_draft_cap_policy::ROUND_ROBIN) {
            for (size_t k = 0; k < n && static_cast<int32_t>(selected.size()) < pick_limit; ++k) {
                const size_t i = (start + k) % n;
                if (reqs[i].retained_draft < 0 && eff_wish[i] > 0 && prob_at(reqs[i].accept_prob, 0) > 0.0) {
                    selected.push_back(i);
                }
            }
        } else {
            struct candidate {
                size_t  idx;
                double  score;
                int32_t age;
                size_t  cyclic_order;
            };
            std::vector<candidate> cands;
            cands.reserve(n);
            const int32_t eval_depth_cap = (token_cap > 0) ? std::max<int32_t>(1, rem_tokens) : 8;
            for (size_t k = 0; k < n; ++k) {
                const size_t i = (start + k) % n;
                if (reqs[i].retained_draft >= 0 || eff_wish[i] <= 0) {
                    continue;
                }
                const int32_t eval_d = std::min(eff_wish[i], eval_depth_cap);
                const double gain = expected_draft_gain(reqs[i].accept_prob, eval_d);
                if (gain <= 0.0) {
                    continue;
                }
                const int32_t sid = std::max<int32_t>(0, reqs[i].slot_id);
                const int32_t age = std::min(wait_rounds[static_cast<size_t>(sid)], std::max<int32_t>(0, cfg.fairness_age_cap));
                const double boost = 1.0 + std::max(0.0, cfg.fairness_age_weight) * static_cast<double>(age);
                cands.push_back({i, gain * boost, age, k});
            }
            std::stable_sort(cands.begin(), cands.end(), [](const candidate & a, const candidate & b) {
                if (std::fabs(a.score - b.score) > 1e-12) {
                    return a.score > b.score;
                }
                if (a.age != b.age) {
                    return a.age > b.age;
                }
                return a.cyclic_order < b.cyclic_order;
            });
            const size_t take = std::min(cands.size(), static_cast<size_t>(pick_limit));
            selected.reserve(take);
            for (size_t j = 0; j < take; ++j) {
                selected.push_back(cands[j].idx);
            }
        }
    }

    // Allocate draft tokens among selected fresh slots within rem_tokens.
    if (!selected.empty()) {
        if (token_cap <= 0) {
            // Uncapped total verify tokens: selected slots draft up to their requested cap.
            for (size_t idx : selected) {
                out.draft_limits[idx] = eff_wish[idx];
            }
        } else {
            // Guarantee every selected drafter gets at least 1 draft token first.
            for (size_t idx : selected) {
                if (rem_tokens <= 0) {
                    break;
                }
                out.draft_limits[idx] = 1;
                --rem_tokens;
            }
            // Greedily assign remaining draft rows by highest marginal expected acceptance,
            // balancing depth across selected drafters on ties.
            while (rem_tokens > 0) {
                size_t best_pos = selected.size();
                double best_marg = 0.0;
                for (size_t s = 0; s < selected.size(); ++s) {
                    const size_t idx = selected[s];
                    if (out.draft_limits[idx] >= eff_wish[idx]) {
                        continue;
                    }
                    const double marg = joint_prob(reqs[idx].accept_prob, out.draft_limits[idx]);
                    if (marg <= 0.0) {
                        continue;
                    }
                    const bool better_val = marg > best_marg + 1e-12;
                    const bool tie_shorter =
                        best_pos < selected.size() &&
                        std::fabs(marg - best_marg) <= 1e-12 &&
                        out.draft_limits[idx] < out.draft_limits[selected[best_pos]];
                    if (better_val || tie_shorter) {
                        best_marg = marg;
                        best_pos  = s;
                    }
                }
                if (best_pos == selected.size()) {
                    break;
                }
                ++out.draft_limits[selected[best_pos]];
                --rem_tokens;
            }
        }
    }

    // Update fairness wait counters, telemetry, and totals.
    bool capped_any = false;
    int32_t total_draft_slots = 0;
    int32_t total_tokens      = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t lim = out.draft_limits[i];
        total_tokens += 1 + std::max<int32_t>(0, lim);
        if (lim > 0) {
            ++total_draft_slots;
        }
        if (reqs[i].retained_draft < 0) {
            const int32_t sid = std::max<int32_t>(0, reqs[i].slot_id);
            if (eff_wish[i] > 0) {
                if (lim > 0) {
                    wait_rounds[static_cast<size_t>(sid)] = 0;
                } else {
                    ++wait_rounds[static_cast<size_t>(sid)];
                    ++n_plain_routed_slots;
                }
                if (lim < eff_wish[i]) {
                    capped_any = true;
                }
            }
        }
    }

    out.n_drafting_slots    = total_draft_slots;
    out.total_verify_tokens = total_tokens;

    ++n_rounds;
    if (capped_any) {
        ++n_capped_rounds;
    }

    // Advance rotation cursor for next round.
    if (cfg.policy == server_draft_cap_policy::ROUND_ROBIN && !selected.empty()) {
        rr_cursor = (selected.back() + 1) % n;
    } else {
        rr_cursor = (start + 1) % n;
    }

    return out;
}
