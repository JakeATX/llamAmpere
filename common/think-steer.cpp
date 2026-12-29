#include "think-steer.h"

#include <algorithm>

bool common_think_steer_params::valid() const {
    const auto filled = [](const std::vector<std::vector<llama_token>> & tags) {
        return !tags.empty() && std::none_of(tags.begin(), tags.end(), [](const auto & t) { return t.empty(); });
    };
    return filled(start) && filled(end) && n_start >= 0 && (n_deadline < 0 || n_deadline > n_start);
}

bool common_think_steer_params::operator==(const common_think_steer_params & other) const {
    return start == other.start && end == other.end && n_start == other.n_start && n_deadline == other.n_deadline;
}

common_think_steer::common_think_steer(common_think_steer_params p) : params(std::move(p)) {
    for (const auto * tags : { &params.start, &params.end }) {
        for (const auto & tag : *tags) {
            n_tail = std::max(n_tail, tag.size());
        }
    }
    tail.reserve(n_tail + 1);
}

void common_think_steer::reset() {
    tail.clear();
    thinking = false;
    n_think  = 0;
}

bool common_think_steer::completes(const std::vector<std::vector<llama_token>> & tags) const {
    return std::any_of(tags.begin(), tags.end(), [&](const auto & tag) {
        return !tag.empty() && tag.size() <= tail.size() && std::equal(tag.rbegin(), tag.rend(), tail.rbegin());
    });
}

void common_think_steer::accept(llama_token token) {
    tail.push_back(token);
    if (tail.size() > n_tail) {
        tail.erase(tail.begin());
    }
    if (completes(thinking ? params.end : params.start)) {
        thinking = !thinking;
        n_think  = 0;
        tail.clear(); // a tag does not share tokens with the next one
    } else if (thinking) {
        ++n_think;
    }
}

bool common_think_steer::steered() const {
    return thinking && n_think > params.n_start && (params.n_deadline < 0 || n_think <= params.n_deadline);
}

std::vector<std::pair<int32_t, int32_t>> common_think_steer::ranges(const common_think_steer_params & params, const std::vector<llama_token> & tokens) {
    std::vector<std::pair<int32_t, int32_t>> res;
    common_think_steer state(params);
    for (int32_t i = 0; i < (int32_t) tokens.size(); ++i) {
        state.accept(tokens[i]);
        if (!state.steered()) {
            continue;
        }
        if (res.empty() || res.back().second != i) {
            res.emplace_back(i, i);
        }
        res.back().second = i + 1;
    }
    return res;
}
