#pragma once

// Opt-in universal remaining-budget thinking-block safety net
// (LLAMA_SERVER_THINK_SAFETY_NET=1, default OFF, disabled under LLAMA_DEFAULTS=legacy).
//
// When a request has a finite generation budget max_tokens >= 1024 and is still inside an open
// thinking block once remaining tokens fall to <= min(2048, int(0.15 * max_tokens)) (+ n_forced
// closing tag tokens), force-close the thinking block so the model has room to write a visible
// answer instead of truncating inside thinking with an empty answer.

#include "ggml-defaults.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace server_think_safety {

static constexpr int64_t MIN_MAX_TOKENS = 1024;
static constexpr int64_t MAX_RESERVE    = 2048;

inline bool enabled_from(const char * env_val, bool legacy) {
    if (legacy) {
        return false;
    }
    return env_val != nullptr && env_val[0] != '\0' && std::atoi(env_val) != 0;
}

inline bool enabled() {
    static const bool v = enabled_from(std::getenv("LLAMA_SERVER_THINK_SAFETY_NET"), ggml_defaults_legacy());
    return v;
}

// Returns min(2048, floor(0.15 * max_tokens)) when max_tokens >= 1024, or -1 if inactive.
inline int32_t threshold(int64_t max_tokens) {
    if (max_tokens < MIN_MAX_TOKENS) {
        return -1;
    }
    const int64_t pct = (max_tokens * 15) / 100;
    return (int32_t) std::min<int64_t>(MAX_RESERVE, pct);
}

// Returns true when remaining > 0, max_tokens >= 1024, and remaining <= threshold(max_tokens) + n_forced.
inline bool should_close(int64_t max_tokens, int64_t remaining, int32_t n_forced = 0) {
    if (remaining <= 0) {
        return false;
    }
    const int32_t thresh = threshold(max_tokens);
    if (thresh < 0) {
        return false;
    }
    const int64_t trigger = (int64_t) thresh + std::max<int32_t>(0, n_forced);
    return remaining <= trigger;
}

} // namespace server_think_safety
