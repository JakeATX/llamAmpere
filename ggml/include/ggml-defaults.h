#pragma once

// Global defaults rollback helper:
//   LLAMA_DEFAULTS=legacy restores prior conservative defaults across all
//   capability-gated and default-ON quick-win levers. Individual <FLAG>=0
//   kill switches always take precedence over defaults.

#ifdef __cplusplus
#include <cstdlib>

static inline bool ggml_defaults_legacy_str(const char * val) {
    if (val == nullptr || val[0] == '\0') {
        return false;
    }
    const char * want = "legacy";
    while (*val != '\0' && *want != '\0') {
        const char c = (*val >= 'A' && *val <= 'Z') ? (char) (*val - 'A' + 'a') : *val;
        if (c != *want) {
            return false;
        }
        ++val;
        ++want;
    }
    return *val == '\0' && *want == '\0';
}

static inline bool ggml_defaults_legacy() {
    return ggml_defaults_legacy_str(std::getenv("LLAMA_DEFAULTS"));
}
#endif
