#pragma once

#include "ggml.h"

#include <climits>
#include <cstdint>
#include <cstdlib>

// Pure-C++ helpers shared by nano-hc-tail.cu and CPU-side unit tests (zero CUDA runtime deps).

static inline bool nano_hc_parse_flag(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    if (end != e && *end == '\0') {
        return v != 0;
    }
    auto eq_ci = [](const char * a, const char * b) -> bool {
        while (*a != '\0' && *b != '\0') {
            const char ca = (*a >= 'A' && *a <= 'Z') ? (char) (*a - 'A' + 'a') : *a;
            if (ca != *b) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
}

static inline bool nano_hc_rms_norm_vec_parse(const char * e) {
    return e != nullptr && atoi(e) != 0;
}

// Encodes effective provenance state of a candidate weight tensor (walking the full view_src chain):
//   bit 0: effectively eligible (root->op == GGML_OP_NONE && !any_draft && any_nano_flag)
//   bit 1: GGML_TENSOR_FLAG_NANO_HC_TAIL present anywhere in view chain
//   bit 2: GGML_WEIGHT_ROLE_DRAFT present anywhere in view chain
//   bit 3: view root exists and has root->op == GGML_OP_NONE
static inline uint32_t nano_hc_weight_provenance_state(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0u;
    }
    const ggml_tensor * root = nullptr;
    bool has_nano_flag  = false;
    bool has_draft_flag = false;
    for (const ggml_tensor * p = t; p != nullptr; p = p->view_src) {
        root = p;
        if ((p->flags & GGML_TENSOR_FLAG_NANO_HC_TAIL) != 0) {
            has_nano_flag = true;
        }
        if (ggml_weight_role_is_draft(p)) {
            has_draft_flag = true;
        }
    }
    const bool root_is_leaf = root != nullptr && root->op == GGML_OP_NONE;
    const bool eligible     = root_is_leaf && !has_draft_flag && has_nano_flag;
    return (eligible ? 1u : 0u) |
           (has_nano_flag ? 2u : 0u) |
           (has_draft_flag ? 4u : 0u) |
           (root_is_leaf ? 8u : 0u);
}

static inline bool nano_hc_weight_marked(const ggml_tensor * t) {
    return (nano_hc_weight_provenance_state(t) & 1u) != 0u;
}
