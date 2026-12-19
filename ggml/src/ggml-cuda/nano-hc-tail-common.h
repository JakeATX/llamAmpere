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

static inline bool nano_hc_is_metadata_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// Encodes effective provenance state of a candidate weight tensor by walking its logical source
// chain through supported metadata-only views/reshapes (handling GGML's flattened view_src) and
// validating the terminal GGML_OP_NONE storage root. Rejects draft ancestors at any level and
// rejects compute ops or in-place compute aliases (e.g. scale_inplace, add_inplace, cpy, dup).
//   bit 0: effectively eligible (valid_chain && root_is_leaf && !any_draft && any_nano_flag)
//   bit 1: GGML_TENSOR_FLAG_NANO_HC_TAIL present anywhere in the logical view chain
//   bit 2: GGML_WEIGHT_ROLE_DRAFT present anywhere in the logical view chain
//   bit 3: valid metadata-only view chain ending at a GGML_OP_NONE storage root matching view_src
static inline uint32_t nano_hc_weight_provenance_state(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0u;
    }
    const ggml_tensor * root = nullptr;
    bool has_nano_flag  = false;
    bool has_draft_flag = false;
    bool valid_chain    = true;

    const ggml_tensor * p = t;
    for (int depth = 0; p != nullptr; ++depth) {
        if (depth >= 64) {
            valid_chain = false;
            break;
        }
        if ((p->flags & GGML_TENSOR_FLAG_NANO_HC_TAIL) != 0) {
            has_nano_flag = true;
        }
        if (ggml_weight_role_is_draft(p)) {
            has_draft_flag = true;
        }
        if (p->op == GGML_OP_NONE) {
            if (p->src[0] != nullptr) {
                valid_chain = false;
                break;
            }
            if (p->view_src != nullptr) {
                if (p->view_src == p) {
                    valid_chain = false;
                    break;
                }
                p = p->view_src;
                continue;
            }
            root = p;
            break;
        }
        if (nano_hc_is_metadata_view_op(p->op)) {
            if (p->src[0] == nullptr || p->view_src == nullptr || p->src[0] == p) {
                valid_chain = false;
                break;
            }
            p = p->src[0];
            continue;
        }
        // Compute op or in-place compute alias (e.g. dup, cpy, add_inplace, scale_inplace, set_rows)
        valid_chain = false;
        break;
    }

    const bool root_is_leaf = valid_chain && root != nullptr &&
                              root->op == GGML_OP_NONE && root->view_src == nullptr;

    // Validate that the flattened storage view_src root agrees with the logical terminal root.
    bool storage_ok = root_is_leaf;
    if (storage_ok && t->view_src != nullptr) {
        const ggml_tensor * sr = t->view_src;
        for (int depth = 0; sr != nullptr && sr->view_src != nullptr; ++depth) {
            if (depth >= 64 || sr->view_src == sr) {
                storage_ok = false;
                break;
            }
            if ((sr->flags & GGML_TENSOR_FLAG_NANO_HC_TAIL) != 0) {
                has_nano_flag = true;
            }
            if (ggml_weight_role_is_draft(sr)) {
                has_draft_flag = true;
            }
            sr = sr->view_src;
        }
        if (sr != root) {
            storage_ok = false;
        }
    }

    const bool chain_ok = valid_chain && storage_ok;
    const bool eligible = chain_ok && !has_draft_flag && has_nano_flag;
    return (eligible ? 1u : 0u) |
           (has_nano_flag ? 2u : 0u) |
           (has_draft_flag ? 4u : 0u) |
           (chain_ok ? 8u : 0u);
}

static inline bool nano_hc_weight_marked(const ggml_tensor * t) {
    return (nano_hc_weight_provenance_state(t) & 1u) != 0u;
}

// Upper bound prevents signed int col += 1024 overflow for widths above INT_MAX - 1023
// (dual RMSNorm kernel also uses uint32_t loop indexing).
static constexpr int64_t NANO_HC_DUAL_RMS_NORM_MAX_COLS = (int64_t) INT_MAX - 1024;

static inline bool nano_hc_dual_rms_norm_width_ok(int64_t ncols) {
    return ncols >= 1024 && ncols <= NANO_HC_DUAL_RMS_NORM_MAX_COLS;
}

// Natural 4-byte float alignment required for all six dual RMSNorm operands
// (preserves support for 4-byte-offset views such as gamma +4B).
static inline bool nano_hc_dual_rms_norm_ptrs_aligned(const void * x0,
                                                      const void * g0,
                                                      const void * mul0,
                                                      const void * x1,
                                                      const void * g1,
                                                      const void * mul1) {
    if (x0 == nullptr || g0 == nullptr || mul0 == nullptr ||
            x1 == nullptr || g1 == nullptr || mul1 == nullptr) {
        return false;
    }
    const uintptr_t bits =
        reinterpret_cast<uintptr_t>(x0) |
        reinterpret_cast<uintptr_t>(g0) |
        reinterpret_cast<uintptr_t>(mul0) |
        reinterpret_cast<uintptr_t>(x1) |
        reinterpret_cast<uintptr_t>(g1) |
        reinterpret_cast<uintptr_t>(mul1);
    return (bits & (alignof(float) - 1u)) == 0u;
}
