#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opt-in marker on ggml_tensor::flags (bit 23; bits 0..4 are GGML_TENSOR_FLAG_*,
// bit 22 is GGML_OP_FLAG_NANO_Q8MV_SKIP, bits 24..28 are GGML_WEIGHT_ROLE_*,
// bits 29..30 are CUDA Q8P flags).
// Set by NemoChonk Nano model loading (only when LLAMA_NANO_Q8MV is active) on
// eligible trunk Q8_0 dense weight tensors so LLAMA_NANO_Q8MV=1 never intercepts
// Flash, unrelated architectures, MTP layers, or compute-buffer tensors.
#define GGML_OP_FLAG_NANO_Q8MV_SKIP (1 << 22)
#define GGML_WEIGHT_FLAG_NANO_Q8MV  (1 << 23)

static inline void ggml_set_nano_q8mv_weight(struct ggml_tensor * t) {
    if (t != NULL) {
        t->flags |= GGML_WEIGHT_FLAG_NANO_Q8MV;
    }
}

static inline bool ggml_is_nano_q8mv_weight(const struct ggml_tensor * t) {
    while (t != NULL) {
        if ((t->flags & GGML_WEIGHT_FLAG_NANO_Q8MV) != 0) {
            return true;
        }
        t = t->view_src;
    }
    return false;
}

// Per-node opt-out marker set on MUL_MAT ops that must stay on the baseline path
// (e.g. last-logit-only output projection after GET_ROWS on n_tokens > 1 graphs,
// or MTP draft-head output projections sharing model.output). Walks src[0] past
// output scale / LoRA wrappers to reach the underlying GGML_OP_MUL_MAT node.
static inline void ggml_set_nano_q8mv_skip(struct ggml_tensor * t) {
    int depth = 0;
    while (t != NULL && depth < 16) {
        if (t->op == GGML_OP_MUL_MAT) {
            t->flags |= GGML_OP_FLAG_NANO_Q8MV_SKIP;
            return;
        }
        t = t->src[0];
        ++depth;
    }
}

static inline bool ggml_is_nano_q8mv_skip(const struct ggml_tensor * t) {
    return t != NULL && (t->flags & GGML_OP_FLAG_NANO_Q8MV_SKIP) != 0;
}

// Normalized boolean environment flag parser shared by the CUDA dispatch, server
// prompt-cache key, and tests. Treats NULL, empty, whitespace-only, "0", "false",
// "off", and "no" (case-insensitive, surrounding ASCII whitespace trimmed) as off.
static inline bool ggml_nano_q8mv_parse_env(const char * v) {
    if (v == NULL) {
        return false;
    }
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') {
        ++v;
    }
    const char * end = v;
    while (*end != '\0') {
        ++end;
    }
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) {
        --end;
    }
    const size_t len = (size_t) (end - v);
    if (len == 0) {
        return false;
    }
    if (len == 1 && v[0] == '0') {
        return false;
    }
    if (len <= 5) {
        char buf[6];
        for (size_t i = 0; i < len; ++i) {
            const char c = v[i];
            buf[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
        }
        buf[len] = '\0';
        if ((len == 5 && buf[0] == 'f' && buf[1] == 'a' && buf[2] == 'l' && buf[3] == 's' && buf[4] == 'e') ||
            (len == 3 && buf[0] == 'o' && buf[1] == 'f' && buf[2] == 'f') ||
            (len == 2 && buf[0] == 'n' && buf[1] == 'o')) {
            return false;
        }
    }
    return true;
}

#ifdef __cplusplus
}
#endif
