#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opt-in marker on ggml_tensor::flags (bit 23; bits 0..4 are GGML_TENSOR_FLAG_*,
// bits 24..28 are GGML_WEIGHT_ROLE_*, bits 29..30 are CUDA Q8P flags).
// Set by NemoChonk model loading on its dense weight tensors so LLAMA_NANO_Q8MV=1
// only dispatches on explicitly opted-in Nano weights and never intercepts other
// architectures or compute-buffer tensors.
#define GGML_WEIGHT_FLAG_NANO_Q8MV (1 << 23)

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
