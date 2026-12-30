#pragma once

// self-draft node tags: libllama marks the few nodes of its draft suffix, the CPU and CUDA backends read the marks.
// Nothing else sets them. With GGML_CUDA_SELFDRAFT_FAST=0 the graph is built from plain nodes without any tag.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GGML_SELFDRAFT_TAG 0x534F4C4F // "SOLO"

// op_params slots, all unused by the untagged nodes
#define GGML_SELFDRAFT_MM_TAG       13 // MUL_MAT: F16 weight, few F32 rows
#define GGML_SELFDRAFT_ACC_TAG       5 // ACC: dst += scale*src1
#define GGML_SELFDRAFT_ACC_SCALE     6 //      f32
#define GGML_SELFDRAFT_ARGMAX_TAG    0 // ARGMAX: smallest id of the largest value, NaN and one id skipped, -1 = no candidate
#define GGML_SELFDRAFT_ARGMAX_SKIP   1 //      the skipped id, -1 = none

#ifdef __cplusplus

static inline bool ggml_selfdraft_fast_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_SELFDRAFT_FAST");
        return e == nullptr || e[0] == '\0' || atoi(e) != 0;
    }();
    return on;
}

// host reference of the tagged ARGMAX
static inline int32_t ggml_selfdraft_argmax_row(const float * x, int64_t n, int32_t skip) {
    int32_t best = -1;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, x + i, sizeof(bits)); // a bit test: x != x does not survive fast-math builds
        if (i == skip || (bits & 0x7FFFFFFFu) > 0x7F800000u) {
            continue;
        }
        if (best < 0 || x[i] > x[best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

#endif // __cplusplus
