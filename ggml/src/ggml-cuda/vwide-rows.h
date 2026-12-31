#pragma once

// Verify batches of 9..32 rows (long drafts, one user) on the routes of narrow batches: the row ranges and the slice
// plan. Plain C++ (no CUDA), so route selection is testable without a card (tests/test-vwide-rows.cpp).

#include <cstdint>
#include <cstdlib>
#include <cstring>

#define GGML_CUDA_VWIDE_MIN_T 9
#define GGML_CUDA_VWIDE_MAX_T 32

// opt-in switches: on only for a set value other than "0"
static inline bool ggml_cuda_vwide_env_on(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

static inline bool ggml_cuda_vwide_rows(int64_t T) {
    return T >= GGML_CUDA_VWIDE_MIN_T && T <= GGML_CUDA_VWIDE_MAX_T;
}

// a window attention node the switch slices: 9..32 rows that one launch of the decode kernel cannot hold (g*rows > 16)
static inline bool ggml_cuda_vwide_attn_wants(int g, int64_t T) {
    return ggml_cuda_vwide_rows(T) && g*T > 16;
}

// widest and narrowest slice of a window attention node with GQA factor g (query heads per KV head); false: no slicing.
// The decode kernels hold at most 16 query rows per KV head (g*rows <= 16) and 8 tokens.
static inline bool ggml_cuda_vwide_attn_widths(int g, int & max_w, int & min_w) {
    if (g < 1 || g > 16) {
        return false;
    }
    max_w = 16/g < 8 ? 16/g : 8;
    // g = 3: at least 3 rows, so that g*rows > 8 (the 16-row kernel form) on every slice
    min_w = g == 3 ? 3 : g <= 2 ? (max_w < 4 ? max_w : 4) : 1;
    return true;
}

// ceil(T / max_w) near-equal slices covering [0, T). Returns their number, 0 when a slice would be under min_w or more
// than cap slices are needed.
static inline int ggml_cuda_rows_plan(int64_t T, int max_w, int min_w, int * off, int * len, int cap) {
    if (T < 1 || max_w < 1 || min_w < 1 || min_w > max_w) {
        return 0;
    }
    const int64_t n = (T + max_w - 1)/max_w;
    if (n > cap) {
        return 0;
    }
    const int base = (int) (T/n);
    const int rem  = (int) (T%n);
    if (base < min_w || base + (rem > 0 ? 1 : 0) > max_w) {
        return 0;
    }
    int cur = 0;
    for (int s = 0; s < (int) n; ++s) {
        const int w = base + (s < rem ? 1 : 0);
        off[s] = cur;
        len[s] = w;
        cur += w;
    }
    return (int) n;
}

// GGML_CUDA_VWIDE_GQA=1: the GQA-group prefill kernel (inkgqa.cu) also takes table-form window attention of 9..63 rows,
// in one launch. Without the switch, and always for the factor form, it starts at 64 rows: the graph asks it at 64 or
// more whether it runs the factor form, so that floor decides the form of the graph.
#define GGML_CUDA_INKGQA_MIN_T 64
// most key splits below 64 rows: one row block has little work, and every split adds a partial of all rows to merge
// (an estimate, not timed; GGML_CUDA_INKGQA_SPLIT overrides it)
#define GGML_CUDA_VWIDE_GQA_SPLIT 4

static inline bool ggml_cuda_vwide_gqa_wants(bool factor, int64_t T, bool on) {
    return on && !factor && T >= GGML_CUDA_VWIDE_MIN_T && T < GGML_CUDA_INKGQA_MIN_T;
}

// fewest rows of an INKREL node the kernel takes
static inline int64_t ggml_cuda_inkgqa_min_t(bool factor, bool on) {
    return on && !factor ? GGML_CUDA_VWIDE_MIN_T : GGML_CUDA_INKGQA_MIN_T;
}

// loop gate: the widest batch split into <= 8-row chunks, from the older settings and the VWIDE switch
static inline int ggml_cuda_vwide_lg_split_max_t(int older_max_t, bool on) {
    return on && older_max_t < GGML_CUDA_VWIDE_MAX_T ? GGML_CUDA_VWIDE_MAX_T : older_max_t;
}

// loop gate: may a run of gates of T rows be grouped (one launch per chunk for G gates)
static inline bool ggml_cuda_vwide_lg_group_rows(int64_t T, bool on) {
    return T <= 8 || (on && ggml_cuda_vwide_rows(T));
}
