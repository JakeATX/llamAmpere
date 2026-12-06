#pragma once

#include "common.cuh"

#include <cstdint>

static constexpr int INK_PFCONV_MIN_T     = 64;
static constexpr int INK_PFCONV_MAX_T     = 4096;
static constexpr int INK_PFCONV_MAX_TERMS = 4;
static constexpr int INK_PFCONV_MAX_STORE = 16;

enum ink_pfconv_store_kind : int {
    INK_PFCONV_STORE_NONE      = 0,
    INK_PFCONV_STORE_SET_ROWS  = 1, // rollback ring: slot = 0..sr_kw-1 writes x_cat(c, T - slot + j), j = 0..2
    INK_PFCONV_STORE_SPAN_CPY  = 2, // single contiguous span CPY: sp_ncols floats starting at sp_col0
    INK_PFCONV_STORE_MULTI_CPY = 3, // up to INK_PFCONV_MAX_STORE 3-col CPY windows
};

struct ink_pfconv_args {
    const float * past    = nullptr;
    int64_t       past_s1 = 0; // floats between channels in past ([3, C])

    const float * cur     = nullptr; // contiguous [C, T], element (c, t) at cur[t * C + c]
    const float * w       = nullptr;
    int64_t       w_s1    = 0; // floats between channels in w ([4, C])

    float *       res     = nullptr; // contiguous [C, T], element (c, t) at res[t * C + c]

    int           C       = 0;
    int           T       = 0;

    float         scale   = 1.0f;
    float         bias    = 0.0f;

    // optional dynamic taps (0..4 terms)
    int           n_terms = 0;
    int           hs      = 0; // head size (C = n_heads * hs)
    int           col[INK_PFCONV_MAX_TERMS]    = {}; // column offset in [0..3]
    const float * tap[INK_PFCONV_MAX_TERMS]    = {};
    int64_t       tap_s1[INK_PFCONV_MAX_TERMS] = {}; // floats between heads (nb[1] / 4)
    int64_t       tap_s2[INK_PFCONV_MAX_TERMS] = {}; // floats between tokens (nb[2] / 4)

    // state store descriptor
    int           store_kind = INK_PFCONV_STORE_NONE;

    // INK_PFCONV_STORE_SET_ROWS
    float *       sr_dst    = nullptr;
    int           sr_kw     = 0;
    int64_t       sr_slot_s = 0; // floats between rollback slots (nb[1] / 4)
    int64_t       sr_ch_s   = 0; // floats between channels (nb[2] / 4)

    // INK_PFCONV_STORE_SPAN_CPY
    float *       sp_dst    = nullptr;
    int           sp_col0   = 0;
    int           sp_ncols  = 0;
    int64_t       sp_ch_s   = 0; // floats between channels

    // INK_PFCONV_STORE_MULTI_CPY
    int           n_store = 0;
    float *       st_dst[INK_PFCONV_MAX_STORE]  = {};
    int           st_col[INK_PFCONV_MAX_STORE]  = {};
    int64_t       st_ch_s[INK_PFCONV_MAX_STORE] = {};
};

void    ggml_cuda_ink_pfconv(ggml_backend_cuda_context & ctx, const ink_pfconv_args & args);
int64_t ggml_cuda_ink_pfconv_count();
