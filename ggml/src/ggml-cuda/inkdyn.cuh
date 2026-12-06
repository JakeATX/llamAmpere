#pragma once
#include "common.cuh"

// [INKGLUE DYN] the Inkling dynamic short conv of a full-attention visit (k and v) at decode / verify widths (M <= 8
// tokens per sequence, up to INK_DYN_MAX_SEQS sequences with GGML_CUDA_INKGLUE_DYN_MU=1), in one launch. The graph
// (src/models/inkling2.cpp convolve() with `dynamic`) is, per unit:
//   C = CONCAT(past [3, ch, n_seqs], TRANSPOSE(x) [M, ch, n_seqs]); CPY(VIEW(C, cols s..s+2), state view) per stored
//   window (the conv state store, one per rollback slot with SLOTCPY)
//   y = SSM_CONV(C, w); for each lag: y = ADD(y, MUL(CONT(TRANSPOSE(VIEW(C, col.. col+M-1))) [hs, nh, ...], VIEW(tap)))
//   out = SCALE(ADD(x, y), s, b)
// One thread per (channel, sequence, unit); the arithmetic is the unfused nodes' (ssm_conv_f32 sum, rounded products and
// adds of the binbcast MUL / ADD, the epilogue v*s + b), so the output and state bytes match.
#define INK_DYN_MAX_UNITS 2
#define INK_DYN_MAX_TERMS 4
#define INK_DYN_MAX_M     8
#define INK_DYN_MAX_STORE 8
#define INK_DYN_MAX_SEQS  4

struct ink_dyn_unit_args {
    const float * keep;      // past [3, ch, n_seqs], channel stride keep_nb1, seq stride keep_nb2 (floats)
    int64_t       keep_nb1;
    int64_t       keep_nb2;
    const float * x;         // new rows: token t of channel c, seq s at x[s*x_nb2 + t*x_nb0 + c*x_nb1] (floats)
    int64_t       x_nb0;
    int64_t       x_nb1;
    int64_t       x_nb2;
    const float * w;         // conv weight [4, ch], channel stride w_nb1 (floats)
    int64_t       w_nb1;
    int           n_store;
    float *       store[INK_DYN_MAX_STORE];     // state windows, [3*ch, n_seqs] with seq stride store_nb1 (floats); or spans
    int64_t       store_nb1[INK_DYN_MAX_STORE]; // per-sequence row stride (floats)
    int           store_col[INK_DYN_MAX_STORE]; // first concat column each window copies (0 .. M)
    int           store_cols[INK_DYN_MAX_STORE];  // [CONVSPAN] columns copied per channel (3 legacy; span_cols for conv_span)
    int64_t       store_ch_nb[INK_DYN_MAX_STORE]; // [CONVSPAN] floats between channels in store[k] (3 legacy; span_w)
    int           n_terms;
    int           col[INK_DYN_MAX_TERMS];
    const float * tap[INK_DYN_MAX_TERMS];   // tap of head h, token i, seq s at tap[t][h*tap_nb1[t] + i*tap_nb2[t] + s*tap_nb3[t]]
    int64_t       tap_nb1[INK_DYN_MAX_TERMS];
    int64_t       tap_nb2[INK_DYN_MAX_TERMS];
    int64_t       tap_nb3[INK_DYN_MAX_TERMS];
    int           hs;        // channels per head
    float *       out;       // contiguous [ch, M*n_seqs], seq stride out_nb2 (= M*ch floats)
    int64_t       out_nb2;
    float         scale;
    float         bias;
};

struct ink_dyn_args {
    int               n_units;
    int               ch;
    int               M;
    int               n_seqs;
    bool              has_span; // [CONVSPAN] single-sequence launches only
    ink_dyn_unit_args u[INK_DYN_MAX_UNITS];
};

void ggml_cuda_ink_dyn_conv(ggml_backend_cuda_context & ctx, const ink_dyn_args & args);
