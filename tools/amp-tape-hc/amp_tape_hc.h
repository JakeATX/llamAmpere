#pragma once

#include <cstdint>
#include <cuda_runtime.h>

enum amp_tape_hc_status {
    AMP_TAPE_HC_OK          = 0,
    AMP_TAPE_HC_UNSUPPORTED = 1, // Unsupported shape/parameter combo: caller should fall back to CPU
    AMP_TAPE_HC_INVALID_ARG = 2, // Null pointer, aliasing, overflow, or invalid argument
    AMP_TAPE_HC_CUDA_ERROR  = 3, // CUDA runtime/launch failure
};

const char * amp_tape_hc_status_str(amp_tape_hc_status s);

// All pointers are device pointers (FP32, contiguous, ggml row-major order: ne[0] fastest).
// All ops forbid in-place writes: output ranges must not alias any input range or each other.
// Unknown/unsupported parameter combinations return AMP_TAPE_HC_UNSUPPORTED for CPU fallback.
// Note: outputs reduced across tokens/threads via FP32 atomicAdd (gwn, gwd, gwi, gwup, gdn,
// gscale, gbase) may vary in the last bits across runs.

struct amp_hc_pre_args {
    const float * x;       // [n_embd, hc, T]
    const float * w;       // gated: [n_embd, hc, T], ungated: [hc, T]
    const float * g_out;   // [n_embd, T]
    float       * gx;      // [n_embd, hc, T] (written)
    float       * gw;      // gated: [n_embd, hc, T], ungated: [hc, T] (written)

    int64_t n_embd;
    int64_t hc;
    int64_t T;
    int64_t w_ne[4];       // explicit shape of w for strict validation
    int64_t x_ne3;         // must be 1
    int64_t out_ne[4];     // must be [n_embd, T, 1, 1]
    float   scale;
    int32_t gated;         // op_params[1]: 0 = ungated, nonzero = gated
};

struct amp_hc_post_args {
    const float * x;        // [n_embd, T]
    const float * residual; // nullable iff comb == nullptr; if non-null: [n_embd, hc, T]
    const float * post;     // [hc, T]
    const float * comb;     // nullable; if non-null: [hc, hc, T] (index (t*hc + isrc)*hc + idst)
    const float * g_out;    // [n_embd, hc, T]
    float       * gx;       // [n_embd, T] (written)
    float       * gres;     // [n_embd, hc, T] (written)
    float       * gpost;    // [hc, T] (written)
    float       * gcomb;    // nullable iff comb == nullptr; if non-null: [hc, hc, T] (written)

    int64_t n_embd;
    int64_t hc;
    int64_t T;
    int64_t x_ne[4];        // must be [n_embd, T, 1, 1]
    int64_t res_ne[4];      // must be [n_embd, hc, T, 1]
    int64_t post_ne[4];     // must be [hc, T, 1, 1]
    int64_t comb_ne[4];     // if comb != nullptr: must be [hc, hc, T, 1]
    int64_t out_ne[4];      // must be [n_embd, hc, T, 1]
    int32_t op_param0;      // must be 0 (future fused/gated variants fall back to CPU)
};

struct amp_hc_comb_args {
    const float * mixes;    // [hc_mix_dim, T] (only hc==4, hc_mix_dim==24 supported)
    const float * scale;    // [scale_len] (scale_len >= 3; uses scale[2])
    const float * base;     // [base_len]  (base_len >= 24; uses base[8..23])
    const float * g_out;    // [4, 4, T]
    float       * gmix;     // [24, T] (written; [0..7] zeroed per token)
    float       * gscale;   // nullable; if non-null: [scale_len] (zeroed + accumulated)
    float       * gbase;    // nullable; if non-null: [base_len]  (zeroed + accumulated)

    int64_t hc;             // must be 4
    int64_t mix_dim;        // must be 24
    int64_t T;
    int64_t mix_ne2;        // must be 1
    int64_t mix_ne3;        // must be 1
    int64_t scale_len;      // must be >= 3
    int64_t base_len;       // must be >= 24
    int64_t out_ne[4];      // must be [4, 4, T, 1]
    float   eps;            // must be finite and >= 0
    int32_t n_iter;         // must be in [1, 160]
};

struct amp_hc_down_args {
    const float * x;           // [n_embd, hc, T]
    const float * w_norm;      // [n_embd, hc]
    const float * w_down;      // [hc * n_embd, R] (FP32)
    const float * w_inject;    // nullable iff hc_inj == 0; else [hc * n_embd, hc_inj] (FP32)
    const float * g_out;       // [(R + hc_inj + hc) * T]
    float       * gx;          // [n_embd, hc, T] (written)
    float       * gwn;         // [n_embd, hc] (zeroed + accumulated)
    float       * gwd;         // nullable; if non-null: [hc * n_embd, R] (zeroed + accumulated)
    float       * gwi;         // nullable; if non-null (requires w_inject != nullptr): [hc * n_embd, hc_inj] (zeroed + accumulated)
    float       * x_norm_hook; // nullable; if non-null: [hc * n_embd, T] (written)
    float       * gz_d_hook;   // nullable; if non-null: [R, T] (written)
    float       * gz_i_hook;   // nullable; if non-null (requires w_inject != nullptr): [hc_inj, T] (written)

    int64_t n_embd;
    int64_t hc;                // supported: [1, 16]
    int64_t T;
    int64_t R;                 // > 0, SMEM-bounded
    int32_t hc_inj;            // supported: [0, 16], nonzero iff w_inject != nullptr
    int64_t g_out_nel;         // must be (R + hc_inj + hc) * T
    int64_t x_ne3;             // must be 1
    int64_t w_down_ne0;        // must be hc * n_embd
    int64_t w_inj_ne0;         // if w_inject != nullptr: must be hc * n_embd
    int64_t w_inj_ne1;         // if w_inject != nullptr: must be hc_inj
    float   eps;               // must be finite and >= 0
    float   lo_scale;          // must be finite
    float   inj_scale;         // must be finite
};

struct amp_hc_up_args {
    const float * x;         // [n_embd, hc, T]
    const float * w_norm;    // [n_embd, hc]
    const float * dn;        // [(R + hc_inj + hc) * T]
    const float * w_up;      // [R, hc * n_embd] (FP32)
    const float * g_out;     // [n_embd, T]
    float       * gx;        // [n_embd, hc, T] (written)
    float       * gwn;       // [n_embd, hc] (zeroed + accumulated)
    float       * gdn;       // [(R + hc_inj + hc) * T] (written; inject slice zeroed)
    float       * gwup;      // nullable; if non-null: [R, hc * n_embd] (zeroed + accumulated)
    float       * g_up_hook; // nullable; if non-null: [hc * n_embd, T] (written)

    int64_t n_embd;
    int64_t hc;              // supported: [1, 16]
    int64_t T;
    int64_t R;               // > 0, SMEM-bounded
    int32_t hc_inj;          // supported: [0, 16]
    int64_t dn_nel;          // must be (R + hc_inj + hc) * T
    int64_t x_ne3;           // must be 1
    int64_t w_up_ne1;        // must be hc * n_embd
    int64_t out_ne[4];       // must be [n_embd, T, 1, 1]
    float   out_scale;       // must be finite
};

amp_tape_hc_status amp_hc_pre_bwd_cuda (const amp_hc_pre_args  & a, cudaStream_t stream);
amp_tape_hc_status amp_hc_post_bwd_cuda(const amp_hc_post_args & a, cudaStream_t stream);
amp_tape_hc_status amp_hc_comb_bwd_cuda(const amp_hc_comb_args & a, cudaStream_t stream);
amp_tape_hc_status amp_hc_down_bwd_cuda(const amp_hc_down_args & a, cudaStream_t stream);
amp_tape_hc_status amp_hc_up_bwd_cuda  (const amp_hc_up_args   & a, cudaStream_t stream);
