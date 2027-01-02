#pragma once

#include "hc-prefill-impl.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace hcpf {

// 15-bit activations of T rows, 128 values per superblock, K-major. One allocation, two planes:
//   q [n_sb][T][2][128] int8: high slice, then low slice (value = (128*hi + lo) * d)
//   d [n_sb][T][4]      float: one scale per 32 values
static constexpr int Q15_QB = 256;  // slice bytes per superblock
static constexpr int Q15_SB = Q15_QB + 4 * (int) sizeof(float);

static inline size_t q15_bytes(int64_t T, int64_t n_sb) {
    return (size_t) T * (size_t) n_sb * (size_t) Q15_SB;
}

static inline float * q15_scales(char * base, int64_t T, int64_t n_sb) {
    return (float *) (base + (size_t) T * (size_t) n_sb * (size_t) Q15_QB);
}

// Stage 1 with 15-bit output. hx == nullptr: no folded DSV4_HC_POST, residual is the norm input.
void launch_post_norm_q15(
        const float * hx, const float * residual, const float * post, float * h_out, const float * gamma,
        char * xn, float * row_scale, int n_embd, int T,
        int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t sh1, int64_t sh2, int64_t sg1,
        float eps, cudaStream_t stream);

// Stage 2. x15 / lo15: 15-bit planes in / out, else Q8SuperBlock; at least one of them must be set (8 in, 8 out is
// k_hc_pf_down_imma). down_sc != nullptr: also write the 4 inject rows R..R+3.
void launch_down_q15(
        const char * w, char * xn, bool x15, char * lo, bool lo15, float * down_sc,
        int T, int R, int ksteps, size_t row_bytes, int64_t stride_sc, float lo_scale, cudaStream_t stream);

// Stage 3 for Q8_0 up weights with 15-bit input.
void launch_up_q15(
        const char * w, char * lo, const float * x_in, const float * row_scale,
        const float * gamma, float * mixed, int n_embd, int T, int ksteps, size_t row_bytes,
        int64_t sx1, int64_t sx2, int64_t sg1, int64_t sd1, float pre_scale, cudaStream_t stream);

} // namespace hcpf

#endif
