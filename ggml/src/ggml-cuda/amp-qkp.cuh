#pragma once
// Prompt side of Q, K and V on Ampere: RMS norm over each head, rotation and F16 cache write in one launch. A warp takes up to eight heads of a token, computes the
// angles of that token once and holds a head in its lanes, so the launch is bound by the memory it reads and writes. The matcher is qknr-q4p.cu;
// GGML_CUDA_AMP_QKP=0 (or LLAMA_DEFAULTS=legacy): its own kernel, one block of 256 threads per head.
#include "common.cuh"

struct ggml_cuda_amp_qkp_rows { // the heads of n tokens
    const float *   x;           // nullptr: no such part
    int64_t         sx1, sx2;    // values from head to head and from token to token
    const float *   gamma;       // [D], or nullptr: no norm and no rotation
    float           eps;
    float *         dst;         // or nullptr
    int64_t         sd1, sd2;
    char *          cache;       // F16 rows, or nullptr
    size_t          cache_nb;
    const void *    idx;         // cache row of a token
    int64_t         idx_step;
    bool            idx_i64;
    int             D, H, n;
    // rotation
    const int32_t * pos;
    const float *   freq_factors;
    int             mode;        // 0 pairs (2i, 2i + 1), 1 pairs (i, i + D/2), 2 / 3 the same with positions by section
    int             sec[4];
    float           freq_scale, ext_factor, attn_factor, corr0, corr1, theta_scale;
};

// q, and k with v behind it; false: a shape without a kernel, nothing launched
bool ggml_cuda_amp_qkp(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_qkp_rows (&part)[3]);

#ifdef __CUDACC__
// cos and sin of a pair of a token, as rope_neox / rope_norm / rope_multi
static __device__ __forceinline__ void amp_qkp_angle(const ggml_cuda_amp_qkp_rows & a, const int tok, const int pair, float & c, float & s) {
    int at = tok;
    if (a.mode >= 2) { // as rope_multi
        const int sector = pair % (a.sec[0] + a.sec[1] + a.sec[2] + a.sec[3]);
        int axis = 3;
        if (a.mode == 3) {
            if (sector % 3 == 1 && sector < 3*a.sec[1]) {
                axis = 1;
            } else if (sector % 3 == 2 && sector < 3*a.sec[2]) {
                axis = 2;
            } else if (sector % 3 == 0 && sector < 3*a.sec[0]) {
                axis = 0;
            }
        } else if (sector < a.sec[0]) {
            axis = 0;
        } else if (sector < a.sec[0] + a.sec[1]) {
            axis = 1;
        } else if (sector < a.sec[0] + a.sec[1] + a.sec[2]) {
            axis = 2;
        }
        at += axis*a.n;
    }
    const float base   = a.pos[at]*powf(a.theta_scale, (float) pair);
    const float extrap = a.freq_factors ? base/a.freq_factors[pair] : base;
    const float interp = a.freq_scale*extrap;
    float theta = interp, mscale = a.attn_factor;
    if (a.ext_factor != 0.0f) {
        const float y   = (pair - a.corr0)/max(0.001f, a.corr1 - a.corr0);
        const float mix = (1.0f - min(1.0f, max(0.0f, y)))*a.ext_factor;
        theta   = interp*(1 - mix) + extrap*mix;
        mscale *= 1.0f + 0.1f*logf(1.0f/a.freq_scale);
    }
    c = cosf(theta)*mscale;
    s = sinf(theta)*mscale;
}
#endif
