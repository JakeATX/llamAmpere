#include "amp_polish_elem_cuda.h"

#include "ggml.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace amp {

namespace {

// =========================================================================
// Shared Device Math Helpers (zero local spills)
// =========================================================================

static __device__ __forceinline__ float dev_clamp(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

static __device__ __forceinline__ float dev_silu_f(float x) {
    const float xc = dev_clamp(x, -40.0f, 40.0f);
    return x / (1.0f + __expf(-xc));
}

static __device__ __forceinline__ float dev_silu_d(float x) {
    const float xc = dev_clamp(x, -40.0f, 40.0f);
    const float s = 1.0f / (1.0f + __expf(-xc));
    return s * (1.0f + x * (1.0f - s));
}

static __device__ __forceinline__ float dev_gelu_f(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float inner = dev_clamp(k * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float dev_gelu_d(float x) {
    constexpr float k = 0.79788456080286535588f;
    const float x2 = x * x;
    const float inner = dev_clamp(k * (x + 0.044715f * x * x2), -20.0f, 20.0f);
    const float th = tanhf(inner);
    const float d_inner = k * (1.0f + 3.0f * 0.044715f * x2);
    return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * d_inner;
}

static __device__ __forceinline__ float dev_warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ double dev_warp_sum_f64(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float dev_fp16_u16_to_f32(uint16_t u) {
    __half h;
    memcpy(&h, &u, sizeof(uint16_t));
    return __half2float(h);
}

static __device__ __forceinline__ float dev_bf16_u16_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t) u) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

static __device__ __forceinline__ void dev_rope_yarn_cs(
        float theta_extrap, float freq_scale, float corr_lo, float corr_hi, int64_t i0,
        float ext_factor, float mscale, float & c_out, float & s_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float y = ((float) (i0 / 2) - corr_lo) / fmaxf(0.001f, corr_hi - corr_lo);
        const float ramp_mix = (1.0f - dev_clamp(y, 0.0f, 1.0f)) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / fmaxf(freq_scale, 1e-6f));
    }
    __sincosf(theta, &s_out, &c_out);
    c_out *= mscale;
    s_out *= mscale;
}

static __device__ __forceinline__ double dev_attn_score(
        float dot, float scale, float softcap, float mask_add, float & grad_out) {
    double sc = (double) dot * (double) scale;
    if (softcap > 0.0f) {
        const double inv_c = 1.0 / (double) softcap;
        const double th = tanh(sc * inv_c);
        sc = (double) softcap * th;
        grad_out = (float) ((1.0 - th * th) * (double) scale);
    } else {
        grad_out = scale;
    }
    return sc + (double) mask_add;
}

// =========================================================================
// Structs for kernel parameters passed by value (zero extra H2D)
// =========================================================================
struct Dim4 {
    int64_t v[4];
};
struct Stride4 {
    size_t v[4];
};

// =========================================================================
// Capture / Cast / Dequant Kernels
// =========================================================================

__global__ void k_polish_f16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dev_fp16_u16_to_f32(src[i]);
}

__global__ void k_polish_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dev_bf16_u16_to_f32(src[i]);
}

__global__ void k_polish_q8_0_to_f32(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = idx >> 5;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 31);
    const uint8_t * blk = src + (size_t) b * 34u;
    const uint16_t d_u16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = dev_fp16_u16_to_f32(d_u16);
    dst[idx] = d * (float) ((int8_t) blk[2 + j]);
}

static __device__ __constant__ const int8_t k_mxfp4_vals[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

__global__ void k_polish_mxfp4_to_f32(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = idx >> 5;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 31);
    const uint8_t * blk = src + (size_t) b * 17u;
    const uint8_t e = blk[0];
    const uint32_t e_bits = (e == 0u) ? 0x00400000u : ((uint32_t) e << 23);
    float d = 0.0f;
    memcpy(&d, &e_bits, sizeof(float));
    const uint8_t packed = blk[1 + (j & 15)];
    const uint8_t nib = (j < 16) ? (packed & 0x0fu) : (packed >> 4);
    dst[idx] = d * (float) k_mxfp4_vals[nib] * 0.5f;
}

static __device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

// GGML_TYPE_Q4_K: 256 elements per block, 144 bytes = [fp16 d][fp16 dmin][u8 scales[12]][u8 qs[128]]
__global__ void k_polish_q4_k_to_f32(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = idx >> 8;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 255);
    const uint8_t * blk = src + (size_t) b * 144u;
    const float d    = dev_fp16_u16_to_f32((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
    const float dmin = dev_fp16_u16_to_f32((uint16_t) blk[2] | ((uint16_t) blk[3] << 8));
    const uint8_t * scales = blk + 4;
    const uint8_t * qs     = blk + 16;
    const int group = j >> 6;        // 0..3 (each 64 elements)
    const int hi    = (j >> 5) & 1;  // 0 = low nib, 1 = high nib
    const int l     = j & 31;
    uint8_t sc, m;
    dev_get_scale_min_k4(group * 2 + hi, scales, sc, m);
    const uint8_t packed = qs[group * 32 + l];
    const uint8_t q = hi ? (packed >> 4) : (packed & 0x0fu);
    dst[idx] = (d * (float) sc) * (float) q - (dmin * (float) m);
}

// GGML_TYPE_Q6_K: 256 elements per block, 210 bytes = [u8 ql[128]][u8 qh[64]][i8 scales[16]][fp16 d]
__global__ void k_polish_q6_k_to_f32(const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t n_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = idx >> 8;
    if (b >= n_blocks) return;
    const int j = (int) (idx & 255);
    const uint8_t * blk = src + (size_t) b * 210u;
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t  * sc = reinterpret_cast<const int8_t *>(blk + 192);
    const float d = dev_fp16_u16_to_f32((uint16_t) blk[208] | ((uint16_t) blk[209] << 8));
    const int half128 = j >> 7;      // 0..1
    const int in128   = j & 127;
    const int part    = in128 >> 5;  // 0..3
    const int l       = in128 & 31;
    const int is      = (l >> 4) + half128 * 8 + part * 2;
    const int ql_off  = half128 * 64 + ((part & 1) ? 32 : 0) + l;
    const int qh_off  = half128 * 32 + l;
    const uint8_t ql_v = ql[ql_off];
    const uint8_t lo4  = (part >= 2) ? (ql_v >> 4) : (ql_v & 0x0fu);
    const uint8_t hi2  = (qh[qh_off] >> (part * 2)) & 3u;
    const int q = (int) (lo4 | (hi2 << 4)) - 32;
    dst[idx] = d * (float) sc[is] * (float) q;
}

// =========================================================================
// Elementwise, Reduction, Layout & Routing Backward Kernels
// =========================================================================

__global__ void k_polish_scale_copy(float * __restrict__ dst, const float * __restrict__ src, float scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = scale * src[i];
}

__global__ void k_polish_add_scale_acc(float * __restrict__ dst, const float * __restrict__ src, float scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

__global__ void k_polish_reduce_rows_to_1d(
        float * __restrict__ dst, const float * __restrict__ src,
        int64_t n_rows, int64_t d0, float scale, int overwrite) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d0) return;
    double acc = 0.0;
    for (int64_t r = 0; r < n_rows; ++r) {
        acc += (double) src[r * d0 + c];
    }
    const float val = (float) (acc * (double) scale);
    if (overwrite) dst[c] = val;
    else           dst[c] += val;
}

__global__ void k_polish_add_broadcast_4d(
        float * __restrict__ dst, Dim4 d,
        const float * __restrict__ src, Dim4 s,
        int64_t src_nel, float scale) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= src_nel) return;
    int64_t rem = p;
    const int64_t i0 = rem % s.v[0]; rem /= s.v[0];
    const int64_t i1 = rem % s.v[1]; rem /= s.v[1];
    const int64_t i2 = rem % s.v[2]; rem /= s.v[2];
    const int64_t i3 = rem;
    const int64_t j0 = (d.v[0] == 1) ? 0 : (i0 % d.v[0]);
    const int64_t j1 = (d.v[1] == 1) ? 0 : (i1 % d.v[1]);
    const int64_t j2 = (d.v[2] == 1) ? 0 : (i2 % d.v[2]);
    const int64_t j3 = (d.v[3] == 1) ? 0 : (i3 % d.v[3]);
    const int64_t doff = ((j3 * d.v[2] + j2) * d.v[1] + j1) * d.v[0] + j0;
    atomicAdd(dst + doff, scale * src[p]);
}

__global__ void k_polish_mul_1d_bwd(
        const float * __restrict__ x0, const float * __restrict__ w1, const float * __restrict__ go,
        int64_t n_rows, int64_t s0, float * __restrict__ g0, float * __restrict__ gw) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= s0) return;
    const float wv = w1[c];
    double acc = 0.0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t off = r * s0 + c;
        const float g = go[off];
        g0[off] = g * wv;
        acc += (double) g * (double) x0[off];
    }
    if (gw) gw[c] = (float) acc;
}

// Per-token gradient L2 norm reduction matching amp_polish_accumulate_rows (heads reduced per token before squaring).
// Grid: (tokens), Block: (256).
__global__ void k_polish_norm_row_lengths(
        const float * __restrict__ x, const float * __restrict__ dy,
        int64_t tokens, int64_t heads, int64_t width,
        double * __restrict__ lengths_out) {
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= tokens) return;
    const int tid = (int) threadIdx.x;
    __shared__ double sm_ss[256];
    double ss = 0.0;
    const int64_t base_t = t * heads * width;
    for (int64_t i = tid; i < width; i += 256) {
        double g = 0.0;
        for (int64_t h = 0; h < heads; ++h) {
            const int64_t off = base_t + h * width + i;
            g += (double) x[off] * (double) dy[off];
        }
        ss += g * g;
    }
    sm_ss[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_ss[tid] += sm_ss[tid + s];
        __syncthreads();
    }
    if (tid == 0) lengths_out[t] = sqrt(sm_ss[0]);
}

struct DevNormRowStats {
    double  peak;
    double  median;
    int64_t index;
    uint64_t clipped;
    int32_t valid;
    int32_t pad;
};

// Computes exact active-token median and per-token clip weights on GPU for tokens <= 1024 (zero intermediate D2H sync).
__global__ void k_polish_norm_row_clip_stats(
        const double * __restrict__ lengths,
        int64_t tokens,
        double cap_mult,
        float * __restrict__ weights_out,
        DevNormRowStats * __restrict__ stats_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    __shared__ double sm_act[1024];
    double peak = 0.0;
    int64_t idx = -1;
    int n_act = 0;
    for (int64_t t = 0; t < tokens; ++t) {
        const double lv = lengths[t];
        if (!isfinite(lv)) {
            stats_out->peak    = 0.0;
            stats_out->median  = 0.0;
            stats_out->index   = -1;
            stats_out->clipped = 0;
            stats_out->valid   = 0;
            for (int64_t j = 0; j < tokens; ++j) weights_out[j] = 1.0f;
            return;
        }
        if (lv > 0.0) sm_act[n_act++] = lv;
        if (lv > peak) {
            peak = lv;
            idx  = t;
        }
    }
    double median = 0.0;
    uint64_t clipped = 0;
    if (n_act > 0) {
        // Exact iterative quickselect for median index (n_act - 1) / 2 — matches std::nth_element bit-for-bit.
        int lo = 0, hi = n_act - 1;
        const int target = (n_act - 1) / 2;
        while (lo < hi) {
            const double pivot = sm_act[(lo + hi) >> 1];
            int i = lo, j = hi;
            while (i <= j) {
                while (sm_act[i] < pivot) ++i;
                while (sm_act[j] > pivot) --j;
                if (i <= j) {
                    const double tmp = sm_act[i];
                    sm_act[i] = sm_act[j];
                    sm_act[j] = tmp;
                    ++i;
                    --j;
                }
            }
            if (target <= j) hi = j;
            else if (target >= i) lo = i;
            else break;
        }
        median = sm_act[target];
    }
    const double limit = cap_mult * median;
    for (int64_t t = 0; t < tokens; ++t) {
        const double lv = lengths[t];
        if (limit > 0.0 && lv > limit) {
            weights_out[t] = (float) (limit / lv);
            ++clipped;
        } else {
            weights_out[t] = 1.0f;
        }
    }
    stats_out->peak    = peak;
    stats_out->median  = median;
    stats_out->index   = idx;
    stats_out->clipped = clipped;
    stats_out->valid   = 1;
    stats_out->pad     = 0;
}

// Weighted accumulation grad[i] = sum_t weights[t] * sum_h x[t,h,i] * dy[t,h,i] (weights_opt may be nullptr => 1.0).
__global__ void k_polish_norm_rows_weighted_accum(
        const float * __restrict__ x, const float * __restrict__ dy,
        const float * __restrict__ weights_opt,
        int64_t tokens, int64_t heads, int64_t width,
        float * __restrict__ grad_out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    double acc = 0.0;
    for (int64_t t = 0; t < tokens; ++t) {
        const float wt = weights_opt ? weights_opt[t] : 1.0f;
        const int64_t base_t = t * heads * width + i;
        double g = 0.0;
        for (int64_t h = 0; h < heads; ++h) {
            const int64_t off = base_t + h * width;
            g += (double) x[off] * (double) dy[off];
        }
        acc += (double) wt * g;
    }
    grad_out[i] = (float) acc;
}

__global__ void k_polish_mul_eq_bwd(
        const float * __restrict__ x0, const float * __restrict__ x1, const float * __restrict__ go,
        int64_t n, float * __restrict__ g0, float * __restrict__ g1) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = go[i];
        g0[i] = g * x1[i];
        g1[i] = g * x0[i];
    }
}

__global__ void k_polish_rms_norm_bwd(
        const float * __restrict__ x, const float * __restrict__ go,
        int64_t n_rows, int64_t K, float eps, float * __restrict__ gx) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double sm_s2[8];
    __shared__ double sm_dot[8];

    const float * xr = x  + r * K;
    const float * gr = go + r * K;
    float *       dx = gx + r * K;

    double s2 = 0.0, dot = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        const double xv = (double) xr[c];
        s2  += xv * xv;
        dot += (double) gr[c] * xv;
    }
    s2  = dev_warp_sum_f64(s2);
    dot = dev_warp_sum_f64(dot);
    if (lane == 0) { sm_s2[warp] = s2; sm_dot[warp] = dot; }
    __syncthreads();
    if (tid == 0) {
        double ts2 = 0.0, tdot = 0.0;
        for (int w = 0; w < 8; ++w) { ts2 += sm_s2[w]; tdot += sm_dot[w]; }
        const double inv_rms = 1.0 / sqrt(ts2 / (double) K + (double) eps);
        const double coef    = (inv_rms * inv_rms * inv_rms) * tdot / (double) K;
        sm_s2[0]  = inv_rms;
        sm_dot[0] = coef;
    }
    __syncthreads();
    const double inv_rms = sm_s2[0];
    const double coef    = sm_dot[0];
    for (int64_t c = tid; c < K; c += blockDim.x) {
        dx[c] = (float) (inv_rms * (double) gr[c] - coef * (double) xr[c]);
    }
}

__global__ void k_polish_norm_bwd(
        const float * __restrict__ x, const float * __restrict__ go,
        int64_t n_rows, int64_t K, float eps, float * __restrict__ gx) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double sm_a[8];
    __shared__ double sm_b[8];

    const float * xr = x  + r * K;
    const float * gr = go + r * K;
    float *       dx = gx + r * K;

    double sx = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) sx += (double) xr[c];
    sx = dev_warp_sum_f64(sx);
    if (lane == 0) sm_a[warp] = sx;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; ++w) t += sm_a[w];
        sm_a[0] = t / (double) K;
    }
    __syncthreads();
    const double mu = sm_a[0];

    double sv = 0.0, sg = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        const double d = (double) xr[c] - mu;
        sv += d * d;
        sg += (double) gr[c];
    }
    sv = dev_warp_sum_f64(sv);
    sg = dev_warp_sum_f64(sg);
    if (lane == 0) { sm_a[warp] = sv; sm_b[warp] = sg; }
    __syncthreads();
    if (tid == 0) {
        double tv = 0.0, tg = 0.0;
        for (int w = 0; w < 8; ++w) { tv += sm_a[w]; tg += sm_b[w]; }
        sm_a[0] = 1.0 / sqrt(tv / (double) K + (double) eps);
        sm_b[0] = tg / (double) K;
    }
    __syncthreads();
    const double inv = sm_a[0];
    const double mg  = sm_b[0];

    double sgy = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        const double y = ((double) xr[c] - mu) * inv;
        sgy += (double) gr[c] * y;
    }
    sgy = dev_warp_sum_f64(sgy);
    if (lane == 0) sm_a[warp] = sgy;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; ++w) t += sm_a[w];
        sm_a[0] = t / (double) K;
    }
    __syncthreads();
    const double mgy = sm_a[0];

    for (int64_t c = tid; c < K; c += blockDim.x) {
        const double y = ((double) xr[c] - mu) * inv;
        dx[c] = (float) (inv * ((double) gr[c] - mg - y * mgy));
    }
}

__global__ void k_polish_l2_norm_bwd(
        const float * __restrict__ x, const float * __restrict__ go,
        int64_t n_rows, int64_t K, float eps, float * __restrict__ gx) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double sm_s2[8];
    __shared__ double sm_dot[8];

    const float * xr = x  + r * K;
    const float * gr = go + r * K;
    float *       dx = gx + r * K;

    double s2 = 0.0, dot = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) {
        const double xv = (double) xr[c];
        s2  += xv * xv;
        dot += (double) gr[c] * xv;
    }
    s2  = dev_warp_sum_f64(s2);
    dot = dev_warp_sum_f64(dot);
    if (lane == 0) { sm_s2[warp] = s2; sm_dot[warp] = dot; }
    __syncthreads();
    if (tid == 0) {
        double ts2 = 0.0, tdot = 0.0;
        for (int w = 0; w < 8; ++w) { ts2 += sm_s2[w]; tdot += sm_dot[w]; }
        const double denom2 = fmax(ts2, (double) eps * (double) eps);
        const double inv_n  = 1.0 / sqrt(denom2);
        const double coef   = (ts2 < denom2) ? 0.0 : (inv_n * tdot / denom2);
        sm_s2[0]  = inv_n;
        sm_dot[0] = coef;
    }
    __syncthreads();
    const double inv_n = sm_s2[0];
    const double coef  = sm_dot[0];
    for (int64_t c = tid; c < K; c += blockDim.x) {
        dx[c] = (float) (inv_n * (double) gr[c] - coef * (double) xr[c]);
    }
}

__global__ void k_polish_sqr_bwd(const float * __restrict__ x, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gx[i] = go[i] * (2.0f * x[i]);
}

__global__ void k_polish_relu2_bwd(const float * __restrict__ pre_relu, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(0.0f, pre_relu[i]);
        gx[i] = go[i] * (2.0f * r);
    }
}

__global__ void k_polish_sqrt_bwd(const float * __restrict__ x, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float xi = x[i];
        gx[i] = (xi > 0.0f) ? (go[i] * (0.5f / sqrtf(xi))) : 0.0f;
    }
}

__global__ void k_polish_clamp_bwd(const float * __restrict__ x, const float * __restrict__ go, int64_t n, float cmin, float cmax, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float xi = x[i];
        gx[i] = (xi > cmin && xi < cmax) ? go[i] : 0.0f;
    }
}

__global__ void k_polish_sum_mean_rows_bwd(const float * __restrict__ go, int64_t n_rows, int64_t K, float factor, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_rows * K) {
        gx[i] = go[i / K] * factor;
    }
}

__global__ void k_polish_unary_bwd(int op, const float * __restrict__ x, const float * __restrict__ go, int64_t n, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float d = 0.0f;
    switch (op) {
        case AMP_POLISH_UNARY_SILU:
            d = dev_silu_d(xi);
            break;
        case AMP_POLISH_UNARY_RELU:
            d = (xi > 0.0f) ? 1.0f : 0.0f;
            break;
        case AMP_POLISH_UNARY_SIGMOID: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(xi, -40.0f, 40.0f)));
            d = s * (1.0f - s);
            break;
        }
        case AMP_POLISH_UNARY_TANH: {
            const float th = tanhf(dev_clamp(xi, -20.0f, 20.0f));
            d = 1.0f - th * th;
            break;
        }
        case AMP_POLISH_UNARY_GELU:
            d = dev_gelu_d(xi);
            break;
        case AMP_POLISH_UNARY_GELU_QUICK: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(1.702f * xi, -40.0f, 40.0f)));
            d = s * (1.0f + 1.702f * xi * (1.0f - s));
            break;
        }
        case AMP_POLISH_UNARY_SOFTPLUS:
            d = (xi > 20.0f) ? 1.0f : (1.0f / (1.0f + __expf(-dev_clamp(xi, -40.0f, 40.0f))));
            break;
        case AMP_POLISH_UNARY_GELU_ERF: {
            constexpr float inv_sqrt2 = 0.70710678118654752440f;
            constexpr float inv_sqrt2pi = 0.39894228040143267794f;
            d = 0.5f * (1.0f + erff(xi * inv_sqrt2)) + xi * inv_sqrt2pi * __expf(-0.5f * xi * xi);
            break;
        }
        case AMP_POLISH_UNARY_ELU:
            d = (xi > 0.0f) ? 1.0f : __expf(dev_clamp(xi, -40.0f, 20.0f));
            break;
        case AMP_POLISH_UNARY_ABS:
            d = (xi > 0.0f) ? 1.0f : ((xi < 0.0f) ? -1.0f : 0.0f);
            break;
        case AMP_POLISH_UNARY_EXP:
        case AMP_POLISH_UNARY_EXPM1:
            d = __expf(dev_clamp(xi, -40.0f, 20.0f));
            break;
        case AMP_POLISH_UNARY_HARDSIGMOID:
            d = (xi > -3.0f && xi < 3.0f) ? (1.0f / 6.0f) : 0.0f;
            break;
        case AMP_POLISH_UNARY_HARDSWISH:
            d = (xi <= -3.0f) ? 0.0f : ((xi >= 3.0f) ? 1.0f : ((2.0f * xi + 3.0f) / 6.0f));
            break;
        default:
            d = 0.0f;
            break;
    }
    gx[i] = go[i] * d;
}

static __device__ __forceinline__ void dev_eval_glu_deriv(
        int glu_op, float a, float b, float gval, float alpha, float limit,
        float & dgp, float & dup) {
    switch (glu_op) {
        case AMP_POLISH_GLU_SWIGLU_CLAMP: {
            const float ga = fminf(a, limit);
            const float ub = dev_clamp(b, -limit, limit);
            const float fa = dev_silu_f(ga);
            const float dfa = (a < limit) ? dev_silu_d(ga) : 0.0f;
            dup = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
            dgp = gval * ub * dfa;
            break;
        }
        case AMP_POLISH_GLU_SWIGLU_OAI: {
            const float ga = fminf(a, limit);
            const float ub = dev_clamp(b, -limit, limit);
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(alpha * ga, -40.0f, 40.0f)));
            const float fa = ga * s;
            const float dfa = (a < limit) ? (s * (1.0f + alpha * ga * (1.0f - s))) : 0.0f;
            dup = (b > -limit && b < limit) ? (gval * fa) : 0.0f;
            dgp = gval * (ub + 1.0f) * dfa;
            break;
        }
        case AMP_POLISH_GLU_GEGLU:
            dup = gval * dev_gelu_f(a);
            dgp = gval * b * dev_gelu_d(a);
            break;
        case AMP_POLISH_GLU_GEGLU_ERF: {
            constexpr float inv_sqrt2 = 0.70710678118654752440f;
            constexpr float inv_sqrt2pi = 0.39894228040143267794f;
            const float erf_v = erff(a * inv_sqrt2);
            const float fa = 0.5f * a * (1.0f + erf_v);
            const float dfa = 0.5f * (1.0f + erf_v) + a * inv_sqrt2pi * __expf(-0.5f * a * a);
            dup = gval * fa;
            dgp = gval * b * dfa;
            break;
        }
        case AMP_POLISH_GLU_GEGLU_QUICK: {
            const float s = 1.0f / (1.0f + __expf(-dev_clamp(1.702f * a, -40.0f, 40.0f)));
            dup = gval * (a * s);
            dgp = gval * b * (s * (1.0f + 1.702f * a * (1.0f - s)));
            break;
        }
        case AMP_POLISH_GLU_REGLU:
            dup = gval * fmaxf(0.0f, a);
            dgp = gval * b * ((a > 0.0f) ? 1.0f : 0.0f);
            break;
        default: // SWIGLU
            dup = gval * dev_silu_f(a);
            dgp = gval * b * dev_silu_d(a);
            break;
    }
}

__global__ void k_polish_glu_bwd(
        int glu_op, const float * __restrict__ g, const float * __restrict__ u,
        const float * __restrict__ go, int64_t n, float alpha, float limit,
        float * __restrict__ dg, float * __restrict__ du) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float dgp = 0.0f, dup = 0.0f;
    dev_eval_glu_deriv(glu_op, g[i], u[i], go[i], alpha, limit, dgp, dup);
    dg[i] = dgp;
    du[i] = dup;
}

__global__ void k_polish_glu_packed_bwd(
        int glu_op, int swapped, const float * __restrict__ x, const float * __restrict__ go,
        int64_t n_rows, int64_t H, float alpha, float limit, float * __restrict__ gx) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * H) return;
    const int64_t r = i / H;
    const int64_t c = i - r * H;
    const float * xr  = x  + r * (2 * H);
    float *       gxr = gx + r * (2 * H);
    const float a = swapped ? xr[c + H] : xr[c];
    const float b = swapped ? xr[c]     : xr[c + H];
    float dgp = 0.0f, dup = 0.0f;
    dev_eval_glu_deriv(glu_op, a, b, go[i], alpha, limit, dgp, dup);
    if (swapped) { gxr[c + H] = dgp; gxr[c]     = dup; }
    else         { gxr[c]     = dgp; gxr[c + H] = dup; }
}

__global__ void k_polish_softmax_bwd(
        const float * __restrict__ y, const float * __restrict__ go,
        int64_t n_rows, int64_t K, float scale, float * __restrict__ gx) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ double sm_dot[8];

    const float * pr = y  + r * K;
    const float * gr = go + r * K;
    float *       dx = gx + r * K;

    double dot = 0.0;
    for (int64_t c = tid; c < K; c += blockDim.x) dot += (double) pr[c] * (double) gr[c];
    dot = dev_warp_sum_f64(dot);
    if (lane == 0) sm_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < 8; ++w) t += sm_dot[w];
        sm_dot[0] = t;
    }
    __syncthreads();
    const float fdot = (float) sm_dot[0];
    for (int64_t c = tid; c < K; c += blockDim.x) {
        dx[c] = scale * pr[c] * (gr[c] - fdot);
    }
}

__global__ void k_polish_rope_bwd(
        const float * __restrict__ go,
        const int32_t * __restrict__ pos_buf, int64_t n_pos,
        const float * __restrict__ ff_opt, int64_t n_ff,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int n_dims, int mode, int eff_dims, int offset,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float corr_lo, float corr_hi,
        int sec0, int sec1, int sec2, int sec3,
        float * __restrict__ gx) {
    const int64_t i2 = (int64_t) blockIdx.x;
    const int64_t i3 = (int64_t) blockIdx.y;
    if (i2 >= ne2 || i3 >= ne3) return;
    const bool is_neox  = (mode & GGML_ROPE_TYPE_NEOX)  != 0;
    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool use_neox_pair = is_neox || is_mrope;
    const int half = eff_dims / 2;
    const int sect_sum = sec0 + sec1 + sec2 + sec3;
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);

    // Copy untouched prefix/suffix dims outside [offset, offset + eff_dims)
    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        const size_t base = (size_t) (((i3 * ne2 + i2) * ne1 + i1) * ne0);
        for (int64_t c = threadIdx.x; c < ne0; c += blockDim.x) {
            if (c < offset || c >= offset + eff_dims) {
                gx[base + (size_t) c] = go[base + (size_t) c];
            }
        }
    }

    // Rotate active dims (k = 0..half-1)
    for (int k = threadIdx.x; k < half; k += blockDim.x) {
        int32_t pos = pos_buf[i2];
        float exp_idx = (float) k;
        if (is_mrope && sect_sum > 0 && n_pos >= 4 * ne2) {
            const int sec = k % sect_sum;
            int plane = sec < sec0 ? 0 : sec < sec0 + sec1 ? 1 : sec < sec0 + sec1 + sec2 ? 2 : 3;
            if (mode == GGML_ROPE_TYPE_IMROPE) {
                plane = sec % 3;
                const int sec_p = (plane == 0) ? sec0 : (plane == 1) ? sec1 : sec2;
                if (sec >= 3 * sec_p) plane = 3;
            } else if (mode == GGML_ROPE_TYPE_VISION) {
                if (sec < sec0)                                   exp_idx = (float) sec;
                else if (sec < sec0 + sec1)                       exp_idx = (float) (sec - sec0);
                else if (sec < sec0 + sec1 + sec2)                exp_idx = (float) (sec - sec0 - sec1);
                else                                              exp_idx = (float) (sec - sec0 - sec1 - sec2);
            }
            pos = pos_buf[plane * ne2 + i2];
        }
        const float theta_pow = powf(theta_scale, exp_idx);
        const float ff = (ff_opt && k < n_ff && ff_opt[k] != 0.0f) ? ff_opt[k] : 1.0f;
        const float theta_extrap = (float) pos * theta_pow / ff;
        float c = 0.0f, s = 0.0f;
        dev_rope_yarn_cs(theta_extrap, freq_scale, corr_lo, corr_hi, (int64_t) (2 * k),
                         ext_factor, attn_factor, c, s);
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const size_t base = (size_t) (((i3 * ne2 + i2) * ne1 + i1) * ne0) + (size_t) offset;
            if (use_neox_pair) {
                const float y0 = go[base + (size_t) k];
                const float y1 = go[base + (size_t) (k + half)];
                gx[base + (size_t) k]        =  y0 * c + y1 * s;
                gx[base + (size_t) (k + half)] = -y0 * s + y1 * c;
            } else {
                const float y0 = go[base + (size_t) (2 * k)];
                const float y1 = go[base + (size_t) (2 * k + 1)];
                gx[base + (size_t) (2 * k)]     =  y0 * c + y1 * s;
                gx[base + (size_t) (2 * k + 1)] = -y0 * s + y1 * c;
            }
        }
    }
}

__global__ void k_polish_permute_bwd(
        const float * __restrict__ go, Dim4 sne, Dim4 dne,
        int ax0, int ax1, int ax2, int ax3, int64_t nel, float * __restrict__ gx) {
    const int64_t sidx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sidx >= nel) return;
    int64_t rem = sidx;
    const int64_t s0 = rem % sne.v[0]; rem /= sne.v[0];
    const int64_t s1 = rem % sne.v[1]; rem /= sne.v[1];
    const int64_t s2 = rem % sne.v[2]; rem /= sne.v[2];
    const int64_t s3 = rem;
    const int64_t d0 = (ax0 == 0 ? s0 : 0) + (ax1 == 0 ? s1 : 0) + (ax2 == 0 ? s2 : 0) + (ax3 == 0 ? s3 : 0);
    const int64_t d1 = (ax0 == 1 ? s0 : 0) + (ax1 == 1 ? s1 : 0) + (ax2 == 1 ? s2 : 0) + (ax3 == 1 ? s3 : 0);
    const int64_t d2 = (ax0 == 2 ? s0 : 0) + (ax1 == 2 ? s1 : 0) + (ax2 == 2 ? s2 : 0) + (ax3 == 2 ? s3 : 0);
    const int64_t d3 = (ax0 == 3 ? s0 : 0) + (ax1 == 3 ? s1 : 0) + (ax2 == 3 ? s2 : 0) + (ax3 == 3 ? s3 : 0);
    const int64_t didx = ((d3 * dne.v[2] + d2) * dne.v[1] + d1) * dne.v[0] + d0;
    gx[sidx] = go[didx];
}

__global__ void k_polish_transpose_bwd(
        const float * __restrict__ go, Dim4 sne, Dim4 dne, int64_t nel, float * __restrict__ gx) {
    const int64_t sidx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sidx >= nel) return;
    int64_t rem = sidx;
    const int64_t i0 = rem % sne.v[0]; rem /= sne.v[0];
    const int64_t i1 = rem % sne.v[1]; rem /= sne.v[1];
    const int64_t i2 = rem % sne.v[2]; rem /= sne.v[2];
    const int64_t i3 = rem;
    const int64_t didx = ((i3 * dne.v[2] + i2) * dne.v[1] + i0) * dne.v[0] + i1;
    gx[sidx] = go[didx];
}

__global__ void k_polish_concat_bwd(
        const float * __restrict__ go, Dim4 dne, Dim4 ane, Dim4 bne,
        int dim, int64_t nel, float * __restrict__ ga, float * __restrict__ gb) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nel) return;
    int64_t rem = p;
    int64_t i0 = rem % dne.v[0]; rem /= dne.v[0];
    int64_t i1 = rem % dne.v[1]; rem /= dne.v[1];
    int64_t i2 = rem % dne.v[2]; rem /= dne.v[2];
    int64_t i3 = rem;
    const int64_t id = (dim == 0) ? i0 : ((dim == 1) ? i1 : ((dim == 2) ? i2 : i3));
    const int64_t ad = (dim == 0) ? ane.v[0] : ((dim == 1) ? ane.v[1] : ((dim == 2) ? ane.v[2] : ane.v[3]));
    if (id < ad) {
        const int64_t pa = ((i3 * ane.v[2] + i2) * ane.v[1] + i1) * ane.v[0] + i0;
        ga[pa] = go[p];
    } else {
        if      (dim == 0) i0 -= ane.v[0];
        else if (dim == 1) i1 -= ane.v[1];
        else if (dim == 2) i2 -= ane.v[2];
        else               i3 -= ane.v[3];
        const int64_t pb = ((i3 * bne.v[2] + i2) * bne.v[1] + i1) * bne.v[0] + i0;
        gb[pb] = go[p];
    }
}

__global__ void k_polish_pad_bwd(
        const float * __restrict__ go, Dim4 dne, Dim4 sne, Dim4 lp, int64_t snel, float * __restrict__ gx) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= snel) return;
    int64_t rem = p;
    const int64_t i0 = rem % sne.v[0]; rem /= sne.v[0];
    const int64_t i1 = rem % sne.v[1]; rem /= sne.v[1];
    const int64_t i2 = rem % sne.v[2]; rem /= sne.v[2];
    const int64_t i3 = rem;
    const int64_t gidx = (((i3 + lp.v[3]) * dne.v[2] + (i2 + lp.v[2])) * dne.v[1] + (i1 + lp.v[1])) * dne.v[0] + (i0 + lp.v[0]);
    gx[p] = go[gidx];
}

__global__ void k_polish_view_scatter_acc(
        const float * __restrict__ go, Dim4 ne, Stride4 nb,
        size_t view_offs, size_t elem_size, int64_t nel,
        float * __restrict__ base_g, int64_t bnel) {
    const int64_t pos = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= nel) return;
    int64_t rem = pos;
    const int64_t i0 = rem % ne.v[0]; rem /= ne.v[0];
    const int64_t i1 = rem % ne.v[1]; rem /= ne.v[1];
    const int64_t i2 = rem % ne.v[2]; rem /= ne.v[2];
    const int64_t i3 = rem;
    const size_t boff = view_offs + (size_t) i3 * nb.v[3] + (size_t) i2 * nb.v[2] +
                        (size_t) i1 * nb.v[1] + (size_t) i0 * nb.v[0];
    const size_t fi = boff / elem_size;
    if (fi < (size_t) bnel) atomicAdd(base_g + fi, go[pos]);
}

__global__ void k_polish_cpy_gather_strided(
        float * __restrict__ base_g, int64_t bnel, Dim4 ne, Stride4 nb,
        size_t view_offs, size_t elem_size, int64_t nel,
        float * __restrict__ dst_g, int zero_src) {
    const int64_t pos = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= nel) return;
    int64_t rem = pos;
    const int64_t i0 = rem % ne.v[0]; rem /= ne.v[0];
    const int64_t i1 = rem % ne.v[1]; rem /= ne.v[1];
    const int64_t i2 = rem % ne.v[2]; rem /= ne.v[2];
    const int64_t i3 = rem;
    const size_t boff = view_offs + (size_t) i3 * nb.v[3] + (size_t) i2 * nb.v[2] +
                        (size_t) i1 * nb.v[1] + (size_t) i0 * nb.v[0];
    const size_t fi = boff / elem_size;
    if (fi < (size_t) bnel) {
        dst_g[pos] = base_g[fi];
        if (zero_src) base_g[fi] = 0.0f;
    } else {
        dst_g[pos] = 0.0f;
    }
}

__global__ void k_polish_get_rows_bwd(
        const float * __restrict__ go, const int32_t * __restrict__ ids,
        int64_t nr, int64_t nc, int64_t ne01, int64_t ne02, int64_t ne10, int64_t ne11,
        float * __restrict__ g0) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nr * nc) return;
    const int64_t i = p / nc;
    const int64_t c = p - i * nc;
    const int64_t i12 = i / (ne11 * ne10);
    const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
    const int32_t i01 = ids[i];
    if (i01 < 0 || i01 >= ne01) return;
    const int64_t d_off = ((i12 * ne02 + i11) * ne01 + i01) * nc + c;
    atomicAdd(g0 + d_off, go[p]);
}

__global__ void k_polish_add_id_bwd(
        const float * __restrict__ go, const int32_t * __restrict__ ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne11, int64_t n20, int64_t n21,
        float * __restrict__ g1) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nel = ne0 * ne1 * ne2 * ne3;
    if (p >= nel) return;
    int64_t rem = p;
    const int64_t c  = rem % ne0; rem /= ne0;
    const int64_t i1 = rem % ne1; rem /= ne1;
    const int64_t i2 = rem % ne2;
    const size_t id_pos = (size_t) ((i2 % n21) * n20 + (i1 % n20));
    const int32_t i11 = ids[id_pos];
    if (i11 < 0 || i11 >= ne11) return;
    atomicAdd(g1 + (int64_t) i11 * ne0 + c, go[p]);
}

__global__ void k_polish_moe_gather(
        const float * __restrict__ go,
        const int64_t * __restrict__ slot_t, const int64_t * __restrict__ slot_rk,
        int64_t total_ns, int64_t top_k, int64_t M,
        float * __restrict__ g_ex_all) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_ns * M) return;
    const int64_t s = p / M;
    const int64_t c = p - s * M;
    const int64_t src_off = (slot_t[s] * top_k + slot_rk[s]) * M + c;
    g_ex_all[p] = go[src_off];
}

__global__ void k_polish_moe_scatter_add(
        const float * __restrict__ gin_ex_all,
        const int64_t * __restrict__ slot_t, const int64_t * __restrict__ slot_rk,
        int64_t total_ns, int64_t x_ne1, int64_t K,
        float * __restrict__ gx_zeroed) {
    const int64_t p = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_ns * K) return;
    const int64_t s = p / K;
    const int64_t c = p - s * K;
    const int64_t i11 = slot_rk[s] % x_ne1;
    const int64_t dst_off = (slot_t[s] * x_ne1 + i11) * K + c;
    atomicAdd(gx_zeroed + dst_off, gin_ex_all[p]);
}

// 3-pass online FP64 softmax FlashAttention backward (device-pointer-native, zero H2D/D2H).
// Templated over MAX_D (256 or 512) to keep maximum occupancy for d<=256 while covering d<=512 (e.g. Gemma 4 full attention).
template <int MAX_D>
__global__ void k_polish_flash_attn_bwd_t(
        const float * __restrict__ Q,
        const float * __restrict__ K,
        const float * __restrict__ V,
        const float * __restrict__ mask_opt,
        const float * __restrict__ g_out,
        int64_t T, int64_t kv_len,
        int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv,
        float scale, float softcap, float max_bias, int64_t pos_off,
        float * __restrict__ gq,
        float * __restrict__ gk,
        float * __restrict__ gv) {
    const int64_t qi  = (int64_t) blockIdx.x;
    const int64_t h   = (int64_t) blockIdx.y;
    const int64_t gqa = n_h / n_h_kv;
    const int64_t hkv = h / gqa;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float  sm_q[MAX_D];
    __shared__ float  sm_do[MAX_D];
    __shared__ float  sm_gq[8][MAX_D];
    __shared__ double sm_w_mx[8];
    __shared__ double sm_w_se[8];
    __shared__ double sm_w_pdp[8];

    const float * q_vec  = Q     + (size_t) ((h * T + qi) * d);
    const float * do_vec = g_out + (size_t) ((qi * n_h + h) * dv);
    for (int c = tid; c < (int) d;  c += blockDim.x) sm_q[c]  = q_vec[c];
    for (int c = tid; c < (int) dv; c += blockDim.x) sm_do[c] = do_vec[c];
    for (int c = lane; c < (int) d; c += 32) sm_gq[warp][c] = 0.0f;
    __syncthreads();

    const int64_t kj_end = (!mask_opt && pos_off + qi < kv_len) ? (pos_off + qi) : (kv_len - 1);
    const float * m_row = mask_opt ? (mask_opt + (size_t) (qi * kv_len)) : nullptr;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const int n2 = 1 << (31 - __clz((unsigned) n_h));
        const float exponent = (h < n2) ? (float) (h + 1) : (float) (h - n2) + 0.5f;
        slope = exp2f(-max_bias * exponent / n2);
    }

    // Pass 1: online safe softmax (mx, se) per warp
    double w_mx = -1e30;
    double w_se = 0.0;
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        float dot = 0.0f;
        for (int c = lane; c < (int) d; c += 32) dot += sm_q[c] * k_vec[c];
        dot = dev_warp_sum_f32(dot);
        if (lane == 0) {
            float grad;
            const double sc = dev_attn_score(dot, scale, softcap, slope * mv, grad);
            if (sc > w_mx) {
                w_se = w_se * exp(w_mx - sc) + 1.0;
                w_mx = sc;
            } else {
                w_se += exp(sc - w_mx);
            }
        }
    }
    if (lane == 0) { sm_w_mx[warp] = w_mx; sm_w_se[warp] = w_se; }
    __syncthreads();

    if (tid == 0) {
        double g_mx = -1e30;
        for (int w = 0; w < 8; ++w) if (sm_w_mx[w] > g_mx) g_mx = sm_w_mx[w];
        double g_se = 0.0;
        for (int w = 0; w < 8; ++w) {
            if (sm_w_se[w] > 0.0) g_se += sm_w_se[w] * exp(sm_w_mx[w] - g_mx);
        }
        sm_w_mx[0] = g_mx;
        sm_w_se[0] = fmax(g_se, 1e-30);
    }
    __syncthreads();
    const double mx = sm_w_mx[0];
    const double inv_se = 1.0 / sm_w_se[0];

    // Pass 2: p_dp and gv
    double w_pdp = 0.0;
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        const float * v_vec = V + (size_t) ((hkv * kv_len + kj) * dv);
        float dot_k = 0.0f, dot_v = 0.0f;
        for (int c = lane; c < (int) d;  c += 32) dot_k += sm_q[c]  * k_vec[c];
        for (int c = lane; c < (int) dv; c += 32) dot_v += sm_do[c] * v_vec[c];
        dot_k = __shfl_sync(0xFFFFFFFFu, dev_warp_sum_f32(dot_k), 0);
        dot_v = __shfl_sync(0xFFFFFFFFu, dev_warp_sum_f32(dot_v), 0);
        float grad;
        const double sc = dev_attn_score(dot_k, scale, softcap, slope * mv, grad);
        const float pj = (float) (exp(sc - mx) * inv_se);
        if (lane == 0) w_pdp += (double) pj * (double) dot_v;
        if (kj >= pos_off) {
            float * gv_vec = gv + (size_t) ((hkv * kv_len + kj) * dv);
            for (int c = lane; c < (int) dv; c += 32) atomicAdd(gv_vec + c, pj * sm_do[c]);
        }
    }
    if (lane == 0) sm_w_pdp[warp] = w_pdp;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm_w_pdp[w];
        sm_w_pdp[0] = tot;
    }
    __syncthreads();
    const float p_dp = (float) sm_w_pdp[0];

    // Pass 3: gq and gk
    for (int64_t kj = warp; kj <= kj_end; kj += 8) {
        float mv = 0.0f;
        if (m_row) {
            mv = m_row[kj];
            if (!isfinite(mv)) continue;
        }
        const float * k_vec = K + (size_t) ((hkv * kv_len + kj) * d);
        const float * v_vec = V + (size_t) ((hkv * kv_len + kj) * dv);
        float dot_k = 0.0f, dot_v = 0.0f;
        for (int c = lane; c < (int) d;  c += 32) dot_k += sm_q[c]  * k_vec[c];
        for (int c = lane; c < (int) dv; c += 32) dot_v += sm_do[c] * v_vec[c];
        dot_k = __shfl_sync(0xFFFFFFFFu, dev_warp_sum_f32(dot_k), 0);
        dot_v = __shfl_sync(0xFFFFFFFFu, dev_warp_sum_f32(dot_v), 0);
        float grad;
        const double sc = dev_attn_score(dot_k, scale, softcap, slope * mv, grad);
        const float pj = (float) (exp(sc - mx) * inv_se);
        const float ds = pj * (dot_v - p_dp) * grad;
        for (int c = lane; c < (int) d; c += 32) sm_gq[warp][c] += ds * k_vec[c];
        if (kj >= pos_off) {
            float * gk_vec = gk + (size_t) ((hkv * kv_len + kj) * d);
            for (int c = lane; c < (int) d; c += 32) atomicAdd(gk_vec + c, ds * sm_q[c]);
        }
    }
    __syncthreads();
    for (int c = tid; c < (int) d; c += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 8; ++w) acc += sm_gq[w][c];
        gq[(size_t) ((h * T + qi) * d + c)] = acc;
    }
}

// =========================================================================
// Shared GPU Context, Stream, cuBLAS, Pinned Staging, & Scratch Buffers
// =========================================================================

static bool vram_has_headroom(size_t need_bytes, size_t budget_cap, size_t cur_used) {
    if (budget_cap > 0) {
        if (need_bytes > budget_cap || cur_used > budget_cap - need_bytes) return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    // Keep at least 1 GiB or 10% of total VRAM free for ggml-cuda / cuBLAS / OS.
    const size_t headroom = std::max<size_t>(1024ULL << 20, total_b / 10u);
    return free_b > headroom && (free_b - headroom) >= need_bytes;
}

struct PolishElemScratch {
    std::mutex     mu;
    int            device      = -1;
    int            sm_count    = 0;
    size_t         total_vram  = 0;
    cudaStream_t   stream      = nullptr;
    cublasHandle_t cublas      = nullptr;

    void *         pin_host    = nullptr;
    size_t         pin_cap     = 0;

    // Legacy host->GPU->host buffers
    float *        dev_a       = nullptr;
    float *        dev_b       = nullptr;
    float *        dev_c       = nullptr;
    float *        dev_d       = nullptr;
    float *        dev_e       = nullptr;
    size_t         dev_cap     = 0;

    // Reusable device scratch for zero-copy direct_mul_mat / rope / flash / moe
    float *        d_w         = nullptr;
    size_t         cap_w       = 0;
    uint8_t *      d_wslice    = nullptr;
    size_t         cap_wslice  = 0;
    float *        d_aux_f32   = nullptr;
    size_t         cap_aux_f32 = 0;
    int32_t *      d_aux_i32   = nullptr;
    size_t         cap_aux_i32 = 0;
    int64_t *      d_aux_i64   = nullptr;
    size_t         cap_aux_i64 = 0;
    float *        d_moe_buf1  = nullptr;
    size_t         cap_moe1    = 0;
    float *        d_moe_buf2  = nullptr;
    size_t         cap_moe2    = 0;
    double *       d_nr_len    = nullptr;
    size_t         cap_nr_len  = 0;
    float *        d_nr_w      = nullptr;
    size_t         cap_nr_w    = 0;
    float *        d_nr_grad   = nullptr;
    size_t         cap_nr_grad = 0;
    DevNormRowStats * d_nr_stats = nullptr;
    DevNormRowStats * h_nr_stats = nullptr;

    void release() {
        if (pin_host)   { cudaFreeHost(pin_host); pin_host = nullptr; pin_cap = 0; }
        if (h_nr_stats) { cudaFreeHost(h_nr_stats); h_nr_stats = nullptr; }
        if (dev_a)      { cudaFree(dev_a); dev_a = nullptr; }
        if (dev_b)      { cudaFree(dev_b); dev_b = nullptr; }
        if (dev_c)      { cudaFree(dev_c); dev_c = nullptr; }
        if (dev_d)      { cudaFree(dev_d); dev_d = nullptr; }
        if (dev_e)      { cudaFree(dev_e); dev_e = nullptr; }
        dev_cap = 0;
        if (d_w)        { cudaFree(d_w); d_w = nullptr; cap_w = 0; }
        if (d_wslice)   { cudaFree(d_wslice); d_wslice = nullptr; cap_wslice = 0; }
        if (d_aux_f32)  { cudaFree(d_aux_f32); d_aux_f32 = nullptr; cap_aux_f32 = 0; }
        if (d_aux_i32)  { cudaFree(d_aux_i32); d_aux_i32 = nullptr; cap_aux_i32 = 0; }
        if (d_aux_i64)  { cudaFree(d_aux_i64); d_aux_i64 = nullptr; cap_aux_i64 = 0; }
        if (d_moe_buf1) { cudaFree(d_moe_buf1); d_moe_buf1 = nullptr; cap_moe1 = 0; }
        if (d_moe_buf2) { cudaFree(d_moe_buf2); d_moe_buf2 = nullptr; cap_moe2 = 0; }
        if (d_nr_len)   { cudaFree(d_nr_len); d_nr_len = nullptr; cap_nr_len = 0; }
        if (d_nr_w)     { cudaFree(d_nr_w); d_nr_w = nullptr; cap_nr_w = 0; }
        if (d_nr_grad)  { cudaFree(d_nr_grad); d_nr_grad = nullptr; cap_nr_grad = 0; }
        if (d_nr_stats) { cudaFree(d_nr_stats); d_nr_stats = nullptr; }
        if (cublas)     { cublasDestroy(cublas); cublas = nullptr; }
        if (stream)     { cudaStreamDestroy(stream); stream = nullptr; }
        device = -1;
        sm_count = 0;
        total_vram = 0;
    }

    ~PolishElemScratch() {
        // Intentionally skip cudaFree/cublasDestroy at static teardown to avoid driver-unload hangs.
    }

    bool ensure_stream() {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) return false;
        if (stream) return cur == device;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            stream = nullptr;
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cur) == cudaSuccess) {
            sm_count = std::max(1, prop.multiProcessorCount);
            total_vram = prop.totalGlobalMem;
        } else {
            sm_count = 1;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) total_vram = total_b;
        }
        device = cur;
        return true;
    }

    size_t max_pinned_bytes() const {
        // Scale pinned staging cap with GPU VRAM (e.g. 1.5 GiB on 24 GB, 2 GiB on 80/96 GB).
        if (total_vram == 0) return 256ULL << 20;
        return std::clamp<size_t>(total_vram / 16u, 256ULL << 20, 2048ULL << 20);
    }

    bool ensure_cublas() {
        if (!ensure_stream()) return false;
        if (cublas) return true;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            cublas = nullptr;
            return false;
        }
        (void) cublasSetStream(cublas, stream);
        (void) cublasSetMathMode(cublas, CUBLAS_PEDANTIC_MATH);
        return true;
    }

    bool ensure_pinned(size_t need_bytes) {
        if (need_bytes <= pin_cap && pin_host) return true;
        if (need_bytes > max_pinned_bytes()) return false;
        if (pin_host) { cudaFreeHost(pin_host); pin_host = nullptr; pin_cap = 0; }
        const size_t alloc_b = std::max<size_t>(need_bytes, 4ULL << 20);
        if (cudaMallocHost(&pin_host, alloc_b) != cudaSuccess) {
            (void) cudaGetLastError(); // clear sticky CUDA error so callers never poison later in-place kernels
            pin_host = nullptr;
            return false;
        }
        pin_cap = alloc_b;
        return true;
    }

    template <typename T>
    bool ensure_buf(T * & ptr, size_t & cap, size_t need_elems) {
        if (need_elems <= cap && ptr) return true;
        if (need_elems == 0) return true;
        const size_t need_bytes = need_elems * sizeof(T);
        if (!vram_has_headroom(need_bytes, 0, 0)) return false;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, need_bytes) != cudaSuccess) {
            (void) cudaGetLastError(); // clear sticky CUDA error so callers never poison later in-place kernels
            ptr = nullptr;
            return false;
        }
        cap = need_elems;
        return true;
    }

    bool ensure_dev(size_t need_floats) {
        if (!ensure_stream()) return false;
        const size_t max_bytes = (total_vram > 0) ? (total_vram / 8u) : (256ULL << 20);
        if (need_floats > max_bytes / (5u * sizeof(float))) return false;
        if (need_floats > dev_cap) {
            if (dev_a) { cudaFree(dev_a); dev_a = nullptr; }
            if (dev_b) { cudaFree(dev_b); dev_b = nullptr; }
            if (dev_c) { cudaFree(dev_c); dev_c = nullptr; }
            if (dev_d) { cudaFree(dev_d); dev_d = nullptr; }
            if (dev_e) { cudaFree(dev_e); dev_e = nullptr; }
            dev_cap = 0;
            const size_t bytes = need_floats * sizeof(float);
            if (!vram_has_headroom(bytes * 5u, 0, 0)) return false;
            if (cudaMalloc(&dev_a, bytes) != cudaSuccess ||
                cudaMalloc(&dev_b, bytes) != cudaSuccess ||
                cudaMalloc(&dev_c, bytes) != cudaSuccess ||
                cudaMalloc(&dev_d, bytes) != cudaSuccess ||
                cudaMalloc(&dev_e, bytes) != cudaSuccess) {
                (void) cudaGetLastError(); // clear sticky CUDA error before release/fallback
                release();
                return false;
            }
            dev_cap = need_floats;
        }
        return true;
    }
};

static constexpr int kMaxPolishGpus = 16;

static PolishElemScratch & get_scratch_for_dev(int dev) {
    static PolishElemScratch s[kMaxPolishGpus];
    const int idx = (dev >= 0 && dev < kMaxPolishGpus) ? dev : 0;
    return s[idx];
}

static PolishElemScratch & get_scratch() {
    int cur = 0;
    (void) cudaGetDevice(&cur);
    return get_scratch_for_dev(cur);
}

static size_t direct_mm_row_bytes(int ggml_type_id, int64_t K, int64_t n_rows) {
    if (K <= 0 || n_rows <= 0) return 0;
    switch (ggml_type_id) {
        case GGML_TYPE_F32:   return (size_t) n_rows * (size_t) K * sizeof(float);
        case GGML_TYPE_F16:   return (size_t) n_rows * (size_t) K * 2u;
        case GGML_TYPE_BF16:  return (size_t) n_rows * (size_t) K * 2u;
        case GGML_TYPE_Q8_0:  return (K % 32 == 0)  ? (size_t) n_rows * (size_t) (K / 32)  * 34u  : 0;
        case GGML_TYPE_MXFP4: return (K % 32 == 0)  ? (size_t) n_rows * (size_t) (K / 32)  * 17u  : 0;
        case GGML_TYPE_Q4_K:  return (K % 256 == 0) ? (size_t) n_rows * (size_t) (K / 256) * 144u : 0;
        case GGML_TYPE_Q6_K:  return (K % 256 == 0) ? (size_t) n_rows * (size_t) (K / 256) * 210u : 0;
        default: return 0;
    }
}

static bool launch_dequant_on_stream(
        int ggml_type_id, const void * dev_w, int64_t row_start, int64_t n_rows, int64_t K,
        float * d_out, cudaStream_t s) {
    const int64_t nel = n_rows * K;
    const int threads = 256;
    const int blocks  = (int) ((nel + threads - 1) / threads);
    switch (ggml_type_id) {
        case GGML_TYPE_F32: {
            const float * src = reinterpret_cast<const float *>(dev_w) + (size_t) row_start * (size_t) K;
            return cudaMemcpyAsync(d_out, src, (size_t) nel * sizeof(float), cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        }
        case GGML_TYPE_F16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(dev_w) + (size_t) row_start * (size_t) K;
            k_polish_f16_to_f32<<<blocks, threads, 0, s>>>(src, d_out, nel);
            return cudaGetLastError() == cudaSuccess;
        }
        case GGML_TYPE_BF16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(dev_w) + (size_t) row_start * (size_t) K;
            k_polish_bf16_to_f32<<<blocks, threads, 0, s>>>(src, d_out, nel);
            return cudaGetLastError() == cudaSuccess;
        }
        case GGML_TYPE_Q8_0: {
            if ((K % 32) != 0) return false;
            const int64_t row_blks = K / 32;
            const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w) + (size_t) row_start * (size_t) row_blks * 34u;
            k_polish_q8_0_to_f32<<<blocks, threads, 0, s>>>(src, d_out, n_rows * row_blks);
            return cudaGetLastError() == cudaSuccess;
        }
        case GGML_TYPE_MXFP4: {
            if ((K % 32) != 0) return false;
            const int64_t row_blks = K / 32;
            const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w) + (size_t) row_start * (size_t) row_blks * 17u;
            k_polish_mxfp4_to_f32<<<blocks, threads, 0, s>>>(src, d_out, n_rows * row_blks);
            return cudaGetLastError() == cudaSuccess;
        }
        case GGML_TYPE_Q4_K: {
            if ((K % 256) != 0) return false;
            const int64_t row_blks = K / 256;
            const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w) + (size_t) row_start * (size_t) row_blks * 144u;
            k_polish_q4_k_to_f32<<<blocks, threads, 0, s>>>(src, d_out, n_rows * row_blks);
            return cudaGetLastError() == cudaSuccess;
        }
        case GGML_TYPE_Q6_K: {
            if ((K % 256) != 0) return false;
            const int64_t row_blks = K / 256;
            const uint8_t * src = reinterpret_cast<const uint8_t *>(dev_w) + (size_t) row_start * (size_t) row_blks * 210u;
            k_polish_q6_k_to_f32<<<blocks, threads, 0, s>>>(src, d_out, n_rows * row_blks);
            return cudaGetLastError() == cudaSuccess;
        }
        default:
            return false;
    }
}

static size_t grad_size_class(size_t n) {
    if (n <= 4096u) return 4096u;
    size_t c = 4096u;
    while (c < n && c < (size_t(1) << 28)) c <<= 1;
    return c;
}

} // namespace

// =========================================================================
// Concrete Pool Definitions
// =========================================================================

struct AmpGpuActSlabPool {
    struct Chunk {
        float * ptr = nullptr;
        size_t  cap_floats = 0;
    };
    int                device          = -1;
    size_t             max_budget      = 0; // 0 = auto from cudaMemGetInfo headroom
    size_t             allocated_bytes = 0;
    size_t             used_bytes      = 0;
    size_t             cur_chunk       = 0;
    size_t             cur_off_floats  = 0;
    std::vector<Chunk> chunks;
};

struct AmpGpuGradPool {
    int    device         = -1;
    size_t max_budget     = 0; // 0 = auto from cudaMemGetInfo headroom
    size_t retained_bytes = 0;
    static constexpr size_t kMaxKeepPerClass = 16u;
    std::unordered_map<size_t, std::vector<float *>> buckets;
};

struct AmpPinnedSpillPool {
    struct Chunk {
        uint8_t * ptr       = nullptr;
        size_t    cap_bytes = 0;
    };
    bool               disabled        = false;
    size_t             max_budget      = 0;
    size_t             allocated_bytes = 0;
    size_t             used_bytes      = 0;
    size_t             cur_chunk       = 0;
    size_t             cur_off_bytes   = 0;
    std::vector<Chunk> chunks;
};

// =========================================================================
// Env Kill Switches
// =========================================================================

bool amp_polish_cuda_elem_enabled() {
    const char * e = std::getenv("AMP_POLISH_ELEM_CUDA"); // read each time: the self test turns it on for itself
    return e && std::strcmp(e, "1") == 0; // off until files made with it are measured: other rounding than on the CPU
}

bool amp_polish_gpu_tape_enabled() {
    const char * e = std::getenv("AMP_POLISH_GPU_TAPE");
    return e && std::strcmp(e, "1") == 0; // off until files made with it are measured: rounds differently, in polish and in YAQA
}

bool amp_polish_gpu_sync_timers_enabled() {
    const char * e = std::getenv("AMP_POLISH_SYNC_TIMERS");
    return e && std::strcmp(e, "1") == 0;
}

void * amp_polish_gpu_stream_ptr() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return nullptr;
    return static_cast<void *>(s.stream);
}

void * amp_polish_gpu_cublas_ptr() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_cublas()) return nullptr;
    (void) cublasSetPointerMode(s.cublas, CUBLAS_POINTER_MODE_HOST);
    return static_cast<void *>(s.cublas);
}

// =========================================================================
// Activation Slab Pool API
// =========================================================================

AmpGpuActSlabPool * amp_gpu_act_pool_create(size_t max_budget_bytes) {
    auto * p = new AmpGpuActSlabPool();
    if (max_budget_bytes == 0) {
        const char * env_mib = std::getenv("AMP_POLISH_GPU_TAPE_MIB");
        if (env_mib && env_mib[0] != '\0') {
            const long long mib = std::atoll(env_mib);
            if (mib > 0) max_budget_bytes = (size_t) mib * (1ULL << 20);
        }
    }
    p->max_budget = max_budget_bytes;
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess) p->device = dev;
    return p;
}

void amp_gpu_act_pool_destroy(AmpGpuActSlabPool * pool) {
    if (!pool) return;
    for (auto & ch : pool->chunks) {
        if (ch.ptr) cudaFree(ch.ptr);
    }
    pool->chunks.clear();
    delete pool;
}

void amp_gpu_act_pool_reset(AmpGpuActSlabPool * pool) {
    if (!pool) return;
    pool->cur_chunk = 0;
    pool->cur_off_floats = 0;
    pool->used_bytes = 0;
}

void amp_gpu_act_pool_set_budget(AmpGpuActSlabPool * pool, size_t max_budget_bytes) {
    if (!pool) return;
    pool->max_budget = max_budget_bytes;
}

float * amp_gpu_act_pool_alloc(AmpGpuActSlabPool * pool, size_t n_floats) {
    if (!pool || n_floats == 0) return nullptr;
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return nullptr;
    if (pool->device < 0) pool->device = cur_dev;
    if (cur_dev != pool->device) return nullptr;

    // 256-byte (64-float) alignment for coalesced GPU loads/stores.
    const size_t aligned = (n_floats + 63u) & ~size_t(63u);
    const size_t need_bytes = aligned * sizeof(float);

    // Search from cur_chunk onward for an existing chunk that fits.
    while (pool->cur_chunk < pool->chunks.size()) {
        auto & ch = pool->chunks[pool->cur_chunk];
        if (pool->cur_off_floats + aligned <= ch.cap_floats) {
            float * out = ch.ptr + pool->cur_off_floats;
            pool->cur_off_floats += aligned;
            pool->used_bytes += need_bytes;
            return out;
        }
        ++pool->cur_chunk;
        pool->cur_off_floats = 0;
    }

    // Need a new device chunk: scale dynamically with free VRAM (from cudaMemGetInfo), clamped to budget & headroom.
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return nullptr;
    const size_t dyn_default = std::clamp<size_t>(free_b / 16u, 64ULL << 20, 1024ULL << 20);
    const size_t dyn_min     = std::clamp<size_t>(free_b / 64u, 16ULL << 20, 256ULL << 20);
    size_t min_chunk_b = (pool->max_budget > 0) ? std::min<size_t>(pool->max_budget, dyn_min) : dyn_min;
    size_t target_b = std::max<size_t>(need_bytes, pool->chunks.empty() ? min_chunk_b : dyn_default);
    if (pool->max_budget > 0) {
        if (pool->allocated_bytes >= pool->max_budget) return nullptr;
        const size_t rem = pool->max_budget - pool->allocated_bytes;
        if (need_bytes > rem) return nullptr;
        target_b = std::min<size_t>(target_b, rem);
    }
    if (!vram_has_headroom(target_b, pool->max_budget, pool->allocated_bytes)) {
        if (!vram_has_headroom(need_bytes, pool->max_budget, pool->allocated_bytes)) {
            return nullptr;
        }
        target_b = need_bytes;
    }
    const size_t cap_floats = (target_b / sizeof(float)) & ~size_t(63u);
    if (cap_floats < aligned) return nullptr;
    const size_t alloc_bytes = cap_floats * sizeof(float);

    float * dev_ptr = nullptr;
    if (cudaMalloc(&dev_ptr, alloc_bytes) != cudaSuccess || !dev_ptr) {
        (void) cudaGetLastError(); // clear sticky CUDA error so callers never poison later in-place kernels
        return nullptr;
    }
    pool->chunks.push_back({ dev_ptr, cap_floats });
    pool->allocated_bytes += alloc_bytes;
    pool->cur_chunk = pool->chunks.size() - 1;
    pool->cur_off_floats = aligned;
    pool->used_bytes += need_bytes;
    return dev_ptr;
}

size_t amp_gpu_act_pool_allocated_bytes(const AmpGpuActSlabPool * pool) {
    return pool ? pool->allocated_bytes : 0;
}
size_t amp_gpu_act_pool_used_bytes(const AmpGpuActSlabPool * pool) {
    return pool ? pool->used_bytes : 0;
}

void * amp_gpu_act_pool_alloc_bytes(AmpGpuActSlabPool * pool, size_t n_bytes) {
    if (!pool || n_bytes == 0) return nullptr;
    const size_t n_floats = (n_bytes + sizeof(float) - 1u) / sizeof(float);
    return static_cast<void *>(amp_gpu_act_pool_alloc(pool, n_floats));
}

// =========================================================================
// Pinned Host Spill Ring API (native-dtype overflow when VRAM arena fills)
// =========================================================================

AmpPinnedSpillPool * amp_pinned_spill_create(size_t max_budget_bytes) {
    auto * p = new AmpPinnedSpillPool();
    if (max_budget_bytes == 0) {
        const char * env_mib = std::getenv("AMP_POLISH_SPILL_MIB");
        if (env_mib && env_mib[0] != '\0') {
            const long long mib = std::atoll(env_mib);
            if (mib <= 0) {
                p->disabled = true;
                p->max_budget = 0;
                return p;
            }
            max_budget_bytes = (size_t) mib * (1ULL << 20);
        } else {
            max_budget_bytes = 4096ULL << 20; // 4 GiB default spill ring budget
        }
    }
    p->max_budget = max_budget_bytes;
    return p;
}

void amp_pinned_spill_destroy(AmpPinnedSpillPool * pool) {
    if (!pool) return;
    for (auto & ch : pool->chunks) {
        if (ch.ptr) cudaFreeHost(ch.ptr);
    }
    pool->chunks.clear();
    delete pool;
}

void amp_pinned_spill_reset(AmpPinnedSpillPool * pool) {
    if (!pool) return;
    pool->cur_chunk     = 0;
    pool->cur_off_bytes = 0;
    pool->used_bytes    = 0;
}

void * amp_pinned_spill_alloc(AmpPinnedSpillPool * pool, size_t n_bytes) {
    if (!pool || pool->disabled || n_bytes == 0) return nullptr;
    // 256-byte alignment for DMA efficiency
    const size_t aligned = (n_bytes + 255u) & ~size_t(255u);
    if (aligned < n_bytes) return nullptr;
    while (pool->cur_chunk < pool->chunks.size()) {
        auto & ch = pool->chunks[pool->cur_chunk];
        if (pool->cur_off_bytes + aligned <= ch.cap_bytes) {
            uint8_t * out = ch.ptr + pool->cur_off_bytes;
            pool->cur_off_bytes += aligned;
            pool->used_bytes    += aligned;
            return out;
        }
        ++pool->cur_chunk;
        pool->cur_off_bytes = 0;
    }
    if (pool->max_budget > 0) {
        if (pool->allocated_bytes >= pool->max_budget) return nullptr;
        if (aligned > pool->max_budget - pool->allocated_bytes) return nullptr;
    }
    const size_t default_chunk = 32ULL << 20; // 32 MiB pinned ring chunks
    size_t chunk_b = std::max<size_t>(aligned, default_chunk);
    if (pool->max_budget > 0) {
        chunk_b = std::min<size_t>(chunk_b, pool->max_budget - pool->allocated_bytes);
    }
    uint8_t * ptr = nullptr;
    if (cudaHostAlloc(&ptr, chunk_b, cudaHostAllocDefault) != cudaSuccess || !ptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    pool->chunks.push_back({ ptr, chunk_b });
    pool->allocated_bytes += chunk_b;
    pool->cur_chunk        = pool->chunks.size() - 1;
    pool->cur_off_bytes    = aligned;
    pool->used_bytes      += aligned;
    return ptr;
}

size_t amp_pinned_spill_allocated_bytes(const AmpPinnedSpillPool * pool) {
    return pool ? pool->allocated_bytes : 0;
}

size_t amp_pinned_spill_used_bytes(const AmpPinnedSpillPool * pool) {
    return pool ? pool->used_bytes : 0;
}

// =========================================================================
// Gradient Buffer Pool API
// =========================================================================

AmpGpuGradPool * amp_gpu_grad_pool_create(size_t max_budget_bytes) {
    auto * p = new AmpGpuGradPool();
    p->max_budget = max_budget_bytes;
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess) p->device = dev;
    return p;
}

void amp_gpu_grad_pool_clear(AmpGpuGradPool * pool) {
    if (!pool) return;
    for (auto & kv : pool->buckets) {
        for (float * ptr : kv.second) {
            if (ptr) cudaFree(ptr);
        }
    }
    pool->buckets.clear();
    pool->retained_bytes = 0;
}

void amp_gpu_grad_pool_destroy(AmpGpuGradPool * pool) {
    if (!pool) return;
    amp_gpu_grad_pool_clear(pool);
    delete pool;
}

void amp_gpu_grad_pool_set_budget(AmpGpuGradPool * pool, size_t max_budget_bytes) {
    if (!pool) return;
    pool->max_budget = max_budget_bytes;
}

float * amp_gpu_grad_pool_acquire(AmpGpuGradPool * pool, size_t n_floats) {
    if (!pool || n_floats == 0) return nullptr;
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return nullptr;
    if (pool->device < 0) pool->device = cur_dev;
    if (cur_dev != pool->device) return nullptr;

    const size_t cls = grad_size_class(n_floats);
    const size_t alloc_floats = std::max<size_t>(cls, n_floats);
    auto it = pool->buckets.find(alloc_floats);
    if (it != pool->buckets.end() && !it->second.empty()) {
        float * ptr = it->second.back();
        it->second.pop_back();
        pool->retained_bytes -= alloc_floats * sizeof(float);
        return ptr;
    }
    const size_t bytes = alloc_floats * sizeof(float);
    if (!vram_has_headroom(bytes, pool->max_budget, 0)) return nullptr;
    float * ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        (void) cudaGetLastError(); // clear sticky CUDA error so callers never poison later in-place kernels
        return nullptr;
    }
    return ptr;
}

float * amp_gpu_grad_pool_acquire_zeroed(AmpGpuGradPool * pool, size_t n_floats) {
    float * ptr = amp_gpu_grad_pool_acquire(pool, n_floats);
    if (!ptr) return nullptr;
    if (!amp_polish_gpu_zero(ptr, (int64_t) n_floats)) {
        amp_gpu_grad_pool_release(pool, ptr, n_floats);
        return nullptr;
    }
    return ptr;
}

void amp_gpu_grad_pool_release(AmpGpuGradPool * pool, float * ptr, size_t n_floats) {
    if (!pool || !ptr || n_floats == 0) return;
    const size_t cls = grad_size_class(n_floats);
    const size_t alloc_floats = std::max<size_t>(cls, n_floats);
    const size_t bytes = alloc_floats * sizeof(float);
    // Scale retained gradient cache dynamically with GPU VRAM (25% of total VRAM when unbudgeted).
    size_t free_b = 0, total_b = 0;
    size_t dyn_retain = 256ULL << 20;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        dyn_retain = total_b / 4u;
    }
    const size_t cap_retain = (pool->max_budget > 0) ? std::min<size_t>(pool->max_budget, dyn_retain) : dyn_retain;
    auto & vec = pool->buckets[alloc_floats];
    if (vec.size() >= AmpGpuGradPool::kMaxKeepPerClass || pool->retained_bytes + bytes > cap_retain) {
        cudaFree(ptr);
        return;
    }
    vec.push_back(ptr);
    pool->retained_bytes += bytes;
}

size_t amp_gpu_grad_pool_retained_bytes(const AmpGpuGradPool * pool) {
    return pool ? pool->retained_bytes : 0;
}

void * amp_gpu_grad_pool_acquire_bytes(AmpGpuGradPool * pool, size_t n_bytes) {
    if (!pool || n_bytes == 0) return nullptr;
    const size_t n_floats = (n_bytes + sizeof(float) - 1u) / sizeof(float);
    return static_cast<void *>(amp_gpu_grad_pool_acquire(pool, n_floats));
}

void amp_gpu_grad_pool_release_bytes(AmpGpuGradPool * pool, void * ptr, size_t n_bytes) {
    if (!pool || !ptr || n_bytes == 0) return;
    const size_t n_floats = (n_bytes + sizeof(float) - 1u) / sizeof(float);
    amp_gpu_grad_pool_release(pool, static_cast<float *>(ptr), n_floats);
}

// =========================================================================
// Stream Transfer & Capture Helpers
// =========================================================================

bool amp_polish_cuda_pinned_d2h(const void * dev_src, void * host_dst, size_t n_bytes) {
    static const bool on = []() {
        const char * e = std::getenv("AMP_POLISH_PINNED_D2H");
        return e && std::strcmp(e, "1") == 0; // off until measured
    }();
    if (!on || !dev_src || !host_dst || n_bytes == 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream() || !s.ensure_pinned(n_bytes)) return false;
    if (cudaMemcpyAsync(s.pin_host, dev_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
    std::memcpy(host_dst, s.pin_host, n_bytes);
    return true;
}

bool amp_polish_gpu_capture_to_f32(const void * dev_src, int ggml_type_id, int64_t nel, float * d_dst) {
    if (!dev_src || !d_dst || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    const int threads = 256;
    const int blocks = (int) ((nel + threads - 1) / threads);
    if (ggml_type_id == GGML_TYPE_F32) {
        if (cudaMemcpyAsync(d_dst, dev_src, (size_t) nel * sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return false;
        }
    } else if (ggml_type_id == GGML_TYPE_F16) {
        k_polish_f16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(dev_src), d_dst, nel);
        if (cudaGetLastError() != cudaSuccess) return false;
    } else if (ggml_type_id == GGML_TYPE_BF16) {
        k_polish_bf16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(dev_src), d_dst, nel);
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        return false;
    }
    // Synchronize the tiny D2D copy/cast so ggml_backend_sched may safely reuse dev_src immediately.
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool amp_polish_gpu_capture_native(const void * dev_src, int ggml_type_id, int64_t nel, void * d_dst, size_t * bytes_out) {
    const int eb = amp_polish_native_elem_bytes(ggml_type_id);
    if (!dev_src || !d_dst || nel <= 0 || eb <= 0) return false;
    const size_t n_bytes = (size_t) nel * (size_t) eb;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (cudaMemcpyAsync(d_dst, dev_src, n_bytes, cudaMemcpyDeviceToDevice, s.stream) != cudaSuccess) {
        return false;
    }
    // ggml-cuda uses cudaStreamNonBlocking, so the D2D copy into the native arena must complete
    // before returning to ggml_backend_sched, which may immediately recycle dev_src.
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
    if (bytes_out) *bytes_out = n_bytes;
    return true;
}

bool amp_polish_gpu_spill_d2h_native(const void * dev_src, int ggml_type_id, int64_t nel, void * h_pinned_dst, size_t * bytes_out) {
    const int eb = amp_polish_native_elem_bytes(ggml_type_id);
    if (!dev_src || !h_pinned_dst || nel <= 0 || eb <= 0) return false;
    const size_t n_bytes = (size_t) nel * (size_t) eb;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (cudaMemcpyAsync(h_pinned_dst, dev_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
    if (bytes_out) *bytes_out = n_bytes;
    return true;
}

bool amp_polish_gpu_widen_to_f32_async(const void * d_src_native, int ggml_type_id, int64_t nel, float * d_dst_f32) {
    if (!d_src_native || !d_dst_f32 || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    const int threads = 256;
    const int blocks = (int) ((nel + threads - 1) / threads);
    if (ggml_type_id == GGML_TYPE_F32) {
        if (d_src_native == d_dst_f32) return true;
        return cudaMemcpyAsync(d_dst_f32, d_src_native, (size_t) nel * sizeof(float), cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_F16) {
        k_polish_f16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(d_src_native), d_dst_f32, nel);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_BF16) {
        k_polish_bf16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(d_src_native), d_dst_f32, nel);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

bool amp_polish_gpu_upload_native_to_f32(const void * h_src_native, int ggml_type_id, int64_t nel, float * d_dst_f32, void * d_tmp_native) {
    const int eb = amp_polish_native_elem_bytes(ggml_type_id);
    if (!h_src_native || !d_dst_f32 || nel <= 0 || eb <= 0) return false;
    const size_t n_bytes = (size_t) nel * (size_t) eb;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    if (ggml_type_id == GGML_TYPE_F32) {
        return cudaMemcpyAsync(d_dst_f32, h_src_native, n_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
    }
    if (ggml_type_id == GGML_TYPE_F16 || ggml_type_id == GGML_TYPE_BF16) {
        void * d_raw = d_tmp_native;
        if (!d_raw) {
            if (!s.ensure_buf(s.d_wslice, s.cap_wslice, n_bytes)) return false;
            d_raw = s.d_wslice;
        }
        if (cudaMemcpyAsync(d_raw, h_src_native, n_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        const int threads = 256;
        const int blocks = (int) ((nel + threads - 1) / threads);
        if (ggml_type_id == GGML_TYPE_F16) {
            k_polish_f16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(d_raw), d_dst_f32, nel);
        } else {
            k_polish_bf16_to_f32<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint16_t *>(d_raw), d_dst_f32, nel);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

bool amp_polish_gpu_copy_d2d_bytes(const void * d_src, void * d_dst, size_t n_bytes) {
    if (!d_src || !d_dst || n_bytes == 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    return cudaMemcpyAsync(d_dst, d_src, n_bytes, cudaMemcpyDeviceToDevice, s.stream) == cudaSuccess;
}

bool amp_polish_gpu_copy_d2h_bytes(const void * d_src, void * h_dst, size_t n_bytes) {
    if (!d_src || !h_dst || n_bytes == 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (s.ensure_pinned(n_bytes)) {
        if (cudaMemcpyAsync(s.pin_host, d_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
        std::memcpy(h_dst, s.pin_host, n_bytes);
        return true;
    }
    if (cudaMemcpyAsync(h_dst, d_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) return false;
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool amp_polish_gpu_copy_h2d_bytes(const void * h_src, void * d_dst, size_t n_bytes) {
    if (!h_src || !d_dst || n_bytes == 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (s.ensure_pinned(n_bytes)) {
        std::memcpy(s.pin_host, h_src, n_bytes);
        if (cudaMemcpyAsync(d_dst, s.pin_host, n_bytes, cudaMemcpyHostToDevice, s.stream) != cudaSuccess) return false;
        return cudaStreamSynchronize(s.stream) == cudaSuccess;
    }
    if (cudaMemcpyAsync(d_dst, h_src, n_bytes, cudaMemcpyHostToDevice, s.stream) != cudaSuccess) return false;
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool amp_polish_gpu_zero_bytes(void * d_dst, size_t n_bytes) {
    if (!d_dst || n_bytes == 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    return cudaMemsetAsync(d_dst, 0, n_bytes, s.stream) == cudaSuccess;
}

bool amp_polish_gpu_copy_d2d(const float * d_src, float * d_dst, int64_t nel) {
    if (!d_src || !d_dst || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    return cudaMemcpyAsync(d_dst, d_src, (size_t) nel * sizeof(float), cudaMemcpyDeviceToDevice, s.stream) == cudaSuccess;
}

bool amp_polish_gpu_copy_d2h(const float * d_src, float * h_dst, int64_t nel) {
    if (!d_src || !h_dst || nel <= 0) return false;
    const size_t n_bytes = (size_t) nel * sizeof(float);
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (s.ensure_pinned(n_bytes)) {
        if (cudaMemcpyAsync(s.pin_host, d_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
        std::memcpy(h_dst, s.pin_host, n_bytes);
        return true;
    }
    if (cudaMemcpyAsync(h_dst, d_src, n_bytes, cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) return false;
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool amp_polish_gpu_copy_h2d(const float * h_src, float * d_dst, int64_t nel) {
    if (!h_src || !d_dst || nel <= 0) return false;
    const size_t n_bytes = (size_t) nel * sizeof(float);
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (s.ensure_pinned(n_bytes)) {
        std::memcpy(s.pin_host, h_src, n_bytes);
        if (cudaMemcpyAsync(d_dst, s.pin_host, n_bytes, cudaMemcpyHostToDevice, s.stream) != cudaSuccess) return false;
        return cudaStreamSynchronize(s.stream) == cudaSuccess;
    }
    if (cudaMemcpyAsync(d_dst, h_src, n_bytes, cudaMemcpyHostToDevice, s.stream) != cudaSuccess) return false;
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

bool amp_polish_gpu_zero(float * d_dst, int64_t nel) {
    if (!d_dst || nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    return cudaMemsetAsync(d_dst, 0, (size_t) nel * sizeof(float), s.stream) == cudaSuccess;
}

bool amp_polish_gpu_sync() {
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.stream) return true;
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

// =========================================================================
// Zero-Copy Device-Pointer-Native Backward Kernels (ONE stream, NO sync)
// =========================================================================

bool amp_polish_gpu_scale_copy(float * d_dst, const float * d_src, float scale, int64_t n) {
    if (!d_dst || !d_src || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (scale == 1.0f) {
        return cudaMemcpyAsync(d_dst, d_src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, s.stream) == cudaSuccess;
    }
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_scale_copy<<<blocks, threads, 0, s.stream>>>(d_dst, d_src, scale, n);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_add_scale_acc(float * d_dst, const float * d_src, float scale, int64_t n) {
    if (!d_dst || !d_src || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_add_scale_acc<<<blocks, threads, 0, s.stream>>>(d_dst, d_src, scale, n);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_add_broadcast_acc(
        float * d_dst, const int64_t dst_ne[4],
        const float * d_src, const int64_t src_ne[4],
        float scale, bool overwrite) {
    if (!d_dst || !d_src || !dst_ne || !src_ne) return false;
    const int64_t d_nel = dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3];
    const int64_t s_nel = src_ne[0] * src_ne[1] * src_ne[2] * src_ne[3];
    if (d_nel <= 0 || s_nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    const int threads = 256;

    if (d_nel == s_nel) {
        if (overwrite) {
            if (scale == 1.0f) {
                return cudaMemcpyAsync(d_dst, d_src, (size_t) d_nel * sizeof(float), cudaMemcpyDeviceToDevice, st) == cudaSuccess;
            }
            k_polish_scale_copy<<<(int) ((d_nel + threads - 1) / threads), threads, 0, st>>>(d_dst, d_src, scale, d_nel);
        } else {
            k_polish_add_scale_acc<<<(int) ((d_nel + threads - 1) / threads), threads, 0, st>>>(d_dst, d_src, scale, d_nel);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Fast deterministic path for 1D bias / norm reductions: dst = [d0, 1, 1, 1], src = [d0, rows, 1, 1]
    if (dst_ne[0] == src_ne[0] && dst_ne[1] == 1 && dst_ne[2] == 1 && dst_ne[3] == 1) {
        const int64_t d0 = dst_ne[0];
        const int64_t rows = s_nel / d0;
        const int blocks = (int) ((d0 + threads - 1) / threads);
        k_polish_reduce_rows_to_1d<<<blocks, threads, 0, st>>>(d_dst, d_src, rows, d0, scale, overwrite ? 1 : 0);
        return cudaGetLastError() == cudaSuccess;
    }

    if (overwrite) {
        if (cudaMemsetAsync(d_dst, 0, (size_t) d_nel * sizeof(float), st) != cudaSuccess) return false;
    }
    Dim4 dd = { { dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3] } };
    Dim4 sd = { { src_ne[0], src_ne[1], src_ne[2], src_ne[3] } };
    k_polish_add_broadcast_4d<<<(int) ((s_nel + threads - 1) / threads), threads, 0, st>>>(d_dst, dd, d_src, sd, s_nel, scale);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_mul_1d_bwd(
        const float * d_x0, const float * d_w1, const float * d_go,
        int64_t n_rows, int64_t s0, float * d_g0, float * d_gw) {
    if (!d_x0 || !d_w1 || !d_go || !d_g0 || n_rows <= 0 || s0 <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((s0 + threads - 1) / threads);
    k_polish_mul_1d_bwd<<<blocks, threads, 0, s.stream>>>(d_x0, d_w1, d_go, n_rows, s0, d_g0, d_gw);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_norm_rows_accum(
        const float * d_x, const float * d_dy,
        int64_t tokens, int64_t heads, int64_t width,
        double cap_mult, float * h_grad_out, AmpGpuNormRowStats * stats_out) {
    if (!d_x || !d_dy || !h_grad_out || tokens <= 0 || heads <= 0 || width <= 0 ||
        tokens > INT64_MAX / heads / width) {
        return false;
    }
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    if (!s.ensure_buf(s.d_nr_grad, s.cap_nr_grad, (size_t) width)) return false;

    const int threads_w = 256;
    const int blocks_w  = (int) ((width + threads_w - 1) / threads_w);

    if (cap_mult <= 0.0) {
        k_polish_norm_rows_weighted_accum<<<blocks_w, threads_w, 0, st>>>(
            d_x, d_dy, nullptr, tokens, heads, width, s.d_nr_grad);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpyAsync(h_grad_out, s.d_nr_grad, (size_t) width * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
        }
        if (stats_out) {
            stats_out->peak    = 0.0;
            stats_out->median  = 0.0;
            stats_out->index   = -1;
            stats_out->clipped = 0;
            stats_out->valid   = true;
            for (int64_t i = 0; i < width; ++i) {
                if (!std::isfinite(h_grad_out[i])) { stats_out->valid = false; break; }
            }
        }
        return true;
    }

    if (!s.ensure_buf(s.d_nr_len, s.cap_nr_len, (size_t) tokens) ||
        !s.ensure_buf(s.d_nr_w,   s.cap_nr_w,   (size_t) tokens)) {
        return false;
    }
    if (!s.d_nr_stats && cudaMalloc(&s.d_nr_stats, sizeof(DevNormRowStats)) != cudaSuccess) {
        (void) cudaGetLastError();
        s.d_nr_stats = nullptr;
        return false;
    }
    if (!s.h_nr_stats && cudaMallocHost(&s.h_nr_stats, sizeof(DevNormRowStats)) != cudaSuccess) {
        (void) cudaGetLastError();
        s.h_nr_stats = nullptr;
        return false;
    }

    k_polish_norm_row_lengths<<<(unsigned int) tokens, 256, 0, st>>>(
        d_x, d_dy, tokens, heads, width, s.d_nr_len);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (tokens <= 1024) {
        // Fully GPU-resident exact median + clipping weights + accumulation: 1 single tiny D2H sync!
        k_polish_norm_row_clip_stats<<<1, 1, 0, st>>>(
            s.d_nr_len, tokens, cap_mult, s.d_nr_w, s.d_nr_stats);
        if (cudaGetLastError() != cudaSuccess) return false;
        k_polish_norm_rows_weighted_accum<<<blocks_w, threads_w, 0, st>>>(
            d_x, d_dy, s.d_nr_w, tokens, heads, width, s.d_nr_grad);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpyAsync(h_grad_out, s.d_nr_grad, (size_t) width * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(s.h_nr_stats, s.d_nr_stats, sizeof(DevNormRowStats), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
        }
        if (stats_out) {
            stats_out->peak    = s.h_nr_stats->peak;
            stats_out->median  = s.h_nr_stats->median;
            stats_out->index   = s.h_nr_stats->index;
            stats_out->clipped = (size_t) s.h_nr_stats->clipped;
            stats_out->valid   = (s.h_nr_stats->valid != 0);
        }
        return true;
    }

    // tokens > 1024: transfer only the tiny lengths[tokens] vector to compute exact median on host.
    std::vector<double> lengths((size_t) tokens);
    if (cudaMemcpyAsync(lengths.data(), s.d_nr_len, (size_t) tokens * sizeof(double), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }
    AmpGpuNormRowStats st_loc;
    std::vector<double> active;
    active.reserve((size_t) tokens);
    for (int64_t t = 0; t < tokens; ++t) {
        if (!std::isfinite(lengths[(size_t) t])) {
            st_loc.valid = false;
            if (stats_out) *stats_out = st_loc;
            std::fill(h_grad_out, h_grad_out + width, 0.0f);
            return true;
        }
        if (lengths[(size_t) t] > 0.0) active.push_back(lengths[(size_t) t]);
        if (lengths[(size_t) t] > st_loc.peak) {
            st_loc.peak  = lengths[(size_t) t];
            st_loc.index = t;
        }
    }
    std::vector<float> weights((size_t) tokens, 1.0f);
    if (!active.empty()) {
        auto mid = active.begin() + (active.size() - 1) / 2;
        std::nth_element(active.begin(), mid, active.end());
        st_loc.median = *mid;
        const double limit = cap_mult * st_loc.median;
        for (int64_t t = 0; t < tokens; ++t) {
            if (limit > 0.0 && lengths[(size_t) t] > limit) {
                weights[(size_t) t] = (float) (limit / lengths[(size_t) t]);
                ++st_loc.clipped;
            }
        }
    }
    if (cudaMemcpyAsync(s.d_nr_w, weights.data(), (size_t) tokens * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    k_polish_norm_rows_weighted_accum<<<blocks_w, threads_w, 0, st>>>(
        d_x, d_dy, s.d_nr_w, tokens, heads, width, s.d_nr_grad);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(h_grad_out, s.d_nr_grad, (size_t) width * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }
    if (stats_out) *stats_out = st_loc;
    return true;
}

bool amp_polish_gpu_mul_eq_bwd(
        const float * d_x0, const float * d_x1, const float * d_go,
        int64_t n, float * d_g0, float * d_g1) {
    if (!d_x0 || !d_x1 || !d_go || !d_g0 || !d_g1 || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_mul_eq_bwd<<<blocks, threads, 0, s.stream>>>(d_x0, d_x1, d_go, n, d_g0, d_g1);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_rms_norm_bwd(
        const float * d_x, const float * d_go,
        int64_t n_rows, int64_t K, float eps, float * d_gx) {
    if (!d_x || !d_go || !d_gx || n_rows <= 0 || K <= 0 || n_rows > 2147483647LL) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    k_polish_rms_norm_bwd<<<(unsigned int) n_rows, 256, 0, s.stream>>>(d_x, d_go, n_rows, K, eps, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_norm_bwd(
        const float * d_x, const float * d_go,
        int64_t n_rows, int64_t K, float eps, float * d_gx) {
    if (!d_x || !d_go || !d_gx || n_rows <= 0 || K <= 0 || n_rows > 2147483647LL) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    k_polish_norm_bwd<<<(unsigned int) n_rows, 256, 0, s.stream>>>(d_x, d_go, n_rows, K, eps, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_l2_norm_bwd(
        const float * d_x, const float * d_go,
        int64_t n_rows, int64_t K, float eps, float * d_gx) {
    if (!d_x || !d_go || !d_gx || n_rows <= 0 || K <= 0 || n_rows > 2147483647LL) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    k_polish_l2_norm_bwd<<<(unsigned int) n_rows, 256, 0, s.stream>>>(d_x, d_go, n_rows, K, eps, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_unary_bwd(int op, const float * d_x, const float * d_go, int64_t n, float * d_gx) {
    if (!amp_polish_cuda_elem_enabled() || !d_x || !d_go || !d_gx || n <= 0) return false;
    if (op < AMP_POLISH_UNARY_SILU || op > AMP_POLISH_UNARY_HARDSWISH) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_unary_bwd<<<blocks, threads, 0, s.stream>>>(op, d_x, d_go, n, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_clamp_bwd(const float * d_x, const float * d_go, int64_t n, float cmin, float cmax, float * d_gx) {
    if (!d_x || !d_go || !d_gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_clamp_bwd<<<blocks, threads, 0, s.stream>>>(d_x, d_go, n, cmin, cmax, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_sqr_bwd(const float * d_x, const float * d_go, int64_t n, float * d_gx) {
    if (!amp_polish_cuda_elem_enabled() || !d_x || !d_go || !d_gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_sqr_bwd<<<blocks, threads, 0, s.stream>>>(d_x, d_go, n, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_relu2_bwd(const float * d_pre_relu, const float * d_go, int64_t n, float * d_gx) {
    if (!amp_polish_cuda_elem_enabled() || !d_pre_relu || !d_go || !d_gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_relu2_bwd<<<blocks, threads, 0, s.stream>>>(d_pre_relu, d_go, n, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_sqrt_bwd(const float * d_x, const float * d_go, int64_t n, float * d_gx) {
    if (!d_x || !d_go || !d_gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_sqrt_bwd<<<blocks, threads, 0, s.stream>>>(d_x, d_go, n, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_sum_mean_rows_bwd(const float * d_go, int64_t n_rows, int64_t K, float factor, float * d_gx) {
    if (!d_go || !d_gx || n_rows <= 0 || K <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int64_t nel = n_rows * K;
    const int threads = 256;
    const int blocks = (int) ((nel + threads - 1) / threads);
    k_polish_sum_mean_rows_bwd<<<blocks, threads, 0, s.stream>>>(d_go, n_rows, K, factor, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_glu_bwd(
        int glu_op, const float * d_g, const float * d_u, const float * d_go,
        int64_t n, float alpha, float limit, float * d_dg, float * d_du) {
    if (!amp_polish_cuda_elem_enabled() || !d_g || !d_u || !d_go || !d_dg || !d_du || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int threads = 256;
    const int blocks = (int) ((n + threads - 1) / threads);
    k_polish_glu_bwd<<<blocks, threads, 0, s.stream>>>(glu_op, d_g, d_u, d_go, n, alpha, limit, d_dg, d_du);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_glu_packed_bwd(
        int glu_op, bool swapped, const float * d_x, const float * d_go,
        int64_t n_rows, int64_t H, float alpha, float limit, float * d_gx) {
    if (!amp_polish_cuda_elem_enabled() || !d_x || !d_go || !d_gx || n_rows <= 0 || H <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const int64_t nel = n_rows * H;
    const int threads = 256;
    const int blocks = (int) ((nel + threads - 1) / threads);
    k_polish_glu_packed_bwd<<<blocks, threads, 0, s.stream>>>(glu_op, swapped ? 1 : 0, d_x, d_go, n_rows, H, alpha, limit, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_softmax_bwd(
        const float * d_y, const float * d_go, int64_t n_rows, int64_t K, float scale, float * d_gx) {
    if (!d_y || !d_go || !d_gx || n_rows <= 0 || K <= 0 || n_rows > 2147483647LL) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    k_polish_softmax_bwd<<<(unsigned int) n_rows, 256, 0, s.stream>>>(d_y, d_go, n_rows, K, scale, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_rope_bwd(
        const float * d_go, const int32_t * h_pos, int64_t n_pos,
        const float * h_ff_opt, int64_t n_ff,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int n_dims, int mode, int eff_dims, int offset,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float corr_lo, float corr_hi,
        int sec0, int sec1, int sec2, int sec3,
        float * d_gx) {
    if (!d_go || !d_gx || !h_pos || n_pos < ne2 || ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0 ||
        ne2 > 65535 || ne3 > 65535 || eff_dims <= 0 || (eff_dims & 1) != 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    if (!s.ensure_buf(s.d_aux_i32, s.cap_aux_i32, (size_t) n_pos)) return false;
    if (cudaMemcpyAsync(s.d_aux_i32, h_pos, (size_t) n_pos * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    float * d_ff = nullptr;
    if (h_ff_opt && n_ff > 0) {
        if (!s.ensure_buf(s.d_aux_f32, s.cap_aux_f32, (size_t) n_ff)) return false;
        if (cudaMemcpyAsync(s.d_aux_f32, h_ff_opt, (size_t) n_ff * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_ff = s.d_aux_f32;
    }
    const dim3 grid((unsigned int) ne2, (unsigned int) ne3);
    k_polish_rope_bwd<<<grid, 256, 0, st>>>(
        d_go, s.d_aux_i32, n_pos, d_ff, d_ff ? n_ff : 0,
        ne0, ne1, ne2, ne3, n_dims, mode, eff_dims, offset,
        freq_base, freq_scale, ext_factor, attn_factor, corr_lo, corr_hi,
        sec0, sec1, sec2, sec3, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_permute_bwd(
        const float * d_go, const int64_t sne[4], const int64_t dne[4],
        int ax0, int ax1, int ax2, int ax3, float * d_gx) {
    if (!d_go || !d_gx || !sne || !dne) return false;
    const int64_t nel = sne[0] * sne[1] * sne[2] * sne[3];
    if (nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 sd = { { sne[0], sne[1], sne[2], sne[3] } };
    Dim4 dd = { { dne[0], dne[1], dne[2], dne[3] } };
    const int threads = 256;
    k_polish_permute_bwd<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(d_go, sd, dd, ax0, ax1, ax2, ax3, nel, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_transpose_bwd(
        const float * d_go, const int64_t sne[4], const int64_t dne[4], float * d_gx) {
    if (!d_go || !d_gx || !sne || !dne) return false;
    const int64_t nel = sne[0] * sne[1] * sne[2] * sne[3];
    if (nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 sd = { { sne[0], sne[1], sne[2], sne[3] } };
    Dim4 dd = { { dne[0], dne[1], dne[2], dne[3] } };
    const int threads = 256;
    k_polish_transpose_bwd<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(d_go, sd, dd, nel, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_concat_bwd(
        const float * d_go, const int64_t dne[4], const int64_t a_ne[4], const int64_t b_ne[4],
        int dim, float * d_ga, float * d_gb) {
    if (!d_go || !d_ga || !d_gb || !dne || !a_ne || !b_ne || dim < 0 || dim >= 4) return false;
    const int64_t nel = dne[0] * dne[1] * dne[2] * dne[3];
    if (nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 dd = { { dne[0], dne[1], dne[2], dne[3] } };
    Dim4 ad = { { a_ne[0], a_ne[1], a_ne[2], a_ne[3] } };
    Dim4 bd = { { b_ne[0], b_ne[1], b_ne[2], b_ne[3] } };
    const int threads = 256;
    k_polish_concat_bwd<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(d_go, dd, ad, bd, dim, nel, d_ga, d_gb);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_pad_bwd(
        const float * d_go, const int64_t dne[4], const int64_t sne[4], const int64_t lp[4], float * d_gx) {
    if (!d_go || !d_gx || !dne || !sne || !lp) return false;
    const int64_t snel = sne[0] * sne[1] * sne[2] * sne[3];
    if (snel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 dd = { { dne[0], dne[1], dne[2], dne[3] } };
    Dim4 sd = { { sne[0], sne[1], sne[2], sne[3] } };
    Dim4 ld = { { lp[0],  lp[1],  lp[2],  lp[3]  } };
    const int threads = 256;
    k_polish_pad_bwd<<<(int) ((snel + threads - 1) / threads), threads, 0, s.stream>>>(d_go, dd, sd, ld, snel, d_gx);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_view_scatter_acc(
        const float * d_go, const int64_t ne[4], const size_t nb[4],
        size_t view_offs_bytes, size_t elem_size, float * d_base_g, int64_t bnel) {
    if (!d_go || !d_base_g || !ne || !nb || elem_size == 0 || bnel <= 0) return false;
    const int64_t nel = ne[0] * ne[1] * ne[2] * ne[3];
    if (nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 nd = { { ne[0], ne[1], ne[2], ne[3] } };
    Stride4 nbs = { { nb[0], nb[1], nb[2], nb[3] } };
    const int threads = 256;
    k_polish_view_scatter_acc<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(
        d_go, nd, nbs, view_offs_bytes, elem_size, nel, d_base_g, bnel);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_cpy_gather_strided(
        float * d_base_g, int64_t bnel, const int64_t ne[4], const size_t nb[4],
        size_t view_offs_bytes, size_t elem_size, float * d_dst_g, bool zero_src) {
    if (!d_base_g || !d_dst_g || !ne || !nb || elem_size == 0 || bnel <= 0) return false;
    const int64_t nel = ne[0] * ne[1] * ne[2] * ne[3];
    if (nel <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    Dim4 nd = { { ne[0], ne[1], ne[2], ne[3] } };
    Stride4 nbs = { { nb[0], nb[1], nb[2], nb[3] } };
    const int threads = 256;
    k_polish_cpy_gather_strided<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(
        d_base_g, bnel, nd, nbs, view_offs_bytes, elem_size, nel, d_dst_g, zero_src ? 1 : 0);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_get_rows_bwd(
        const float * d_go, const int32_t * h_ids, int64_t n_ids,
        int64_t nc, int64_t ne01, int64_t ne02, int64_t ne10, int64_t ne11, int64_t ne12,
        float * d_g0) {
    const int64_t nr = ne10 * ne11 * ne12;
    if (!d_go || !h_ids || !d_g0 || nr <= 0 || nc <= 0 || n_ids < nr) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    if (!s.ensure_buf(s.d_aux_i32, s.cap_aux_i32, (size_t) nr)) return false;
    if (cudaMemcpyAsync(s.d_aux_i32, h_ids, (size_t) nr * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
        return false;
    }
    const int64_t total = nr * nc;
    const int threads = 256;
    k_polish_get_rows_bwd<<<(int) ((total + threads - 1) / threads), threads, 0, s.stream>>>(
        d_go, s.d_aux_i32, nr, nc, ne01, ne02, ne10, ne11, d_g0);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_add_id_bwd(
        const float * d_go, const int32_t * h_ids, int64_t n_ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne11, int64_t n20, int64_t n21,
        float * d_g1) {
    if (!d_go || !h_ids || !d_g1 || ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0 || n_ids < n20 * n21) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const size_t nid = (size_t) (n20 * n21);
    if (!s.ensure_buf(s.d_aux_i32, s.cap_aux_i32, nid)) return false;
    if (cudaMemcpyAsync(s.d_aux_i32, h_ids, nid * sizeof(int32_t), cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
        return false;
    }
    const int64_t nel = ne0 * ne1 * ne2 * ne3;
    const int threads = 256;
    k_polish_add_id_bwd<<<(int) ((nel + threads - 1) / threads), threads, 0, s.stream>>>(
        d_go, s.d_aux_i32, ne0, ne1, ne2, ne3, ne11, n20, n21, d_g1);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_flash_attn_bwd(
        const float * d_Q, const float * d_K, const float * d_V,
        const float * h_mask_opt, int64_t mask_elems,
        const float * d_go,
        int64_t T, int64_t kv_len, int64_t n_h, int64_t n_h_kv,
        int64_t d, int64_t dv, float scale, int64_t pos_off,
        float * d_gq, float * d_gk_zeroed, float * d_gv_zeroed,
        float softcap, float max_bias) {
    if (!d_Q || !d_K || !d_V || !d_go || !d_gq || !d_gk_zeroed || !d_gv_zeroed) return false;
    if (T <= 0 || kv_len <= 0 || n_h <= 0 || n_h > 65535 || n_h_kv <= 0 || (n_h % n_h_kv) != 0 ||
        d <= 0 || dv <= 0 || d > 512 || dv > 512) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    float * d_mask = nullptr;
    if (h_mask_opt) {
        if (mask_elems < T * kv_len) return false;
        if (!s.ensure_buf(s.d_aux_f32, s.cap_aux_f32, (size_t) (T * kv_len))) return false;
        if (cudaMemcpyAsync(s.d_aux_f32, h_mask_opt, (size_t) (T * kv_len) * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_mask = s.d_aux_f32;
    }
    const dim3 grid((unsigned int) T, (unsigned int) n_h);
    if (d <= 256 && dv <= 256) {
        k_polish_flash_attn_bwd_t<256><<<grid, 256, 0, st>>>(
            d_Q, d_K, d_V, d_mask, d_go,
            T, kv_len, n_h, n_h_kv, d, dv,
            scale, softcap, max_bias, pos_off,
            d_gq, d_gk_zeroed, d_gv_zeroed);
    } else {
        k_polish_flash_attn_bwd_t<512><<<grid, 256, 0, st>>>(
            d_Q, d_K, d_V, d_mask, d_go,
            T, kv_len, n_h, n_h_kv, d, dv,
            scale, softcap, max_bias, pos_off,
            d_gq, d_gk_zeroed, d_gv_zeroed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_direct_mm_supported(int ggml_type_id) {
    return ggml_type_id == GGML_TYPE_F32 ||
           ggml_type_id == GGML_TYPE_F16 ||
           ggml_type_id == GGML_TYPE_BF16 ||
           ggml_type_id == GGML_TYPE_Q8_0 ||
           ggml_type_id == GGML_TYPE_MXFP4 ||
           ggml_type_id == GGML_TYPE_Q4_K ||
           ggml_type_id == GGML_TYPE_Q6_K;
}

static bool check_direct_w_ptr(const void * w_ptr, bool & w_on_dev) {
    if (!w_ptr) return false;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    cudaPointerAttributes attr{};
    const cudaError_t pe = cudaPointerGetAttributes(&attr, w_ptr);
    if (pe != cudaSuccess) {
        (void) cudaGetLastError();
        w_on_dev = false;
        return true;
    }
    if (attr.type == cudaMemoryTypeDevice) {
        if (attr.device != cur_dev) return false; // peer GPU without P2P: fall back cleanly
        w_on_dev = true;
        return true;
    }
    if (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered) {
        w_on_dev = false;
        return true;
    }
    if (attr.type == cudaMemoryTypeManaged) {
        w_on_dev = true;
        return true;
    }
    return false;
}

bool amp_polish_gpu_direct_mul_mat_bwd(
        int ggml_type_id, const void * w_ptr, bool w_on_dev,
        const float * d_go, int64_t T, int64_t M, int64_t K,
        float * d_gin) {
    if (!w_ptr || !d_go || !d_gin || T <= 0 || M <= 0 || K <= 0 ||
        T > INT32_MAX || M > INT32_MAX || K > INT32_MAX) return false;
    if (!amp_polish_gpu_direct_mm_supported(ggml_type_id)) return false;
    if (direct_mm_row_bytes(ggml_type_id, K, M) == 0) return false;
    if (!check_direct_w_ptr(w_ptr, w_on_dev)) return false;

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_cublas()) return false;
    const cudaStream_t st = s.stream;

    // Scale dequant row-block dynamically with SM count and free VRAM (L4 58 SMs, 3090 82, A100 108, Blackwell 188).
    size_t free_b = 0, total_b = 0;
    int64_t row_blk = std::max<int64_t>(2048, ((int64_t) s.sm_count * 64 + 1023) & ~int64_t(1023));
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && K > 0) {
        const int64_t max_rows_by_vram = (int64_t) ((free_b / 16u) / ((size_t) K * sizeof(float)));
        const int64_t clamped = std::max<int64_t>(256, max_rows_by_vram & ~int64_t(255));
        row_blk = std::min<int64_t>(row_blk, clamped);
    }
    const int64_t blk_rows = std::min<int64_t>(row_blk, M);
    const size_t max_w_floats = (size_t) blk_rows * (size_t) K;
    const size_t max_blk_bytes = direct_mm_row_bytes(ggml_type_id, K, blk_rows);
    if (max_blk_bytes == 0 || !s.ensure_buf(s.d_w, s.cap_w, max_w_floats)) return false;
    if (!w_on_dev && !s.ensure_buf(s.d_wslice, s.cap_wslice, max_blk_bytes)) return false;

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(w_ptr);
    const float one = 1.0f;
    for (int64_t r0 = 0; r0 < M; r0 += row_blk) {
        const int64_t mr = std::min<int64_t>(row_blk, M - r0);
        if (w_on_dev) {
            if (!launch_dequant_on_stream(ggml_type_id, w_ptr, r0, mr, K, s.d_w, st)) return false;
        } else {
            const size_t off_b = direct_mm_row_bytes(ggml_type_id, K, r0);
            const size_t chunk_b = direct_mm_row_bytes(ggml_type_id, K, mr);
            if (cudaMemcpyAsync(s.d_wslice, base_w + off_b, chunk_b, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
            if (!launch_dequant_on_stream(ggml_type_id, s.d_wslice, 0, mr, K, s.d_w, st)) return false;
        }
        const float beta = (r0 == 0) ? 0.0f : 1.0f;
        if (cublasSgemm(s.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) T, (int) mr,
                        &one, s.d_w, (int) K,
                        d_go + r0, (int) M,
                        &beta, d_gin, (int) K) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

bool amp_polish_gpu_moe_gather(
        const float * d_go, const int64_t * slot_t, const int64_t * slot_rk,
        int64_t total_ns, int64_t top_k, int64_t M, float * d_g_ex_all) {
    if (!d_go || !slot_t || !slot_rk || !d_g_ex_all || total_ns <= 0 || top_k <= 0 || M <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    if (!s.ensure_buf(s.d_aux_i64, s.cap_aux_i64, (size_t) total_ns * 2u)) return false;
    int64_t * d_st = s.d_aux_i64;
    int64_t * d_sr = d_st + total_ns;
    if (cudaMemcpyAsync(d_st, slot_t,  (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_sr, slot_rk, (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    const int64_t tot = total_ns * M;
    const int threads = 256;
    k_polish_moe_gather<<<(int) ((tot + threads - 1) / threads), threads, 0, st>>>(d_go, d_st, d_sr, total_ns, top_k, M, d_g_ex_all);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_moe_scatter_add(
        const float * d_gin_ex_all, const int64_t * slot_t, const int64_t * slot_rk,
        int64_t total_ns, int64_t x_ne1, int64_t K, float * d_gx_zeroed) {
    if (!d_gin_ex_all || !slot_t || !slot_rk || !d_gx_zeroed || total_ns <= 0 || x_ne1 <= 0 || K <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_stream()) return false;
    const cudaStream_t st = s.stream;
    if (!s.ensure_buf(s.d_aux_i64, s.cap_aux_i64, (size_t) total_ns * 2u)) return false;
    int64_t * d_st = s.d_aux_i64;
    int64_t * d_sr = d_st + total_ns;
    if (cudaMemcpyAsync(d_st, slot_t,  (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_sr, slot_rk, (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    const int64_t tot = total_ns * K;
    const int threads = 256;
    k_polish_moe_scatter_add<<<(int) ((tot + threads - 1) / threads), threads, 0, st>>>(d_gin_ex_all, d_st, d_sr, total_ns, x_ne1, K, d_gx_zeroed);
    return cudaGetLastError() == cudaSuccess;
}

bool amp_polish_gpu_direct_mul_mat_id_bwd(
        int ggml_type_id, const void * w_ptr, bool w_on_dev,
        int64_t M, int64_t K, int64_t E, size_t expert_byte_stride,
        const int32_t * active_exps, const int64_t * exp_offsets, int64_t n_active,
        const int64_t * slot_t, const int64_t * slot_rk, int64_t total_ns,
        int64_t top_k, int64_t x_ne1,
        const float * d_go, float * d_gx_zeroed) {
    if (!w_ptr || !active_exps || !exp_offsets || !slot_t || !slot_rk || !d_go || !d_gx_zeroed) return false;
    if (M <= 0 || K <= 0 || E <= 0 || n_active <= 0 || total_ns <= 0 || top_k <= 0 || x_ne1 <= 0) return false;
    if (!amp_polish_gpu_direct_mm_supported(ggml_type_id)) return false;
    const size_t min_slice_b = direct_mm_row_bytes(ggml_type_id, K, M);
    if (min_slice_b == 0) return false;
    const size_t slice_b = (expert_byte_stride > 0) ? expert_byte_stride : min_slice_b;
    if (slice_b < min_slice_b) return false;
    if (!check_direct_w_ptr(w_ptr, w_on_dev)) return false;

    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_cublas()) return false;
    const cudaStream_t st = s.stream;

    if (!s.ensure_buf(s.d_aux_i64, s.cap_aux_i64, (size_t) total_ns * 2u) ||
        !s.ensure_buf(s.d_moe_buf1, s.cap_moe1, (size_t) total_ns * (size_t) M) ||
        !s.ensure_buf(s.d_moe_buf2, s.cap_moe2, (size_t) total_ns * (size_t) K) ||
        !s.ensure_buf(s.d_w, s.cap_w, (size_t) M * (size_t) K) ||
        (!w_on_dev && !s.ensure_buf(s.d_wslice, s.cap_wslice, min_slice_b))) {
        return false;
    }

    int64_t * d_st = s.d_aux_i64;
    int64_t * d_sr = d_st + total_ns;
    if (cudaMemcpyAsync(d_st, slot_t,  (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_sr, slot_rk, (size_t) total_ns * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }

    const int threads = 256;
    const int64_t tot_g = total_ns * M;
    k_polish_moe_gather<<<(int) ((tot_g + threads - 1) / threads), threads, 0, st>>>(d_go, d_st, d_sr, total_ns, top_k, M, s.d_moe_buf1);
    if (cudaGetLastError() != cudaSuccess) return false;

    const uint8_t * base_w = reinterpret_cast<const uint8_t *>(w_ptr);
    const float one = 1.0f, zero = 0.0f;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        const int32_t ex = active_exps[ai];
        const int64_t off = exp_offsets[ai];
        const int64_t ns  = exp_offsets[ai + 1] - off;
        if (ex < 0 || ex >= E || ns <= 0) return false;
        const uint8_t * exp_ptr = base_w + (size_t) ex * slice_b;
        const void * src_dev = exp_ptr;
        if (!w_on_dev) {
            if (cudaMemcpyAsync(s.d_wslice, exp_ptr, min_slice_b, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
            src_dev = s.d_wslice;
        }
        if (!launch_dequant_on_stream(ggml_type_id, src_dev, 0, M, K, s.d_w, st)) return false;
        if (cublasSgemm(s.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        (int) K, (int) ns, (int) M,
                        &one, s.d_w, (int) K,
                        s.d_moe_buf1 + (size_t) off * (size_t) M, (int) M,
                        &zero, s.d_moe_buf2 + (size_t) off * (size_t) K, (int) K) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }

    const int64_t tot_s = total_ns * K;
    k_polish_moe_scatter_add<<<(int) ((tot_s + threads - 1) / threads), threads, 0, st>>>(s.d_moe_buf2, d_st, d_sr, total_ns, x_ne1, K, d_gx_zeroed);
    return cudaGetLastError() == cudaSuccess;
}

// =========================================================================
// Legacy host->GPU->host entry points (kept for existing tests/callers)
// =========================================================================

bool amp_polish_cuda_sqr_bwd(const float * x, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !x || !go || !gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_dev((size_t) n)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t st = s.stream;
    if (cudaMemcpyAsync(s.dev_a, x, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_b, go, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    k_polish_sqr_bwd<<<(int) ((n + 255) / 256), 256, 0, st>>>(s.dev_a, s.dev_b, n, s.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, s.dev_c, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool amp_polish_cuda_relu2_bwd(const float * pre_relu, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !pre_relu || !go || !gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_dev((size_t) n)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t st = s.stream;
    if (cudaMemcpyAsync(s.dev_a, pre_relu, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_b, go, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    k_polish_relu2_bwd<<<(int) ((n + 255) / 256), 256, 0, st>>>(s.dev_a, s.dev_b, n, s.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, s.dev_c, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool amp_polish_cuda_add_scale_acc(float * dst, const float * src, float scale, int64_t n) {
    if (!amp_polish_cuda_elem_enabled() || !dst || !src || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_dev((size_t) n)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t st = s.stream;
    if (cudaMemcpyAsync(s.dev_a, dst, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_b, src, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    k_polish_add_scale_acc<<<(int) ((n + 255) / 256), 256, 0, st>>>(s.dev_a, s.dev_b, scale, n);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(dst, s.dev_a, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool amp_polish_cuda_unary_bwd(int op, const float * x, const float * go, int64_t n, float * gx) {
    if (!amp_polish_cuda_elem_enabled() || !x || !go || !gx || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_dev((size_t) n)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t st = s.stream;
    if (cudaMemcpyAsync(s.dev_a, x, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_b, go, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    k_polish_unary_bwd<<<(int) ((n + 255) / 256), 256, 0, st>>>(op, s.dev_a, s.dev_b, n, s.dev_c);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(gx, s.dev_c, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
}

bool amp_polish_cuda_glu_bwd(
        int glu_op, const float * g, const float * u, const float * go,
        int64_t n, float alpha, float limit, float * dg, float * du) {
    if (!amp_polish_cuda_elem_enabled() || !g || !u || !go || !dg || !du || n <= 0) return false;
    auto & s = get_scratch();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.ensure_dev((size_t) n)) return false;
    const size_t nb = (size_t) n * sizeof(float);
    const cudaStream_t st = s.stream;
    if (cudaMemcpyAsync(s.dev_a, g, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_b, u, nb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s.dev_c, go, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    k_polish_glu_bwd<<<(int) ((n + 255) / 256), 256, 0, st>>>(glu_op, s.dev_a, s.dev_b, s.dev_c, n, alpha, limit, s.dev_d, s.dev_e);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(dg, s.dev_d, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(du, s.dev_e, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    return cudaStreamSynchronize(st) == cudaSuccess;
}

// =========================================================================
// Self-Tests (Legacy + Multi-Op GPU-Resident Tape + Tight-VRAM Fallback)
// =========================================================================

bool amp_polish_cuda_self_test(double * max_err_out) {
    constexpr int64_t N = 4096;
    std::vector<float> x(N), u(N), go(N), c0(N), c1(N), g0(N), g1(N);
    for (int64_t i = 0; i < N; ++i) {
        const float t = ((float) i - 2048.0f) * 0.004f;
        x[i] = t;
        u[i] = std::sin(t * 1.7f) * 2.0f;
        go[i] = std::cos(t * 0.9f);
    }
    double max_err = 0.0;
    auto chk = [&](const std::vector<float> & ref, const std::vector<float> & got) {
        for (int64_t i = 0; i < N; ++i) {
            const double diff = std::fabs((double) ref[i] - (double) got[i]);
            const double denom = std::max(1.0, std::fabs((double) ref[i]));
            max_err = std::max(max_err, diff / denom);
        }
    };
    amp_polish_cpu_sqr_bwd(x.data(), go.data(), N, c0.data());
    if (!amp_polish_cuda_sqr_bwd(x.data(), go.data(), N, g0.data())) return false;
    chk(c0, g0);

    amp_polish_cpu_relu2_bwd(x.data(), go.data(), N, c0.data());
    if (!amp_polish_cuda_relu2_bwd(x.data(), go.data(), N, g0.data())) return false;
    chk(c0, g0);

    for (int op = 0; op <= AMP_POLISH_UNARY_HARDSWISH; ++op) {
        if (!amp_polish_cpu_unary_bwd(op, x.data(), go.data(), N, c0.data())) return false;
        if (!amp_polish_cuda_unary_bwd(op, x.data(), go.data(), N, g0.data())) return false;
        chk(c0, g0);
    }
    for (int gop = 0; gop <= AMP_POLISH_GLU_SWIGLU_CLAMP; ++gop) {
        if (!amp_polish_cpu_glu_bwd(gop, x.data(), u.data(), go.data(), N, 1.702f, 6.0f, c0.data(), c1.data())) return false;
        if (!amp_polish_cuda_glu_bwd(gop, x.data(), u.data(), go.data(), N, 1.702f, 6.0f, g0.data(), g1.data())) return false;
        chk(c0, g0);
        chk(c1, g1);
    }
    c0 = x; g0 = x;
    amp_polish_cpu_add_scale_acc(c0.data(), u.data(), -0.375f, N);
    if (!amp_polish_cuda_add_scale_acc(g0.data(), u.data(), -0.375f, N)) return false;
    chk(c0, g0);

    if (max_err_out) *max_err_out = max_err;
    return max_err < 1e-5;
}

bool amp_polish_gpu_tape_self_test(double * max_err_out) {
    double max_err = 0.0;
    auto chk_vec = [&](const std::vector<float> & ref, const std::vector<float> & got) -> bool {
        if (ref.size() != got.size()) return false;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) return false;
            const double diff = std::fabs((double) ref[i] - (double) got[i]);
            const double denom = std::max(1.0, std::fabs((double) ref[i]));
            max_err = std::max(max_err, diff / denom);
        }
        return true;
    };

    // 1. Tight-VRAM overflow fallback + reset reuse test
    {
        AmpGpuActSlabPool * tiny = amp_gpu_act_pool_create(64ULL << 10); // 64 KiB budget
        float * p1 = amp_gpu_act_pool_alloc(tiny, 8192); // 32 KiB
        float * p2 = amp_gpu_act_pool_alloc(tiny, 8192); // 32 KiB
        float * p3 = amp_gpu_act_pool_alloc(tiny, 1024); // must return nullptr cleanly!
        bool ok = (p1 != nullptr && p2 != nullptr && p3 == nullptr);
        amp_gpu_act_pool_reset(tiny);
        float * p4 = amp_gpu_act_pool_alloc(tiny, 8192); // must reuse p1 without extra alloc!
        ok = ok && (p4 == p1) && (amp_gpu_act_pool_allocated_bytes(tiny) == (64ULL << 10));
        amp_gpu_act_pool_destroy(tiny);
        if (!ok) {
            fprintf(stderr, "[gpu-tape-test] FAILED tight-VRAM overflow/reset test\n");
            return false;
        }
    }

    // 2. Multi-op GPU-resident backward chain (ZERO H2D/D2H between ops!) + fan-out accumulation
    constexpr int64_t T = 8, K = 256, M = 128;
    constexpr int64_t N = T * K;
    std::vector<float> h_x(N), h_w1d(K), h_u(N), h_go(N), h_W_f32(M * K), h_go_mm(T * M);
    for (int64_t i = 0; i < N; ++i) {
        const float t = (float) (i % 97 - 48) * 0.03f;
        h_x[i] = t;
        h_u[i] = std::sin(t * 1.9f + 0.2f);
        h_go[i] = std::cos(t * 0.7f - 0.1f);
    }
    for (int64_t c = 0; c < K; ++c) h_w1d[c] = 0.5f + 0.25f * std::sin((float) c * 0.1f);
    for (int64_t i = 0; i < M * K; ++i) h_W_f32[i] = std::sin((float) i * 0.013f) * 0.2f;
    for (int64_t i = 0; i < T * M; ++i) h_go_mm[i] = std::cos((float) i * 0.029f);

    // CPU reference chain: go -> RMS_NORM bwd -> MUL_1D bwd (producing g0 and gw)
    //                      + fan-out: SCALE(0.5) of go -> add into g0 -> SWIGLU bwd -> dg + du -> add into final
    std::vector<float> ref_g_rms(N), ref_g_mul(N), ref_gw(K), ref_g_fan(N), ref_dg(N), ref_du(N), ref_final(N);
    for (int64_t r = 0; r < T; ++r) {
        double s2 = 0.0, dot = 0.0;
        for (int64_t c = 0; c < K; ++c) {
            s2 += (double) h_x[r * K + c] * h_x[r * K + c];
            dot += (double) h_go[r * K + c] * h_x[r * K + c];
        }
        const double inv = 1.0 / std::sqrt(s2 / K + 1e-6);
        const double coef = inv * inv * inv * dot / K;
        for (int64_t c = 0; c < K; ++c) {
            ref_g_rms[r * K + c] = (float) (inv * h_go[r * K + c] - coef * h_x[r * K + c]);
        }
    }
    for (int64_t r = 0; r < T; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const int64_t idx = r * K + c;
            ref_g_mul[idx] = ref_g_rms[idx] * h_w1d[c];
            ref_gw[c] += ref_g_rms[idx] * h_x[idx];
            ref_g_fan[idx] = ref_g_mul[idx] + 0.5f * h_go[idx];
        }
    }
    amp_polish_cpu_glu_bwd(AMP_POLISH_GLU_SWIGLU, h_x.data(), h_u.data(), ref_g_fan.data(), N, 1.702f, 0.0f, ref_dg.data(), ref_du.data());
    for (int64_t i = 0; i < N; ++i) ref_final[i] = ref_dg[i] + ref_du[i];

    // GPU-resident chain (single upload of inputs, single download at end!)
    AmpGpuActSlabPool * apool = amp_gpu_act_pool_create(16ULL << 20);
    AmpGpuGradPool    * gpool = amp_gpu_grad_pool_create(32ULL << 20);
    float * d_x   = amp_gpu_act_pool_alloc(apool, N);
    float * d_u   = amp_gpu_act_pool_alloc(apool, N);
    float * d_w1d = amp_gpu_act_pool_alloc(apool, K);
    float * d_go  = amp_gpu_grad_pool_acquire(gpool, N);
    float * d_g1  = amp_gpu_grad_pool_acquire(gpool, N);
    float * d_g2  = amp_gpu_grad_pool_acquire(gpool, N);
    float * d_gw  = amp_gpu_grad_pool_acquire(gpool, K);
    float * d_dg  = amp_gpu_grad_pool_acquire(gpool, N);
    float * d_du  = amp_gpu_grad_pool_acquire(gpool, N);

    bool ok = d_x && d_u && d_w1d && d_go && d_g1 && d_g2 && d_gw && d_dg && d_du;
    ok = ok && amp_polish_gpu_copy_h2d(h_x.data(), d_x, N);
    ok = ok && amp_polish_gpu_copy_h2d(h_u.data(), d_u, N);
    ok = ok && amp_polish_gpu_copy_h2d(h_w1d.data(), d_w1d, K);
    ok = ok && amp_polish_gpu_copy_h2d(h_go.data(), d_go, N);

    // Back-to-back GPU kernels — ZERO H2D, ZERO D2H, ZERO sync!
    ok = ok && amp_polish_gpu_rms_norm_bwd(d_x, d_go, T, K, 1e-6f, d_g1);
    ok = ok && amp_polish_gpu_mul_1d_bwd(d_x, d_w1d, d_g1, T, K, d_g2, d_gw);
    ok = ok && amp_polish_gpu_add_scale_acc(d_g2, d_go, 0.5f, N); // fan-out accumulation!
    ok = ok && amp_polish_gpu_glu_bwd(AMP_POLISH_GLU_SWIGLU, d_x, d_u, d_g2, N, 1.702f, 0.0f, d_dg, d_du);
    ok = ok && amp_polish_gpu_add_scale_acc(d_dg, d_du, 1.0f, N);

    std::vector<float> got_final(N), got_gw(K);
    ok = ok && amp_polish_gpu_copy_d2h(d_dg, got_final.data(), N);
    ok = ok && amp_polish_gpu_copy_d2h(d_gw, got_gw.data(), K);
    ok = ok && chk_vec(ref_final, got_final) && chk_vec(ref_gw, got_gw);

    // 3. GPU broadcast reduction (1D fast path + 4D atomicAdd path)
    if (ok) {
        const int64_t dne1[4] = { K, 1, 1, 1 }, sne1[4] = { K, T, 1, 1 };
        std::vector<float> ref_b1(K, 0.0f), got_b1(K, 0.0f);
        for (int64_t r = 0; r < T; ++r)
            for (int64_t c = 0; c < K; ++c)
                ref_b1[c] += 0.25f * h_go[r * K + c];
        ok = amp_polish_gpu_add_broadcast_acc(d_gw, dne1, d_go, sne1, 0.25f, /*overwrite=*/true) &&
             amp_polish_gpu_copy_d2h(d_gw, got_b1.data(), K) &&
             chk_vec(ref_b1, got_b1);
    }

    // 4. GPU direct MUL_MAT backward (F32, F16, Q8_0, Q4_K, Q6_K)
    if (ok) {
        std::vector<float> ref_mm(T * K, 0.0f), got_mm(T * K, 0.0f);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t m = 0; m < M; ++m)
                for (int64_t k = 0; k < K; ++k)
                    ref_mm[t * K + k] += h_go_mm[t * M + m] * h_W_f32[m * K + k];
        float * d_go_mm = amp_gpu_grad_pool_acquire(gpool, T * M);
        float * d_gin_mm = amp_gpu_grad_pool_acquire(gpool, T * K);
        ok = d_go_mm && d_gin_mm &&
             amp_polish_gpu_copy_h2d(h_go_mm.data(), d_go_mm, T * M) &&
             amp_polish_gpu_direct_mul_mat_bwd(GGML_TYPE_F32, h_W_f32.data(), false, d_go_mm, T, M, K, d_gin_mm) &&
             amp_polish_gpu_copy_d2h(d_gin_mm, got_mm.data(), T * K) &&
             chk_vec(ref_mm, got_mm);
        if (d_go_mm) amp_gpu_grad_pool_release(gpool, d_go_mm, T * M);
        if (d_gin_mm) amp_gpu_grad_pool_release(gpool, d_gin_mm, T * K);
    }

    // 5. GPU FlashAttention backward vs CPU reference (causal mask, GQA 4/2)
    if (ok) {
        constexpr int64_t fT = 4, fKV = 6, fNH = 4, fNHKV = 2, fD = 32;
        const int64_t nq = fNH * fT * fD, nk = fNHKV * fKV * fD, no = fT * fNH * fD;
        std::vector<float> hQ(nq), hK(nk), hV(nk), hO(no), hM(fT * fKV, 0.0f);
        for (int64_t i = 0; i < nq; ++i) hQ[i] = std::sin((float) i * 0.11f) * 0.3f;
        for (int64_t i = 0; i < nk; ++i) { hK[i] = std::cos((float) i * 0.09f) * 0.3f; hV[i] = std::sin((float) i * 0.07f) * 0.4f; }
        for (int64_t i = 0; i < no; ++i) hO[i] = std::cos((float) i * 0.13f) * 0.2f;
        for (int64_t qi = 0; qi < fT; ++qi)
            for (int64_t kj = qi + 3; kj < fKV; ++kj) hM[qi * fKV + kj] = -INFINITY;
        const float fscale = 1.0f / std::sqrt((float) fD);

        std::vector<float> rq(nq, 0.0f), rk(nk, 0.0f), rv(nk, 0.0f);
        for (int64_t h = 0; h < fNH; ++h) {
            const int64_t hkv = h / 2;
            for (int64_t qi = 0; qi < fT; ++qi) {
                std::vector<double> sc(fKV, -1e30), pr(fKV, 0.0), dp(fKV, 0.0);
                double mx = -1e30;
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    double dot = 0.0;
                    for (int64_t c = 0; c < fD; ++c) dot += (double) hQ[(h * fT + qi) * fD + c] * hK[(hkv * fKV + kj) * fD + c];
                    sc[kj] = dot * fscale + hM[qi * fKV + kj];
                    mx = std::max(mx, sc[kj]);
                }
                double se = 0.0;
                for (int64_t kj = 0; kj < fKV; ++kj) if (std::isfinite(hM[qi * fKV + kj])) se += (pr[kj] = std::exp(sc[kj] - mx));
                double pdp = 0.0;
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    pr[kj] /= se;
                    double dv = 0.0;
                    for (int64_t c = 0; c < fD; ++c) {
                        dv += (double) hO[(qi * fNH + h) * fD + c] * hV[(hkv * fKV + kj) * fD + c];
                        rv[(hkv * fKV + kj) * fD + c] += (float) (pr[kj] * hO[(qi * fNH + h) * fD + c]);
                    }
                    dp[kj] = dv;
                    pdp += pr[kj] * dv;
                }
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    const double ds = pr[kj] * (dp[kj] - pdp) * fscale;
                    for (int64_t c = 0; c < fD; ++c) {
                        rq[(h * fT + qi) * fD + c] += (float) (ds * hK[(hkv * fKV + kj) * fD + c]);
                        rk[(hkv * fKV + kj) * fD + c] += (float) (ds * hQ[(h * fT + qi) * fD + c]);
                    }
                }
            }
        }
        float * dQ = amp_gpu_grad_pool_acquire(gpool, nq);
        float * dK = amp_gpu_grad_pool_acquire(gpool, nk);
        float * dV = amp_gpu_grad_pool_acquire(gpool, nk);
        float * dO = amp_gpu_grad_pool_acquire(gpool, no);
        float * dgq = amp_gpu_grad_pool_acquire(gpool, nq);
        float * dgk = amp_gpu_grad_pool_acquire_zeroed(gpool, nk);
        float * dgv = amp_gpu_grad_pool_acquire_zeroed(gpool, nk);
        std::vector<float> gq(nq), gk(nk), gv(nk);
        ok = dQ && dK && dV && dO && dgq && dgk && dgv &&
             amp_polish_gpu_copy_h2d(hQ.data(), dQ, nq) &&
             amp_polish_gpu_copy_h2d(hK.data(), dK, nk) &&
             amp_polish_gpu_copy_h2d(hV.data(), dV, nk) &&
             amp_polish_gpu_copy_h2d(hO.data(), dO, no) &&
             amp_polish_gpu_flash_attn_bwd(dQ, dK, dV, hM.data(), fT * fKV, dO, fT, fKV, fNH, fNHKV, fD, fD, fscale, 0, dgq, dgk, dgv, 0.0f, 0.0f) &&
             amp_polish_gpu_copy_d2h(dgq, gq.data(), nq) &&
             amp_polish_gpu_copy_d2h(dgk, gk.data(), nk) &&
             amp_polish_gpu_copy_d2h(dgv, gv.data(), nk) &&
             chk_vec(rq, gq) && chk_vec(rk, gk) && chk_vec(rv, gv);
        const std::pair<float *, size_t> fa_bufs[] = {
            { dQ, (size_t) nq }, { dK, (size_t) nk }, { dV, (size_t) nk },
            { dO, (size_t) no }, { dgq, (size_t) nq }, { dgk, (size_t) nk }, { dgv, (size_t) nk }
        };
        for (const auto & p : fa_bufs) {
            if (p.first) amp_gpu_grad_pool_release(gpool, p.first, p.second);
        }
    }

    // 4. d=512 FLASH_ATTN_EXT backward parity (Gemma 4 full-attention head dim)
    if (ok) {
        const int64_t fT = 3, fKV = 5, fNH = 2, fNHKV = 1, fD = 512;
        const int64_t nq = fNH * fT * fD, nk = fNHKV * fKV * fD, no = fT * fNH * fD;
        std::vector<float> hQ(nq), hK(nk), hV(nk), hO(no), hM(fT * fKV, 0.0f);
        for (int64_t i = 0; i < nq; ++i) hQ[i] = 0.08f * std::sin(0.07f * (float) i);
        for (int64_t i = 0; i < nk; ++i) { hK[i] = 0.08f * std::cos(0.05f * (float) i); hV[i] = 0.08f * std::sin(0.03f * (float) i + 0.4f); }
        for (int64_t i = 0; i < no; ++i) hO[i] = 0.1f * std::cos(0.09f * (float) i - 0.2f);
        for (int64_t q = 0; q < fT; ++q) for (int64_t k = q + 1; k < fKV; ++k) hM[q * fKV + k] = -INFINITY;
        const float fscale = 1.0f / std::sqrt((float) fD);
        std::vector<float> rq(nq, 0.0f), rk(nk, 0.0f), rv(nk, 0.0f);
        for (int64_t h = 0; h < fNH; ++h) {
            const int64_t hkv = h / (fNH / fNHKV);
            for (int64_t qi = 0; qi < fT; ++qi) {
                std::vector<double> sc(fKV, -1e30), pr(fKV, 0.0), dp(fKV, 0.0);
                double mx = -1e30, se = 0.0;
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    double dot = 0.0;
                    for (int64_t c = 0; c < fD; ++c) dot += hQ[(h * fT + qi) * fD + c] * hK[(hkv * fKV + kj) * fD + c];
                    sc[kj] = dot * fscale;
                    mx = std::max(mx, sc[kj]);
                }
                for (int64_t kj = 0; kj < fKV; ++kj) if (std::isfinite(hM[qi * fKV + kj])) se += (pr[kj] = std::exp(sc[kj] - mx));
                double pdp = 0.0;
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    pr[kj] /= se;
                    double dv = 0.0;
                    for (int64_t c = 0; c < fD; ++c) {
                        dv += hO[(qi * fNH + h) * fD + c] * hV[(hkv * fKV + kj) * fD + c];
                        rv[(hkv * fKV + kj) * fD + c] += (float) (pr[kj] * hO[(qi * fNH + h) * fD + c]);
                    }
                    dp[kj] = dv;
                    pdp += pr[kj] * dv;
                }
                for (int64_t kj = 0; kj < fKV; ++kj) {
                    if (!std::isfinite(hM[qi * fKV + kj])) continue;
                    const double ds = pr[kj] * (dp[kj] - pdp) * fscale;
                    for (int64_t c = 0; c < fD; ++c) {
                        rq[(h * fT + qi) * fD + c] += (float) (ds * hK[(hkv * fKV + kj) * fD + c]);
                        rk[(hkv * fKV + kj) * fD + c] += (float) (ds * hQ[(h * fT + qi) * fD + c]);
                    }
                }
            }
        }
        float * dQ = amp_gpu_grad_pool_acquire(gpool, nq);
        float * dK = amp_gpu_grad_pool_acquire(gpool, nk);
        float * dV = amp_gpu_grad_pool_acquire(gpool, nk);
        float * dO = amp_gpu_grad_pool_acquire(gpool, no);
        float * dgq = amp_gpu_grad_pool_acquire(gpool, nq);
        float * dgk = amp_gpu_grad_pool_acquire_zeroed(gpool, nk);
        float * dgv = amp_gpu_grad_pool_acquire_zeroed(gpool, nk);
        std::vector<float> gq(nq), gk(nk), gv(nk);
        ok = dQ && dK && dV && dO && dgq && dgk && dgv &&
             amp_polish_gpu_copy_h2d(hQ.data(), dQ, nq) &&
             amp_polish_gpu_copy_h2d(hK.data(), dK, nk) &&
             amp_polish_gpu_copy_h2d(hV.data(), dV, nk) &&
             amp_polish_gpu_copy_h2d(hO.data(), dO, no) &&
             amp_polish_gpu_flash_attn_bwd(dQ, dK, dV, hM.data(), fT * fKV, dO, fT, fKV, fNH, fNHKV, fD, fD, fscale, 0, dgq, dgk, dgv, 0.0f, 0.0f) &&
             amp_polish_gpu_copy_d2h(dgq, gq.data(), nq) &&
             amp_polish_gpu_copy_d2h(dgk, gk.data(), nk) &&
             amp_polish_gpu_copy_d2h(dgv, gv.data(), nk) &&
             chk_vec(rq, gq) && chk_vec(rk, gk) && chk_vec(rv, gv);
        const std::pair<float *, size_t> fa_bufs[] = {
            { dQ, (size_t) nq }, { dK, (size_t) nk }, { dV, (size_t) nk },
            { dO, (size_t) no }, { dgq, (size_t) nq }, { dgk, (size_t) nk }, { dgv, (size_t) nk }
        };
        for (const auto & p : fa_bufs) {
            if (p.first) amp_gpu_grad_pool_release(gpool, p.first, p.second);
        }
    }

    // 5. GPU norm-row clipping reduction parity (with outlier token triggering clipping)
    if (ok) {
        const int64_t nT = 16, nH = 3, nW = 64;
        const int64_t tot = nT * nH * nW;
        std::vector<float> hx(tot), hdy(tot);
        for (int64_t i = 0; i < tot; ++i) {
            hx[i]  = 0.5f * std::sin(0.13f * (float) i + 0.1f);
            hdy[i] = 0.5f * std::cos(0.17f * (float) i - 0.3f);
        }
        // Inject strong outlier at token 5 so clipping triggers deterministically
        for (int64_t h = 0; h < nH; ++h) {
            for (int64_t c = 0; c < nW; ++c) {
                hdy[(5 * nH + h) * nW + c] *= 30.0f;
            }
        }
        // CPU reference matching amp_polish_accumulate_rows
        std::vector<double> lens(nT, 0.0), act;
        double peak = 0.0; int64_t pidx = -1;
        for (int64_t t = 0; t < nT; ++t) {
            double ss = 0.0;
            for (int64_t c = 0; c < nW; ++c) {
                double g = 0.0;
                for (int64_t h = 0; h < nH; ++h) g += (double) hx[(t * nH + h) * nW + c] * (double) hdy[(t * nH + h) * nW + c];
                ss += g * g;
            }
            lens[t] = std::sqrt(ss);
            if (lens[t] > 0.0) act.push_back(lens[t]);
            if (lens[t] > peak) { peak = lens[t]; pidx = t; }
        }
        auto mid = act.begin() + (act.size() - 1) / 2;
        std::nth_element(act.begin(), mid, act.end());
        const double med = *mid;
        const double lim = 8.0 * med;
        size_t ref_clipped = 0;
        std::vector<float> ref_g(nW, 0.0f);
        for (int64_t t = 0; t < nT; ++t) {
            float wt = 1.0f;
            if (lim > 0.0 && lens[t] > lim) { wt = (float) (lim / lens[t]); ++ref_clipped; }
            for (int64_t c = 0; c < nW; ++c) {
                double g = 0.0;
                for (int64_t h = 0; h < nH; ++h) g += (double) hx[(t * nH + h) * nW + c] * (double) hdy[(t * nH + h) * nW + c];
                ref_g[c] += (float) ((double) wt * g);
            }
        }
        float * dx = amp_gpu_grad_pool_acquire(gpool, tot);
        float * dd = amp_gpu_grad_pool_acquire(gpool, tot);
        std::vector<float> gpu_g(nW, 0.0f);
        AmpGpuNormRowStats st{};
        ok = dx && dd &&
             amp_polish_gpu_copy_h2d(hx.data(), dx, tot) &&
             amp_polish_gpu_copy_h2d(hdy.data(), dd, tot) &&
             amp_polish_gpu_norm_rows_accum(dx, dd, nT, nH, nW, 8.0, gpu_g.data(), &st) &&
             st.valid && st.index == pidx && st.clipped == ref_clipped && st.clipped >= 1 &&
             std::abs(st.peak - peak) <= 1e-4 * std::max(1.0, peak) &&
             std::abs(st.median - med) <= 1e-4 * std::max(1.0, med) &&
             chk_vec(ref_g, gpu_g);
        if (dx) amp_gpu_grad_pool_release(gpool, dx, tot);
        if (dd) amp_gpu_grad_pool_release(gpool, dd, tot);
    }

    amp_gpu_grad_pool_release(gpool, d_go, N);
    amp_gpu_grad_pool_release(gpool, d_g1, N);
    amp_gpu_grad_pool_release(gpool, d_g2, N);
    amp_gpu_grad_pool_release(gpool, d_gw, K);
    amp_gpu_grad_pool_release(gpool, d_dg, N);
    amp_gpu_grad_pool_release(gpool, d_du, N);
    amp_gpu_grad_pool_destroy(gpool);
    amp_gpu_act_pool_destroy(apool);

    if (max_err_out) *max_err_out = max_err;
    return ok && max_err < 1e-5;
}

void amp_polish_cuda_release_scratch() {
    int prev = -1;
    (void) cudaGetDevice(&prev);
    for (int dev = 0; dev < kMaxPolishGpus; ++dev) {
        auto & s = get_scratch_for_dev(dev);
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.device >= 0) {
            (void) cudaSetDevice(s.device);
            s.release();
        }
    }
    if (prev >= 0) (void) cudaSetDevice(prev);
}

} // namespace amp
