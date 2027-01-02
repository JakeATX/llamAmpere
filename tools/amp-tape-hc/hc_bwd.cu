#include "amp_tape_hc.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

static constexpr int HC_THREADS = 256;
static constexpr int HC_WARPS   = HC_THREADS / 32; // 8
static constexpr size_t HC_MAX_STATIC_SMEM_BYTES = 48u * 1024u;

static constexpr int COMB_HC         = 4;
static constexpr int COMB_OFFSET     = 2 * COMB_HC;            // 8
static constexpr int COMB_MIX_DIM    = (2 + COMB_HC) * COMB_HC; // 24
static constexpr int COMB_MAT_ELEMS  = COMB_HC * COMB_HC;      // 16
static constexpr int COMB_SMEM_BYTES = 40 * 1024;              // 40 KiB fits default 48 KiB SMEM on sm_80/86/89
static constexpr int COMB_MAX_N_ITER = COMB_SMEM_BYTES / (2 * COMB_MAT_ELEMS * (int) sizeof(float) * 2); // 160

static constexpr int HC_MAX_SUPPORTED = 16;

// Safe signed 64-bit multiplication.
static bool safe_mul_i64(int64_t a, int64_t b, int64_t & out) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) return false;
    out = a * b;
    return true;
}

static bool safe_add_i64(int64_t a, int64_t b, int64_t & out) {
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() - b) return false;
    out = a + b;
    return true;
}

static bool safe_bytes_f32(int64_t nel, size_t & out_bytes) {
    if (nel < 0) return false;
    const uint64_t unel = (uint64_t) nel;
    if (unel > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
    out_bytes = (size_t) (unel * sizeof(float));
    return true;
}

struct ptr_range {
    uintptr_t lo;
    uintptr_t hi; // exclusive
    bool      is_out;
};

static bool check_no_output_aliasing(const ptr_range * ranges, int n) {
    for (int i = 0; i < n; ++i) {
        if (ranges[i].lo == 0 || ranges[i].lo == ranges[i].hi) continue;
        if (ranges[i].hi < ranges[i].lo) return false; // address wrap
        for (int j = i + 1; j < n; ++j) {
            if (ranges[j].lo == 0 || ranges[j].lo == ranges[j].hi) continue;
            if (!ranges[i].is_out && !ranges[j].is_out) continue; // input-input sharing is allowed
            if (ranges[i].lo < ranges[j].hi && ranges[j].lo < ranges[i].hi) {
                return false;
            }
        }
    }
    return true;
}

static ptr_range make_range(const void * p, int64_t nel, bool is_out, bool & ok) {
    if (p == nullptr) return { 0, 0, is_out };
    size_t bytes = 0;
    if (!safe_bytes_f32(nel, bytes)) {
        ok = false;
        return { 0, 0, is_out };
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    if (bytes > std::numeric_limits<uintptr_t>::max() - lo) {
        ok = false;
        return { 0, 0, is_out };
    }
    return { lo, lo + bytes, is_out };
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// Requires all 256 threads in CTA to call uniformly.
__device__ __forceinline__ float block_reduce_sum(float v, float * warp_smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float ws = (lane < HC_WARPS) ? warp_smem[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, mask);
        }
        if (lane == 0) warp_smem[0] = ws;
    }
    __syncthreads();
    const float res = warp_smem[0];
    __syncthreads(); // prevent next call from overwriting warp_smem[0] before all warps read it
    return res;
}

__device__ __forceinline__ float hc_clamp_40(float x) {
    // Preserve NaN to match std::clamp(x, -40.0f, 40.0f); fminf/fmaxf swallow NaN.
    return x < -40.0f ? -40.0f : (x > 40.0f ? 40.0f : x);
}

__device__ __forceinline__ float hc_sigmoid_clamped(float x) {
    return 1.0f / (1.0f + expf(-hc_clamp_40(x)));
}

// Matches amp_yaqa.cpp:1303 silu_deriv_f exactly (clamps only inside exp).
__device__ __forceinline__ float hc_silu_deriv_f(float x) {
    const float s = hc_sigmoid_clamped(x);
    return s * (1.0f + x * (1.0f - s));
}

static bool cuda_ok(cudaError_t err) {
    return err == cudaSuccess;
}

// ============================================================================
// 1. DSV4_HC_PRE backward
//    1 CTA per token, 256 threads, FP32, no in-place writes.
// ============================================================================

template <bool GATED>
__global__ void __launch_bounds__(HC_THREADS) k_hc_pre_bwd(
        const float * __restrict__ x,
        const float * __restrict__ w,
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gw,
        int64_t n_embd,
        int64_t hc,
        float   scale) {
    __shared__ float warp_smem[HC_WARPS];
    const int64_t it = (int64_t) blockIdx.x;
    const int tid    = (int) threadIdx.x;
    const float * got = g_out + it * n_embd;

    for (int64_t ih = 0; ih < hc; ++ih) {
        const int64_t x_off = (it * hc + ih) * n_embd;
        const float * xr  = x + x_off;
        float       * gxr = gx + x_off;

        if constexpr (GATED) {
            const float * wr  = w + x_off;
            float       * gwr = gw + x_off;
            for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
                const float gos = got[i0] * scale;
                const float s   = hc_sigmoid_clamped(wr[i0]);
                gxr[i0] = gos * s;
                gwr[i0] = gos * xr[i0] * s * (1.0f - s);
            }
        } else {
            const int64_t w_idx = it * hc + ih;
            const float   w_val = w[w_idx];
            float dw_acc = 0.0f;
            for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
                const float gos = got[i0] * scale;
                gxr[i0] = gos * w_val;
                dw_acc += gos * xr[i0];
            }
            const float dw_sum = block_reduce_sum(dw_acc, warp_smem);
            if (tid == 0) {
                gw[w_idx] = dw_sum;
            }
        }
    }
}

// ============================================================================
// 2. DSV4_HC_POST backward
//    1 CTA per token, 256 threads, FP32, no in-place writes.
// ============================================================================

__global__ void __launch_bounds__(HC_THREADS) k_hc_post_bwd_nocomb(
        const float * __restrict__ x,
        const float * __restrict__ post,
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gres,
        float       * __restrict__ gpost,
        int64_t n_embd,
        int64_t hc) {
    __shared__ float warp_smem[HC_WARPS];
    const int64_t it = (int64_t) blockIdx.x;
    const int tid    = (int) threadIdx.x;
    const float * xt = x + it * n_embd;
    float       * gxt = gx + it * n_embd;

    // Copy g_out -> gres, accumulate gpost per stream, accumulate gx across streams.
    for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
        float gx_acc = 0.0f;
        for (int64_t idst = 0; idst < hc; ++idst) {
            const int64_t off = (it * hc + idst) * n_embd + i0;
            const float   go  = g_out[off];
            gres[off] = go;
            gx_acc += go * post[it * hc + idst];
        }
        gxt[i0] = gx_acc;
    }

    for (int64_t idst = 0; idst < hc; ++idst) {
        const float * go_r = g_out + (it * hc + idst) * n_embd;
        float dp = 0.0f;
        for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
            dp += go_r[i0] * xt[i0];
        }
        const float dp_sum = block_reduce_sum(dp, warp_smem);
        if (tid == 0) {
            gpost[it * hc + idst] = dp_sum;
        }
    }
}

__global__ void __launch_bounds__(HC_THREADS) k_hc_post_bwd_comb_hc4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gres,
        float       * __restrict__ gpost,
        float       * __restrict__ gcomb,
        int64_t n_embd) {
    constexpr int HC = 4;
    __shared__ float post_s[HC];
    __shared__ float comb_s[HC * HC];
    __shared__ float warp_smem[HC_WARPS];

    const int64_t it = (int64_t) blockIdx.x;
    const int tid    = (int) threadIdx.x;

    if (tid < HC) {
        post_s[tid] = post[it * HC + tid];
    }
    if (tid < HC * HC) {
        comb_s[tid] = comb[it * HC * HC + tid];
    }
    __syncthreads();

    const float * xt  = x + it * n_embd;
    const float * rt  = residual + it * HC * n_embd;
    const float * got = g_out + it * HC * n_embd;
    float       * gxt = gx + it * n_embd;
    float       * grt = gres + it * HC * n_embd;

    float dp[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dc[HC][HC];
    #pragma unroll
    for (int isrc = 0; isrc < HC; ++isrc) {
        #pragma unroll
        for (int idst = 0; idst < HC; ++idst) {
            dc[isrc][idst] = 0.0f;
        }
    }

    for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
        const float xv = xt[i0];
        float go[HC];
        float rv[HC];
        #pragma unroll
        for (int h = 0; h < HC; ++h) {
            go[h] = got[h * n_embd + i0];
            rv[h] = rt[h * n_embd + i0];
        }

        float gx_acc = 0.0f;
        #pragma unroll
        for (int idst = 0; idst < HC; ++idst) {
            gx_acc   += go[idst] * post_s[idst];
            dp[idst] += go[idst] * xv;
        }
        gxt[i0] = gx_acc;

        #pragma unroll
        for (int isrc = 0; isrc < HC; ++isrc) {
            float gr_acc = 0.0f;
            #pragma unroll
            for (int idst = 0; idst < HC; ++idst) {
                gr_acc += go[idst] * comb_s[isrc * HC + idst];
                dc[isrc][idst] += go[idst] * rv[isrc];
            }
            grt[isrc * n_embd + i0] = gr_acc;
        }
    }

    #pragma unroll
    for (int idst = 0; idst < HC; ++idst) {
        const float dp_sum = block_reduce_sum(dp[idst], warp_smem);
        if (tid == 0) gpost[it * HC + idst] = dp_sum;
    }
    #pragma unroll
    for (int isrc = 0; isrc < HC; ++isrc) {
        #pragma unroll
        for (int idst = 0; idst < HC; ++idst) {
            const float dc_sum = block_reduce_sum(dc[isrc][idst], warp_smem);
            if (tid == 0) gcomb[(it * HC + isrc) * HC + idst] = dc_sum;
        }
    }
}

__global__ void __launch_bounds__(HC_THREADS) k_hc_post_bwd_comb_gen(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ comb,
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gres,
        float       * __restrict__ gpost,
        float       * __restrict__ gcomb,
        int64_t n_embd,
        int64_t hc) {
    __shared__ float warp_smem[HC_WARPS];
    const int64_t it = (int64_t) blockIdx.x;
    const int tid    = (int) threadIdx.x;
    const float * xt  = x + it * n_embd;
    const float * rt  = residual + it * hc * n_embd;
    const float * got = g_out + it * hc * n_embd;
    float       * gxt = gx + it * n_embd;
    float       * grt = gres + it * hc * n_embd;

    for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
        float gx_acc = 0.0f;
        for (int64_t idst = 0; idst < hc; ++idst) {
            gx_acc += got[idst * n_embd + i0] * post[it * hc + idst];
        }
        gxt[i0] = gx_acc;

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float gr_acc = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                gr_acc += got[idst * n_embd + i0] * comb[(it * hc + isrc) * hc + idst];
            }
            grt[isrc * n_embd + i0] = gr_acc;
        }
    }

    for (int64_t idst = 0; idst < hc; ++idst) {
        const float * go_r = got + idst * n_embd;
        float dp = 0.0f;
        for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
            dp += go_r[i0] * xt[i0];
        }
        const float dp_sum = block_reduce_sum(dp, warp_smem);
        if (tid == 0) gpost[it * hc + idst] = dp_sum;
    }

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        const float * r_r = rt + isrc * n_embd;
        for (int64_t idst = 0; idst < hc; ++idst) {
            const float * go_r = got + idst * n_embd;
            float dc = 0.0f;
            for (int64_t i0 = tid; i0 < n_embd; i0 += HC_THREADS) {
                dc += go_r[i0] * r_r[i0];
            }
            const float dc_sum = block_reduce_sum(dc, warp_smem);
            if (tid == 0) gcomb[(it * hc + isrc) * hc + idst] = dc_sum;
        }
    }
}

// ============================================================================
// 3. DSV4_HC_COMB backward (4x4 Sinkhorn, hc == 4, hc_mix_dim == 24)
//    1 CTA per token slab (2 * n_warps_active tokens), 256 threads, FP32.
//    16 threads (half-warp) hold one 4x4 matrix; row xor masks 1,2; col xor masks 4,8.
//    History lives in shared memory so dynamic stage indexing has 0 register spills.
// ============================================================================

__device__ __forceinline__ float shfl_row_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float shfl_row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float shfl_col_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
}

__global__ void __launch_bounds__(HC_THREADS) k_hc_comb_bwd(
        const float * __restrict__ mixes,
        const float * __restrict__ scale,
        const float * __restrict__ base,
        const float * __restrict__ g_out,
        float       * __restrict__ gmix,
        float       * __restrict__ gscale, // nullable
        float       * __restrict__ gbase,  // nullable
        int64_t T,
        float   eps,
        int32_t n_iter,
        int     n_warps_active) {
    // Dynamically allocated: n_warps_active * 2 * (2 * n_iter) * 16 floats.
    extern __shared__ float hist_smem[];
    __shared__ float gscale_cta[HC_WARPS];
    __shared__ float gbase_cta[COMB_MAT_ELEMS];

    const int tid       = (int) threadIdx.x;
    const int wid       = tid >> 5;
    const int lane      = tid & 31;
    const int tok_in_w  = lane >> 4; // 0 or 1
    const int elem_id   = lane & 15; // 0..15 (isrc = elem_id / 4, idst = elem_id % 4)
    const int tok_local = wid * 2 + tok_in_w;

    if (tid < HC_WARPS) gscale_cta[tid] = 0.0f;
    if (tid < COMB_MAT_ELEMS) gbase_cta[tid] = 0.0f;
    __syncthreads();

    const int tokens_per_cta = n_warps_active * 2;
    const int64_t it = (int64_t) blockIdx.x * (int64_t) tokens_per_cta + (int64_t) tok_local;
    const bool valid = (wid < n_warps_active) && (it < T);

    const int n_stages = 2 * (int) n_iter;

    if (wid < n_warps_active) {
        // Per-token slice in shared memory: [n_stages, 16]
        float * hist = hist_smem + (size_t) tok_local * (size_t) (n_stages * COMB_MAT_ELEMS);

        const float scale_comb = scale[2];
        const float bval       = base[COMB_OFFSET + elem_id];
        const float mval       = valid ? mixes[it * COMB_MIX_DIM + COMB_OFFSET + elem_id] : 0.0f;
        const float v          = mval * scale_comb + bval;

        // Forward: row softmax (idst = 0..3 -> xor masks 1,2)
        const float mx   = shfl_row_max(v);
        const float ex   = expf(v - mx);
        const float se   = shfl_row_sum(ex);
        const float p_sm = ex * (1.0f / se);
        float m          = p_sm + eps;
        hist[0 * COMB_MAT_ELEMS + elem_id] = m;

        // Stage 1: col norm (isrc = 0..3 -> xor masks 4,8)
        {
            const float s = shfl_col_sum(m) + eps;
            m *= (1.0f / s);
            hist[1 * COMB_MAT_ELEMS + elem_id] = m;
        }

        int st_idx = 1;
        #pragma unroll 1
        for (int32_t i = 1; i < n_iter; ++i) {
            // Row norm
            {
                const float s = shfl_row_sum(m) + eps;
                m *= (1.0f / s);
                ++st_idx;
                hist[st_idx * COMB_MAT_ELEMS + elem_id] = m;
            }
            // Col norm
            {
                const float s = shfl_col_sum(m) + eps;
                m *= (1.0f / s);
                ++st_idx;
                hist[st_idx * COMB_MAT_ELEMS + elem_id] = m;
            }
        }

        // Backward through Sinkhorn stages
        float g = valid ? g_out[it * COMB_MAT_ELEMS + elem_id] : 0.0f;
        int cur = n_stages - 1;

        #pragma unroll 1
        for (int32_t i = n_iter - 1; i >= 1; --i) {
            // norm_cols_bwd(hist[cur - 1], hist[cur], g)
            {
                const float prev   = hist[(cur - 1) * COMB_MAT_ELEMS + elem_id];
                const float post_m = hist[cur * COMB_MAT_ELEMS + elem_id];
                const float sum    = shfl_col_sum(prev) + eps;
                const float dot    = shfl_col_sum(g * post_m);
                g = (g - dot) * (1.0f / sum);
                --cur;
            }
            // norm_rows_bwd(hist[cur - 1], hist[cur], g)
            {
                const float prev   = hist[(cur - 1) * COMB_MAT_ELEMS + elem_id];
                const float post_m = hist[cur * COMB_MAT_ELEMS + elem_id];
                const float sum    = shfl_row_sum(prev) + eps;
                const float dot    = shfl_row_sum(g * post_m);
                g = (g - dot) * (1.0f / sum);
                --cur;
            }
        }
        // Final norm_cols_bwd(hist[0], hist[1], g)
        {
            const float prev   = hist[0 * COMB_MAT_ELEMS + elem_id];
            const float post_m = hist[1 * COMB_MAT_ELEMS + elem_id];
            const float sum    = shfl_col_sum(prev) + eps;
            const float dot    = shfl_col_sum(g * post_m);
            g = (g - dot) * (1.0f / sum);
        }

        // Softmax VJP through C_0 = p_sm + eps
        const float sm_dot = shfl_row_sum(p_sm * g);
        const float dv     = p_sm * (g - sm_dot);

        if (valid) {
            gmix[it * COMB_MIX_DIM + COMB_OFFSET + elem_id] = dv * scale_comb;
            if (elem_id < COMB_OFFSET) {
                gmix[it * COMB_MIX_DIM + elem_id] = 0.0f;
            }
        }

        // Accumulate gscale[2] within warp (across valid elements of both tokens)
        if (gscale != nullptr) {
            float ds = valid ? (dv * mval) : 0.0f;
            ds = warp_reduce_sum(ds);
            if (lane == 0) gscale_cta[wid] = ds;
        }
        // Accumulate gbase[COMB_OFFSET + elem_id] across CTA
        if (gbase != nullptr && valid) {
            atomicAdd(&gbase_cta[elem_id], dv);
        }
    }

    __syncthreads();

    if (gscale != nullptr && tid == 0) {
        float ds_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < HC_WARPS; ++w) ds_tot += gscale_cta[w];
        atomicAdd(&gscale[2], ds_tot);
    }
    if (gbase != nullptr && tid < COMB_MAT_ELEMS) {
        atomicAdd(&gbase[COMB_OFFSET + tid], gbase_cta[tid]);
    }
}

// ============================================================================
// 4. DSV4_HC_DOWN backward
//    1 CTA per token, 256 threads, FP32, no in-place writes.
//    Dynamic SMEM layout:
//      r_s[hc], coef_r[hc], d_r[hc], gz_d[R], gz_i[hc_inj], warp_smem[8]
// ============================================================================

template <int HC_FIXED> // 4 for fast unrolled path, 0 for general runtime hc
__global__ void __launch_bounds__(HC_THREADS) k_hc_down_bwd(
        const float * __restrict__ x,
        const float * __restrict__ w_norm,
        const float * __restrict__ w_down,
        const float * __restrict__ w_inject,    // nullable iff hc_inj == 0
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gwn,
        float       * __restrict__ gwd,         // nullable
        float       * __restrict__ gwi,         // nullable
        float       * __restrict__ x_norm_hook, // nullable
        float       * __restrict__ gz_d_hook,   // nullable
        float       * __restrict__ gz_i_hook,   // nullable
        int64_t n_embd,
        int64_t hc_rt,
        int64_t T,
        int64_t R,
        int32_t hc_inj,
        float   eps,
        float   lo_scale,
        float   inj_scale) {
    extern __shared__ float smem[];
    const int hc = (HC_FIXED > 0) ? HC_FIXED : (int) hc_rt;
    float * r_s       = smem;
    float * coef_r    = r_s + hc;
    float * d_r       = coef_r + hc;
    float * gz_d      = d_r + hc;
    float * gz_i      = gz_d + R;
    float * warp_smem = gz_i + hc_inj;

    const int64_t it  = (int64_t) blockIdx.x;
    const int tid     = (int) threadIdx.x;
    const int64_t hc_dim = (int64_t) hc * n_embd;

    // Pass 1: RMS inv-norm r_s[s], initialize d_r[s], optionally write x_norm_hook.
    for (int s = 0; s < hc; ++s) {
        const float * xr = x + (it * hc + s) * n_embd;
        const float * gr = w_norm + (int64_t) s * n_embd;
        float s2 = 0.0f;
        for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
            const float xv = xr[i];
            s2 += xv * xv;
        }
        const float s2_tot = block_reduce_sum(s2, warp_smem);
        const float rs     = 1.0f / sqrtf(s2_tot / (float) n_embd + eps);
        if (tid == 0) {
            r_s[s] = rs;
            d_r[s] = g_out[(R + (int64_t) hc_inj) * T + it * hc + s];
        }
        if (x_norm_hook != nullptr) {
            float * xh = x_norm_hook + (it * hc + s) * n_embd;
            for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
                xh[i] = rs * (xr[i] * gr[i]);
            }
        }
    }
    __syncthreads();

    // Pass 2: down projection rows k = 0..R-1 -> gz_d[k] and accumulate d_r[s].
    for (int64_t k = 0; k < R; ++k) {
        const float * wr = w_down + k * hc_dim;
        if constexpr (HC_FIXED == 4) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float us = x[(it * 4 + s) * n_embd + i] * w_norm[(int64_t) s * n_embd + i];
                    acc[s] += wr[(int64_t) s * n_embd + i] * us;
                }
            }
            float z[4];
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                z[s] = block_reduce_sum(acc[s], warp_smem);
                total += r_s[s] * z[s];
            }
            if (tid == 0) {
                const float v  = lo_scale * total;
                const float gd = g_out[it * R + k] * hc_silu_deriv_f(v) * lo_scale;
                gz_d[k] = gd;
                if (gz_d_hook != nullptr) gz_d_hook[it * R + k] = gd;
                #pragma unroll
                for (int s = 0; s < 4; ++s) d_r[s] += gd * z[s];
            }
        } else {
            float total = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const float * xr = x + (it * hc + s) * n_embd;
                const float * gr = w_norm + (int64_t) s * n_embd;
                const float * ws = wr + (int64_t) s * n_embd;
                float acc = 0.0f;
                for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
                    acc += ws[i] * (xr[i] * gr[i]);
                }
                const float zs = block_reduce_sum(acc, warp_smem);
                if (tid == 0) {
                    // Temporarily stash z_s in coef_r[s] before coef_r is computed.
                    coef_r[s] = zs;
                }
                total += r_s[s] * zs;
            }
            if (tid == 0) {
                const float v  = lo_scale * total;
                const float gd = g_out[it * R + k] * hc_silu_deriv_f(v) * lo_scale;
                gz_d[k] = gd;
                if (gz_d_hook != nullptr) gz_d_hook[it * R + k] = gd;
                for (int s = 0; s < hc; ++s) d_r[s] += gd * coef_r[s];
            }
        }
    }

    // Pass 3: inject projection rows kr = 0..hc_inj-1 -> gz_i[kr] and accumulate d_r[s].
    for (int32_t kr = 0; kr < hc_inj; ++kr) {
        const float * wr = w_inject + (int64_t) kr * hc_dim;
        if constexpr (HC_FIXED == 4) {
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float us = x[(it * 4 + s) * n_embd + i] * w_norm[(int64_t) s * n_embd + i];
                    acc[s] += wr[(int64_t) s * n_embd + i] * us;
                }
            }
            float z[4];
            float total = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                z[s] = block_reduce_sum(acc[s], warp_smem);
                total += r_s[s] * z[s];
            }
            if (tid == 0) {
                const float sig = hc_sigmoid_clamped(inj_scale * total);
                const float gi  = g_out[R * T + it * hc_inj + kr] * (2.0f * sig * (1.0f - sig)) * inj_scale;
                gz_i[kr] = gi;
                if (gz_i_hook != nullptr) gz_i_hook[it * hc_inj + kr] = gi;
                #pragma unroll
                for (int s = 0; s < 4; ++s) d_r[s] += gi * z[s];
            }
        } else {
            float total = 0.0f;
            for (int s = 0; s < hc; ++s) {
                const float * xr = x + (it * hc + s) * n_embd;
                const float * gr = w_norm + (int64_t) s * n_embd;
                const float * ws = wr + (int64_t) s * n_embd;
                float acc = 0.0f;
                for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
                    acc += ws[i] * (xr[i] * gr[i]);
                }
                const float zs = block_reduce_sum(acc, warp_smem);
                if (tid == 0) {
                    coef_r[s] = zs;
                }
                total += r_s[s] * zs;
            }
            if (tid == 0) {
                const float sig = hc_sigmoid_clamped(inj_scale * total);
                const float gi  = g_out[R * T + it * hc_inj + kr] * (2.0f * sig * (1.0f - sig)) * inj_scale;
                gz_i[kr] = gi;
                if (gz_i_hook != nullptr) gz_i_hook[it * hc_inj + kr] = gi;
                for (int s = 0; s < hc; ++s) d_r[s] += gi * coef_r[s];
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        for (int s = 0; s < hc; ++s) {
            const float rv = r_s[s];
            coef_r[s] = -d_r[s] * rv * rv * rv / (float) n_embd;
        }
    }
    __syncthreads();

    // Pass 4: gx, gwn, and optional gwd/gwi.
    for (int s = 0; s < hc; ++s) {
        const float rval  = r_s[s];
        const float co    = coef_r[s];
        const float * xr  = x + (it * hc + s) * n_embd;
        const float * gnr = w_norm + (int64_t) s * n_embd;
        float       * gxr = gx + (it * hc + s) * n_embd;
        float       * gnr_out = gwn + (int64_t) s * n_embd;
        const int64_t col_base = (int64_t) s * n_embd;

        for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
            const float xval  = xr[i];
            const float gnval = gnr[i];
            const float uval  = xval * gnval;
            const float ru    = rval * uval;
            float du = 0.0f;

            for (int64_t k = 0; k < R; ++k) {
                const float gzd = gz_d[k];
                const int64_t w_idx = k * hc_dim + col_base + i;
                du += gzd * w_down[w_idx];
                if (gwd != nullptr) {
                    atomicAdd(&gwd[w_idx], gzd * ru);
                }
            }
            for (int32_t kr = 0; kr < hc_inj; ++kr) {
                const float gzi = gz_i[kr];
                const int64_t w_idx = (int64_t) kr * hc_dim + col_base + i;
                du += gzi * w_inject[w_idx];
                if (gwi != nullptr) {
                    atomicAdd(&gwi[w_idx], gzi * ru);
                }
            }

            du *= rval;
            gxr[i] = co * xval + du * gnval;
            atomicAdd(&gnr_out[i], du * xval);
        }
    }
}

// ============================================================================
// 5. DSV4_HC_UP backward
//    1 CTA per token, 256 threads, FP32, no in-place writes.
//    Dynamic SMEM layout: act[R], g_at[R], warp_smem[8]
// ============================================================================

__global__ void __launch_bounds__(HC_THREADS) k_hc_up_bwd(
        const float * __restrict__ x,
        const float * __restrict__ w_norm,
        const float * __restrict__ dn,
        const float * __restrict__ w_up,
        const float * __restrict__ g_out,
        float       * __restrict__ gx,
        float       * __restrict__ gwn,
        float       * __restrict__ gdn,
        float       * __restrict__ gwup,      // nullable
        float       * __restrict__ g_up_hook, // nullable
        int64_t n_embd,
        int64_t hc,
        int64_t T,
        int64_t R,
        int32_t hc_inj,
        float   out_scale) {
    extern __shared__ float smem[];
    float * act_s     = smem;
    float * gat_s     = act_s + R;
    float * warp_smem = gat_s + R;

    const int64_t it = (int64_t) blockIdx.x;
    const int tid    = (int) threadIdx.x;
    const int64_t hc_dim = hc * n_embd;

    const float * act_g = dn + it * R;
    const float * r_g   = dn + (R + (int64_t) hc_inj) * T + it * hc;
    const float * got   = g_out + it * n_embd;

    for (int64_t k = tid; k < R; k += HC_THREADS) {
        act_s[k] = act_g[k];
        gat_s[k] = 0.0f;
    }
    // Zero the inject slice of gdn for this token.
    for (int64_t kr = tid; kr < (int64_t) hc_inj; kr += HC_THREADS) {
        gdn[R * T + it * (int64_t) hc_inj + kr] = 0.0f;
    }
    __syncthreads();

    for (int64_t s = 0; s < hc; ++s) {
        const float rs = r_g[s];
        const float * xr  = x + (it * hc + s) * n_embd;
        const float * gnr = w_norm + s * n_embd;
        float       * gxr = gx + (it * hc + s) * n_embd;
        float       * gwn_r = gwn + s * n_embd;
        float dr_acc = 0.0f;

        for (int64_t i = tid; i < n_embd; i += HC_THREADS) {
            const int64_t row_idx = s * n_embd + i;
            const float * wr = w_up + row_idx * R;
            float g = 0.0f;
            for (int64_t k = 0; k < R; ++k) {
                g += wr[k] * act_s[k];
            }
            const float sig    = hc_sigmoid_clamped(g);
            const float go     = got[i] * out_scale;
            const float xval   = xr[i];
            const float gnval  = gnr[i];
            const float xn_val = xval * rs * gnval;
            const float dxn    = go * sig;

            gxr[i] = dxn * rs * gnval;
            atomicAdd(&gwn_r[i], dxn * xval * rs);
            dr_acc += dxn * xval * gnval;

            const float dg = go * xn_val * sig * (1.0f - sig);
            if (g_up_hook != nullptr) {
                g_up_hook[it * hc_dim + row_idx] = dg;
            }
            for (int64_t k = 0; k < R; ++k) {
                atomicAdd(&gat_s[k], dg * wr[k]);
                if (gwup != nullptr) {
                    atomicAdd(&gwup[row_idx * R + k], dg * act_s[k]);
                }
            }
        }

        const float dr_sum = block_reduce_sum(dr_acc, warp_smem);
        if (tid == 0) {
            gdn[(R + (int64_t) hc_inj) * T + it * hc + s] = dr_sum;
        }
    }

    __syncthreads();
    float * gat_out = gdn + it * R;
    for (int64_t k = tid; k < R; k += HC_THREADS) {
        gat_out[k] = gat_s[k];
    }
}

} // namespace

// ============================================================================
// Public host API
// ============================================================================

const char * amp_tape_hc_status_str(amp_tape_hc_status s) {
    switch (s) {
        case AMP_TAPE_HC_OK:          return "OK";
        case AMP_TAPE_HC_UNSUPPORTED: return "UNSUPPORTED";
        case AMP_TAPE_HC_INVALID_ARG: return "INVALID_ARG";
        case AMP_TAPE_HC_CUDA_ERROR:  return "CUDA_ERROR";
        default:                      return "UNKNOWN";
    }
}

amp_tape_hc_status amp_hc_pre_bwd_cuda(const amp_hc_pre_args & a, cudaStream_t stream) {
    if (a.n_embd <= 0 || a.hc <= 0 || a.T <= 0) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.T > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.x_ne3 != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.out_ne[0] != a.n_embd || a.out_ne[1] != a.T || a.out_ne[2] != 1 || a.out_ne[3] != 1) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (!std::isfinite(a.scale)) return AMP_TAPE_HC_UNSUPPORTED;

    const bool gated = (a.gated != 0);
    if (gated) {
        if (a.w_ne[0] != a.n_embd || a.w_ne[1] != a.hc || a.w_ne[2] != a.T || a.w_ne[3] != 1) {
            return AMP_TAPE_HC_UNSUPPORTED;
        }
    } else {
        if (a.w_ne[0] != a.hc || a.w_ne[1] != a.T || a.w_ne[2] != 1 || a.w_ne[3] != 1) {
            return AMP_TAPE_HC_UNSUPPORTED;
        }
    }

    if (!a.x || !a.w || !a.g_out || !a.gx || !a.gw) return AMP_TAPE_HC_INVALID_ARG;

    int64_t x_hc = 0, x_nel = 0, out_nel = 0, w_nel = 0;
    if (!safe_mul_i64(a.n_embd, a.hc, x_hc) ||
        !safe_mul_i64(x_hc, a.T, x_nel) ||
        !safe_mul_i64(a.n_embd, a.T, out_nel)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    w_nel = gated ? x_nel : 0;
    if (!gated && !safe_mul_i64(a.hc, a.T, w_nel)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    bool ok_r = true;
    const ptr_range ranges[] = {
        make_range(a.x,     x_nel,   false, ok_r),
        make_range(a.w,     w_nel,   false, ok_r),
        make_range(a.g_out, out_nel, false, ok_r),
        make_range(a.gx,    x_nel,   true,  ok_r),
        make_range(a.gw,    w_nel,   true,  ok_r),
    };
    if (!ok_r || !check_no_output_aliasing(ranges, 5)) return AMP_TAPE_HC_INVALID_ARG;

    const dim3 grid((unsigned int) a.T, 1, 1);
    const dim3 block(HC_THREADS, 1, 1);
    if (gated) {
        k_hc_pre_bwd<true><<<grid, block, 0, stream>>>(a.x, a.w, a.g_out, a.gx, a.gw, a.n_embd, a.hc, a.scale);
    } else {
        k_hc_pre_bwd<false><<<grid, block, 0, stream>>>(a.x, a.w, a.g_out, a.gx, a.gw, a.n_embd, a.hc, a.scale);
    }
    return cuda_ok(cudaGetLastError()) ? AMP_TAPE_HC_OK : AMP_TAPE_HC_CUDA_ERROR;
}

amp_tape_hc_status amp_hc_post_bwd_cuda(const amp_hc_post_args & a, cudaStream_t stream) {
    if (a.op_param0 != 0) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.n_embd <= 0 || a.hc <= 0 || a.T <= 0) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.T > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.x_ne[0] != a.n_embd || a.x_ne[1] != a.T || a.x_ne[2] != 1 || a.x_ne[3] != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.res_ne[0] != a.n_embd || a.res_ne[1] != a.hc || a.res_ne[2] != a.T || a.res_ne[3] != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.post_ne[0] != a.hc || a.post_ne[1] != a.T || a.post_ne[2] != 1 || a.post_ne[3] != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.out_ne[0] != a.n_embd || a.out_ne[1] != a.hc || a.out_ne[2] != a.T || a.out_ne[3] != 1) return AMP_TAPE_HC_UNSUPPORTED;

    const bool has_comb = (a.comb != nullptr);
    if (has_comb) {
        if (a.hc > HC_MAX_SUPPORTED) return AMP_TAPE_HC_UNSUPPORTED;
        if (a.comb_ne[0] != a.hc || a.comb_ne[1] != a.hc || a.comb_ne[2] != a.T || a.comb_ne[3] != 1) {
            return AMP_TAPE_HC_UNSUPPORTED;
        }
        if (!a.gcomb) return AMP_TAPE_HC_INVALID_ARG;
    } else if (a.gcomb != nullptr) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    if (!a.x || !a.post || !a.g_out || !a.gx || !a.gres || !a.gpost) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    if (has_comb && !a.residual) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    int64_t x_nel = 0, hc_embd = 0, res_nel = 0, post_nel = 0, hc2 = 0, comb_nel = 0;
    if (!safe_mul_i64(a.n_embd, a.T, x_nel) ||
        !safe_mul_i64(a.n_embd, a.hc, hc_embd) ||
        !safe_mul_i64(hc_embd, a.T, res_nel) ||
        !safe_mul_i64(a.hc, a.T, post_nel)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    if (has_comb) {
        if (!safe_mul_i64(a.hc, a.hc, hc2) || !safe_mul_i64(hc2, a.T, comb_nel)) {
            return AMP_TAPE_HC_INVALID_ARG;
        }
    }

    bool ok_r = true;
    const ptr_range ranges[] = {
        make_range(a.x,        x_nel,    false, ok_r),
        make_range(a.residual, res_nel,  false, ok_r),
        make_range(a.post,     post_nel, false, ok_r),
        make_range(a.comb,     comb_nel, false, ok_r),
        make_range(a.g_out,    res_nel,  false, ok_r),
        make_range(a.gx,       x_nel,    true,  ok_r),
        make_range(a.gres,     res_nel,  true,  ok_r),
        make_range(a.gpost,    post_nel, true,  ok_r),
        make_range(a.gcomb,    comb_nel, true,  ok_r),
    };
    if (!ok_r || !check_no_output_aliasing(ranges, 9)) return AMP_TAPE_HC_INVALID_ARG;

    const dim3 grid((unsigned int) a.T, 1, 1);
    const dim3 block(HC_THREADS, 1, 1);
    if (!has_comb) {
        k_hc_post_bwd_nocomb<<<grid, block, 0, stream>>>(
                a.x, a.post, a.g_out, a.gx, a.gres, a.gpost, a.n_embd, a.hc);
    } else if (a.hc == 4) {
        k_hc_post_bwd_comb_hc4<<<grid, block, 0, stream>>>(
                a.x, a.residual, a.post, a.comb, a.g_out, a.gx, a.gres, a.gpost, a.gcomb, a.n_embd);
    } else {
        k_hc_post_bwd_comb_gen<<<grid, block, 0, stream>>>(
                a.x, a.residual, a.post, a.comb, a.g_out, a.gx, a.gres, a.gpost, a.gcomb, a.n_embd, a.hc);
    }
    return cuda_ok(cudaGetLastError()) ? AMP_TAPE_HC_OK : AMP_TAPE_HC_CUDA_ERROR;
}

amp_tape_hc_status amp_hc_comb_bwd_cuda(const amp_hc_comb_args & a, cudaStream_t stream) {
    if (a.hc != COMB_HC || a.mix_dim != COMB_MIX_DIM) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.T <= 0 || a.T > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.mix_ne2 != 1 || a.mix_ne3 != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.scale_len < 3 || a.base_len < COMB_MIX_DIM) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.out_ne[0] != COMB_HC || a.out_ne[1] != COMB_HC || a.out_ne[2] != a.T || a.out_ne[3] != 1) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (!std::isfinite(a.eps) || a.eps < 0.0f) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.n_iter <= 0 || a.n_iter > COMB_MAX_N_ITER) return AMP_TAPE_HC_UNSUPPORTED;

    if (!a.mixes || !a.scale || !a.base || !a.g_out || !a.gmix) return AMP_TAPE_HC_INVALID_ARG;

    int64_t mix_nel = 0, out_nel = 0;
    if (!safe_mul_i64(COMB_MIX_DIM, a.T, mix_nel) ||
        !safe_mul_i64(COMB_MAT_ELEMS, a.T, out_nel)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    size_t scale_bytes = 0, base_bytes = 0;
    if (!safe_bytes_f32(a.scale_len, scale_bytes) || !safe_bytes_f32(a.base_len, base_bytes)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    bool ok_r = true;
    const ptr_range ranges[] = {
        make_range(a.mixes,  mix_nel,     false, ok_r),
        make_range(a.scale,  a.scale_len, false, ok_r),
        make_range(a.base,   a.base_len,  false, ok_r),
        make_range(a.g_out,  out_nel,     false, ok_r),
        make_range(a.gmix,   mix_nel,     true,  ok_r),
        make_range(a.gscale, a.scale_len, true,  ok_r),
        make_range(a.gbase,  a.base_len,  true,  ok_r),
    };
    if (!ok_r || !check_no_output_aliasing(ranges, 7)) return AMP_TAPE_HC_INVALID_ARG;

    const int bytes_per_warp = 2 * (2 * (int) a.n_iter) * COMB_MAT_ELEMS * (int) sizeof(float);
    int n_warps_active = COMB_SMEM_BYTES / bytes_per_warp;
    if (n_warps_active > HC_WARPS) n_warps_active = HC_WARPS;
    if (n_warps_active < 1) return AMP_TAPE_HC_UNSUPPORTED;

    const size_t smem_bytes = (size_t) n_warps_active * (size_t) bytes_per_warp;
    const int64_t tokens_per_cta = (int64_t) n_warps_active * 2;
    const int64_t n_blocks = (a.T + tokens_per_cta - 1) / tokens_per_cta;
    if (n_blocks > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;

    if (a.gscale != nullptr) {
        if (!cuda_ok(cudaMemsetAsync(a.gscale, 0, scale_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;
    }
    if (a.gbase != nullptr) {
        if (!cuda_ok(cudaMemsetAsync(a.gbase, 0, base_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;
    }

    const dim3 grid((unsigned int) n_blocks, 1, 1);
    const dim3 block(HC_THREADS, 1, 1);
    k_hc_comb_bwd<<<grid, block, smem_bytes, stream>>>(
            a.mixes, a.scale, a.base, a.g_out, a.gmix, a.gscale, a.gbase,
            a.T, a.eps, a.n_iter, n_warps_active);
    return cuda_ok(cudaGetLastError()) ? AMP_TAPE_HC_OK : AMP_TAPE_HC_CUDA_ERROR;
}

amp_tape_hc_status amp_hc_down_bwd_cuda(const amp_hc_down_args & a, cudaStream_t stream) {
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > HC_MAX_SUPPORTED || a.T <= 0 || a.R <= 0) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (a.T > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.x_ne3 != 1) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.hc_inj < 0 || a.hc_inj > HC_MAX_SUPPORTED) return AMP_TAPE_HC_UNSUPPORTED;
    if ((a.w_inject != nullptr) != (a.hc_inj > 0)) return AMP_TAPE_HC_UNSUPPORTED;
    if (!std::isfinite(a.eps) || a.eps < 0.0f) return AMP_TAPE_HC_UNSUPPORTED;
    if (!std::isfinite(a.lo_scale) || !std::isfinite(a.inj_scale)) return AMP_TAPE_HC_UNSUPPORTED;

    int64_t hc_dim = 0, x_nel = 0, wd_nel = 0, wi_nel = 0, r_plus_i = 0, r_i_h = 0, g_out_exp = 0;
    int64_t rT = 0, injT = 0;
    if (!safe_mul_i64(a.hc, a.n_embd, hc_dim) ||
        !safe_mul_i64(hc_dim, a.T, x_nel) ||
        !safe_mul_i64(hc_dim, a.R, wd_nel) ||
        !safe_mul_i64(hc_dim, (int64_t) a.hc_inj, wi_nel) ||
        !safe_add_i64(a.R, (int64_t) a.hc_inj, r_plus_i) ||
        !safe_add_i64(r_plus_i, a.hc, r_i_h) ||
        !safe_mul_i64(r_i_h, a.T, g_out_exp) ||
        !safe_mul_i64(a.R, a.T, rT) ||
        !safe_mul_i64((int64_t) a.hc_inj, a.T, injT)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    if (a.w_down_ne0 != hc_dim) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.w_inject != nullptr && (a.w_inj_ne0 != hc_dim || a.w_inj_ne1 != (int64_t) a.hc_inj)) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (a.g_out_nel != g_out_exp) return AMP_TAPE_HC_UNSUPPORTED;

    if (!a.x || !a.w_norm || !a.w_down || !a.g_out || !a.gx || !a.gwn) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    if (!a.w_inject && (a.gwi != nullptr || a.gz_i_hook != nullptr)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    // Dynamic SMEM: r_s[hc] + coef_r[hc] + d_r[hc] + gz_d[R] + gz_i[hc_inj] + warp_smem[8]
    int64_t smem_floats = 0;
    if (!safe_add_i64(3 * a.hc + HC_WARPS, r_plus_i, smem_floats)) return AMP_TAPE_HC_UNSUPPORTED;
    size_t smem_bytes = 0;
    if (!safe_bytes_f32(smem_floats, smem_bytes) || smem_bytes > HC_MAX_STATIC_SMEM_BYTES) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }

    bool ok_r = true;
    const ptr_range ranges[] = {
        make_range(a.x,           x_nel,     false, ok_r),
        make_range(a.w_norm,      hc_dim,    false, ok_r),
        make_range(a.w_down,      wd_nel,    false, ok_r),
        make_range(a.w_inject,    wi_nel,    false, ok_r),
        make_range(a.g_out,       g_out_exp, false, ok_r),
        make_range(a.gx,          x_nel,     true,  ok_r),
        make_range(a.gwn,         hc_dim,    true,  ok_r),
        make_range(a.gwd,         wd_nel,    true,  ok_r),
        make_range(a.gwi,         wi_nel,    true,  ok_r),
        make_range(a.x_norm_hook, x_nel,     true,  ok_r),
        make_range(a.gz_d_hook,   rT,        true,  ok_r),
        make_range(a.gz_i_hook,   injT,      true,  ok_r),
    };
    if (!ok_r || !check_no_output_aliasing(ranges, 12)) return AMP_TAPE_HC_INVALID_ARG;

    size_t gwn_bytes = 0, gwd_bytes = 0, gwi_bytes = 0;
    if (!safe_bytes_f32(hc_dim, gwn_bytes) ||
        !safe_bytes_f32(wd_nel, gwd_bytes) ||
        !safe_bytes_f32(wi_nel, gwi_bytes)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    if (!cuda_ok(cudaMemsetAsync(a.gwn, 0, gwn_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;
    if (a.gwd != nullptr && !cuda_ok(cudaMemsetAsync(a.gwd, 0, gwd_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;
    if (a.gwi != nullptr && !cuda_ok(cudaMemsetAsync(a.gwi, 0, gwi_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;

    const dim3 grid((unsigned int) a.T, 1, 1);
    const dim3 block(HC_THREADS, 1, 1);
    if (a.hc == 4) {
        k_hc_down_bwd<4><<<grid, block, smem_bytes, stream>>>(
                a.x, a.w_norm, a.w_down, a.w_inject, a.g_out,
                a.gx, a.gwn, a.gwd, a.gwi, a.x_norm_hook, a.gz_d_hook, a.gz_i_hook,
                a.n_embd, a.hc, a.T, a.R, a.hc_inj, a.eps, a.lo_scale, a.inj_scale);
    } else {
        k_hc_down_bwd<0><<<grid, block, smem_bytes, stream>>>(
                a.x, a.w_norm, a.w_down, a.w_inject, a.g_out,
                a.gx, a.gwn, a.gwd, a.gwi, a.x_norm_hook, a.gz_d_hook, a.gz_i_hook,
                a.n_embd, a.hc, a.T, a.R, a.hc_inj, a.eps, a.lo_scale, a.inj_scale);
    }
    return cuda_ok(cudaGetLastError()) ? AMP_TAPE_HC_OK : AMP_TAPE_HC_CUDA_ERROR;
}

amp_tape_hc_status amp_hc_up_bwd_cuda(const amp_hc_up_args & a, cudaStream_t stream) {
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > HC_MAX_SUPPORTED || a.T <= 0 || a.R <= 0) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (a.T > std::numeric_limits<int32_t>::max()) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.x_ne3 != 1 || a.hc_inj < 0 || a.hc_inj > HC_MAX_SUPPORTED) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.out_ne[0] != a.n_embd || a.out_ne[1] != a.T || a.out_ne[2] != 1 || a.out_ne[3] != 1) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    if (!std::isfinite(a.out_scale)) return AMP_TAPE_HC_UNSUPPORTED;

    int64_t hc_dim = 0, x_nel = 0, wup_nel = 0, out_nel = 0, r_plus_i = 0, r_i_h = 0, dn_exp = 0;
    if (!safe_mul_i64(a.hc, a.n_embd, hc_dim) ||
        !safe_mul_i64(hc_dim, a.T, x_nel) ||
        !safe_mul_i64(hc_dim, a.R, wup_nel) ||
        !safe_mul_i64(a.n_embd, a.T, out_nel) ||
        !safe_add_i64(a.R, (int64_t) a.hc_inj, r_plus_i) ||
        !safe_add_i64(r_plus_i, a.hc, r_i_h) ||
        !safe_mul_i64(r_i_h, a.T, dn_exp)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    if (a.w_up_ne1 != hc_dim) return AMP_TAPE_HC_UNSUPPORTED;
    if (a.dn_nel != dn_exp) return AMP_TAPE_HC_UNSUPPORTED;

    if (!a.x || !a.w_norm || !a.dn || !a.w_up || !a.g_out || !a.gx || !a.gwn || !a.gdn) {
        return AMP_TAPE_HC_INVALID_ARG;
    }

    // Dynamic SMEM: act[R] + g_at[R] + warp_smem[8]
    int64_t two_r = 0, smem_floats = 0;
    if (!safe_mul_i64(2, a.R, two_r) || !safe_add_i64(two_r, HC_WARPS, smem_floats)) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }
    size_t smem_bytes = 0;
    if (!safe_bytes_f32(smem_floats, smem_bytes) || smem_bytes > HC_MAX_STATIC_SMEM_BYTES) {
        return AMP_TAPE_HC_UNSUPPORTED;
    }

    bool ok_r = true;
    const ptr_range ranges[] = {
        make_range(a.x,         x_nel,   false, ok_r),
        make_range(a.w_norm,    hc_dim,  false, ok_r),
        make_range(a.dn,        dn_exp,  false, ok_r),
        make_range(a.w_up,      wup_nel, false, ok_r),
        make_range(a.g_out,     out_nel, false, ok_r),
        make_range(a.gx,        x_nel,   true,  ok_r),
        make_range(a.gwn,       hc_dim,  true,  ok_r),
        make_range(a.gdn,       dn_exp,  true,  ok_r),
        make_range(a.gwup,      wup_nel, true,  ok_r),
        make_range(a.g_up_hook, x_nel,   true,  ok_r),
    };
    if (!ok_r || !check_no_output_aliasing(ranges, 10)) return AMP_TAPE_HC_INVALID_ARG;

    size_t gwn_bytes = 0, gwup_bytes = 0;
    if (!safe_bytes_f32(hc_dim, gwn_bytes) || !safe_bytes_f32(wup_nel, gwup_bytes)) {
        return AMP_TAPE_HC_INVALID_ARG;
    }
    if (!cuda_ok(cudaMemsetAsync(a.gwn, 0, gwn_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;
    if (a.gwup != nullptr && !cuda_ok(cudaMemsetAsync(a.gwup, 0, gwup_bytes, stream))) return AMP_TAPE_HC_CUDA_ERROR;

    const dim3 grid((unsigned int) a.T, 1, 1);
    const dim3 block(HC_THREADS, 1, 1);
    k_hc_up_bwd<<<grid, block, smem_bytes, stream>>>(
            a.x, a.w_norm, a.dn, a.w_up, a.g_out,
            a.gx, a.gwn, a.gdn, a.gwup, a.g_up_hook,
            a.n_embd, a.hc, a.T, a.R, a.hc_inj, a.out_scale);
    return cuda_ok(cudaGetLastError()) ? AMP_TAPE_HC_OK : AMP_TAPE_HC_CUDA_ERROR;
}
