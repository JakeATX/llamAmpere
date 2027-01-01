#include "amp_tape_misc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace amp {
namespace tape_misc {
namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxGridX = 65535;
constexpr int64_t kMaxGridY = 65535;
constexpr int64_t kMaxExperts = 1 << 20;
constexpr int64_t kMaxDepthMixK = 2048;

inline bool mul_overflow_i64(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) {
        return false;
    }
    return a > (std::numeric_limits<int64_t>::max() / b);
}

inline unsigned int grid_stride_blocks(int64_t n, int threads = kThreads) {
    const int64_t b = (n + threads - 1) / threads;
    return static_cast<unsigned int>(std::max<int64_t>(1, std::min<int64_t>(b, kMaxGridX)));
}

inline bool ranges_overlap(const void * p0, size_t bytes0, const void * p1, size_t bytes1) {
    if (!p0 || !p1 || bytes0 == 0 || bytes1 == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(p1);
    const uintptr_t a1 = a0 + bytes0;
    const uintptr_t b1 = b0 + bytes1;
    if (a1 < a0 || b1 < b0) {
        return true; // overflowed range -> treat conservatively as overlapping
    }
    return a0 < b1 && b0 < a1;
}

// -----------------------------------------------------------------------------
// SET_ROWS backward kernel
// -----------------------------------------------------------------------------

template <bool kAccumSrc, bool kHasDst, bool kHasView>
__global__ void __launch_bounds__(kThreads)
k_set_rows_bwd_f32(
        const int64_t * __restrict__ idx,
        int64_t row_w,
        int64_t n_rows,
        int64_t ne2,
        int64_t c1,
        int64_t c2,
        int64_t dst_ne1,
        float * __restrict__ g_dst,
        float * __restrict__ g_view_src,
        int64_t view_base_off,
        int64_t view_nb1,
        int64_t view_nb2,
        int64_t view_nb3,
        float * __restrict__ g_src,
        int64_t plane_offset,
        int64_t total_rows_chunk) {
    const int64_t local_row = static_cast<int64_t>(blockIdx.y);
    if (local_row >= total_rows_chunk) {
        return;
    }
    const int64_t flat_row = plane_offset + local_row;
    const int64_t i1 = flat_row % n_rows;
    const int64_t tmp = flat_row / n_rows;
    const int64_t i2 = tmp % ne2;
    const int64_t i3 = tmp / ne2;

    const int64_t cidx = ((i3 % c2) * c1 + (i2 % c1)) * n_rows + i1;
    const int64_t rdst = idx[cidx];
    const int64_t b_base = flat_row * row_w;

    const bool valid = (rdst >= 0 && rdst < dst_ne1);
    const int64_t safe_rdst = valid ? rdst : 0;
    const int64_t d_base = ((i3 * ne2 + i2) * dst_ne1 + safe_rdst) * row_w;
    const int64_t v_base = view_base_off + i3 * view_nb3 + i2 * view_nb2 + safe_rdst * view_nb1;

    for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         c < row_w;
         c += static_cast<int64_t>(gridDim.x) * kThreads) {
        if (!valid) {
            if (!kAccumSrc) {
                g_src[b_base + c] = 0.0f;
            }
            continue;
        }
        // Accumulate (0 + dst + view) first, then add to g_src so rounding
        // matches CPU reference src + (dst + view) bit-for-bit.
        float gathered = 0.0f;
        if (kHasDst) {
            gathered += g_dst[d_base + c];
            g_dst[d_base + c] = 0.0f;
        }
        if (kHasView) {
            gathered += g_view_src[v_base + c];
            g_view_src[v_base + c] = 0.0f;
        }
        g_src[b_base + c] = kAccumSrc ? (g_src[b_base + c] + gathered) : gathered;
    }
}

// -----------------------------------------------------------------------------
// Exact 1-bit mask unpack kernel (I32 -> F32)
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
k_mask_unpack_1bit_i32_to_f32(
        const uint32_t * __restrict__ packed,
        int64_t row_stride_words,
        int64_t row_offset,
        int64_t rows_chunk,
        int64_t kv,
        float * __restrict__ out) {
    const int64_t local_r = static_cast<int64_t>(blockIdx.y);
    if (local_r >= rows_chunk) {
        return;
    }
    const int64_t r = row_offset + local_r;
    const uint32_t * mw = packed + r * row_stride_words;
    float * dst = out + r * kv;
    const float neg_inf = __int_as_float(0xFF800000);
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         j < kv;
         j += static_cast<int64_t>(gridDim.x) * kThreads) {
        const uint32_t w = mw[j >> 5];
        dst[j] = ((w >> (j & 31)) & 1u) ? 0.0f : neg_inf;
    }
}

// -----------------------------------------------------------------------------
// DIV backward + deterministic 4D broadcast reduction kernels
// -----------------------------------------------------------------------------

struct Shape4 {
    int64_t ne[4];
};

__device__ __forceinline__ float eval_bcast4_dev(
        const float * __restrict__ v,
        const Shape4 & s,
        int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const int64_t j0 = (s.ne[0] == 1) ? 0 : (i0 % s.ne[0]);
    const int64_t j1 = (s.ne[1] == 1) ? 0 : (i1 % s.ne[1]);
    const int64_t j2 = (s.ne[2] == 1) ? 0 : (i2 % s.ne[2]);
    const int64_t j3 = (s.ne[3] == 1) ? 0 : (i3 % s.ne[3]);
    return v[((j3 * s.ne[2] + j2) * s.ne[1] + j1) * s.ne[0] + j0];
}

template <bool kSameShape, bool kAccumulate, bool kWriteG0, bool kWriteG1>
__global__ void __launch_bounds__(kThreads, 4)
k_div_bwd_f32(
        const float * __restrict__ v0,
        Shape4 n0,
        const float * __restrict__ v1,
        Shape4 n1,
        const float * __restrict__ g_out,
        Shape4 out_ne,
        int64_t nel,
        float * __restrict__ g0_out,
        float * __restrict__ g1_out) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; p < nel; p += stride) {
        double a, b;
        if (kSameShape) {
            a = static_cast<double>(v0[p]);
            b = static_cast<double>(v1[p]);
        } else {
            int64_t rem = p;
            const int64_t i0 = rem % out_ne.ne[0]; rem /= out_ne.ne[0];
            const int64_t i1 = rem % out_ne.ne[1]; rem /= out_ne.ne[1];
            const int64_t i2 = rem % out_ne.ne[2];
            const int64_t i3 = rem / out_ne.ne[2];
            a = static_cast<double>(eval_bcast4_dev(v0, n0, i0, i1, i2, i3));
            b = static_cast<double>(eval_bcast4_dev(v1, n1, i0, i1, i2, i3));
        }
        const double inv_b = (b != 0.0 && isfinite(b)) ? (1.0 / b) : 0.0;
        const double go = static_cast<double>(g_out[p]);
        const float dv0 = kWriteG0 ? static_cast<float>(go * inv_b) : 0.0f;
        const float dv1 = kWriteG1 ? static_cast<float>(-go * a * inv_b * inv_b) : 0.0f;
        if (kWriteG0) {
            g0_out[p] = kAccumulate ? (g0_out[p] + dv0) : dv0;
        }
        if (kWriteG1) {
            g1_out[p] = kAccumulate ? (g1_out[p] + dv1) : dv1;
        }
    }
}

template <bool kAccumulate>
__global__ void __launch_bounds__(kThreads)
k_broadcast_reduce_same_f32(
        const float * __restrict__ src,
        float * __restrict__ dst,
        int64_t nel,
        float sign) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < nel; i += stride) {
        const float v = sign * src[i];
        dst[i] = kAccumulate ? (dst[i] + v) : v;
    }
}

template <bool kAccumulate>
__global__ void __launch_bounds__(kThreads)
k_broadcast_reduce_4d_f32(
        const float * __restrict__ src,
        Shape4 src_ne,
        float * __restrict__ dst,
        Shape4 dst_ne,
        int64_t dst_nel,
        float sign) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    const double dsign = static_cast<double>(sign);
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; p < dst_nel; p += stride) {
        int64_t rem = p;
        const int64_t j0 = rem % dst_ne.ne[0]; rem /= dst_ne.ne[0];
        const int64_t j1 = rem % dst_ne.ne[1]; rem /= dst_ne.ne[1];
        const int64_t j2 = rem % dst_ne.ne[2];
        const int64_t j3 = rem / dst_ne.ne[2];

        const int64_t s0 = src_ne.ne[0], s1 = src_ne.ne[1], s2 = src_ne.ne[2], s3 = src_ne.ne[3];
        const int64_t d0 = dst_ne.ne[0], d1 = dst_ne.ne[1], d2 = dst_ne.ne[2], d3 = dst_ne.ne[3];
        const int64_t step0 = (d0 == 1) ? 1 : d0;
        const int64_t step1 = (d1 == 1) ? 1 : d1;
        const int64_t step2 = (d2 == 1) ? 1 : d2;
        const int64_t step3 = (d3 == 1) ? 1 : d3;

        double acc = 0.0;
        for (int64_t i3 = j3; i3 < s3; i3 += step3) {
            for (int64_t i2 = j2; i2 < s2; i2 += step2) {
                for (int64_t i1 = j1; i1 < s1; i1 += step1) {
                    const int64_t base = ((i3 * s2 + i2) * s1 + i1) * s0;
                    for (int64_t i0 = j0; i0 < s0; i0 += step0) {
                        acc += static_cast<double>(src[base + i0]);
                    }
                }
            }
        }
        const double total = dsign * acc;
        dst[p] = kAccumulate ? static_cast<float>(static_cast<double>(dst[p]) + total)
                             : static_cast<float>(total);
    }
}

// -----------------------------------------------------------------------------
// DEPTH_MIX backward kernel
// -----------------------------------------------------------------------------

__device__ __forceinline__ double block_sum_f64(double val, double * s_red) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_red[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        double wsum = (lane < (kThreads >> 5)) ? s_red[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, offset);
        }
        if (lane == 0) {
            s_red[0] = wsum;
        }
    }
    __syncthreads();
    const double result = s_red[0];
    __syncthreads();
    return result;
}

// One CTA per token t, 256 threads.
// Dynamic SMEM layout: double prob[k + 1], double dp[k + 1].
// dx_buf and g_cur intentionally alias when accumulate_cur == false, so do NOT
// mark either pointer __restrict__.
__global__ void __launch_bounds__(kThreads)
k_depth_mix_bwd_f32(
        const float * __restrict__ cur,
        const float * __restrict__ query,
        const float * __restrict__ stack,
        const float * __restrict__ g_out,
        int64_t n,
        int64_t t_offset,
        int64_t T_chunk,
        int64_t nq,
        int64_t k,
        double eps,
        double scale,
        float * dx_buf,
        float * g_cur,
        float * __restrict__ g_query,
        float * __restrict__ g_stack,
        bool accum_cur,
        bool accum_stack) {
    const int64_t local_t = static_cast<int64_t>(blockIdx.x);
    if (local_t >= T_chunk) {
        return;
    }
    const int64_t t = t_offset + local_t;

    extern __shared__ double smem[];
    double * s_prob = smem;            // [k + 1]
    double * s_dp   = smem + (k + 1);  // [k + 1]
    __shared__ double s_red[kThreads >> 5];

    const float * x = cur + t * n;
    float * dx = dx_buf + t * n;

    double ss = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const double xi = static_cast<double>(x[i]);
        ss += xi * xi;
        dx[i] = 0.0f;
    }
    const double inv = 1.0 / sqrt(block_sum_f64(ss, s_red) / static_cast<double>(n) + eps);

    const bool has_stack = (stack != nullptr && k > 0);
    const float * stack_t = has_stack ? (stack + t * k * n) : nullptr;
    float * gs_t = (g_stack != nullptr && has_stack) ? (g_stack + t * k * n) : nullptr;

    for (int64_t q = 0; q < nq; ++q) {
        const float * w  = query + q * n;
        const float * go = g_out + (t * nq + q) * n;

        for (int64_t j = 0; j <= k; ++j) {
            const float * sj = (j < k && has_stack) ? (stack_t + j * n) : nullptr;
            double dot_w = 0.0;
            double dot_g = 0.0;
            for (int64_t i = threadIdx.x; i < n; i += kThreads) {
                const double vi = sj ? static_cast<double>(sj[i])
                                     : static_cast<double>(static_cast<float>(static_cast<double>(x[i]) * inv));
                dot_w += vi * static_cast<double>(w[i]);
                dot_g += vi * static_cast<double>(go[i]);
            }
            const double sum_w = block_sum_f64(dot_w, s_red);
            const double sum_g = block_sum_f64(dot_g, s_red);
            if (threadIdx.x == 0) {
                s_prob[j] = scale * sum_w;
                s_dp[j]   = sum_g;
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            double mx = s_prob[0];
            for (int64_t j = 1; j <= k; ++j) {
                if (s_prob[j] > mx) {
                    mx = s_prob[j];
                }
            }
            double sum = 0.0;
            for (int64_t j = 0; j <= k; ++j) {
                const double e = exp(s_prob[j] - mx);
                s_prob[j] = e;
                sum += e;
            }
            double mean_num = 0.0;
            for (int64_t j = 0; j <= k; ++j) {
                mean_num += s_prob[j] * s_dp[j];
            }
            const double mean = mean_num / sum;
            for (int64_t j = 0; j <= k; ++j) {
                // Round p to float before computing ds to match CPU reference.
                const float p_f = static_cast<float>(s_prob[j] / sum);
                const float ds_f = static_cast<float>(scale * static_cast<double>(p_f) * (s_dp[j] - mean));
                s_prob[j] = static_cast<double>(p_f);
                s_dp[j]   = static_cast<double>(ds_f);
            }
        }
        __syncthreads();

        float * gq_q = g_query ? (g_query + q * n) : nullptr;
        for (int64_t j = 0; j <= k; ++j) {
            const float p  = static_cast<float>(s_prob[j]);
            const float ds = static_cast<float>(s_dp[j]);
            const bool is_cur = (j == k);
            const float * sj = (!is_cur && has_stack) ? (stack_t + j * n) : nullptr;
            float * dv = is_cur ? dx : (gs_t ? (gs_t + j * n) : nullptr);
            const bool dv_init_zero = (!is_cur && !accum_stack && q == 0);
            for (int64_t i = threadIdx.x; i < n; i += kThreads) {
                const float go_i = go[i];
                const float w_i  = w[i];
                const float v_i  = sj ? sj[i] : static_cast<float>(static_cast<double>(x[i]) * inv);
                if (dv) {
                    const float upd = p * go_i + ds * w_i;
                    dv[i] = dv_init_zero ? upd : (dv[i] + upd);
                }
                if (gq_q) {
                    atomicAdd(&gq_q[i], ds * v_i);
                }
            }
        }
        __syncthreads();
    }

    // RMSNorm backward on current state only:
    double dot = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const double ni = static_cast<double>(static_cast<float>(static_cast<double>(x[i]) * inv));
        dot += ni * static_cast<double>(dx[i]);
    }
    const double mean_dot = block_sum_f64(dot, s_red) / static_cast<double>(n);

    float * dst_cur = g_cur + t * n;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const double ni = static_cast<double>(static_cast<float>(static_cast<double>(x[i]) * inv));
        const float out_i = static_cast<float>(inv * (static_cast<double>(dx[i]) - ni * mean_dot));
        dst_cur[i] = accum_cur ? (dst_cur[i] + out_i) : out_i;
    }
}

// -----------------------------------------------------------------------------
// QWEN4_ATTN_GATE_MUL backward kernel
// -----------------------------------------------------------------------------

template <bool kAccumulate>
__global__ void __launch_bounds__(kThreads)
k_qwen4_attn_gate_mul_bwd_f32(
        const float * __restrict__ cur,
        const float * __restrict__ q_full,
        const float * __restrict__ g_out,
        int64_t nel,
        int64_t head_dim,
        float * __restrict__ g_cur,
        float * __restrict__ g_q_full) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; idx < nel; idx += stride) {
        const int64_t c = idx / head_dim;
        const int64_t d = idx - c * head_dim;
        const int64_t q_base = c * (2 * head_dim);
        const int64_t g_idx = q_base + head_dim + d;
        const float gv_raw = q_full[g_idx];
        // Preserve NaN like std::clamp(gv_raw, -40.0f, 40.0f) so upstream NaNs are never masked.
        const float gv = isnan(gv_raw) ? gv_raw : fminf(fmaxf(gv_raw, -40.0f), 40.0f);
        const float s  = 1.0f / (1.0f + expf(-gv));
        const float go = g_out[idx];
        const float dc = go * s;
        const float dg = go * cur[idx] * s * (1.0f - s);
        if (kAccumulate) {
            g_cur[idx] += dc;
            g_q_full[g_idx] += dg;
        } else {
            g_cur[idx] = dc;
            g_q_full[q_base + d] = 0.0f;
            g_q_full[g_idx] = dg;
        }
    }
}

// -----------------------------------------------------------------------------
// MUL_MAT_HILO / MUL_MAT_HILO_ID helper kernels
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
k_convert_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += stride) {
        dst[i] = __half2float(src[i]);
    }
}

__global__ void __launch_bounds__(kThreads)
k_convert_bf16_to_f32(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void __launch_bounds__(kThreads)
k_hilo_gather_f32(
        const float * __restrict__ g_out,
        const int32_t * __restrict__ perm_slice,
        int64_t T,
        int64_t m_logical,
        int64_t mr,
        int64_t t_offset,
        int64_t t_chunk,
        float * __restrict__ g_blk) {
    const int64_t local_t = static_cast<int64_t>(blockIdx.y);
    if (local_t >= t_chunk) {
        return;
    }
    const int64_t t = t_offset + local_t;
    if (t >= T) {
        return;
    }
    const float * gt = g_out + t * m_logical;
    float * dst = g_blk + t * mr;
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         j < mr;
         j += static_cast<int64_t>(gridDim.x) * kThreads) {
        const int32_t p = perm_slice[j];
        dst[j] = (p >= 0 && static_cast<int64_t>(p) < m_logical) ? gt[p] : 0.0f;
    }
}

__global__ void __launch_bounds__(kThreads)
k_hilo_gather_id_f32(
        const float * __restrict__ g_out,
        const int32_t * __restrict__ perm_slice,
        const int32_t * __restrict__ slot_t,
        const int32_t * __restrict__ slot_rk,
        int64_t s0,
        int64_t ns,
        int64_t T,
        int64_t n_used,
        int64_t m_logical,
        int64_t mr,
        int64_t s_offset,
        int64_t s_chunk,
        float * __restrict__ g_blk) {
    const int64_t local_s = static_cast<int64_t>(blockIdx.y);
    if (local_s >= s_chunk) {
        return;
    }
    const int64_t s = s_offset + local_s;
    if (s >= ns) {
        return;
    }
    const int64_t t  = static_cast<int64_t>(slot_t[s0 + s]);
    const int64_t rk = static_cast<int64_t>(slot_rk[s0 + s]);
    const bool slot_ok = (t >= 0 && t < T && rk >= 0 && rk < n_used);
    const float * gt = slot_ok ? (g_out + (t * n_used + rk) * m_logical) : nullptr;
    float * dst = g_blk + s * mr;
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         j < mr;
         j += static_cast<int64_t>(gridDim.x) * kThreads) {
        const int32_t p = perm_slice[j];
        dst[j] = (slot_ok && p >= 0 && static_cast<int64_t>(p) < m_logical) ? gt[p] : 0.0f;
    }
}

__global__ void __launch_bounds__(kThreads)
k_hilo_scatter_add_f32(
        const float * __restrict__ gin_ex,
        const int32_t * __restrict__ slot_t,
        const int32_t * __restrict__ slot_rk,
        int64_t s0,
        int64_t ns,
        int64_t T,
        int64_t x_ne1,
        int64_t K,
        int64_t s_offset,
        int64_t s_chunk,
        float * __restrict__ gx) {
    const int64_t local_s = static_cast<int64_t>(blockIdx.y);
    if (local_s >= s_chunk) {
        return;
    }
    const int64_t s = s_offset + local_s;
    if (s >= ns) {
        return;
    }
    const int64_t t  = static_cast<int64_t>(slot_t[s0 + s]);
    const int64_t rk = static_cast<int64_t>(slot_rk[s0 + s]);
    if (t < 0 || t >= T || rk < 0) {
        return;
    }
    float * dst = gx + (t * x_ne1 + (rk % x_ne1)) * K;
    const float * src = gin_ex + s * K;
    for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
         c < K;
         c += static_cast<int64_t>(gridDim.x) * kThreads) {
        atomicAdd(&dst[c], src[c]);
    }
}

inline size_t hilo_tier_bytes(const HiloTierDesc & tier, int64_t K, int64_t E) {
    if (tier.m <= 0 || tier.dtype == HiloDtype::CUSTOM) {
        return 0;
    }
    const size_t elem_sz = (tier.dtype == HiloDtype::F32) ? sizeof(float) : sizeof(uint16_t);
    const int64_t stride = tier.expert_stride_elems > 0 ? tier.expert_stride_elems : tier.m * K;
    if (stride <= 0 || mul_overflow_i64(E, stride)) {
        return std::numeric_limits<size_t>::max();
    }
    const int64_t total_elems = E * stride;
    if (static_cast<size_t>(total_elems) > (std::numeric_limits<size_t>::max() / elem_sz)) {
        return std::numeric_limits<size_t>::max();
    }
    return static_cast<size_t>(total_elems) * elem_sz;
}

bool prepare_hilo_tier_block(
        const HiloTierDesc & tier,
        int tier_idx,
        int64_t expert_idx,
        int64_t r0,
        int64_t mr,
        int64_t K,
        HiloWorkspace & ws,
        const float *& d_w_ptr,
        cudaStream_t stream) {
    if (mr <= 0 || K <= 0 || expert_idx < 0 || mul_overflow_i64(mr, K)) {
        return false;
    }
    const int64_t blk_elems = mr * K;
    if (tier.dtype == HiloDtype::F32) {
        if (!tier.d_data) {
            return false;
        }
        const int64_t stride = tier.expert_stride_elems > 0 ? tier.expert_stride_elems : tier.m * K;
        d_w_ptr = static_cast<const float *>(tier.d_data) + expert_idx * stride + r0 * K;
        return true;
    }
    if (!ws.d_w_blk || ws.cap_w_blk < static_cast<size_t>(blk_elems)) {
        return false;
    }
    if (tier.dtype == HiloDtype::CUSTOM) {
        if (!tier.dequant_fn) {
            return false;
        }
        if (!tier.dequant_fn(tier.user, tier_idx, expert_idx, r0, mr, ws.d_w_blk, stream)) {
            return false;
        }
        d_w_ptr = ws.d_w_blk;
        return true;
    }
    if (!tier.d_data) {
        return false;
    }
    const int64_t stride = tier.expert_stride_elems > 0 ? tier.expert_stride_elems : tier.m * K;
    const int64_t off = expert_idx * stride + r0 * K;
    const unsigned int blocks = grid_stride_blocks(blk_elems);
    if (tier.dtype == HiloDtype::F16) {
        k_convert_f16_to_f32<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __half *>(tier.d_data) + off, ws.d_w_blk, blk_elems);
    } else if (tier.dtype == HiloDtype::BF16) {
        k_convert_bf16_to_f32<<<blocks, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(tier.d_data) + off, ws.d_w_blk, blk_elems);
    } else {
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    d_w_ptr = ws.d_w_blk;
    return true;
}

inline bool validate_hilo_tier(const HiloTierDesc & tier, int64_t K, int64_t E, int64_t row_blk, const HiloWorkspace & ws) {
    if (tier.m < 0) {
        return false;
    }
    if (tier.m == 0) {
        return true;
    }
    if (mul_overflow_i64(tier.m, K)) {
        return false;
    }
    if (tier.expert_stride_elems < 0) {
        return false;
    }
    if (tier.expert_stride_elems > 0 && tier.expert_stride_elems < tier.m * K) {
        return false;
    }
    if (E > 1 && tier.expert_stride_elems == 0 && mul_overflow_i64(E, tier.m * K)) {
        return false;
    }
    const int64_t max_mr = std::min<int64_t>(row_blk, tier.m);
    if (max_mr > std::numeric_limits<int>::max() || mul_overflow_i64(max_mr, K)) {
        return false;
    }
    if (tier.dtype != HiloDtype::F32) {
        if (!ws.d_w_blk || ws.cap_w_blk < static_cast<size_t>(max_mr * K)) {
            return false;
        }
    }
    if (tier.dtype == HiloDtype::CUSTOM) {
        return tier.dequant_fn != nullptr;
    }
    if (tier.dtype == HiloDtype::F32 || tier.dtype == HiloDtype::F16 || tier.dtype == HiloDtype::BF16) {
        return tier.d_data != nullptr;
    }
    return false;
}

struct CublasStreamGuard {
    cublasHandle_t handle = nullptr;
    cudaStream_t   prev   = nullptr;
    bool           ok     = false;

    CublasStreamGuard(cublasHandle_t h, cudaStream_t st) : handle(h) {
        if (!handle) {
            return;
        }
        if (cublasGetStream(handle, &prev) == CUBLAS_STATUS_SUCCESS &&
            cublasSetStream(handle, st) == CUBLAS_STATUS_SUCCESS) {
            ok = true;
        }
    }
    ~CublasStreamGuard() {
        if (ok) {
            cublasSetStream(handle, prev);
        }
    }
};

} // namespace

// -----------------------------------------------------------------------------
// Kill switch helper
// -----------------------------------------------------------------------------

uint32_t env_op_mask() {
    const char * s = std::getenv("AMP_TAPE_MISC_GPU");
    if (!s || s[0] == '\0') {
        return OP_ALL;
    }
    char * end = nullptr;
    const unsigned long val = std::strtoul(s, &end, 0);
    if (end == s || (end && *end != '\0')) {
        return OP_ALL;
    }
    return static_cast<uint32_t>(val);
}

// -----------------------------------------------------------------------------
// 1. Counting-sort MoE grouping
// -----------------------------------------------------------------------------

bool moe_group_counting_sort(
        const int32_t * ids,
        int64_t T,
        int64_t n_used,
        int64_t E,
        bool skip_all_negative,
        MoeGroupScratch & scratch,
        MoeGrouping & out) {
    out.active_exps.clear();
    out.exp_offsets.clear();
    out.slot_t.clear();
    out.slot_rk.clear();
    out.slot_flat.clear();
    out.total_ns = 0;

    if (T < 0 || n_used < 0 || E <= 0 || E > kMaxExperts) {
        return false;
    }
    if (T == 0 || n_used == 0) {
        out.exp_offsets.push_back(0);
        return true;
    }
    if (!ids) {
        return false;
    }
    if (mul_overflow_i64(T, n_used) || T * n_used > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    const int64_t n_ids = T * n_used;

    scratch.counts.assign(static_cast<size_t>(E), 0);
    int64_t total_ns = 0;
    for (int64_t i = 0; i < n_ids; ++i) {
        const int32_t ex = ids[i];
        if (ex < 0) {
            if (skip_all_negative || ex == -1) {
                continue;
            }
            return false;
        }
        if (static_cast<int64_t>(ex) >= E) {
            return false;
        }
        ++scratch.counts[static_cast<size_t>(ex)];
        ++total_ns;
    }

    if (total_ns == 0) {
        out.exp_offsets.push_back(0);
        return true;
    }

    scratch.exp_to_active.assign(static_cast<size_t>(E), -1);
    out.exp_offsets.push_back(0);
    int32_t running = 0;
    for (int64_t ex = 0; ex < E; ++ex) {
        const int32_t c = scratch.counts[static_cast<size_t>(ex)];
        if (c > 0) {
            scratch.exp_to_active[static_cast<size_t>(ex)] = static_cast<int32_t>(out.active_exps.size());
            out.active_exps.push_back(static_cast<int32_t>(ex));
            running += c;
            out.exp_offsets.push_back(running);
        }
    }

    const size_t n_active = out.active_exps.size();
    scratch.cursors.resize(n_active);
    for (size_t ai = 0; ai < n_active; ++ai) {
        scratch.cursors[ai] = out.exp_offsets[ai];
    }

    out.slot_t.resize(static_cast<size_t>(total_ns));
    out.slot_rk.resize(static_cast<size_t>(total_ns));
    out.slot_flat.resize(static_cast<size_t>(total_ns));
    out.total_ns = total_ns;

    for (int64_t t = 0; t < T; ++t) {
        const int64_t row_base = t * n_used;
        for (int64_t rk = 0; rk < n_used; ++rk) {
            const int64_t flat = row_base + rk;
            const int32_t ex = ids[flat];
            if (ex < 0) {
                continue;
            }
            const int32_t ai = scratch.exp_to_active[static_cast<size_t>(ex)];
            const int32_t pos = scratch.cursors[static_cast<size_t>(ai)]++;
            out.slot_t[static_cast<size_t>(pos)]    = static_cast<int32_t>(t);
            out.slot_rk[static_cast<size_t>(pos)]   = static_cast<int32_t>(rk);
            out.slot_flat[static_cast<size_t>(pos)] = static_cast<int32_t>(flat);
        }
    }
    return true;
}

bool moe_group_counting_sort(
        const int32_t * ids,
        int64_t T,
        int64_t n_used,
        int64_t E,
        bool skip_all_negative,
        MoeGrouping & out) {
    MoeGroupScratch scratch;
    return moe_group_counting_sort(ids, T, n_used, E, skip_all_negative, scratch, out);
}

// -----------------------------------------------------------------------------
// 3. SET_ROWS backward
// -----------------------------------------------------------------------------

bool set_rows_has_duplicates(
        const int64_t * h_idx,
        int64_t idx_nel,
        int64_t n_rows,
        int64_t c1,
        int64_t c2,
        int64_t ne2,
        int64_t ne3,
        int64_t dst_ne1,
        std::vector<int64_t> & scratch) {
    if (!h_idx || n_rows <= 0 || c1 <= 0 || c2 <= 0 || ne2 <= 0 || ne3 <= 0 || dst_ne1 <= 0) {
        return true;
    }
    if (mul_overflow_i64(c1, c2) || mul_overflow_i64(c1 * c2, n_rows) || idx_nel < c1 * c2 * n_rows) {
        return true;
    }
    const int64_t eff_c2 = std::min<int64_t>(c2, ne3);
    const int64_t eff_c1 = std::min<int64_t>(c1, ne2);
    scratch.reserve(static_cast<size_t>(n_rows));
    for (int64_t j3 = 0; j3 < eff_c2; ++j3) {
        for (int64_t j2 = 0; j2 < eff_c1; ++j2) {
            scratch.clear();
            const int64_t base = (j3 * c1 + j2) * n_rows;
            for (int64_t i1 = 0; i1 < n_rows; ++i1) {
                const int64_t rdst = h_idx[base + i1];
                if (rdst >= 0 && rdst < dst_ne1) {
                    scratch.push_back(rdst);
                }
            }
            if (scratch.size() > 1) {
                std::sort(scratch.begin(), scratch.end());
                for (size_t k = 1; k < scratch.size(); ++k) {
                    if (scratch[k] == scratch[k - 1]) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

LaunchStatus set_rows_bwd_f32(
        const int64_t * h_idx,
        const int64_t * d_idx,
        int64_t idx_nel,
        int64_t row_w,
        int64_t n_rows,
        int64_t ne2,
        int64_t ne3,
        int64_t c1,
        int64_t c2,
        int64_t dst_ne1,
        float * d_g_dst,
        const SetRowsViewDesc * view,
        float * d_g_src,
        bool accumulate_src,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    const bool has_dst  = (d_g_dst != nullptr);
    const bool has_view = (view != nullptr && view->d_g_view_src != nullptr);
    if (!h_idx || !d_idx || !d_g_src || (!has_dst && !has_view)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (row_w <= 0 || n_rows <= 0 || ne2 <= 0 || ne3 <= 0 || c1 <= 0 || c2 <= 0 || dst_ne1 <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(c1, c2) || mul_overflow_i64(c1 * c2, n_rows) || idx_nel != c1 * c2 * n_rows) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(ne3, ne2) || mul_overflow_i64(ne3 * ne2, n_rows) ||
        mul_overflow_i64(ne3 * ne2 * n_rows, row_w) ||
        mul_overflow_i64(ne3 * ne2, dst_ne1) ||
        mul_overflow_i64(ne3 * ne2 * dst_ne1, row_w)) {
        return LaunchStatus::NOT_STARTED;
    }
    const int64_t total_src_rows = ne3 * ne2 * n_rows;
    const size_t src_bytes = static_cast<size_t>(total_src_rows * row_w) * sizeof(float);
    const size_t dst_bytes = static_cast<size_t>(ne3 * ne2 * dst_ne1 * row_w) * sizeof(float);

    if (has_dst && ranges_overlap(d_g_src, src_bytes, d_g_dst, dst_bytes)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (has_view) {
        if (view->view_nel <= 0) {
            return LaunchStatus::NOT_STARTED;
        }
        const size_t view_bytes = static_cast<size_t>(view->view_nel) * sizeof(float);
        if (ranges_overlap(d_g_src, src_bytes, view->d_g_view_src, view_bytes)) {
            return LaunchStatus::NOT_STARTED;
        }
        if (has_dst && ranges_overlap(d_g_dst, dst_bytes, view->d_g_view_src, view_bytes)) {
            return LaunchStatus::NOT_STARTED;
        }
        // Strictly reject negative or overlapping view strides across rows and planes
        // (including ne2 == 1 && ne3 > 1 with nb2 == 0).
        if (view->base_off < 0 || view->nb1 < row_w) {
            return LaunchStatus::NOT_STARTED;
        }
        if (mul_overflow_i64(dst_ne1, view->nb1)) {
            return LaunchStatus::NOT_STARTED;
        }
        const int64_t row_span = dst_ne1 * view->nb1;
        if (ne2 > 1 && view->nb2 < row_span) {
            return LaunchStatus::NOT_STARTED;
        }
        if (ne3 > 1) {
            if (ne2 > 1 && mul_overflow_i64(ne2, view->nb2)) {
                return LaunchStatus::NOT_STARTED;
            }
            const int64_t plane_span = (ne2 > 1) ? (ne2 * view->nb2) : row_span;
            if (view->nb3 < plane_span) {
                return LaunchStatus::NOT_STARTED;
            }
        }
        const int64_t max_off = view->base_off +
            (ne3 - 1) * view->nb3 +
            (ne2 - 1) * view->nb2 +
            (dst_ne1 - 1) * view->nb1;
        if (max_off < 0 || max_off > view->view_nel - row_w) {
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < n_rows; ++i1) {
                        const int64_t cidx = ((i3 % c2) * c1 + (i2 % c1)) * n_rows + i1;
                        const int64_t rdst = h_idx[cidx];
                        if (rdst < 0 || rdst >= dst_ne1) {
                            continue;
                        }
                        const int64_t voff = view->base_off + i3 * view->nb3 + i2 * view->nb2 + rdst * view->nb1;
                        if (voff < 0 || voff > view->view_nel - row_w) {
                            return LaunchStatus::NOT_STARTED;
                        }
                    }
                }
            }
        }
    }

    std::vector<int64_t> dup_scratch;
    if (set_rows_has_duplicates(h_idx, idx_nel, n_rows, c1, c2, ne2, ne3, dst_ne1, dup_scratch)) {
        return LaunchStatus::NOT_STARTED;
    }

    const int64_t vb = has_view ? view->base_off : 0;
    const int64_t v1 = has_view ? view->nb1 : 0;
    const int64_t v2 = has_view ? view->nb2 : 0;
    const int64_t v3 = has_view ? view->nb3 : 0;
    float * d_gv = has_view ? view->d_g_view_src : nullptr;

    const unsigned int gx = grid_stride_blocks(row_w);
    bool launched_any = false;
    for (int64_t off = 0; off < total_src_rows; off += kMaxGridY) {
        const int64_t chunk = std::min<int64_t>(kMaxGridY, total_src_rows - off);
        const dim3 grid(gx, static_cast<unsigned int>(chunk), 1u);

        #define LAUNCH_SR(ACC, HD, HV) \
            k_set_rows_bwd_f32<ACC, HD, HV><<<grid, kThreads, 0, stream>>>( \
                d_idx, row_w, n_rows, ne2, c1, c2, dst_ne1, \
                d_g_dst, d_gv, vb, v1, v2, v3, d_g_src, off, chunk)

        if (!accumulate_src) {
            if (has_dst && has_view)      LAUNCH_SR(false, true,  true);
            else if (has_dst)             LAUNCH_SR(false, true,  false);
            else                          LAUNCH_SR(false, false, true);
        } else {
            if (has_dst && has_view)      LAUNCH_SR(true,  true,  true);
            else if (has_dst)             LAUNCH_SR(true,  true,  false);
            else                          LAUNCH_SR(true,  false, true);
        }
        #undef LAUNCH_SR

        if (cudaGetLastError() != cudaSuccess) {
            return launched_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
        }
        launched_any = true;
    }
    return LaunchStatus::OK;
}

// -----------------------------------------------------------------------------
// 4. Exact 1-bit mask unpack
// -----------------------------------------------------------------------------

LaunchStatus mask_unpack_1bit_i32_to_f32(
        const int32_t * d_packed,
        int64_t words_per_row,
        int64_t row_stride_words,
        int64_t rows,
        int64_t kv,
        float * d_out,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_packed || !d_out || words_per_row <= 0 || rows <= 0 || kv <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (row_stride_words == 0) {
        row_stride_words = words_per_row;
    }
    if (row_stride_words < words_per_row || words_per_row * 32 < kv) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(rows, kv) || mul_overflow_i64(rows, row_stride_words)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (ranges_overlap(d_out, static_cast<size_t>(rows * kv) * sizeof(float),
                       d_packed, static_cast<size_t>(rows * row_stride_words) * sizeof(int32_t))) {
        return LaunchStatus::NOT_STARTED;
    }
    const unsigned int gx = grid_stride_blocks(kv);
    const uint32_t * packed_u32 = reinterpret_cast<const uint32_t *>(d_packed);
    bool launched_any = false;
    for (int64_t off = 0; off < rows; off += kMaxGridY) {
        const int64_t chunk = std::min<int64_t>(kMaxGridY, rows - off);
        const dim3 grid(gx, static_cast<unsigned int>(chunk), 1u);
        k_mask_unpack_1bit_i32_to_f32<<<grid, kThreads, 0, stream>>>(
            packed_u32, row_stride_words, off, chunk, kv, d_out);
        if (cudaGetLastError() != cudaSuccess) {
            return launched_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
        }
        launched_any = true;
    }
    return LaunchStatus::OK;
}

// -----------------------------------------------------------------------------
// 5. DIV backward + deterministic 4D broadcast reduction
// -----------------------------------------------------------------------------

namespace {

inline bool check_shape4_nel(const int64_t ne[4], int64_t & nel) {
    int64_t p = 1;
    for (int d = 0; d < 4; ++d) {
        if (ne[d] <= 0 || mul_overflow_i64(p, ne[d])) {
            return false;
        }
        p *= ne[d];
    }
    nel = p;
    return true;
}

inline bool shapes_equal(const int64_t a[4], const int64_t b[4]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

} // namespace

LaunchStatus div_bwd_f32(
        const float * d_v0,
        const int64_t n0[4],
        const float * d_v1,
        const int64_t n1[4],
        const float * d_g_out,
        const int64_t out_ne[4],
        float * d_g0_out,
        float * d_g1_out,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_v0 || !d_v1 || !d_g_out || (!d_g0_out && !d_g1_out) || !n0 || !n1 || !out_ne) {
        return LaunchStatus::NOT_STARTED;
    }
    int64_t nel0 = 0, nel1 = 0, out_nel = 0;
    if (!check_shape4_nel(n0, nel0) || !check_shape4_nel(n1, nel1) || !check_shape4_nel(out_ne, out_nel)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t b0 = static_cast<size_t>(nel0) * sizeof(float);
    const size_t b1 = static_cast<size_t>(nel1) * sizeof(float);
    const size_t bo = static_cast<size_t>(out_nel) * sizeof(float);
    if (d_g0_out && (ranges_overlap(d_g0_out, bo, d_v0, b0) ||
                     ranges_overlap(d_g0_out, bo, d_v1, b1) ||
                     ranges_overlap(d_g0_out, bo, d_g_out, bo))) {
        return LaunchStatus::NOT_STARTED;
    }
    if (d_g1_out && (ranges_overlap(d_g1_out, bo, d_v0, b0) ||
                     ranges_overlap(d_g1_out, bo, d_v1, b1) ||
                     ranges_overlap(d_g1_out, bo, d_g_out, bo))) {
        return LaunchStatus::NOT_STARTED;
    }
    if (d_g0_out && d_g1_out && ranges_overlap(d_g0_out, bo, d_g1_out, bo)) {
        return LaunchStatus::NOT_STARTED;
    }

    const bool same = shapes_equal(n0, out_ne) && shapes_equal(n1, out_ne);
    const bool w0 = (d_g0_out != nullptr);
    const bool w1 = (d_g1_out != nullptr);
    const Shape4 s0 = { { n0[0], n0[1], n0[2], n0[3] } };
    const Shape4 s1 = { { n1[0], n1[1], n1[2], n1[3] } };
    const Shape4 so = { { out_ne[0], out_ne[1], out_ne[2], out_ne[3] } };
    const unsigned int blocks = grid_stride_blocks(out_nel);

    #define LAUNCH_DIV(SAME, ACC, W0, W1) \
        k_div_bwd_f32<SAME, ACC, W0, W1><<<blocks, kThreads, 0, stream>>>( \
            d_v0, s0, d_v1, s1, d_g_out, so, out_nel, d_g0_out, d_g1_out)

    if (same) {
        if (!accumulate) {
            if (w0 && w1) LAUNCH_DIV(true, false, true,  true);
            else if (w0)  LAUNCH_DIV(true, false, true,  false);
            else          LAUNCH_DIV(true, false, false, true);
        } else {
            if (w0 && w1) LAUNCH_DIV(true, true,  true,  true);
            else if (w0)  LAUNCH_DIV(true, true,  true,  false);
            else          LAUNCH_DIV(true, true,  false, true);
        }
    } else {
        if (!accumulate) {
            if (w0 && w1) LAUNCH_DIV(false, false, true,  true);
            else if (w0)  LAUNCH_DIV(false, false, true,  false);
            else          LAUNCH_DIV(false, false, false, true);
        } else {
            if (w0 && w1) LAUNCH_DIV(false, true,  true,  true);
            else if (w0)  LAUNCH_DIV(false, true,  true,  false);
            else          LAUNCH_DIV(false, true,  false, true);
        }
    }
    #undef LAUNCH_DIV

    return cudaGetLastError() == cudaSuccess ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
}

LaunchStatus broadcast_reduce_add_f32(
        const float * d_src,
        const int64_t src_ne[4],
        float * d_dst,
        const int64_t dst_ne[4],
        float sign,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_src || !d_dst || !src_ne || !dst_ne) {
        return LaunchStatus::NOT_STARTED;
    }
    int64_t src_nel = 0, dst_nel = 0;
    if (!check_shape4_nel(src_ne, src_nel) || !check_shape4_nel(dst_ne, dst_nel)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (ranges_overlap(d_src, static_cast<size_t>(src_nel) * sizeof(float),
                       d_dst, static_cast<size_t>(dst_nel) * sizeof(float))) {
        return LaunchStatus::NOT_STARTED;
    }
    const unsigned int blocks = grid_stride_blocks(dst_nel);
    if (shapes_equal(src_ne, dst_ne)) {
        if (accumulate) {
            k_broadcast_reduce_same_f32<true><<<blocks, kThreads, 0, stream>>>(d_src, d_dst, dst_nel, sign);
        } else {
            k_broadcast_reduce_same_f32<false><<<blocks, kThreads, 0, stream>>>(d_src, d_dst, dst_nel, sign);
        }
    } else {
        for (int d = 0; d < 4; ++d) {
            if (dst_ne[d] > src_ne[d]) {
                return LaunchStatus::NOT_STARTED;
            }
        }
        const Shape4 ss = { { src_ne[0], src_ne[1], src_ne[2], src_ne[3] } };
        const Shape4 ds = { { dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3] } };
        if (accumulate) {
            k_broadcast_reduce_4d_f32<true><<<blocks, kThreads, 0, stream>>>(d_src, ss, d_dst, ds, dst_nel, sign);
        } else {
            k_broadcast_reduce_4d_f32<false><<<blocks, kThreads, 0, stream>>>(d_src, ss, d_dst, ds, dst_nel, sign);
        }
    }
    return cudaGetLastError() == cudaSuccess ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
}

// -----------------------------------------------------------------------------
// 6. DEPTH_MIX backward
// -----------------------------------------------------------------------------

LaunchStatus depth_mix_bwd_f32(
        const float * d_cur,
        const float * d_query,
        const float * d_stack,
        const float * d_g_out,
        int64_t n,
        int64_t T,
        int64_t nq,
        int64_t k,
        float eps,
        float scale,
        float * d_g_cur,
        float * d_g_query,
        float * d_g_stack,
        float * d_dx_scratch,
        bool accumulate_cur,
        bool accumulate_query,
        bool accumulate_stack,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_cur || !d_query || !d_g_out || !d_g_cur) {
        return LaunchStatus::NOT_STARTED;
    }
    if (n <= 0 || T <= 0 || nq <= 0 || k < 0 || k > kMaxDepthMixK) {
        return LaunchStatus::NOT_STARTED;
    }
    if (k > 0 && !d_stack) {
        return LaunchStatus::NOT_STARTED;
    }
    if (accumulate_cur && !d_dx_scratch) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(T, n) || mul_overflow_i64(nq, n) || mul_overflow_i64(T, nq) ||
        mul_overflow_i64(T * nq, n) || (k > 0 && (mul_overflow_i64(T, k) || mul_overflow_i64(T * k, n)))) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t cur_b = static_cast<size_t>(T * n) * sizeof(float);
    const size_t q_b   = static_cast<size_t>(nq * n) * sizeof(float);
    const size_t go_b  = static_cast<size_t>(T * nq * n) * sizeof(float);
    const size_t st_b  = (k > 0) ? (static_cast<size_t>(T * k * n) * sizeof(float)) : 0;
    float * eff_gs = (k > 0) ? d_g_stack : nullptr;
    float * dx_buf = accumulate_cur ? d_dx_scratch : d_g_cur;

    // Pairwise non-overlap check: every output/scratch vs every input and every other output/scratch.
    auto overlaps_any_input = [&](const void * p, size_t b) {
        return ranges_overlap(p, b, d_cur, cur_b) ||
               ranges_overlap(p, b, d_query, q_b) ||
               ranges_overlap(p, b, d_g_out, go_b) ||
               (k > 0 && ranges_overlap(p, b, d_stack, st_b));
    };
    if (overlaps_any_input(d_g_cur, cur_b)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (accumulate_cur && (overlaps_any_input(d_dx_scratch, cur_b) ||
                           ranges_overlap(d_dx_scratch, cur_b, d_g_cur, cur_b))) {
        return LaunchStatus::NOT_STARTED;
    }
    if (d_g_query) {
        if (overlaps_any_input(d_g_query, q_b) ||
            ranges_overlap(d_g_query, q_b, d_g_cur, cur_b) ||
            (accumulate_cur && ranges_overlap(d_g_query, q_b, d_dx_scratch, cur_b))) {
            return LaunchStatus::NOT_STARTED;
        }
    }
    if (eff_gs) {
        if (overlaps_any_input(eff_gs, st_b) ||
            ranges_overlap(eff_gs, st_b, d_g_cur, cur_b) ||
            (accumulate_cur && ranges_overlap(eff_gs, st_b, d_dx_scratch, cur_b)) ||
            (d_g_query && ranges_overlap(eff_gs, st_b, d_g_query, q_b))) {
            return LaunchStatus::NOT_STARTED;
        }
    }

    const size_t smem_bytes = static_cast<size_t>(2 * (k + 1)) * sizeof(double);
    if (smem_bytes > 48u * 1024u) {
        return LaunchStatus::NOT_STARTED;
    }

    bool wrote_any = false;
    if (d_g_query && !accumulate_query) {
        if (cudaMemsetAsync(d_g_query, 0, q_b, stream) != cudaSuccess) {
            return LaunchStatus::NOT_STARTED;
        }
        wrote_any = true;
    }
    for (int64_t off = 0; off < T; off += kMaxGridX) {
        const int64_t chunk = std::min<int64_t>(kMaxGridX, T - off);
        k_depth_mix_bwd_f32<<<static_cast<unsigned int>(chunk), kThreads, smem_bytes, stream>>>(
            d_cur, d_query, d_stack, d_g_out,
            n, off, chunk, nq, k,
            static_cast<double>(eps), static_cast<double>(scale),
            dx_buf, d_g_cur, d_g_query, eff_gs,
            accumulate_cur, accumulate_stack);
        if (cudaGetLastError() != cudaSuccess) {
            return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
        }
        wrote_any = true;
    }
    return LaunchStatus::OK;
}

// -----------------------------------------------------------------------------
// 7. QWEN4_ATTN_GATE_MUL backward
// -----------------------------------------------------------------------------

LaunchStatus qwen4_attn_gate_mul_bwd_f32(
        const float * d_cur,
        const float * d_q_full,
        const float * d_g_out,
        int64_t nel,
        int64_t head_dim,
        float * d_g_cur,
        float * d_g_q_full,
        bool accumulate,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!d_cur || !d_q_full || !d_g_out || !d_g_cur || !d_g_q_full) {
        return LaunchStatus::NOT_STARTED;
    }
    if (nel <= 0 || head_dim <= 0 || (nel % head_dim) != 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(2, nel)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t b1 = static_cast<size_t>(nel) * sizeof(float);
    const size_t b2 = static_cast<size_t>(2 * nel) * sizeof(float);
    if (ranges_overlap(d_g_cur, b1, d_cur, b1) ||
        ranges_overlap(d_g_cur, b1, d_q_full, b2) ||
        ranges_overlap(d_g_cur, b1, d_g_out, b1) ||
        ranges_overlap(d_g_q_full, b2, d_cur, b1) ||
        ranges_overlap(d_g_q_full, b2, d_q_full, b2) ||
        ranges_overlap(d_g_q_full, b2, d_g_out, b1) ||
        ranges_overlap(d_g_cur, b1, d_g_q_full, b2)) {
        return LaunchStatus::NOT_STARTED;
    }
    const unsigned int blocks = grid_stride_blocks(nel);
    if (accumulate) {
        k_qwen4_attn_gate_mul_bwd_f32<true><<<blocks, kThreads, 0, stream>>>(
            d_cur, d_q_full, d_g_out, nel, head_dim, d_g_cur, d_g_q_full);
    } else {
        k_qwen4_attn_gate_mul_bwd_f32<false><<<blocks, kThreads, 0, stream>>>(
            d_cur, d_q_full, d_g_out, nel, head_dim, d_g_cur, d_g_q_full);
    }
    return cudaGetLastError() == cudaSuccess ? LaunchStatus::OK : LaunchStatus::NOT_STARTED;
}

// -----------------------------------------------------------------------------
// 8. MUL_MAT_HILO / MUL_MAT_HILO_ID backward
// -----------------------------------------------------------------------------

LaunchStatus hilo_mul_mat_bwd_f32(
        cublasHandle_t cublas,
        const HiloTierDesc & w_hi,
        const HiloTierDesc & w_lo,
        const int32_t * d_perm,
        int64_t m_logical,
        int64_t K,
        int64_t expert_idx,
        const float * d_g_out,
        int64_t T,
        float * d_g_in,
        bool accumulate,
        HiloWorkspace & ws,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!cublas || !d_perm || !d_g_out || !d_g_in) {
        return LaunchStatus::NOT_STARTED;
    }
    if (m_logical <= 0 || K <= 0 || T < 0 || expert_idx < 0 || ws.row_blk <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (K > std::numeric_limits<int>::max() || T > std::numeric_limits<int>::max()) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!validate_hilo_tier(w_hi, K, expert_idx + 1, ws.row_blk, ws) ||
        !validate_hilo_tier(w_lo, K, expert_idx + 1, ws.row_blk, ws)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (T == 0) {
        return LaunchStatus::OK;
    }
    if (mul_overflow_i64(T, K) || mul_overflow_i64(T, m_logical)) {
        return LaunchStatus::NOT_STARTED;
    }
    const int64_t max_mr = std::min<int64_t>(ws.row_blk, std::max(w_hi.m, w_lo.m));
    if (max_mr == 0) {
        if (!accumulate) {
            if (ranges_overlap(d_g_in, static_cast<size_t>(T * K) * sizeof(float),
                               d_g_out, static_cast<size_t>(T * m_logical) * sizeof(float))) {
                return LaunchStatus::NOT_STARTED;
            }
            if (cudaMemsetAsync(d_g_in, 0, static_cast<size_t>(T * K) * sizeof(float), stream) != cudaSuccess) {
                return LaunchStatus::NOT_STARTED;
            }
        }
        return LaunchStatus::OK;
    }
    if (mul_overflow_i64(T, max_mr) || !ws.d_g_blk || ws.cap_g_blk < static_cast<size_t>(T * max_mr)) {
        return LaunchStatus::NOT_STARTED;
    }

    const size_t go_b   = static_cast<size_t>(T * m_logical) * sizeof(float);
    const size_t gin_b  = static_cast<size_t>(T * K) * sizeof(float);
    const size_t perm_b = static_cast<size_t>(w_hi.m + w_lo.m) * sizeof(int32_t);
    const size_t gblk_b = ws.cap_g_blk * sizeof(float);
    const size_t wblk_b = ws.cap_w_blk * sizeof(float);
    const size_t whi_b  = hilo_tier_bytes(w_hi, K, expert_idx + 1);
    const size_t wlo_b  = hilo_tier_bytes(w_lo, K, expert_idx + 1);
    if (whi_b == std::numeric_limits<size_t>::max() || wlo_b == std::numeric_limits<size_t>::max()) {
        return LaunchStatus::NOT_STARTED;
    }
    const bool need_wblk = (w_hi.m > 0 && w_hi.dtype != HiloDtype::F32) ||
                           (w_lo.m > 0 && w_lo.dtype != HiloDtype::F32);
    auto overlaps_input = [&](const void * p, size_t b) {
        return ranges_overlap(p, b, d_g_out, go_b) ||
               ranges_overlap(p, b, d_perm, perm_b) ||
               (whi_b > 0 && ranges_overlap(p, b, w_hi.d_data, whi_b)) ||
               (wlo_b > 0 && ranges_overlap(p, b, w_lo.d_data, wlo_b));
    };
    if (overlaps_input(d_g_in, gin_b) || overlaps_input(ws.d_g_blk, gblk_b) ||
        ranges_overlap(d_g_in, gin_b, ws.d_g_blk, gblk_b)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (need_wblk && (overlaps_input(ws.d_w_blk, wblk_b) ||
                      ranges_overlap(d_g_in, gin_b, ws.d_w_blk, wblk_b) ||
                      ranges_overlap(ws.d_g_blk, gblk_b, ws.d_w_blk, wblk_b))) {
        return LaunchStatus::NOT_STARTED;
    }

    CublasStreamGuard guard(cublas, stream);
    if (!guard.ok) {
        return LaunchStatus::NOT_STARTED;
    }

    bool wrote_any = false;
    if (!accumulate) {
        if (cudaMemsetAsync(d_g_in, 0, gin_b, stream) != cudaSuccess) {
            return LaunchStatus::NOT_STARTED;
        }
        wrote_any = true;
    }
    const float one = 1.0f;
    const HiloTierDesc * tiers[2] = { &w_hi, &w_lo };
    int64_t p_base = 0;
    for (int ti = 0; ti < 2; ++ti) {
        const HiloTierDesc & tier = *tiers[ti];
        for (int64_t r0 = 0; r0 < tier.m; r0 += ws.row_blk) {
            const int64_t mr = std::min<int64_t>(ws.row_blk, tier.m - r0);
            const float * d_w = nullptr;
            if (!prepare_hilo_tier_block(tier, ti, expert_idx, r0, mr, K, ws, d_w, stream)) {
                return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
            }
            const unsigned int gx = grid_stride_blocks(mr);
            for (int64_t toff = 0; toff < T; toff += kMaxGridY) {
                const int64_t tchunk = std::min<int64_t>(kMaxGridY, T - toff);
                const dim3 grid(gx, static_cast<unsigned int>(tchunk), 1u);
                k_hilo_gather_f32<<<grid, kThreads, 0, stream>>>(
                    d_g_out, d_perm + p_base + r0, T, m_logical, mr, toff, tchunk, ws.d_g_blk);
                if (cudaGetLastError() != cudaSuccess) {
                    return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
                }
            }
            wrote_any = true;
            if (cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            static_cast<int>(K), static_cast<int>(T), static_cast<int>(mr),
                            &one, d_w, static_cast<int>(K),
                            ws.d_g_blk, static_cast<int>(mr),
                            &one, d_g_in, static_cast<int>(K)) != CUBLAS_STATUS_SUCCESS) {
                return LaunchStatus::FAILED_AFTER_WRITE;
            }
        }
        p_base += tier.m;
    }
    return LaunchStatus::OK;
}

LaunchStatus hilo_mul_mat_id_bwd_f32(
        cublasHandle_t cublas,
        const HiloTierDesc & w_hi,
        const HiloTierDesc & w_lo,
        const int32_t * d_perm,
        bool per_expert_map,
        int64_t m_logical,
        int64_t K,
        int64_t E,
        const int32_t * active_exps,
        const int32_t * exp_offsets,
        int64_t n_active,
        const int32_t * d_slot_t,
        const int32_t * d_slot_rk,
        int64_t total_ns,
        int64_t n_used,
        int64_t T,
        int64_t x_ne1,
        const float * d_g_out,
        float * d_gx,
        bool accumulate,
        HiloWorkspace & ws,
        cudaStream_t stream) {
    if (cudaGetLastError() != cudaSuccess) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!cublas || !d_perm || !d_g_out || !d_gx) {
        return LaunchStatus::NOT_STARTED;
    }
    if (m_logical <= 0 || K <= 0 || E <= 0 || n_active < 0 || total_ns < 0 ||
        n_used <= 0 || T <= 0 || x_ne1 <= 0 || ws.row_blk <= 0) {
        return LaunchStatus::NOT_STARTED;
    }
    if (K > std::numeric_limits<int>::max()) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!validate_hilo_tier(w_hi, K, E, ws.row_blk, ws) ||
        !validate_hilo_tier(w_lo, K, E, ws.row_blk, ws)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (mul_overflow_i64(T, x_ne1) || mul_overflow_i64(T * x_ne1, K) ||
        mul_overflow_i64(T, n_used) || mul_overflow_i64(T * n_used, m_logical)) {
        return LaunchStatus::NOT_STARTED;
    }

    const size_t go_b = static_cast<size_t>(T * n_used * m_logical) * sizeof(float);
    const size_t gx_b = static_cast<size_t>(T * x_ne1 * K) * sizeof(float);
    const int64_t m_packed = w_hi.m + w_lo.m;
    if (per_expert_map && mul_overflow_i64(E, m_packed)) {
        return LaunchStatus::NOT_STARTED;
    }
    const size_t perm_b = static_cast<size_t>(per_expert_map ? (E * m_packed) : m_packed) * sizeof(int32_t);
    const size_t slot_b = static_cast<size_t>(total_ns) * sizeof(int32_t);
    const size_t whi_b  = hilo_tier_bytes(w_hi, K, E);
    const size_t wlo_b  = hilo_tier_bytes(w_lo, K, E);
    if (whi_b == std::numeric_limits<size_t>::max() || wlo_b == std::numeric_limits<size_t>::max()) {
        return LaunchStatus::NOT_STARTED;
    }
    auto overlaps_input = [&](const void * p, size_t b) {
        return ranges_overlap(p, b, d_g_out, go_b) ||
               ranges_overlap(p, b, d_perm, perm_b) ||
               (slot_b > 0 && ranges_overlap(p, b, d_slot_t, slot_b)) ||
               (slot_b > 0 && ranges_overlap(p, b, d_slot_rk, slot_b)) ||
               (whi_b > 0 && ranges_overlap(p, b, w_hi.d_data, whi_b)) ||
               (wlo_b > 0 && ranges_overlap(p, b, w_lo.d_data, wlo_b));
    };
    if (overlaps_input(d_gx, gx_b)) {
        return LaunchStatus::NOT_STARTED;
    }

    const int64_t max_mr = std::min<int64_t>(ws.row_blk, std::max(w_hi.m, w_lo.m));
    if (n_active == 0 || total_ns == 0 || max_mr == 0) {
        if (!accumulate) {
            if (cudaMemsetAsync(d_gx, 0, gx_b, stream) != cudaSuccess) {
                return LaunchStatus::NOT_STARTED;
            }
        }
        return LaunchStatus::OK;
    }
    if (!active_exps || !exp_offsets || !d_slot_t || !d_slot_rk) {
        return LaunchStatus::NOT_STARTED;
    }

    int64_t max_ns = 0;
    for (int64_t ai = 0; ai < n_active; ++ai) {
        const int32_t ex = active_exps[ai];
        const int64_t s0 = static_cast<int64_t>(exp_offsets[ai]);
        const int64_t s1 = static_cast<int64_t>(exp_offsets[ai + 1]);
        if (ex < 0 || static_cast<int64_t>(ex) >= E || s0 < 0 || s1 < s0 || s1 > total_ns) {
            return LaunchStatus::NOT_STARTED;
        }
        max_ns = std::max<int64_t>(max_ns, s1 - s0);
    }
    if (max_ns == 0) {
        if (!accumulate) {
            if (cudaMemsetAsync(d_gx, 0, gx_b, stream) != cudaSuccess) {
                return LaunchStatus::NOT_STARTED;
            }
        }
        return LaunchStatus::OK;
    }
    if (max_ns > std::numeric_limits<int>::max() ||
        mul_overflow_i64(max_ns, max_mr) || mul_overflow_i64(max_ns, K)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (!ws.d_g_blk || ws.cap_g_blk < static_cast<size_t>(max_ns * max_mr) ||
        !ws.d_gin_ex || ws.cap_gin_ex < static_cast<size_t>(max_ns * K)) {
        return LaunchStatus::NOT_STARTED;
    }

    const size_t gblk_b  = ws.cap_g_blk * sizeof(float);
    const size_t ginex_b = ws.cap_gin_ex * sizeof(float);
    const size_t wblk_b  = ws.cap_w_blk * sizeof(float);
    const bool need_wblk = (w_hi.m > 0 && w_hi.dtype != HiloDtype::F32) ||
                           (w_lo.m > 0 && w_lo.dtype != HiloDtype::F32);
    if (overlaps_input(ws.d_g_blk, gblk_b) || overlaps_input(ws.d_gin_ex, ginex_b) ||
        ranges_overlap(d_gx, gx_b, ws.d_g_blk, gblk_b) ||
        ranges_overlap(d_gx, gx_b, ws.d_gin_ex, ginex_b) ||
        ranges_overlap(ws.d_g_blk, gblk_b, ws.d_gin_ex, ginex_b)) {
        return LaunchStatus::NOT_STARTED;
    }
    if (need_wblk && (overlaps_input(ws.d_w_blk, wblk_b) ||
                      ranges_overlap(d_gx, gx_b, ws.d_w_blk, wblk_b) ||
                      ranges_overlap(ws.d_g_blk, gblk_b, ws.d_w_blk, wblk_b) ||
                      ranges_overlap(ws.d_gin_ex, ginex_b, ws.d_w_blk, wblk_b))) {
        return LaunchStatus::NOT_STARTED;
    }

    CublasStreamGuard guard(cublas, stream);
    if (!guard.ok) {
        return LaunchStatus::NOT_STARTED;
    }

    bool wrote_any = false;
    if (!accumulate) {
        if (cudaMemsetAsync(d_gx, 0, gx_b, stream) != cudaSuccess) {
            return LaunchStatus::NOT_STARTED;
        }
        wrote_any = true;
    }
    const float one  = 1.0f;
    const float zero = 0.0f;
    const HiloTierDesc * tiers[2] = { &w_hi, &w_lo };
    const unsigned int gx_k = grid_stride_blocks(K);

    for (int64_t ai = 0; ai < n_active; ++ai) {
        const int64_t ex = static_cast<int64_t>(active_exps[ai]);
        const int64_t s0 = static_cast<int64_t>(exp_offsets[ai]);
        const int64_t ns = static_cast<int64_t>(exp_offsets[ai + 1]) - s0;
        if (ns == 0) {
            continue;
        }
        const int32_t * perm_ex = d_perm + (per_expert_map ? (ex * m_packed) : 0);
        int64_t p_base = 0;
        bool first_blk = true;
        for (int ti = 0; ti < 2; ++ti) {
            const HiloTierDesc & tier = *tiers[ti];
            for (int64_t r0 = 0; r0 < tier.m; r0 += ws.row_blk) {
                const int64_t mr = std::min<int64_t>(ws.row_blk, tier.m - r0);
                const float * d_w = nullptr;
                if (!prepare_hilo_tier_block(tier, ti, ex, r0, mr, K, ws, d_w, stream)) {
                    return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
                }
                const unsigned int gx_mr = grid_stride_blocks(mr);
                for (int64_t soff = 0; soff < ns; soff += kMaxGridY) {
                    const int64_t schunk = std::min<int64_t>(kMaxGridY, ns - soff);
                    const dim3 grid(gx_mr, static_cast<unsigned int>(schunk), 1u);
                    k_hilo_gather_id_f32<<<grid, kThreads, 0, stream>>>(
                        d_g_out, perm_ex + p_base + r0, d_slot_t, d_slot_rk,
                        s0, ns, T, n_used, m_logical, mr, soff, schunk, ws.d_g_blk);
                    if (cudaGetLastError() != cudaSuccess) {
                        return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
                    }
                }
                const float beta = first_blk ? zero : one;
                if (cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                static_cast<int>(K), static_cast<int>(ns), static_cast<int>(mr),
                                &one, d_w, static_cast<int>(K),
                                ws.d_g_blk, static_cast<int>(mr),
                                &beta, ws.d_gin_ex, static_cast<int>(K)) != CUBLAS_STATUS_SUCCESS) {
                    return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
                }
                first_blk = false;
            }
            p_base += tier.m;
        }
        if (!first_blk) {
            for (int64_t soff = 0; soff < ns; soff += kMaxGridY) {
                const int64_t schunk = std::min<int64_t>(kMaxGridY, ns - soff);
                const dim3 grid(gx_k, static_cast<unsigned int>(schunk), 1u);
                k_hilo_scatter_add_f32<<<grid, kThreads, 0, stream>>>(
                    ws.d_gin_ex, d_slot_t, d_slot_rk, s0, ns, T, x_ne1, K, soff, schunk, d_gx);
                if (cudaGetLastError() != cudaSuccess) {
                    return wrote_any ? LaunchStatus::FAILED_AFTER_WRITE : LaunchStatus::NOT_STARTED;
                }
                wrote_any = true;
            }
        }
    }
    return LaunchStatus::OK;
}

} // namespace tape_misc
} // namespace amp
