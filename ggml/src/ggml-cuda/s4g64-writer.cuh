#pragma once

// K1: Production GPU kernels for D*H64 rotation and A8 / A4(Guard-A) / F16 activation writers.
// Zero SMEM, warp/half-warp register-only FWHT-64, arbitrary 3D/4D source strides.

#include "s4g64-common.cuh"

static __device__ __forceinline__ int64_t s4g64_act_src_off(
        int     t,
        int     K,
        int     ne11,
        int     ne12,
        int64_t s11,
        int64_t s12,
        int64_t s13) {
    if (s11 == (int64_t) K && s12 == (int64_t) ne11 * K && s13 == (int64_t) ne11 * ne12 * K) {
        return (int64_t) t * K;
    }
    const int i11 = t % ne11;
    const int rem = t / ne11;
    const int i12 = rem % ne12;
    const int i13 = rem / ne12;
    return (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13;
}

static __device__ __forceinline__ float4 s4g64_load_f4(const float * xp_lane) {
    if ((((uintptr_t) xp_lane) & 15u) == 0u) {
        return *((const float4 *) xp_lane);
    }
    return make_float4(xp_lane[0], xp_lane[1], xp_lane[2], xp_lane[3]);
}

// Standalone FP32 D*H64 rotation kernel (src -> dst_rot contiguous [N_tot, K]).
__global__ void k_s4g64_rotate_f32(
        const float * __restrict__ src,
        float *       __restrict__ dst_rot,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset) {
    const int hw_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int l16   = threadIdx.x & 15;
    const int nu    = K >> 6;
    if (hw_id >= nu) {
        return;
    }
    const int      b0     = hw_id << 6;
    const uint64_t d_bits = s4g64_dev_d64_bits(seed, g64_offset + hw_id);

    for (int t = blockIdx.y; t < N_tot; t += gridDim.y) {
        const float * xp = src + s4g64_act_src_off(t, K, ne11, ne12, s11, s12, s13) + b0;
        const float4  in = s4g64_load_f4(xp + 4 * l16);
        float v[4];
        s4g64_halfwarp_d_fwht64(in, d_bits, l16, v);
        float * yp = dst_rot + (size_t) t * K + b0 + 4 * l16;
        if ((((uintptr_t) yp) & 15u) == 0u) {
            *((float4 *) yp) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            yp[0] = v[0]; yp[1] = v[1]; yp[2] = v[2]; yp[3] = v[3];
        }
    }
}

// Fused D*H64 + symmetric A8 linear activation writer:
//   x_q [N_tot, K] int8_t in natural logical K order [-127, 127]
//   xs  [K/64, xs_stride] float scale per K64 group (transposed for coalesced decode/prefill loads)
__global__ void k_s4g64_write_a8(
        const float * __restrict__ src,
        int8_t *      __restrict__ x_q,
        float *       __restrict__ xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset) {
    const int hw_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int l16   = threadIdx.x & 15;
    const int nu    = K >> 6;
    if (hw_id >= nu) {
        return;
    }
    const int      b0     = hw_id << 6;
    const uint64_t d_bits = s4g64_dev_d64_bits(seed, g64_offset + hw_id);

    for (int t = blockIdx.y; t < N_tot; t += gridDim.y) {
        const float * xp = src + s4g64_act_src_off(t, K, ne11, ne12, s11, s12, s13) + b0;
        const float4  in = s4g64_load_f4(xp + 4 * l16);
        float v[4];
        s4g64_halfwarp_d_fwht64(in, d_bits, l16, v);

        const bool bad_local = (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3]));
        const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
        const bool bad_any = (__ballot_sync(hw_mask, bad_local) != 0u);

        float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float amax = bad_any ? 0.0f : s4g64_halfwarp_reduce_max(local_max);

        uint32_t pk = 0u;
        float scale = 0.0f;
        if (!bad_any && amax > 0.0f) {
            scale = amax * (1.0f / 127.0f);
            const float inv = 127.0f / amax;
            int q0 = __float2int_rn(v[0] * inv); q0 = max(-127, min(127, q0));
            int q1 = __float2int_rn(v[1] * inv); q1 = max(-127, min(127, q1));
            int q2 = __float2int_rn(v[2] * inv); q2 = max(-127, min(127, q2));
            int q3 = __float2int_rn(v[3] * inv); q3 = max(-127, min(127, q3));
            pk = ((uint32_t) (uint8_t) (int8_t) q0) |
                 (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                 (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                 (((uint32_t) (uint8_t) (int8_t) q3) << 24);
        }

        *((uint32_t *) (x_q + (size_t) t * K + b0 + 4 * l16)) = pk;
        if (l16 == 0) {
            xs[(size_t) hw_id * xs_stride + t] = scale;
        }
    }
}

// Fused D*H64 + A4 writer in canonical physical pi order:
//   x_s4 [N_tot, K / 8] uint32_t (8 words per K64 group, matching IMMA.16864 B-fragment order)
//   xs   [K/64, xs_stride] float scale per K64 group
// GUARD_A=true selects MSE-optimal multiplier over {1.00, 0.95, 0.90, 0.85}; GUARD_A=false uses 1.00 only.
// ALLOW_NEG8=false clamps to [-7, 7] (guaranteed compatible with A8(|q|<=7) == A4 exact identity).
template <bool GUARD_A = true, bool ALLOW_NEG8 = false>
__global__ void k_s4g64_write_a4(
        const float * __restrict__ src,
        uint32_t *    __restrict__ x_s4,
        float *       __restrict__ xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset) {
    const int hw_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int l16   = threadIdx.x & 15;
    const int nu    = K >> 6;
    if (hw_id >= nu) {
        return;
    }
    const int      b0     = hw_id << 6;
    const uint64_t d_bits = s4g64_dev_d64_bits(seed, g64_offset + hw_id);
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (int t = blockIdx.y; t < N_tot; t += gridDim.y) {
        const float * xp = src + s4g64_act_src_off(t, K, ne11, ne12, s11, s12, s13) + b0;
        const float4  in = s4g64_load_f4(xp + 4 * l16);
        float v[4];
        s4g64_halfwarp_d_fwht64(in, d_bits, l16, v);

        const bool bad_local = (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3]));
        const bool bad_any   = (__ballot_sync(hw_mask, bad_local) != 0u);
        float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float amax = bad_any ? 0.0f : s4g64_halfwarp_reduce_max(local_max);

        float best_d = 0.0f;
        int   best_q[4] = { 0, 0, 0, 0 };

        if (!bad_any && amax > 0.0f) {
            constexpr int q_min = ALLOW_NEG8 ? -8 : -7;
            constexpr int n_cands = GUARD_A ? 4 : 1;
            const float alphas[4] = { 1.00f, 0.95f, 0.90f, 0.85f };
            float best_sse = 1e38f;
            for (int c = 0; c < n_cands; ++c) {
                const float d = (amax * alphas[c]) * (1.0f / 7.0f);
                const float inv = 1.0f / d;
                int cq[4];
                float err = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int q = __float2int_rn(v[i] * inv);
                    q = max(q_min, min(7, q));
                    cq[i] = q;
                    const float df = v[i] - d * (float) q;
                    err += df * df;
                }
                const float tot_sse = GUARD_A ? s4g64_halfwarp_reduce_sum(err) : err;
                if (c == 0 || tot_sse < best_sse) {
                    best_sse = tot_sse;
                    best_d   = d;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        best_q[i] = cq[i];
                    }
                }
            }
        }

        // Pack 4 nibbles at byte lanes 0, 1, 2, 3 then combine with l16^4 partner in pi physical order.
        const uint32_t pat =
            ((uint32_t) best_q[0] & 0xFu) |
            (((uint32_t) best_q[1] & 0xFu) << 8) |
            (((uint32_t) best_q[2] & 0xFu) << 16) |
            (((uint32_t) best_q[3] & 0xFu) << 24);
        const uint32_t partner = __shfl_xor_sync(hw_mask, pat, 4);
        if ((l16 & 4) == 0) {
            const uint32_t packed = pat | (partner << 4);
            const int w_idx = ((l16 >> 3) << 2) | (l16 & 3);
            x_s4[(size_t) t * (K >> 3) + hw_id * 8 + w_idx] = packed;
        }
        if (l16 == 0) {
            xs[(size_t) hw_id * xs_stride + t] = best_d;
        }
    }
}

// Fused D*H64 + overflow-safe FP16 activation writer for W4A16 (HMMA.16816.F32.F16):
//   x_f16 [N_tot, K] __half in linear K order
//   xs    [K/64, xs_stride] float scale (1.0f unless |x_rot| > 2048.0f, in which case amax / 2048.0f)
__global__ void k_s4g64_write_f16(
        const float * __restrict__ src,
        __half *      __restrict__ x_f16,
        float *       __restrict__ xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset) {
    const int hw_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int l16   = threadIdx.x & 15;
    const int nu    = K >> 6;
    if (hw_id >= nu) {
        return;
    }
    const int      b0      = hw_id << 6;
    const uint64_t d_bits  = s4g64_dev_d64_bits(seed, g64_offset + hw_id);
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (int t = blockIdx.y; t < N_tot; t += gridDim.y) {
        const float * xp = src + s4g64_act_src_off(t, K, ne11, ne12, s11, s12, s13) + b0;
        const float4  in = s4g64_load_f4(xp + 4 * l16);
        float v[4];
        s4g64_halfwarp_d_fwht64(in, d_bits, l16, v);

        const bool bad_local = (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3]));
        const bool bad_any   = (__ballot_sync(hw_mask, bad_local) != 0u);
        float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float amax = bad_any ? 0.0f : s4g64_halfwarp_reduce_max(local_max);

        float scale = 0.0f;
        half2 h01 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        half2 h23 = h01;
        if (!bad_any && amax > 0.0f) {
            scale = (amax > 2048.0f) ? (amax * (1.0f / 2048.0f)) : 1.0f;
            const float inv = (amax > 2048.0f) ? (2048.0f / amax) : 1.0f;
            h01 = __halves2half2(__float2half(v[0] * inv), __float2half(v[1] * inv));
            h23 = __halves2half2(__float2half(v[2] * inv), __float2half(v[3] * inv));
        }

        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t *>(&h01);
        pk.y = *reinterpret_cast<const uint32_t *>(&h23);
        *((uint2 *) (x_f16 + (size_t) t * K + b0 + 4 * l16)) = pk;
        if (l16 == 0) {
            xs[(size_t) hw_id * xs_stride + t] = scale;
        }
    }
}

static inline void s4g64_launch_rotate_f32(
        const float * src,
        float *       dst_rot,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset,
        cudaStream_t  stream) {
    if (N_tot <= 0 || K <= 0) return;
    const int nu = K >> 6;
    const int blocks_x = (nu + 7) / 8;
    const int grid_y   = N_tot < 65535 ? N_tot : 65535;
    k_s4g64_rotate_f32<<<dim3(blocks_x, grid_y), 128, 0, stream>>>(
        src, dst_rot, K, ne11, ne12, N_tot, s11, s12, s13, seed, g64_offset);
}

static inline void s4g64_launch_write_a8(
        const float * src,
        int8_t *      x_q,
        float *       xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset,
        cudaStream_t  stream) {
    if (N_tot <= 0 || K <= 0) return;
    const int nu = K >> 6;
    const int blocks_x = (nu + 7) / 8;
    const int grid_y   = N_tot < 65535 ? N_tot : 65535;
    k_s4g64_write_a8<<<dim3(blocks_x, grid_y), 128, 0, stream>>>(
        src, x_q, xs, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13, seed, g64_offset);
}

template <bool GUARD_A = true, bool ALLOW_NEG8 = false>
static inline void s4g64_launch_write_a4(
        const float * src,
        uint32_t *    x_s4,
        float *       xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset,
        cudaStream_t  stream) {
    if (N_tot <= 0 || K <= 0) return;
    const int nu = K >> 6;
    const int blocks_x = (nu + 7) / 8;
    const int grid_y   = N_tot < 65535 ? N_tot : 65535;
    k_s4g64_write_a4<GUARD_A, ALLOW_NEG8><<<dim3(blocks_x, grid_y), 128, 0, stream>>>(
        src, x_s4, xs, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13, seed, g64_offset);
}

static inline void s4g64_launch_write_f16(
        const float * src,
        __half *      x_f16,
        float *       xs,
        int           K,
        int           ne11,
        int           ne12,
        int           N_tot,
        int           xs_stride,
        int64_t       s11,
        int64_t       s12,
        int64_t       s13,
        uint64_t      seed,
        int64_t       g64_offset,
        cudaStream_t  stream) {
    if (N_tot <= 0 || K <= 0) return;
    const int nu = K >> 6;
    const int blocks_x = (nu + 7) / 8;
    const int grid_y   = N_tot < 65535 ? N_tot : 65535;
    k_s4g64_write_f16<<<dim3(blocks_x, grid_y), 128, 0, stream>>>(
        src, x_f16, xs, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13, seed, g64_offset);
}
