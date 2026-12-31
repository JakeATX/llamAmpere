// Ampere (sm_80 / sm_86 / sm_89) Dense NVFP4 Per-Row Symmetric W8A8 INT8 Tensor-Core Prefill.
// All kernels are original implementations targeting PTX cp.async / ldmatrix / mma.m16n8k32.s8.

#include "nvfp4-w8a8-pf.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
#include "ggml-defaults.h"
#include "mmq-nvfp4-ampere.cuh"
#include "whole-graph.cuh"
#endif

namespace nvfp4_w8a8_pf {

// Self-contained device helpers (safe for both standalone builds and ggml builds).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ float ue4m3_to_f32(const uint8_t u) {
#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
    return nvfp4_ue4m3_to_fp32_fast(u);
#else
    const uint32_t x     = static_cast<uint32_t>(u) & 0x7Fu;
    const uint32_t is_sn = x < 8u;
    const uint32_t base  = is_sn ? 0x3C000000u : 0x3B800000u;
    const float    sub   = is_sn ? 0.0078125f  : 0.0f;
    const float    val   = __fsub_rn(__uint_as_float(base + (x << 20)), sub);
    return (x == 0x7Fu) ? 0.0f : val;
#endif
}

static __device__ __forceinline__ int f2i_rn(const float x) {
#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
    return nvfp4_magic_f2i(x);
#else
    return __float_as_int(__fadd_rn(x, 12582912.0f)) - 0x4B400000;
#endif
}

static __device__ __forceinline__ int2 lut_i8_pair(
        const uint32_t q4, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
    return nvfp4_lut_i8_regs(q4, t0, t1, t2, t3);
#else
    const uint32_t idx = q4 & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, idx);
    const uint32_t hi0 = __byte_perm(t2, t3, idx);
    const uint32_t lo1 = __byte_perm(t0, t1, idx >> 16);
    const uint32_t hi1 = __byte_perm(t2, t3, idx >> 16);
    const uint32_t m0  = __byte_perm(lo0, hi0, sel);
    const uint32_t m1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(
        static_cast<int>(__byte_perm(m0, m1, 0x6420u)),
        static_cast<int>(__byte_perm(m0, m1, 0x7531u)));
#endif
}

static __device__ __forceinline__ void cp_async_cg16(void * smem_dst, const void * gmem_src, const bool pred) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(pred ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr));
}

static __device__ __forceinline__ void mma_s8_m16n8k32(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t pack4_u8(const int a, const int b, const int c, const int d) {
    return (static_cast<uint32_t>(a & 0xFF))       |
           (static_cast<uint32_t>(b & 0xFF) <<  8) |
           (static_cast<uint32_t>(c & 0xFF) << 16) |
           (static_cast<uint32_t>(d & 0xFF) << 24);
}

#endif // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// Kernel 1: On-the-fly NVFP4 -> row-major INT8 + per-row FP32 scale s_w[row]
//   - 4 warps/CTA (128 threads), 1 warp per row.
//   - Pass 1 scans UE4M3 sub-block scales (4 bytes/block -> tiny, L1-cached).
//   - Pass 2 builds exact 16-entry signed INT8 nibble LUT per sub-block via
//     PRMT and writes 4x16B coalesced uint4 stores per block (64 bytes).
//   - Absorbs optional scalar tensor scale_2 once per row into s_w[row].
// ---------------------------------------------------------------------------
template <int WCEIL>
static __global__ void __launch_bounds__(128, 4) k_nvfp4_unpack_row_i8(
        const uint8_t * __restrict__ w_base,
        const int64_t stride_blk,
        int8_t * __restrict__ w_i8,
        float * __restrict__ s_w,
        const int M,
        const int K,
        const float * __restrict__ s_tensor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= M) {
        return;
    }

    const int nb = K >> 6; // K % 64 == 0
    const uint8_t * w_row = w_base + static_cast<int64_t>(row) * (stride_blk * 36);
    uint4 * out_row = reinterpret_cast<uint4 *>(w_i8 + static_cast<int64_t>(row) * K);

    // Pass 1: find max UE4M3 scale across the row (fast branchless byte max).
    uint32_t d_u8_max = 0u;
    for (int b = lane; b < nb; b += 32) {
        const uint32_t d4 = *reinterpret_cast<const uint32_t *>(w_row + b * 36);
        // Mask sign bit; map UE4M3 NaN (0x7F) to 0 so it never dominates the scale.
        const uint32_t c0 = d4 & 0x7Fu;
        const uint32_t c1 = (d4 >> 8) & 0x7Fu;
        const uint32_t c2 = (d4 >> 16) & 0x7Fu;
        const uint32_t c3 = (d4 >> 24) & 0x7Fu;
        d_u8_max = max(d_u8_max, (c0 == 0x7Fu) ? 0u : c0);
        d_u8_max = max(d_u8_max, (c1 == 0x7Fu) ? 0u : c1);
        d_u8_max = max(d_u8_max, (c2 == 0x7Fu) ? 0u : c2);
        d_u8_max = max(d_u8_max, (c3 == 0x7Fu) ? 0u : c3);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d_u8_max = max(d_u8_max, __shfl_xor_sync(0xFFFFFFFFu, d_u8_max, o, 32));
    }

    const float d_max = ue4m3_to_f32(static_cast<uint8_t>(d_u8_max));
    const float w_max = d_max * 12.0f;
    const bool  ok    = d_max > 0.0f;
    const float inv_s = ok ? (127.0f / w_max) : 0.0f;

    if (lane == 0) {
        const float es = s_tensor ? __ldg(s_tensor) : 1.0f;
        const float step = (WCEIL == 120) ? (d_max * 0.1f) : (w_max * (1.0f / 127.0f));
        s_w[row] = ok ? (step * es) : 0.0f;
    }

    // Pass 2: decode each 64-weight NVFP4 block into 4x16B INT8 stores.
    for (int b = lane; b < nb; b += 32) {
        const uint8_t * bp = w_row + b * 36;
        const uint32_t d4  = *reinterpret_cast<const uint32_t *>(bp);
        const uint8_t * qs = bp + 4;

#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float d_j = ue4m3_to_f32(static_cast<uint8_t>((d4 >> (sb * 8)) & 0xFFu));
            const float f   = ok ? ((WCEIL == 120) ? (10.0f * (d_j / d_max)) : (d_j * inv_s)) : 0.0f;

            // Exact rounded signed int8 magnitudes for kvalues_fp4 = {0, 1, 2, 3, 4, 6, 8, 12}.
            const int m1  = f2i_rn(f);
            const int m2  = f2i_rn(f * 2.0f);
            const int m3  = f2i_rn(f * 3.0f);
            const int m4  = f2i_rn(f * 4.0f);
            const int m6  = f2i_rn(f * 6.0f);
            const int m8  = f2i_rn(f * 8.0f);
            const int m12 = f2i_rn(f * 12.0f);

            const uint32_t tp0 = pack4_u8(0,  m1,  m2,  m3);
            const uint32_t tp1 = pack4_u8(m4, m6,  m8,  m12);
            const uint32_t tn0 = pack4_u8(0, -m1, -m2, -m3);
            const uint32_t tn1 = pack4_u8(-m4,-m6, -m8, -m12);

            uint32_t q0, q1;
            memcpy(&q0, qs + sb * 8,     4);
            memcpy(&q1, qs + sb * 8 + 4, 4);

            const int2 r0 = lut_i8_pair(q0, tp0, tp1, tn0, tn1);
            const int2 r1 = lut_i8_pair(q1, tp0, tp1, tn0, tn1);

            // block_nvfp4 sub-block order: elems 0..7 = low nibbles, elems 8..15 = high nibbles.
            out_row[b * 4 + sb] = make_uint4(
                static_cast<uint32_t>(r0.x),
                static_cast<uint32_t>(r1.x),
                static_cast<uint32_t>(r0.y),
                static_cast<uint32_t>(r1.y));
        }
    }
#else
    (void) w_base; (void) stride_blk; (void) w_i8; (void) s_w; (void) M; (void) K; (void) s_tensor;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Per-token symmetric INT8 activation quantization + FP32 scale s_a[tok]
//   - 1-pass register-buffered path for K <= 8192 (covers K=4096, 6656).
//   - 2-pass streaming path for K > 8192 (covers K=19968).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float block_reduce_max_bad(float amax, bool bad, float * s_amax, int * s_bad) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o, 32));
    }
    bad = __any_sync(0xFFFFFFFFu, bad);
    if (lane == 0) {
        s_amax[warp] = amax;
        s_bad[warp]  = bad ? 1 : 0;
    }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = blockDim.x >> 5;
        float wa = lane < nwarps ? s_amax[lane] : 0.0f;
        int   wb = lane < nwarps ? s_bad[lane]  : 0;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            wa = fmaxf(wa, __shfl_xor_sync(0xFFFFFFFFu, wa, o, 32));
            wb |= __shfl_xor_sync(0xFFFFFFFFu, wb, o, 32);
        }
        if (lane == 0) {
            s_amax[0] = wa;
            s_bad[0]  = wb;
        }
    }
    __syncthreads();
    return s_amax[0];
}

static __global__ void __launch_bounds__(256, 4) k_quant_act_i8_1pass(
        const float * __restrict__ x,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) {
        return;
    }
    const int tid  = threadIdx.x;
    const int n_f4 = K >> 2;
    const float4 * xr = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(tok) * K);
    uint32_t * yr     = reinterpret_cast<uint32_t *>(x_i8 + static_cast<int64_t>(tok) * K);

    float4 v[8];
    float amax = 0.0f;
    bool  bad  = false;
    int   cnt  = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int idx = tid + r * 256;
        if (idx < n_f4) {
            const float4 f = xr[idx];
            v[r] = f;
            cnt  = r + 1;
            const bool ok0 = isfinite(f.x);
            const bool ok1 = isfinite(f.y);
            const bool ok2 = isfinite(f.z);
            const bool ok3 = isfinite(f.w);
            bad |= !(ok0 && ok1 && ok2 && ok3);
            amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                                     fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f)));
        }
    }

    __shared__ float s_amax[8];
    __shared__ int   s_bad[8];
    const float row_amax = block_reduce_max_bad(amax, bad, s_amax, s_bad);
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (127.0f / row_amax) : 0.0f;

    if (tid == 0) {
        s_a[tok] = row_bad ? __int_as_float(0x7FC00000) : (ok ? (row_amax * (1.0f / 127.0f)) : 0.0f);
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < cnt) {
            const float4 f = v[r];
            const int q0 = isfinite(f.x) ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
            const int q1 = isfinite(f.y) ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
            const int q2 = isfinite(f.z) ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
            const int q3 = isfinite(f.w) ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
            yr[tid + r * 256] = pack4_u8(q0, q1, q2, q3);
        }
    }
#else
    (void) x; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_quant_act_i8_2pass(
        const float * __restrict__ x,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) {
        return;
    }
    const int tid  = threadIdx.x;
    const int n_f4 = K >> 2;
    const float4 * xr = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(tok) * K);
    uint32_t * yr     = reinterpret_cast<uint32_t *>(x_i8 + static_cast<int64_t>(tok) * K);

    float amax = 0.0f;
    bool  bad  = false;
    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 f = xr[idx];
        const bool ok0 = isfinite(f.x);
        const bool ok1 = isfinite(f.y);
        const bool ok2 = isfinite(f.z);
        const bool ok3 = isfinite(f.w);
        bad |= !(ok0 && ok1 && ok2 && ok3);
        amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                                 fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f)));
    }

    __shared__ float s_amax[8];
    __shared__ int   s_bad[8];
    const float row_amax = block_reduce_max_bad(amax, bad, s_amax, s_bad);
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (127.0f / row_amax) : 0.0f;

    if (tid == 0) {
        s_a[tok] = row_bad ? __int_as_float(0x7FC00000) : (ok ? (row_amax * (1.0f / 127.0f)) : 0.0f);
    }

    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 f = xr[idx];
        const int q0 = isfinite(f.x) ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
        const int q1 = isfinite(f.y) ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
        const int q2 = isfinite(f.z) ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
        const int q3 = isfinite(f.w) ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
        yr[idx] = pack4_u8(q0, q1, q2, q3);
    }
#else
    (void) x; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2b: Fused SwiGLU -> per-token symmetric INT8 activation quantization
//   - Optional F32 output skipped when glu_f32_opt == nullptr (eliminates 163 MB write + 326 MB re-read
//     for Muse Glimmer K=19968 @ N=2048).
//   - Single-pass SMEM path for K <= 24576 (covers K=19968 in 78 KiB SMEM on sm_80/sm_86/sm_89).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float silu_f32(const float x) {
    return x / (1.0f + expf(-x));
}

static __global__ void __launch_bounds__(512, 1) k_swiglu_quant_act_i8_smem(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ glu_out,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float s_val[];
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) {
        return;
    }
    const int tid  = threadIdx.x;
    const int n_f4 = K >> 2;
    const int64_t row_off = static_cast<int64_t>(tok) * K;
    const float4 * gr = reinterpret_cast<const float4 *>(gate + row_off);
    const float4 * ur = reinterpret_cast<const float4 *>(up   + row_off);
    float4 * sr       = reinterpret_cast<float4 *>(s_val);
    float4 * dr       = glu_out ? reinterpret_cast<float4 *>(glu_out + row_off) : nullptr;
    uint32_t * yr     = reinterpret_cast<uint32_t *>(x_i8 + row_off);

    float amax = 0.0f;
    bool  bad  = false;
    for (int idx = tid; idx < n_f4; idx += 512) {
        const float4 g = gr[idx];
        const float4 u = ur[idx];
        const float4 v = make_float4(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y,
            silu_f32(g.z) * u.z,
            silu_f32(g.w) * u.w);
        sr[idx] = v;
        if (dr) {
            dr[idx] = v;
        }
        const bool ok0 = isfinite(v.x);
        const bool ok1 = isfinite(v.y);
        const bool ok2 = isfinite(v.z);
        const bool ok3 = isfinite(v.w);
        bad |= !(ok0 && ok1 && ok2 && ok3);
        amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(v.x) : 0.0f, ok1 ? fabsf(v.y) : 0.0f),
                                 fmaxf(ok2 ? fabsf(v.z) : 0.0f, ok3 ? fabsf(v.w) : 0.0f)));
    }

    __shared__ float s_amax[16];
    __shared__ int   s_bad[16];
    const float row_amax = block_reduce_max_bad(amax, bad, s_amax, s_bad);
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (127.0f / row_amax) : 0.0f;

    if (tid == 0) {
        s_a[tok] = row_bad ? __int_as_float(0x7FC00000) : (ok ? (row_amax * (1.0f / 127.0f)) : 0.0f);
    }

    for (int idx = tid; idx < n_f4; idx += 512) {
        const float4 v = sr[idx];
        const int q0 = isfinite(v.x) ? f2i_rn(fminf(fmaxf(v.x * inv, -127.0f), 127.0f)) : 0;
        const int q1 = isfinite(v.y) ? f2i_rn(fminf(fmaxf(v.y * inv, -127.0f), 127.0f)) : 0;
        const int q2 = isfinite(v.z) ? f2i_rn(fminf(fmaxf(v.z * inv, -127.0f), 127.0f)) : 0;
        const int q3 = isfinite(v.w) ? f2i_rn(fminf(fmaxf(v.w * inv, -127.0f), 127.0f)) : 0;
        yr[idx] = pack4_u8(q0, q1, q2, q3);
    }
#else
    (void) gate; (void) up; (void) glu_out; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_swiglu_quant_act_i8_2pass(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ glu_out,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) {
        return;
    }
    const int tid  = threadIdx.x;
    const int n_f4 = K >> 2;
    const int64_t row_off = static_cast<int64_t>(tok) * K;
    const float4 * gr = reinterpret_cast<const float4 *>(gate + row_off);
    const float4 * ur = reinterpret_cast<const float4 *>(up   + row_off);
    float4 * dr       = glu_out ? reinterpret_cast<float4 *>(glu_out + row_off) : nullptr;
    uint32_t * yr     = reinterpret_cast<uint32_t *>(x_i8 + row_off);

    float amax = 0.0f;
    bool  bad  = false;
    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 g = gr[idx];
        const float4 u = ur[idx];
        const float4 v = make_float4(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y,
            silu_f32(g.z) * u.z,
            silu_f32(g.w) * u.w);
        if (dr) {
            dr[idx] = v;
        }
        const bool ok0 = isfinite(v.x);
        const bool ok1 = isfinite(v.y);
        const bool ok2 = isfinite(v.z);
        const bool ok3 = isfinite(v.w);
        bad |= !(ok0 && ok1 && ok2 && ok3);
        amax = fmaxf(amax, fmaxf(fmaxf(ok0 ? fabsf(v.x) : 0.0f, ok1 ? fabsf(v.y) : 0.0f),
                                 fmaxf(ok2 ? fabsf(v.z) : 0.0f, ok3 ? fabsf(v.w) : 0.0f)));
    }

    __shared__ float s_amax[8];
    __shared__ int   s_bad[8];
    const float row_amax = block_reduce_max_bad(amax, bad, s_amax, s_bad);
    const bool  row_bad  = s_bad[0] != 0;
    const bool  ok       = row_amax >= 1e-30f;
    const float inv      = ok ? (127.0f / row_amax) : 0.0f;

    if (tid == 0) {
        s_a[tok] = row_bad ? __int_as_float(0x7FC00000) : (ok ? (row_amax * (1.0f / 127.0f)) : 0.0f);
    }

    for (int idx = tid; idx < n_f4; idx += 256) {
        const float4 v = dr ? dr[idx] : make_float4(
            silu_f32(gr[idx].x) * ur[idx].x,
            silu_f32(gr[idx].y) * ur[idx].y,
            silu_f32(gr[idx].z) * ur[idx].z,
            silu_f32(gr[idx].w) * ur[idx].w);
        const int q0 = isfinite(v.x) ? f2i_rn(fminf(fmaxf(v.x * inv, -127.0f), 127.0f)) : 0;
        const int q1 = isfinite(v.y) ? f2i_rn(fminf(fmaxf(v.y * inv, -127.0f), 127.0f)) : 0;
        const int q2 = isfinite(v.z) ? f2i_rn(fminf(fmaxf(v.z * inv, -127.0f), 127.0f)) : 0;
        const int q3 = isfinite(v.w) ? f2i_rn(fminf(fmaxf(v.w * inv, -127.0f), 127.0f)) : 0;
        yr[idx] = pack4_u8(q0, q1, q2, q3);
    }
#else
    (void) gate; (void) up; (void) glu_out; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

// ---------------------------------------------------------------------------
// Group-128 Kernels (Default ON: eliminates cross-K activation outlier crush!)
//   - Single-pass register-only NVFP4 unpack (1 warp = 4 groups of 128 weights, 0 SMEM, 0 barriers)
//   - Single-pass register-only activation & SwiGLU quant (1 warp = 1 group of 128, 0 SMEM, 0 barriers)
//   - Zero-bank-conflict 128x128x128_S3 GEMM with magic_i2f epilogue once per BK=128 chunk
//   - Scale layout: s_w[kb * M + row], s_a[kb * N + tok] (coalesced cp.async loads)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void cp_async_ca4(void * smem_dst, const void * gmem_src, const bool pred) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(pred ? 4 : 0) : "memory");
}

static __device__ __forceinline__ void mma_s8_m16n8k32_seed(
        int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int bias) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(bias));
}

template <int WCEIL>
static __global__ void __launch_bounds__(128, 4) k_nvfp4_unpack_g128_i8(
        const uint8_t * __restrict__ w_base,
        const int64_t stride_blk,
        int8_t * __restrict__ w_i8,
        float * __restrict__ s_w,
        const int M,
        const int K,
        const float * __restrict__ s_tensor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= M) {
        return;
    }

    const int n_grp = K >> 7; // K % 128 == 0
    const int sub_g = lane >> 3; // 0..3 (4 groups per warp step)
    const int sub_i = lane & 7;  // 0..7 (8 sub-blocks of 16 per 128-group)
    const int blk_in_g = sub_i >> 2;
    const int sb_in_b  = sub_i & 3;
    const uint8_t * w_row = w_base + static_cast<int64_t>(row) * (stride_blk * 36);
    uint4 * out_row = reinterpret_cast<uint4 *>(w_i8 + static_cast<int64_t>(row) * K);
    const float es = s_tensor ? __ldg(s_tensor) : 1.0f;

    for (int g0 = 0; g0 < n_grp; g0 += 4) {
        const int g = g0 + sub_g;
        uint32_t d_u8 = 0u;
        uint32_t q0 = 0u, q1 = 0u;
        if (g < n_grp) {
            const uint8_t * bp = w_row + static_cast<int64_t>(g * 2 + blk_in_g) * 36;
            const uint32_t d4 = *reinterpret_cast<const uint32_t *>(bp);
            d_u8 = (d4 >> (sb_in_b * 8)) & 0x7Fu;
            if (d_u8 == 0x7Fu) { d_u8 = 0u; }
            memcpy(&q0, bp + 4 + sb_in_b * 8,     4);
            memcpy(&q1, bp + 4 + sb_in_b * 8 + 4, 4);
        }
        // Warp-sub-group (8 threads) max of d_u8 in registers (0 SMEM, 0 barriers, 1 pass).
        uint32_t d_max_u8 = d_u8;
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 4, 32));
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 2, 32));
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 1, 32));

        if (g < n_grp) {
            const float d_max = ue4m3_to_f32(static_cast<uint8_t>(d_max_u8));
            const float w_max = d_max * 12.0f;
            const bool  ok    = d_max > 0.0f;
            const float inv_s = ok ? (127.0f / w_max) : 0.0f;
            if (sub_i == 0) {
                const float step = (WCEIL == 120) ? (d_max * 0.1f) : (w_max * (1.0f / 127.0f));
                s_w[static_cast<int64_t>(g) * M + row] = ok ? (step * es) : 0.0f;
            }
            const float d_j = ue4m3_to_f32(static_cast<uint8_t>(d_u8));
            // WCEIL=120: 10*(d_j/d_max) makes dominant (d_j==d_max) and half-scale sub-blocks bit-exact integers.
            const float f   = ok ? ((WCEIL == 120) ? (10.0f * (d_j / d_max)) : (d_j * inv_s)) : 0.0f;
            const int m1  = f2i_rn(f);
            const int m2  = f2i_rn(f * 2.0f);
            const int m3  = f2i_rn(f * 3.0f);
            const int m4  = f2i_rn(f * 4.0f);
            const int m6  = f2i_rn(f * 6.0f);
            const int m8  = f2i_rn(f * 8.0f);
            const int m12 = f2i_rn(f * 12.0f);

            const uint32_t tp0 = pack4_u8(0,  m1,  m2,  m3);
            const uint32_t tp1 = pack4_u8(m4, m6,  m8,  m12);
            const uint32_t tn0 = pack4_u8(0, -m1, -m2, -m3);
            const uint32_t tn1 = pack4_u8(-m4,-m6, -m8, -m12);

            const int2 r0 = lut_i8_pair(q0, tp0, tp1, tn0, tn1);
            const int2 r1 = lut_i8_pair(q1, tp0, tp1, tn0, tn1);
            out_row[g * 8 + sub_i] = make_uint4(
                static_cast<uint32_t>(r0.x),
                static_cast<uint32_t>(r1.x),
                static_cast<uint32_t>(r0.y),
                static_cast<uint32_t>(r1.y));
        }
    }
#else
    (void) w_base; (void) stride_blk; (void) w_i8; (void) s_w; (void) M; (void) K; (void) s_tensor;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_quant_act_g128_i8(
        const float * __restrict__ x,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_grp = K >> 7;
    const int gwarp = (static_cast<int>(blockIdx.x) * 8) + (threadIdx.x >> 5);
    const int total = N * n_grp;
    if (gwarp >= total) {
        return;
    }
    const int tok  = gwarp / n_grp;
    const int g    = gwarp - tok * n_grp;
    const int lane = threadIdx.x & 31;
    const int64_t off_f4 = (static_cast<int64_t>(tok) * K + g * 128) >> 2;
    const float4 f = reinterpret_cast<const float4 *>(x)[off_f4 + lane];

    const bool ok0 = isfinite(f.x), ok1 = isfinite(f.y), ok2 = isfinite(f.z), ok3 = isfinite(f.w);
    const bool bad = __any_sync(0xFFFFFFFFu, !(ok0 && ok1 && ok2 && ok3));
    float amax = fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                       fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o, 32));
    }
    const bool  ok  = amax >= 1e-30f;
    const float inv = ok ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        s_a[static_cast<int64_t>(g) * N + tok] = bad ? __int_as_float(0x7FC00000) : (ok ? (amax * (1.0f / 127.0f)) : 0.0f);
    }
    const int q0 = ok0 ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
    const int q1 = ok1 ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
    const int q2 = ok2 ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
    const int q3 = ok3 ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
    reinterpret_cast<uint32_t *>(x_i8)[off_f4 + lane] = pack4_u8(q0, q1, q2, q3);
#else
    (void) x; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_swiglu_quant_act_g128_i8(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ glu_out,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_grp = K >> 7;
    const int gwarp = (static_cast<int>(blockIdx.x) * 8) + (threadIdx.x >> 5);
    const int total = N * n_grp;
    if (gwarp >= total) {
        return;
    }
    const int tok  = gwarp / n_grp;
    const int g    = gwarp - tok * n_grp;
    const int lane = threadIdx.x & 31;
    const int64_t off_f4 = (static_cast<int64_t>(tok) * K + g * 128) >> 2;
    const float4 gv = reinterpret_cast<const float4 *>(gate)[off_f4 + lane];
    const float4 uv = reinterpret_cast<const float4 *>(up)[off_f4 + lane];
    const float4 f  = make_float4(
        silu_f32(gv.x) * uv.x,
        silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z,
        silu_f32(gv.w) * uv.w);
    if (glu_out) {
        reinterpret_cast<float4 *>(glu_out)[off_f4 + lane] = f;
    }

    const bool ok0 = isfinite(f.x), ok1 = isfinite(f.y), ok2 = isfinite(f.z), ok3 = isfinite(f.w);
    const bool bad = __any_sync(0xFFFFFFFFu, !(ok0 && ok1 && ok2 && ok3));
    float amax = fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                       fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o, 32));
    }
    const bool  ok  = amax >= 1e-30f;
    const float inv = ok ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        s_a[static_cast<int64_t>(g) * N + tok] = bad ? __int_as_float(0x7FC00000) : (ok ? (amax * (1.0f / 127.0f)) : 0.0f);
    }
    const int q0 = ok0 ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
    const int q1 = ok1 ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
    const int q2 = ok2 ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
    const int q3 = ok3 ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
    reinterpret_cast<uint32_t *>(x_i8)[off_f4 + lane] = pack4_u8(q0, q1, q2, q3);
#else
    (void) gate; (void) up; (void) glu_out; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

// Group-128 GEMM: identical zero-bank-conflict cp.async + ldmatrix.x4 geometry as cfg=4 (128x128x128_S3),
// with magic_i2f bias seeded into IMMA and one FP32 FMA epilogue per BK=128 group.
// SMEM = 3 * (128*128 + 128*128 + 128*4 + 128*4) = 101,376 B (exact sm_80/sm_86/sm_89 dynamic SMEM cap).
template <int BM, int BN, int STAGES, int NTHR, int MINB>
static constexpr int gemm_g128_smem_bytes() {
    return STAGES * (BM * 128 + BN * 128 + BM * 4 + BN * 4);
}

template <int BM, int BN, int STAGES, int NTHR, int MINB>
static __global__ void __launch_bounds__(NTHR, MINB) k_nvfp4_w8a8_gemm_g128(
        const int8_t * __restrict__ A,
        const float * __restrict__ s_w,
        const int8_t * __restrict__ B,
        const float * __restrict__ s_a,
        float * __restrict__ Y,
        const int64_t ldy,
        const int M,
        const int N,
        const int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK      = 128;
    constexpr int CH16    = 8;
    constexpr int SW_MASK = 7;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int SW_BYTES= BM * 4;
    constexpr int SA_BYTES= BN * 4;
    constexpr int SB      = A_BYTES + B_BYTES + SW_BYTES + SA_BYTES;

    constexpr int NWARPS  = NTHR / 32;
    constexpr int M_WARPS = (BM == 128 && BN == 64) ? 4 : 2;
    constexpr int N_WARPS = NWARPS / M_WARPS;
    constexpr int WM      = BM / M_WARPS;
    constexpr int WN      = BN / N_WARPS;
    constexpr int MT      = WM / 16;
    constexpr int NT      = WN / 8;
    constexpr int NP      = NT / 2;

    constexpr int A_PASS  = (A_BYTES / 16) / NTHR;
    constexpr int B_PASS  = (B_BYTES / 16) / NTHR;

    extern __shared__ __align__(16) uint8_t smem[];

    const int grid_m = static_cast<int>(gridDim.x);
    const int grid_n = static_cast<int>(gridDim.y);
    int m_tile = static_cast<int>(blockIdx.x);
    int n_tile = static_cast<int>(blockIdx.y);
    if (grid_n > 1 && grid_m >= 8) {
        constexpr int GROUP_M = 8;
        const int lin        = n_tile * grid_m + m_tile;
        const int group_size = GROUP_M * grid_n;
        const int group_id   = lin / group_size;
        const int first_m    = group_id * GROUP_M;
        const int cur_gm     = min(GROUP_M, grid_m - first_m);
        const int in_group   = lin - group_id * group_size;
        m_tile = first_m + (in_group % cur_gm);
        n_tile = in_group / cur_gm;
    }

    const int m0   = m_tile * BM;
    const int n0   = n_tile * BN;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = warp / N_WARPS;
    const int wn   = warp % N_WARPS;
    const int nk   = K >> 7;

    const int8_t * a_src[A_PASS];
    int            a_dst[A_PASS];
    bool           a_ok[A_PASS];
#pragma unroll
    for (int r = 0; r < A_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int row = i / CH16;
        const int c16 = i & SW_MASK;
        a_ok[r]  = (m0 + row) < M;
        a_src[r] = A + (a_ok[r] ? static_cast<int64_t>(m0 + row) * K : 0) + c16 * 16;
        a_dst[r] = row * BK + ((c16 ^ (row & SW_MASK)) * 16);
    }

    const int8_t * b_src[B_PASS];
    int            b_dst[B_PASS];
    bool           b_ok[B_PASS];
#pragma unroll
    for (int r = 0; r < B_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int col = i / CH16;
        const int c16 = i & SW_MASK;
        b_ok[r]  = (n0 + col) < N;
        b_src[r] = B + (b_ok[r] ? static_cast<int64_t>(n0 + col) * K : 0) + c16 * 16;
        b_dst[r] = A_BYTES + col * BK + ((c16 ^ (col & SW_MASK)) * 16);
    }

    const bool sw_ok = tid < BM && (m0 + tid) < M;
    const bool sa_ok = tid >= BM && tid < BM + BN && (n0 + (tid - BM)) < N;

    auto load_stage = [&](const int kb, const int slot) {
        uint8_t * st = smem + slot * SB;
        const int64_t k_off = static_cast<int64_t>(kb) * BK;
#pragma unroll
        for (int r = 0; r < A_PASS; ++r) {
            cp_async_cg16(st + a_dst[r], a_src[r] + k_off, a_ok[r]);
        }
#pragma unroll
        for (int r = 0; r < B_PASS; ++r) {
            cp_async_cg16(st + b_dst[r], b_src[r] + k_off, b_ok[r]);
        }
        if (tid < BM) {
            cp_async_ca4(st + A_BYTES + B_BYTES + tid * 4,
                         s_w + static_cast<int64_t>(kb) * M + (sw_ok ? (m0 + tid) : 0), sw_ok);
        } else if (tid < BM + BN) {
            const int ci = tid - BM;
            cp_async_ca4(st + A_BYTES + B_BYTES + SW_BYTES + ci * 4,
                         s_a + static_cast<int64_t>(kb) * N + (sa_ok ? (n0 + ci) : 0), sa_ok);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int a_row_l = lane & 15;
    const int a_k16_l = lane >> 4;
    uint32_t a_loff[MT];
    int      a_sw[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_sm = wm * WM + mt * 16 + a_row_l;
        a_loff[mt] = static_cast<uint32_t>(r_sm * BK);
        a_sw[mt]   = r_sm & SW_MASK;
    }

    const int b_col_l = (lane >> 4) * 8 + (lane & 7);
    const int b_hi_l  = (lane >> 3) & 1;
    uint32_t b_loff[NP];
    int      b_sw[NP];
#pragma unroll
    for (int np = 0; np < NP; ++np) {
        const int c_sm = wn * WN + np * 16 + b_col_l;
        b_loff[np] = static_cast<uint32_t>(A_BYTES + c_sm * BK);
        b_sw[np]   = c_sm & SW_MASK;
    }

    int cur_slot = 0;
    int nxt_slot = STAGES - 1;

    for (int kb = 0; kb < nk; ++kb) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * st   = smem + cur_slot * SB;
        const uint32_t  s_st = s_base + static_cast<uint32_t>(cur_slot * SB);
        const float * ssw = reinterpret_cast<const float *>(st + A_BYTES + B_BYTES);
        const float * ssa = reinterpret_cast<const float *>(st + A_BYTES + B_BYTES + SW_BYTES);

        float sa_l[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int ci = wn * WN + nt * 8 + 2 * t;
            sa_l[nt][0] = ssa[ci];
            sa_l[nt][1] = ssa[ci + 1];
        }

        // Accumulate each m-tile separately so epilogue overlaps with the next m-tile's IMMAs.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int p[NT][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a[4];
                ldmatrix_x4(a, s_st + a_loff[mt] + static_cast<uint32_t>(((2 * j + a_k16_l) ^ a_sw[mt]) * 16));
#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    uint32_t r[4];
                    ldmatrix_x4(r, s_st + b_loff[np] + static_cast<uint32_t>(((2 * j + b_hi_l) ^ b_sw[np]) * 16));
                    if (j == 0) {
                        mma_s8_m16n8k32_seed(p[2 * np],     a, r[0], r[1], 0x4B400000);
                        mma_s8_m16n8k32_seed(p[2 * np + 1], a, r[2], r[3], 0x4B400000);
                    } else {
                        mma_s8_m16n8k32(p[2 * np],     a, r[0], r[1]);
                        mma_s8_m16n8k32(p[2 * np + 1], a, r[2], r[3]);
                    }
                }
            }
            if (mt == 0) {
                if (kb + STAGES - 1 < nk) {
                    load_stage(kb + STAGES - 1, nxt_slot);
                }
                cp_async_commit();
            }
            const float sw0 = ssw[wm * WM + mt * 16 + g];
            const float sw1 = ssw[wm * WM + mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[mt][nt][0] = __fmaf_rn(__int_as_float(p[nt][0]) - 12582912.0f, sw0 * sa_l[nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = __fmaf_rn(__int_as_float(p[nt][1]) - 12582912.0f, sw0 * sa_l[nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = __fmaf_rn(__int_as_float(p[nt][2]) - 12582912.0f, sw1 * sa_l[nt][0], acc[mt][nt][2]);
                acc[mt][nt][3] = __fmaf_rn(__int_as_float(p[nt][3]) - 12582912.0f, sw1 * sa_l[nt][1], acc[mt][nt][3]);
            }
        }

        cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
        nxt_slot = (nxt_slot + 1 == STAGES) ? 0 : (nxt_slot + 1);
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + wm * WM + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = n0 + wn * WN + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                float * yc = Y + static_cast<int64_t>(c0) * ldy;
                if (r0 < M) { yc[r0] = acc[mt][nt][0]; }
                if (r1 < M) { yc[r1] = acc[mt][nt][2]; }
            }
            if (c1 < N) {
                float * yc = Y + static_cast<int64_t>(c1) * ldy;
                if (r0 < M) { yc[r0] = acc[mt][nt][1]; }
                if (r1 < M) { yc[r1] = acc[mt][nt][3]; }
            }
        }
    }
#else
    (void) A; (void) s_w; (void) B; (void) s_a; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

static std::atomic<uint64_t> g_g128_attrs_set{0};

static bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone;
}

static bool prewarm_g128_attrs(const int device) {
    const uint64_t bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (!bit) {
        return false;
    }
    if ((g_g128_attrs_set.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    auto set_one = [](auto fn, int smem) -> bool {
        const cudaError_t e1 = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        const cudaError_t e2 = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    const bool ok =
        set_one(k_nvfp4_w8a8_gemm_g128<128, 128, 3, 256, 1>, gemm_g128_smem_bytes<128, 128, 3, 256, 1>()) &&
        set_one(k_nvfp4_w8a8_gemm_g128< 64, 128, 3, 256, 1>, gemm_g128_smem_bytes< 64, 128, 3, 256, 1>()) &&
        set_one(k_nvfp4_w8a8_gemm_g128<128,  64, 3, 256, 1>, gemm_g128_smem_bytes<128,  64, 3, 256, 1>());
    if (ok) {
        g_g128_attrs_set.fetch_or(bit, std::memory_order_relaxed);
    }
    return ok;
}

void launch_unpack_g128_i8(
        const void * w_nvfp4, int64_t stride_blk, int8_t * w_i8, float * s_w,
        int M, int K, const float * s_tensor, cudaStream_t stream, int wceil) {
    const unsigned grid = static_cast<unsigned>((M + 3) / 4);
    if (wceil == 120) {
        k_nvfp4_unpack_g128_i8<120><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    } else {
        k_nvfp4_unpack_g128_i8<127><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    }
}

void launch_quant_act_g128_i8(
        const float * x_f32, int8_t * x_i8, float * s_a, int N, int K, cudaStream_t stream) {
    const int n_warps = N * (K >> 7);
    k_quant_act_g128_i8<<<static_cast<unsigned>((n_warps + 7) / 8), 256, 0, stream>>>(
        x_f32, x_i8, s_a, K, N);
}

void launch_swiglu_quant_act_g128_i8(
        const float * gate_f32, const float * up_f32, float * glu_f32_opt,
        int8_t * x_i8, float * s_a, int N, int K, cudaStream_t stream) {
    const int n_warps = N * (K >> 7);
    k_swiglu_quant_act_g128_i8<<<static_cast<unsigned>((n_warps + 7) / 8), 256, 0, stream>>>(
        gate_f32, up_f32, glu_f32_opt, x_i8, s_a, K, N);
}

void launch_gemm_g128_i8(
        const int8_t * w_i8, const float * s_w, const int8_t * x_i8, const float * s_a,
        float * y_f32, int64_t ldy, int M, int N, int K, int nsm, int device, cudaStream_t stream) {
    if (!stream_is_capturing(stream)) {
        (void) prewarm_g128_attrs(device);
    }
    const int64_t ctas_128x128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128  = static_cast<int64_t>((M + 63)  / 64)  * ((N + 127) / 128);
    if (M > 64 && ctas_128x128 >= static_cast<int64_t>(nsm)) {
        constexpr int smem = gemm_g128_smem_bytes<128, 128, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g128<128, 128, 3, 256, 1><<<dim3((M + 127) / 128, (N + 127) / 128), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    } else if (ctas_64x128 >= static_cast<int64_t>(nsm) || M <= 256) {
        constexpr int smem = gemm_g128_smem_bytes<64, 128, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g128<64, 128, 3, 256, 1><<<dim3((M + 63) / 64, (N + 127) / 128), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    } else {
        constexpr int smem = gemm_g128_smem_bytes<128, 64, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g128<128, 64, 3, 256, 1><<<dim3((M + 127) / 128, (N + 63) / 64), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    }
}

// ---------------------------------------------------------------------------
// Group-64 Kernels (BK=64, 52,224 B SMEM for 128x128x64_S3, 0 spills)
//   - Single-pass register-only NVFP4 unpack: 1 warp = 8 blocks/groups of 64 (4 lanes/group)
//   - Single-pass register-only activation & SwiGLU quant: 16-lane warp subgroup with
//     group-local nonfinite vote (0x0000FFFF / 0xFFFF0000) so sibling groups never poison each other
//   - Group-aware XOR swizzle: sector ^ ((row >> 1) & 3) across 64 B rows (0 bank conflicts)
// ---------------------------------------------------------------------------
template <int WCEIL>
static __global__ void __launch_bounds__(128, 4) k_nvfp4_unpack_g64_i8(
        const uint8_t * __restrict__ w_base,
        const int64_t stride_blk,
        int8_t * __restrict__ w_i8,
        float * __restrict__ s_w,
        const int M,
        const int K,
        const float * __restrict__ s_tensor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= M) {
        return;
    }

    const int n_grp = K >> 6;     // K % 64 == 0 (1 NVFP4 block = 1 G64 group)
    const int sub_g = lane >> 2;  // 0..7 (8 groups per warp step)
    const int sb    = lane & 3;   // 0..3 (4 sub-blocks of 16 per 64-group)
    const uint8_t * w_row = w_base + static_cast<int64_t>(row) * (stride_blk * 36);
    uint4 * out_row = reinterpret_cast<uint4 *>(w_i8 + static_cast<int64_t>(row) * K);
    const float es = s_tensor ? __ldg(s_tensor) : 1.0f;

    for (int g0 = 0; g0 < n_grp; g0 += 8) {
        const int g = g0 + sub_g;
        uint32_t d_u8 = 0u;
        uint32_t q0 = 0u, q1 = 0u;
        if (g < n_grp) {
            const uint8_t * bp = w_row + static_cast<int64_t>(g) * 36;
            const uint32_t d4 = *reinterpret_cast<const uint32_t *>(bp);
            d_u8 = (d4 >> (sb * 8)) & 0x7Fu;
            if (d_u8 == 0x7Fu) { d_u8 = 0u; }
            memcpy(&q0, bp + 4 + sb * 8,     4);
            memcpy(&q1, bp + 4 + sb * 8 + 4, 4);
        }
        // 4-lane subgroup max of d_u8 in registers (0 SMEM, 0 barriers, 1 pass).
        uint32_t d_max_u8 = d_u8;
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 2, 32));
        d_max_u8 = max(d_max_u8, __shfl_xor_sync(0xFFFFFFFFu, d_max_u8, 1, 32));

        if (g < n_grp) {
            const float d_max = ue4m3_to_f32(static_cast<uint8_t>(d_max_u8));
            const float w_max = d_max * 12.0f;
            const bool  ok    = d_max > 0.0f;
            const float inv_s = ok ? (127.0f / w_max) : 0.0f;
            if (sb == 0) {
                const float step = (WCEIL == 120) ? (d_max * 0.1f) : (w_max * (1.0f / 127.0f));
                s_w[static_cast<int64_t>(g) * M + row] = ok ? (step * es) : 0.0f;
            }
            const float d_j = ue4m3_to_f32(static_cast<uint8_t>(d_u8));
            const float f   = ok ? ((WCEIL == 120) ? (10.0f * (d_j / d_max)) : (d_j * inv_s)) : 0.0f;
            const int m1  = f2i_rn(f);
            const int m2  = f2i_rn(f * 2.0f);
            const int m3  = f2i_rn(f * 3.0f);
            const int m4  = f2i_rn(f * 4.0f);
            const int m6  = f2i_rn(f * 6.0f);
            const int m8  = f2i_rn(f * 8.0f);
            const int m12 = f2i_rn(f * 12.0f);

            const uint32_t tp0 = pack4_u8(0,  m1,  m2,  m3);
            const uint32_t tp1 = pack4_u8(m4, m6,  m8,  m12);
            const uint32_t tn0 = pack4_u8(0, -m1, -m2, -m3);
            const uint32_t tn1 = pack4_u8(-m4,-m6, -m8, -m12);

            const int2 r0 = lut_i8_pair(q0, tp0, tp1, tn0, tn1);
            const int2 r1 = lut_i8_pair(q1, tp0, tp1, tn0, tn1);
            out_row[g * 4 + sb] = make_uint4(
                static_cast<uint32_t>(r0.x),
                static_cast<uint32_t>(r1.x),
                static_cast<uint32_t>(r0.y),
                static_cast<uint32_t>(r1.y));
        }
    }
#else
    (void) w_base; (void) stride_blk; (void) w_i8; (void) s_w; (void) M; (void) K; (void) s_tensor;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_quant_act_g64_i8(
        const float * __restrict__ x,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_grp   = K >> 6;
    const int half_id = (static_cast<int>(blockIdx.x) * 16) + (threadIdx.x >> 4);
    const int total   = N * n_grp;
    if (half_id >= total) {
        return; // uniform across all 16 lanes of the subgroup
    }
    const uint32_t grp_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const int tok    = half_id / n_grp;
    const int g      = half_id - tok * n_grp;
    const int lane16 = threadIdx.x & 15;
    const int64_t off_f4 = (static_cast<int64_t>(tok) * K + g * 64) >> 2;
    const float4 f = reinterpret_cast<const float4 *>(x)[off_f4 + lane16];

    const bool ok0 = isfinite(f.x), ok1 = isfinite(f.y), ok2 = isfinite(f.z), ok3 = isfinite(f.w);
    const bool bad = __any_sync(grp_mask, !(ok0 && ok1 && ok2 && ok3));
    float amax = fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                       fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, o, 32));
    }
    const bool  ok  = amax >= 1e-30f;
    const float inv = ok ? (127.0f / amax) : 0.0f;
    if (lane16 == 0) {
        s_a[static_cast<int64_t>(g) * N + tok] = bad ? __int_as_float(0x7FC00000) : (ok ? (amax * (1.0f / 127.0f)) : 0.0f);
    }
    const int q0 = ok0 ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
    const int q1 = ok1 ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
    const int q2 = ok2 ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
    const int q3 = ok3 ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
    reinterpret_cast<uint32_t *>(x_i8)[off_f4 + lane16] = pack4_u8(q0, q1, q2, q3);
#else
    (void) x; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

static __global__ void __launch_bounds__(256, 4) k_swiglu_quant_act_g64_i8(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ glu_out,
        int8_t * __restrict__ x_i8,
        float * __restrict__ s_a,
        const int K,
        const int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_grp   = K >> 6;
    const int half_id = (static_cast<int>(blockIdx.x) * 16) + (threadIdx.x >> 4);
    const int total   = N * n_grp;
    if (half_id >= total) {
        return; // uniform across all 16 lanes of the subgroup
    }
    const uint32_t grp_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const int tok    = half_id / n_grp;
    const int g      = half_id - tok * n_grp;
    const int lane16 = threadIdx.x & 15;
    const int64_t off_f4 = (static_cast<int64_t>(tok) * K + g * 64) >> 2;
    const float4 gv = reinterpret_cast<const float4 *>(gate)[off_f4 + lane16];
    const float4 uv = reinterpret_cast<const float4 *>(up)[off_f4 + lane16];
    const float4 f  = make_float4(
        silu_f32(gv.x) * uv.x,
        silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z,
        silu_f32(gv.w) * uv.w);
    if (glu_out) {
        reinterpret_cast<float4 *>(glu_out)[off_f4 + lane16] = f;
    }

    const bool ok0 = isfinite(f.x), ok1 = isfinite(f.y), ok2 = isfinite(f.z), ok3 = isfinite(f.w);
    const bool bad = __any_sync(grp_mask, !(ok0 && ok1 && ok2 && ok3));
    float amax = fmaxf(fmaxf(ok0 ? fabsf(f.x) : 0.0f, ok1 ? fabsf(f.y) : 0.0f),
                       fmaxf(ok2 ? fabsf(f.z) : 0.0f, ok3 ? fabsf(f.w) : 0.0f));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, o, 32));
    }
    const bool  ok  = amax >= 1e-30f;
    const float inv = ok ? (127.0f / amax) : 0.0f;
    if (lane16 == 0) {
        s_a[static_cast<int64_t>(g) * N + tok] = bad ? __int_as_float(0x7FC00000) : (ok ? (amax * (1.0f / 127.0f)) : 0.0f);
    }
    const int q0 = ok0 ? f2i_rn(fminf(fmaxf(f.x * inv, -127.0f), 127.0f)) : 0;
    const int q1 = ok1 ? f2i_rn(fminf(fmaxf(f.y * inv, -127.0f), 127.0f)) : 0;
    const int q2 = ok2 ? f2i_rn(fminf(fmaxf(f.z * inv, -127.0f), 127.0f)) : 0;
    const int q3 = ok3 ? f2i_rn(fminf(fmaxf(f.w * inv, -127.0f), 127.0f)) : 0;
    reinterpret_cast<uint32_t *>(x_i8)[off_f4 + lane16] = pack4_u8(q0, q1, q2, q3);
#else
    (void) gate; (void) up; (void) glu_out; (void) x_i8; (void) s_a; (void) K; (void) N;
#endif
}

template <int BM, int BN, int STAGES, int NTHR, int MINB>
static constexpr int gemm_g64_smem_bytes() {
    return STAGES * (BM * 64 + BN * 64 + BM * 4 + BN * 4);
}

template <int BM, int BN, int STAGES, int NTHR, int MINB>
static __global__ void __launch_bounds__(NTHR, MINB) k_nvfp4_w8a8_gemm_g64(
        const int8_t * __restrict__ A,
        const float * __restrict__ s_w,
        const int8_t * __restrict__ B,
        const float * __restrict__ s_a,
        float * __restrict__ Y,
        const int64_t ldy,
        const int M,
        const int N,
        const int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK      = 64;
    constexpr int CH16    = 4;
    constexpr int SW_MASK = 3;
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int SW_BYTES= BM * 4;
    constexpr int SA_BYTES= BN * 4;
    constexpr int SB      = A_BYTES + B_BYTES + SW_BYTES + SA_BYTES;

    constexpr int NWARPS  = NTHR / 32;
    constexpr int M_WARPS = (BM == 128 && BN == 64) ? 4 : 2;
    constexpr int N_WARPS = NWARPS / M_WARPS;
    constexpr int WM      = BM / M_WARPS;
    constexpr int WN      = BN / N_WARPS;
    constexpr int MT      = WM / 16;
    constexpr int NT      = WN / 8;
    constexpr int NP      = NT / 2;

    constexpr int A_PASS  = (A_BYTES / 16) / NTHR;
    constexpr int B_PASS  = (B_BYTES / 16) / NTHR;
    static_assert(A_PASS * NTHR * 16 == A_BYTES, "G64 A copy exact split");
    static_assert(B_PASS * NTHR * 16 == B_BYTES, "G64 B copy exact split");

    extern __shared__ __align__(16) uint8_t smem[];

    const int grid_m = static_cast<int>(gridDim.x);
    const int grid_n = static_cast<int>(gridDim.y);
    int m_tile = static_cast<int>(blockIdx.x);
    int n_tile = static_cast<int>(blockIdx.y);
    if (grid_n > 1 && grid_m >= 8) {
        constexpr int GROUP_M = 8;
        const int lin        = n_tile * grid_m + m_tile;
        const int group_size = GROUP_M * grid_n;
        const int group_id   = lin / group_size;
        const int first_m    = group_id * GROUP_M;
        const int cur_gm     = min(GROUP_M, grid_m - first_m);
        const int in_group   = lin - group_id * group_size;
        m_tile = first_m + (in_group % cur_gm);
        n_tile = in_group / cur_gm;
    }

    const int m0   = m_tile * BM;
    const int n0   = n_tile * BN;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = warp / N_WARPS;
    const int wn   = warp % N_WARPS;
    const int nk   = K >> 6;

    // Group-aware swizzle for 64 B rows (2 rows = 128 B = full 32-bank cycle): sector ^ ((row >> 1) & 3).
    const int8_t * a_src[A_PASS];
    int            a_dst[A_PASS];
    bool           a_ok[A_PASS];
#pragma unroll
    for (int r = 0; r < A_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int row = i / CH16;
        const int c16 = i & SW_MASK;
        a_ok[r]  = (m0 + row) < M;
        a_src[r] = A + (a_ok[r] ? static_cast<int64_t>(m0 + row) * K : 0) + c16 * 16;
        a_dst[r] = row * BK + ((c16 ^ ((row >> 1) & SW_MASK)) * 16);
    }

    const int8_t * b_src[B_PASS];
    int            b_dst[B_PASS];
    bool           b_ok[B_PASS];
#pragma unroll
    for (int r = 0; r < B_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int col = i / CH16;
        const int c16 = i & SW_MASK;
        b_ok[r]  = (n0 + col) < N;
        b_src[r] = B + (b_ok[r] ? static_cast<int64_t>(n0 + col) * K : 0) + c16 * 16;
        b_dst[r] = A_BYTES + col * BK + ((c16 ^ ((col >> 1) & SW_MASK)) * 16);
    }

    const bool sw_ok = tid < BM && (m0 + tid) < M;
    const bool sa_ok = tid >= BM && tid < BM + BN && (n0 + (tid - BM)) < N;

    auto load_stage = [&](const int kb, const int slot) {
        uint8_t * st = smem + slot * SB;
        const int64_t k_off = static_cast<int64_t>(kb) * BK;
#pragma unroll
        for (int r = 0; r < A_PASS; ++r) {
            cp_async_cg16(st + a_dst[r], a_src[r] + k_off, a_ok[r]);
        }
#pragma unroll
        for (int r = 0; r < B_PASS; ++r) {
            cp_async_cg16(st + b_dst[r], b_src[r] + k_off, b_ok[r]);
        }
        if (tid < BM) {
            cp_async_ca4(st + A_BYTES + B_BYTES + tid * 4,
                         s_w + static_cast<int64_t>(kb) * M + (sw_ok ? (m0 + tid) : 0), sw_ok);
        } else if (tid < BM + BN) {
            const int ci = tid - BM;
            cp_async_ca4(st + A_BYTES + B_BYTES + SW_BYTES + ci * 4,
                         s_a + static_cast<int64_t>(kb) * N + (sa_ok ? (n0 + ci) : 0), sa_ok);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int a_row_l = lane & 15;
    const int a_k16_l = lane >> 4;
    uint32_t a_loff[MT];
    int      a_sw[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_sm = wm * WM + mt * 16 + a_row_l;
        a_loff[mt] = static_cast<uint32_t>(r_sm * BK);
        a_sw[mt]   = (r_sm >> 1) & SW_MASK;
    }

    const int b_col_l = (lane >> 4) * 8 + (lane & 7);
    const int b_hi_l  = (lane >> 3) & 1;
    uint32_t b_loff[NP];
    int      b_sw[NP];
#pragma unroll
    for (int np = 0; np < NP; ++np) {
        const int c_sm = wn * WN + np * 16 + b_col_l;
        b_loff[np] = static_cast<uint32_t>(A_BYTES + c_sm * BK);
        b_sw[np]   = (c_sm >> 1) & SW_MASK;
    }

    int cur_slot = 0;
    int nxt_slot = STAGES - 1;

    for (int kb = 0; kb < nk; ++kb) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint8_t * st   = smem + cur_slot * SB;
        const uint32_t  s_st = s_base + static_cast<uint32_t>(cur_slot * SB);
        const float * ssw = reinterpret_cast<const float *>(st + A_BYTES + B_BYTES);
        const float * ssa = reinterpret_cast<const float *>(st + A_BYTES + B_BYTES + SW_BYTES);

        float sa_l[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int ci = wn * WN + nt * 8 + 2 * t;
            sa_l[nt][0] = ssa[ci];
            sa_l[nt][1] = ssa[ci + 1];
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int p[NT][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t a[4];
                ldmatrix_x4(a, s_st + a_loff[mt] + static_cast<uint32_t>(((2 * j + a_k16_l) ^ a_sw[mt]) * 16));
#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    uint32_t r[4];
                    ldmatrix_x4(r, s_st + b_loff[np] + static_cast<uint32_t>(((2 * j + b_hi_l) ^ b_sw[np]) * 16));
                    if (j == 0) {
                        mma_s8_m16n8k32_seed(p[2 * np],     a, r[0], r[1], 0x4B400000);
                        mma_s8_m16n8k32_seed(p[2 * np + 1], a, r[2], r[3], 0x4B400000);
                    } else {
                        mma_s8_m16n8k32(p[2 * np],     a, r[0], r[1]);
                        mma_s8_m16n8k32(p[2 * np + 1], a, r[2], r[3]);
                    }
                }
            }
            if (mt == 0) {
                if (kb + STAGES - 1 < nk) {
                    load_stage(kb + STAGES - 1, nxt_slot);
                }
                cp_async_commit();
            }
            const float sw0 = ssw[wm * WM + mt * 16 + g];
            const float sw1 = ssw[wm * WM + mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[mt][nt][0] = __fmaf_rn(__int_as_float(p[nt][0]) - 12582912.0f, sw0 * sa_l[nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = __fmaf_rn(__int_as_float(p[nt][1]) - 12582912.0f, sw0 * sa_l[nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = __fmaf_rn(__int_as_float(p[nt][2]) - 12582912.0f, sw1 * sa_l[nt][0], acc[mt][nt][2]);
                acc[mt][nt][3] = __fmaf_rn(__int_as_float(p[nt][3]) - 12582912.0f, sw1 * sa_l[nt][1], acc[mt][nt][3]);
            }
        }

        cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
        nxt_slot = (nxt_slot + 1 == STAGES) ? 0 : (nxt_slot + 1);
    }
    cp_async_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + wm * WM + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = n0 + wn * WN + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                float * yc = Y + static_cast<int64_t>(c0) * ldy;
                if (r0 < M) { yc[r0] = acc[mt][nt][0]; }
                if (r1 < M) { yc[r1] = acc[mt][nt][2]; }
            }
            if (c1 < N) {
                float * yc = Y + static_cast<int64_t>(c1) * ldy;
                if (r0 < M) { yc[r0] = acc[mt][nt][1]; }
                if (r1 < M) { yc[r1] = acc[mt][nt][3]; }
            }
        }
    }
#else
    (void) A; (void) s_w; (void) B; (void) s_a; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

static std::atomic<uint64_t> g_g64_attrs_set{0};

static bool prewarm_g64_attrs(const int device) {
    const uint64_t bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (!bit) {
        return false;
    }
    if ((g_g64_attrs_set.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    auto set_one = [](auto fn, int smem) -> bool {
        const cudaError_t e1 = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        const cudaError_t e2 = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    const bool ok =
        set_one(k_nvfp4_w8a8_gemm_g64<128, 128, 3, 256, 1>, gemm_g64_smem_bytes<128, 128, 3, 256, 1>()) &&
        set_one(k_nvfp4_w8a8_gemm_g64< 64, 128, 3, 256, 1>, gemm_g64_smem_bytes< 64, 128, 3, 256, 1>()) &&
        set_one(k_nvfp4_w8a8_gemm_g64<128,  64, 3, 256, 1>, gemm_g64_smem_bytes<128,  64, 3, 256, 1>());
    if (ok) {
        g_g64_attrs_set.fetch_or(bit, std::memory_order_relaxed);
    }
    return ok;
}

void launch_unpack_g64_i8(
        const void * w_nvfp4, int64_t stride_blk, int8_t * w_i8, float * s_w,
        int M, int K, const float * s_tensor, cudaStream_t stream, int wceil) {
    const unsigned grid = static_cast<unsigned>((M + 3) / 4);
    if (wceil == 120) {
        k_nvfp4_unpack_g64_i8<120><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    } else {
        k_nvfp4_unpack_g64_i8<127><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    }
}

void launch_quant_act_g64_i8(
        const float * x_f32, int8_t * x_i8, float * s_a, int N, int K, cudaStream_t stream) {
    const int n_half = N * (K >> 6);
    k_quant_act_g64_i8<<<static_cast<unsigned>((n_half + 15) / 16), 256, 0, stream>>>(
        x_f32, x_i8, s_a, K, N);
}

void launch_swiglu_quant_act_g64_i8(
        const float * gate_f32, const float * up_f32, float * glu_f32_opt,
        int8_t * x_i8, float * s_a, int N, int K, cudaStream_t stream) {
    const int n_half = N * (K >> 6);
    k_swiglu_quant_act_g64_i8<<<static_cast<unsigned>((n_half + 15) / 16), 256, 0, stream>>>(
        gate_f32, up_f32, glu_f32_opt, x_i8, s_a, K, N);
}

void launch_gemm_g64_i8(
        const int8_t * w_i8, const float * s_w, const int8_t * x_i8, const float * s_a,
        float * y_f32, int64_t ldy, int M, int N, int K, int nsm, int device, cudaStream_t stream) {
    if (!stream_is_capturing(stream)) {
        (void) prewarm_g64_attrs(device);
    }
    const int64_t ctas_128x128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128  = static_cast<int64_t>((M + 63)  / 64)  * ((N + 127) / 128);
    if (M > 64 && ctas_128x128 >= static_cast<int64_t>(nsm)) {
        constexpr int smem = gemm_g64_smem_bytes<128, 128, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g64<128, 128, 3, 256, 1><<<dim3((M + 127) / 128, (N + 127) / 128), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    } else if (ctas_64x128 >= static_cast<int64_t>(nsm) || M <= 256) {
        constexpr int smem = gemm_g64_smem_bytes<64, 128, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g64<64, 128, 3, 256, 1><<<dim3((M + 63) / 64, (N + 127) / 128), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    } else {
        constexpr int smem = gemm_g64_smem_bytes<128, 64, 3, 256, 1>();
        k_nvfp4_w8a8_gemm_g64<128, 64, 3, 256, 1><<<dim3((M + 127) / 128, (N + 63) / 64), 256, smem, stream>>>(
            w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Pure INT8 m16n8k32.s8 cp.async + ldmatrix.x4 GEMM (INT32 accum across all K)
//   - A = [M, K] row-major INT8 (W_i8)
//   - B = [N, K] row-major INT8 (X_i8)
//   - C = [N, M] col-major FP32 (Y[col * ldy + row])
//   - Single epilogue multiply: (float)acc * s_w[row] * s_a[col]
//   - 8-tile M-group L2 swizzle for multi-tile prefill
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int STAGES, int NTHR, int MINB>
static constexpr int gemm_smem_bytes() {
    return STAGES * (BM * BK + BN * BK);
}

template <int BM, int BN, int BK, int STAGES, int NTHR, int MINB>
static __global__ void __launch_bounds__(NTHR, MINB) k_nvfp4_w8a8_gemm(
        const int8_t * __restrict__ A,
        const float * __restrict__ s_w,
        const int8_t * __restrict__ B,
        const float * __restrict__ s_a,
        float * __restrict__ Y,
        const int64_t ldy,
        const int M,
        const int N,
        const int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
    static_assert(STAGES >= 2 && STAGES <= 4, "STAGES must be 2..4");

    constexpr int CH16    = BK / 16;             // 4 (BK=64) or 8 (BK=128)
    constexpr int SW_MASK = CH16 - 1;            // 3 or 7
    constexpr int K32_IT  = BK / 32;             // 2 or 4
    constexpr int A_BYTES = BM * BK;
    constexpr int B_BYTES = BN * BK;
    constexpr int SB      = A_BYTES + B_BYTES;

    // Warp layout: 2x4 (BM=128,BN=128,NTHR=256), 4x4 (BM=128,BN=128,NTHR=512), 4x2 (BM=128,BN=64,NTHR=256), 2x2 (BM=64,BN=64,NTHR=128).
    constexpr int NWARPS  = NTHR / 32;
    constexpr int M_WARPS = (BM == 128 && (BN == 64 || NTHR == 512)) ? 4 : 2;
    constexpr int N_WARPS = NWARPS / M_WARPS;
    constexpr int WM      = BM / M_WARPS;        // 32 or 64
    constexpr int WN      = BN / N_WARPS;        // 32
    constexpr int MT      = WM / 16;             // 2 or 4
    constexpr int NT      = WN / 8;              // 4
    constexpr int NP      = NT / 2;              // 2

    constexpr int A_U4    = A_BYTES / 16;
    constexpr int B_U4    = B_BYTES / 16;
    constexpr int A_PASS  = (A_U4 + NTHR - 1) / NTHR;
    constexpr int B_PASS  = (B_U4 + NTHR - 1) / NTHR;
    static_assert(A_PASS * NTHR == A_U4, "A copy exact split");
    static_assert(B_PASS * NTHR == B_U4, "B copy exact split");

    extern __shared__ __align__(16) uint8_t smem[];

    // 8-tile M-group L2 swizzle.
    const int grid_m = static_cast<int>(gridDim.x);
    const int grid_n = static_cast<int>(gridDim.y);
    int m_tile = static_cast<int>(blockIdx.x);
    int n_tile = static_cast<int>(blockIdx.y);
    if (grid_n > 1 && grid_m >= 8) {
        constexpr int GROUP_M = 8;
        const int lin        = n_tile * grid_m + m_tile;
        const int group_size = GROUP_M * grid_n;
        const int group_id   = lin / group_size;
        const int first_m    = group_id * GROUP_M;
        const int cur_gm     = min(GROUP_M, grid_m - first_m);
        const int in_group   = lin - group_id * group_size;
        m_tile = first_m + (in_group % cur_gm);
        n_tile = in_group / cur_gm;
    }

    const int m0   = m_tile * BM;
    const int n0   = n_tile * BN;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wm   = warp / N_WARPS;
    const int wn   = warp % N_WARPS;
    const int nk   = K / BK;

    // Precompute A cp.async.cg.16 descriptors (XOR-swizzled rows).
    const int8_t * a_src[A_PASS];
    int            a_dst[A_PASS];
    bool           a_ok[A_PASS];
#pragma unroll
    for (int r = 0; r < A_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int row = i / CH16;
        const int c16 = i & SW_MASK;
        a_ok[r]  = (m0 + row) < M;
        a_src[r] = A + (a_ok[r] ? static_cast<int64_t>(m0 + row) * K : 0) + c16 * 16;
        a_dst[r] = row * BK + ((c16 ^ (row & SW_MASK)) * 16);
    }

    // Precompute B cp.async.cg.16 descriptors (XOR-swizzled rows).
    const int8_t * b_src[B_PASS];
    int            b_dst[B_PASS];
    bool           b_ok[B_PASS];
#pragma unroll
    for (int r = 0; r < B_PASS; ++r) {
        const int i   = tid + r * NTHR;
        const int col = i / CH16;
        const int c16 = i & SW_MASK;
        b_ok[r]  = (n0 + col) < N;
        b_src[r] = B + (b_ok[r] ? static_cast<int64_t>(n0 + col) * K : 0) + c16 * 16;
        b_dst[r] = A_BYTES + col * BK + ((c16 ^ (col & SW_MASK)) * 16);
    }

    auto load_stage = [&](const int kb, const int slot) {
        uint8_t * st = smem + slot * SB;
        const int64_t k_off = static_cast<int64_t>(kb) * BK;
#pragma unroll
        for (int r = 0; r < A_PASS; ++r) {
            cp_async_cg16(st + a_dst[r], a_src[r] + k_off, a_ok[r]);
        }
#pragma unroll
        for (int r = 0; r < B_PASS; ++r) {
            cp_async_cg16(st + b_dst[r], b_src[r] + k_off, b_ok[r]);
        }
    };

    // INT32 accumulators (exact across all K).
    int acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s, s);
        }
        cp_async_commit();
    }

    // Precompute ldmatrix.x4 shared-memory lane offsets (zero loop math).
    const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int a_row_l = lane & 15;
    const int a_k16_l = lane >> 4;
    uint32_t a_loff[MT];
    int      a_sw[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_sm = wm * WM + mt * 16 + a_row_l;
        a_loff[mt] = static_cast<uint32_t>(r_sm * BK);
        a_sw[mt]   = r_sm & SW_MASK;
    }

    const int b_col_l = (lane >> 4) * 8 + (lane & 7);
    const int b_hi_l  = (lane >> 3) & 1;
    uint32_t b_loff[NP];
    int      b_sw[NP];
#pragma unroll
    for (int np = 0; np < NP; ++np) {
        const int c_sm = wn * WN + np * 16 + b_col_l;
        b_loff[np] = static_cast<uint32_t>(A_BYTES + c_sm * BK);
        b_sw[np]   = c_sm & SW_MASK;
    }

    int cur_slot = 0;
    int nxt_slot = STAGES - 1;

    for (int kb = 0; kb < nk; ++kb) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const uint32_t s_st = s_base + static_cast<uint32_t>(cur_slot * SB);

        // Prefetch next global->SMEM stage immediately so copies overlap all IMMAs.
        if (kb + STAGES - 1 < nk) {
            load_stage(kb + STAGES - 1, nxt_slot);
        }
        cp_async_commit();

        cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
        nxt_slot = (nxt_slot + 1 == STAGES) ? 0 : (nxt_slot + 1);

#pragma unroll
        for (int j = 0; j < K32_IT; ++j) {
            uint32_t b[NT][2];
#pragma unroll
            for (int np = 0; np < NP; ++np) {
                uint32_t r[4];
                ldmatrix_x4(r, s_st + b_loff[np] + static_cast<uint32_t>(((2 * j + b_hi_l) ^ b_sw[np]) * 16));
                b[2 * np][0]     = r[0];
                b[2 * np][1]     = r[1];
                b[2 * np + 1][0] = r[2];
                b[2 * np + 1][1] = r[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                ldmatrix_x4(a, s_st + a_loff[mt] + static_cast<uint32_t>(((2 * j + a_k16_l) ^ a_sw[mt]) * 16));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mma_s8_m16n8k32(acc[mt][nt], a, b[nt][0], b[nt][1]);
                }
            }
        }
    }
    cp_async_wait<0>();

    // Single epilogue: load per-token scales and per-row scales once, write FP32 output.
    float sa_reg[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c = n0 + wn * WN + nt * 8 + 2 * t;
        sa_reg[nt][0] = (c < N)     ? __ldg(s_a + c)     : 0.0f;
        sa_reg[nt][1] = (c + 1 < N) ? __ldg(s_a + c + 1) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + wm * WM + mt * 16 + g;
        const int r1 = r0 + 8;
        const float sw0 = (r0 < M) ? __ldg(s_w + r0) : 0.0f;
        const float sw1 = (r1 < M) ? __ldg(s_w + r1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = n0 + wn * WN + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                const float sa0 = sa_reg[nt][0];
                float * yc = Y + static_cast<int64_t>(c0) * ldy;
                if (r0 < M) { yc[r0] = static_cast<float>(acc[mt][nt][0]) * (sw0 * sa0); }
                if (r1 < M) { yc[r1] = static_cast<float>(acc[mt][nt][2]) * (sw1 * sa0); }
            }
            if (c1 < N) {
                const float sa1 = sa_reg[nt][1];
                float * yc = Y + static_cast<int64_t>(c1) * ldy;
                if (r0 < M) { yc[r0] = static_cast<float>(acc[mt][nt][1]) * (sw0 * sa1); }
                if (r1 < M) { yc[r1] = static_cast<float>(acc[mt][nt][3]) * (sw1 * sa1); }
            }
        }
    }
#else
    (void) A; (void) s_w; (void) B; (void) s_a; (void) Y; (void) ldy; (void) M; (void) N; (void) K;
#endif
}

static std::atomic<uint64_t> g_all_attrs_set{0};

template <int BM, int BN, int BK, int STAGES, int NTHR, int MINB>
static bool ensure_gemm_attr(const int device) {
    constexpr int smem = gemm_smem_bytes<BM, BN, BK, STAGES, NTHR, MINB>();
    static std::atomic<uint64_t> attr_set{0};
    const uint64_t bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (!bit) {
        return false;
    }
    if ((attr_set.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    const cudaError_t e1 = cudaFuncSetAttribute(
        k_nvfp4_w8a8_gemm<BM, BN, BK, STAGES, NTHR, MINB>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem);
    const cudaError_t e2 = cudaFuncSetAttribute(
        k_nvfp4_w8a8_gemm<BM, BN, BK, STAGES, NTHR, MINB>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
    if (e1 == cudaSuccess && e2 == cudaSuccess) {
        attr_set.fetch_or(bit, std::memory_order_relaxed);
        return true;
    }
    (void) cudaGetLastError();
    return false;
}

static bool prewarm_smem_attrs(const int device) {
    const uint64_t bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (!bit) {
        return false;
    }
    if ((g_all_attrs_set.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    bool ok =
        ensure_gemm_attr<128, 128,  64, 3, 256, 2>(device) &&
        ensure_gemm_attr<128,  64,  64, 3, 256, 2>(device) &&
        ensure_gemm_attr< 64,  64,  64, 3, 128, 3>(device) &&
        ensure_gemm_attr<128, 128, 128, 3, 256, 1>(device) &&
        ensure_gemm_attr<128, 128, 128, 3, 512, 1>(device) &&
        ensure_gemm_attr< 64, 128, 128, 3, 256, 1>(device) &&
        ensure_gemm_attr<128,  64, 128, 3, 256, 1>(device);
    const cudaError_t e1 = cudaFuncSetAttribute(k_swiglu_quant_act_i8_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    const cudaError_t e2 = cudaFuncSetAttribute(k_swiglu_quant_act_i8_smem, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        (void) cudaGetLastError();
        ok = false;
    }
    if (ok) {
        g_all_attrs_set.fetch_or(bit, std::memory_order_relaxed);
    }
    return ok;
}

template <int BM, int BN, int BK, int STAGES, int NTHR, int MINB>
static void launch_gemm_cfg(
        const int8_t * w_i8,
        const float * s_w,
        const int8_t * x_i8,
        const float * s_a,
        float * y_f32,
        const int64_t ldy,
        const int M,
        const int N,
        const int K,
        const int device,
        cudaStream_t stream) {
    constexpr int smem = gemm_smem_bytes<BM, BN, BK, STAGES, NTHR, MINB>();
    if (!stream_is_capturing(stream)) {
        ensure_gemm_attr<BM, BN, BK, STAGES, NTHR, MINB>(device);
    }
    const dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    k_nvfp4_w8a8_gemm<BM, BN, BK, STAGES, NTHR, MINB><<<grid, NTHR, smem, stream>>>(
        w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K);
}

void launch_unpack_row_i8(
        const void * w_nvfp4,
        const int64_t stride_blk,
        int8_t * w_i8,
        float * s_w,
        const int M,
        const int K,
        const float * s_tensor,
        cudaStream_t stream,
        const int wceil) {
    const unsigned grid = static_cast<unsigned>((M + 3) / 4);
    if (wceil == 120) {
        k_nvfp4_unpack_row_i8<120><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    } else {
        k_nvfp4_unpack_row_i8<127><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t *>(w_nvfp4), stride_blk, w_i8, s_w, M, K, s_tensor);
    }
}

void launch_quant_act_i8(
        const float * x_f32,
        int8_t * x_i8,
        float * s_a,
        const int N,
        const int K,
        cudaStream_t stream) {
    if (K <= 8192) {
        k_quant_act_i8_1pass<<<static_cast<unsigned>(N), 256, 0, stream>>>(x_f32, x_i8, s_a, K, N);
    } else {
        k_quant_act_i8_2pass<<<static_cast<unsigned>(N), 256, 0, stream>>>(x_f32, x_i8, s_a, K, N);
    }
}

void launch_swiglu_quant_act_i8(
        const float * gate_f32,
        const float * up_f32,
        float * glu_f32_opt,
        int8_t * x_i8,
        float * s_a,
        const int N,
        const int K,
        const int device,
        cudaStream_t stream) {
    const int smem = K * static_cast<int>(sizeof(float));
    if (K <= 24576) {
        if (!stream_is_capturing(stream)) {
            prewarm_smem_attrs(device);
        }
        k_swiglu_quant_act_i8_smem<<<static_cast<unsigned>(N), 512, smem, stream>>>(
            gate_f32, up_f32, glu_f32_opt, x_i8, s_a, K, N);
    } else {
        k_swiglu_quant_act_i8_2pass<<<static_cast<unsigned>(N), 256, 0, stream>>>(
            gate_f32, up_f32, glu_f32_opt, x_i8, s_a, K, N);
    }
}

int pick_tile_cfg(const int M, const int N, const int K, const int nsm, const int cfg_override) {
    if (cfg_override >= CFG_128x128x64_S3 && cfg_override <= CFG_128x64x128_S3) {
        if (cfg_override >= CFG_128x128x128_S3 && (K & 127) != 0) {
            return CFG_128x128x64_S3;
        }
        return cfg_override;
    }
    const bool k128 = (K & 127) == 0;
    const int64_t ctas_128x128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    const int64_t ctas_64x128  = static_cast<int64_t>((M + 63)  / 64)  * ((N + 127) / 128);
    const int64_t ctas_128x64  = static_cast<int64_t>((M + 127) / 128) * ((N + 63)  / 64);
    if (k128) {
        if (N >= 256 && ctas_128x128 >= static_cast<int64_t>(nsm)) {
            return CFG_128x128x128_S3;
        }
        if (N >= 256 && ctas_64x128 >= static_cast<int64_t>(nsm)) {
            return CFG_64x128x128_S3;
        }
        if (ctas_128x64 >= static_cast<int64_t>(nsm)) {
            return CFG_128x64x128_S3;
        }
    }
    if (N >= 256 && ctas_128x128 >= static_cast<int64_t>(nsm) * 2) {
        return CFG_128x128x64_S3;
    }
    if (M <= 512 || (N < 256 && ctas_128x64 < static_cast<int64_t>(nsm) * 2)) {
        return CFG_64x64x64_S3;
    }
    return CFG_128x64x64_S3;
}

void launch_gemm_i8(
        const int8_t * w_i8,
        const float * s_w,
        const int8_t * x_i8,
        const float * s_a,
        float * y_f32,
        const int64_t ldy,
        const int M,
        const int N,
        const int K,
        int cfg,
        const int device,
        cudaStream_t stream) {
    if (cfg >= CFG_128x128x128_S3 && (K & 127) != 0) {
        cfg = CFG_128x128x64_S3;
    }
    switch (cfg) {
        case CFG_128x128x64_S3:
            launch_gemm_cfg<128, 128, 64, 3, 256, 2>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_128x64x64_S3:
            launch_gemm_cfg<128, 64, 64, 3, 256, 2>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_64x64x64_S3:
            launch_gemm_cfg<64, 64, 64, 3, 128, 3>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_128x128x128_S3:
            launch_gemm_cfg<128, 128, 128, 3, 256, 1>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_128x128x128_S3_W16:
            launch_gemm_cfg<128, 128, 128, 3, 512, 1>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_64x128x128_S3:
            launch_gemm_cfg<64, 128, 128, 3, 256, 1>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        case CFG_128x64x128_S3:
            launch_gemm_cfg<128, 64, 128, 3, 256, 1>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
        default:
            launch_gemm_cfg<128, 128, 128, 3, 256, 1>(w_i8, s_w, x_i8, s_a, y_f32, ldy, M, N, K, device, stream);
            break;
    }
}

} // namespace nvfp4_w8a8_pf

// ---------------------------------------------------------------------------
// ggml-cuda backend integration & per-graph-eval sibling activation cache
// ---------------------------------------------------------------------------
#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE

namespace {

static std::atomic<uint64_t> g_w8a8_fires{0};
static std::atomic<uint64_t> g_w8a8_act_hits{0};
static std::atomic<uint64_t> g_w8a8_glu_fusions{0};
static std::atomic<uint64_t> g_w8a8_strips{0};
static std::atomic<int>      g_w8a8_cache_live{0};

static int w8a8_grp();
static int w8a8_grp_down();
static int w8a8_wceil();
static int w8a8_allow_head();

static void w8a8_log_stats() {
    fprintf(stderr, "[nvfp4-w8a8-pf] grp=%d grp_down=%d wceil=%d head=%d fires=%llu act_hits=%llu glu_fusions=%llu strips=%llu\n",
            w8a8_grp(),
            w8a8_grp_down(),
            w8a8_wceil(),
            w8a8_allow_head(),
            (unsigned long long) g_w8a8_fires.load(std::memory_order_relaxed),
            (unsigned long long) g_w8a8_act_hits.load(std::memory_order_relaxed),
            (unsigned long long) g_w8a8_glu_fusions.load(std::memory_order_relaxed),
            (unsigned long long) g_w8a8_strips.load(std::memory_order_relaxed));
}

static int w8a8_env_on() {
    static const int on = []() {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF");
        const int v = (e && std::strcmp(e, "1") == 0) ? 1 : 0; // 1.0: opt-in
        if (e && *e && std::strcmp(e, "0") != 0 && std::strcmp(e, "1") != 0) {
            GGML_LOG_WARN("GGML_CUDA_NVFP4_W8A8_PF='%s' ignored (expected 0 or 1); using 0\n", e);
        }
        const char * dbg = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_DEBUG");
        if (v && dbg && *dbg && std::atoi(dbg) != 0) {
            std::atexit(w8a8_log_stats);
        }
        return v;
    }();
    return on;
}

static int w8a8_min_n() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_MIN_N");
        if (e && *e) {
            return std::max(1, std::atoi(e));
        }
        return 256;
    }();
    return v;
}

static int parse_grp_env(const char * name, const int def_val) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def_val;
    }
    if (std::strcmp(e, "128") == 0) { return 128; }
    if (std::strcmp(e, "64")  == 0) { return 64; }
    if (std::strcmp(e, "0")   == 0) { return 0; }
    fprintf(stderr, "[nvfp4-w8a8-pf] ignoring invalid %s='%s' (expected 128, 64, or 0); using %d\n",
            name, e, def_val);
    return def_val;
}

static int w8a8_grp() {
    static const int v = parse_grp_env("GGML_CUDA_NVFP4_W8A8_PF_GRP", 64);
    return v;
}

static int w8a8_grp_down() {
    static const int v = parse_grp_env("GGML_CUDA_NVFP4_W8A8_PF_GRP_DOWN", -1);
    return v;
}

static int w8a8_wceil() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_WCEIL");
        if (!e || !*e) { return 120; }
        if (std::strcmp(e, "120") == 0) { return 120; }
        if (std::strcmp(e, "127") == 0) { return 127; }
        fprintf(stderr, "[nvfp4-w8a8-pf] ignoring invalid GGML_CUDA_NVFP4_W8A8_PF_WCEIL='%s' (expected 120 or 127); using 120\n", e);
        return 120;
    }();
    return v;
}

static int w8a8_allow_head() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_HEAD");
        if (!e || !*e) { return 0; }
        return std::strcmp(e, "1") == 0 ? 1 : 0;
    }();
    return v;
}

static int w8a8_effective_grp(const ggml_tensor * w, const int64_t M, const int64_t K, const bool is_down_hint) {
    const int gd = w8a8_grp_down();
    if (gd >= 0) {
        const bool is_down = is_down_hint ||
            (w != nullptr && w->name[0] != '\0' && std::strstr(w->name, "ffn_down") != nullptr) ||
            (w != nullptr && w->name[0] == '\0' && K >= 16384 && K > M);
        if (is_down) {
            return gd;
        }
    }
    return w8a8_grp();
}

static bool w8a8_is_output_head(const ggml_tensor * w, const int64_t M) {
    if (M > 65536) {
        return true;
    }
    return w != nullptr && w->name[0] != '\0' && std::strcmp(w->name, "output.weight") == 0;
}

static int w8a8_cfg_override() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_CFG");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return v;
}

static size_t w8a8_strip_cap_bytes(const int device) {
    static const int64_t env_mb = []() -> int64_t {
        const char * e = std::getenv("GGML_CUDA_NVFP4_W8A8_PF_STRIP_MB");
        return (e && *e) ? std::strtoll(e, nullptr, 10) : 0;
    }();
    if (env_mb > 0) {
        return static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(16, env_mb), 4096)) << 20;
    }
    static std::atomic<int> big_card[GGML_CUDA_MAX_DEVICES];
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        int v = big_card[device].load(std::memory_order_relaxed);
        if (v == 0) {
            cudaDeviceProp prop;
            v = (cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
                 prop.totalGlobalMem >= (size_t(20) << 30)) ? 2 : 1;
            big_card[device].store(v, std::memory_order_relaxed);
        }
        return static_cast<size_t>(v == 2 ? 160 : 64) << 20;
    }
    return size_t(64) << 20;
}

struct w8a8_buf_key {
    const ggml_backend_cuda_context * ctx    = nullptr;
    int                               device = -1;
    cudaStream_t                      stream = nullptr;

    bool operator<(const w8a8_buf_key & o) const {
        if (ctx != o.ctx)       { return ctx < o.ctx; }
        if (device != o.device) { return device < o.device; }
        return stream < o.stream;
    }
};

struct w8a8_ctx_act_state {
    void *                ptr    = nullptr;
    size_t                cap    = 0;
    const void *          src    = nullptr;
    size_t                src_nb = 0;
    int64_t               N      = 0;
    int64_t               K      = 0;
    int                   grp    = -1;
    int8_t *              xq     = nullptr;
    float *               xs     = nullptr;
    bool                  live   = false;
    // Buffers replaced during growth are kept alive until ggml_cuda_nvfp4_w8a8_pf_free(ctx)
    // (which runs under ggml_cuda_lock with ggml_cuda_lock_counter == 0), so no sync or free
    // ever happens during another thread's CUDA graph capture and captured graphs remain valid.
    std::vector<void *>   retired;
};

static std::mutex                                 g_act_mu;
static std::map<w8a8_buf_key, w8a8_ctx_act_state> g_act_states;

static void w8a8_clear_entry_meta_locked(w8a8_ctx_act_state & b) {
    if (b.live) {
        b.live = false;
        g_w8a8_cache_live.fetch_sub(1, std::memory_order_relaxed);
    }
    b.src    = nullptr;
    b.src_nb = 0;
    b.N      = 0;
    b.K      = 0;
    b.grp    = -1;
    b.xq     = nullptr;
    b.xs     = nullptr;
}

static bool w8a8_ptrs_overlap(const void * a, const size_t na, const void * b, const size_t nb) {
    if (!a || !b || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb + nb) && (pb < pa + na);
}

} // namespace

bool ggml_cuda_nvfp4_w8a8_pf_enabled() {
    return w8a8_env_on() != 0;
}

void ggml_cuda_nvfp4_w8a8_pf_reset(ggml_backend_cuda_context * ctx) {
    if (!ctx || g_w8a8_cache_live.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_act_mu);
    for (auto & kv : g_act_states) {
        if (kv.first.ctx == ctx) {
            w8a8_clear_entry_meta_locked(kv.second);
        }
    }
}

void ggml_cuda_nvfp4_w8a8_pf_free(ggml_backend_cuda_context * ctx) {
    if (!ctx) {
        return;
    }
    struct freed_item {
        void * ptr;
        int    device;
    };
    std::vector<freed_item> to_free;
    {
        std::lock_guard<std::mutex> lock(g_act_mu);
        for (auto it = g_act_states.begin(); it != g_act_states.end(); ) {
            if (it->first.ctx == ctx) {
                w8a8_clear_entry_meta_locked(it->second);
                if (it->second.ptr != nullptr) {
                    to_free.push_back({ it->second.ptr, it->first.device });
                    it->second.ptr = nullptr;
                    it->second.cap = 0;
                }
                for (void * r : it->second.retired) {
                    if (r != nullptr) {
                        to_free.push_back({ r, it->first.device });
                    }
                }
                it->second.retired.clear();
                it = g_act_states.erase(it);
            } else {
                ++it;
            }
        }
    }
    bool freed_dev[GGML_CUDA_MAX_DEVICES] = {};
    for (const auto & item : to_free) {
        if (item.device >= 0 && item.device < GGML_CUDA_MAX_DEVICES) {
            ggml_cuda_set_device(item.device);
            (void) cudaFree(item.ptr);
            (void) cudaGetLastError();
            freed_dev[item.device] = true;
        }
    }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (freed_dev[d]) {
            ggml_cuda_nvfp4_w8a8_pf_note_freed(d);
        }
    }
}

size_t ggml_cuda_nvfp4_w8a8_pf_retired_count(const int device) {
    std::lock_guard<std::mutex> lock(g_act_mu);
    size_t total = 0;
    for (const auto & kv : g_act_states) {
        if (kv.first.device == device) {
            total += kv.second.retired.size();
        }
    }
    return total;
}

size_t ggml_cuda_nvfp4_w8a8_pf_strip_count() {
    return static_cast<size_t>(g_w8a8_strips.load(std::memory_order_relaxed));
}

void ggml_cuda_nvfp4_w8a8_pf_invalidate(ggml_backend_cuda_context & ctx, const void * ptr, const size_t nbytes) {
    if (!ptr || nbytes == 0 || g_w8a8_cache_live.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_act_mu);
    for (auto & kv : g_act_states) {
        if (kv.first.ctx == &ctx && kv.second.live && kv.second.src != nullptr &&
                w8a8_ptrs_overlap(ptr, nbytes, kv.second.src, kv.second.src_nb)) {
            w8a8_clear_entry_meta_locked(kv.second);
        }
    }
}

bool ggml_cuda_nvfp4_w8a8_pf_can_run(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        const int cc) {
    if (!w8a8_env_on()) {
        return false;
    }
    // Scoped strictly to tested Ampere / Ada architectures (sm_80, sm_86, sm_89).
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= 900) {
        return false;
    }
    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!src0 || !src1 || !dst ||
            src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (!w8a8_allow_head() && w8a8_is_output_head(src0, M)) {
        return false; // exclude huge vocab/output head (opt-in via GGML_CUDA_NVFP4_W8A8_PF_HEAD=1)
    }
    const int grp = w8a8_effective_grp(src0, M, K, false);
    if (grp == 128) {
        if (K < 128 || (K & 127) != 0) {
            return false;
        }
    } else {
        if (K < 64 || (K & 63) != 0) {
            return false;
        }
    }
    if (K > 131072 || M < 1 || M > INT32_MAX || N < w8a8_min_n() || N > INT32_MAX) {
        return false;
    }
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] * dst->ne[2] * dst->ne[3] != N) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
        return false;
    }
    if (src0->data != nullptr && ((reinterpret_cast<uintptr_t>(src0->data) & 3u) != 0u)) {
        return false;
    }
    if (src1->data != nullptr && ((reinterpret_cast<uintptr_t>(src1->data) & 15u) != 0u)) {
        return false;
    }
    if ((N + 63) / 64 > 65535 || (M + 63) / 64 > 65535) {
        return false;
    }
    return true;
}

bool ggml_cuda_nvfp4_w8a8_pf_try_glu_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate,
        const ggml_tensor * up,
        ggml_tensor * glu_dst,
        const ggml_tensor * w_down,
        ggml_tensor * mm_dst,
        const ggml_tensor * scale,
        const bool skip_f32_out) {
    if (!w8a8_env_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_nvfp4_w8a8_pf_can_run(w_down, glu_dst, mm_dst, cc)) {
        return false;
    }
    if (ggml_cuda_whole_graph_is_capturing(ctx.device)) {
        return false;
    }
    if (!gate || !up || !glu_dst || !w_down || !mm_dst ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(glu_dst)) {
        return false;
    }
    if (!ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, glu_dst)) {
        return false;
    }
    if (scale != nullptr && (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
            ggml_nelements(scale) != 1 || scale->data == nullptr)) {
        return false;
    }
    if (!gate->data || !up->data || !glu_dst->data || !w_down->data || !mm_dst->data ||
            (((reinterpret_cast<uintptr_t>(gate->data) | reinterpret_cast<uintptr_t>(up->data) |
               reinterpret_cast<uintptr_t>(glu_dst->data)) & 15u) != 0u)) {
        return false;
    }
    // Disallow aliasing between mm_dst and any input, and disallow partial overlap with glu_dst when writing it.
    if (w8a8_ptrs_overlap(mm_dst->data, ggml_nbytes(mm_dst), gate->data, ggml_nbytes(gate)) ||
            w8a8_ptrs_overlap(mm_dst->data, ggml_nbytes(mm_dst), up->data, ggml_nbytes(up)) ||
            w8a8_ptrs_overlap(mm_dst->data, ggml_nbytes(mm_dst), glu_dst->data, ggml_nbytes(glu_dst)) ||
            w8a8_ptrs_overlap(mm_dst->data, ggml_nbytes(mm_dst), w_down->data, ggml_nbytes(w_down))) {
        return false;
    }
    if (!skip_f32_out) {
        if ((glu_dst->data != gate->data && w8a8_ptrs_overlap(glu_dst->data, ggml_nbytes(glu_dst), gate->data, ggml_nbytes(gate))) ||
                (glu_dst->data != up->data && w8a8_ptrs_overlap(glu_dst->data, ggml_nbytes(glu_dst), up->data, ggml_nbytes(up))) ||
                w8a8_ptrs_overlap(glu_dst->data, ggml_nbytes(glu_dst), w_down->data, ggml_nbytes(w_down))) {
            return false;
        }
    }
    const int64_t stride_blk = w_down->nb[1] / 36;
    if (static_cast<size_t>(stride_blk) * 36 != w_down->nb[1]) {
        return false;
    }
    const int M = static_cast<int>(w_down->ne[1]);
    const int K = static_cast<int>(w_down->ne[0]);
    const int N = static_cast<int>(glu_dst->ne[1] * glu_dst->ne[2] * glu_dst->ne[3]);
    const int grp   = w8a8_effective_grp(w_down, M, K, /*is_down_hint=*/true);
    const int wceil = w8a8_wceil();
    if (grp == 128 && (K & 127) != 0) {
        return false;
    }
    if ((grp == 64 || grp == 0) && (K & 63) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const bool is_capturing = nvfp4_w8a8_pf::stream_is_capturing(stream);
    const uint64_t dev_bit = (ctx.device >= 0 && ctx.device < 64) ? (uint64_t(1) << ctx.device) : 0;
    if (!is_capturing) {
        const bool attrs_ok = (grp == 128) ? nvfp4_w8a8_pf::prewarm_g128_attrs(ctx.device)
                            : (grp == 64)  ? nvfp4_w8a8_pf::prewarm_g64_attrs(ctx.device)
                                           : nvfp4_w8a8_pf::prewarm_smem_attrs(ctx.device);
        if (!attrs_ok) {
            return false;
        }
    } else if (dev_bit && (grp == 128
            ? (nvfp4_w8a8_pf::g_g128_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0
            : grp == 64
            ? (nvfp4_w8a8_pf::g_g64_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0
            : (nvfp4_w8a8_pf::g_all_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0)) {
        return false; // SMEM attrs not yet set on this device
    }

    const size_t n_grp  = (grp == 128) ? static_cast<size_t>(K >> 7)
                        : (grp == 64)  ? static_cast<size_t>(K >> 6)
                                       : 1u;

    ggml_cuda_pool & pool = ctx.pool();
    const size_t xq_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t cap = w8a8_strip_cap_bytes(ctx.device);
    const size_t uK  = static_cast<size_t>(K);
    const int n_tiles_m   = (M + 127) / 128;
    const int max_tiles_m = static_cast<int>(std::max<size_t>(1, cap / (128 * uK)));
    const int n_strips    = (n_tiles_m + max_tiles_m - 1) / max_tiles_m;
    const int strip_tiles = (n_tiles_m + n_strips - 1) / n_strips;
    const int m_strip     = std::min(M, strip_tiles * 128);

    // Allocate ALL scratch upfront so we can never skip F32 output and then fail mid-op.
    ggml_cuda_pool_alloc<int8_t> tmp_xq(pool, xq_bytes);
    ggml_cuda_pool_alloc<float>  tmp_xs(pool, static_cast<size_t>(N) * n_grp);
    ggml_cuda_pool_alloc<int8_t> w_i8(pool, static_cast<size_t>(m_strip) * uK);
    ggml_cuda_pool_alloc<float>  s_w(pool, static_cast<size_t>(m_strip) * n_grp);
    if (!tmp_xq.get() || !tmp_xs.get() || !w_i8.get() || !s_w.get() ||
            ((reinterpret_cast<uintptr_t>(tmp_xq.get()) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(w_i8.get()) & 15u) != 0u)) {
        return false;
    }

    // Drop any previous sibling activation cache entry overlapping written outputs (or on this context).
    if (!skip_f32_out) {
        ggml_cuda_nvfp4_w8a8_pf_invalidate(ctx, glu_dst->data, ggml_nbytes(glu_dst));
    }
    ggml_cuda_nvfp4_w8a8_pf_invalidate(ctx, mm_dst->data, ggml_nbytes(mm_dst));

    if (grp == 128) {
        nvfp4_w8a8_pf::launch_swiglu_quant_act_g128_i8(
            static_cast<const float *>(gate->data),
            static_cast<const float *>(up->data),
            skip_f32_out ? nullptr : static_cast<float *>(glu_dst->data),
            tmp_xq.get(),
            tmp_xs.get(),
            N, K, stream);
    } else if (grp == 64) {
        nvfp4_w8a8_pf::launch_swiglu_quant_act_g64_i8(
            static_cast<const float *>(gate->data),
            static_cast<const float *>(up->data),
            skip_f32_out ? nullptr : static_cast<float *>(glu_dst->data),
            tmp_xq.get(),
            tmp_xs.get(),
            N, K, stream);
    } else {
        nvfp4_w8a8_pf::launch_swiglu_quant_act_i8(
            static_cast<const float *>(gate->data),
            static_cast<const float *>(up->data),
            skip_f32_out ? nullptr : static_cast<float *>(glu_dst->data),
            tmp_xq.get(),
            tmp_xs.get(),
            N, K, ctx.device, stream);
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int cfg_ov = w8a8_cfg_override();
    const float * s_tensor = scale ? static_cast<const float *>(scale->data) : nullptr;
    const uint8_t * w_raw  = static_cast<const uint8_t *>(w_down->data);
    float * y_out          = static_cast<float *>(mm_dst->data);

    int strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
        const int m_cur = std::min(m_strip, M - m0);
        if (grp == 128) {
            nvfp4_w8a8_pf::launch_unpack_g128_i8(
                w_raw + static_cast<int64_t>(m0) * w_down->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_g128_i8(
                w_i8.get(), s_w.get(), tmp_xq.get(), tmp_xs.get(),
                y_out + m0, M, m_cur, N, K, nsm, ctx.device, stream);
        } else if (grp == 64) {
            nvfp4_w8a8_pf::launch_unpack_g64_i8(
                w_raw + static_cast<int64_t>(m0) * w_down->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_g64_i8(
                w_i8.get(), s_w.get(), tmp_xq.get(), tmp_xs.get(),
                y_out + m0, M, m_cur, N, K, nsm, ctx.device, stream);
        } else {
            const int cfg = nvfp4_w8a8_pf::pick_tile_cfg(m_cur, N, K, nsm, cfg_ov);
            nvfp4_w8a8_pf::launch_unpack_row_i8(
                w_raw + static_cast<int64_t>(m0) * w_down->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_i8(
                w_i8.get(), s_w.get(), tmp_xq.get(), tmp_xs.get(),
                y_out + m0, M, m_cur, N, K, cfg, ctx.device, stream);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_w8a8_fires.fetch_add(1, std::memory_order_relaxed);
    g_w8a8_glu_fusions.fetch_add(1, std::memory_order_relaxed);
    g_w8a8_strips.fetch_add(strips, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_nvfp4_w8a8_pf_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * scale) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_nvfp4_w8a8_pf_can_run(src0, src1, dst, cc)) {
        return false;
    }
    if (ggml_cuda_whole_graph_is_capturing(ctx.device)) {
        return false;
    }
    if (scale != nullptr) {
        if (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 || scale->data == nullptr) {
            return false;
        }
    }
    if (!src0->data || !src1->data || !dst->data) {
        return false;
    }
    // Disallow in-place aliasing between dst and inputs.
    if (w8a8_ptrs_overlap(dst->data, ggml_nbytes(dst), src1->data, ggml_nbytes(src1)) ||
            w8a8_ptrs_overlap(dst->data, ggml_nbytes(dst), src0->data, ggml_nbytes(src0))) {
        return false;
    }

    const int M = static_cast<int>(src0->ne[1]);
    const int K = static_cast<int>(src0->ne[0]);
    const int N = static_cast<int>(src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int64_t stride_blk = src0->nb[1] / 36;
    if (static_cast<size_t>(stride_blk) * 36 != src0->nb[1]) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const bool is_capturing = nvfp4_w8a8_pf::stream_is_capturing(stream);
    const uint64_t dev_bit = (ctx.device >= 0 && ctx.device < 64) ? (uint64_t(1) << ctx.device) : 0;
    const int grp   = w8a8_effective_grp(src0, M, K, /*is_down_hint=*/false);
    const int wceil = w8a8_wceil();
    if (grp == 128 && (K & 127) != 0) {
        return false;
    }
    if ((grp == 64 || grp == 0) && (K & 63) != 0) {
        return false;
    }
    if (!is_capturing) {
        const bool attrs_ok = (grp == 128) ? nvfp4_w8a8_pf::prewarm_g128_attrs(ctx.device)
                            : (grp == 64)  ? nvfp4_w8a8_pf::prewarm_g64_attrs(ctx.device)
                                           : nvfp4_w8a8_pf::prewarm_smem_attrs(ctx.device);
        if (!attrs_ok) {
            return false;
        }
    } else if (dev_bit && (grp == 128
            ? (nvfp4_w8a8_pf::g_g128_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0
            : grp == 64
            ? (nvfp4_w8a8_pf::g_g64_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0
            : (nvfp4_w8a8_pf::g_all_attrs_set.load(std::memory_order_relaxed) & dev_bit) == 0)) {
        return false; // SMEM attrs not yet set on this device
    }

    ggml_cuda_pool & pool = ctx.pool();

    const size_t n_grp  = (grp == 128) ? static_cast<size_t>(K >> 7)
                        : (grp == 64)  ? static_cast<size_t>(K >> 6)
                                       : 1u;

    // Reuse quantized activation buffer across sibling projections (Q/K/V/gate, ffn_gate/ffn_up).
    // Scoped per (ctx, device, stream) and keyed on effective group size so mixed-group hybrid runs stay exact.
    const size_t xq_bytes   = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t xs_off     = (xq_bytes + 255u) & ~size_t(255u);
    const size_t xs_bytes   = static_cast<size_t>(N) * n_grp * sizeof(float);
    const size_t src1_bytes = xq_bytes * sizeof(float);
    int8_t * x_i8 = nullptr;
    float *  s_a  = nullptr;

    // Cache activations for sibling projections (K <= 8192 keeps per-(ctx, stream) buffer tiny).
    const bool want_cache = (K <= 8192);
    if (want_cache) {
        bool cache_hit = false;
        bool need_quant = false;
        bool need_grow = false;
        size_t alloc_bytes = 0;
        const size_t need_bytes = xs_off + xs_bytes;
        {
            std::lock_guard<std::mutex> lock(g_act_mu);
            const w8a8_buf_key key{ &ctx, ctx.device, stream };
            w8a8_ctx_act_state & b = g_act_states[key];
            if (b.live && b.ptr != nullptr && b.src == src1->data && b.src_nb == src1_bytes &&
                    b.N == N && b.K == K && b.grp == grp && b.xq != nullptr && b.xs != nullptr) {
                x_i8 = b.xq;
                s_a  = b.xs;
                cache_hit = true;
            } else if (need_bytes > 0 && b.cap < need_bytes) {
                if (!is_capturing) {
                    // Clear cache metadata before growing so failed allocation never leaves a stale pointer.
                    // Never sync or cudaFree on growth (another thread may be capturing a CUDA graph on this GPU);
                    // instead double capacity and retire the old buffer until ggml_cuda_nvfp4_w8a8_pf_free(ctx).
                    w8a8_clear_entry_meta_locked(b);
                    const size_t doubled = b.cap > (SIZE_MAX / 2) ? need_bytes : std::max(need_bytes, b.cap * 2);
                    alloc_bytes = (doubled + ((size_t(1) << 20) - 1)) & ~((size_t(1) << 20) - 1);
                    need_grow = true;
                }
            } else if (need_bytes > 0 && b.ptr != nullptr && ((reinterpret_cast<uintptr_t>(b.ptr) & 15u) == 0u)) {
                b.src    = src1->data;
                b.src_nb = src1_bytes;
                b.N      = N;
                b.K      = K;
                b.grp    = grp;
                b.xq     = static_cast<int8_t *>(b.ptr);
                b.xs     = reinterpret_cast<float *>(static_cast<uint8_t *>(b.ptr) + xs_off);
                if (!b.live) {
                    b.live = true;
                    g_w8a8_cache_live.fetch_add(1, std::memory_order_relaxed);
                }
                x_i8 = b.xq;
                s_a  = b.xs;
                need_quant = true;
            }
        }
        if (need_grow) {
            ggml_cuda_set_device(ctx.device);
            void * p = nullptr;
            if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || p == nullptr) {
                (void) cudaGetLastError();
            } else {
                std::lock_guard<std::mutex> lock(g_act_mu);
                const w8a8_buf_key key{ &ctx, ctx.device, stream };
                w8a8_ctx_act_state & b = g_act_states[key];
                if (b.cap < alloc_bytes) {
                    if (b.ptr != nullptr) {
                        b.retired.push_back(b.ptr);
                    }
                    b.ptr = p;
                    b.cap = alloc_bytes;
                } else {
                    // Never cudaFree outside pf_free (another thread may be capturing a CUDA graph on this GPU).
                    b.retired.push_back(p);
                }
                if (b.ptr != nullptr && b.cap >= need_bytes &&
                        ((reinterpret_cast<uintptr_t>(b.ptr) & 15u) == 0u)) {
                    b.src    = src1->data;
                    b.src_nb = src1_bytes;
                    b.N      = N;
                    b.K      = K;
                    b.grp    = grp;
                    b.xq     = static_cast<int8_t *>(b.ptr);
                    b.xs     = reinterpret_cast<float *>(static_cast<uint8_t *>(b.ptr) + xs_off);
                    if (!b.live) {
                        b.live = true;
                        g_w8a8_cache_live.fetch_add(1, std::memory_order_relaxed);
                    }
                    x_i8 = b.xq;
                    s_a  = b.xs;
                    need_quant = true;
                }
            }
        }
        if (cache_hit) {
            g_w8a8_act_hits.fetch_add(1, std::memory_order_relaxed);
        } else if (need_quant) {
            if (grp == 128) {
                nvfp4_w8a8_pf::launch_quant_act_g128_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
            } else if (grp == 64) {
                nvfp4_w8a8_pf::launch_quant_act_g64_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
            } else {
                nvfp4_w8a8_pf::launch_quant_act_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
            }
        }
    }

    // Fallback uncached activation quant (e.g. ffn_down with K=19968, no sibling).
    ggml_cuda_pool_alloc<int8_t> tmp_xq;
    ggml_cuda_pool_alloc<float>  tmp_xs;
    if (x_i8 == nullptr) {
        x_i8 = tmp_xq.alloc(pool, xq_bytes);
        s_a  = tmp_xs.alloc(pool, static_cast<size_t>(N) * n_grp);
        if (!x_i8 || !s_a || ((reinterpret_cast<uintptr_t>(x_i8) & 15u) != 0u)) {
            return false;
        }
        if (grp == 128) {
            nvfp4_w8a8_pf::launch_quant_act_g128_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
        } else if (grp == 64) {
            nvfp4_w8a8_pf::launch_quant_act_g64_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
        } else {
            nvfp4_w8a8_pf::launch_quant_act_i8(static_cast<const float *>(src1->data), x_i8, s_a, N, K, stream);
        }
    }

    // Strip M so transient W_i8 scratch stays under cap (max ~160 MiB on 24 GB, ~64 MiB on <=12 GB).
    const size_t cap = w8a8_strip_cap_bytes(ctx.device);
    const size_t uK  = static_cast<size_t>(K);
    const int n_tiles_m   = (M + 127) / 128;
    const int max_tiles_m = static_cast<int>(std::max<size_t>(1, cap / (128 * uK)));
    const int n_strips    = (n_tiles_m + max_tiles_m - 1) / max_tiles_m;
    const int strip_tiles = (n_tiles_m + n_strips - 1) / n_strips;
    const int m_strip     = std::min(M, strip_tiles * 128);

    ggml_cuda_pool_alloc<int8_t> w_i8(pool, static_cast<size_t>(m_strip) * uK);
    ggml_cuda_pool_alloc<float>  s_w(pool, static_cast<size_t>(m_strip) * n_grp);
    if (!w_i8.get() || !s_w.get() || ((reinterpret_cast<uintptr_t>(w_i8.get()) & 15u) != 0u)) {
        return false;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int cfg_ov = w8a8_cfg_override();
    const float * s_tensor = scale ? static_cast<const float *>(scale->data) : nullptr;
    const uint8_t * w_raw  = static_cast<const uint8_t *>(src0->data);
    float * y_out          = static_cast<float *>(dst->data);

    int strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
        const int m_cur = std::min(m_strip, M - m0);
        if (grp == 128) {
            nvfp4_w8a8_pf::launch_unpack_g128_i8(
                w_raw + static_cast<int64_t>(m0) * src0->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_g128_i8(
                w_i8.get(), s_w.get(), x_i8, s_a,
                y_out + m0, M, m_cur, N, K, nsm, ctx.device, stream);
        } else if (grp == 64) {
            nvfp4_w8a8_pf::launch_unpack_g64_i8(
                w_raw + static_cast<int64_t>(m0) * src0->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_g64_i8(
                w_i8.get(), s_w.get(), x_i8, s_a,
                y_out + m0, M, m_cur, N, K, nsm, ctx.device, stream);
        } else {
            const int cfg = nvfp4_w8a8_pf::pick_tile_cfg(m_cur, N, K, nsm, cfg_ov);
            nvfp4_w8a8_pf::launch_unpack_row_i8(
                w_raw + static_cast<int64_t>(m0) * src0->nb[1],
                stride_blk, w_i8.get(), s_w.get(), m_cur, K, s_tensor, stream, wceil);
            nvfp4_w8a8_pf::launch_gemm_i8(
                w_i8.get(), s_w.get(), x_i8, s_a,
                y_out + m0, M, m_cur, N, K, cfg, ctx.device, stream);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_w8a8_fires.fetch_add(1, std::memory_order_relaxed);
    g_w8a8_strips.fetch_add(strips, std::memory_order_relaxed);
    return true;
}

#endif // !GGML_CUDA_NVFP4_W8A8_STANDALONE

#else // GGML_USE_HIP || GGML_USE_MUSA

#ifndef GGML_CUDA_NVFP4_W8A8_STANDALONE
bool ggml_cuda_nvfp4_w8a8_pf_enabled() { return false; }
bool ggml_cuda_nvfp4_w8a8_pf_can_run(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) { return false; }
bool ggml_cuda_nvfp4_w8a8_pf_try_glu_mm(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, bool) { return false; }
bool ggml_cuda_nvfp4_w8a8_pf_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_nvfp4_w8a8_pf_reset(ggml_backend_cuda_context *) {}
void ggml_cuda_nvfp4_w8a8_pf_free(ggml_backend_cuda_context *) {}
void ggml_cuda_nvfp4_w8a8_pf_invalidate(ggml_backend_cuda_context &, const void *, size_t) {}
#endif

#endif // !HIP && !MUSA
