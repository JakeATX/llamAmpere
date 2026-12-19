// [NANO-CLIMB Unit B] Fused N=1 Ampere (sm_86) hyper-connection residual write + read(s) + RMSNorm.
//
// =================================================================================================
// TARGET CHAIN & BYTE / TIME MATH (NemoChonk Nano 95B-A7B, E = 3072, N = 1 decode, RTX 3090 / 3090 Ti)
// =================================================================================================
//
// Why this chain (from HOME 3090 Ti 4K plain-decode nsys profile, 471 tokens, 14.7 ms/tok GPU kernels):
//   Every sublayer boundary of NemoChonk Nano's 40 trunk blocks (72 writes + 101 reads per token:
//   40 attention reads, 28 MoE shortcut reads, 32 FFN reads, 1 output-head read) runs the plain-op
//   3-stream hyper-connection graph in src/models/nemochonk.cpp:
//     write (72/tok):  mul_mat(hc_*_mix [3,3], S [3,E])           -> ampere_sgemm_32x128_tn  (1.4%, 0.206 ms/tok)
//                    + mul_mat(hc_*_write [1,3], u [1,E])         -> cublas gemv             (0.7%, 0.103 ms/tok)
//                    + add(mix*S, w*u)                            -> k_bin_bcast<add>        (0.8%, 0.118 ms/tok)
//     read  (101/tok): mul_mat(hc_*_read [3], S [3,E])            -> ampere_sgemm_128x32_tn  (3.2%, 0.465 ms/tok)
//                    + rms_norm(sum [E]) * gamma [E]              -> rms_norm_f32<1024>      (2.1%, 0.317 ms/tok)
//     init  (1/tok):   repeat(x -> S [3,E])                       -> k_bin_bcast<repeat>     (~0.002 ms/tok)
//
//   Total BEFORE: 419 launches/token, 1.21 ms/token GPU kernel time (8.2% of ALL 14.7 ms/tok GPU time,
//                 representing >70% of the ~1.7 ms small-op tail).
//   Total AFTER:   74 launches/token (1 repeat + 1 initial read + 72 write+read boundaries)
//                 = -345 launches/token eliminated (82.3% reduction in residual launches).
//
// Byte math per boundary at E = 3072 (F32, 12,288 B per vector):
//   Unfused 2-read boundary (28 MoE boundaries/tok, 7 launches):
//     mix*S (73.8 KB) + w*u (49.2 KB) + add (110.6 KB) + 2x read (98.3 KB) + 2x rms_norm (73.7 KB)
//     = 405.6 KB moved across 7 launches.
//   Unfused 1-read boundary (44 boundaries/tok, 5 launches):
//     = 319.6 KB moved across 5 launches.
//   Whole-token unfused residual traffic: ~25.5 MB.
//
//   Fused 2-read boundary (1 launch):
//     Read once:  S[0..2] (36,864 B) + U (12,288 B) + g0 (12,288 B) + g1 (12,288 B) + coeffs (72 B) = 73.8 KB.
//     Write once: S'[0..2] (36,864 B) + o0 (12,288 B) + o1 (12,288 B)                               = 61.4 KB.
//     Total = 135.2 KB (3.0x fewer bytes than unfused; 110.6 KB for 1-read, 2.9x fewer).
//   Whole-token fused residual traffic: ~8.7 MB (-16.8 MB), all working vectors hot in 6 MB L2 cache.
//
// Time math (RTX 3090 sm_86, 936 GB/s DRAM, ~220 GB/s single-SM L1/L2 port; HOME 3090 Ti 1008 GB/s):
//   - Transfer on 1 Ampere SM from L2: 135.2 KB / 220 GB/s = 0.61 us (0.50 us for 1-read).
//   - Compute + 1 BAR.SYNC + overlapped g0/g1 prefetch: ~0.15 us.
//   - CUDA-graph launch/drain floor: ~1.0-1.5 us -> ~1.8-2.4 us/launch total (vs ~5.5-7.47 us in m5-res.cu).
//   - 73 fused launches x ~2.1 us = ~0.15-0.18 ms/tok -> ~1.03-1.06 ms/tok GPU kernel time saved.
//   - Eliminating 345 launch boundaries/tok inside CUDA-graphed ONEGRAPH decode saves an additional
//     ~0.2-0.5 ms/tok of inter-launch gaps -> ~1.2-1.5 ms/tok total expected decode savings.
//
// Design choices (and why this avoids m5-res.cu / M5-WIRE-MOE's issues):
//   1. Strict N=1 only: falls back to plain graph for N > 1 (never produces multi-token strided read views
//      that broke MTP NextN extraction and forced strided scalar convert_unary in M5-WIRE-MOE).
//   2. 16-byte float4 vector loads/stores (LDG.E.128 / STG.E.128) on every vector read and write (no scalar
//      element loops, no runtime stride multiply, no runtime fma/has_up/n_read branches inside inner loop).
//   3. Exact E=3072 specialization: 1 CTA of 768 threads (24 warps = 1 float4/thread, zero loop, zero
//      bounds checks), uniform-cache (__ldg) scalar coefficient loads, single-barrier block reduction
//      (every warp butterfly-reduces the 24 warp partials in parallel: 1 __syncthreads() total on fast path),
//      and norm weight g0/g1 float4 loads issued BEFORE the barrier so fetch latency overlaps reduction.
//   4. Tensor cores are intentionally not used: the projections are 3x3 and 1x3 scalar stream mixes
//      (~0.2 FLOP/byte, strictly L2/launch-latency bound, below 16x8 MMA minimum tile sizes).
//   5. Spill budget: __launch_bounds__(768, 1) grants 80 regs/thread on sm_86; live set across the single
//      barrier is v0 (4) + w0 (4) + [v1 (4) + w1 (4)] + ~16 scalars/ptrs = ~32-40 regs/thread (target 0 spill).
//      General E % 4 == 0 (E <= 8192) kernel uses __launch_bounds__(512, 1) (128 regs/thread ceiling, K = 4)
//      with ~48 regs/thread peak (target 0 spill). Verify with -Xptxas -v at build.
//   6. Zero dynamic scratch, zero memset, zero host sync: 100% CUDA-graph (ONEGRAPH) safe.
//   7. Overflow-safe cold path under -use_fast_math: power-of-two half-scaling via __fmul_rn (prevents
//      -use_fast_math from reassociating pa*pb into a flushed subnormal), isolated in a cold branch so the
//      fast path pays zero extra multiplies or live scale registers.
//
// Gate: LLAMA_NANO_FUSE_TAIL=1 (default OFF).

#include "nano-hc-tail.cuh"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_nano_hc_tail_enabled(void) {
    return false;
}

bool ggml_cuda_nano_hc_tail_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

int64_t ggml_cuda_nano_hc_tail_launch_count(int device) {
    GGML_UNUSED(device);
    return 0;
}

#else // NVIDIA CUDA

namespace {

std::atomic<int64_t> g_nano_hc_tail_launches[GGML_CUDA_MAX_DEVICES];
std::atomic<int>     g_nano_hc_tail_told[GGML_CUDA_MAX_DEVICES];

__device__ __forceinline__ float nano_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float nano_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

// Single-barrier block-wide reduction for 1 or 2 values (NW <= 32 warps).
// Every thread in the CTA receives the identical reduced result in tot0 (and tot1 if N_READ > 1).
// Callers reusing s_red in a subsequent call (cold overflow path only) must execute __syncthreads() first.
template <int NW, int N_READ, bool IS_MAX>
__device__ __forceinline__ void nano_block_reduce(
        float a0, float a1,
        float (*s_red)[NW],
        float & tot0, float & tot1) {
    static_assert(NW >= 1 && NW <= 32, "NW must fit in one warp");
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    a0 = IS_MAX ? nano_warp_max(a0) : nano_warp_sum(a0);
    if constexpr (N_READ > 1) {
        a1 = IS_MAX ? nano_warp_max(a1) : nano_warp_sum(a1);
    } else {
        (void) a1;
    }

    if (lane == 0) {
        s_red[0][wid] = a0;
        if constexpr (N_READ > 1) {
            s_red[1][wid] = a1;
        }
    }
    __syncthreads();

    const float r0 = (lane < NW) ? s_red[0][lane] : 0.0f;
    tot0 = IS_MAX ? nano_warp_max(r0) : nano_warp_sum(r0);
    if constexpr (N_READ > 1) {
        const float r1 = (lane < NW) ? s_red[1][lane] : 0.0f;
        tot1 = IS_MAX ? nano_warp_max(r1) : nano_warp_sum(r1);
    } else {
        tot1 = 0.0f;
    }
}

// All three coefficients are always multiplied (never skip off-diagonal zeros), preserving 0 * inf = NaN
// identically to the unfused mul_mat path. fmaf compiles to IEEE fma.rn.f32 even under -use_fast_math.
__device__ __forceinline__ float4 nano_dot3_v4(
        const float a0, const float a1, const float a2,
        const float4 x0, const float4 x1, const float4 x2) {
    float4 r;
    r.x = fmaf(a2, x2.x, fmaf(a1, x1.x, a0 * x0.x));
    r.y = fmaf(a2, x2.y, fmaf(a1, x1.y, a0 * x0.y));
    r.z = fmaf(a2, x2.z, fmaf(a1, x1.z, a0 * x0.z));
    r.w = fmaf(a2, x2.w, fmaf(a1, x1.w, a0 * x0.w));
    return r;
}

__device__ __forceinline__ float4 nano_dot3_add_v4(
        const float a0, const float a1, const float a2, const float aw,
        const float4 x0, const float4 x1, const float4 x2, const float4 u) {
    float4 r;
    r.x = fmaf(aw, u.x, fmaf(a2, x2.x, fmaf(a1, x1.x, a0 * x0.x)));
    r.y = fmaf(aw, u.y, fmaf(a2, x2.y, fmaf(a1, x1.y, a0 * x0.y)));
    r.z = fmaf(aw, u.z, fmaf(a2, x2.z, fmaf(a1, x1.z, a0 * x0.z)));
    r.w = fmaf(aw, u.w, fmaf(a2, x2.w, fmaf(a1, x1.w, a0 * x0.w)));
    return r;
}

__device__ __forceinline__ float nano_sumsq_v4(const float4 v, float acc) {
    acc = fmaf(v.x, v.x, acc);
    acc = fmaf(v.y, v.y, acc);
    acc = fmaf(v.z, v.z, acc);
    acc = fmaf(v.w, v.w, acc);
    return acc;
}

__device__ __forceinline__ float nano_maxabs_v4(const float4 v, float cur) {
    cur = fmaxf(cur, fabsf(v.x));
    cur = fmaxf(cur, fabsf(v.y));
    cur = fmaxf(cur, fabsf(v.z));
    cur = fmaxf(cur, fabsf(v.w));
    return cur;
}

// Multiply by two normal power-of-two halves in strict left-to-right order (__fmul_rn prevents -use_fast_math
// from reassociating pa*pb into a subnormal flushed to zero). Cold overflow path only.
__device__ __forceinline__ float4 nano_scale2_v4(const float4 v, const float pa, const float pb) {
    float4 r;
    r.x = __fmul_rn(__fmul_rn(v.x, pa), pb);
    r.y = __fmul_rn(__fmul_rn(v.y, pa), pb);
    r.z = __fmul_rn(__fmul_rn(v.z, pa), pb);
    r.w = __fmul_rn(__fmul_rn(v.w, pa), pb);
    return r;
}

__device__ __forceinline__ float4 nano_norm_mul_v4(const float4 v, const float rs, const float4 g) {
    float4 r;
    r.x = (v.x * rs) * g.x;
    r.y = (v.y * rs) * g.y;
    r.z = (v.z * rs) * g.z;
    r.w = (v.w * rs) * g.w;
    return r;
}

// =================================================================================================
// Specialized N=1, E=3072 kernel: 1 CTA x 768 threads (24 warps), exactly 1 float4 per thread.
// Zero loop, zero bounds checks, 1 __syncthreads() on fast path, g0/g1 loads overlapped with barrier.
// =================================================================================================
template <bool HAS_UP, int N_READ>
__global__ void __launch_bounds__(768, 1) nano_hc_tail_exact3072(
        const float4 * __restrict__ S,
        const int64_t               sS1_v4,
        const float4 * __restrict__ U,
        const float  * __restrict__ mix,
        const float  * __restrict__ ws,
        const float  * __restrict__ rd0,
        const float4 * __restrict__ g0,
        const float  * __restrict__ rd1,
        const float4 * __restrict__ g1,
        float4       * __restrict__ dst,
        const float eps) {
    constexpr int NVEC = 768; // 3072 / 4
    constexpr int NW   = 24;  // 768 / 32
    constexpr float INV_E = 1.0f / 3072.0f;

    __shared__ float s_red[2][NW];

    const int tid = threadIdx.x;

    // 16-byte LDG.E.128 loads. When sS1_v4 == 0 (zero-stride broadcast view), skip the two redundant loads.
    const float4 s0 = S[tid];
    const float4 s1 = (sS1_v4 == 0) ? s0 : S[sS1_v4 + tid];
    const float4 s2 = (sS1_v4 == 0) ? s0 : S[2 * sS1_v4 + tid];

    float4 n0, n1, n2;
    if constexpr (HAS_UP) {
        const float4 u = U[tid];
        const float m00 = __ldg(mix + 0), m01 = __ldg(mix + 1), m02 = __ldg(mix + 2);
        const float m10 = __ldg(mix + 3), m11 = __ldg(mix + 4), m12 = __ldg(mix + 5);
        const float m20 = __ldg(mix + 6), m21 = __ldg(mix + 7), m22 = __ldg(mix + 8);
        const float w0s = __ldg(ws + 0),  w1s = __ldg(ws + 1),  w2s = __ldg(ws + 2);

        n0 = nano_dot3_add_v4(m00, m01, m02, w0s, s0, s1, s2, u);
        n1 = nano_dot3_add_v4(m10, m11, m12, w1s, s0, s1, s2, u);
        n2 = nano_dot3_add_v4(m20, m21, m22, w2s, s0, s1, s2, u);

        dst[0 * NVEC + tid] = n0;
        dst[1 * NVEC + tid] = n1;
        dst[2 * NVEC + tid] = n2;
    } else {
        (void) U; (void) mix; (void) ws;
        n0 = s0;
        n1 = s1;
        n2 = s2;
    }

    const float a00 = __ldg(rd0 + 0), a01 = __ldg(rd0 + 1), a02 = __ldg(rd0 + 2);
    const float4 v0 = nano_dot3_v4(a00, a01, a02, n0, n1, n2);
    const float ss0 = nano_sumsq_v4(v0, 0.0f);

    // Issue g0 (and g1) 16-byte loads BEFORE the reduction barrier so fetch latency overlaps BAR.SYNC.
    const float4 w0 = g0[tid];

    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  ss1 = 0.0f;
    if constexpr (N_READ > 1) {
        const float a10 = __ldg(rd1 + 0), a11 = __ldg(rd1 + 1), a12 = __ldg(rd1 + 2);
        v1  = nano_dot3_v4(a10, a11, a12, n0, n1, n2);
        ss1 = nano_sumsq_v4(v1, 0.0f);
        w1  = g1[tid];
    } else {
        (void) rd1; (void) g1;
    }

    float tot0 = 0.0f, tot1 = 0.0f;
    nano_block_reduce<NW, N_READ, false>(ss0, ss1, s_red, tot0, tot1);

    const float rf0 = rsqrtf(fmaf(tot0, INV_E, eps));
    const bool  ov0 = isinf(tot0);
    float rf1 = 0.0f;
    bool  ov1 = false;
    if constexpr (N_READ > 1) {
        rf1 = rsqrtf(fmaf(tot1, INV_E, eps));
        ov1 = isinf(tot1);
    }

    float4 * __restrict__ o0 = dst + (HAS_UP ? 3 : 0) * NVEC;

    if (!(ov0 || ov1)) {
        o0[tid] = nano_norm_mul_v4(v0, rf0, w0);
        if constexpr (N_READ > 1) {
            float4 * __restrict__ o1 = o0 + NVEC;
            o1[tid] = nano_norm_mul_v4(v1, rf1, w1);
        }
        return;
    }

    // Cold overflow path: finite values whose squares overflow FP32 (e.g., 1e18, 3e38).
    // Block-uniform because tot0/tot1 are identical on every thread.
    __syncthreads();
    const float m0 = nano_maxabs_v4(v0, 0.0f);
    float m1 = 0.0f;
    if constexpr (N_READ > 1) {
        m1 = nano_maxabs_v4(v1, 0.0f);
    }
    float max0 = 0.0f, max1 = 0.0f;
    nano_block_reduce<NW, N_READ, true>(m0, m1, s_red, max0, max1);
    __syncthreads();

    const bool  s0_ok = ov0 && !isinf(max0) && max0 > 0.0f;
    const int   k0    = s0_ok ? ((__float_as_int(max0) >> 23) & 0xff) - 127 + 30 : 0;
    const float p0a   = __int_as_float((127 - k0 / 2) << 23);
    const float p0b   = __int_as_float((127 - (k0 - k0 / 2)) << 23);
    const float4 t0   = nano_scale2_v4(v0, p0a, p0b);
    const float  q0   = nano_sumsq_v4(t0, 0.0f);

    bool   s1_ok = false;
    float4 t1    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  q1    = 0.0f;
    if constexpr (N_READ > 1) {
        s1_ok = ov1 && !isinf(max1) && max1 > 0.0f;
        const int   k1  = s1_ok ? ((__float_as_int(max1) >> 23) & 0xff) - 127 + 30 : 0;
        const float p1a = __int_as_float((127 - k1 / 2) << 23);
        const float p1b = __int_as_float((127 - (k1 - k1 / 2)) << 23);
        t1 = nano_scale2_v4(v1, p1a, p1b);
        q1 = nano_sumsq_v4(t1, 0.0f);
    } else {
        (void) s1_ok; (void) t1; (void) w1; (void) rf1;
    }

    float sq0 = 0.0f, sq1 = 0.0f;
    nano_block_reduce<NW, N_READ, false>(q0, q1, s_red, sq0, sq1);

    const float rs0 = s0_ok ? rsqrtf(sq0 * INV_E) : rf0;
    o0[tid] = nano_norm_mul_v4(t0, rs0, w0);
    if constexpr (N_READ > 1) {
        const float rs1 = s1_ok ? rsqrtf(sq1 * INV_E) : rf1;
        float4 * __restrict__ o1 = o0 + NVEC;
        o1[tid] = nano_norm_mul_v4(t1, rs1, w1);
    }
}

// =================================================================================================
// General N=1, E % 4 == 0 (E <= 8192) vectorized kernel: 1 CTA x 512 threads (16 warps), up to
// K = 4 float4 per thread (covers 512 * 4 * 4 = 8192). __launch_bounds__(512, 1) grants 128 regs/thr.
// =================================================================================================
template <int NT, int K, bool HAS_UP, int N_READ>
__global__ void __launch_bounds__(NT, 1) nano_hc_tail_vec4(
        const float4 * __restrict__ S,
        const int64_t               sS1_v4,
        const float4 * __restrict__ U,
        const float  * __restrict__ mix,
        const float  * __restrict__ ws,
        const float  * __restrict__ rd0,
        const float4 * __restrict__ g0,
        const float  * __restrict__ rd1,
        const float4 * __restrict__ g1,
        float4       * __restrict__ dst,
        const int n_vec,
        const float inv_E,
        const float eps) {
    static_assert(NT % 32 == 0 && NT <= 1024, "bad NT");
    constexpr int NW = NT / 32;

    __shared__ float s_red[2][NW];

    const int tid = threadIdx.x;

    float m[9] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float w[3] = { 0.0f, 0.0f, 0.0f };
    if constexpr (HAS_UP) {
#pragma unroll
        for (int i = 0; i < 9; ++i) { m[i] = __ldg(mix + i); }
#pragma unroll
        for (int i = 0; i < 3; ++i) { w[i] = __ldg(ws + i); }
    } else {
        (void) U; (void) mix; (void) ws; (void) m; (void) w;
    }
    const float a00 = __ldg(rd0 + 0), a01 = __ldg(rd0 + 1), a02 = __ldg(rd0 + 2);
    float a1[3] = { 0.0f, 0.0f, 0.0f };
    if constexpr (N_READ > 1) {
        a1[0] = __ldg(rd1 + 0); a1[1] = __ldg(rd1 + 1); a1[2] = __ldg(rd1 + 2);
    } else {
        (void) rd1; (void) g1; (void) a1;
    }

    float4 v0[K];
    float4 v1[N_READ > 1 ? K : 1];
    float ss0 = 0.0f;
    float ss1 = 0.0f;

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * NT;
        if (i < n_vec) {
            const float4 s0 = S[i];
            const float4 s1 = (sS1_v4 == 0) ? s0 : S[sS1_v4 + i];
            const float4 s2 = (sS1_v4 == 0) ? s0 : S[2 * sS1_v4 + i];

            float4 n0, n1, n2;
            if constexpr (HAS_UP) {
                const float4 u = U[i];
                n0 = nano_dot3_add_v4(m[0], m[1], m[2], w[0], s0, s1, s2, u);
                n1 = nano_dot3_add_v4(m[3], m[4], m[5], w[1], s0, s1, s2, u);
                n2 = nano_dot3_add_v4(m[6], m[7], m[8], w[2], s0, s1, s2, u);

                dst[0 * n_vec + i] = n0;
                dst[1 * n_vec + i] = n1;
                dst[2 * n_vec + i] = n2;
            } else {
                n0 = s0;
                n1 = s1;
                n2 = s2;
            }

            v0[k] = nano_dot3_v4(a00, a01, a02, n0, n1, n2);
            ss0   = nano_sumsq_v4(v0[k], ss0);
            if constexpr (N_READ > 1) {
                v1[k] = nano_dot3_v4(a1[0], a1[1], a1[2], n0, n1, n2);
                ss1   = nano_sumsq_v4(v1[k], ss1);
            }
        } else {
            v0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (N_READ > 1) {
                v1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
    if constexpr (N_READ == 1) {
        (void) v1;
    }

    float tot0 = 0.0f, tot1 = 0.0f;
    nano_block_reduce<NW, N_READ, false>(ss0, ss1, s_red, tot0, tot1);

    const float rf0 = rsqrtf(fmaf(tot0, inv_E, eps));
    const bool  ov0 = isinf(tot0);
    float rf1 = 0.0f;
    bool  ov1 = false;
    if constexpr (N_READ > 1) {
        rf1 = rsqrtf(fmaf(tot1, inv_E, eps));
        ov1 = isinf(tot1);
    }

    float4 * __restrict__ o0 = dst + (HAS_UP ? 3 : 0) * n_vec;

    if (!(ov0 || ov1)) {
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int i = tid + k * NT;
            if (i < n_vec) {
                o0[i] = nano_norm_mul_v4(v0[k], rf0, g0[i]);
                if constexpr (N_READ > 1) {
                    float4 * __restrict__ o1 = o0 + n_vec;
                    o1[i] = nano_norm_mul_v4(v1[k], rf1, g1[i]);
                }
            }
        }
        return;
    }

    // Cold overflow path.
    __syncthreads();
    float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        m0 = nano_maxabs_v4(v0[k], m0);
        if constexpr (N_READ > 1) {
            m1 = nano_maxabs_v4(v1[k], m1);
        }
    }
    float max0 = 0.0f, max1 = 0.0f;
    nano_block_reduce<NW, N_READ, true>(m0, m1, s_red, max0, max1);
    __syncthreads();

    const bool  s0_ok = ov0 && !isinf(max0) && max0 > 0.0f;
    const int   k0    = s0_ok ? ((__float_as_int(max0) >> 23) & 0xff) - 127 + 30 : 0;
    const float p0a   = __int_as_float((127 - k0 / 2) << 23);
    const float p0b   = __int_as_float((127 - (k0 - k0 / 2)) << 23);

    bool  s1_ok = false;
    float p1a = 1.0f, p1b = 1.0f;
    if constexpr (N_READ > 1) {
        s1_ok = ov1 && !isinf(max1) && max1 > 0.0f;
        const int k1 = s1_ok ? ((__float_as_int(max1) >> 23) & 0xff) - 127 + 30 : 0;
        p1a = __int_as_float((127 - k1 / 2) << 23);
        p1b = __int_as_float((127 - (k1 - k1 / 2)) << 23);
    } else {
        (void) s1_ok; (void) p1a; (void) p1b; (void) rf1;
    }

    float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        v0[k] = nano_scale2_v4(v0[k], p0a, p0b);
        q0    = nano_sumsq_v4(v0[k], q0);
        if constexpr (N_READ > 1) {
            v1[k] = nano_scale2_v4(v1[k], p1a, p1b);
            q1    = nano_sumsq_v4(v1[k], q1);
        }
    }

    float sq0 = 0.0f, sq1 = 0.0f;
    nano_block_reduce<NW, N_READ, false>(q0, q1, s_red, sq0, sq1);

    const float rs0 = s0_ok ? rsqrtf(sq0 * inv_E) : rf0;
    float rs1 = 0.0f;
    if constexpr (N_READ > 1) {
        rs1 = s1_ok ? rsqrtf(sq1 * inv_E) : rf1;
    } else {
        (void) rs1;
    }

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * NT;
        if (i < n_vec) {
            o0[i] = nano_norm_mul_v4(v0[k], rs0, g0[i]);
            if constexpr (N_READ > 1) {
                float4 * __restrict__ o1 = o0 + n_vec;
                o1[i] = nano_norm_mul_v4(v1[k], rs1, g1[i]);
            }
        }
    }
}

template <bool HAS_UP, int N_READ>
void nano_hc_tail_launch(
        ggml_backend_cuda_context & ctx,
        const float4 * S, const int64_t sS1_v4,
        const float4 * U,
        const float  * mix, const float  * ws,
        const float  * rd0, const float4 * g0,
        const float  * rd1, const float4 * g1,
        float4 * dst,
        const int E,
        const float eps) {
    cudaStream_t stream = ctx.stream();
    if (E == 3072) {
        nano_hc_tail_exact3072<HAS_UP, N_READ><<<1, 768, 0, stream>>>(
            S, sS1_v4, U, mix, ws, rd0, g0, rd1, g1, dst, eps);
    } else {
        const int n_vec = E >> 2;
        const float inv_E = 1.0f / (float) E;
        nano_hc_tail_vec4<512, 4, HAS_UP, N_READ><<<1, 512, 0, stream>>>(
            S, sS1_v4, U, mix, ws, rd0, g0, rd1, g1, dst, n_vec, inv_E, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_nano_hc_tail_enabled(void) {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_NANO_FUSE_TAIL");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_nano_hc_tail_launch_count(int device) {
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES
        ? g_nano_hc_tail_launches[device].load(std::memory_order_relaxed)
        : 0;
}

bool ggml_cuda_nano_hc_tail_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_nano_hc_tail_enabled() || !ggml_m5_res_valid(dst)) {
        return false;
    }

    const ggml_tensor * S = dst->src[0];
    const int64_t E = S->ne[0];
    const int64_t T = S->ne[2];
    if (T != 1 || E < 4 || E > GGML_M5_RES_MAX_EMBD || (E & 3) != 0) {
        return false; // N=1 only, float4-divisible E only; fall back to ggml_cuda_m5_res otherwise
    }

    // Require E-innermost layout with 16-byte aligned stream stride (covers nb[1] == 0 broadcast,
    // contiguous nb[1] == 4*E, and 16-byte padded views).
    if (S->nb[0] != sizeof(float) || (S->nb[1] & 15) != 0) {
        return false;
    }

    const int n_read = ggml_get_op_params_i32(dst, 1);
    const int has_up = ggml_get_op_params_i32(dst, 2);
    if ((n_read != 1 && n_read != 2) || (has_up != 0 && has_up != 1)) {
        return false;
    }

    const ggml_tensor * U   = has_up ? dst->src[1] : nullptr;
    const ggml_tensor * mix = has_up ? dst->src[2] : nullptr;
    const ggml_tensor * ws  = has_up ? dst->src[3] : nullptr;
    const ggml_tensor * rd0 = dst->src[4];
    const ggml_tensor * g0  = dst->src[5];
    const ggml_tensor * rd1 = n_read > 1 ? dst->src[6] : nullptr;
    const ggml_tensor * g1  = n_read > 1 ? dst->src[7] : nullptr;

    // Verify 16-byte alignment for every float4-accessed tensor.
    if (((uintptr_t) S->data & 15) != 0 ||
        ((uintptr_t) dst->data & 15) != 0 ||
        ((uintptr_t) g0->data & 15) != 0 ||
        (has_up && ((uintptr_t) U->data & 15) != 0) ||
        (n_read > 1 && ((uintptr_t) g1->data & 15) != 0)) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float4 * S_v4   = (const float4 *) S->data;
    const int64_t  sS1_v4 = (int64_t) (S->nb[1] >> 4);
    const float4 * U_v4   = has_up ? (const float4 *) U->data : nullptr;
    const float  * mix_p  = has_up ? (const float *) mix->data : nullptr;
    const float  * ws_p   = has_up ? (const float *) ws->data : nullptr;
    const float  * rd0_p  = (const float *) rd0->data;
    const float4 * g0_v4  = (const float4 *) g0->data;
    const float  * rd1_p  = n_read > 1 ? (const float *) rd1->data : nullptr;
    const float4 * g1_v4  = n_read > 1 ? (const float4 *) g1->data : nullptr;
    float4       * dst_v4 = (float4 *) dst->data;

    if (has_up) {
        if (n_read == 1) {
            nano_hc_tail_launch<true, 1>(ctx, S_v4, sS1_v4, U_v4, mix_p, ws_p, rd0_p, g0_v4, rd1_p, g1_v4, dst_v4, (int) E, eps);
        } else {
            nano_hc_tail_launch<true, 2>(ctx, S_v4, sS1_v4, U_v4, mix_p, ws_p, rd0_p, g0_v4, rd1_p, g1_v4, dst_v4, (int) E, eps);
        }
    } else {
        if (n_read == 1) {
            nano_hc_tail_launch<false, 1>(ctx, S_v4, sS1_v4, U_v4, mix_p, ws_p, rd0_p, g0_v4, rd1_p, g1_v4, dst_v4, (int) E, eps);
        } else {
            nano_hc_tail_launch<false, 2>(ctx, S_v4, sS1_v4, U_v4, mix_p, ws_p, rd0_p, g0_v4, rd1_p, g1_v4, dst_v4, (int) E, eps);
        }
    }

    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        g_nano_hc_tail_launches[dev].fetch_add(1, std::memory_order_relaxed);
        if (has_up && g_nano_hc_tail_told[dev].exchange(1, std::memory_order_relaxed) == 0) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            const bool capturing = cudaStreamIsCapturing(ctx.stream(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
            fprintf(stderr, "[NANO-TAIL] ENGAGED fused N=1 hyper-connection residual+norm (LLAMA_NANO_FUSE_TAIL=1) "
                            "on CUDA device %d: %s (E=%d reads=%d block=%d vec4=16B)\n",
                    dev, capturing ? "recorded into CUDA graph capture" : "launch accepted",
                    (int) E, n_read, E == 3072 ? 768 : 512);
        }
    }

    return true;
}

#endif // NVIDIA CUDA
