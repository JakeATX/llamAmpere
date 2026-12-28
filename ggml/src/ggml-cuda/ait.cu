// AI+ tile layout (AITk, ggml-ait.h): CUDA reference path = rotated-basis reconstruct (level x row scale / 64) x the
// emulated activation path of the tile kernel (H256 rotation, x column scale, int8 round trip with one scale per
// (token, slice)), then cuBLAS SGEMM in row slabs. This is the W4A8-style arithmetic of the fast kernel up to summation
// order, so KL measured on it is the KL of the format. N <= 8 tokens take the tile-chain IMMA kernel (k_ait_mmv) unless
// GGML_CUDA_AIT_ORDERED=0 restores the legacy unordered sum for comparison; GGML_CUDA_AIT_FUSE=1 (opt-in, default 0) sums the ordered slots inside the main kernel instead of a second kernel.
// GGML_CUDA_AIT_SUM_CURSOR=1 advances ordered-sum bounds without per-partial division (default off; second sum kernel only).
// GGML_CUDA_AIT_CTA (default 2 = one warp per tile and token in the epilogue; 1 = same sum, one thread per output; 0 = off, ordered slots; GGML_CUDA_AIT_CTA_LOG=1 prints which shapes engaged): the CTA adds its warps' tile sums in fixed order in shared memory and issues at most two atomics per output, so no slot buffer and no second kernel (shapes that do not qualify keep the ordered slots).
// GGML_CUDA_AIT_REF=1; GGML_CUDA_AIT_WARPS = warps per block of it (default 12),
// GGML_CUDA_AIT_FULL = 1 (default): fully unrolled chunk loop, 0 = rolled 4 x 4 groups (Gate 2 10-23: unrolled 8-13% faster at N=1, every rate). GGML_CUDA_AIT_EXACT=1: f32 activations (no int8 round trip; the
// A/B for the activation quantizer). GGML_CUDA_AIT_ASLICE = 512 (default) or 256: activation scale slice.
// AIT2P (code 1, k = 2 bytes, pair-table levels): the same kernels with the table in shared memory, one 32-bit read per
// weight pair; GGML_CUDA_AIT_PLDS = 1 (default): u32 entries, 16 lane copies (64 KB, one SHF + LOP3 per address, lanes
// l and l + 16 share a copy), 2: u16 entries, one copy per bank (64 KB, conflict-free, two more ALU ops per address).
// GGML_CUDA_AIT_OCC = 0 (default), 1 or 2: AIT4 low-register experiment with a two-group or one-group prefetch ring.
// Modes 3/4 cap registers; GGML_CUDA_AIT_OCC_GRID sets their blocks per SM (1..8, default 4).
// GGML_CUDA_AIT3_PACK: 1 packs each AIT3 row tile with a tight register cap; 2 keeps the base register budget.
// GGML_CUDA_AIT3_RING2=1 keeps two AIT3 weight groups live with the base register budget.
// GGML_CUDA_AIT3_RING1=1 keeps one AIT3 weight group live; it takes precedence over RING2 and PACK.
// GGML_CUDA_AIT4_NEIGHBOR=1 loads one weight vector per lane and shuffles its neighbor instead of loading it twice.
// GGML_CUDA_AIT4_NEIGHBOR_PACK=1 packs one MMA tile at a time in the neighbor path.
// GGML_CUDA_AIT4_NEIGHBOR_TAIL=1 refills the neighbor ring after its IMMA work.
// GGML_CUDA_AIT4_NEIGHBOR_EARLY_X=1 reads activations before the neighbor group's decode.
// GGML_CUDA_AIT4_NEIGHBOR_BOUNDS=1 gives the neighbor kernel a 384-thread compile bound.
// GGML_CUDA_AIT4_NEIGHBOR_RING1=1 keeps one weight group live in the neighbor path.
// GGML_CUDA_AIT4_NEIGHBOR_UNROLL2=1 unrolls two four-group steps in the neighbor path.
// GGML_CUDA_AIT4_NEIGHBOR_OCC=1 launches two register-capped blocks per SM without tile packing.
// GGML_CUDA_AIT4_NEIGHBOR_SCALES=1 reads scales early; =2 shares row scales between adjacent lanes.
// GGML_CUDA_AIT4_RING2=1 keeps two AIT4 weight groups live with the base register budget (OCC=0, NEIGHBOR=0).
// GGML_CUDA_AIT4_RING1=1 keeps one AIT4 weight group live and takes precedence over RING2.
// GGML_CUDA_AIT4_TAIL=1 refills the four-group weight ring after each group's IMMA work.
// GGML_CUDA_AIT4_PACK=1 packs each AIT4 MMA tile at the base register budget and four-group ring.
// GGML_CUDA_AIT4_UNROLL2=1 unrolls two four-group steps instead of all four steps.
// GGML_CUDA_AIT4_EARLY_X=1 loads each activation vector before decoding its weight group.
// GGML_CUDA_AIT4_BOUNDS=1 sets the plain decode thread bound to 384 for a larger register budget.
#include "ait.cuh"
#include "allreduce-l2pf.cuh"
#include "ctx-slots.cuh"
#include "spin-guard.cuh"
#include "wstable.cuh"
#include "path-log.cuh"
#include <atomic>
#include <cstdio>
#include "ait-v8.cuh"
#include <set>
#include <tuple>
#include "ait-mm.cuh"
#include "ait-pf-do.cuh"
#include "ait-fuse.cuh"
#include "ai4.cuh"
#include "convert.cuh"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "split-waves.cuh"

static int ait_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : def;
}

// W[mm][K] f32 (rotated basis, no col scale: that rides on the activations): level * row scale / 64.
// src = first byte of a 32-row-aligned slab. grid (K/512, mm/32), 256 threads.
static __global__ void __launch_bounds__(256) k_ait_reconstruct(const uint8_t * __restrict__ src, float * __restrict__ W,
        const int64_t K, const int k, const int code) {
    const int64_t S = K / 512, ks = blockIdx.x, rt = blockIdx.y;
    const uint8_t * chunk = src + (rt * S + ks) * ait_dev_chunk_bytes(k);
    __shared__ float rsc[32];
    if (threadIdx.x < 32) {
        rsc[threadIdx.x] = ait_dev_row_scale(src, K, k, rt * 32 + threadIdx.x, ks * 512);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 32 * 512; e += 256) {
        const int rr = e >> 9, kk = e & 511;
        const int lev = ait_dev_weight_level(chunk, k, rr, kk, code);
        W[(rt * 32 + rr) * K + ks * 512 + kk] = (float) lev * rsc[rr] * (1.0f / 64.0f);
    }
}

// cs[K] from the side slots (rows 0..1023 of the tensor hold every column once)
static __global__ void k_ait_cols(const uint8_t * __restrict__ src, float * __restrict__ cs, const int64_t K, const int k) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c < K) {
        cs[c] = ait_dev_col_scale(src, K, k, c);
    }
}

// X [N][K] -> Y: rotated per 256 block, times cs[k], then (emul) int8 round trip with amax/127 per (token, SL slice).
// grid (K/256, N), 32 threads; lane holds 8 consecutive elements of the 256 block.
template <int SL>
static __global__ void __launch_bounds__(32) k_ait_act(const float * __restrict__ X, const float * __restrict__ cs,
        float * __restrict__ Y, const int64_t K, const int emul) {
    const int l = threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.x * 256 + l * 8;
    const int64_t off = (int64_t) blockIdx.y * K + kb;
    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = ai4_dev_sign_neg(l * 8 + q) ? -X[off + q] : X[off + q];
    }
    ai4_dev_fwht256(v);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (1.0f / 16.0f) * cs[kb + q];
    }
    if (!emul) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            Y[off + q] = v[q];
        }
        return;
    }
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    if (SL == 512) {
        // the partner 256 block of the same 512 slice (K % 1024 == 0 keeps slices aligned): recompute its amax here
        const int64_t pb = (int64_t) (blockIdx.x ^ 1) * 256 + l * 8;
        const int64_t poff = (int64_t) blockIdx.y * K + pb;
        float w[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            w[q] = ai4_dev_sign_neg(l * 8 + q) ? -X[poff + q] : X[poff + q];
        }
        ai4_dev_fwht256(w);
        float am2 = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            am2 = fmaxf(am2, fabsf(w[q] * (1.0f / 16.0f) * cs[pb + q]));
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, m));
        }
        amax = fmaxf(amax, am2);
    }
    const float d  = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        Y[off + q] = d * (float) __float2int_rn(v[q] * id);
    }
}

// ---------------------------------------------------------------- fast path (N <= 8 tokens): tile-chain IMMA decode
// The AIT trellis bytes are the tile layout of the AIV2 Gate-2 kernel (kern/tmmv.cu, 1MAD, B = 8, TR = 32, BQ = 8k bits per
// lane per tile), with 64 side bytes after each 2048k-byte chunk. Activations: rotated, x col scale, int8 per (token, 512 K)
// in the m16n8k32 B-fragment slot order ([K/32][NT][32], byte 8q + 4hs + e), scale SA = amax / 127 / 64 (the format's 1/64).
namespace aitk {
static __device__ __forceinline__ uint4 ldw16(const char * p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint32_t comp(const uint4 & v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// 1MAD level as an s8 in byte 1 of the dp4a result: 64 (bytesum + 2) - 32768
template <int KB> static __device__ __forceinline__ uint32_t lv1(uint32_t st) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(st * AIT_MUL_FOR_K(KB), 0x40404040u, 128u - 32768u);
#else
    const uint32_t v = st * AIT_MUL_FOR_K(KB);
    return (128u - 32768u) + (((v & 0xffu) + ((v >> 8) & 0xffu) + ((v >> 16) & 0xffu) + ((v >> 24) & 0xffu)) << 6);
#endif
}
static __device__ __forceinline__ uint32_t pack4(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}
static __device__ __forceinline__ void mma_s8(int * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 8 states of one lane in one tile: weight j's state = 16 bits at j k of the lane's window (BASE: second window for j >= 4
// when the 8 states do not fit one 32-bit window)
template <int KB, int J> static __device__ __forceinline__ uint32_t st1(uint32_t A, uint32_t F1) {
    constexpr bool ONE = 7 * KB + 16 <= 32;
    constexpr int base = (ONE || J < 4) ? 0 : 4 * KB, d = J * KB - base;
    const uint32_t f = base == 0 ? A : F1;
    // A state whose offset is 8 or more above another state of the same window (d - 8 is 0 or a multiple of KB) is taken
    // with one byte permute of that state's shifted word: (f >> d) & 0xFFFF == bytes 1..2 of f >> (d - 8). The shift is
    // shared (KB = 4: offsets 8, 12 reuse f and f >> 4; KB = 2: 8..14 reuse f .. f >> 6), so a window of 4 states costs
    // 1 SHF + 2 LOP3 + 2 PRMT instead of 3 SHF + 4 LOP3. Same value bit for bit. KB = 3 has no such pair and is unchanged.
    constexpr bool PERM = d >= 8 && (d - 8) % KB == 0;
    if constexpr (d == 0) { return lv1<KB>(f & 0xFFFFu); }
    else if constexpr (PERM && d == 8) { return lv1<KB>(__byte_perm(f, 0u, 0x4421)); }
    else if constexpr (PERM) { return lv1<KB>(__byte_perm(f >> (d - 8), 0u, 0x4421)); }
    else { return lv1<KB>((f >> d) & 0xFFFFu); }
}
// AIT2P pair entry (int8 levels in bytes 0, 1) of window w from the shared table. tsm = table base, lo = lane offset
// (PC 1: 4 (lane % NC), PC 2: 4 lane). PC 1: u32 entries, NC copies, byte (e NC + c) 4. PC 2: u16 entries, one copy per
// bank: byte 128 (e / 2) + 4 lane + 2 (e % 2).
template <int PC, int NC> static __device__ __forceinline__ uint32_t pent(const char * tsm, const uint32_t lo, const uint32_t w) {
    const uint32_t h = w * w + w;
    if constexpr (PC == 1) {
        constexpr int LC = NC == 16 ? 4 : NC == 8 ? 3 : NC == 4 ? 2 : NC == 2 ? 1 : 0;
        static_assert((1 << LC) == NC, "NC");
        const uint32_t a = ((h >> (8 - LC)) & (1023u << (LC + 2))) | lo;
        return *reinterpret_cast<const uint32_t *>(tsm + a);
    } else {
        const uint32_t a = ((h >> 4) & 0xFF80u) | ((h >> 9) & 2u) | lo;
        return *reinterpret_cast<const uint16_t *>(tsm + a);
    }
}
// fill the shared table (all threads of the block, then a barrier); bytes PC 1: 4096 NC, PC 2: 65536
template <int PC, int NC> static __device__ __forceinline__ void pfill(uint32_t * t32) {
    if constexpr (PC == 1) {
        for (int i = threadIdx.x; i < 1024 * NC; i += blockDim.x) {
            const int e = i / NC;
            t32[i] = (uint32_t) (uint8_t) ait2p_dev_tab[2 * e] | (uint32_t) (uint8_t) ait2p_dev_tab[2 * e + 1] << 8;
        }
    } else {
        for (int i = threadIdx.x; i < 16384; i += blockDim.x) {
            const int e = 2 * (i >> 5);
            t32[i] = (uint32_t) (uint8_t) ait2p_dev_tab[2 * e] | (uint32_t) (uint8_t) ait2p_dev_tab[2 * e + 1] << 8 |
                     (uint32_t) (uint8_t) ait2p_dev_tab[2 * e + 2] << 16 | (uint32_t) (uint8_t) ait2p_dev_tab[2 * e + 3] << 24;
        }
    }
    __syncthreads();
}
template <int PC, int NC> static constexpr int ptab_bytes() { return PC == 0 ? 0 : PC == 1 ? 4096 * NC : 65536; }
template <int PC, int NC> static __device__ __forceinline__ uint32_t plo(const int lane) {
    return PC == 1 ? 4u * (uint32_t) (lane & (NC - 1)) : 4u * (uint32_t) lane;
}
// one tile's 4 pair entries of a lane (window A from the lane's first bit) -> P[0..3]
template <int PC, int NC> static __device__ __forceinline__ void ptile(uint32_t (&P)[4], const uint32_t A, const char * tsm, const uint32_t lo) {
    P[0] = pent<PC, NC>(tsm, lo, A);       P[1] = pent<PC, NC>(tsm, lo, A >> 4);
    P[2] = pent<PC, NC>(tsm, lo, A >> 8);  P[3] = pent<PC, NC>(tsm, lo, A >> 12);
}
} // namespace aitk

template <int NT>
static __global__ void __launch_bounds__(64) k_ait_actq(const float * __restrict__ X, const uint8_t * __restrict__ W,
        int8_t * __restrict__ XQ, float * __restrict__ SA, float * __restrict__ Y, const int M, const int K, const int k) {
    const int S = K / 512, n = blockIdx.x / S, ks = blockIdx.x - n * S;
    const int h = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int k0 = ks * 512 + h * 256 + l * 8;
    const float * x = X + (int64_t) n * K + k0;
    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = ai4_dev_sign_neg(l * 8 + q) ? -x[q] : x[q];
    }
    ai4_dev_fwht256(v);
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (1.0f / 16.0f) * ait_dev_col_scale(W, K, k, k0 + q);
        a = fmaxf(a, fabsf(v[q]));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    }
    __shared__ float wm[2];
    if (l == 0) {
        wm[h] = a;
    }
    __syncthreads();
    a = fmaxf(wm[0], wm[1]);
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    if (threadIdx.x == 0) {
        SA[n * S + ks] = a / 127.0f * (1.0f / 64.0f);
    }
    // lane's 8 columns = one 8-col tile tb = l % 4 of 32-K block k0 / 32: column c = 2q + ce -> byte 8q + 4 (tb / 2) + 2 (tb % 2) + ce
    const int tb = l & 3;
    int8_t * dst = XQ + ((int64_t) (k0 / 32) * NT + n) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t lo = (uint8_t) (int8_t) __float2int_rn(v[2 * q] * id), hi = (uint8_t) (int8_t) __float2int_rn(v[2 * q + 1] * id);
        *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo | (hi << 8));
    }
    for (int i = blockIdx.x * 64 + threadIdx.x; Y && i < NT * M; i += gridDim.x * 64) {
        Y[i] = 0.0f;
    }
}

template <int KB, int U>
static __device__ __forceinline__ void ait_group_mma(int * c, const uint32_t (&a)[4], const uint32_t (&f)[4], const uint2 b) {
    using namespace aitk;
    uint32_t p[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = 2 * h;
        p[i] = pack4(st1<KB, 4 * U>(a[i], f[i]), st1<KB, 4 * U + 1>(a[i], f[i]),
                     st1<KB, 4 * U>(a[i + 1], f[i + 1]), st1<KB, 4 * U + 1>(a[i + 1], f[i + 1]));
        p[i + 1] = pack4(st1<KB, 4 * U + 2>(a[i], f[i]), st1<KB, 4 * U + 3>(a[i], f[i]),
                         st1<KB, 4 * U + 2>(a[i + 1], f[i + 1]), st1<KB, 4 * U + 3>(a[i + 1], f[i + 1]));
    }
    mma_s8(c, p[0], p[1], p[2], p[3], b.x, b.y);
}

// One group decodes four tiles and refills its ring slot before IMMA, or after IMMA with TAIL.
template <int KB, int NT, int Gi, int PC = 0, bool CO = false, int DEPTH = 4, bool LOW = false, bool SHARED_X = false, bool NEIGHBOR = false, bool TAIL = false, bool EARLY_X = false>
static __device__ __forceinline__ void ait_group(uint4 (&buf)[DEPTH][2], const int G, const bool pf, const char * gp, const int (&off)[2],
        const int r, const char * xs, const bool live, int (&c)[2][4], const char * tsm = nullptr, const uint32_t lo = 0) {
    static_assert(!TAIL || (KB == 4 && PC == 0 && !CO && !LOW && !SHARED_X), "tail refill requires plain AIT4");
    static_assert(!EARLY_X || (KB == 4 && PC == 0 && !CO && !LOW && !SHARED_X && !TAIL), "early activation requires plain AIT4");
    using namespace aitk;
    constexpr int GB = 128 * KB;
    constexpr bool ONE = 7 * KB + 16 <= 32;
    const uint4 cur0 = buf[Gi][0];
    uint4 cur1;
    if constexpr (NEIGHBOR) {
        static_assert(KB == 4 && PC == 0, "neighbor vectors require one 16-byte vector per lane");
        const int src = (threadIdx.x + 1) & 31;
        cur1 = make_uint4(__shfl_sync(0xffffffffu, cur0.x, src), __shfl_sync(0xffffffffu, cur0.y, src),
                         __shfl_sync(0xffffffffu, cur0.z, src), __shfl_sync(0xffffffffu, cur0.w, src));
    } else {
        cur1 = buf[Gi][1];
    }
    if (pf && !TAIL) {
        // groups past this chunk continue in the next one, after its 64 side bytes
        const char * p = gp + (G + DEPTH) * GB + (G + DEPTH >= 16 ? 64 : 0);
        buf[Gi][0] = ldw16(p + off[0]);
        if constexpr (!NEIGHBOR) { buf[Gi][1] = ldw16(p + off[1]); }
    }
    if constexpr (PC != 0) {
        static_assert(KB == 2, "AIT2P is k = 2");
        uint32_t P[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ptile<PC, 16>(P[i], __funnelshift_r(comp(cur0, i), comp(cur1, i), r), tsm, lo);
        }
        uint2 b = make_uint2(0, 0);
        if (NT == 8 || live) {
            b = CO ? __ldcg((const uint2 *) (xs + G * NT * 32)) : __ldg((const uint2 *) (xs + G * NT * 32));
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t a0 = __byte_perm(P[0][2 * u], P[1][2 * u], 0x5410), a1 = __byte_perm(P[0][2 * u + 1], P[1][2 * u + 1], 0x5410);
            const uint32_t a2 = __byte_perm(P[2][2 * u], P[3][2 * u], 0x5410), a3 = __byte_perm(P[2][2 * u + 1], P[3][2 * u + 1], 0x5410);
            mma_s8(c[u], a0, a1, a2, a3, b.x, b.y);
        }
        return;
    }
    if constexpr (LOW) {
        static_assert((KB == 3 || KB == 4) && PC == 0, "low-register path requires AIT3 or AIT4");
        uint32_t a[4], f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t hi = comp(cur1, i);
            a[i] = __funnelshift_r(comp(cur0, i), hi, r);
            f[i] = __funnelshift_r(a[i], hi >> r, 4 * KB);
        }
        uint2 b = make_uint2(0, 0);
        if (NT == 8 || live) {
            if constexpr (SHARED_X) {
                b = *reinterpret_cast<const uint2 *>(xs + G * NT * 32);
            } else {
                b = __ldg((const uint2 *) (xs + G * NT * 32));
            }
        }
        ait_group_mma<KB, 0>(c[0], a, f, b);
        ait_group_mma<KB, 1>(c[1], a, f, b);
        return;
    }
    uint2 b = make_uint2(0, 0);
    if constexpr (EARLY_X) {
        if (NT == 8 || live) {
            b = __ldg((const uint2 *) (xs + G * NT * 32));
        }
    }
    uint32_t Lv[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t R0 = comp(cur0, i), R1 = comp(cur1, i);
        const uint32_t A = __funnelshift_r(R0, R1, r);
        uint32_t F1 = A;
        if constexpr (!ONE) {
            F1 = __funnelshift_r(A, R1 >> r, 4 * KB);
        }
        Lv[i][0] = st1<KB, 0>(A, F1); Lv[i][1] = st1<KB, 1>(A, F1); Lv[i][2] = st1<KB, 2>(A, F1); Lv[i][3] = st1<KB, 3>(A, F1);
        Lv[i][4] = st1<KB, 4>(A, F1); Lv[i][5] = st1<KB, 5>(A, F1); Lv[i][6] = st1<KB, 6>(A, F1); Lv[i][7] = st1<KB, 7>(A, F1);
    }
    if constexpr (!EARLY_X) {
        if (NT == 8 || live) {
            b = CO ? __ldcg((const uint2 *) (xs + G * NT * 32)) : __ldg((const uint2 *) (xs + G * NT * 32));
        }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint32_t a[4];
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8) {
                const int j = (2 * u + h8) * 2;
                a[2 * hs + h8] = pack4(Lv[2 * hs][j], Lv[2 * hs][j + 1], Lv[2 * hs + 1][j], Lv[2 * hs + 1][j + 1]);
            }
        }
        mma_s8(c[u], a[0], a[1], a[2], a[3], b.x, b.y);
    }
    if constexpr (TAIL) {
        if (pf) {
            const char * p = gp + (G + DEPTH) * GB + (G + DEPTH >= 16 ? 64 : 0);
            buf[Gi][0] = ldw16(p + off[0]);
            if constexpr (!NEIGHBOR) { buf[Gi][1] = ldw16(p + off[1]); }
        }
    }
}

// grid barrier of the fused kernel (V & 2): arrival counter + generation word, reused across calls without a reset kernel
// (the last arriver zeroes the counter before it bumps the generation; the next call starts after this one ends)
static __device__ unsigned int ait_bar_cnt = 0;
static __device__ unsigned int ait_bar_gen = 0;
static __device__ __forceinline__ unsigned int ait_ld_acq(const unsigned int * p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void ait_st_rel(unsigned int * p, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// Only nonempty warp ranges write scratch. Reduce them in warp order without reading unused slots.
static __device__ __forceinline__ bool ait_slot_live(int w, int tile, int S, int items, int warps) {
    const int lo = (int) ((int64_t) w * items / warps), hi = (int) ((int64_t) (w + 1) * items / warps);
    return lo < hi && lo < (tile + 1) * S && hi > tile * S;
}

// Slot window [first, last) of a tile and how many of its warps own a nonempty range.
static __device__ __forceinline__ void ait_tile_slots(int tile, int S, int items, int warps, int & first, int & last, int & live) {
    first = (int) ((int64_t) tile * S * warps / items);
    last = (int) (((int64_t) (tile + 1) * S * warps + items - 1) / items);
    live = 0;
    for (int w = first; w < last; ++w) {
        live += ait_slot_live(w, tile, S, items, warps);
    }
}

static __device__ __forceinline__ void ait_tile_sum(const float * partial, float * Y, int tile, int token, int lane, int slot_stride,
        int M, int S, int items, int warps, int first, int last) {
    const int row = tile * 32 + lane;
    float sum = 0.0f;
    for (int w = first; w < last; ++w) {
        if (ait_slot_live(w, tile, S, items, warps)) {
            sum += __ldcg(partial + (int64_t) (w - first) * slot_stride + token * M + row);
        }
    }
    Y[token * M + row] = sum;
}

// FULL: the 16 groups of a chunk fully unrolled (largest code); else a rolled loop of 4 x (4 unrolled groups) (about 1/4 the
// code: the Gate-2 trace showed the unrolled 1MAD loop losing 8-11 us when another kernel ran before it)
// V (experiment, GGML_CUDA_AIT_V): bit 0 = load the item's row scales and SA at item start (they were a cold DRAM read at the
// item's end, not prefetched); bit 1 = fused activation prep: the kernel itself does k_ait_actq's work (one warp per (token,
// 512-K slice)) and zeroes Y, behind a grid barrier (cooperative launch, 1 CTA per SM); the weight ring and l2pf lines
// (prefetch.global.L2, 128 B per lane each) are issued before the barrier; activations are then read with ld.global.cg.
template <int KB, int NT, bool FULL, int PC = 0, int V = 0, int DEPTH = 4, bool LOW = false, bool CAP = false, bool PACK = LOW, bool NEIGHBOR = false, bool TAIL = false, bool UNROLL2 = false, bool EARLY_X = false, bool BOUNDS = false>
static __global__ void __launch_bounds__(CAP ? 256 : LOW || BOUNDS ? 384 : 512, CAP ? 4 : LOW ? 2 : 1) k_ait_mmv(const char * __restrict__ W, const int8_t * X,
        const float * SA, float * __restrict__ Y, const int M, const int K, const float * __restrict__ XF = nullptr,
        const int l2pf = 0, float * __restrict__ partial = nullptr, unsigned int * tcnt = nullptr, const int det = 0) {
    static_assert(!NEIGHBOR || (KB == 4 && FULL && PC == 0 && (V == 0 || V == 1 || V == 5)), "neighbor path requires plain full AIT4");
    static_assert(!TAIL || (KB == 4 && FULL && PC == 0 && V == 0 && !PACK), "tail refill requires plain full AIT4");
    static_assert(!UNROLL2 || (KB == 4 && FULL && PC == 0 && V == 0 && DEPTH == 4 && !LOW && !CAP && !PACK && !TAIL), "two-step unroll requires plain full AIT4");
    static_assert(!EARLY_X || (KB == 4 && FULL && PC == 0 && V == 0 && DEPTH == 4 && !LOW && !CAP && !PACK && !TAIL && !UNROLL2), "early activation requires plain full AIT4");
    static_assert(!BOUNDS || (KB == 4 && FULL && PC == 0 && V == 0 && DEPTH == 4 && !LOW && !CAP && !PACK && !TAIL && !UNROLL2 && !EARLY_X), "thread bound requires plain full AIT4");
    constexpr bool CO = (V & 2) != 0;
    using namespace aitk;
    constexpr int BQ = 8 * KB, GB = 16 * BQ, CS = ggml_cuda_ait_mmv_chunk_stride(KB), MU = 2;
    const int S = K / 512, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    extern __shared__ uint32_t ait_mv_tab[];
    if constexpr (PC != 0) {
        pfill<PC, 16>(ait_mv_tab);
    }
    const char * tsm = (const char *) ait_mv_tab;
    const uint32_t lo = plo<PC, 16>(lane);
    const int items = (M / 32) * S, W_ = gridDim.x * nw, w = blockIdx.x * nw + (threadIdx.x >> 5);
    int i0 = 0, i1 = 0;
    ggml_cuda_ait_mmv_warp_range(w, items, W_, i0, i1);
    if (!CO && i0 >= i1) {
        return;
    }
    // det != 0 (GGML_CUDA_AIT_CTA, host-checked by ait_cta_ok: every warp has work, spans at most two tiles, every tile spans at most two CTAs):
    // warps park their tile sums in shared memory (dynamic, PC == 0 only) and the CTA adds them in warp order, so a Y element gets at most two
    // float atomics, 0 + a + b, whose order cannot change the bits. dfs = [warp][flush slot][token][33], then two ints per warp.
    float * dfs = (float *) ait_mv_tab;
    int * dti = (int *) (dfs + nw * 2 * NT * 33);
    if (det != 0 && lane == 0) {
        dti[2 * (threadIdx.x >> 5)] = i0 / S;
        dti[2 * (threadIdx.x >> 5) + 1] = (i1 - 1) / S - i0 / S + 1;
    }
    const int wq = (lane * BQ) >> 5, r = (lane * BQ) & 31;
    const int off[2] = { 16 * (wq % BQ), 16 * ((wq + 1) % BQ) };
    const char * gp = W + (int64_t) i0 * CS;
    uint4 buf[DEPTH][2];
    if (i0 < i1) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            buf[d][0] = ldw16(gp + d * GB + off[0]);
            if constexpr (!NEIGHBOR) { buf[d][1] = ldw16(gp + d * GB + off[1]); }
        }
    }
    if constexpr (CO) {
        __shared__ unsigned int gen_s;
        if (threadIdx.x == 0) {
            gen_s = ait_ld_acq(&ait_bar_gen);   // before this CTA arrives, so it is the generation this barrier releases
        }
        // L2 prefetch of the weight bytes after the ring (the DRAM would idle during the barrier otherwise)
        const int64_t lim = (int64_t) (i1 - i0) * CS;
        for (int j = 0; j < l2pf; ++j) {
            const int64_t o = DEPTH * GB + 128 * (lane + 32 * j);
            if (o < lim) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(gp + o));
            }
        }
        // k_ait_actq's work: unit = (token n, slice ks), one warp, 512 columns = 2 x 256 (FWHT256 each), lane cols 8 per half
        int8_t * XQ = (int8_t *) X;
        float * SAW = (float *) SA;
        const int units = NT * S, wl = threadIdx.x >> 5;
        for (int un = blockIdx.x + wl * gridDim.x; un < units; un += gridDim.x * nw) {
            const int n = un / S, kq = un - n * S;
            float v[2][8];
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = kq * 512 + h * 256 + lane * 8;
                const float4 x0 = __ldg((const float4 *) (XF + (int64_t) n * K + k0));
                const float4 x1 = __ldg((const float4 *) (XF + (int64_t) n * K + k0 + 4));
                const float xx[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    v[h][q] = ai4_dev_sign_neg(lane * 8 + q) ? -xx[q] : xx[q];
                }
                ai4_dev_fwht256(v[h]);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    v[h][q] *= (1.0f / 16.0f) * ait_dev_col_scale((const uint8_t *) W, K, KB, k0 + q);
                    a = fmaxf(a, fabsf(v[h][q]));
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
            }
            const float id = a > 0.0f ? 127.0f / a : 0.0f;
            if (lane == 0) {
                SAW[n * S + kq] = a / 127.0f * (1.0f / 64.0f);
            }
            const int tb = lane & 3;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = kq * 512 + h * 256 + lane * 8;
                int8_t * dst = XQ + ((int64_t) (k0 / 32) * NT + n) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t lo8 = (uint8_t) (int8_t) __float2int_rn(v[h][2 * q] * id);
                    const uint32_t hi8 = (uint8_t) (int8_t) __float2int_rn(v[h][2 * q + 1] * id);
                    *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo8 | (hi8 << 8));
                }
            }
        }
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; !partial && i < NT * M; i += gridDim.x * blockDim.x) {
            Y[i] = 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned int gen = gen_s;
            if (atomicAdd(&ait_bar_cnt, 1u) == gridDim.x - 1) {
                atomicExch(&ait_bar_cnt, 0u);
                __threadfence();
                ait_st_rel(&ait_bar_gen, gen + 1);
            } else {
                const uint32_t t0 = ggml_cuda_spin_start();
                while (ait_ld_acq(&ait_bar_gen) == gen) {
                    ggml_cuda_spin_check(t0);
                }
            }
            __threadfence();
        }
        __syncthreads();
        if (i0 >= i1) {
            return;
        }
    }
    const int g = lane >> 2, q = lane & 3, n0 = q * 2;
    const bool live = g < NT;
    const char * xb = (const char *) X + g * 32 + q * 8;
    int t = i0 / S, ks = i0 - t * S;
    const char * xs = xb + ks * (16 * NT * 32);
    float cf[MU][4];
    uint32_t rp[MU];
    float rs[MU][2];
#pragma unroll
    for (int u = 0; u < MU; ++u) {
        cf[u][0] = cf[u][1] = cf[u][2] = cf[u][3] = 0.0f;
    }
#pragma unroll 1
    for (int it = i0; it < i1; ++it) {
        const bool more = it + 1 < i1;
        int c[MU][4];
#pragma unroll
        for (int u = 0; u < MU; ++u) {
            c[u][0] = c[u][1] = c[u][2] = c[u][3] = 0;
        }
        float s0 = 0.0f, s1 = 0.0f;
        float sr[MU][4];
        if constexpr ((V & 1) != 0) {
            // row scales of rows 32t + 16u + g (+8) for K block ks / 2: chunk (t, 2 (ks / 2) + u), slots g and g + 8
            if (n0 < NT)     { s0 = CO ? __ldcg(SA + n0 * S + ks) : __ldg(SA + n0 * S + ks); }
            if (n0 + 1 < NT) { s1 = CO ? __ldcg(SA + (n0 + 1) * S + ks) : __ldg(SA + (n0 + 1) * S + ks); }
            // Adjacent K slices use the same row scales; a warp may start on the odd slice.
            if (!NEIGHBOR || V != 5 || it == i0 || (ks & 1) == 0) {
                if constexpr (NEIGHBOR && V == 5) {
                    const unsigned short * sb = (const unsigned short *) (gp - (ks & 1) * CS + 2048 * KB);
                    const int row = g + ((q & 1) << 3);
                    // Pack both row tiles so one shuffle supplies their peer scales.
                    const uint32_t rows = (uint32_t) __ldg(sb + row) | ((uint32_t) __ldg(sb + CS / 2 + row) << 16);
                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, rows, 1);
                    rp[0] = __byte_perm(rows, peer, (q & 1) ? 0x1054 : 0x5410);
                    rp[1] = __byte_perm(rows, peer, (q & 1) ? 0x3276 : 0x7632);
#pragma unroll
                    for (int u = 0; u < MU; ++u) {
                        rs[u][0] = __half2float(__ushort_as_half((unsigned short) (rp[u] & 0xFFFFu)));
                        rs[u][1] = __half2float(__ushort_as_half((unsigned short) (rp[u] >> 16)));
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < MU; ++u) {
                        const unsigned short * sb = (const unsigned short *) (W + ((int64_t) t * S + (ks & ~1) + u) * CS + 2048 * KB);
                        rp[u] = (uint32_t) __ldg(sb + g) | ((uint32_t) __ldg(sb + g + 8) << 16);
                    }
                }
            }
        }
        if constexpr (NEIGHBOR && V == 5) {
#pragma unroll
            for (int u = 0; u < MU; ++u) {
                sr[u][0] = s0 * rs[u][0]; sr[u][1] = s1 * rs[u][0];
                sr[u][2] = s0 * rs[u][1]; sr[u][3] = s1 * rs[u][1];
            }
        }
        if constexpr (UNROLL2) {
#pragma unroll 2
            for (int G4 = 0; G4 < 16; G4 += 4) {
                ait_group<KB, NT, 0, PC, CO, DEPTH, PACK, false, NEIGHBOR>(buf, G4 + 0, G4 + 4 < 16 || more, gp, off, r, xs, live, c);
                ait_group<KB, NT, 1, PC, CO, DEPTH, PACK, false, NEIGHBOR>(buf, G4 + 1, G4 + 5 < 16 || more, gp, off, r, xs, live, c);
                ait_group<KB, NT, 2, PC, CO, DEPTH, PACK, false, NEIGHBOR>(buf, G4 + 2, G4 + 6 < 16 || more, gp, off, r, xs, live, c);
                ait_group<KB, NT, 3, PC, CO, DEPTH, PACK, false, NEIGHBOR>(buf, G4 + 3, G4 + 7 < 16 || more, gp, off, r, xs, live, c);
            }
        } else if constexpr (FULL) {
#pragma unroll
            for (int G4 = 0; G4 < 16; G4 += 4) {
                ait_group<KB, NT, 0 % DEPTH, PC, CO, DEPTH, PACK, false, NEIGHBOR, TAIL, EARLY_X>(buf, G4 + 0, G4 + DEPTH < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 1 % DEPTH, PC, CO, DEPTH, PACK, false, NEIGHBOR, TAIL, EARLY_X>(buf, G4 + 1, G4 + DEPTH + 1 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 2 % DEPTH, PC, CO, DEPTH, PACK, false, NEIGHBOR, TAIL, EARLY_X>(buf, G4 + 2, G4 + DEPTH + 2 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 3 % DEPTH, PC, CO, DEPTH, PACK, false, NEIGHBOR, TAIL, EARLY_X>(buf, G4 + 3, G4 + DEPTH + 3 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
            }
        } else {
#pragma unroll 1
            for (int G4 = 0; G4 < 16; G4 += 4) {
                ait_group<KB, NT, 0, PC>(buf, G4 + 0, G4 + 4 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 1, PC>(buf, G4 + 1, G4 + 5 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 2, PC>(buf, G4 + 2, G4 + 6 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
                ait_group<KB, NT, 3, PC>(buf, G4 + 3, G4 + 7 < 16 || more, gp, off, r, xs, live, c, tsm, lo);
            }
        }
        gp += CS;
        if constexpr ((V & 1) == 0) {
            // row scales of rows 32t + 16u + g (+8) for K block ks / 2: chunk (t, 2 (ks / 2) + u), slots g and g + 8
            s0 = n0 < NT ? __ldg(SA + n0 * S + ks) : 0.0f;
            s1 = n0 + 1 < NT ? __ldg(SA + (n0 + 1) * S + ks) : 0.0f;
#pragma unroll
            for (int u = 0; u < MU; ++u) {
                const unsigned short * sb = (const unsigned short *) (W + ((int64_t) t * S + (ks & ~1) + u) * CS + 2048 * KB);
                rp[u] = (uint32_t) __ldg(sb + g) | ((uint32_t) __ldg(sb + g + 8) << 16);
            }
        }
#pragma unroll
        for (int u = 0; u < MU; ++u) {
            if constexpr (NEIGHBOR && V == 5) {
                cf[u][0] += sr[u][0] * (float) c[u][0]; cf[u][1] += sr[u][1] * (float) c[u][1];
                cf[u][2] += sr[u][2] * (float) c[u][2]; cf[u][3] += sr[u][3] * (float) c[u][3];
            } else {
                const float r0 = __half2float(__ushort_as_half((unsigned short) (rp[u] & 0xFFFFu)));
                const float r1 = __half2float(__ushort_as_half((unsigned short) (rp[u] >> 16)));
                cf[u][0] += s0 * r0 * (float) c[u][0]; cf[u][1] += s1 * r0 * (float) c[u][1];
                cf[u][2] += s0 * r1 * (float) c[u][2]; cf[u][3] += s1 * r1 * (float) c[u][3];
            }
        }
        xs += 16 * NT * 32;
        ++ks;
        if (it + 1 == i1 || ks == S) {
#pragma unroll
            for (int u = 0; u < MU; ++u) {
                const int m0 = t * 32 + 16 * u + g, m1 = m0 + 8;
                if (det != 0) {
                    float * fs = dfs + ((threadIdx.x >> 5) * 2 + (t - i0 / S)) * NT * 33;
                    const int rr = 16 * u + g;
                    if (n0 < NT)     { fs[n0 * 33 + rr] = cf[u][0];       fs[n0 * 33 + rr + 8] = cf[u][2]; }
                    if (n0 + 1 < NT) { fs[(n0 + 1) * 33 + rr] = cf[u][1]; fs[(n0 + 1) * 33 + rr + 8] = cf[u][3]; }
                } else if (partial) {
                    const int first = (int) ((int64_t) t * S * W_ / items);
                    float * out = partial + (int64_t) (w - first) * NT * M;
                    if (n0 < NT)     { out[n0 * M + m0] = cf[u][0];       out[n0 * M + m1] = cf[u][2]; }
                    if (n0 + 1 < NT) { out[(n0 + 1) * M + m0] = cf[u][1]; out[(n0 + 1) * M + m1] = cf[u][3]; }
                } else {
                    if (n0 < NT)     { atomicAdd(Y + n0 * M + m0, cf[u][0]);       atomicAdd(Y + n0 * M + m1, cf[u][2]); }
                    if (n0 + 1 < NT) { atomicAdd(Y + (n0 + 1) * M + m0, cf[u][1]); atomicAdd(Y + (n0 + 1) * M + m1, cf[u][3]); }
                }
                cf[u][0] = cf[u][1] = cf[u][2] = cf[u][3] = 0.0f;
            }
            if (tcnt) {
                // The last warp to finish tile t sums its slots in warp order (same order and bits as k_ait_mmv_sum).
                int first, last, n_slot;
                ait_tile_slots(t, S, items, W_, first, last, n_slot);
                __threadfence();
                __syncwarp();
                unsigned int prev = 0;
                if (lane == 0) {
                    prev = atomicAdd(tcnt + t, 1u);
                }
                if (__shfl_sync(0xffffffffu, prev, 0) + 1 == (unsigned int) n_slot) {
                    __threadfence();
                    for (int n = 0; n < NT; ++n) {
                        ait_tile_sum(partial, Y, t, n, lane, NT * M, M, S, items, W_, first, last);
                    }
                }
            }
            ks = 0;
            ++t;
            xs = xb;
        }
    }
    if (det != 0) {
        __syncthreads();
        const int w0 = blockIdx.x * nw;
        const int c0 = (int) ((int64_t) w0 * items / W_), c1 = (int) ((int64_t) (w0 + nw) * items / W_);
        const int ta = c0 / S, ntl = (c1 - 1) / S - ta + 1;
        if (det == 2) {
            // one warp per (tile, token): lane = output row; a ballot over the warps' tile ranges names the contributing warps, added in ascending order (same bits as det 1)
            const int ws = lane < nw ? dti[2 * lane] : 0, wc = lane < nw ? dti[2 * lane + 1] : 0;
            for (int pr = threadIdx.x >> 5; pr < ntl * NT; pr += nw) {
                const int tile = ta + pr / NT, n = pr % NT;
                unsigned int m = __ballot_sync(0xffffffffu, lane < nw && tile >= ws && tile < ws + wc);
                float sum = 0.0f;
                while (m != 0) {
                    const int wl = __ffs(m) - 1;
                    m &= m - 1;
                    sum += dfs[((wl * 2 + (tile - dti[2 * wl])) * NT + n) * 33 + lane];
                }
                atomicAdd(Y + (int64_t) n * M + tile * 32 + lane, sum);
            }
            return;
        }
        for (int e = threadIdx.x; e < ntl * NT * 32; e += blockDim.x) {
            const int tile = ta + e / (NT * 32), n = (e / 32) % NT, row = e & 31;
            float sum = 0.0f;
            for (int wl = 0; wl < nw; ++wl) {
                const int sl = tile - dti[2 * wl];
                if (sl >= 0 && sl < dti[2 * wl + 1]) {
                    sum += dfs[((wl * 2 + sl) * NT + n) * 33 + row];
                }
            }
            atomicAdd(Y + (int64_t) n * M + tile * 32 + row, sum);
        }
    }
}

// Only nonempty warp ranges write scratch. Reduce them in warp order without reading unused slots.
// CURSOR: the same slots and order, with the range bounds advanced incrementally instead of divided per slot.
template <int NT, bool CURSOR>
static __global__ void k_ait_mmv_sum(const float * __restrict__ partial, float * __restrict__ Y, int M, int S, int warps, int step, uint32_t tail) {
    const int tile = blockIdx.x, items = (M / 32) * S;
    if constexpr (CURSOR) {
        const int row = tile * 32 + (threadIdx.x & 31), token = threadIdx.x >> 5;
        const int begin = tile * S, end = begin + S;
        const int first = (int) ((int64_t) begin * warps / items);
        const int last = (int) (((int64_t) end * warps + items - 1) / items);
        float sum = 0.0f;
        const uint32_t warp_count = (uint32_t) warps;
        const int64_t start = (int64_t) first * items;
        int hi = (int) (start / warps);
        // carry + tail <= 2 * (warps - 1) < 2^32 for positive int warps.
        uint32_t carry = (uint32_t) (start - (int64_t) hi * warps);
        const bool nonempty_step = step != 0;
        const int64_t partial_stride = (int64_t) NT * M;
        int64_t partial_offset = (int64_t) token * M + row;
        for (int w = first; w < last; ++w) {
            carry += tail;
            const bool wrap = carry >= warp_count;
            hi += step + wrap;
            carry -= wrap ? warp_count : 0;
            // The range is nonempty iff step > 0 or the remainder wraps.
            if ((nonempty_step || wrap) && hi > begin) {
                sum += partial[partial_offset];
            }
            partial_offset += partial_stride;
        }
        Y[token * M + row] = sum;
    } else {
        int first, last, live;
        ait_tile_slots(tile, S, items, warps, first, last, live);
        ait_tile_sum(partial, Y, tile, threadIdx.x >> 5, threadIdx.x & 31, NT * M, M, S, items, warps, first, last);
    }
}

// Default-off N=1 experiment: a CTA owns all K slices of 32 output rows.
// Activation preparation is repeated per row tile but stays in shared memory;
// the block combines its warp partials, so no output-zero launch or atomics are needed.
template <int NW>
static __global__ void __launch_bounds__(32 * NW, NW == 16 ? 2 : 4) k_ait4_row_owned(
        const char * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y, const int K) {
    using namespace aitk;
    constexpr int CS = 8256, DEPTH = 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, S = K / 512;
    extern __shared__ uint32_t row_storage[];
    int8_t * xq = reinterpret_cast<int8_t *>(row_storage);
    float * sa = reinterpret_cast<float *>(xq + K);
    float * partial = sa + S;
    for (int ks = warp; ks < S; ks += NW) {
        float v[2][8], amax = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k0 = ks * 512 + h * 256 + lane * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                v[h][q] = ai4_dev_sign_neg(lane * 8 + q) ? -X[k0 + q] : X[k0 + q];
            }
            ai4_dev_fwht256(v[h]);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                v[h][q] *= (1.0f / 16.0f) * ait_dev_col_scale(reinterpret_cast<const uint8_t *>(W), K, 4, k0 + q);
                amax = fmaxf(amax, fabsf(v[h][q]));
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        }
        if (lane == 0) { sa[ks] = amax / 127.0f * (1.0f / 64.0f); }
        const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int tb = lane & 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k0 = ks * 512 + h * 256 + lane * 8;
            int8_t * dst = xq + (k0 / 32) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t lo = (uint8_t) (int8_t) __float2int_rn(v[h][2 * q] * inverse);
                const uint32_t hi = (uint8_t) (int8_t) __float2int_rn(v[h][2 * q + 1] * inverse);
                *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo | (hi << 8));
            }
        }
    }
    __syncthreads();
    const int first = warp * S / NW, last = (warp + 1) * S / NW;
    const int g = lane >> 2, q = lane & 3;
    const int off[2] = {16 * lane, 16 * ((lane + 1) & 31)};
    const int row_tile = blockIdx.x;
    const char * gp = W + ((int64_t) row_tile * S + first) * CS;
    uint4 buf[DEPTH][2];
    if (first < last) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            buf[d][0] = ldw16(gp + d * 512 + off[0]);
            buf[d][1] = ldw16(gp + d * 512 + off[1]);
        }
    }
    const char * xs = reinterpret_cast<const char *>(xq) + first * 512 + g * 32 + q * 8;
    float sum[2][2] = {};
#pragma unroll 1
    for (int ks = first; ks < last; ++ks) {
        int c[2][4] = {};
        const bool more = ks + 1 < last;
#pragma unroll
        for (int G4 = 0; G4 < 16; G4 += 4) {
            ait_group<4, 1, 0, 0, false, DEPTH, true, true>(buf, G4,     G4 + DEPTH < 16 || more,     gp, off, 0, xs, g == 0, c);
            ait_group<4, 1, 1, 0, false, DEPTH, true, true>(buf, G4 + 1, G4 + DEPTH + 1 < 16 || more, gp, off, 0, xs, g == 0, c);
            ait_group<4, 1, 0, 0, false, DEPTH, true, true>(buf, G4 + 2, G4 + DEPTH + 2 < 16 || more, gp, off, 0, xs, g == 0, c);
            ait_group<4, 1, 1, 0, false, DEPTH, true, true>(buf, G4 + 3, G4 + DEPTH + 3 < 16 || more, gp, off, 0, xs, g == 0, c);
        }
        if (q == 0) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned short * scales = reinterpret_cast<const unsigned short *>(
                    W + ((int64_t) row_tile * S + (ks & ~1) + u) * CS + 8192);
                const float r0 = __half2float(__ushort_as_half(__ldg(scales + g)));
                const float r1 = __half2float(__ushort_as_half(__ldg(scales + g + 8)));
                sum[u][0] += sa[ks] * r0 * (float) c[u][0];
                sum[u][1] += sa[ks] * r1 * (float) c[u][2];
            }
        }
        gp += CS;
        xs += 512;
    }
    if (q == 0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            partial[warp * 32 + u * 16 + g] = sum[u][0];
            partial[warp * 32 + u * 16 + g + 8] = sum[u][1];
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) { value += partial[w * 32 + threadIdx.x]; }
        Y[row_tile * 32 + threadIdx.x] = value;
    }
}

template <int NT, bool FULL, int PC>
static void ait_mmv_p(const dim3 grid, const dim3 block, cudaStream_t stream, const char * w, const int8_t * xq, const float * sa,
        float * Y, int M, int K, float * partial, unsigned int * tcnt) {
    constexpr int SMEM = aitk::ptab_bytes<PC, 16>();
    CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmv<2, NT, FULL, PC>), SMEM);
    k_ait_mmv<2, NT, FULL, PC><<<grid, block, SMEM, stream>>>(w, xq, sa, Y, M, K, nullptr, 0, partial, tcnt);
}

// GGML_CUDA_AIT_V experiment launcher (FULL kernel; NT 1/4/5/8 only, others keep V = 0): V & 2 = cooperative fused launch
template <int KB, int NT, int PC, int V>
static void ait_mmv_v(const dim3 grid, const dim3 block, cudaStream_t stream, const char * w, const int8_t * xq, const float * sa,
        float * Y, int M, int K, const float * X, int l2pf, float * partial) {
    constexpr int SMEM = aitk::ptab_bytes<PC, 16>();
    if constexpr (SMEM > 0) {
        CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmv<KB, NT, true, PC, V>), SMEM);
    }
    if constexpr ((V & 2) != 0) {
        unsigned int * tc0 = nullptr;
        int det0 = 0;
        void * args[] = { (void *) &w, (void *) &xq, (void *) &sa, (void *) &Y, (void *) &M, (void *) &K, (void *) &X, (void *) &l2pf, (void *) &partial, (void *) &tc0, (void *) &det0 };
        CUDA_CHECK(cudaLaunchCooperativeKernel((const void *) k_ait_mmv<KB, NT, true, PC, V>, grid, block, args, SMEM, stream));
    } else {
        k_ait_mmv<KB, NT, true, PC, V><<<grid, block, SMEM, stream>>>(w, xq, sa, Y, M, K, X, l2pf, partial);
    }
}

template <int NT, int V>
static void ait_mmv_vk(const dim3 grid, const dim3 block, cudaStream_t stream, const char * w, const int8_t * xq, const float * sa,
        float * Y, int M, int K, const float * X, int l2pf, int k, int code, float * partial) {
    if (code == 1) { ait_mmv_v<2, NT, 1, V>(grid, block, stream, w, xq, sa, Y, M, K, X, l2pf, partial); return; }
    switch (k) {
        case 2:  ait_mmv_v<2, NT, 0, V>(grid, block, stream, w, xq, sa, Y, M, K, X, l2pf, partial); break;
        case 3:  ait_mmv_v<3, NT, 0, V>(grid, block, stream, w, xq, sa, Y, M, K, X, l2pf, partial); break;
        default: ait_mmv_v<4, NT, 0, V>(grid, block, stream, w, xq, sa, Y, M, K, X, l2pf, partial); break;
    }
}

// ait_bar_cnt / ait_bar_gen exist once per card, so launches from two streams could overlap on them: the first stream
// owns the barrier until its context ends, any other stream takes the launch with the separate activation prep.
static bool ait_barrier_claim(const int device, const cudaStream_t stream) {
    static ggml_cuda_slot_table * const * owner = [] {
        auto ** t = new ggml_cuda_slot_table *[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            t[i] = new ggml_cuda_slot_table("ait_barrier", 1);
        }
        return t;
    }();
    return owner[device]->get(stream) == 0;
}

static int ait_plds() {
    static const int v = ait_env_int("GGML_CUDA_AIT_PLDS", 1) == 2 ? 2 : 1;
    return v;
}

// GGML_CUDA_AIT_CTA: the shared-memory CTA sum of k_ait_mmv needs every warp to own work, to touch at most two tiles (item range <= S) and every
// tile to span at most two CTAs (a CTA's item range > S). Anything else keeps the ordered slot path.
static bool ait_cta_ok(int M, int K, int nsm, int warps) {
    const int S = K / 512;
    const int64_t lmin = (int64_t) (M / 32) * S / ((int64_t) nsm * warps);
    return lmin >= 1 && lmin + 1 <= S && warps * lmin >= S + 1;
}

struct ait_v8_stock_args {
    dim3 grid;
    dim3 block;
    size_t cta_smem;
    cudaStream_t stream;
    const char * w;
    const int8_t * xq;
    const float * sa;
    float * Y;
    int M;
    int K;
    int k;
    float * partial;
    unsigned int * tcnt;
    int det;
};

template <int NT>
static void ait_v8_launch_stock(void * p) {
    const ait_v8_stock_args & s = *static_cast<const ait_v8_stock_args *>(p);
    if (s.k == 3) {
        k_ait_mmv<3, NT, true><<<s.grid, s.block, s.cta_smem, s.stream>>>(s.w, s.xq, s.sa, s.Y, s.M, s.K, nullptr, 0, s.partial, s.tcnt, s.det);
    } else {
        k_ait_mmv<4, NT, true><<<s.grid, s.block, s.cta_smem, s.stream>>>(s.w, s.xq, s.sa, s.Y, s.M, s.K, nullptr, 0, s.partial, s.tcnt, s.det);
    }
}

struct ait_fast_plan {
    bool full            = true;
    int  vexp            = 0;
    int  l2pf            = 0;
    int  occ             = 0;
    bool neighbor4       = false;
    bool neighbor4_occ   = false;
    int  grid_factor     = 4;
    bool ordered         = true;
    bool sum_cursor      = false;
    bool use_v           = false;
    bool fuse            = false;
    bool cta             = false;
    int  cta_mode        = 2;
    bool ait_kernel_exp  = false;
    bool v8_eligible     = false;
    bool use_v8          = false;
    bool row_owned_act   = false;
    bool row_owned_wide  = false;
    size_t row_owned_smem = 0;
    int  total_warps     = 0;
    int  scratch_warps   = 0;
};

// Single source of truth for k_ait_mmv kernel selection and warp geometry,
// shared between ait_fast_nt() and ggml_cuda_ait_mmv_dispatch_warps().
static ait_fast_plan ait_fast_select_plan(int nsm, int M, int K, int T, int k, int code, int warps) {
    ait_fast_plan p{};
    const int S = K / 512;
    if (T == 1) {
        static const int row_owned = ait_env_int("GGML_CUDA_AIT_ROWOWN", 0);
        const bool wide = row_owned == 16 || (row_owned != 8 && K >= 8192);
        const int nw = wide ? 16 : 8;
        const size_t shared = (size_t) K + sizeof(float) * ((size_t) S + (size_t) nw * 32u);
        if (row_owned != 0 && k == 4 && code == 0 && shared <= 48u * 1024u) {
            p.row_owned_act  = true;
            p.row_owned_wide = wide;
            p.row_owned_smem = shared;
            return p;
        }
    }
    static const bool full          = ait_env_int("GGML_CUDA_AIT_FULL", 1) != 0;
    static const int  vexp          = ait_env_int("GGML_CUDA_AIT_V", 0) & 3;
    static const int  l2pf          = std::max(0, std::min(32, ait_env_int("GGML_CUDA_AIT_L2PF", 0)));
    static const int  occ           = ait_env_int("GGML_CUDA_AIT_OCC", 0);
    static const bool neighbor4     = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR", 0) == 1;
    static const bool neighbor4_occ = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_OCC", 0) == 1;
    static const int  grid_factor   = std::max(1, std::min(8, ait_env_int("GGML_CUDA_AIT_OCC_GRID", 4)));
    static const bool ordered       = ait_env_int("GGML_CUDA_AIT_ORDERED", 1) != 0;
    static const bool sum_cursor    = ait_env_int("GGML_CUDA_AIT_SUM_CURSOR", 0) != 0;
    static const bool fuse_opt      = ait_env_int("GGML_CUDA_AIT_FUSE", 0) != 0;
    static const bool bounds4       = ait_env_int("GGML_CUDA_AIT4_BOUNDS", 0) == 1;
    static const bool early4_x      = ait_env_int("GGML_CUDA_AIT4_EARLY_X", 0) == 1;
    static const bool unroll4_two   = ait_env_int("GGML_CUDA_AIT4_UNROLL2", 0) == 1;
    static const bool pack4         = ait_env_int("GGML_CUDA_AIT4_PACK", 0) == 1;
    static const bool tail4         = ait_env_int("GGML_CUDA_AIT4_TAIL", 0) == 1;
    static const bool pre_neighbor4_exp = bounds4 || early4_x || unroll4_two || pack4 || tail4;
    static const bool ait_kernel_exp = [] {
        static const char * const names[] = { "GGML_CUDA_AIT4_BOUNDS", "GGML_CUDA_AIT4_EARLY_X", "GGML_CUDA_AIT4_UNROLL2",
            "GGML_CUDA_AIT4_PACK", "GGML_CUDA_AIT4_TAIL", "GGML_CUDA_AIT4_RING1", "GGML_CUDA_AIT4_RING2",
            "GGML_CUDA_AIT3_RING1", "GGML_CUDA_AIT3_RING2" };
        for (const char * n : names) { if (ait_env_int(n, 0) == 1) { return true; } }
        const int p3 = ait_env_int("GGML_CUDA_AIT3_PACK", 0);
        return p3 == 1 || p3 == 2;
    }();
    static const bool neighbor4_pack    = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_PACK", 0) == 1;
    static const bool neighbor4_ring2   = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_RING2", 0) == 1;
    static const bool neighbor4_ring1   = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_RING1", 0) == 1;
    static const bool neighbor4_tail    = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_TAIL", 0) == 1;
    static const bool neighbor4_early_x = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_EARLY_X", 0) == 1;
    static const bool neighbor4_bounds  = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_BOUNDS", 0) == 1;
    static const bool neighbor4_unroll2 = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_UNROLL2", 0) == 1;
    static const int  neighbor4_scales  = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_SCALES", 0);
    static const bool neighbor4_exp = neighbor4_pack || neighbor4_ring2 || neighbor4_ring1 || neighbor4_tail ||
        neighbor4_early_x || neighbor4_bounds || neighbor4_unroll2 || neighbor4_occ || neighbor4_scales != 0;
    static const bool neighbor4_before_occ = neighbor4_pack || neighbor4_ring2 || neighbor4_ring1 || neighbor4_tail ||
        neighbor4_early_x || neighbor4_bounds || neighbor4_unroll2 || neighbor4_scales == 1 || neighbor4_scales == 2;
    static const int  cta_env  = ait_env_int("GGML_CUDA_AIT_CTA", 2);
    static const int  cta_mode = cta_env == 1 ? 1 : 2;
    static const bool cta_opt  = cta_env != 0;

    const bool use_v = (T == 1 || T == 4 || T == 5 || T == 8) && vexp != 0 && (code != 1 || ait_plds() == 1);
    const bool fuse  = ordered && fuse_opt && !use_v && !ait_kernel_exp && !neighbor4;
    const bool cta   = ordered && cta_opt && !fuse && !use_v && occ == 0 && code == 0 && full && !ait_kernel_exp &&
        (!neighbor4 || (k == 4 && warps <= 12 && !neighbor4_exp)) && ait_cta_ok(M, K, nsm, warps);
    const bool v8_eligible = (T == 7 || T == 8) && (k == 3 || k == 4) && code == 0 && full && ordered &&
        !fuse && !use_v && occ == 0 && !ait_kernel_exp && !neighbor4 && warps == 12;

    int total_warps = nsm * warps;
    if (!use_v && k == 4 && code == 0 && full && occ > 0) {
        total_warps = occ >= 3 ? grid_factor * nsm * 8 : 2 * nsm * std::min(warps, 12);
    } else if (!use_v && !pre_neighbor4_exp && k == 4 && code == 0 && full && warps <= 12 && occ == 0 &&
               !cta && neighbor4 && !neighbor4_before_occ && neighbor4_occ) {
        total_warps = 2 * nsm * warps;
    }

    const bool reserve_neighbor_occ = !use_v && k == 4 && code == 0 && full && warps <= 12 && occ == 0 &&
        neighbor4_occ && neighbor4;
    const int base_warps = (!use_v && k == 4 && code == 0 && full && occ > 0)
        ? total_warps : nsm * warps;

    p.full           = full;
    p.vexp           = vexp;
    p.l2pf           = l2pf;
    p.occ            = occ;
    p.neighbor4      = neighbor4;
    p.neighbor4_occ  = neighbor4_occ;
    p.grid_factor    = grid_factor;
    p.ordered        = ordered;
    p.sum_cursor     = sum_cursor;
    p.use_v          = use_v;
    p.fuse           = fuse;
    p.cta            = cta;
    p.cta_mode       = cta_mode;
    p.ait_kernel_exp = ait_kernel_exp;
    p.v8_eligible    = v8_eligible;
    p.use_v8         = v8_eligible && ggml_cuda_ait_v8_enabled();
    p.total_warps    = total_warps;
    p.scratch_warps  = reserve_neighbor_occ ? 2 * base_warps : base_warps;
    return p;
}

template <int NT>
static void ait_fast_nt(ggml_backend_cuda_context & ctx, const uint8_t * W, const float * X, float * Y, int M, int K, int k, int warps,
        int code) {
    const int id = ggml_cuda_get_device(), S = K / 512;
    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const ait_fast_plan plan = ait_fast_select_plan(nsm, M, K, NT, k, code, warps);
    if constexpr (NT == 1) {
        if (plan.row_owned_act) {
            if (plan.row_owned_wide) {
                k_ait4_row_owned<16><<<M / 32, 512, plan.row_owned_smem, stream>>>((const char *) W, X, Y, K);
            } else {
                k_ait4_row_owned<8><<<M / 32, 256, plan.row_owned_smem, stream>>>((const char *) W, X, Y, K);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const dim3 grid(nsm), block(32 * warps);
    const bool full          = plan.full;
    const char * w           = (const char *) W;
    const int  vexp          = plan.vexp;
    const int  l2pf          = plan.l2pf;
    const int  occ           = plan.occ;
    const bool neighbor4     = plan.neighbor4;
    const bool neighbor4_occ = plan.neighbor4_occ;
    const int  grid_factor   = plan.grid_factor;
    const bool ordered       = plan.ordered;
    const bool sum_cursor    = plan.sum_cursor;
    const bool use_v         = plan.use_v;
    const bool fuse          = plan.fuse;
    const bool cta           = plan.cta;
    const int  cta_mode      = plan.cta_mode;
    const bool ait_kernel_exp = plan.ait_kernel_exp;
    int        total_warps   = plan.total_warps;
    const int  scratch_warps = plan.scratch_warps;
    const size_t slots = (scratch_warps + M / 32 - 1) / (M / 32) + 2;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(id));
    static const bool cta_log = ait_env_int("GGML_CUDA_AIT_CTA_LOG", 0) != 0;
    const size_t cta_smem = cta ? (size_t) warps * 2 * (NT * 33 + 2) * sizeof(float) : 0;
    if (cta_log) {
        // one line per distinct shape, so a run shows whether GGML_CUDA_AIT_CTA engaged or fell back to the ordered slots
        static thread_local std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert(std::make_tuple(M, K, (int) NT, (int) cta)).second) {
            fprintf(stderr, "[ait-cta] M=%d K=%d N=%d code=%d k=%d: %s\n", M, K, (int) NT, code, k, cta ? (neighbor4 ? "CTA sum (neighbor)" : "CTA sum") : "ordered slots (not eligible)");
        }
    }
    if (ordered && !cta) {
        scratch.alloc(slots * NT * (size_t) M + (fuse ? NT * (size_t) M : 0));
    }
    float * partial = ordered && !cta ? scratch.get() : nullptr;
    unsigned int * tcnt = fuse ? (unsigned int *) (partial + slots * NT * (size_t) M) : nullptr;
    float * actq_zero = fuse ? (float *) tcnt : ordered && !cta ? nullptr : Y;
    const bool can_pre = !use_v && !ait_kernel_exp && !neighbor4 && occ == 0 && code == 0 && full;
    const int8_t * pre_xq = nullptr;
    const float  * pre_sa = nullptr;
    const bool pre_hit = can_pre && ggml_cuda_ait_fuse_lookup(ctx, X, W, actq_zero, NT, M, K, k, &pre_xq, &pre_sa);
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(id));
    ggml_cuda_pool_alloc<float>  sa(ctx.pool(id));
    const int8_t * xq_p = pre_xq;
    const float  * sa_p = pre_sa;
    if (!pre_hit) {
        xq.alloc((size_t) NT * K);
        sa.alloc((size_t) NT * S);
        xq_p = xq.get();
        sa_p = sa.get();
    }
    auto finish = [&]() {
        if (ordered && !fuse && !cta) {
            CUDA_CHECK(cudaGetLastError());
            if (sum_cursor) {
                const int items = (M / 32) * S;
                k_ait_mmv_sum<NT, true><<<M / 32, 32 * NT, 0, stream>>>(partial, Y, M, S, total_warps, items / total_warps, (uint32_t) (items % total_warps));
            } else {
                k_ait_mmv_sum<NT, false><<<M / 32, 32 * NT, 0, stream>>>(partial, Y, M, S, total_warps, 0, 0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if constexpr (NT == 1 || NT == 4 || NT == 5 || NT == 8) {
        if (vexp != 0 && (code != 1 || ait_plds() == 1)) {
            if ((vexp & 2) && ait_barrier_claim(id, stream)) {
                ait_mmv_vk<NT, 3>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, X, l2pf, k, code, partial);
            } else {
                k_ait_actq<NT><<<NT * S, 64, 0, stream>>>(X, W, xq.get(), sa.get(), actq_zero, M, K, k);
                ait_mmv_vk<NT, 1>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, X, l2pf, k, code, partial);
            }
            finish();
            return;
        }
    }
    if (!pre_hit) {
        k_ait_actq<NT><<<NT * S, 64, 0, stream>>>(X, W, xq.get(), sa.get(), actq_zero, M, K, k);
    }
    if constexpr (NT == 7 || NT == 8) {
        const bool v8_eligible = (k == 3 || k == 4) && code == 0 && full && ordered &&
            !fuse && !use_v && occ == 0 && !ait_kernel_exp && !neighbor4 && warps == 12;
        const int v8_det = cta ? cta_mode : 0;
        if (v8_eligible && ggml_cuda_ait_v8_enabled()) {
            const int kern_iters = ggml_cuda_ait_v8_kern_abba_iters(stream);
            if (kern_iters > 0) {
                ait_v8_stock_args sargs = { grid, block, cta_smem, stream, w, xq_p, sa_p, Y, M, K, k, partial, tcnt, v8_det };
                if (ggml_cuda_ait_v8_kern_abba(ctx, w, xq_p, sa_p, Y, M, K, k, NT, partial, v8_det, kern_iters, ait_v8_launch_stock<NT>, &sargs)) {
                    finish();
                    return;
                }
            }
            if (ggml_cuda_ait_v8_try(ctx, w, xq_p, sa_p, Y, M, K, k, NT, partial, v8_det)) {
                finish();
                return;
            }
        }
        if (v8_eligible && ggml_cuda_ait_v8_log_enabled()) {
            ggml_cuda_ait_v8_log_stock(M, K, k, NT, v8_det);
        }
    }
    static const bool bounds4 = ait_env_int("GGML_CUDA_AIT4_BOUNDS", 0) == 1;
    if (bounds4 && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, false, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool early4_x = ait_env_int("GGML_CUDA_AIT4_EARLY_X", 0) == 1;
    if (early4_x && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool unroll4_two = ait_env_int("GGML_CUDA_AIT4_UNROLL2", 0) == 1;
    if (unroll4_two && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool pack4 = ait_env_int("GGML_CUDA_AIT4_PACK", 0) == 1;
    if (pack4 && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 4, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool tail4 = ait_env_int("GGML_CUDA_AIT4_TAIL", 0) == 1;
    if (tail4 && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    if (neighbor4 && k == 4 && code == 0 && full && warps <= 12 && occ == 0 && !cta) {
        static const bool neighbor4_pack = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_PACK", 0) == 1;
        static const bool neighbor4_ring2 = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_RING2", 0) == 1;
        static const bool neighbor4_ring1 = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_RING1", 0) == 1;
        static const bool neighbor4_tail = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_TAIL", 0) == 1;
        static const bool neighbor4_early_x = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_EARLY_X", 0) == 1;
        static const bool neighbor4_bounds = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_BOUNDS", 0) == 1;
        static const bool neighbor4_unroll2 = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_UNROLL2", 0) == 1;
        static const int neighbor4_scales = ait_env_int("GGML_CUDA_AIT4_NEIGHBOR_SCALES", 0);
        if (neighbor4_pack) {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, true, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_ring2) {
            k_ait_mmv<4, NT, true, 0, 0, 2, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_ring1) {
            k_ait_mmv<4, NT, true, 0, 0, 1, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_tail) {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_early_x) {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_bounds) {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_unroll2) {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_scales == 1) {
            k_ait_mmv<4, NT, true, 0, 1, 4, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_scales == 2) {
            k_ait_mmv<4, NT, true, 0, 5, 4, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else if (neighbor4_occ) {
            const dim3 grid_occ(2 * nsm);
            total_warps = 2 * nsm * warps;
            k_ait_mmv<4, NT, true, 0, 0, 4, true, false, false, true><<<grid_occ, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else {
            k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        }
        finish();
        return;
    }
    static const bool ring4_one = ait_env_int("GGML_CUDA_AIT4_RING1", 0) == 1;
    if (ring4_one && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 1><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool ring4 = ait_env_int("GGML_CUDA_AIT4_RING2", 0) == 1;
    if (ring4 && k == 4 && code == 0 && full && warps <= 12 && occ == 0) {
        k_ait_mmv<4, NT, true, 0, 0, 2><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool ring1 = ait_env_int("GGML_CUDA_AIT3_RING1", 0) == 1;
    if (ring1 && k == 3 && code == 0 && full && warps <= 12) {
        k_ait_mmv<3, NT, true, 0, 0, 1><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const bool ring2 = ait_env_int("GGML_CUDA_AIT3_RING2", 0) == 1;
    if (ring2 && k == 3 && code == 0 && full && warps <= 12) {
        k_ait_mmv<3, NT, true, 0, 0, 2><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        finish();
        return;
    }
    static const int pack3 = ait_env_int("GGML_CUDA_AIT3_PACK", 0);
    if ((pack3 == 1 || pack3 == 2) && k == 3 && code == 0 && full && warps <= 12) {
        if (pack3 == 2) {
            k_ait_mmv<3, NT, true, 0, 0, 4, false, false, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        } else {
            k_ait_mmv<3, NT, true, 0, 0, 4, true><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial);
        }
        finish();
        return;
    }
    if (k == 4 && code == 0 && full && occ > 0) {
        // Modes 3/4 cap registers for four 256-thread blocks per SM. Keep
        // both prefetch depths; profiles must check for local-memory spills.
        if (occ >= 3) {
            const dim3 grid_cap(grid_factor * nsm), block_cap(256);
            if (occ == 4) {
                k_ait_mmv<4, NT, true, 0, 0, 1, true, true><<<grid_cap, block_cap, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt);
            } else {
                k_ait_mmv<4, NT, true, 0, 0, 2, true, true><<<grid_cap, block_cap, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt);
            }
            finish();
            return;
        }
        const dim3 grid_occ(2 * nsm), block_occ(32 * std::min(warps, 12));
        if (occ == 2) {
            k_ait_mmv<4, NT, true, 0, 0, 1, true><<<grid_occ, block_occ, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt);
        } else {
            k_ait_mmv<4, NT, true, 0, 0, 2, true><<<grid_occ, block_occ, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt);
        }
        finish();
        return;
    }
    if (code == 1) {
        const int pl = ait_plds();
        if (full) {
            if (pl == 2) { ait_mmv_p<NT, true, 2>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, partial, tcnt); }
            else         { ait_mmv_p<NT, true, 1>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, partial, tcnt); }
        } else {
            if (pl == 2) { ait_mmv_p<NT, false, 2>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, partial, tcnt); }
            else         { ait_mmv_p<NT, false, 1>(grid, block, stream, w, xq.get(), sa.get(), Y, M, K, partial, tcnt); }
        }
    } else if (full) {
        switch (k) {
            case 2:  k_ait_mmv<2, NT, true><<<grid, block, cta_smem, stream>>>(w, xq_p, sa_p, Y, M, K, nullptr, 0, partial, tcnt, cta ? cta_mode : 0); break;
            case 3:  k_ait_mmv<3, NT, true><<<grid, block, cta_smem, stream>>>(w, xq_p, sa_p, Y, M, K, nullptr, 0, partial, tcnt, cta ? cta_mode : 0); break;
            default:
                if (neighbor4 && code == 0 && warps <= 12 && occ == 0) {
                    k_ait_mmv<4, NT, true, 0, 0, 4, false, false, false, true><<<grid, block, cta_smem, stream>>>(w, xq_p, sa_p, Y, M, K, nullptr, 0, partial, tcnt, cta ? cta_mode : 0);
                } else {
                    k_ait_mmv<4, NT, true><<<grid, block, cta_smem, stream>>>(w, xq_p, sa_p, Y, M, K, nullptr, 0, partial, tcnt, cta ? cta_mode : 0);
                }
                break;
        }
    } else {
        switch (k) {
            case 2:  k_ait_mmv<2, NT, false><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt); break;
            case 3:  k_ait_mmv<3, NT, false><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt); break;
            default: k_ait_mmv<4, NT, false><<<grid, block, 0, stream>>>(w, xq.get(), sa.get(), Y, M, K, nullptr, 0, partial, tcnt); break;
        }
    }
    finish();
}

static bool ait_fast(ggml_backend_cuda_context & ctx, const uint8_t * W, const float * X, float * Y, int64_t T, int M, int K, int k, int code) {
    static const int warps = std::max(1, std::min(16, ait_env_int("GGML_CUDA_AIT_WARPS", 12)));
    switch (T) {
        case 1: ait_fast_nt<1>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 2: ait_fast_nt<2>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 3: ait_fast_nt<3>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 4: ait_fast_nt<4>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 5: ait_fast_nt<5>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 6: ait_fast_nt<6>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 7: ait_fast_nt<7>(ctx, W, X, Y, M, K, k, warps, code); return true;
        case 8: ait_fast_nt<8>(ctx, W, X, Y, M, K, k, warps, code); return true;
        default: return false;
    }
}

// ---------------------------------------------------------------- FEWPORT port 2: column groups, 9..24 tokens (GGML_CUDA_AIT_CG)
// GGML_CUDA_AIT_CG=1 (default 0 = off, the mid-T path below): AIT2/3/4 (code 0) at 9..24 tokens run the tile-chain register
// kernel with CG = ceil(T / 8) column groups of 8 tokens (2 or 3). A warp decodes each weight group once and runs CG IMMAs on
// it (one per 8-token B fragment), so weights are read once for all T columns with no staged activation tile, no K split and
// no reduce launch. Activations are k_ait_actq_t's [K/32][T][32] (the same bytes k_ait_actq<T> would write). int32 per
// (tile, 512-K slice) is exact and equal to the mid-T kernel's; the float sum order is k_ait_mmv's (item chain per warp, then
// the CTA sum in warp order or the ordered slots + sum kernel), so outputs differ from the mid-T path by fp32 order only and
// repeats are bitwise equal. Shapes need GGML_CUDA_AIT_WARPS <= 12 and GGML_CUDA_AIT_ORDERED on; others keep the mid-T path.
// GGML_CUDA_AIT_CG_LOG=1 prints one line per distinct (M, K, T, k) that took this path.
template <int KB, int CG, int Gi>
static __device__ __forceinline__ void ait_group_cg(uint4 (&buf)[4][2], const int G, const bool pf, const char * gp, const int (&off)[2],
        const int r, const char * xs, const int NT, const int g, int (&c)[CG][2][4]) {
    using namespace aitk;
    constexpr int GB = 128 * KB, DEPTH = 4;
    constexpr bool ONE = 7 * KB + 16 <= 32;
    const uint4 cur0 = buf[Gi][0], cur1 = buf[Gi][1];
    if (pf) {
        // groups past this chunk continue in the next one, after its 64 side bytes
        const char * p = gp + (G + DEPTH) * GB + (G + DEPTH >= 16 ? 64 : 0);
        buf[Gi][0] = ldw16(p + off[0]);
        buf[Gi][1] = ldw16(p + off[1]);
    }
    uint32_t Lv[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t R0 = comp(cur0, i), R1 = comp(cur1, i);
        const uint32_t A = __funnelshift_r(R0, R1, r);
        uint32_t F1 = A;
        if constexpr (!ONE) {
            F1 = __funnelshift_r(A, R1 >> r, 4 * KB);
        }
        Lv[i][0] = st1<KB, 0>(A, F1); Lv[i][1] = st1<KB, 1>(A, F1); Lv[i][2] = st1<KB, 2>(A, F1); Lv[i][3] = st1<KB, 3>(A, F1);
        Lv[i][4] = st1<KB, 4>(A, F1); Lv[i][5] = st1<KB, 5>(A, F1); Lv[i][6] = st1<KB, 6>(A, F1); Lv[i][7] = st1<KB, 7>(A, F1);
    }
    // B fragment of column group cg: tokens 8 cg .. 8 cg + 7 of 32-K block G (token 8 cg + g of this lane)
    uint2 b[CG];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
        b[cg] = 8 * cg + g < NT ? __ldg((const uint2 *) (xs + G * NT * 32 + cg * 256)) : make_uint2(0, 0);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint32_t a[4];
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8) {
                const int j = (2 * u + h8) * 2;
                a[2 * hs + h8] = pack4(Lv[2 * hs][j], Lv[2 * hs][j + 1], Lv[2 * hs + 1][j], Lv[2 * hs + 1][j + 1]);
            }
        }
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            mma_s8(c[cg][u], a[0], a[1], a[2], a[3], b[cg].x, b[cg].y);
        }
    }
}

// grid nsm x (32 warps) as k_ait_mmv; NT = T (9..8 CG) at run time. det != 0: CTA sum (host-checked by ait_cta_ok, dynamic smem
// [warp][2][NT][33] floats + 2 ints per warp); det == 0: ordered slots in partial, summed by k_ait_mmv_cg_sum.
template <int KB, int CG>
static __global__ void __launch_bounds__(384, 1) k_ait_mmv_cg(const char * __restrict__ W, const int8_t * __restrict__ X,
        const float * __restrict__ SA, float * __restrict__ Y, const int M, const int K, const int NT, float * __restrict__ partial,
        const int det) {
    using namespace aitk;
    constexpr int BQ = 8 * KB, GB = 16 * BQ, CS = 2048 * KB + 64, MU = 2, DEPTH = 4;
    const int S = K / 512, lane = threadIdx.x & 31, nw = blockDim.x >> 5, wl = threadIdx.x >> 5;
    extern __shared__ uint32_t ait_cg_smem[];
    const int items = (M / 32) * S, W_ = gridDim.x * nw, w = blockIdx.x * nw + wl;
    const int i0 = (int) ((int64_t) w * items / W_), i1 = (int) ((int64_t) (w + 1) * items / W_);
    if (i0 >= i1) {
        return;
    }
    float * dfs = (float *) ait_cg_smem;
    int * dti = (int *) (dfs + nw * 2 * NT * 33);
    if (det != 0 && lane == 0) {
        dti[2 * wl] = i0 / S;
        dti[2 * wl + 1] = (i1 - 1) / S - i0 / S + 1;
    }
    const int wq = (lane * BQ) >> 5, r = (lane * BQ) & 31;
    const int off[2] = { 16 * (wq % BQ), 16 * ((wq + 1) % BQ) };
    const char * gp = W + (int64_t) i0 * CS;
    uint4 buf[DEPTH][2];
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
        buf[d][0] = ldw16(gp + d * GB + off[0]);
        buf[d][1] = ldw16(gp + d * GB + off[1]);
    }
    const int g = lane >> 2, q = lane & 3, n0 = q * 2;
    const char * xb = (const char *) X + g * 32 + q * 8;
    const int xstep = 16 * NT * 32;
    int t = i0 / S, ks = i0 - t * S;
    const char * xs = xb + (int64_t) ks * xstep;
    float cf[CG][MU][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
        for (int u = 0; u < MU; ++u) {
            cf[cg][u][0] = cf[cg][u][1] = cf[cg][u][2] = cf[cg][u][3] = 0.0f;
        }
    }
#pragma unroll 1
    for (int it = i0; it < i1; ++it) {
        const bool more = it + 1 < i1;
        int c[CG][MU][4];
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
            for (int u = 0; u < MU; ++u) {
                c[cg][u][0] = c[cg][u][1] = c[cg][u][2] = c[cg][u][3] = 0;
            }
        }
#pragma unroll
        for (int G4 = 0; G4 < 16; G4 += 4) {
            ait_group_cg<KB, CG, 0>(buf, G4 + 0, G4 + DEPTH + 0 < 16 || more, gp, off, r, xs, NT, g, c);
            ait_group_cg<KB, CG, 1>(buf, G4 + 1, G4 + DEPTH + 1 < 16 || more, gp, off, r, xs, NT, g, c);
            ait_group_cg<KB, CG, 2>(buf, G4 + 2, G4 + DEPTH + 2 < 16 || more, gp, off, r, xs, NT, g, c);
            ait_group_cg<KB, CG, 3>(buf, G4 + 3, G4 + DEPTH + 3 < 16 || more, gp, off, r, xs, NT, g, c);
        }
        gp += CS;
        // row scales of rows 32t + 16u + g (+8) for K block ks / 2: chunk (t, 2 (ks / 2) + u), slots g and g + 8
        uint32_t rp[MU];
#pragma unroll
        for (int u = 0; u < MU; ++u) {
            const unsigned short * sb = (const unsigned short *) (W + ((int64_t) t * S + (ks & ~1) + u) * CS + 2048 * KB);
            rp[u] = (uint32_t) __ldg(sb + g) | ((uint32_t) __ldg(sb + g + 8) << 16);
        }
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int na = 8 * cg + n0;
            const float s0 = na < NT ? __ldg(SA + na * S + ks) : 0.0f;
            const float s1 = na + 1 < NT ? __ldg(SA + (na + 1) * S + ks) : 0.0f;
#pragma unroll
            for (int u = 0; u < MU; ++u) {
                const float r0 = __half2float(__ushort_as_half((unsigned short) (rp[u] & 0xFFFFu)));
                const float r1 = __half2float(__ushort_as_half((unsigned short) (rp[u] >> 16)));
                cf[cg][u][0] += s0 * r0 * (float) c[cg][u][0]; cf[cg][u][1] += s1 * r0 * (float) c[cg][u][1];
                cf[cg][u][2] += s0 * r1 * (float) c[cg][u][2]; cf[cg][u][3] += s1 * r1 * (float) c[cg][u][3];
            }
        }
        xs += xstep;
        ++ks;
        if (it + 1 == i1 || ks == S) {
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const int na = 8 * cg + n0;
#pragma unroll
                for (int u = 0; u < MU; ++u) {
                    const int m0 = t * 32 + 16 * u + g, m1 = m0 + 8;
                    if (det != 0) {
                        float * fs = dfs + (wl * 2 + (t - i0 / S)) * NT * 33;
                        const int rr = 16 * u + g;
                        if (na < NT)     { fs[na * 33 + rr] = cf[cg][u][0];       fs[na * 33 + rr + 8] = cf[cg][u][2]; }
                        if (na + 1 < NT) { fs[(na + 1) * 33 + rr] = cf[cg][u][1]; fs[(na + 1) * 33 + rr + 8] = cf[cg][u][3]; }
                    } else {
                        const int first = (int) ((int64_t) t * S * W_ / items);
                        float * out = partial + (int64_t) (w - first) * NT * M;
                        if (na < NT)     { out[na * M + m0] = cf[cg][u][0];       out[na * M + m1] = cf[cg][u][2]; }
                        if (na + 1 < NT) { out[(na + 1) * M + m0] = cf[cg][u][1]; out[(na + 1) * M + m1] = cf[cg][u][3]; }
                    }
                    cf[cg][u][0] = cf[cg][u][1] = cf[cg][u][2] = cf[cg][u][3] = 0.0f;
                }
            }
            ks = 0;
            ++t;
            xs = xb;
        }
    }
    if (det != 0) {
        // the CTA sum of k_ait_mmv (det 2: one warp per (tile, token), contributing warps in ascending order; det 1: one thread per
        // output, same order and bits), then at most two float atomics per output on a zeroed Y
        __syncthreads();
        const int w0 = blockIdx.x * nw;
        const int c0 = (int) ((int64_t) w0 * items / W_), c1 = (int) ((int64_t) (w0 + nw) * items / W_);
        const int ta = c0 / S, ntl = (c1 - 1) / S - ta + 1;
        if (det == 2) {
            const int ws = lane < nw ? dti[2 * lane] : 0, wc = lane < nw ? dti[2 * lane + 1] : 0;
            for (int pr = wl; pr < ntl * NT; pr += nw) {
                const int tile = ta + pr / NT, n = pr % NT;
                unsigned int m = __ballot_sync(0xffffffffu, lane < nw && tile >= ws && tile < ws + wc);
                float sum = 0.0f;
                while (m != 0) {
                    const int wi = __ffs(m) - 1;
                    m &= m - 1;
                    sum += dfs[((wi * 2 + (tile - dti[2 * wi])) * NT + n) * 33 + lane];
                }
                atomicAdd(Y + (int64_t) n * M + tile * 32 + lane, sum);
            }
            return;
        }
        for (int e = threadIdx.x; e < ntl * NT * 32; e += blockDim.x) {
            const int tile = ta + e / (NT * 32), n = (e / 32) % NT, row = e & 31;
            float sum = 0.0f;
            for (int wi = 0; wi < nw; ++wi) {
                const int sl = tile - dti[2 * wi];
                if (sl >= 0 && sl < dti[2 * wi + 1]) {
                    sum += dfs[((wi * 2 + sl) * NT + n) * 33 + row];
                }
            }
            atomicAdd(Y + (int64_t) n * M + tile * 32 + row, sum);
        }
    }
}

// ordered slots -> Y in warp order (k_ait_mmv_sum<NT, false> with NT at run time); block = 32 NT threads, one tile
static __global__ void k_ait_mmv_cg_sum(const float * __restrict__ partial, float * __restrict__ Y, int M, int S, int warps, int NT) {
    const int tile = blockIdx.x, items = (M / 32) * S;
    int first, last, live;
    ait_tile_slots(tile, S, items, warps, first, last, live);
    ait_tile_sum(partial, Y, tile, threadIdx.x >> 5, threadIdx.x & 31, NT * M, M, S, items, warps, first, last);
}

static bool ait_cg_on() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_AIT_CG");
        if (e == nullptr || *e == '\0' || strcmp(e, "0") == 0) {
            return false;
        }
        GGML_ASSERT(strcmp(e, "1") == 0 && "GGML_CUDA_AIT_CG must be 0 or 1");
        return true;
    }();
    return v;
}

// port 2 plan, before k_ait_actq_t: -1 = not taken; else the det mode (0 = ordered slots + sum kernel, 1 / 2 = CTA sum on a Y
// that k_ait_actq_t<true> zeroes)
static int ait_cg_plan(int64_t T, int M, int K, int code) {
    static const int warps = std::max(1, std::min(16, ait_env_int("GGML_CUDA_AIT_WARPS", 12)));
    static const bool ordered = ait_env_int("GGML_CUDA_AIT_ORDERED", 1) != 0;
    static const int cta_env = ait_env_int("GGML_CUDA_AIT_CTA", 2);
    if (!ait_cg_on() || code != 0 || T < 9 || T > 24 || warps > 12 || !ordered) {
        return -1;
    }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return cta_env != 0 && ait_cta_ok(M, K, nsm, warps) ? (cta_env == 1 ? 1 : 2) : 0;
}

template <int KB, int CG>
static void ait_cg_launch(ggml_backend_cuda_context & ctx, const char * w, const int8_t * xq, const float * sa, float * Y, int M, int K,
        int T, int det) {
    static const int warps = std::max(1, std::min(16, ait_env_int("GGML_CUDA_AIT_WARPS", 12)));
    const int id = ggml_cuda_get_device(), S = K / 512;
    cudaStream_t stream = ctx.stream();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    // the attribute is set once per kernel instance, so it covers the largest T of this CG at 12 warps
    constexpr int SMEM_MAX = 12 * 2 * (8 * CG * 33 + 2) * (int) sizeof(float);
    CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmv_cg<KB, CG>), SMEM_MAX);
    const dim3 grid(nsm), block(32 * warps);
    if (det != 0) {
        const size_t smem = (size_t) warps * 2 * (T * 33 + 2) * sizeof(float);
        k_ait_mmv_cg<KB, CG><<<grid, block, smem, stream>>>(w, xq, sa, Y, M, K, T, nullptr, det);
    } else {
        const int total_warps = nsm * warps;
        const size_t slots = (total_warps + M / 32 - 1) / (M / 32) + 2;
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(id), slots * T * (size_t) M);
        k_ait_mmv_cg<KB, CG><<<grid, block, 0, stream>>>(w, xq, sa, Y, M, K, T, scratch.get(), 0);
        CUDA_CHECK(cudaGetLastError());
        k_ait_mmv_cg_sum<<<M / 32, 32 * T, 0, stream>>>(scratch.get(), Y, M, S, total_warps, T);
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool log = ait_env_int("GGML_CUDA_AIT_CG_LOG", 0) != 0;
    if (log) {
        static thread_local std::set<std::tuple<int, int, int, int>> seen;
        if (seen.insert(std::make_tuple(M, K, T, KB)).second) {
            fprintf(stderr, "[ait-cg] M=%d K=%d T=%d k=%d CG=%d: %s\n", M, K, T, KB, CG, det ? "CTA sum" : "ordered slots");
        }
    }
}

// port 2 launch (plan >= 0), after k_ait_actq_t
static void ait_cg_run(ggml_backend_cuda_context & ctx, const char * w, const int8_t * xq, const float * sa, float * Y, int T, int M,
        int K, int k, int det) {
    switch (k * 4 + (T <= 16 ? 2 : 3)) {
        case 2 * 4 + 2: ait_cg_launch<2, 2>(ctx, w, xq, sa, Y, M, K, T, det); break;
        case 2 * 4 + 3: ait_cg_launch<2, 3>(ctx, w, xq, sa, Y, M, K, T, det); break;
        case 3 * 4 + 2: ait_cg_launch<3, 2>(ctx, w, xq, sa, Y, M, K, T, det); break;
        case 3 * 4 + 3: ait_cg_launch<3, 3>(ctx, w, xq, sa, Y, M, K, T, det); break;
        case 4 * 4 + 2: ait_cg_launch<4, 2>(ctx, w, xq, sa, Y, M, K, T, det); break;
        default:        ait_cg_launch<4, 3>(ctx, w, xq, sa, Y, M, K, T, det); break;
    }
}

// ---------------------------------------------------------------- batch path (N > 8 tokens): tile-chain IMMA, token tiles
// CTA = 8 warps = 8 row tiles (256 rows) x TN = 8 NB tokens. Per 512-K slice the CTA stages the TN-token int8 activation
// slice (fragment order, [16 groups][TN][32 B]) in shared memory (double buffered); each warp decodes its chunk once and runs
// the IMMA for its NB token blocks. Exact int32 per slice, then the float scaling of k_ait_mmv: the same arithmetic as the
// N <= 8 kernel up to float summation order, and no atomics (each warp owns its 32 rows x TN outputs).
// blockIdx.x = token tile (fastest), so the CTAs that run together share their row tiles' weights in L2.

// activations for any T: k_ait_actq without the Y zeroing, T at run time ([K/32][T][32] fragment order)
// ZERO (FEWPORT port 2 CTA sum only): also zero Y[T][M], as k_ait_actq does for k_ait_mmv
template <bool ZERO = false>
static __global__ void __launch_bounds__(64) k_ait_actq_t(const float * __restrict__ X, const uint8_t * __restrict__ W,
        int8_t * __restrict__ XQ, float * __restrict__ SA, const int K, const int k, const int T, float * __restrict__ Y = nullptr,
        const int M = 0) {
    const int S = K / 512, n = blockIdx.x / S, ks = blockIdx.x - n * S;
    const int h = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int k0 = ks * 512 + h * 256 + l * 8;
    const float * x = X + (int64_t) n * K + k0;
    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = ai4_dev_sign_neg(l * 8 + q) ? -x[q] : x[q];
    }
    ai4_dev_fwht256(v);
    float a = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (1.0f / 16.0f) * ait_dev_col_scale(W, K, k, k0 + q);
        a = fmaxf(a, fabsf(v[q]));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    }
    __shared__ float wm[2];
    if (l == 0) {
        wm[h] = a;
    }
    __syncthreads();
    a = fmaxf(wm[0], wm[1]);
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    if (threadIdx.x == 0) {
        SA[(int64_t) n * S + ks] = a / 127.0f * (1.0f / 64.0f);
    }
    const int tb = l & 3;
    int8_t * dst = XQ + ((int64_t) (k0 / 32) * T + n) * 32 + 4 * (tb >> 1) + 2 * (tb & 1);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t lo = (uint8_t) (int8_t) __float2int_rn(v[2 * q] * id), hi = (uint8_t) (int8_t) __float2int_rn(v[2 * q + 1] * id);
        *reinterpret_cast<uint16_t *>(dst + 8 * q) = (uint16_t) (lo | (hi << 8));
    }
    if constexpr (ZERO) {
        for (int64_t i = (int64_t) blockIdx.x * 64 + threadIdx.x; i < (int64_t) T * M; i += (int64_t) gridDim.x * 64) {
            Y[i] = 0.0f;
        }
    }
}

template <int KB, int NB, int Gi, int PC = 0, int NC = 16, bool CK = false>  // CK: cand path (GGML_CUDA_LOWBIT_INK=0)
static __device__ __forceinline__ void ait_group_mq(uint4 (&buf)[4][2], const int G, const bool pf, const char * gp, const int (&off)[2],
        const int r, const char * bs, int (&c)[2][NB][4], const char * tsm = nullptr, const uint32_t lo = 0) {
    using namespace aitk;
    constexpr int GB = 128 * KB;
    constexpr bool ONE = 7 * KB + 16 <= 32;
    const uint4 cur0 = buf[Gi][0], cur1 = buf[Gi][1];
    if (pf) {
        const char * p = gp + (G + 4) * GB + (G + 4 >= 16 ? 64 : 0);
        buf[Gi][0] = ldw16(p + off[0]);
        buf[Gi][1] = ldw16(p + off[1]);
    }
    if constexpr (PC != 0) {
        static_assert(KB == 2, "AIT2P is k = 2");
        uint32_t P[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ptile<PC, NC>(P[i], __funnelshift_r(comp(cur0, i), comp(cur1, i), r), tsm, lo);
        }
        uint32_t a[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            a[u][0] = __byte_perm(P[0][2 * u], P[1][2 * u], 0x5410); a[u][1] = __byte_perm(P[0][2 * u + 1], P[1][2 * u + 1], 0x5410);
            a[u][2] = __byte_perm(P[2][2 * u], P[3][2 * u], 0x5410); a[u][3] = __byte_perm(P[2][2 * u + 1], P[3][2 * u + 1], 0x5410);
        }
        const char * bg = bs + G * (NB * 8 * 32);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const uint2 b = *reinterpret_cast<const uint2 *>(bg + nb * 8 * 32);
            mma_s8(c[0][nb], a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
            mma_s8(c[1][nb], a[1][0], a[1][1], a[1][2], a[1][3], b.x, b.y);
        }
    } else if constexpr (CK) {
        // cand: all four Lv rows decoded before the packs
        uint32_t Lv[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t R0 = comp(cur0, i), R1 = comp(cur1, i);
            const uint32_t A = __funnelshift_r(R0, R1, r);
            uint32_t F1 = A;
            if constexpr (!ONE) {
                F1 = __funnelshift_r(A, R1 >> r, 4 * KB);
            }
            Lv[i][0] = st1<KB, 0>(A, F1); Lv[i][1] = st1<KB, 1>(A, F1); Lv[i][2] = st1<KB, 2>(A, F1); Lv[i][3] = st1<KB, 3>(A, F1);
            Lv[i][4] = st1<KB, 4>(A, F1); Lv[i][5] = st1<KB, 5>(A, F1); Lv[i][6] = st1<KB, 6>(A, F1); Lv[i][7] = st1<KB, 7>(A, F1);
        }
        uint32_t a[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int hs = 0; hs < 2; ++hs) {
#pragma unroll
                for (int h8 = 0; h8 < 2; ++h8) {
                    const int j = (2 * u + h8) * 2;
                    a[u][2 * hs + h8] = pack4(Lv[2 * hs][j], Lv[2 * hs][j + 1], Lv[2 * hs + 1][j], Lv[2 * hs + 1][j + 1]);
                }
            }
        }
        const char * bg = bs + G * (NB * 8 * 32);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const uint2 b = *reinterpret_cast<const uint2 *>(bg + nb * 8 * 32);
            mma_s8(c[0][nb], a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
            mma_s8(c[1][nb], a[1][0], a[1][1], a[1][2], a[1][3], b.x, b.y);
        }
    } else {
        uint32_t a[2][4];
#pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
            uint32_t Lv[2][8];
#pragma unroll
            for (int r2 = 0; r2 < 2; ++r2) {
                const int i = 2 * hs + r2;
                const uint32_t R0 = comp(cur0, i), R1 = comp(cur1, i);
                const uint32_t A = __funnelshift_r(R0, R1, r);
                uint32_t F1 = A;
                if constexpr (!ONE) {
                    F1 = __funnelshift_r(A, R1 >> r, 4 * KB);
                }
                Lv[r2][0] = st1<KB, 0>(A, F1); Lv[r2][1] = st1<KB, 1>(A, F1); Lv[r2][2] = st1<KB, 2>(A, F1); Lv[r2][3] = st1<KB, 3>(A, F1);
                Lv[r2][4] = st1<KB, 4>(A, F1); Lv[r2][5] = st1<KB, 5>(A, F1); Lv[r2][6] = st1<KB, 6>(A, F1); Lv[r2][7] = st1<KB, 7>(A, F1);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int h8 = 0; h8 < 2; ++h8) {
                    const int j = (2 * u + h8) * 2;
                    a[u][2 * hs + h8] = pack4(Lv[0][j], Lv[0][j + 1], Lv[1][j], Lv[1][j + 1]);
                }
            }
        }
        const char * bg = bs + G * (NB * 8 * 32);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const uint2 b = *reinterpret_cast<const uint2 *>(bg + nb * 8 * 32);
            mma_s8(c[0][nb], a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
            mma_s8(c[1][nb], a[1][0], a[1][1], a[1][2], a[1][3], b.x, b.y);
        }
    }
}

// SPL (GGML_CUDA_AIT_MIDT_SPLIT, 9..32 tokens): split-K. blockIdx.z owns the K slices [S z / nz, S (z + 1) / nz) and writes its
// fp32 partial to plane z of Y ([nz][T][M]); k_ait_mmq_red adds the planes in z order. nz = 1 writes Y itself.
template <int KB, int NB, int PC = 0, int NC = 16, bool SPL = false, bool CK = false>  // CK: cand path (GGML_CUDA_LOWBIT_INK=0)
static __global__ void __launch_bounds__(256, 1) k_ait_mmq(const char * __restrict__ W, const int8_t * __restrict__ X,
        const float * __restrict__ SA, float * __restrict__ Y, const int M, const int K, const int T) {
    using namespace aitk;
    constexpr int TN = 8 * NB, BQ = 8 * KB, GB = 16 * BQ, CS = 2048 * KB + 64;
    constexpr int SLB = 16 * TN * 32;            // bytes of one staged slice
    constexpr int NV = SLB / 16 / 256;           // uint4 per thread per slice
    extern __shared__ uint4 ait_mq_smem[];
    char * sm = (char *) ait_mq_smem;            // [2 staged slices][AIT2P table]
    const int S = K / 512, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const char * tsm = sm + 2 * SLB;
    const uint32_t lo = plo<PC, NC>(lane);
    if constexpr (PC != 0) {
        pfill<PC, NC>((uint32_t *) (sm + 2 * SLB));
    }
    const int n0 = blockIdx.x * TN, rt = blockIdx.y * 8 + wid;
    const bool active = rt < M / 32;
    int ks0 = 0, ks1 = S;
    float * Yo = Y;
    if constexpr (SPL) {
        const int nz = (int) gridDim.z, z = (int) blockIdx.z;
        ks0 = (int) ((int64_t) S * z / nz);
        ks1 = (int) ((int64_t) S * (z + 1) / nz);
        Yo = Y + (int64_t) z * T * M;
    }

    // staging with cp.async (no registers held across the compute): element e = tid + 256 i -> group G = e / (2 TN),
    // token e % (2 TN) / 2, 16-byte half e % 2; tokens past T are zero-filled (src size 0).
    // When 256 % (2 * TN) != 0 (e.g. NB = 3, 5, 6, 7), keep the cp.async loop rolled so nvcc does not hoist
    // NV distinct 64-bit addresses + predicates across the ks loop (which spilled 8-40 B at NB = 6, 7).
    const uint32_t sm0 = (uint32_t) __cvta_generic_to_shared(sm);
    auto issue_slice = [&](int ks, int buf_i) {
        if constexpr (256 % (2 * TN) == 0 || CK) {  // CK: cand, always unrolled
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                const int e = threadIdx.x + 256 * i, G = e / (2 * TN), w = e - G * 2 * TN, n = n0 + (w >> 1);
                const int8_t * src = X + ((int64_t) (16 * ks + G) * T + (n < T ? n : 0)) * 32 + 16 * (w & 1);
                const uint32_t dst = sm0 + buf_i * SLB + 16 * e;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n < T ? 16 : 0));
            }
        } else {
#pragma unroll 1
            for (int i = 0; i < NV; ++i) {
                const int e = threadIdx.x + 256 * i, G = e / (2 * TN), w = e - G * 2 * TN, n = n0 + (w >> 1);
                const int8_t * src = X + ((int64_t) (16 * ks + G) * T + (n < T ? n : 0)) * 32 + 16 * (w & 1);
                const uint32_t dst = sm0 + buf_i * SLB + 16 * e;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n < T ? 16 : 0));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    issue_slice(ks0, ks0 & 1);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int wq = (lane * BQ) >> 5, r = (lane * BQ) & 31;
    const int off[2] = { 16 * (wq % BQ), 16 * ((wq + 1) % BQ) };
    const char * gp = W + ((int64_t) (active ? rt : 0) * S + ks0) * CS;
    uint4 buf[4][2];
    if (active) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            buf[d][0] = ldw16(gp + d * GB + off[0]);
            buf[d][1] = ldw16(gp + d * GB + off[1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
    float cf[2][NB][4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            cf[u][nb][0] = cf[u][nb][1] = cf[u][nb][2] = cf[u][nb][3] = 0.0f;
        }
    }
#pragma unroll 1
    for (int ks = ks0; ks < ks1; ++ks) {
        const bool more = ks + 1 < ks1;
        if (more) {
            issue_slice(ks + 1, (ks + 1) & 1);
        }
        if (active) {
            const char * bs = sm + (ks & 1) * SLB + g * 32 + q * 8;
            int c[2][NB][4];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    c[u][nb][0] = c[u][nb][1] = c[u][nb][2] = c[u][nb][3] = 0;
                }
            }
#pragma unroll
            for (int G4 = 0; G4 < 16; G4 += 4) {
                ait_group_mq<KB, NB, 0, PC, NC, CK>(buf, G4 + 0, G4 + 4 < 16 || more, gp, off, r, bs, c, tsm, lo);
                ait_group_mq<KB, NB, 1, PC, NC, CK>(buf, G4 + 1, G4 + 5 < 16 || more, gp, off, r, bs, c, tsm, lo);
                ait_group_mq<KB, NB, 2, PC, NC, CK>(buf, G4 + 2, G4 + 6 < 16 || more, gp, off, r, bs, c, tsm, lo);
                ait_group_mq<KB, NB, 3, PC, NC, CK>(buf, G4 + 3, G4 + 7 < 16 || more, gp, off, r, bs, c, tsm, lo);
            }
            float rs[2][2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned short * sb = (const unsigned short *) (W + ((int64_t) rt * S + (ks & ~1) + u) * CS + 2048 * KB);
                rs[u][0] = __half2float(__ushort_as_half(__ldg(sb + g)));
                rs[u][1] = __half2float(__ushort_as_half(__ldg(sb + g + 8)));
            }
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int na = n0 + nb * 8 + 2 * q;
                const float s0 = na < T ? __ldg(SA + (int64_t) na * S + ks) : 0.0f;
                const float s1 = na + 1 < T ? __ldg(SA + (int64_t) (na + 1) * S + ks) : 0.0f;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    cf[u][nb][0] += s0 * rs[u][0] * (float) c[u][nb][0]; cf[u][nb][1] += s1 * rs[u][0] * (float) c[u][nb][1];
                    cf[u][nb][2] += s0 * rs[u][1] * (float) c[u][nb][2]; cf[u][nb][3] += s1 * rs[u][1] * (float) c[u][nb][3];
                }
            }
            gp += CS;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    if (!active) {
        return;
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        const int na = n0 + nb * 8 + 2 * q;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int m0 = rt * 32 + 16 * u + g, m1 = m0 + 8;
            if (na < T)     { Yo[(int64_t) na * M + m0] = cf[u][nb][0];       Yo[(int64_t) na * M + m1] = cf[u][nb][2]; }
            if (na + 1 < T) { Yo[(int64_t) (na + 1) * M + m0] = cf[u][nb][1]; Yo[(int64_t) (na + 1) * M + m1] = cf[u][nb][3]; }
        }
    }
}

// AIT2P (PC != 0): the table after the two staged slices; TN 32: 32 + 64 KB, TN 64: 64 KB + the 8-copy u32 table (32 KB)
// GGML_CUDA_LOWBIT_INK=0: the cand kernel (CK = true), instantiated only where it differs (PC == 0 or a rolled staging loop)
template <int KB, int NB, int PC>
static constexpr bool ait_mmq_ck_differs() {
    return PC == 0 || 256 % (16 * NB) != 0;
}
template <int KB, int NB, int PC = 0, int NC = 16>
static void ait_mmq_launch(const char * W, const int8_t * xq, const float * sa, float * Y, int M, int K, int T, cudaStream_t stream) {
    constexpr int TN = 8 * NB, SMEM = 2 * 16 * TN * 32 + aitk::ptab_bytes<PC, NC>();
    static_assert(SMEM <= 99 * 1024, "smem");
    const dim3 grid((unsigned) ((T + TN - 1) / TN), (unsigned) ((M / 32 + 7) / 8)), block(256);
    if constexpr (ait_mmq_ck_differs<KB, NB, PC>()) {
        if (!ggml_cuda_lowbit_ink()) {
            CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmq<KB, NB, PC, NC, false, true>), SMEM);
            k_ait_mmq<KB, NB, PC, NC, false, true><<<grid, block, SMEM, stream>>>(W, xq, sa, Y, M, K, T);
            return;
        }
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmq<KB, NB, PC, NC>), SMEM);
    k_ait_mmq<KB, NB, PC, NC><<<grid, block, SMEM, stream>>>(W, xq, sa, Y, M, K, T);
}

// split-K reduce: Y[i] = P[0][i] + P[1][i] + ... in plane order (one fixed order per element, no atomics)
static __global__ void k_ait_mmq_red(const float * __restrict__ P, float * __restrict__ Y, const int64_t n, const int sp) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float a = P[i];
    for (int z = 1; z < sp; ++z) {
        a += P[(int64_t) z * n + i];
    }
    Y[i] = a;
}

// mid-T launch (9..32 tokens, or 9..64 with GGML_CUDA_AIT_MIDT_MAX_T=64; AIT2/3/4): token tile 8 NB >= T (one token tile)
// and sp K splits on blockIdx.z
template <int KB, int NB, bool CK>
static void ait_mmq_launch_midt_k(ggml_backend_cuda_context & ctx, const char * W, const int8_t * xq, const float * sa, float * Y,
        int M, int K, int T, int sp, cudaStream_t stream) {
    constexpr int TN = 8 * NB, SMEM = 2 * 16 * TN * 32;
    GGML_ASSERT(T <= TN && sp >= 1 && sp <= K / 512);
    CUDA_SET_SHARED_MEMORY_LIMIT((k_ait_mmq<KB, NB, 0, 16, true, CK>), SMEM);
    const unsigned gy = (unsigned) ((M / 32 + 7) / 8);
    const dim3 block(256);
    if (sp == 1) {
        k_ait_mmq<KB, NB, 0, 16, true, CK><<<dim3(1, gy, 1), block, SMEM, stream>>>(W, xq, sa, Y, M, K, T);
        return;
    }
    const int64_t n = (int64_t) T * M;
    ggml_cuda_pool_alloc<float> part(ctx.pool(ggml_cuda_get_device()), (size_t) (sp * n));
    k_ait_mmq<KB, NB, 0, 16, true, CK><<<dim3(1, gy, (unsigned) sp), block, SMEM, stream>>>(W, xq, sa, part.get(), M, K, T);
    k_ait_mmq_red<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(part.get(), Y, n, sp);
}
// GGML_CUDA_LOWBIT_INK=0: the cand kernel (CK = true; PC == 0 here, so it always differs)
template <int KB, int NB>
static void ait_mmq_launch_midt(ggml_backend_cuda_context & ctx, const char * W, const int8_t * xq, const float * sa, float * Y,
        int M, int K, int T, int sp, cudaStream_t stream) {
    if (!ggml_cuda_lowbit_ink()) {
        ait_mmq_launch_midt_k<KB, NB, true>(ctx, W, xq, sa, Y, M, K, T, sp, stream);
        return;
    }
    ait_mmq_launch_midt_k<KB, NB, false>(ctx, W, xq, sa, Y, M, K, T, sp, stream);
}

// GGML_CUDA_AIT_MMQ = token tile of the batch kernel: 64 (default; mmq1 2026-10-23: 512 tokens ait4 729 vs 1052 us at 32, ait2 651 vs 880) or 32; 0 = the reference path (reconstruct + SGEMM)
static bool ait_mmq(ggml_backend_cuda_context & ctx, const uint8_t * W, const float * X, float * Y, int64_t T, int M, int K, int k, int code) {
    static const int tn = ait_env_int("GGML_CUDA_AIT_MMQ", 64);
    if (tn != 32 && tn != 64) {
        return false;
    }
    if (T > 65535 * (int64_t) tn || (int64_t) T * (K / 512) > INT32_MAX) {
        return false;
    }
    const int id = ggml_cuda_get_device(), S = K / 512;
    cudaStream_t stream = ctx.stream();
    const char * w = (const char *) W;
    // FEWPORT port 2 (GGML_CUDA_AIT_CG=1): 9..24 tokens on the column-group register kernel instead of the mid-T tile below
    const int cg_det = ait_cg_plan(T, M, K, code);
    static const int midt = ait_env_int("GGML_CUDA_AIT_MIDT_SPLIT", 1);
    const bool use_midt_early = midt > 0 && code == 0 && T >= 9 && T <= 24;
    const int8_t * pre_xq = nullptr;
    const float  * pre_sa = nullptr;
    const bool pre_hit = (cg_det >= 0 || use_midt_early) && T >= 1 && T <= 24 &&
        ggml_cuda_ait_fuse_lookup(ctx, X, W, cg_det > 0 ? Y : nullptr, (int) T, M, K, k, &pre_xq, &pre_sa);
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(id));
    ggml_cuda_pool_alloc<float>  sa(ctx.pool(id));
    const int8_t * xq_p = pre_xq;
    const float  * sa_p = pre_sa;
    if (!pre_hit) {
        xq.alloc((size_t) T * K);
        sa.alloc((size_t) T * S);
        xq_p = xq.get();
        sa_p = sa.get();
        if (cg_det > 0) {
            k_ait_actq_t<true><<<(unsigned) (T * S), 64, 0, stream>>>(X, W, xq.get(), sa.get(), K, k, (int) T, Y, M);
        } else {
            k_ait_actq_t<false><<<(unsigned) (T * S), 64, 0, stream>>>(X, W, xq.get(), sa.get(), K, k, (int) T);
        }
    }
    if (cg_det >= 0) {
        ait_cg_run(ctx, w, xq_p, sa_p, Y, (int) T, M, K, k, cg_det);
        return true;
    }
    // GGML_CUDA_AIT_MIDT_SPLIT (default 1 = on; 0 = off): 9..64 tokens (9..32 with GGML_CUDA_AIT_MIDT_MAX_T=32) of AIT2/3/4 run on a
    // token tile that just covers T, with K
    // split over CTAs when the row tiles alone leave SMs idle (ffn_down: 20 CTAs on 82 SMs). 1 = splits from the SM count,
    // n >= 2 = n splits; both are clamped to [1, min(8, S/2)]. Differs from off by float summation order only when splits > 1;
    // repeats are bitwise equal.
    // GGML_CUDA_AIT_MIDT_MAX_T (default 64, MIDT64, Jake 2026-11-14; 32 or 0 = kill switch, the old 9..32 range): upper row
    // count of the mid-T path. 33..64 rows take a token tile of 8 * ceil(T / 8) (NB 5..8, smem <= 64 KB like the 64-token
    // tile) with the same split rule, instead of the unsplit 64-token tile. 9..32 rows are unchanged (same NB, same
    // instances). Any other value is rejected (abort) so a typo cannot pass as a measured arm.
    static const int midt_max = [] {
        const char * e = getenv("GGML_CUDA_AIT_MIDT_MAX_T");
        if (e == nullptr || *e == '\0') {
            return 64;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        GGML_ASSERT(*end == '\0' && (v == 0 || v == 32 || v == 64) && "GGML_CUDA_AIT_MIDT_MAX_T must be 0, 32 or 64");
        return v == 0 ? 32 : (int) v;
    }();
    if (midt > 0 && code == 0 && T >= 9 && T <= midt_max) {
        const int ctas = (M / 32 + 7) / 8;
        int sp = midt > 1 ? midt : ggml_cuda_midt_splits(ctas, ggml_cuda_info().devices[id].nsm, std::min(8, S / 2));
        sp = std::max(1, std::min(sp, std::min(8, S / 2)));
        const int nb = T <= 16 ? 2 : (int) ((T + 7) / 8), t = (int) T;
        switch (k * 16 + nb) {
            case 2 * 16 + 2: ait_mmq_launch_midt<2, 2>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 3: ait_mmq_launch_midt<2, 3>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 4: ait_mmq_launch_midt<2, 4>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 5: ait_mmq_launch_midt<2, 5>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 6: ait_mmq_launch_midt<2, 6>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 7: ait_mmq_launch_midt<2, 7>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 2 * 16 + 8: ait_mmq_launch_midt<2, 8>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 2: ait_mmq_launch_midt<3, 2>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 3: ait_mmq_launch_midt<3, 3>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 4: ait_mmq_launch_midt<3, 4>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 5: ait_mmq_launch_midt<3, 5>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 6: ait_mmq_launch_midt<3, 6>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 7: ait_mmq_launch_midt<3, 7>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 3 * 16 + 8: ait_mmq_launch_midt<3, 8>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 2: ait_mmq_launch_midt<4, 2>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 3: ait_mmq_launch_midt<4, 3>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 4: ait_mmq_launch_midt<4, 4>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 5: ait_mmq_launch_midt<4, 5>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 6: ait_mmq_launch_midt<4, 6>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            case 4 * 16 + 7: ait_mmq_launch_midt<4, 7>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
            default:         ait_mmq_launch_midt<4, 8>(ctx, w, xq_p, sa_p, Y, M, K, t, sp, stream); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (code == 0 && ggml_cuda_ait_pf_do_try(ctx, w, xq.get(), sa.get(), Y, T, M, K, k, code)) {
        return true;
    }
    // GGML_CUDA_AIT_MMQ_FIT (default 1 = on, Jake 2026-11-14; 0 = off), AIT2P (code 1) only: 9..16 tokens run a 16-token tile, 17..32 a 32-token tile
    // (1..8 tokens never reach here; ait_fast takes them). Token columns are independent (exact int32 per slice, the same float
    // order per token), so the output is the same bits as the wide tile (MERGE2 m2-amp2pid: llama-perplexity log-probs
    // byte-identical FIT on/off at -ub 12/16/24/32 on the 8 GB file). AIT2/3/4 (code 0) at 9..64 tokens (9..32 with
    // GGML_CUDA_AIT_MIDT_MAX_T=32) take the mid-T path above;
    // with GGML_CUDA_AIT_MIDT_SPLIT=0 they fall back to the wide tile (GGML_CUDA_AIT_MMQ), not to FIT.
    static const bool fit = [] { // read only in the code == 1 (AIT2P) branch below
        const char * e = getenv("GGML_CUDA_AIT_MMQ_FIT");
        if (e == nullptr || *e == '\0' || strcmp(e, "1") == 0) {
            return true;
        }
        if (strcmp(e, "0") == 0) {
            return false;
        }
        GGML_LOG_WARN("ait_mmq: GGML_CUDA_AIT_MMQ_FIT=\"%s\" is not 0 or 1: FIT stays on (the default)\n", e);
        return true;
    }();
#define AIT_MMQ_GO(...) ait_mmq_launch<__VA_ARGS__>(w, xq.get(), sa.get(), Y, M, K, (int) T, stream)
    if (code == 1) {
        const int nb = fit && T >= 9 && T <= 16 ? 2 : fit && T >= 9 && T <= 32 ? 4 : tn / 8;
        if (nb == 8)               { AIT_MMQ_GO(2, 8, 1, 8); }
        else if (ait_plds() == 2)  { if (nb == 4) { AIT_MMQ_GO(2, 4, 2); }     else { AIT_MMQ_GO(2, 2, 2); } }
        else                       { if (nb == 4) { AIT_MMQ_GO(2, 4, 1, 16); } else { AIT_MMQ_GO(2, 2, 1, 16); } }
    } else if (tn == 32) {
        switch (k) {
            case 2:  AIT_MMQ_GO(2, 4); break;
            case 3:  AIT_MMQ_GO(3, 4); break;
            default: AIT_MMQ_GO(4, 4); break;
        }
    } else {
        switch (k) {
            case 2:  AIT_MMQ_GO(2, 8); break;
            case 3:  AIT_MMQ_GO(3, 8); break;
            default: AIT_MMQ_GO(4, 8); break;
        }
    }
#undef AIT_MMQ_GO
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ait_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    return op->op == GGML_OP_MUL_MAT && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           a->ne[0] % 1024 == 0 && a->ne[1] % 32 == 0 && a->ne[1] >= 1024 && a->ne[2] == 1 && a->ne[3] == 1 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op);
}

// [U3-FP16] GGML_CUDA_AIT_F16SLAB (opt-in, default 0): dense AITk prompt matmuls of at least
// GGML_CUDA_AIT_F16SLAB_MIN_N tokens (default 1024) run on fp16 tensor cores through cuBLAS instead of the int8 batch
// kernels: the reference path's rotated-basis reconstruct and activation pass (same int8 round trip unless
// GGML_CUDA_AIT_EXACT=1), both rounded to fp16, in row slabs of GGML_CUDA_AIT_F16SLAB_MIB (default 256, as f32).
//   1 = FP32 accumulate, f32 output straight into dst (for cards whose FP32-accumulate tensor rate is full)
//   2 = FP16 accumulate into an fp16 [T][M] buffer, converted once at the end (stock cards; fp16 sums can round more)
// Not bitwise equal to the int8 kernels (fp16 rounding of weights and activations, other sum order). Temporaries come
// from the pool: one f32 slab + its fp16 copy, fp16 activations T*K, a 512-token f32 activation scratch.
static std::atomic<uint64_t> g_ait_f16slab_fires{0};
extern "C" GGML_BACKEND_API uint64_t ggml_cuda_ait_f16slab_fire_count(void) {
    return g_ait_f16slab_fires.load(std::memory_order_relaxed);
}
static int ait_f16slab_mode(const int64_t T) {
    static const int mode  = ait_env_int("GGML_CUDA_AIT_F16SLAB", 0);
    static const int min_n = ait_env_int("GGML_CUDA_AIT_F16SLAB_MIN_N", 1024);
    return (mode == 1 || mode == 2) && T >= std::max(min_n, 1) ? mode : 0;
}
static void ait_f16slab(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const float * X, float * Y,
                        const int64_t M, const int64_t T, const int64_t K, const int k, const int code, const int mode,
                        const bool emul) {
    static const int slice = ait_env_int("GGML_CUDA_AIT_ASLICE", 512);
    static const int mib   = ait_env_int("GGML_CUDA_AIT_F16SLAB_MIB", 256);
    GGML_ASSERT(slice == 512 || slice == 256);
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const uint8_t * base = (const uint8_t *) src0->data;
    const int64_t row_bytes = (int64_t) ggml_row_size(src0->type, K);
    GGML_ASSERT(row_bytes == (int64_t) src0->nb[1]);

    int64_t rows = ((int64_t) std::max(mib, 1) << 20) / (K * (int64_t) sizeof(float)) / 32 * 32;
    rows = std::max<int64_t>(32, std::min<int64_t>(rows, std::min<int64_t>(M, (int64_t) 65535 * 32)));
    const int64_t tb = std::min<int64_t>(T, 512);   // tokens per activation scratch piece

    ggml_cuda_pool_alloc<float> w(ctx.pool(id), (size_t) (rows * K));
    ggml_cuda_pool_alloc<half>  wh(ctx.pool(id), (size_t) (rows * K));
    ggml_cuda_pool_alloc<float> xe(ctx.pool(id), (size_t) (tb * K));
    ggml_cuda_pool_alloc<half>  xh(ctx.pool(id), (size_t) (T * K));
    ggml_cuda_pool_alloc<float> cs(ctx.pool(id), (size_t) K);
    ggml_cuda_pool_alloc<half>  yh(ctx.pool(id));
    if (mode == 2) {
        yh.alloc((size_t) (M * T));
    }
    const to_fp16_cuda_t to_h = ggml_get_to_fp16_cuda(GGML_TYPE_F32);

    // col scales from the whole tensor (rows 0..1023 hold every column once), then activations piece by piece
    k_ait_cols<<<(unsigned) ((K + 255) / 256), 256, 0, stream>>>(base, cs.get(), K, k);
    for (int64_t r0 = 0; r0 < T; r0 += tb) {
        const unsigned nr = (unsigned) std::min<int64_t>(tb, T - r0);
        if (slice == 512) {
            k_ait_act<512><<<dim3((unsigned) (K / 256), nr), 32, 0, stream>>>(X + r0 * K, cs.get(), xe.get(), K, emul);
        } else {
            k_ait_act<256><<<dim3((unsigned) (K / 256), nr), 32, 0, stream>>>(X + r0 * K, cs.get(), xe.get(), K, emul);
        }
        to_h(xe.get(), xh.get() + r0 * K, (int64_t) nr * K, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const float alpha_f = 1.0f, beta_f = 0.0f;
    const half  alpha_h = 1.0f, beta_h = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    for (int64_t m0 = 0; m0 < M; m0 += rows) {
        const int64_t mm = std::min<int64_t>(rows, M - m0);
        k_ait_reconstruct<<<dim3((unsigned) (K / 512), (unsigned) (mm / 32)), 256, 0, stream>>>(base + m0 * row_bytes, w.get(), K, k, code);
        to_h(w.get(), wh.get(), mm * K, stream);
        // C (mm x T) at row m0 of the column-major M x T result: ldc = M
        if (mode == 2) {
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, (int) mm, (int) T, (int) K,
                                      &alpha_h, wh.get(), CUDA_R_16F, (int) K, xh.get(), CUDA_R_16F, (int) K,
                                      &beta_h, yh.get() + m0, CUDA_R_16F, (int) M,
                                      CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, (int) mm, (int) T, (int) K,
                                      &alpha_f, wh.get(), CUDA_R_16F, (int) K, xh.get(), CUDA_R_16F, (int) K,
                                      &beta_f, Y + m0, CUDA_R_32F, (int) M,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    if (mode == 2) {
        ggml_get_to_fp32_cuda(GGML_TYPE_F16)(yh.get(), Y, M * T, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    if (g_ait_f16slab_fires.fetch_add(1, std::memory_order_relaxed) == 0) {
        // printed at the first real launch (never at graph build or reserve)
        fprintf(stderr, "AITF16SLAB ENGAGED mode=%d first launch M=%lld K=%lld T=%lld rate=%d slab_rows=%lld emul=%d\n",
                mode, (long long) M, (long long) K, (long long) T, k, (long long) rows, emul ? 1 : 0);
    }
}

void ggml_cuda_mul_mat_ait(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int k = ggml_ait_rate(src0->type), code = ggml_ait_code(src0->type);
    GGML_ASSERT(k >= 2 && k <= 4 && (code == 0 || (code == 1 && k == 2)));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    const int64_t K = src0->ne[0], M = src0->ne[1];
    GGML_ASSERT(K % 1024 == 0 && M % 32 == 0 && M >= 1024 && src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(src1->ne[0] == K && dst->ne[0] == M);
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T == 0) {
        return;
    }
    GGML_ASSERT(M <= INT32_MAX && T <= INT32_MAX && K <= INT32_MAX);
    static const bool exact = ait_env_int("GGML_CUDA_AIT_EXACT", 0) != 0;
    static const bool ref   = ait_env_int("GGML_CUDA_AIT_REF", 0) != 0;
    if (const int f16 = ref ? 0 : ait_f16slab_mode(T)) {   // [U3-FP16] opt-in fp16 tensor-core slabs for prompt batches
        ait_f16slab(ctx, src0, (const float *) src1->data, (float *) dst->data, M, T, K, k, code, f16, !exact);
        GGML_CUDA_PATH_FAM("ait-f16slab", "mul_mat", src0, T);
        return;
    }
    if (!exact && !ref && ait_fast(ctx, (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data, T, (int) M, (int) K, k, code)) {
        GGML_CUDA_PATH_FAM("ait-fast", "mul_mat", src0, T);
        return;
    }
    if (!exact && !ref && ait_mmq(ctx, (const uint8_t *) src0->data, (const float *) src1->data, (float *) dst->data, T, (int) M, (int) K, k, code)) {
        GGML_CUDA_PATH_FAM("ait-mmq", "mul_mat", src0, T);
        return;
    }
    ggml_cuda_path_log(exact ? "ait-ref-exact" : "ait-ref", src0, T);   // KLM-TYPECOV (GGML_CUDA_PATH_LOG=1): reconstruct + cuBLAS Sgemm
    static const int  slice = ait_env_int("GGML_CUDA_AIT_ASLICE", 512);
    static const int  mib   = ait_env_int("GGML_CUDA_AIT_SLAB_MIB", 256);
    GGML_ASSERT(slice == 512 || slice == 256);

    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const uint8_t * base = (const uint8_t *) src0->data;
    const int64_t row_bytes = (int64_t) ggml_row_size(src0->type, K);
    GGML_ASSERT(row_bytes == (int64_t) src0->nb[1]);

    int64_t rows = ((int64_t) mib << 20) / (K * (int64_t) sizeof(float)) / 32 * 32;
    rows = std::max<int64_t>(32, std::min<int64_t>(rows, std::min<int64_t>(M, (int64_t) 65535 * 32)));

    ggml_cuda_pool_alloc<float> w(ctx.pool(id), (size_t) (rows * K));
    ggml_cuda_pool_alloc<float> xe(ctx.pool(id), (size_t) (T * K));
    ggml_cuda_pool_alloc<float> cs(ctx.pool(id), (size_t) K);

    // col scales from the whole tensor (rows 0..1023 hold every column once)
    k_ait_cols<<<(unsigned) ((K + 255) / 256), 256, 0, stream>>>(base, cs.get(), K, k);
    const float * X = (const float *) src1->data;
    for (int64_t r0 = 0; r0 < T; r0 += 65535) {
        const unsigned nr = (unsigned) std::min<int64_t>(65535, T - r0);
        if (slice == 512) {
            k_ait_act<512><<<dim3((unsigned) (K / 256), nr), 32, 0, stream>>>(X + r0 * K, cs.get(), xe.get() + r0 * K, K, !exact);
        } else {
            k_ait_act<256><<<dim3((unsigned) (K / 256), nr), 32, 0, stream>>>(X + r0 * K, cs.get(), xe.get() + r0 * K, K, !exact);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    float * Y = (float *) dst->data;
    for (int64_t m0 = 0; m0 < M; m0 += rows) {
        const int64_t mm = std::min<int64_t>(rows, M - m0);
        k_ait_reconstruct<<<dim3((unsigned) (K / 512), (unsigned) (mm / 32)), 256, 0, stream>>>(base + m0 * row_bytes, w.get(), K, k, code);
        CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, (int) mm, (int) T, (int) K,
                                 &alpha, w.get(), (int) K, xe.get(), (int) K, &beta, Y + m0, (int) M));
    }
    CUDA_CHECK(cudaGetLastError());
}

int ggml_cuda_ait_mmv_dispatch_warps(int device, int M, int K, int T, int k, int code) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || T < 1 || T > 8 ||
        M < 1024 || (M % 32) != 0 || K <= 0 || (K % 1024) != 0 ||
        k < 2 || k > 4 || (code != 0 && !(code == 1 && k == 2))) {
        return 0;
    }
    static const bool exact = ait_env_int("GGML_CUDA_AIT_EXACT", 0) != 0;
    static const bool ref   = ait_env_int("GGML_CUDA_AIT_REF", 0) != 0;
    if (exact || ref || ait_f16slab_mode(T) != 0 || ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return 0;
    }
    const int nsm = ggml_cuda_info().devices[device].nsm;
    if (nsm <= 0) {
        return 0;
    }
    static const int warps = std::max(1, std::min(16, ait_env_int("GGML_CUDA_AIT_WARPS", 12)));
    const ait_fast_plan plan = ait_fast_select_plan(nsm, M, K, T, k, code, warps);
    if (plan.row_owned_act || plan.use_v8) {
        return 0;
    }
    return plan.total_warps;
}
