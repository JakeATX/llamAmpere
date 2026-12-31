#pragma once

// Shared Ampere+ (sm_80 / sm_86) device primitives for GGML_TYPE_S4G64.
// Designed for zero duplication: included directly by production kernels and the G2 verification suite.

#include "ggml-s4g64-impl.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Maximum K for single-launch T=1 inline D*H64 + A8 SMEM staging (8192 B xq + 512 B xs + 512 B red = 9.2 KB).
#define S4G64_INLINE_MAX_K 8192

struct __align__(16) S4g64SmemUnit {
    uint16_t d[16];     // 32 B: IEEE FP16 per-row scales for rows 0..15
    uint32_t q[4][32];  // 512 B: IMMA.16864 A-fragment words [a0][a1][a2][a3] in pi order
};
static_assert(sizeof(S4g64SmemUnit) == S4G64_UNIT_BYTES, "S4g64SmemUnit must be 544 bytes");

// =================================================================================================
// Host+Device Partitioning, Swizzle, and SMEM Sizing Helpers (directly unit-testable on CPU)
// =================================================================================================

// Balanced floor/remainder K-unit partition across split_k splits.
// Guarantees every split has >= 1 unit whenever 1 <= split_k <= n_units (zero empty splits).
static __host__ __device__ __forceinline__ void s4g64_splitk_range(
        int   n_units,
        int   split_k,
        int   sk_idx,
        int & u_start,
        int & u_end) {
    if (n_units <= 0 || sk_idx < 0) {
        u_start = 0;
        u_end   = 0;
        return;
    }
    if (split_k <= 1) {
        u_start = (sk_idx == 0) ? 0 : n_units;
        u_end   = n_units;
        return;
    }
    const int base = n_units / split_k;
    const int rem  = n_units % split_k;
    const int s0   = sk_idx * base + (sk_idx < rem ? sk_idx : rem);
    const int s1   = s0 + base + (sk_idx < rem ? 1 : 0);
    u_start = (s0 < n_units) ? s0 : n_units;
    u_end   = (s1 < n_units) ? s1 : n_units;
}

// Compute effective Split-K factor for dense small-M decode.
// Always returns a value in [1, max(1, nu)] so s4g64_splitk_range never leaves an empty split.
static inline int s4g64_choose_split_k(int nu, int grid_m, int nsm, int sk_ov) {
    if (nu <= 1 || grid_m <= 0) {
        return 1;
    }
    int split_k = 1;
    if (sk_ov >= 1) {
        split_k = sk_ov;
        if (split_k > 8) split_k = 8;
        if (split_k > nu) split_k = nu;
    } else if (sk_ov != 0 && nu >= 8 && nsm > 0 && grid_m < 2 * nsm) {
        const int target = 2 * nsm;
        split_k = (target + grid_m - 1) / grid_m;
        const int cap = (nu / 4 < 8) ? (nu / 4 > 1 ? nu / 4 : 1) : 8;
        if (split_k > cap) split_k = cap;
        if (split_k < 1)   split_k = 1;
    }
    if (split_k > nu) split_k = nu;
    if (split_k < 1)  split_k = 1;
    return split_k;
}

// Computes 2D L2-aware CTA strip height group_m (M-tiles per N-sweep strip) calibrated for Ampere
// 6 MB L2 / 82 SMs. Returns 0 when swizzling is a no-op.
static inline int s4g64_l2_swizzle_group_m(
        int     grid_m,
        int     grid_n,
        int64_t w_tile_bytes,
        int64_t x_tile_bytes,
        int     nsm      = 82,
        int64_t l2_bytes = 6LL * 1024 * 1024) {
    if (grid_m <= 1 || grid_n <= 1) {
        return 0;
    }
    if ((int64_t) grid_m * (int64_t) grid_n > 0x7FFFFFFFLL) {
        return 0;
    }
    if (nsm <= 0) {
        nsm = 82;
    }
    if (l2_bytes <= 0) {
        l2_bytes = 6LL * 1024 * 1024;
    }
    const double ratio = (w_tile_bytes > 0) ? (double) x_tile_bytes / (double) w_tile_bytes : 1.0;
    double w_frac = 0.50 - 0.10 * (ratio < 1.0 ? 0.0 : (ratio > 3.5 ? 2.5 : (ratio - 1.0)));
    if (w_frac < 0.25) w_frac = 0.25;
    if (w_frac > 0.50) w_frac = 0.50;
    const int64_t w_budget = (int64_t) ((double) l2_bytes * w_frac);

    int g_l2 = (w_tile_bytes > 0) ? (int) (w_budget / w_tile_bytes) : 8;
    if (g_l2 < 2) {
        g_l2 = 2;
    }
    const int g_sm  = (nsm + grid_n - 1) / grid_n;
    const int g_cap = (w_tile_bytes > 0 && w_tile_bytes <= 131072) ? 16 : 8;
    int g = g_l2;
    if (g > g_sm && g_sm >= 4) {
        g = g_sm;
    }
    if (g > g_cap) {
        g = g_cap;
    }
    if (g > grid_m) {
        g = grid_m;
    }
    if (g < 2) {
        g = 2;
    }
    return (g >= grid_m) ? 0 : g;
}

// Bijective 2D CTA swizzle over [0, grid_m) x [0, grid_n) in linear launch order (X fastest).
static __host__ __device__ __forceinline__ void s4g64_l2_swizzle_2d(
        int   bx,
        int   by,
        int   grid_m,
        int   grid_n,
        int   group_m,
        int & m_tile,
        int & n_tile) {
    if (group_m > 0 && group_m < grid_m && grid_n > 1) {
        const uint32_t u_gm       = (uint32_t) grid_m;
        const uint32_t u_gn       = (uint32_t) grid_n;
        const uint32_t u_grp      = (uint32_t) group_m;
        const uint32_t lin        = (uint32_t) by * u_gm + (uint32_t) bx;
        const uint32_t group_size = u_grp * u_gn;
        const uint32_t group_id   = lin / group_size;
        const uint32_t first_m    = group_id * u_grp;
        const uint32_t rem_m      = u_gm - first_m;
        const uint32_t cur_gm     = (u_grp < rem_m) ? u_grp : rem_m;
        const uint32_t in_group   = lin - group_id * group_size;
        m_tile = (int) (first_m + (in_group % cur_gm));
        n_tile = (int) (in_group / cur_gm);
    } else {
        m_tile = bx;
        n_tile = by;
    }
}

// Dynamic SMEM bytes for k_s4g64_gemv_t1_inline:
//   [0 .. NW*16*4)                      : float  s_red[NW][16]  (16-byte aligned)
//   [NW*64 .. NW*64 + xs_pad*4)         : float  s_xs[nu]       (16-byte padded)
//   [NW*64 + xs_pad*4 .. + K)           : int8_t s_xq[K]        (16-byte aligned)
static __host__ __device__ __forceinline__ size_t s4g64_inline_smem_bytes(int nw, int K) {
    const int nu     = K >> 6;
    const int xs_pad = (nu + 3) & ~3;
    return (size_t) nw * 16u * sizeof(float) + (size_t) xs_pad * sizeof(float) + (size_t) K;
}

static __device__ __forceinline__ uint64_t s4g64_l2_evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ int s4g64_dp4a(uint32_t a, uint32_t b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a((int) a, (int) b, c);
#else
    int sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = (int8_t) ((a >> (8 * i)) & 0xFFu);
        const int8_t sb = (int8_t) ((b >> (8 * i)) & 0xFFu);
        sum += (int) sa * (int) sb;
    }
    return sum;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ uint4 s4g64_ldg_u4_stream(const uint4 * ptr, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EF) {
        uint4 v;
#if CUDART_VERSION >= 11040
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(policy));
#else
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(policy));
#endif
        return v;
    }
#endif
    (void) policy;
    return __ldg(ptr);
}

template <bool L2_EF>
static __device__ __forceinline__ uint16_t s4g64_ldg_u16_stream(const uint16_t * ptr, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EF) {
        uint16_t v;
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
            : "=h"(v)
            : "l"(ptr), "l"(policy));
        return v;
    }
#endif
    (void) policy;
    return __ldg(ptr);
}

template <bool L2_EF, bool PREFETCH_256B>
static __device__ __forceinline__ void s4g64_cp_async16_stream_addr(
        uint32_t     dst_smem_addr,
        const void * src_gmem,
        uint64_t     policy) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EF && PREFETCH_256B) {
#if CUDART_VERSION >= 11040
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
#else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
#else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#endif
    } else if constexpr (L2_EF) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
#else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
    } else {
        (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
    }
#else
    (void) policy;
    *(uint4 *) (uintptr_t) dst_smem_addr = *(const uint4 *) src_gmem;
#endif
}

template <bool L2_EF>
static __device__ __forceinline__ void s4g64_warp_cp_async_unit_stream(
        S4g64SmemUnit * dst_smem,
        const void *    src_unit,
        int             lane,
        uint64_t        policy) {
    const uint4 * src16 = (const uint4 *) src_unit;
    uint4 *       dst16 = (uint4 *) dst_smem;
    if (lane < 2) {
        const uint32_t da = (uint32_t) __cvta_generic_to_shared(dst16 + lane);
        s4g64_cp_async16_stream_addr<L2_EF, false>(da, src16 + lane, policy);
    }
    const uint32_t qa = (uint32_t) __cvta_generic_to_shared(dst16 + 2 + lane);
    s4g64_cp_async16_stream_addr<L2_EF, true>(qa, src16 + 2 + lane, policy);
}

static __device__ __forceinline__ void s4g64_cp_async16_l2(
        void *       dst_smem,
        const void * src_gmem,
        uint64_t     policy,
        bool         pred = true) {
#if __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = (uint32_t) __cvta_generic_to_shared(dst_smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "}\n"
        :
        : "r"(dst_addr), "l"(src_gmem), "r"((int) pred));
#else
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %3, 0;\n"
        "  @p cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        "}\n"
        :
        : "r"(dst_addr), "l"(src_gmem), "l"(policy), "r"((int) pred));
#endif
#else
    (void) policy;
    if (pred) {
        *(uint4 *) dst_smem = *(const uint4 *) src_gmem;
    }
#endif
}

static __device__ __forceinline__ void s4g64_cp_async16(void * dst_smem, const void * src_gmem, bool pred = true) {
#if __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = (uint32_t) __cvta_generic_to_shared(dst_smem);
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.u32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "}\n"
        :
        : "r"(dst_addr), "l"(src_gmem), "r"((int) pred));
#else
    if (pred) {
        *(uint4 *) dst_smem = *(const uint4 *) src_gmem;
    }
#endif
}

static __device__ __forceinline__ void s4g64_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void s4g64_cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Cooperative single-warp cp.async.cg.16 loader for one 544 B unit (34 x 16 B chunks) with L2::evict_first.
// Both dst_smem and src_unit must be 16-byte aligned.
static __device__ __forceinline__ void s4g64_warp_cp_async_unit_l2(
        S4g64SmemUnit * dst_smem,
        const void *    src_unit,
        int             lane,
        uint64_t        policy) {
    const uint4 * src16 = (const uint4 *) src_unit;
    uint4 *       dst16 = (uint4 *) dst_smem;
    s4g64_cp_async16_l2(dst16 + lane, src16 + lane, policy, lane < 2);
    s4g64_cp_async16_l2(dst16 + 2 + lane, src16 + 2 + lane, policy, true);
}

static __device__ __forceinline__ void s4g64_warp_cp_async_unit(
        S4g64SmemUnit * dst_smem,
        const void *    src_unit,
        int             lane) {
    const uint4 * src16 = (const uint4 *) src_unit;
    uint4 *       dst16 = (uint4 *) dst_smem;
    s4g64_cp_async16(dst16 + lane, src16 + lane, lane < 2);
    s4g64_cp_async16(dst16 + 2 + lane, src16 + 2 + lane, true);
}

static __device__ __forceinline__ void s4g64_ldmatrix_x4(uint32_t (&r)[4], const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
#else
    (void) smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

static __device__ __forceinline__ void s4g64_ldmatrix_x2(uint32_t (&r)[2], const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(s));
#else
    (void) smem_ptr;
    r[0] = r[1] = 0;
#endif
}

static __device__ __forceinline__ void s4g64_cp_async16_l2_addr(uint32_t dst_smem_addr, const void * src_gmem, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
#else
    (void) policy;
    *(uint4 *) (uintptr_t) dst_smem_addr = *(const uint4 *) src_gmem;
#endif
}

// Bank-conflict-free XOR swizzle for 64-byte token rows in S4G64 prefill SMEM (X_STRIDE=64).
// Maps logical 16-byte chunk c16 in {0..3} to physical chunk c16 ^ ((tok >> 1) & 3).
// Every aligned 8-token group accesses all 32 SMEM banks exactly once per ldmatrix.x4 phase.
static __host__ __device__ __forceinline__ int s4g64_pf_xq_c16_swiz(int tok, int c16) {
    return c16 ^ ((tok >> 1) & 3);
}

static __device__ __forceinline__ void s4g64_cp_async16_addr(uint32_t dst_smem_addr, const void * src_gmem) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_smem_addr), "l"(src_gmem) : "memory");
#else
    *(uint4 *) (uintptr_t) dst_smem_addr = *(const uint4 *) src_gmem;
#endif
}

// Predicated-size async 16 B copy (src_bytes must be 0 or 16; 0 zero-fills SMEM without dereferencing src_gmem).
static __device__ __forceinline__ void s4g64_cp_async16_src_addr(uint32_t dst_smem_addr, const void * src_gmem, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem_addr), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
    *(uint4 *) (uintptr_t) dst_smem_addr = src_bytes ? *(const uint4 *) src_gmem : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Predicated-size async 4 B copy (src_bytes must be 0 or 4; 0 zero-fills SMEM without dereferencing src_gmem).
static __device__ __forceinline__ void s4g64_cp_async4_ca_addr(uint32_t dst_smem_addr, const void * src_gmem, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(dst_smem_addr), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
    *(uint32_t *) (uintptr_t) dst_smem_addr = src_bytes ? *(const uint32_t *) src_gmem : 0u;
#endif
}

static __device__ __forceinline__ void s4g64_ldmatrix_x4_addr(uint32_t (&r)[4], uint32_t smem_addr) {
#if __CUDA_ARCH__ >= 750
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr));
#else
    (void) smem_addr;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

// 7-op bit-parallel signed INT4 -> packed INT8 unpacker for IMMA.16832.S8.
// Even nibbles [n0,n2,n4,n6] -> s8_even; odd nibbles [n1,n3,n5,n7] -> s8_odd.
// Preserves exact sign in [-8, +7] with zero borrow/carry across bytes for all 2^32 words.
static __device__ __forceinline__ void s4g64_unpack_s4_to_s8(
        uint32_t   w,
        uint32_t & s8_even,
        uint32_t & s8_odd) {
    const uint32_t e_low = w & 0x0F0F0F0Fu;
    const uint32_t e_sgn = w & 0x08080808u;
    s8_even = e_low + (e_sgn * 0x1Eu);

    const uint32_t w_odd = w >> 4;
    const uint32_t o_low = w_odd & 0x0F0F0F0Fu;
    const uint32_t o_sgn = w_odd & 0x08080808u;
    s8_odd = o_low + (o_sgn * 0x1Eu);
}

// Exact signed INT4 -> packed half2 integer values [-8.0, +7.0] using 0x6400 magic bias + __byte_perm + __hadd2(-1032).
// Zero precision loss for all 2^32 possible uint32_t inputs.
static __device__ __forceinline__ void s4g64_unpack_s4_to_f16_q(
        uint32_t   w,
        uint32_t & e01_h2,
        uint32_t & e23_h2,
        uint32_t & o01_h2,
        uint32_t & o23_h2) {
    const uint32_t u  = w ^ 0x88888888u;
    const uint32_t ue = u & 0x0F0F0F0Fu;
    const uint32_t uo = (u >> 4) & 0x0F0F0F0Fu;
    const uint32_t b64 = 0x64646464u;
    const half2 m1032 = make_half2(__ushort_as_half((unsigned short) 0xE408u), __ushort_as_half((unsigned short) 0xE408u));

    const uint32_t e01_raw = __byte_perm(ue, b64, 0x4140u);
    const uint32_t e23_raw = __byte_perm(ue, b64, 0x4342u);
    const uint32_t o01_raw = __byte_perm(uo, b64, 0x4140u);
    const uint32_t o23_raw = __byte_perm(uo, b64, 0x4342u);

    const half2 h_e01 = __hadd2(*reinterpret_cast<const half2 *>(&e01_raw), m1032);
    const half2 h_e23 = __hadd2(*reinterpret_cast<const half2 *>(&e23_raw), m1032);
    const half2 h_o01 = __hadd2(*reinterpret_cast<const half2 *>(&o01_raw), m1032);
    const half2 h_o23 = __hadd2(*reinterpret_cast<const half2 *>(&o23_raw), m1032);

    e01_h2 = *reinterpret_cast<const uint32_t *>(&h_e01);
    e23_h2 = *reinterpret_cast<const uint32_t *>(&h_e23);
    o01_h2 = *reinterpret_cast<const uint32_t *>(&h_o01);
    o23_h2 = *reinterpret_cast<const uint32_t *>(&h_o23);
}

static __device__ __forceinline__ void s4g64_unpack_s4_to_f16_scaled(
        uint32_t   w,
        uint16_t   d_fp16,
        uint32_t & e01_h2,
        uint32_t & e23_h2,
        uint32_t & o01_h2,
        uint32_t & o23_h2) {
    s4g64_unpack_s4_to_f16_q(w, e01_h2, e23_h2, o01_h2, o23_h2);
    const half  dh  = __ushort_as_half(d_fp16);
    const half2 dh2 = __half2half2(dh);
    const half2 se01 = __hmul2(*reinterpret_cast<const half2 *>(&e01_h2), dh2);
    const half2 se23 = __hmul2(*reinterpret_cast<const half2 *>(&e23_h2), dh2);
    const half2 so01 = __hmul2(*reinterpret_cast<const half2 *>(&o01_h2), dh2);
    const half2 so23 = __hmul2(*reinterpret_cast<const half2 *>(&o23_h2), dh2);
    e01_h2 = *reinterpret_cast<const uint32_t *>(&se01);
    e23_h2 = *reinterpret_cast<const uint32_t *>(&se23);
    o01_h2 = *reinterpret_cast<const uint32_t *>(&so01);
    o23_h2 = *reinterpret_cast<const uint32_t *>(&so23);
}

// Rearrange unpacked even/odd half2 pairs (k_log = [4t+0..3]) into HMMA.16816 A-fragments:
//   lo_01/lo_23 from row g (plane 2*h+0), hi_01/hi_23 from row g+8 (plane 2*h+1)
// Output (a0, a1, a2, a3) holds the exact k16 fragment for HMMA.16816.
static __device__ __forceinline__ void s4g64_f16_quad_to_hmma(
        uint32_t   lo_01,
        uint32_t   lo_23,
        uint32_t   hi_01,
        uint32_t   hi_23,
        int        lane,
        uint32_t & a0,
        uint32_t & a1,
        uint32_t & a2,
        uint32_t & a3) {
    const int base = lane & ~3;
    const int t    = lane & 3;
    const int s0   = base | (t >> 1);
    const int s1   = base | ((t >> 1) + 2);

    const uint32_t l0 = __shfl_sync(0xffffffffu, lo_01, s0);
    const uint32_t l1 = __shfl_sync(0xffffffffu, lo_23, s0);
    const uint32_t h0 = __shfl_sync(0xffffffffu, hi_01, s0);
    const uint32_t h1 = __shfl_sync(0xffffffffu, hi_23, s0);

    const uint32_t l2 = __shfl_sync(0xffffffffu, lo_01, s1);
    const uint32_t l3 = __shfl_sync(0xffffffffu, lo_23, s1);
    const uint32_t h2 = __shfl_sync(0xffffffffu, hi_01, s1);
    const uint32_t h3 = __shfl_sync(0xffffffffu, hi_23, s1);

    a0 = (t & 1) ? l1 : l0;
    a1 = (t & 1) ? h1 : h0;
    a2 = (t & 1) ? l3 : l2;
    a3 = (t & 1) ? h3 : h2;
}

static __device__ __forceinline__ void s4g64_mma_m16n8k32_s8(
        int (&d)[4],
        const uint32_t (&a)[4],
        const uint32_t (&b)[2],
        const int (&c)[4]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void) a; (void) b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

static __device__ __forceinline__ void s4g64_mma_m16n8k64_s4(
        int (&d)[4],
        const uint32_t (&a)[4],
        const uint32_t (&b)[2],
        const int (&c)[4]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void) a; (void) b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

static __device__ __forceinline__ void s4g64_mma_m16n8k16_f16(
        float (&d)[4],
        const uint32_t (&a)[4],
        const uint32_t (&b)[2],
        const float (&c)[4]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void) a; (void) b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Native int32 -> float epilogue (I2FP.F32.S32 on sm_86; G1 measured faster than magic-bias conversion).
static __device__ __forceinline__ void s4g64_epilogue_i2fp_mma(
        const int   (&c)[4],
        float       s0,
        float       s1,
        float       sx0,
        float       sx1,
        float       (&acc)[4]) {
    const float w0 = s0 * sx0;
    const float w1 = s0 * sx1;
    const float w2 = s1 * sx0;
    const float w3 = s1 * sx1;
    acc[0] = fmaf((float) c[0], w0, acc[0]);
    acc[1] = fmaf((float) c[1], w1, acc[1]);
    acc[2] = fmaf((float) c[2], w2, acc[2]);
    acc[3] = fmaf((float) c[3], w3, acc[3]);
}

static __device__ __forceinline__ float4 s4g64_load_f4_safe(const float * xp_lane) {
    if ((((uintptr_t) xp_lane) & 15u) == 0u) {
        return *((const float4 *) xp_lane);
    }
    return make_float4(xp_lane[0], xp_lane[1], xp_lane[2], xp_lane[3]);
}

// Device Rademacher D_64 sign mask matching s4g64_d64_bits() on host bit-for-bit.
static __device__ __forceinline__ uint64_t s4g64_dev_d64_bits(uint64_t seed, int64_t g64_global) {
    if (seed == 0u) {
        return S4G64_DEFAULT_D64;
    }
    uint64_t x = seed ^ ((uint64_t) g64_global * UINT64_C(0x9e3779b97f4a7c15));
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

// Half-warp (16 lanes x 4 floats = 64 elements) exact FP32 forward D * H64 transform:
//   Sign flip by d_bits FIRST, then normalized FWHT64 (0.125f).
// l16 = lane & 15 owns logical elements [4*l16 + 0 .. 4*l16 + 3].
static __device__ __forceinline__ void s4g64_halfwarp_d_fwht64(
        const float4 & in4,
        uint64_t       d_bits,
        int            l16,
        float          (&v)[4]) {
    if (in4.x == 0.0f && in4.y == 0.0f && in4.z == 0.0f && in4.w == 0.0f) {
        v[0] = v[1] = v[2] = v[3] = 0.0f;
    } else {
        const uint32_t d4 = (uint32_t) ((d_bits >> (4 * l16)) & 0xFu);
        v[0] = (d4 & 1u) ? -in4.x : in4.x;
        v[1] = (d4 & 2u) ? -in4.y : in4.y;
        v[2] = (d4 & 4u) ? -in4.z : in4.z;
        v[3] = (d4 & 8u) ? -in4.w : in4.w;
    }

    // All-zero block guard across this 16-lane half-warp so 0.0f blocks never generate artifacts.
    // Use per-half-warp sync mask so an odd K/64 group count returning early in the upper half-warp never blocks.
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const bool local_nz = (v[0] != 0.0f || v[1] != 0.0f || v[2] != 0.0f || v[3] != 0.0f);
    if (__ballot_sync(hw_mask, local_nz) == 0u) {
        v[0] = v[1] = v[2] = v[3] = 0.0f;
        return;
    }

    // In-register butterflies h = 1, 2
    {
        const float a0 = v[0], b0 = v[1];
        const float a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        const float a0 = v[0], b0 = v[2];
        const float a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }

    // Inter-lane butterflies within the 16-lane sub-warp (h = 4, 8, 16, 32 -> masks 1, 2, 4, 8)
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (l16 & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(hw_mask, v[i], mask);
            v[i] = hi ? (other - v[i]) : (other + v[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= S4G64_ROT_NORM;
    }
}

static __device__ __forceinline__ float s4g64_halfwarp_reduce_max(float a) {
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    a = fmaxf(a, __shfl_xor_sync(hw_mask, a, 1));
    a = fmaxf(a, __shfl_xor_sync(hw_mask, a, 2));
    a = fmaxf(a, __shfl_xor_sync(hw_mask, a, 4));
    a = fmaxf(a, __shfl_xor_sync(hw_mask, a, 8));
    return a;
}

static __device__ __forceinline__ float s4g64_halfwarp_reduce_sum(float a) {
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    a += __shfl_xor_sync(hw_mask, a, 1);
    a += __shfl_xor_sync(hw_mask, a, 2);
    a += __shfl_xor_sync(hw_mask, a, 4);
    a += __shfl_xor_sync(hw_mask, a, 8);
    return a;
}
