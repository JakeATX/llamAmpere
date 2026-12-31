// [KQTC-FAST] Ampere warp-cooperative cp.async.cg.L2::evict_first double-buffered Q5_K Tensor Core kernels
// for T = 2..8:
//   1. Single-op cp.async Q5_K (M=256 narrow 8-warp burst & M>=4096 2-warp high-occupancy double-buffered).
//   2. Fused Q5_K Gate + Up + SwiGLU (double-buffers W_gate and W_up in the same 11.2 KB SMEM ring,
//      reads q8_1 activations once, eliminates 10 launches + intermediate HBM writes on DFlash 2 FFN).

#include "kqtc-fast.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace kqtcf {

static constexpr int ROWS        = 16;
static constexpr int Q5K_BYTES   = 176; // sizeof(block_q5_K) = 11 * 16 B (exact 16-byte multiple)
static constexpr int Q5K_CHUNKS  = 11;  // 176 / 16
static constexpr int SB_BYTES    = ROWS * Q5K_BYTES;  // 2,816 B per 16-row superblock
static constexpr int SB_CHUNKS   = ROWS * Q5K_CHUNKS; // 176 x 16-byte chunks

static_assert(sizeof(block_q5_K) == Q5K_BYTES, "block_q5_K must be 176 bytes");
static_assert(offsetof(block_q5_K, scales) % 4 == 0, "block_q5_K::scales must be 4-byte aligned");
static_assert(offsetof(block_q5_K, qh)     % 4 == 0, "block_q5_K::qh must be 4-byte aligned");
static_assert(offsetof(block_q5_K, qs)     % 4 == 0, "block_q5_K::qs must be 4-byte aligned");

// off unless asked for: with check batches of 2..8 rows the general product is about 1 % faster a round
static int kqtcf_mode() {
    static const int v = []() -> int {
        const char * e = std::getenv("GGML_CUDA_KQ_TC_FAST");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    return v;
}

static int kqtcf_q40_mode() {
    static const int v = []() -> int {
        const char * e = std::getenv("GGML_CUDA_KQ_TC_Q40");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 1;
    }();
    return v;
}

static void set_carveout_once(std::atomic<uint32_t> & mask, int dev, const void * fn, int carveout) {
    if (dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) dev;
    if ((mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    mask.fetch_or(bit, std::memory_order_relaxed);
}

static __device__ __forceinline__ uint64_t l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void cp_async16_ef(uint32_t smem_off, const void * gptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(smem_off), "l"(gptr) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(smem_off), "l"(gptr), "l"(pol) : "memory");
#endif
#else
    (void) smem_off; (void) gptr; (void) pol;
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mma_k32(int c[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

static __device__ __forceinline__ int byte_sel(int v, int k) {
    return (v >> (8 * k)) & 0xFF;
}

static __device__ __forceinline__ void pack_ld_indices(int lane, uint32_t & pack0, uint32_t & pack1) {
    pack0 = 0u;
    pack1 = 0u;
#pragma unroll
    for (int m = 0; m < 6; ++m) {
        const int idx = m * 32 + lane;
        const uint32_t code = (idx < SB_CHUNKS)
            ? (uint32_t) (((idx / Q5K_CHUNKS) << 4) | (idx % Q5K_CHUNKS))
            : 0u;
        if (m < 4) {
            pack0 |= code << (8 * m);
        } else {
            pack1 |= code << (8 * (m - 4));
        }
    }
#if defined(__CUDA_ARCH__)
    asm("" : "+r"(pack0), "+r"(pack1));
#endif
}

static __device__ __forceinline__ void load_sb_packed(
        uint32_t s_st, const char * x_base, size_t stride_row_x, int kb,
        int lane, uint32_t pack0, uint32_t pack1, uint64_t pol) {
    const size_t kb_off = (size_t) kb * Q5K_BYTES;
#pragma unroll
    for (int m = 0; m < 6; ++m) {
        const int idx = m * 32 + lane;
        if (idx < SB_CHUNKS) {
            const uint32_t code = (m < 4) ? ((pack0 >> (8 * m)) & 0xFFu) : ((pack1 >> (8 * (m - 4))) & 0xFFu);
            const int row = (int) (code >> 4);
            const int chk = (int) (code & 0xFu);
            const char * src = x_base + (size_t) row * stride_row_x + kb_off + (size_t) (chk * 16);
            cp_async16_ef(s_st + (uint32_t) (idx * 16), src, pol);
        }
    }
    cp_async_commit();
}

static __device__ __forceinline__ void eval_q5k_smem(
        const uint8_t * smem_sb,
        const block_q8_1 * yg, const block_q8_1 * y0, const block_q8_1 * y1,
        bool hg, bool h0, bool h1,
        int g, int t, float acc[4]) {
    const block_q5_K * b0 = reinterpret_cast<const block_q5_K *>(smem_sb + g * Q5K_BYTES);
    const block_q5_K * b8 = reinterpret_cast<const block_q5_K *>(smem_sb + (g + 8) * Q5K_BYTES);

    const int * s0 = reinterpret_cast<const int *>(b0->scales);
    const int * s8 = reinterpret_cast<const int *>(b8->scales);
    const int u00 = s0[0], u01 = s0[1], u02 = s0[2];
    const int u80 = s8[0], u81 = s8[1], u82 = s8[2];
    const int sc0lo = u00 & 0x3F3F3F3F;
    const int mn0lo = u01 & 0x3F3F3F3F;
    const int sc0hi = (u02 & 0x0F0F0F0F) | ((u00 >> 2) & 0x30303030);
    const int mn0hi = ((u02 >> 4) & 0x0F0F0F0F) | ((u01 >> 2) & 0x30303030);
    const int sc8lo = u80 & 0x3F3F3F3F;
    const int mn8lo = u81 & 0x3F3F3F3F;
    const int sc8hi = (u82 & 0x0F0F0F0F) | ((u80 >> 2) & 0x30303030);
    const int mn8hi = ((u82 >> 4) & 0x0F0F0F0F) | ((u81 >> 2) & 0x30303030);

    const int h0a = reinterpret_cast<const int *>(b0->qh)[t];
    const int h0b = reinterpret_cast<const int *>(b0->qh)[4 + t];
    const int h8a = reinterpret_cast<const int *>(b8->qh)[t];
    const int h8b = reinterpret_cast<const int *>(b8->qh)[4 + t];

    const int * qs0 = reinterpret_cast<const int *>(b0->qs);
    const int * qs8 = reinterpret_cast<const int *>(b8->qs);

    float sd[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sm[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int q0a = qs0[8 * c + t];
        const int q0b = qs0[8 * c + 4 + t];
        const int q8a = qs8[8 * c + t];
        const int q8b = qs8[8 * c + 4 + t];

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j  = 2 * c + p;
            const int sh = 4 * p;
            int a0 = ((q0a >> sh) & 0x0F0F0F0F) | (((h0a >> j) & 0x01010101) << 4);
            int a2 = ((q0b >> sh) & 0x0F0F0F0F) | (((h0b >> j) & 0x01010101) << 4);
            int a1 = ((q8a >> sh) & 0x0F0F0F0F) | (((h8a >> j) & 0x01010101) << 4);
            int a3 = ((q8b >> sh) & 0x0F0F0F0F) | (((h8b >> j) & 0x01010101) << 4);

            const int bx0 = hg ? __ldg(&reinterpret_cast<const int *>(yg[j].qs)[t])     : 0;
            const int bx1 = hg ? __ldg(&reinterpret_cast<const int *>(yg[j].qs)[4 + t]) : 0;

            int cc[4] = { 0, 0, 0, 0 };
            mma_k32(cc, a0, a1, a2, a3, bx0, bx1);

            const int sc0 = byte_sel(j < 4 ? sc0lo : sc0hi, j & 3);
            const int mn0 = byte_sel(j < 4 ? mn0lo : mn0hi, j & 3);
            const int sc8 = byte_sel(j < 4 ? sc8lo : sc8hi, j & 3);
            const int mn8 = byte_sel(j < 4 ? mn8lo : mn8hi, j & 3);
            const float2 d0 = h0 ? __half22float2(__ldg(&y0[j].ds)) : make_float2(0.0f, 0.0f);
            const float2 d1 = h1 ? __half22float2(__ldg(&y1[j].ds)) : make_float2(0.0f, 0.0f);

            sd[0] += (float) (cc[0] * sc0) * d0.x;
            sd[1] += (float) (cc[1] * sc0) * d1.x;
            sd[2] += (float) (cc[2] * sc8) * d0.x;
            sd[3] += (float) (cc[3] * sc8) * d1.x;
            sm[0] += (float) mn0 * d0.y;
            sm[1] += (float) mn0 * d1.y;
            sm[2] += (float) mn8 * d0.y;
            sm[3] += (float) mn8 * d1.y;
        }
    }

    const float2 dm0 = __half22float2(b0->dm);
    const float2 dm8 = __half22float2(b8->dm);
    acc[0] += dm0.x * sd[0] - dm0.y * sm[0];
    acc[1] += dm0.x * sd[1] - dm0.y * sm[1];
    acc[2] += dm8.x * sd[2] - dm8.y * sm[2];
    acc[3] += dm8.x * sd[3] - dm8.y * sm[3];
}

template <int NWARPS, int STAGES, int MIN_BLKS>
__launch_bounds__(NWARPS * 32, MIN_BLKS)
static __global__ void k_kqtc_q5k_cpasync(
        const char       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float            * __restrict__ dst,
        int                             nsb,
        int                             ncols_dst,
        size_t                          stride_row_x,
        int                             stride_col_y,
        int                             stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = (int) blockIdx.x * ROWS;

    const bool hg = g < ncols_dst;
    const bool h0 = (2 * t)     < ncols_dst;
    const bool h1 = (2 * t + 1) < ncols_dst;
    const block_q8_1 * yg = vy + (size_t) (hg ? g         : 0) * stride_col_y;
    const block_q8_1 * y0 = vy + (size_t) (h0 ? 2 * t     : 0) * stride_col_y;
    const block_q8_1 * y1 = vy + (size_t) (h1 ? 2 * t + 1 : 0) * stride_col_y;

    uint32_t pack0, pack1;
    pack_ld_indices(lane, pack0, pack1);

    uint8_t * const warp_ring = smem + warp * (STAGES * SB_BYTES);
    const uint32_t  s_ring0   = static_cast<uint32_t>(__cvta_generic_to_shared(warp_ring));
    const char * const x_base = vx + (size_t) row0 * stride_row_x;
    const uint64_t pol        = l2_evict_first();

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if constexpr (STAGES == 1) {
        for (int kb = warp; kb < nsb; kb += NWARPS) {
            load_sb_packed(s_ring0, x_base, stride_row_x, kb, lane, pack0, pack1, pol);
            cp_async_wait<0>();
            __syncwarp();
            eval_q5k_smem(warp_ring, yg + 8 * kb, y0 + 8 * kb, y1 + 8 * kb, hg, h0, h1, g, t, acc);
            __syncwarp();
        }
    } else {
        const int kb0 = warp;
        if (kb0 < nsb) {
            load_sb_packed(s_ring0, x_base, stride_row_x, kb0, lane, pack0, pack1, pol);
        }
        int st = 0;
        for (int kb = kb0; kb < nsb; kb += NWARPS) {
            const int kb_next = kb + NWARPS;
            if (kb_next < nsb) {
                load_sb_packed(s_ring0 + (uint32_t) ((st ^ 1) * SB_BYTES), x_base, stride_row_x, kb_next, lane, pack0, pack1, pol);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();
            eval_q5k_smem(warp_ring + st * SB_BYTES, yg + 8 * kb, y0 + 8 * kb, y1 + 8 * kb, hg, h0, h1, g, t, acc);
            __syncwarp();
            st ^= 1;
        }
        cp_async_wait<0>();
    }

    __syncthreads();
    float * const red = reinterpret_cast<float *>(smem);
    red[((warp * ROWS + g) * 8) + 2 * t]         = acc[0];
    red[((warp * ROWS + g) * 8) + 2 * t + 1]     = acc[1];
    red[((warp * ROWS + g + 8) * 8) + 2 * t]     = acc[2];
    red[((warp * ROWS + g + 8) * 8) + 2 * t + 1] = acc[3];
    __syncthreads();

    for (int i = tid; i < ROWS * 8; i += NWARPS * 32) {
        const int r = i >> 3;
        const int c = i & 7;
        if (c < ncols_dst) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                s += red[w * (ROWS * 8) + i];
            }
            dst[(size_t) c * stride_col_dst + row0 + r] = s;
        }
    }
#else
    (void) vx; (void) vy; (void) dst; (void) nsb; (void) ncols_dst; (void) stride_row_x; (void) stride_col_y; (void) stride_col_dst;
#endif
}

// Fused Q5_K Gate + Up + SwiGLU kernel: double-buffers W_gate(kb) and W_up(kb) in the same 2-stage SMEM ring.
template <int NWARPS, int MIN_BLKS>
__launch_bounds__(NWARPS * 32, MIN_BLKS)
static __global__ void k_kqtc_q5k_cpasync_glu(
        const char       * __restrict__ vg,
        const char       * __restrict__ vu,
        const block_q8_1 * __restrict__ vy,
        float            * __restrict__ dst,
        int                             nsb,
        int                             ncols_dst,
        size_t                          stride_row_g,
        size_t                          stride_row_u,
        int                             stride_col_y,
        int                             stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = (int) blockIdx.x * ROWS;

    const bool hg = g < ncols_dst;
    const bool h0 = (2 * t)     < ncols_dst;
    const bool h1 = (2 * t + 1) < ncols_dst;
    const block_q8_1 * yg = vy + (size_t) (hg ? g         : 0) * stride_col_y;
    const block_q8_1 * y0 = vy + (size_t) (h0 ? 2 * t     : 0) * stride_col_y;
    const block_q8_1 * y1 = vy + (size_t) (h1 ? 2 * t + 1 : 0) * stride_col_y;

    uint32_t pack0, pack1;
    pack_ld_indices(lane, pack0, pack1);

    uint8_t * const warp_ring = smem + warp * (2 * SB_BYTES);
    const uint32_t  s_ring0   = static_cast<uint32_t>(__cvta_generic_to_shared(warp_ring));
    const char * const g_base = vg + (size_t) row0 * stride_row_g;
    const char * const u_base = vu + (size_t) row0 * stride_row_u;
    const uint64_t pol        = l2_evict_first();

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int kb0 = warp;
    if (kb0 < nsb) {
        load_sb_packed(s_ring0, g_base, stride_row_g, kb0, lane, pack0, pack1, pol);
    }

    for (int kb = kb0; kb < nsb; kb += NWARPS) {
        const int kb_next = kb + NWARPS;
        load_sb_packed(s_ring0 + (uint32_t) SB_BYTES, u_base, stride_row_u, kb, lane, pack0, pack1, pol);
        cp_async_wait<1>();
        __syncwarp();

        eval_q5k_smem(warp_ring, yg + 8 * kb, y0 + 8 * kb, y1 + 8 * kb, hg, h0, h1, g, t, acc_g);
        __syncwarp();

        if (kb_next < nsb) {
            load_sb_packed(s_ring0, g_base, stride_row_g, kb_next, lane, pack0, pack1, pol);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();

        eval_q5k_smem(warp_ring + SB_BYTES, yg + 8 * kb, y0 + 8 * kb, y1 + 8 * kb, hg, h0, h1, g, t, acc_u);
        __syncwarp();
    }

    cp_async_wait<0>();
    __syncthreads();

    float * const red_g = reinterpret_cast<float *>(smem);
    float * const red_u = red_g + NWARPS * (ROWS * 8);
    red_g[((warp * ROWS + g) * 8) + 2 * t]         = acc_g[0];
    red_g[((warp * ROWS + g) * 8) + 2 * t + 1]     = acc_g[1];
    red_g[((warp * ROWS + g + 8) * 8) + 2 * t]     = acc_g[2];
    red_g[((warp * ROWS + g + 8) * 8) + 2 * t + 1] = acc_g[3];
    red_u[((warp * ROWS + g) * 8) + 2 * t]         = acc_u[0];
    red_u[((warp * ROWS + g) * 8) + 2 * t + 1]     = acc_u[1];
    red_u[((warp * ROWS + g + 8) * 8) + 2 * t]     = acc_u[2];
    red_u[((warp * ROWS + g + 8) * 8) + 2 * t + 1] = acc_u[3];
    __syncthreads();

    for (int i = tid; i < ROWS * 8; i += NWARPS * 32) {
        const int r = i >> 3;
        const int c = i & 7;
        if (c < ncols_dst) {
            float sg = 0.0f;
            float su = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                sg += red_g[w * (ROWS * 8) + i];
                su += red_u[w * (ROWS * 8) + i];
            }
            dst[(size_t) c * stride_col_dst + row0 + r] = (sg / (1.0f + expf(-sg))) * su;
        }
    }
#else
    (void) vg; (void) vu; (void) vy; (void) dst; (void) nsb; (void) ncols_dst; (void) stride_row_g; (void) stride_row_u; (void) stride_col_y; (void) stride_col_dst;
#endif
}

// =================================================================================================
// Q4_0 cp.async.cg.L2::evict_first IMMA.16832.S8 kernel (e.g., DFlash 2 49K shortlist LM head)
// 8 blocks of Q4_0 = 8 * 18 B = 144 B = 9 x 16-byte chunks (exact 16-byte multiple!).
// 16 rows x 144 B = 2,304 B = 144 x 16-byte chunks per 256-K group (4.5 cp.async.16 per lane).
// =================================================================================================
static constexpr int Q40_GRP_BYTES  = 8 * sizeof(block_q4_0); // 144 B
static constexpr int Q40_GRP_CHUNKS = Q40_GRP_BYTES / 16;     // 9
static constexpr int Q40_SB_BYTES   = ROWS * Q40_GRP_BYTES;   // 2,304 B
static constexpr int Q40_SB_CHUNKS  = ROWS * Q40_GRP_CHUNKS;  // 144

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");
static_assert(offsetof(block_q4_0, d)  == 0, "block_q4_0::d must be at offset 0");
static_assert(offsetof(block_q4_0, qs) == 2, "block_q4_0::qs must be at offset 2");
static_assert(Q40_GRP_BYTES == 144, "8 blocks of Q4_0 must be 144 bytes");

static __device__ __forceinline__ void pack_q40_indices(int lane, uint32_t & pack0, uint32_t & pack1) {
    pack0 = 0u;
    pack1 = 0u;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const int idx = m * 32 + lane;
        const uint32_t code = (idx < Q40_SB_CHUNKS)
            ? (uint32_t) (((idx / Q40_GRP_CHUNKS) << 4) | (idx % Q40_GRP_CHUNKS))
            : 0u;
        if (m < 4) {
            pack0 |= code << (8 * m);
        } else {
            pack1 |= code;
        }
    }
#if defined(__CUDA_ARCH__)
    asm("" : "+r"(pack0), "+r"(pack1));
#endif
}

static __device__ __forceinline__ void load_q40_grp(
        uint32_t s_st, const char * x_base, size_t stride_row_x, int kb,
        int lane, uint32_t pack0, uint32_t pack1, uint64_t pol) {
    const size_t kb_off = (size_t) kb * Q40_GRP_BYTES;
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const int idx = m * 32 + lane;
        if (idx < Q40_SB_CHUNKS) {
            const uint32_t code = (m < 4) ? ((pack0 >> (8 * m)) & 0xFFu) : (pack1 & 0xFFu);
            const int row = (int) (code >> 4);
            const int chk = (int) (code & 0xFu);
            const char * src = x_base + (size_t) row * stride_row_x + kb_off + (size_t) (chk * 16);
            cp_async16_ef(s_st + (uint32_t) (idx * 16), src, pol);
        }
    }
    cp_async_commit();
}

static __device__ __forceinline__ int load_int_b2_smem(const uint8_t * p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return (int) ((uint32_t) lo | ((uint32_t) hi << 16));
}

static __device__ __forceinline__ void eval_q40_grp_smem(
        const uint8_t * smem_grp,
        const block_q8_1 * yg, const block_q8_1 * y0, const block_q8_1 * y1,
        bool hg, bool h0, bool h1,
        int g, int t, float acc[4]) {
    const uint8_t * r0 = smem_grp + g * Q40_GRP_BYTES;
    const uint8_t * r8 = smem_grp + (g + 8) * Q40_GRP_BYTES;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t * b0 = r0 + j * 18;
        const uint8_t * b8 = r8 + j * 18;

        const float d0 = __half2float(*reinterpret_cast<const half *>(b0));
        const float d8 = __half2float(*reinterpret_cast<const half *>(b8));

        const int q0 = load_int_b2_smem(b0 + 2 + 4 * t);
        const int q8 = load_int_b2_smem(b8 + 2 + 4 * t);

        const int a0 = q0 & 0x0F0F0F0F;
        const int a2 = (q0 >> 4) & 0x0F0F0F0F;
        const int a1 = q8 & 0x0F0F0F0F;
        const int a3 = (q8 >> 4) & 0x0F0F0F0F;

        const int bx0 = hg ? __ldg(&reinterpret_cast<const int *>(yg[j].qs)[t])     : 0;
        const int bx1 = hg ? __ldg(&reinterpret_cast<const int *>(yg[j].qs)[4 + t]) : 0;

        int cc[4] = { 0, 0, 0, 0 };
        mma_k32(cc, a0, a1, a2, a3, bx0, bx1);

        const float2 ds0 = h0 ? __half22float2(__ldg(&y0[j].ds)) : make_float2(0.0f, 0.0f);
        const float2 ds1 = h1 ? __half22float2(__ldg(&y1[j].ds)) : make_float2(0.0f, 0.0f);

        acc[0] = fmaf(d0, fmaf((float) cc[0], ds0.x, -8.0f * ds0.y), acc[0]);
        acc[1] = fmaf(d0, fmaf((float) cc[1], ds1.x, -8.0f * ds1.y), acc[1]);
        acc[2] = fmaf(d8, fmaf((float) cc[2], ds0.x, -8.0f * ds0.y), acc[2]);
        acc[3] = fmaf(d8, fmaf((float) cc[3], ds1.x, -8.0f * ds1.y), acc[3]);
    }
}

template <int NWARPS, int MIN_BLKS>
__launch_bounds__(NWARPS * 32, MIN_BLKS)
static __global__ void k_kqtc_q40_cpasync(
        const char       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float            * __restrict__ dst,
        int                             ngrp,
        int                             ncols_dst,
        size_t                          stride_row_x,
        int                             stride_col_y,
        int                             stride_col_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = (int) blockIdx.x * ROWS;

    const bool hg = g < ncols_dst;
    const bool h0 = (2 * t)     < ncols_dst;
    const bool h1 = (2 * t + 1) < ncols_dst;
    const block_q8_1 * yg = vy + (size_t) (hg ? g         : 0) * stride_col_y;
    const block_q8_1 * y0 = vy + (size_t) (h0 ? 2 * t     : 0) * stride_col_y;
    const block_q8_1 * y1 = vy + (size_t) (h1 ? 2 * t + 1 : 0) * stride_col_y;

    uint32_t pack0, pack1;
    pack_q40_indices(lane, pack0, pack1);

    uint8_t * const warp_ring = smem + warp * (2 * Q40_SB_BYTES);
    const uint32_t  s_ring0   = static_cast<uint32_t>(__cvta_generic_to_shared(warp_ring));
    const char * const x_base = vx + (size_t) row0 * stride_row_x;
    const uint64_t pol        = l2_evict_first();

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int kb0 = warp;
    if (kb0 < ngrp) {
        load_q40_grp(s_ring0, x_base, stride_row_x, kb0, lane, pack0, pack1, pol);
    }
    int st = 0;
    for (int kb = kb0; kb < ngrp; kb += NWARPS) {
        const int kb_next = kb + NWARPS;
        if (kb_next < ngrp) {
            load_q40_grp(s_ring0 + (uint32_t) ((st ^ 1) * Q40_SB_BYTES), x_base, stride_row_x, kb_next, lane, pack0, pack1, pol);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        eval_q40_grp_smem(warp_ring + st * Q40_SB_BYTES, yg + 8 * kb, y0 + 8 * kb, y1 + 8 * kb, hg, h0, h1, g, t, acc);
        __syncwarp();
        st ^= 1;
    }
    cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(smem);
    red[((warp * ROWS + g) * 8) + 2 * t]         = acc[0];
    red[((warp * ROWS + g) * 8) + 2 * t + 1]     = acc[1];
    red[((warp * ROWS + g + 8) * 8) + 2 * t]     = acc[2];
    red[((warp * ROWS + g + 8) * 8) + 2 * t + 1] = acc[3];
    __syncthreads();

    for (int i = tid; i < ROWS * 8; i += NWARPS * 32) {
        const int r = i >> 3;
        const int c = i & 7;
        if (c < ncols_dst) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                s += red[w * (ROWS * 8) + i];
            }
            dst[(size_t) c * stride_col_dst + row0 + r] = s;
        }
    }
#else
    (void) vx; (void) vy; (void) dst; (void) ngrp; (void) ncols_dst; (void) stride_row_x; (void) stride_col_y; (void) stride_col_dst;
#endif
}

} // namespace kqtcf

bool ggml_cuda_kqtc_q5k_fast_enabled() {
    return kqtcf::kqtcf_mode() > 0;
}

bool ggml_cuda_kqtc_q5k_fast_try(
        ggml_backend_cuda_context & ctx,
        const char                * vx,
        const block_q8_1          * vy,
        float                     * dst,
        const int                   nsb,
        const int                   nrows,
        const int                   ncols_dst,
        const size_t                stride_row_x,
        const int                   stride_col_y,
        const int                   stride_col_dst,
        cudaStream_t                stream) {
    const int mode = kqtcf::kqtcf_mode();
    if (mode <= 0 || nsb <= 0 || nrows <= 0 || (nrows % kqtcf::ROWS) != 0 || ncols_dst < 2 || ncols_dst > 8) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if ((stride_row_x & 15u) != 0u || (reinterpret_cast<uintptr_t>(vx) & 15u) != 0u) {
        return false;
    }
    const int nslabs = nrows / kqtcf::ROWS;

    if (nslabs <= 32 && nsb <= 8) {
        // Narrow M (e.g. M=256 attn_k/v): 8-warp single-burst cp.async
        constexpr int smem = 8 * 1 * kqtcf::SB_BYTES;
        static std::atomic<uint32_t> done{0};
        kqtcf::set_carveout_once(done, ctx.device, (const void *) kqtcf::k_kqtc_q5k_cpasync<8, 1, 2>, (int) cudaSharedmemCarveoutMaxShared);
        kqtcf::k_kqtc_q5k_cpasync<8, 1, 2><<<nslabs, 8 * 32, smem, stream>>>(
            vx, vy, dst, nsb, ncols_dst, stride_row_x, stride_col_y, stride_col_dst);
        return true;
    }

    if (nslabs >= 256) {
        // Wide M (e.g. M=6144 unfused): 2-warp double-buffered cp.async
        constexpr int smem = 2 * 2 * kqtcf::SB_BYTES;
        static std::atomic<uint32_t> done{0};
        kqtcf::set_carveout_once(done, ctx.device, (const void *) kqtcf::k_kqtc_q5k_cpasync<2, 2, 6>, (int) cudaSharedmemCarveoutMaxShared);
        kqtcf::k_kqtc_q5k_cpasync<2, 2, 6><<<nslabs, 2 * 32, smem, stream>>>(
            vx, vy, dst, nsb, ncols_dst, stride_row_x, stride_col_y, stride_col_dst);
        return true;
    }

    // Medium M=2048 stays on mul_mat_kq_tc where direct loads are faster than cp.async staging
    return false;
}

bool ggml_cuda_kqtc_q5k_glu_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * gate_w,
        const ggml_tensor         * up_w,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    if (!ggml_cuda_kqtc_q5k_fast_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!gate_w || !up_w || !src1 || !dst ||
            gate_w->type != GGML_TYPE_Q5_K || up_w->type != GGML_TYPE_Q5_K ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = gate_w->ne[0], ne01 = gate_w->ne[1], ne11 = src1->ne[1];
    if (ne11 < 2 || ne11 > 8 || up_w->ne[0] != ne00 || up_w->ne[1] != ne01 ||
            gate_w->ne[2] != 1 || gate_w->ne[3] != 1 || up_w->ne[2] != 1 || up_w->ne[3] != 1 ||
            src1->ne[0] != ne00 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != ne01 || dst->ne[1] != ne11 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            ne00 <= 0 || (ne00 % QK_K) != 0 || ne00 > std::numeric_limits<int>::max() ||
            ne01 <= 0 || (ne01 % kqtcf::ROWS) != 0 || ne01 > std::numeric_limits<int>::max()) {
        return false;
    }
    if (gate_w->nb[0] != sizeof(block_q5_K) || up_w->nb[0] != sizeof(block_q5_K) ||
            (gate_w->nb[1] & 15u) != 0u || (up_w->nb[1] & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(gate_w->data) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(up_w->data) & 15u) != 0u ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 ||
            dst->nb[1] / sizeof(float) > (size_t) std::numeric_limits<int>::max()) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> q8_local(ctx.pool());
    const bool cacheable = ggml_cuda_q8_cacheable(ctx, q8_bytes);
    char * q8 = cacheable ? ggml_cuda_q8_cache_lookup(ctx, src1, GGML_TYPE_Q5_K, q8_bytes, ne10_padded) : nullptr;
    if (q8 == nullptr) {
        q8 = cacheable ? ggml_cuda_q8_cache_claim(ctx, src1, GGML_TYPE_Q5_K, q8_bytes, ne10_padded) : q8_local.alloc(q8_bytes);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, q8, GGML_TYPE_Q5_K, ne00, s11, s11 * ne11, s11 * ne11,
                               ne10_padded, ne11, 1, 1, stream);
    }

    const int nsb            = (int) (ne00 / QK_K);
    const int nslabs         = (int) (ne01 / kqtcf::ROWS);
    const int stride_col_y   = (int) (ne10_padded / QK8_1);
    const int stride_col_dst = (int) (dst->nb[1] / sizeof(float));

    constexpr int smem = 2 * 2 * kqtcf::SB_BYTES;
    static std::atomic<uint32_t> done{0};
    kqtcf::set_carveout_once(done, ctx.device, (const void *) kqtcf::k_kqtc_q5k_cpasync_glu<2, 6>, (int) cudaSharedmemCarveoutMaxShared);
    kqtcf::k_kqtc_q5k_cpasync_glu<2, 6><<<nslabs, 2 * 32, smem, stream>>>(
        (const char *) gate_w->data, (const char *) up_w->data, (const block_q8_1 *) q8, (float *) dst->data,
        nsb, (int) ne11, gate_w->nb[1], up_w->nb[1], stride_col_y, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_kqtc_q40_fast_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    const int mode = kqtcf::kqtcf_q40_mode();
    if (mode <= 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!src0 || !src1 || !dst ||
            src0->type != GGML_TYPE_Q4_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne11 = src1->ne[1];
    if (ne11 < 2 || ne11 > 8 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != ne01 || dst->ne[1] != ne11 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            ne00 <= 0 || (ne00 % 256) != 0 || ne00 > std::numeric_limits<int>::max() || src1->ne[0] != ne00 ||
            ne01 < 256 || (ne01 % kqtcf::ROWS) != 0 || ne01 > std::numeric_limits<int>::max()) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_0) ||
            (src0->nb[1] & 15u) != 0u || (reinterpret_cast<uintptr_t>(src0->data) & 15u) != 0u ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0 ||
            dst->nb[1] / sizeof(float) > (size_t) std::numeric_limits<int>::max()) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> q8_local(ctx.pool());
    const bool cacheable = ggml_cuda_q8_cacheable(ctx, q8_bytes);
    char * q8 = cacheable ? ggml_cuda_q8_cache_lookup(ctx, src1, GGML_TYPE_Q4_0, q8_bytes, ne10_padded) : nullptr;
    if (q8 == nullptr) {
        q8 = cacheable ? ggml_cuda_q8_cache_claim(ctx, src1, GGML_TYPE_Q4_0, q8_bytes, ne10_padded) : q8_local.alloc(q8_bytes);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, q8, GGML_TYPE_Q4_0, ne00, s11, s11 * ne11, s11 * ne11,
                               ne10_padded, ne11, 1, 1, stream);
    }

    const int ngrp           = (int) (ne00 / 256);
    const int nslabs         = (int) (ne01 / kqtcf::ROWS);
    const int stride_col_y   = (int) (ne10_padded / QK8_1);
    const int stride_col_dst = (int) (dst->nb[1] / sizeof(float));

    if (nslabs < 256) {
        constexpr int smem = 4 * 2 * kqtcf::Q40_SB_BYTES;
        static std::atomic<uint32_t> done{0};
        kqtcf::set_carveout_once(done, ctx.device, (const void *) kqtcf::k_kqtc_q40_cpasync<4, 3>, 50);
        kqtcf::k_kqtc_q40_cpasync<4, 3><<<nslabs, 4 * 32, smem, stream>>>(
            (const char *) src0->data, (const block_q8_1 *) q8, (float *) dst->data,
            ngrp, (int) ne11, src0->nb[1], stride_col_y, stride_col_dst);
    } else {
        constexpr int smem = 2 * 2 * kqtcf::Q40_SB_BYTES;
        static std::atomic<uint32_t> done{0};
        kqtcf::set_carveout_once(done, ctx.device, (const void *) kqtcf::k_kqtc_q40_cpasync<2, 6>, 50);
        kqtcf::k_kqtc_q40_cpasync<2, 6><<<nslabs, 2 * 32, smem, stream>>>(
            (const char *) src0->data, (const block_q8_1 *) q8, (float *) dst->data,
            ngrp, (int) ne11, src0->nb[1], stride_col_y, stride_col_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_kqtc_q5k_fast_enabled() { return false; }

bool ggml_cuda_kqtc_q5k_fast_try(ggml_backend_cuda_context &, const char *, const block_q8_1 *, float *, int, int, int, size_t, int, int, cudaStream_t) {
    return false;
}

bool ggml_cuda_kqtc_q5k_glu_launch(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_kqtc_q40_fast_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

#endif
