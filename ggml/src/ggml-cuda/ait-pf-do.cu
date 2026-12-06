// Decode-once int8 IMMA prefill path for AIT tile types (code 0, rates k = 2, 3, 4)
// at prompt width (default ON since MERGESWEEP8; GGML_CUDA_AIT_PF_DO=0 = off; threshold GGML_CUDA_AIT_PF_DO_MIN_T, default 512).
//
// Reuses the exact quantized activation tensor (xq [K/32][T][32]) and per-slice scales (sa [T][K/512])
// produced by k_ait_actq_t<false> in ait.cu. For each balanced M-strip (capped at <= 48 MiB scratch
// from ctx.pool()), decodes the AIT trellis weights once into m16n8k32 A-fragment order, then runs a
// 3-stage cp.async predecoded int8 IMMA GEMM (BM=128, BN=128, BK=128) with the exact ascending
// ks = 0..K/512-1 per-slice float epilogue of k_ait_mmq (bit-identical output).

#include <string>
#include <cctype>
#include "ait-pf-do.cuh"
#include "../ggml-ait.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<int>      g_ait_pf_do_override{ -1 };
static std::atomic<uint64_t> g_ait_pf_do_fires_k2{ 0 };
static std::atomic<uint64_t> g_ait_pf_do_fires_k3{ 0 };
static std::atomic<uint64_t> g_ait_pf_do_fires_k4{ 0 };
static std::atomic<uint64_t> g_ait_pf_do_strips_total{ 0 };
static std::atomic<bool>     g_ait_pf_do_atexit_reg{ false };

static void ait_pf_do_log_stats() {
    static std::atomic<bool> logged{ false };
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t f2     = g_ait_pf_do_fires_k2.load(std::memory_order_relaxed);
    const uint64_t f3     = g_ait_pf_do_fires_k3.load(std::memory_order_relaxed);
    const uint64_t f4     = g_ait_pf_do_fires_k4.load(std::memory_order_relaxed);
    const uint64_t strips = g_ait_pf_do_strips_total.load(std::memory_order_relaxed);
    std::fprintf(stderr,
        "[AIT-PF-DO] fires=%llu (ait2=%llu ait3=%llu ait4=%llu) strips=%llu\n",
        static_cast<unsigned long long>(f2 + f3 + f4),
        static_cast<unsigned long long>(f2),
        static_cast<unsigned long long>(f3),
        static_cast<unsigned long long>(f4),
        static_cast<unsigned long long>(strips));
}

static void ait_pf_do_register_atexit() {
    if (!g_ait_pf_do_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(ait_pf_do_log_stats);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static std::atomic<bool> g_ait_pf_do_engaged_logged{ false };

// Pool growth aborts on device OOM (CU_CHECK inside the pool), so the nullptr check after
// ggml_cuda_pool_alloc can never catch it, and the decoded scratch is not part of the reserved
// compute buffer. Before allocating, require device free memory >= the 48 MiB strip cap + a margin
// (GGML_CUDA_AIT_PF_DO_MIN_FREE_MIB, default 256; capped free under GGML_CUDA_VRAM_CAP_MIB); otherwise return false and k_ait_mmq runs
// (identical output). Conservative: free memory excludes space the pool already holds, so a tight
// card may skip the fast path although the pool could serve it. Re-checked every 64 calls per
// device so cudaMemGetInfo stays off the hot path.
static size_t ait_pf_do_min_free_bytes() {
    static const size_t v = []() {
        const char * e = std::getenv("GGML_CUDA_AIT_PF_DO_MIN_FREE_MIB");
        long mib = 256;
        if (e != nullptr && e[0] != '\0') {
            char * end = nullptr;
            const long x = std::strtol(e, &end, 10);
            if (end != e && x >= 0) {
                mib = std::min<long>(x, 1L << 20); // cap at 1 TiB so the << 20 below cannot wrap
            }
        }
        return static_cast<size_t>(mib) << 20;
    }();
    return v;
}

static bool ait_pf_do_headroom_ok(int id, size_t need_bytes) {
    static std::atomic<uint32_t> calls[GGML_CUDA_MAX_DEVICES];
    static std::atomic<int>      state[GGML_CUDA_MAX_DEVICES]; // 0 unknown, 1 ok, 2 refused
    static std::atomic<bool>     refused_logged{ false };
    if (id < 0 || id >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const uint32_t n  = calls[id].fetch_add(1, std::memory_order_relaxed);
    const int      st = state[id].load(std::memory_order_relaxed);
    if (st != 0 && (n & 63u) != 0u) {
        return st == 1;
    }
    size_t free_b = 0, total_b = 0;
    const cudaError_t err = ggml_cuda_mem_get_info_capped(&free_b, &total_b); // honours GGML_CUDA_VRAM_CAP_MIB
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const bool ok = err == cudaSuccess && free_b >= need_bytes + ait_pf_do_min_free_bytes();
    state[id].store(ok ? 1 : 2, std::memory_order_relaxed);
    if (!ok && !refused_logged.exchange(true, std::memory_order_relaxed)) {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[AIT-PF-DO] skipped on device %d: free-memory query failed (%s) (k_ait_mmq used)\n",
                         id, cudaGetErrorString(err));
        } else {
            std::fprintf(stderr, "[AIT-PF-DO] skipped on device %d: free %zu MiB < scratch %zu MiB + margin %zu MiB (k_ait_mmq used)\n",
                         id, free_b >> 20, need_bytes >> 20, ait_pf_do_min_free_bytes() >> 20);
        }
    }
    return ok;
}

static int ait_pf_do_min_t() {
    static const int min_t = []() {
        const char * e = std::getenv("GGML_CUDA_AIT_PF_DO_MIN_T");
        if (e == nullptr || e[0] == '\0') {
            return 512;
        }
        char * end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end == e || *end != '\0' || v < 1 || v > INT32_MAX) {
            GGML_LOG_WARN("[AIT-PF-DO] ignoring invalid GGML_CUDA_AIT_PF_DO_MIN_T='%s' (using 512)\n", e);
            return 512;
        }
        return static_cast<int>(v);
    }();
    return min_t;
}

// GEMM CTA tile geometry: 128 rows (4 x 32-row rt tiles) x 128 tokens (16 x 8-token n8 tiles).
// 8 warps arranged as 4 M-warps x 2 N-warps: each warp owns 1 rt tile (32 rows) x 8 n8 tiles (64 tokens),
// matching k_ait_mmq<KB, NB=8>'s per-warp accumulator structure (c[2][8][4], cf[2][8][4]).
constexpr int AIT_PF_DO_BM            = 128;
constexpr int AIT_PF_DO_BN            = 128;
constexpr int AIT_PF_DO_BK            = 128;   // 4 groups of 32 K per cp.async stage
constexpr int AIT_PF_DO_STAGES        = 3;
constexpr int AIT_PF_DO_THREADS       = 256;
constexpr int AIT_PF_DO_A_STAGE_BYTES = (AIT_PF_DO_BM / 32) * (AIT_PF_DO_BK / 32) * 1024; // 16,384 B
constexpr int AIT_PF_DO_B_STAGE_BYTES = (AIT_PF_DO_BK / 32) * AIT_PF_DO_BN * 32;          // 16,384 B
constexpr int AIT_PF_DO_STAGE_BYTES   = AIT_PF_DO_A_STAGE_BYTES + AIT_PF_DO_B_STAGE_BYTES; // 32,768 B
constexpr int AIT_PF_DO_SMEM_BYTES    = AIT_PF_DO_STAGES * AIT_PF_DO_STAGE_BYTES;          // 98,304 B
static_assert(AIT_PF_DO_SMEM_BYTES <= 99 * 1024, "SM 8.6 dynamic SMEM budget");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

static __device__ __forceinline__ uint4 pfdo_ldw16(const char * p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t pfdo_comp(const uint4 & v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// 1MAD level as an int8 in byte 1 of the dp4a result: 64 * (bytesum + 2) - 32768 (matches aitk::lv1).
template <int KB>
static __device__ __forceinline__ uint32_t pfdo_lv1(uint32_t st) {
    return __dp4a(st * AIT_MUL_FOR_K(KB), 0x40404040u, 128u - 32768u);
}

static __device__ __forceinline__ uint32_t pfdo_pack4(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051), __byte_perm(r2, r3, 0x0051), 0x5410);
}

template <int KB, int J>
static __device__ __forceinline__ uint32_t pfdo_st1(uint32_t A, uint32_t F1) {
    constexpr bool ONE  = 7 * KB + 16 <= 32;
    constexpr int  base = (ONE || J < 4) ? 0 : 4 * KB;
    constexpr int  d    = J * KB - base;
    const uint32_t f    = base == 0 ? A : F1;
    constexpr bool PERM = d >= 8 && (d - 8) % KB == 0;
    if constexpr (d == 0) {
        return pfdo_lv1<KB>(f & 0xFFFFu);
    } else if constexpr (PERM && d == 8) {
        return pfdo_lv1<KB>(__byte_perm(f, 0u, 0x4421));
    } else if constexpr (PERM) {
        return pfdo_lv1<KB>(__byte_perm(f >> (d - 8), 0u, 0x4421));
    } else {
        return pfdo_lv1<KB>((f >> d) & 0xFFFFu);
    }
}

static __device__ __forceinline__ void pfdo_mma_s8(
        int * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KB, int Gi>
static __device__ __forceinline__ void pfdo_decode_group(
        uint4 (&buf)[4][2],
        int G,
        const char * gp,
        int off0,
        int off1,
        int r,
        int lane,
        uint4 * out_chunk) {
    constexpr int  GB  = 128 * KB;
    constexpr bool ONE = 7 * KB + 16 <= 32;
    const uint4 cur0 = buf[Gi][0];
    const uint4 cur1 = buf[Gi][1];
    if (G + 4 < 16) {
        const char * p = gp + (G + 4) * GB;
        buf[Gi][0] = pfdo_ldw16(p + off0);
        buf[Gi][1] = pfdo_ldw16(p + off1);
    }
    uint32_t a[2][4];
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        uint32_t Lv[2][8];
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
            const int i = 2 * hs + r2;
            const uint32_t R0 = pfdo_comp(cur0, i);
            const uint32_t R1 = pfdo_comp(cur1, i);
            const uint32_t A  = __funnelshift_r(R0, R1, r);
            uint32_t F1 = A;
            if constexpr (!ONE) {
                F1 = __funnelshift_r(A, R1 >> r, 4 * KB);
            }
            Lv[r2][0] = pfdo_st1<KB, 0>(A, F1); Lv[r2][1] = pfdo_st1<KB, 1>(A, F1);
            Lv[r2][2] = pfdo_st1<KB, 2>(A, F1); Lv[r2][3] = pfdo_st1<KB, 3>(A, F1);
            Lv[r2][4] = pfdo_st1<KB, 4>(A, F1); Lv[r2][5] = pfdo_st1<KB, 5>(A, F1);
            Lv[r2][6] = pfdo_st1<KB, 6>(A, F1); Lv[r2][7] = pfdo_st1<KB, 7>(A, F1);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int h8 = 0; h8 < 2; ++h8) {
                const int j = (2 * u + h8) * 2;
                a[u][2 * hs + h8] = pfdo_pack4(Lv[0][j], Lv[0][j + 1], Lv[1][j], Lv[1][j + 1]);
            }
        }
    }
    out_chunk[G * 64 +      lane] = make_uint4(a[0][0], a[0][1], a[0][2], a[0][3]);
    out_chunk[G * 64 + 32 + lane] = make_uint4(a[1][0], a[1][1], a[1][2], a[1][3]);
}

#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

// Kernel 1: decode every 32-row x 512-K chunk of the strip once into m16n8k32 A-fragment order.
// Layout of decoded: [n_rt_strip][S][16 groups][2 u-halves][32 lanes] of uint4 (16,384 B/chunk).
// One warp decodes one chunk (16 groups); all reads from W and all 16-B writes to decoded are coalesced.
template <int KB>
static __global__ void __launch_bounds__(256, 2) k_ait_pf_do_decode(
        const char * __restrict__ W_strip,
        uint4 * __restrict__ decoded,
        int64_t total_chunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int NW = 8;
    constexpr int BQ = 8 * KB;
    constexpr int GB = 128 * KB;
    constexpr int CS = 2048 * KB + 64;

    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * NW + (threadIdx.x >> 5);
    if (chunk_idx >= total_chunks) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int wq   = (lane * BQ) >> 5;
    const int r    = (lane * BQ) & 31;
    const int off0 = 16 * (wq % BQ);
    const int off1 = 16 * ((wq + 1) % BQ);

    const char * gp = W_strip + chunk_idx * CS;
    uint4 * out_chunk = decoded + chunk_idx * 1024;

    uint4 buf[4][2];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        buf[d][0] = pfdo_ldw16(gp + d * GB + off0);
        buf[d][1] = pfdo_ldw16(gp + d * GB + off1);
    }

#pragma unroll 1
    for (int G4 = 0; G4 < 16; G4 += 4) {
        pfdo_decode_group<KB, 0>(buf, G4 + 0, gp, off0, off1, r, lane, out_chunk);
        pfdo_decode_group<KB, 1>(buf, G4 + 1, gp, off0, off1, r, lane, out_chunk);
        pfdo_decode_group<KB, 2>(buf, G4 + 2, gp, off0, off1, r, lane, out_chunk);
        pfdo_decode_group<KB, 3>(buf, G4 + 3, gp, off0, off1, r, lane, out_chunk);
    }
#else
    GGML_UNUSED_VARS(W_strip, decoded, total_chunks);
    NO_DEVICE_CODE;
#endif
}

// Kernel 2: 3-stage cp.async predecoded int8 IMMA GEMM over one M-strip.
// Exact int32 dot over each 512-K slice (16 groups = 4 stages of BK=128), followed by the exact
// ascending ks = 0..S-1 float epilogue matching k_ait_mmq<KB, NB=8>.
template <int KB>
static __global__ void __launch_bounds__(AIT_PF_DO_THREADS, 1) k_ait_pf_do_gemm(
        const char * __restrict__ W_strip,
        const int8_t * __restrict__ XQ,
        const float * __restrict__ SA,
        const uint4 * __restrict__ decoded,
        float * __restrict__ Y_strip,
        int64_t ldy,
        int m_cur,
        int K,
        int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int CS     = 2048 * KB + 64;
    constexpr int SWIZ_M = 8;

    extern __shared__ __align__(16) uint8_t smem[];
    const uint32_t sm0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    // L2-friendly CTA swizzle: sweep SWIZ_M M-tiles across N-tiles (bijective, zero wasted CTAs).
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int64_t linear = static_cast<int64_t>(blockIdx.y) * grid_n + blockIdx.x;
    const int grp_tiles  = SWIZ_M * grid_n;
    const int grp        = static_cast<int>(linear / grp_tiles);
    const int rem        = static_cast<int>(linear - static_cast<int64_t>(grp) * grp_tiles);
    const int m_base     = grp * SWIZ_M;
    const int m_cnt      = (m_base + SWIZ_M <= grid_m) ? SWIZ_M : (grid_m - m_base);
    const int tile_m     = m_base + (rem % m_cnt);
    const int tile_n     = rem / m_cnt;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int mw   = wid >> 1;   // 0..3: M-warp (owns 1 rt tile = 32 rows)
    const int nw   = wid & 1;    // 0..1: N-warp (owns 8 n8 tiles = 64 tokens)
    const int g    = lane >> 2;  // 0..7
    const int q    = lane & 3;   // 0..3

    const int S          = K / 512;
    const int N_STEPS    = 4 * S;
    const int n_rt_strip = m_cur / 32;
    const int rt0        = tile_m * 4;
    const int rt         = rt0 + mw;
    const bool active    = rt < n_rt_strip;
    const int n0         = tile_n * AIT_PF_DO_BN;
    const int nw0        = n0 + nw * 64;

    const char * const decoded_bytes = reinterpret_cast<const char *>(decoded);
    const int64_t a_rt_stride        = static_cast<int64_t>(S) * 16384;

    const int tok_loc = tid >> 1;  // 0..127
    const int half16  = tid & 1;   // 0..1
    const int n_b     = n0 + tok_loc;
    const bool ok_b   = n_b < T;
    const int cp_b_sz = ok_b ? 16 : 0;
    const int64_t xq_gstride = static_cast<int64_t>(T) * 32;
    const int8_t * const xq_base = XQ + static_cast<int64_t>(ok_b ? n_b : 0) * 32 + half16 * 16;

    auto issue_step = [&](int step, int stage) {
        const uint32_t st_base = sm0 + static_cast<uint32_t>(stage * AIT_PF_DO_STAGE_BYTES);
        const uint32_t dst_a0  = st_base + static_cast<uint32_t>(tid * 16);
        const int64_t step_a_off = static_cast<int64_t>(step) * 4096 + static_cast<int64_t>(tid) * 16;
#pragma unroll
        for (int rt_sub = 0; rt_sub < 4; ++rt_sub) {
            const int rt_i  = rt0 + rt_sub;
            const bool ok_a = rt_i < n_rt_strip;
            const char * src_a = ok_a
                ? (decoded_bytes + static_cast<int64_t>(rt_i) * a_rt_stride + step_a_off)
                : decoded_bytes;
            const uint32_t dst_a = dst_a0 + static_cast<uint32_t>(rt_sub * 4096);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst_a), "l"(src_a), "r"(ok_a ? 16 : 0));
        }

        const uint32_t dst_b0 = st_base + static_cast<uint32_t>(AIT_PF_DO_A_STAGE_BYTES + tid * 16);
        const int8_t * src_b0 = xq_base + static_cast<int64_t>(step) * 4 * xq_gstride;
#pragma unroll
        for (int g_loc = 0; g_loc < 4; ++g_loc) {
            const int8_t * src_b = src_b0 + static_cast<int64_t>(g_loc) * xq_gstride;
            const uint32_t dst_b = dst_b0 + static_cast<uint32_t>(g_loc * 4096);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst_b), "l"(src_b), "r"(cp_b_sz));
        }
        asm volatile("cp.async.commit_group;");
    };

    float cf[2][8][4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            cf[u][nb][0] = 0.0f;
            cf[u][nb][1] = 0.0f;
            cf[u][nb][2] = 0.0f;
            cf[u][nb][3] = 0.0f;
        }
    }

    // Prime stages 0 and 1 (N_STEPS = 4 * S >= 8 >= 3).
    issue_step(0, 0);
    issue_step(1, 1);

    int cur_st = 0;
    int pf_st  = 2;

#pragma unroll 1
    for (int ks = 0; ks < S; ++ks) {
        int c[2][8][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                c[u][nb][0] = 0;
                c[u][nb][1] = 0;
                c[u][nb][2] = 0;
                c[u][nb][3] = 0;
            }
        }

#pragma unroll 1
        for (int q4 = 0; q4 < 4; ++q4) {
            const int step = ks * 4 + q4;
            if (step + 1 < N_STEPS) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            // After __syncthreads(), all threads have finished reading pf_st in step - 1.
            if (step + 2 < N_STEPS) {
                issue_step(step + 2, pf_st);
            }

            if (active) {
                const uint8_t * st_a = smem + cur_st * AIT_PF_DO_STAGE_BYTES + mw * 4096;
                const uint8_t * st_b = smem + cur_st * AIT_PF_DO_STAGE_BYTES + AIT_PF_DO_A_STAGE_BYTES
                                       + (nw * 64 + g) * 32 + q * 8;
#pragma unroll
                for (int g_loc = 0; g_loc < 4; ++g_loc) {
                    const uint4 a0 = *reinterpret_cast<const uint4 *>(st_a + g_loc * 1024 + lane * 16);
                    const uint4 a1 = *reinterpret_cast<const uint4 *>(st_a + g_loc * 1024 + 512 + lane * 16);
                    const uint8_t * bg = st_b + g_loc * 4096;
                    uint2 b0 = *reinterpret_cast<const uint2 *>(bg);
#pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        uint2 b1 = make_uint2(0u, 0u);
                        if (nb + 1 < 8) {
                            b1 = *reinterpret_cast<const uint2 *>(bg + (nb + 1) * 256);
                        }
                        pfdo_mma_s8(c[0][nb], a0.x, a0.y, a0.z, a0.w, b0.x, b0.y);
                        pfdo_mma_s8(c[1][nb], a1.x, a1.y, a1.z, a1.w, b0.x, b0.y);
                        if (nb + 1 < 8) {
                            b0 = b1;
                        }
                    }
                }
            }

            cur_st = (cur_st == 2) ? 0 : (cur_st + 1);
            pf_st  = (pf_st  == 2) ? 0 : (pf_st  + 1);
        }

        // Exact per-slice float epilogue matching k_ait_mmq (ait.cu):
        // cf += s * rs * (float) c contracted as fma(fmul(s, rs), (float) c, cf) in ascending ks order.
        if (active) {
            float rs[2][2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned short * sb = reinterpret_cast<const unsigned short *>(
                    W_strip + (static_cast<int64_t>(rt) * S + (ks & ~1) + u) * CS + 2048 * KB);
                rs[u][0] = __half2float(__ushort_as_half(__ldg(sb + g)));
                rs[u][1] = __half2float(__ushort_as_half(__ldg(sb + g + 8)));
            }
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int na = nw0 + nb * 8 + 2 * q;
                const float s0 = (na     < T) ? __ldg(SA + static_cast<int64_t>(na)     * S + ks) : 0.0f;
                const float s1 = (na + 1 < T) ? __ldg(SA + static_cast<int64_t>(na + 1) * S + ks) : 0.0f;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    cf[u][nb][0] = __fmaf_rn(__fmul_rn(s0, rs[u][0]), static_cast<float>(c[u][nb][0]), cf[u][nb][0]);
                    cf[u][nb][1] = __fmaf_rn(__fmul_rn(s1, rs[u][0]), static_cast<float>(c[u][nb][1]), cf[u][nb][1]);
                    cf[u][nb][2] = __fmaf_rn(__fmul_rn(s0, rs[u][1]), static_cast<float>(c[u][nb][2]), cf[u][nb][2]);
                    cf[u][nb][3] = __fmaf_rn(__fmul_rn(s1, rs[u][1]), static_cast<float>(c[u][nb][3]), cf[u][nb][3]);
                }
            }
        }
    }

    if (!active) {
        return;
    }

#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        const int na = nw0 + nb * 8 + 2 * q;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int m0 = rt * 32 + 16 * u + g;
            const int m1 = m0 + 8;
            if (na < T) {
                Y_strip[static_cast<int64_t>(na) * ldy + m0] = cf[u][nb][0];
                Y_strip[static_cast<int64_t>(na) * ldy + m1] = cf[u][nb][2];
            }
            if (na + 1 < T) {
                Y_strip[static_cast<int64_t>(na + 1) * ldy + m0] = cf[u][nb][1];
                Y_strip[static_cast<int64_t>(na + 1) * ldy + m1] = cf[u][nb][3];
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_strip, XQ, SA, decoded, Y_strip, ldy, m_cur, K, T);
    NO_DEVICE_CODE;
#endif
}

template <int KB>
static void ait_pf_do_launch_strips(
        int dev,
        const char * W,
        const int8_t * xq,
        const float * sa,
        uint4 * decoded,
        float * Y,
        int M,
        int K,
        int T,
        int m_strip,
        cudaStream_t stream) {
    constexpr int64_t CS = 2048 * KB + 64;
    const int S = K / 512;

    static std::atomic<uint64_t> attr_mask{ 0 };
    const bool track = (dev >= 0 && dev < 64);
    const uint64_t bit = track ? (1ull << dev) : 0ull;
    if (!track || (attr_mask.load(std::memory_order_acquire) & bit) == 0ull) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ait_pf_do_gemm<KB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, AIT_PF_DO_SMEM_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ait_pf_do_gemm<KB>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        if (track) {
            attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }

    uint64_t n_strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip) {
        const int m_cur = std::min(m_strip, M - m0);
        const char * W_strip = W + static_cast<int64_t>(m0 / 32) * S * CS;
        float * Y_strip = Y + m0;

        const int64_t total_chunks = static_cast<int64_t>(m_cur / 32) * S;
        const unsigned dec_grid = static_cast<unsigned>((total_chunks + 7) / 8);
        k_ait_pf_do_decode<KB><<<dec_grid, 256, 0, stream>>>(W_strip, decoded, total_chunks);
        CUDA_CHECK(cudaGetLastError());

        const unsigned grid_n = static_cast<unsigned>((T + AIT_PF_DO_BN - 1) / AIT_PF_DO_BN);
        const unsigned grid_m = static_cast<unsigned>((m_cur + AIT_PF_DO_BM - 1) / AIT_PF_DO_BM);
        k_ait_pf_do_gemm<KB><<<dim3(grid_n, grid_m, 1u), AIT_PF_DO_THREADS, AIT_PF_DO_SMEM_BYTES, stream>>>(
            W_strip, xq, sa, decoded, Y_strip, static_cast<int64_t>(M), m_cur, K, T);
        CUDA_CHECK(cudaGetLastError());
        ++n_strips;
    }
    g_ait_pf_do_strips_total.fetch_add(n_strips, std::memory_order_relaxed);
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_ait_pf_do_enabled() {
    const int ov = g_ait_pf_do_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    static const bool env_on = []() {
        // default ON (MERGESWEEP8 12-04; 0 / off / false / no = off; auto lossless-speedup rule: bit-identical logits, prefill +3.2% @3K and +4.3-4.4%
        // @32K/100K 6/6 seeds, 27B 100K chat decode unchanged); GGML_CUDA_AIT_PF_DO=0 is the kill switch
        const char * e = std::getenv("GGML_CUDA_AIT_PF_DO");
        std::string v = e ? e : "";
        for (char & c : v) { c = (char) std::tolower((unsigned char) c); }
        if (v == "0" || v == "off" || v == "false" || v == "no") {
            return false;
        }
        if (!v.empty() && v != "1" && v != "on" && v != "true" && v != "yes") {
            GGML_LOG_WARN("[AIT-PF-DO] ignoring invalid GGML_CUDA_AIT_PF_DO='%s' (expected 0/off/false/no or 1/on/true/yes; default on)\n", e);
        }
        ait_pf_do_register_atexit();
        return true;
    }();
    return env_on;
}

void ggml_cuda_ait_pf_do_set_override(int mode) {
    g_ait_pf_do_override.store(mode, std::memory_order_relaxed);
}

uint64_t ggml_cuda_ait_pf_do_fires() {
    return g_ait_pf_do_fires_k2.load(std::memory_order_relaxed) +
           g_ait_pf_do_fires_k3.load(std::memory_order_relaxed) +
           g_ait_pf_do_fires_k4.load(std::memory_order_relaxed);
}

bool ggml_cuda_ait_pf_do_try(
        ggml_backend_cuda_context & ctx,
        const char * W,
        const int8_t * xq,
        const float * sa,
        float * Y,
        int64_t T,
        int M,
        int K,
        int k,
        int code) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_ait_pf_do_enabled()) {
        return false;
    }
    if (code != 0 || k < 2 || k > 4) {
        return false;
    }
    if (T < static_cast<int64_t>(ait_pf_do_min_t()) || T > INT32_MAX) {
        return false;
    }
    if (M <= 0 || (M % 32) != 0 || K <= 0 || (K % 1024) != 0) {
        return false;
    }
    if (W == nullptr || xq == nullptr || sa == nullptr || Y == nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)) {
        return false;
    }

    const int id = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[id];
    if (!ampere_mma_available(dev_info.cc) || !cp_async_available(dev_info.cc)) {
        return false;
    }
    if (dev_info.smpbo < static_cast<size_t>(AIT_PF_DO_SMEM_BYTES)) {
        return false;
    }

    const int64_t grid_n_64 = (T + AIT_PF_DO_BN - 1) / AIT_PF_DO_BN;
    if (grid_n_64 <= 0 || grid_n_64 > 65535) {
        return false;
    }

    // Balanced M-stripping capped at <= 48 MiB decoded scratch (fits alongside 262K KV at ub 4096).
    constexpr size_t MAX_STRIP_BYTES = 48ull << 20;
    const size_t uM = static_cast<size_t>(M);
    const size_t uK = static_cast<size_t>(K);
    int m_strip = M;
    if (uM > MAX_STRIP_BYTES / uK) {
        size_t max_m = (MAX_STRIP_BYTES / uK) & ~static_cast<size_t>(127);
        size_t align = 128u;
        if (max_m == 0u) {
            max_m = (MAX_STRIP_BYTES / uK) & ~static_cast<size_t>(31);
            align = 32u;
        }
        if (max_m < 32u) {
            return false;
        }
        const size_t n_strips  = (uM + max_m - 1u) / max_m;
        const size_t raw_strip = (uM + n_strips - 1u) / n_strips;
        const size_t aligned   = ((raw_strip + align - 1u) / align) * align;
        m_strip = static_cast<int>(std::min(uM, std::min(max_m, aligned)));
    }
    if (m_strip <= 0 || static_cast<size_t>(m_strip) > SIZE_MAX / uK) {
        return false;
    }
    const int64_t max_chunks = static_cast<int64_t>(m_strip / 32) * (K / 512);
    const int64_t max_grid_m = (m_strip + AIT_PF_DO_BM - 1) / AIT_PF_DO_BM;
    if ((max_chunks + 7) / 8 > INT32_MAX || max_grid_m <= 0 || max_grid_m > 65535) {
        return false;
    }

    const size_t scratch_bytes = static_cast<size_t>(m_strip) * uK;
    if ((scratch_bytes & 15u) != 0u) {
        return false;
    }

    if (!ait_pf_do_headroom_ok(id, MAX_STRIP_BYTES)) {
        return false;
    }

    ggml_cuda_pool_alloc<uint4> decoded(ctx.pool(id), scratch_bytes / sizeof(uint4));
    if (decoded.get() == nullptr || ((reinterpret_cast<uintptr_t>(decoded.get()) & 15u) != 0u)) {
        return false;
    }

    if (!g_ait_pf_do_engaged_logged.exchange(true, std::memory_order_relaxed)) {
        ait_pf_do_register_atexit();
        std::fprintf(stderr, "[AIT-PF-DO] decode-once AIT prefill ENGAGED (k %d, M %d, K %d, T %d)\n",
                     k, M, K, static_cast<int>(T));
    }

    cudaStream_t stream = ctx.stream();
    switch (k) {
        case 2:
            ait_pf_do_launch_strips<2>(id, W, xq, sa, decoded.get(), Y, M, K, static_cast<int>(T), m_strip, stream);
            g_ait_pf_do_fires_k2.fetch_add(1, std::memory_order_relaxed);
            return true;
        case 3:
            ait_pf_do_launch_strips<3>(id, W, xq, sa, decoded.get(), Y, M, K, static_cast<int>(T), m_strip, stream);
            g_ait_pf_do_fires_k3.fetch_add(1, std::memory_order_relaxed);
            return true;
        case 4:
            ait_pf_do_launch_strips<4>(id, W, xq, sa, decoded.get(), Y, M, K, static_cast<int>(T), m_strip, stream);
            g_ait_pf_do_fires_k4.fetch_add(1, std::memory_order_relaxed);
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED_VARS(ctx, W, xq, sa, Y, T, M, K, k, code);
    return false;
#endif
}
