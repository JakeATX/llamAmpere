// Opt-in decode-once BN=256/BN=128 IMMA prefill path for dense AIT4_U2_512, AIT5_U, and AIT4_U2
// (GGML_CUDA_AI4_PREFILL_V2_EXT=1, default 0).
//
// Decodes each 16x128 weight chunk once via coalesced per-warp SMEM staging into IMMA fragment order,
// then runs a 2-stage cp.async predecoded IMMA GEMM across balanced M-strips (<= 48 MiB scratch).
// Preserves exact ascending kc = 0..K/128-1 accumulation order (bitwise identical to gemm<128>).

#include "ai4-prefill-v2.cuh"
#include "ai4-igemm-glue.cuh"
#include "ai4-kern.cuh"
#include "ampere-opt.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<uint64_t> g_ai4_pv2_fires_ait4_u2_512{ 0 };
static std::atomic<uint64_t> g_ai4_pv2_fires_ait5_u{ 0 };
static std::atomic<uint64_t> g_ai4_pv2_fires_ait4_u2{ 0 };
static std::atomic<uint64_t> g_ai4_pv2_strips_total{ 0 };

static void ai4_prefill_v2_ext_log_stats() {
    static std::atomic<bool> logged{ false };
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t f_4u2_512 = g_ai4_pv2_fires_ait4_u2_512.load(std::memory_order_relaxed);
    const uint64_t f_5u      = g_ai4_pv2_fires_ait5_u.load(std::memory_order_relaxed);
    const uint64_t f_4u2     = g_ai4_pv2_fires_ait4_u2.load(std::memory_order_relaxed);
    const uint64_t strips    = g_ai4_pv2_strips_total.load(std::memory_order_relaxed);
    std::fprintf(stderr,
        "[ai4-prefill-v2] GGML_CUDA_AI4_PREFILL_V2_EXT=1 fires=%llu "
        "(ait4_u2_512=%llu ait5_u=%llu ait4_u2=%llu) strips=%llu\n",
        static_cast<unsigned long long>(f_4u2_512 + f_5u + f_4u2),
        static_cast<unsigned long long>(f_4u2_512),
        static_cast<unsigned long long>(f_5u),
        static_cast<unsigned long long>(f_4u2),
        static_cast<unsigned long long>(strips));
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Scale header stride mode shared by the 2 unified predecoded GEMM kernels:
//   0 = AIT5_U (1 scale header per 128-K unit, stride 1312 B)
//   1 = AIT4_U2_512 (1 scale header per 4 chunks = 512 K, stride 4128 B)
//   2 = AIT4_U2 (1 scale header per 5 chunks = 640 K, stride 5152 B)
constexpr int AI4_PV2_SC_AIT5_U      = 0;
constexpr int AI4_PV2_SC_AIT4_U2_512 = 1;
constexpr int AI4_PV2_SC_AIT4_U2     = 2;

// Decode each 16x128 chunk once into [chunk][j=0..3][lane=0..31][uint4 a[0..3]] (2048 B / chunk).
// Stages each warp's chunk tiles into private per-warp SMEM via coalesced 16-B loads so a_regs_lay
// reads from shared memory with zero __syncthreads() (warp-local __syncwarp() only).
template <int LAY>
static __global__ void __launch_bounds__(256) k_ai4_prefill_v2_decode(
        const uint8_t * __restrict__ W,
        int8_t * __restrict__ decoded,
        int M,
        int K) {
    static_assert(LAY == ai4k::LAY_AIT4_U2_512 || LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT4_U2,
                  "unsupported prefill_v2 decode layout");
    constexpr int WARPS = 8;
    constexpr int CHB   = ai4k::ch_bytes<LAY>();
    static_assert(CHB % 16 == 0, "chunk tile bytes must be 16-B aligned");
    static_assert(ai4k::u_bytes<LAY>() % 16 == 0 && ai4k::v2_block_bytes<LAY>() % 16 == 0,
                  "slab/block bytes must be 16-B aligned");
    constexpr int CH_U4 = CHB / 16;

    __shared__ __align__(16) uint4 s_chunk[WARPS][CH_U4];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nk   = K / 128;
    const int64_t total_chunks = static_cast<int64_t>(M / 16) * nk;
    const int64_t chunk        = static_cast<int64_t>(blockIdx.x) * WARPS + warp;
    if (chunk >= total_chunks) {
        return;
    }

    const int slab = static_cast<int>(chunk / nk);
    const int kc   = static_cast<int>(chunk % nk);
    const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);
    const uint4 * src_u4 = reinterpret_cast<const uint4 *>(
        W + static_cast<int64_t>(slab) * sbytes + ai4k::chunk_off<LAY>(kc));
    uint4 * dst_u4 = s_chunk[warp];

#pragma unroll
    for (int i = 0; i < (CH_U4 + 31) / 32; ++i) {
        const int idx = lane + i * 32;
        if (CH_U4 % 32 == 0 || idx < CH_U4) {
            dst_u4[idx] = __ldg(src_u4 + idx);
        }
    }
    __syncwarp();

    const int g = lane >> 2;
    const int t = lane & 3;
    const ai4k::k5win k5a = ai4k::lay_win<LAY>(g, t & 1);
    const ai4k::k5win k5b = ai4k::lay_win<LAY>(g + 8, t & 1);
    const uint32_t * tw = reinterpret_cast<const uint32_t *>(dst_u4);
    uint4 * out = reinterpret_cast<uint4 *>(decoded) + chunk * 128;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t a[4];
        ai4k::a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a);
        out[j * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    }
}

template <int BN, int M_SLABS>
constexpr __host__ __device__ int ai4_pv2_stage_bytes() {
    // Per stage: M_SLABS * (2048 B decoded A + 32 B fp16 scales) + BN * 128 B XOR-swizzled Xq.
    // Activation scales Xs are read via __ldg overlapped with IMMAs so BN=128/M_SLABS=4 stays <= 50,176 B
    // (2 active CTAs/SM on SM 8.6 with 1 KiB reserved/CTA) and BN=256/M_SLABS=8 stays at 98,816 B <= 101,376 B.
    return M_SLABS * (2048 + 32) + BN * 128;
}

template <int BN, int M_SLABS, bool SWIZZLE = false>
static __global__ void __launch_bounds__(M_SLABS * 32, (M_SLABS == 4) ? 2 : 1) k_ai4_prefill_v2_gemm(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        const int8_t  * __restrict__ decoded,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K,
        int64_t sbytes,
        int sc_mode,
        int xsh,
        int swizzle_gm) {
    static_assert(BN == 128 || BN == 256, "prefill_v2 BN");
    static_assert(M_SLABS == 4 || M_SLABS == 8, "prefill_v2 M_SLABS");
    constexpr int STAGES  = 2;
    constexpr int NTB     = 2;
    constexpr int THREADS = M_SLABS * 32;
    constexpr int NTI     = BN / 8;
    constexpr int CHB     = 2048;
    constexpr int CHP     = CHB / 16;
    constexpr int GSC     = 32;
    constexpr int WSB     = M_SLABS * (CHB + GSC);
    constexpr int SB      = ai4_pv2_stage_bytes<BN, M_SLABS>();
    static_assert(NTI % NTB == 0, "NTI multiple of NTB");
    static_assert((M_SLABS * CHP) % THREADS == 0, "weight copies divide threads");
    static_assert((BN * 8) % THREADS == 0, "activation copies divide threads");
    static_assert(SB % 16 == 0, "stage alignment");
    static_assert(STAGES * SB + (SWIZZLE ? 16 : 0) <= (M_SLABS == 4 ? 50176 : 101376), "SM 8.6 dynamic SMEM budget");
    static_assert(ai4k::u_bytes<ai4k::LAY_AIT5_U>() % 16 == 0 &&
                  ai4k::v2_block_bytes<ai4k::LAY_AIT4_U2_512>() % 16 == 0 &&
                  ai4k::v2_block_bytes<ai4k::LAY_AIT4_U2>() % 16 == 0,
                  "16-B scale header alignment");

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int s_tile[SWIZZLE ? 2 : 1];

    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int mw    = tid >> 5;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    if constexpr (SWIZZLE) {
        if (tid == 0) {
            int mt = 0, nt = 0;
            amp_l2_swizzle_2d(
                static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                static_cast<int>(gridDim.x), static_cast<int>(gridDim.y), swizzle_gm,
                mt, nt);
            s_tile[0] = mt * M_SLABS;
            s_tile[1] = nt * BN;
        }
        __syncthreads();
    }
    auto get_slab0 = [&]() -> int {
        if constexpr (SWIZZLE) {
            return *static_cast<const volatile int *>(&s_tile[0]);
        } else {
            return static_cast<int>(blockIdx.x) * M_SLABS;
        }
    };
    auto get_n0 = [&]() -> int {
        if constexpr (SWIZZLE) {
            return *static_cast<const volatile int *>(&s_tile[1]);
        } else {
            return static_cast<int>(blockIdx.y) * BN;
        }
    };
    const int nslab = M / 16;
    const int nk    = K / 128;
    const int XSN   = K >> (7 + xsh);

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc & 1) * SB;
        const int slab0 = get_slab0();
        const int n0    = get_n0();

        // Decoded A fragments: M_SLABS * 128 x 16 B
#pragma unroll
        for (int r = 0; r < (M_SLABS * CHP) / THREADS; ++r) {
            const int i = tid + r * THREADS;
            const int s = i >> 7;
            const int p = i & 127;
            const bool ok = (slab0 + s < nslab);
            const uint8_t * src = reinterpret_cast<const uint8_t *>(decoded) +
                (ok ? (static_cast<int64_t>(slab0 + s) * K * 16 + static_cast<int64_t>(kc) * 2048 + p * 16) : 0);
            ai4k::cp_async16(st + s * CHB + p * 16, src, ok);
        }

        // Per-slab fp16 scale headers d[16] (32 B = 2 x 16 B)
        if (tid < M_SLABS * 2) {
            const int64_t soff = (sc_mode == AI4_PV2_SC_AIT4_U2_512)
                ? static_cast<int64_t>(kc >> 2) * ai4k::v2_block_bytes<ai4k::LAY_AIT4_U2_512>()
                : (sc_mode == AI4_PV2_SC_AIT4_U2)
                    ? static_cast<int64_t>(kc / 5) * ai4k::v2_block_bytes<ai4k::LAY_AIT4_U2>()
                    : static_cast<int64_t>(kc) * ai4k::u_bytes<ai4k::LAY_AIT5_U>();
            const int s = tid >> 1;
            const int p = tid & 1;
            const bool ok = (slab0 + s < nslab);
            const uint8_t * src = W +
                (ok ? (static_cast<int64_t>(slab0 + s) * sbytes + soff + p * 16) : 0);
            ai4k::cp_async16(st + M_SLABS * CHB + s * GSC + p * 16, src, ok);
        }

        // Quantized activations Xq: BN * 8 x 16 B, XOR-swizzled for 0-conflict LDS.128
        uint8_t * sx = st + WSB;
#pragma unroll
        for (int r = 0; r < (BN * 8) / THREADS; ++r) {
            const int i = tid + r * THREADS;
            const int c = i >> 3;
            const int p = i & 7;
            const bool ok = (n0 + c < N);
            const int8_t * src = Xq + (ok ? static_cast<int64_t>(n0 + c) * K : 0) +
                static_cast<int64_t>(kc) * 128 + p * 16;
            const int xp = p ^ (c & 7);
            ai4k::cp_async16(sx + c * 128 + xp * 16, src, ok);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    if (nk > 0) {
        load_stage(0);
    }
    ai4k::cp_async_commit();

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<0>();
        __syncthreads();
        if (kc + 1 < nk) {
            load_stage(kc + 1);
        }
        ai4k::cp_async_commit();

        const uint8_t * st = smem + (kc & 1) * SB;
        const uint4   * tw = reinterpret_cast<const uint4 *>(st + mw * CHB);
        const half    * sd = reinterpret_cast<const half  *>(st + M_SLABS * CHB + mw * GSC);
        const uint8_t * sx = st + WSB;

        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 v = tw[j * 32 + lane];
            a[j][0] = v.x;
            a[j][1] = v.y;
            a[j][2] = v.z;
            a[j][3] = v.w;
        }
        const float d0  = __half2float(sd[g]);
        const float d1  = __half2float(sd[g + 8]);
        const int   xsk = kc >> xsh;

#pragma unroll
        for (int nb = 0; nb < NTI; nb += NTB) {
            uint4 xf[NTB][2];
            float dx[NTB][2];
#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                const int c  = (nb + u) * 8 + g;
                const int p0 = (2 * t) ^ (c & 7);
                const int p1 = (2 * t + 1) ^ (c & 7);
                xf[u][0] = *reinterpret_cast<const uint4 *>(sx + c * 128 + p0 * 16);
                xf[u][1] = *reinterpret_cast<const uint4 *>(sx + c * 128 + p1 * 16);
                const int col0 = get_n0() + (nb + u) * 8 + 2 * t;
                dx[u][0] = (col0     < N) ? __ldg(Xs + static_cast<int64_t>(col0)     * XSN + xsk) : 0.0f;
                dx[u][1] = (col0 + 1 < N) ? __ldg(Xs + static_cast<int64_t>(col0 + 1) * XSN + xsk) : 0.0f;
            }
            int p[NTB][4];
#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                p[u][0] = 0;
                p[u][1] = 0;
                p[u][2] = 0;
                p[u][3] = 0;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    const uint4 & xv = xf[u][j >> 1];
                    ai4k::mma_s8(p[u], a[j], (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                }
            }
#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                acc[nb + u][0] += ai4k::magic_i2f(p[u][0]) * (d0 * dx[u][0]);
                acc[nb + u][1] += ai4k::magic_i2f(p[u][1]) * (d0 * dx[u][1]);
                acc[nb + u][2] += ai4k::magic_i2f(p[u][2]) * (d1 * dx[u][0]);
                acc[nb + u][3] += ai4k::magic_i2f(p[u][3]) * (d1 * dx[u][1]);
            }
        }
    }
    ai4k::cp_async_wait<0>();

    const int slab0_epi = get_slab0();
    const int n0_epi    = get_n0();
    if (slab0_epi + mw >= nslab) {
        return;
    }
    const int r = (slab0_epi + mw) * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        const int c = nt * 8 + 2 * t;
        if (n0_epi + c < N) {
            const int64_t y = static_cast<int64_t>(n0_epi + c);
            Y[y * ldy + r]     = acc[nt][0];
            Y[y * ldy + r + 8] = acc[nt][2];
        }
        if (n0_epi + c + 1 < N) {
            const int64_t y = static_cast<int64_t>(n0_epi + c + 1);
            Y[y * ldy + r]     = acc[nt][1];
            Y[y * ldy + r + 8] = acc[nt][3];
        }
    }
}

template <int BN, int M_SLABS, bool SWIZZLE>
static void ai4_pv2_launch_gemm_impl(
        int dev,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        const int8_t * decoded,
        float * Y,
        int64_t ldy,
        int M,
        int N,
        int K,
        int64_t sbytes,
        int sc_mode,
        int xsh,
        int grid_m,
        int grid_n,
        int swizzle_gm,
        cudaStream_t stream) {
    constexpr int smem = 2 * ai4_pv2_stage_bytes<BN, M_SLABS>();
    static std::atomic<uint64_t> attr_mask{ 0 };
    const bool track = (dev >= 0 && dev < 64);
    const uint64_t bit = track ? (1ull << dev) : 0ull;
    if (!track || (attr_mask.load(std::memory_order_acquire) & bit) == 0ull) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ai4_prefill_v2_gemm<BN, M_SLABS, SWIZZLE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ai4_prefill_v2_gemm<BN, M_SLABS, SWIZZLE>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        if (track) {
            attr_mask.fetch_or(bit, std::memory_order_release);
        }
    }
    const dim3 grid(
        static_cast<unsigned>(grid_m),
        static_cast<unsigned>(grid_n),
        1u);
    k_ai4_prefill_v2_gemm<BN, M_SLABS, SWIZZLE><<<grid, M_SLABS * 32, smem, stream>>>(
        W, Xq, Xs, decoded, Y, ldy, M, N, K, sbytes, sc_mode, xsh, swizzle_gm);
    CUDA_CHECK(cudaGetLastError());
}

template <int BN, int M_SLABS>
static void ai4_pv2_launch_gemm(
        int dev,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        const int8_t * decoded,
        float * Y,
        int64_t ldy,
        int M,
        int N,
        int K,
        int64_t sbytes,
        int sc_mode,
        int xsh,
        cudaStream_t stream) {
    const int grid_m = (M / 16 + M_SLABS - 1) / M_SLABS;
    const int grid_n = (N + BN - 1) / BN;
    const int nsm = (dev >= 0 && dev < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[dev].nsm : 82;
    const int swizzle_gm = ggml_cuda_amp_l2_swizzle_on()
        ? amp_l2_swizzle_group_m(grid_m, grid_n, static_cast<int64_t>(M_SLABS) * 16 * K, static_cast<int64_t>(BN) * K, nsm)
        : 0;
    if (swizzle_gm > 0) {
        ai4_pv2_launch_gemm_impl<BN, M_SLABS, true>(
            dev, W, Xq, Xs, decoded, Y, ldy, M, N, K, sbytes, sc_mode, xsh, grid_m, grid_n, swizzle_gm, stream);
    } else {
        ai4_pv2_launch_gemm_impl<BN, M_SLABS, false>(
            dev, W, Xq, Xs, decoded, Y, ldy, M, N, K, sbytes, sc_mode, xsh, grid_m, grid_n, 0, stream);
    }
}

template <int LAY, int SC_MODE>
static void ai4_pv2_run_strips(
        int dev,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        int8_t * decoded,
        float * Y,
        int M,
        int N,
        int K,
        int xsh,
        int m_strip,
        cudaStream_t stream) {
    const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);
    uint64_t n_strips = 0;
    for (int m0 = 0; m0 < M; m0 += m_strip) {
        const int m_cur = std::min(m_strip, M - m0);
        const uint8_t * W_strip = W + static_cast<int64_t>(m0 / 16) * sbytes;
        float * Y_strip = Y + m0;
        const int64_t chunks = static_cast<int64_t>(m_cur / 16) * (K / 128);
        const unsigned dec_grid = static_cast<unsigned>((chunks + 7) / 8);
        k_ai4_prefill_v2_decode<LAY><<<dec_grid, 256, 0, stream>>>(W_strip, decoded, m_cur, K);
        CUDA_CHECK(cudaGetLastError());
        if (m_cur <= 1024 && N < 2048) {
            ai4_pv2_launch_gemm<128, 4>(dev, W_strip, Xq, Xs, decoded, Y_strip, M, m_cur, N, K, sbytes, SC_MODE, xsh, stream);
        } else {
            ai4_pv2_launch_gemm<256, 8>(dev, W_strip, Xq, Xs, decoded, Y_strip, M, m_cur, N, K, sbytes, SC_MODE, xsh, stream);
        }
        ++n_strips;
    }
    g_ai4_pv2_strips_total.fetch_add(n_strips, std::memory_order_relaxed);
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_ai4_prefill_v2_ext_on() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_AI4_PREFILL_V2_EXT");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0) {
            return false;
        }
        if (std::strcmp(e, "1") == 0) {
            std::atexit(ai4_prefill_v2_ext_log_stats);
            return true;
        }
        GGML_LOG_WARN("[ai4-prefill-v2] ignoring invalid GGML_CUDA_AI4_PREFILL_V2_EXT='%s' (expected 0 or 1)\n", e);
        return false;
    }();
    return on;
}

uint64_t ggml_cuda_ai4_prefill_v2_ext_fires() {
    return g_ai4_pv2_fires_ait4_u2_512.load(std::memory_order_relaxed) +
           g_ai4_pv2_fires_ait5_u.load(std::memory_order_relaxed) +
           g_ai4_pv2_fires_ait4_u2.load(std::memory_order_relaxed);
}

bool ggml_cuda_ai4_prefill_v2_ext_try(
        ggml_backend_cuda_context & ctx,
        ggml_type w_type,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int M,
        int N,
        int K,
        int xsh,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // fork G15PF: the predecoded-fragment IGEMM (default ON for AIT4_U2_512, GGML_CUDA_AI4_IGEMM=0 = off) goes first
    if (ggml_cuda_ai4_igemm_try(ctx, w_type, W, Xq, Xs, Y, M, N, K, xsh, stream)) {
        return true;
    }
    if (!ggml_cuda_ai4_prefill_v2_ext_on()) {
        return false;
    }
    if (w_type != GGML_TYPE_AIT4_U2_512 && w_type != GGML_TYPE_AIT5_U && w_type != GGML_TYPE_AIT4_U2) {
        return false;
    }
    if (N < 512 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }
    if (xsh != ((K % 256 == 0) ? 1 : 0)) {
        return false;
    }
    if (w_type == GGML_TYPE_AIT4_U2_512 && ((K % 512) != 0 || xsh != 1)) {
        return false;
    }
    if (w_type == GGML_TYPE_AIT4_U2 && (K % 640) != 0) {
        return false;
    }
    if (W == nullptr || Xq == nullptr || Xs == nullptr || Y == nullptr) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(Xq) & 15u) != 0u)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }

    // Balanced M-stripping capped at 48 MiB decoded scratch so large projections (e.g., output.weight)
    // never OOM and medium projections (e.g., 17408x5120) split into balanced CTA strips.
    constexpr size_t MAX_STRIP_BYTES = 48ull << 20;
    constexpr size_t HARD_CAP_BYTES  = 256ull << 20;
    const size_t uM = static_cast<size_t>(M);
    const size_t uK = static_cast<size_t>(K);
    int m_strip = M;
    if (uM > MAX_STRIP_BYTES / uK) {
        size_t max_m = (MAX_STRIP_BYTES / uK) & ~static_cast<size_t>(127);
        if (max_m < 128u) {
            max_m = 128u;
        }
        if (max_m > HARD_CAP_BYTES / uK) {
            return false;
        }
        const size_t n_strips  = (uM + max_m - 1u) / max_m;
        const size_t raw_strip = (uM + n_strips - 1u) / n_strips;
        const size_t aligned   = ((raw_strip + 127u) / 128u) * 128u;
        m_strip = static_cast<int>(std::min(uM, aligned));
    }
    if (static_cast<size_t>(m_strip) > SIZE_MAX / uK) {
        return false;
    }
    const int64_t max_chunks = static_cast<int64_t>(m_strip / 16) * (K / 128);
    if ((max_chunks + 7) / 8 > INT32_MAX) {
        return false;
    }

    ggml_cuda_pool_alloc<int8_t> decoded(ctx.pool(), static_cast<size_t>(m_strip) * uK);
    if (decoded.get() == nullptr || ((reinterpret_cast<uintptr_t>(decoded.get()) & 15u) != 0u)) {
        return false;
    }

    switch (w_type) {
        case GGML_TYPE_AIT4_U2_512:
            ai4_pv2_run_strips<ai4k::LAY_AIT4_U2_512, AI4_PV2_SC_AIT4_U2_512>(
                ctx.device, W, Xq, Xs, decoded.get(), Y, M, N, K, xsh, m_strip, stream);
            g_ai4_pv2_fires_ait4_u2_512.fetch_add(1, std::memory_order_relaxed);
            return true;
        case GGML_TYPE_AIT5_U:
            ai4_pv2_run_strips<ai4k::LAY_AIT5_U, AI4_PV2_SC_AIT5_U>(
                ctx.device, W, Xq, Xs, decoded.get(), Y, M, N, K, xsh, m_strip, stream);
            g_ai4_pv2_fires_ait5_u.fetch_add(1, std::memory_order_relaxed);
            return true;
        case GGML_TYPE_AIT4_U2:
            ai4_pv2_run_strips<ai4k::LAY_AIT4_U2, AI4_PV2_SC_AIT4_U2>(
                ctx.device, W, Xq, Xs, decoded.get(), Y, M, N, K, xsh, m_strip, stream);
            g_ai4_pv2_fires_ait4_u2.fetch_add(1, std::memory_order_relaxed);
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED_VARS(ctx, w_type, W, Xq, Xs, Y, M, N, K, xsh, stream);
    return false;
#endif
}
