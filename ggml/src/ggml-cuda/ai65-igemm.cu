// fork G15PF: AI6.5NL dense prefill on the predecoded-fragment IGEMM (ai4-igemm.cuh). The decode pass writes the exact A
// fragments gemm_s8_ai65nl_v2 builds in registers (j 0..3 = half 0 / jh 0, half 0 / jh 1, half 1 / jh 0, half 1 / jh 1),
// and the GEMM keeps its per-128-K int32 sums and float epilogue order, so the output is bit-identical.
// Default ON for N >= 512 tokens on SM 8.0 / 8.6 cards with >= 20 GiB; GGML_CUDA_AI65_IGEMM=0 is the kill switch, =1 forces
// it on smaller cards.

#include "ai65-igemm.cuh"
#include "ai4-igemm.cuh"
#include "ai65-dec.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ai4ig {

// one warp per (slab, 128-K unit): 8 per block
static __global__ void __launch_bounds__(256) k_decode_ai65(const uint8_t * __restrict__ W, uint4 * __restrict__ D, int nslab, int K) {
    constexpr int UNIT_U4 = AI65_UNIT/16;
    __shared__ __align__(16) uint4 s_unit[8][UNIT_U4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nk = K/128;
    const int64_t chunk = (int64_t) blockIdx.x*8 + warp;
    if (chunk >= (int64_t) nslab*nk) {
        return;
    }
    const int kc = (int) (chunk % nk);
    const uint4 * src = (const uint4 *) (W + chunk*AI65_UNIT);   // slab stride = nk units, so unit index == chunk
#pragma unroll
    for (int i = 0; i < (UNIT_U4 + 31)/32; ++i) {
        const int idx = lane + i*32;
        if (idx < UNIT_U4) {
            s_unit[warp][idx] = __ldg(src + idx);
        }
    }
    __syncwarp();
    const int g = lane >> 2, t = lane & 3;
    const uint32_t * sw_h0 = (const uint32_t *) ((const uint8_t *) s_unit[warp] + ((kc & 1) ? 32 : 0));
    const uint32_t * sw_h1 = sw_h0 + 13*16;
    const ai65_j_offs jo0 = ai65_make_j_offs(0, g, t);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, g, t);
    uint4 * out = D + chunk*128;
    uint32_t a[4];
    ai65_decode_a_frag<1>(sw_h0, nullptr, 0u, jo0, a); out[0*32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    ai65_decode_a_frag<1>(sw_h0, nullptr, 0u, jo1, a); out[1*32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    ai65_decode_a_frag<1>(sw_h1, nullptr, 0u, jo0, a); out[2*32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    ai65_decode_a_frag<1>(sw_h1, nullptr, 0u, jo1, a); out[3*32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
}

// W = the strip's first slab; Y = the strip's first row (ldy = full M)
static void launch_strip_ai65(const uint8_t * W, uint4 * D, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                              int M, int N, int K, cudaStream_t stream) {
    const int64_t chunks = (int64_t) (M/16)*(K/128);
    k_decode_ai65<<<(unsigned) ((chunks + 7)/8), 256, 0, stream>>>(W, D, M/16, K);
    launch_gemm<LAY_AI65NL, 0, 128, 4>(W, D, Xq, Xs, Y, ldy, M, N, K, stream);
}

} // namespace ai4ig

#ifndef AI65IG_NO_GGML
#include "ai4-igemm-glue.cuh"

namespace {

static std::atomic<uint64_t> g_ai65ig_fires{ 0 };
static std::atomic<uint64_t> g_ai65ig_strips{ 0 };

static void ai65ig_log_stats() {
    fprintf(stderr, "[ai65-igemm] GGML_CUDA_AI65_IGEMM fires=%llu strips=%llu\n",
            (unsigned long long) g_ai65ig_fires.load(std::memory_order_relaxed),
            (unsigned long long) g_ai65ig_strips.load(std::memory_order_relaxed));
}

static int ai65ig_env() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AI65_IGEMM");
        const int on = (e == nullptr || e[0] == '\0') ? (ggml_defaults_legacy() ? 0 : 2) : (std::atoi(e) != 0 ? 1 : 0); // 2 = auto (VRAM gate)
        if (on) {
            std::atexit(ai65ig_log_stats);
        }
        return on;
    }();
    return v;
}

} // namespace

bool ggml_cuda_ai65_igemm_on() {
    return ai65ig_env() != 0;
}

uint64_t ggml_cuda_ai65_igemm_fires() {
    return g_ai65ig_fires.load(std::memory_order_relaxed);
}

bool ggml_cuda_ai65_igemm_try(
        ggml_cuda_pool & pool,
        int device,
        const uint8_t * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int64_t M,
        int N,
        int64_t K,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_ai65_igemm_on()) {
        return false;
    }
    if (N < 512 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 128) != 0 || M > INT32_MAX || K > INT32_MAX) {
        return false;
    }
    if (W == nullptr || Xq == nullptr || Xs == nullptr || Y == nullptr ||
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(Xq)) & 15u) != 0u || (reinterpret_cast<uintptr_t>(Xs) & 3u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }
    if (ai65ig_env() == 2 && !ggml_cuda_igemm_vram_ok(device)) {
        return false;
    }
    // fragment scratch = M_strip*K bytes in balanced strips of whole 128-row tiles (GGML_CUDA_AI4_IGEMM_STRIP_MB, 48 MiB)
    static const size_t cap = []() {
        const char * e = std::getenv("GGML_CUDA_AI4_IGEMM_STRIP_MB");
        const int64_t mb = e ? std::strtoll(e, nullptr, 10) : 48;
        return (size_t) std::min<int64_t>(std::max<int64_t>(8, mb), 16384) << 20;
    }();
    const size_t uK = (size_t) K;
    const int tiles = (int) ((M + 127)/128);
    const int max_tiles = (int) std::max<size_t>(1, cap/(128*uK));
    const int n_strips = (tiles + max_tiles - 1)/max_tiles;
    const int strip_tiles = (tiles + n_strips - 1)/n_strips;
    const int m_strip = (int) std::min<int64_t>(M, (int64_t) strip_tiles*128);

    ggml_cuda_pool_alloc<int8_t> dec(pool, (size_t) m_strip*uK);
    if (dec.get() == nullptr || (reinterpret_cast<uintptr_t>(dec.get()) & 15u) != 0u) {
        return false;
    }
    const int64_t sbytes = (K/128)*ai4ig::AI65_UNIT;
    int strips = 0;
    for (int64_t m0 = 0; m0 < M; m0 += m_strip, ++strips) {
        const int m_cur = (int) std::min<int64_t>(m_strip, M - m0);
        ai4ig::launch_strip_ai65(W + (m0/16)*sbytes, (uint4 *) dec.get(), Xq, Xs, Y + m0, M, m_cur, N, (int) K, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65ig_fires.fetch_add(1, std::memory_order_relaxed);
    g_ai65ig_strips.fetch_add(strips, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(pool, device, W, Xq, Xs, Y, M, N, K, stream);
    return false;
#endif
}

#endif // AI65IG_NO_GGML
