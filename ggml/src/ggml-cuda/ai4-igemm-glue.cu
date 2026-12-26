// fork G15PF: ggml entry of the AI+ trellis prefill IGEMM (ai4-igemm.cuh). Default ON for AIT4_U2_512 dense prefill
// (N >= 512 tokens) on SM 8.0 / 8.6 cards with >= 20 GiB; GGML_CUDA_AI4_IGEMM=0 is the kill switch (back to
// ai4k::gemm<128>), =1 forces it on smaller cards.
// Output is bit-identical to ai4k::gemm<128>: same int32 per-chunk sums and the same float epilogue order.

#include "ai4-igemm-glue.cuh"
#include "ai4-igemm.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<uint64_t> g_ai4ig_fires{ 0 };
static std::atomic<uint64_t> g_ai4ig_strips{ 0 };

static void ai4ig_log_stats() {
    fprintf(stderr, "[ai4-igemm] GGML_CUDA_AI4_IGEMM fires=%llu strips=%llu\n",
            (unsigned long long) g_ai4ig_fires.load(std::memory_order_relaxed),
            (unsigned long long) g_ai4ig_strips.load(std::memory_order_relaxed));
}

static int ai4ig_env() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AI4_IGEMM");
        const int on = (e == nullptr || e[0] == '\0') ? (ggml_defaults_legacy() ? 0 : 2) : (std::atoi(e) != 0 ? 1 : 0); // 2 = auto (VRAM gate)
        if (on) {
            std::atexit(ai4ig_log_stats);
        }
        return on;
    }();
    return v;
}

static std::atomic<int> g_vram_ok[GGML_CUDA_MAX_DEVICES];

} // namespace

bool ggml_cuda_igemm_vram_ok(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    int v = g_vram_ok[device].load(std::memory_order_relaxed); // 0 = unknown, 1 = no, 2 = yes
    if (v == 0) {
        cudaDeviceProp prop;
        v = (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.totalGlobalMem >= (size_t(20) << 30)) ? 2 : 1;
        g_vram_ok[device].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

bool ggml_cuda_ai4_igemm_on() {
    return ai4ig_env() != 0;
}

uint64_t ggml_cuda_ai4_igemm_fires() {
    return g_ai4ig_fires.load(std::memory_order_relaxed);
}

bool ggml_cuda_ai4_igemm_try(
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
    if (!ggml_cuda_ai4_igemm_on()) {
        return false;
    }
    if (N < 512 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 128) != 0) {
        return false;
    }
    if (xsh != 0 && xsh != 1) {
        return false;
    }
    const bool is_u2_512 = (w_type == GGML_TYPE_AIT2_U2_512 || w_type == GGML_TYPE_AIT3_U2_512 || w_type == GGML_TYPE_AIT4_U2_512);
    const bool is_u2_640 = (w_type == GGML_TYPE_AIT2_U2     || w_type == GGML_TYPE_AIT3_U2     || w_type == GGML_TYPE_AIT4_U2);
    const bool is_u_128  = (w_type == GGML_TYPE_AIT2_U      || w_type == GGML_TYPE_AIT3_U      || w_type == GGML_TYPE_AIT4_U || w_type == GGML_TYPE_AIT5_U);
    if (!is_u2_512 && !is_u2_640 && !is_u_128) {
        return false;
    }
    if (is_u2_512 && ((K % 512) != 0 || xsh != 1)) {
        return false;
    }
    if (is_u2_640 && (K % 640) != 0) {
        return false;
    }
    if (W == nullptr || Xq == nullptr || Xs == nullptr || Y == nullptr ||
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(Xq)) & 15u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }
    if (ai4ig_env() == 2 && !ggml_cuda_igemm_vram_ok(ctx.device)) {
        return false;
    }
    // Fragment scratch = M_strip*K bytes. Balanced strips of whole 128-row tiles under the cap (gate / up of a 6656 x 19968
    // layer = 133 MB in 3 strips at the 48 MiB default; GGML_CUDA_AI4_IGEMM_STRIP_MB overrides).
    static const size_t cap = []() {
        const char * e = std::getenv("GGML_CUDA_AI4_IGEMM_STRIP_MB");
        const int64_t mb = e ? std::strtoll(e, nullptr, 10) : 48;
        return (size_t) std::min<int64_t>(std::max<int64_t>(8, mb), 16384) << 20;
    }();
    const size_t uK = (size_t) K;
    const int tiles = (M + 127)/128;
    const int max_tiles = (int) std::max<size_t>(1, cap/(128*uK));
    const int n_strips = (tiles + max_tiles - 1)/max_tiles;
    const int strip_tiles = (tiles + n_strips - 1)/n_strips;
    const int m_strip = std::min(M, strip_tiles*128);

    ggml_cuda_pool_alloc<int8_t> dec(ctx.pool(), (size_t) m_strip*uK);
    if (dec.get() == nullptr || (reinterpret_cast<uintptr_t>(dec.get()) & 15u) != 0u) {
        return false;
    }
    auto run_lay = [&](auto lay_tag) {
        constexpr int LAY = decltype(lay_tag)::value;
        const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);
        int strips = 0;
        for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
            const int m_cur = std::min(m_strip, M - m0);
            if (xsh == 1) {
                ai4ig::launch_strip<LAY, 1>(W + (int64_t) (m0/16)*sbytes, (uint4 *) dec.get(), Xq, Xs, Y + m0, M,
                                            m_cur, N, K, stream);
            } else {
                ai4ig::launch_strip<LAY, 0>(W + (int64_t) (m0/16)*sbytes, (uint4 *) dec.get(), Xq, Xs, Y + m0, M,
                                            m_cur, N, K, stream);
            }
        }
        g_ai4ig_strips.fetch_add(strips, std::memory_order_relaxed);
    };
    auto run_lay_x1 = [&](auto lay_tag) {
        constexpr int LAY = decltype(lay_tag)::value;
        const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);
        int strips = 0;
        for (int m0 = 0; m0 < M; m0 += m_strip, ++strips) {
            const int m_cur = std::min(m_strip, M - m0);
            ai4ig::launch_strip<LAY, 1>(W + (int64_t) (m0/16)*sbytes, (uint4 *) dec.get(), Xq, Xs, Y + m0, M,
                                        m_cur, N, K, stream);
        }
        g_ai4ig_strips.fetch_add(strips, std::memory_order_relaxed);
    };
    switch (w_type) {
        case GGML_TYPE_AIT2_U2_512: run_lay_x1(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{}); break;
        case GGML_TYPE_AIT3_U2_512: run_lay_x1(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{}); break;
        case GGML_TYPE_AIT4_U2_512: run_lay_x1(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{}); break;
        case GGML_TYPE_AIT5_U:      run_lay   (std::integral_constant<int, ai4k::LAY_AIT5_U>{});      break;
        case GGML_TYPE_AIT2_U:      run_lay   (std::integral_constant<int, ai4k::LAY_AIT2_U>{});      break;
        case GGML_TYPE_AIT3_U:      run_lay   (std::integral_constant<int, ai4k::LAY_AIT3_U>{});      break;
        case GGML_TYPE_AIT4_U:      run_lay   (std::integral_constant<int, ai4k::LAY_AIT4_U>{});      break;
        case GGML_TYPE_AIT2_U2:     run_lay   (std::integral_constant<int, ai4k::LAY_AIT2_U2>{});     break;
        case GGML_TYPE_AIT3_U2:     run_lay   (std::integral_constant<int, ai4k::LAY_AIT3_U2>{});     break;
        case GGML_TYPE_AIT4_U2:     run_lay   (std::integral_constant<int, ai4k::LAY_AIT4_U2>{});     break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai4ig_fires.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_type, W, Xq, Xs, Y, M, N, K, xsh, stream);
    return false;
#endif
}
