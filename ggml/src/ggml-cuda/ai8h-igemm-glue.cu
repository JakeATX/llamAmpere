// fork G15PF: ggml entry of the AI8H dense prefill IGEMM (ai8h-igemm.cuh). Default ON for N >= 512 tokens on SM 8.0 / 8.6
// when the grid fills the GPU; GGML_CUDA_AI8H_IGEMM=0 is the kill switch (back to k_ai8h_coop). Bit-identical output.

#include "ai8h-igemm-glue.cuh"
#include "ai8h-igemm.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static std::atomic<uint64_t> g_ai8hig_fires{ 0 };

static void ai8hig_log_stats() {
    fprintf(stderr, "[ai8h-igemm] GGML_CUDA_AI8H_IGEMM fires=%llu\n", (unsigned long long) g_ai8hig_fires.load(std::memory_order_relaxed));
}

static int ai8hig_env() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AI8H_IGEMM");
        const int on = (e == nullptr || e[0] == '\0') ? (ggml_defaults_legacy() ? 0 : 1) : std::atoi(e);
        if (on) {
            std::atexit(ai8hig_log_stats);
        }
        return on;
    }();
    return v;
}

bool ggml_cuda_ai8h_igemm_on() {
    return ai8hig_env() != 0;
}

bool ggml_cuda_ai8h_igemm_try(
        int device,
        const void * W,
        const int8_t * Xq,
        const float * Xs,
        float * Y,
        int M,
        int N,
        int K,
        int xs_stride,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!ggml_cuda_ai8h_igemm_on()) {
        return false;
    }
    if (N < 512 || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 128) != 0 || xs_stride < N || (xs_stride % 4) != 0) {
        return false;
    }
    if (W == nullptr || Xq == nullptr || Xs == nullptr || Y == nullptr ||
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(Xq) | reinterpret_cast<uintptr_t>(Xs)) & 15u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }
    // one 128 x 128 CTA per SM: narrow weights (attn_k / attn_v, M = 256) leave most SMs idle, keep k_ai8h_coop there
    const int64_t ctas = (int64_t) ((M + ai8ig::BM - 1)/ai8ig::BM)*((N + ai8ig::BN - 1)/ai8ig::BN);
    if (ctas < 2*(int64_t) ggml_cuda_info().devices[device].nsm) {
        return false;
    }
    ai8ig::launch_gemm((const uint8_t *) W, Xq, Xs, Y, M, N, K, xs_stride, stream);
    CUDA_CHECK(cudaGetLastError());
    g_ai8hig_fires.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(device, W, Xq, Xs, Y, M, N, K, xs_stride, stream);
    return false;
#endif
}
