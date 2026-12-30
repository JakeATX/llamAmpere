#pragma once
// GGML_CUDA_AMP_COUNT=1: at exit, how often each kernel route below ran (a fused group counts once, a captured graph once), so that a quality row can prove
// that its two settings used different kernels
#include <atomic>
#include <cstdio>
#include <cstdlib>

enum ggml_cuda_amp_route {
    GGML_CUDA_AMP_ROUTE_SJ_FEW_FA,    // 9 to 1,023 tokens on an SJ-KVaRN 4/4 cache of 256-wide heads: records expanded once, few-token kernel
    GGML_CUDA_AMP_ROUTE_SJ_FEW_F16,   // expanded once, plain F16 kernel
    GGML_CUDA_AMP_ROUTE_SJ_FEW_INT8,  // expanded once, int8 keys
    GGML_CUDA_AMP_ROUTE_SJ_FEW_TILES, // each tile decodes its records
    GGML_CUDA_AMP_ROUTE_EXPERTS_MX,   // products by experts, 9 or more tokens: amp-mx
    GGML_CUDA_AMP_ROUTE_EXPERTS_VAR,  // moe-prefill-var
    GGML_CUDA_AMP_ROUTE_EXPERTS_ANY,  // the general product
    GGML_CUDA_AMP_ROUTE_EXPERTS_MEW,  // amp-mew, 9 to 32 tokens
    GGML_CUDA_AMP_ROUTES,
};

inline void ggml_cuda_amp_count(const ggml_cuda_amp_route route) {
    static std::atomic<long long> n[GGML_CUDA_AMP_ROUTES];
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_COUNT");
        const bool on = e && atoi(e) != 0;
        if (on) {
            atexit([] {
                fprintf(stderr, "[AMP_COUNT] attention of 9 to 1023 tokens on 256-wide SJ-KVaRN heads: once expanded %lld few-token kernel, %lld plain F16, %lld int8 keys; %lld by tiles | "
                        "expert products of 9 or more tokens: %lld amp-mx, %lld prefill-var, %lld general, %lld amp-mew\n", n[0].load(), n[1].load(), n[2].load(), n[3].load(), n[4].load(), n[5].load(), n[6].load(), n[7].load());
            });
        }
        return on;
    }();
    if (on) {
        n[route].fetch_add(1, std::memory_order_relaxed);
    }
}
