#include "wstable.cuh"

#include <atomic>
#include <cstdlib>

uint32_t ggml_cuda_wstable_mask() {
    static const uint32_t mask = [] {
        const char * e = getenv("GGML_CUDA_WSTABLE");
        if (e == nullptr || *e == '\0') {
            return 0u;
        }
        char * end = nullptr;
        const unsigned long v = strtoul(e, &end, 0);
        if (end == e || *end != '\0') {
            GGML_LOG_WARN("WSTABLE: invalid GGML_CUDA_WSTABLE=\"%s\"; disabled\n", e);
            return 0u;
        }
        return (uint32_t) (v & GGML_CUDA_WSTABLE_ALL_BITS);
    }();
    return mask;
}

bool ggml_cuda_wstable_make_plan(int64_t T, int max_w, int min_w, ggml_cuda_wstable_plan & plan, int64_t t_min) {
    if (t_min < 2 || T < t_min || T > GGML_CUDA_WSTABLE_MAX_T || max_w < 1 || max_w > 8 || min_w < 1 || min_w > max_w) {
        return false;
    }
    const int n = (int) ((T + max_w - 1) / max_w);
    if (n < 1 || n > GGML_CUDA_WSTABLE_MAX_SLICES) {
        return false;
    }
    const int base = (int) (T / n);
    const int rem  = (int) (T % n);
    if (base < min_w || base + (rem > 0 ? 1 : 0) > max_w) {
        return false;
    }
    plan.n = n;
    int cur = 0;
    for (int s = 0; s < n; ++s) {
        const int w = base + (s < rem ? 1 : 0);
        plan.off[s] = cur;
        plan.len[s] = w;
        cur += w;
    }
    return cur == (int) T;
}

void ggml_cuda_wstable_log_once(uint32_t bit, const char * tag, int64_t T, const ggml_cuda_wstable_plan & plan) {
    int idx = -1;
    for (int b = 0; b < 7; ++b) {
        if (bit == (1u << b)) {
            idx = b;
            break;
        }
    }
    if (idx < 0 || T < 1 || T > 64 || plan.n < 1) {
        return;
    }
    static std::atomic<uint64_t> logged[7];
    const uint64_t tbit = 1ull << (uint64_t) (T - 1);
    if ((logged[idx].fetch_or(tbit, std::memory_order_relaxed) & tbit) == 0ull) {
        const int w_max = plan.len[0];
        const int w_min = plan.len[plan.n - 1];
        GGML_LOG_INFO("WSTABLE %s (bit %u): T=%d as %d slices (%d..%d cols)\n",
            tag, bit, (int) T, plan.n, w_min, w_max);
    }
}
