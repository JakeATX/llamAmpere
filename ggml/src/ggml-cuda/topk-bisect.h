#pragma once

// Exact top-k by bisection over unique 64-bit keys, shared by the CUDA kernels and the CPU test.
// A key is the ordered float bits over (ncols-1-col): a larger key is a larger value and, on equal values, the lower
// column, so the k largest keys are the first k of a stable descending sort (-0 ranks as +0).

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define GGML_TOPK_BISECT_HD __host__ __device__ __forceinline__
#else
#define GGML_TOPK_BISECT_HD inline
#endif

#define GGML_TOPK_BISECT_KMAX  128
#define GGML_TOPK_BISECT_TILE  4096
#define GGML_TOPK_BISECT_NCAND 8192

GGML_TOPK_BISECT_HD uint64_t ggml_topk_bisect_key(const float v, const int col, const int ncols) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    b = b == 0x80000000u ? 0u : b;
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col);
}

// largest t with count_ge(t) >= k; stops early once exactly k keys are >= t (the same set as the full search)
template <typename F>
GGML_TOPK_BISECT_HD uint64_t ggml_topk_bisect_threshold(F count_ge, const int k) {
    uint64_t t = 0;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t c = t | ((uint64_t) 1 << bit);
        const int      n = count_ge(c);
        if (n >= k) {
            t = c;
            if (n == k) {
                break;
            }
        }
    }
    return t;
}

GGML_TOPK_BISECT_HD bool ggml_topk_bisect_fits(const int64_t ncols, const int64_t nrows, const int64_t k) {
    const int64_t ntiles = (ncols + GGML_TOPK_BISECT_TILE - 1) / GGML_TOPK_BISECT_TILE;
    return ncols > 2*GGML_TOPK_BISECT_TILE && ncols <= INT32_MAX && k >= 1 && k <= GGML_TOPK_BISECT_KMAX &&
        ntiles * k <= GGML_TOPK_BISECT_NCAND && nrows >= 1 && nrows <= 65535;
}
