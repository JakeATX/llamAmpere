#pragma once
// Counter-based noise for GGML_OP_GUMBEL_SAMPLE, shared by the CPU reference and the CUDA kernels so both draw the
// same noise from the same key: Philox4x32-10, element i uses lane (i & 3) of block (i >> 2).
// u in (0, 1) open on both ends (23 bits + half step), Gumbel noise g = -log(-log(u)).

#include <stdint.h>
#include <math.h>

#if defined(__CUDACC__)
#define GGML_GUMBEL_HD __host__ __device__ __forceinline__
#else
#define GGML_GUMBEL_HD static inline
#endif

struct ggml_gumbel_u4 { uint32_t v[4]; };

GGML_GUMBEL_HD uint32_t ggml_gumbel_mulhilo(uint32_t a, uint32_t b, uint32_t * hi) {
    const uint64_t p = (uint64_t) a * (uint64_t) b;
    *hi = (uint32_t) (p >> 32);
    return (uint32_t) p;
}

GGML_GUMBEL_HD struct ggml_gumbel_u4 ggml_gumbel_philox(uint32_t c0, uint32_t key0, uint32_t key1) {
    uint32_t x0 = c0, x1 = 0, x2 = 0, x3 = 0;
    uint32_t k0 = key0, k1 = key1;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0, hi1;
        const uint32_t lo0 = ggml_gumbel_mulhilo(0xD2511F53u, x0, &hi0);
        const uint32_t lo1 = ggml_gumbel_mulhilo(0xCD9E8D57u, x2, &hi1);
        const uint32_t n0 = hi1 ^ x1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ x3 ^ k1;
        const uint32_t n3 = lo0;
        x0 = n0; x1 = n1; x2 = n2; x3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    struct ggml_gumbel_u4 r;
    r.v[0] = x0; r.v[1] = x1; r.v[2] = x2; r.v[3] = x3;
    return r;
}

// 23 bits + half a step: (k + 0.5) is exact in a float for k < 2^23 (24 bits would round k + 0.5 up to 2^24 for the top k,
// giving u = 1.0 and an infinite noise value); u stays in [2^-24, 1 - 2^-24], so -log(-log(u)) is finite.
GGML_GUMBEL_HD float ggml_gumbel_unit(uint32_t bits) {
    return ((float) (bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

// double-precision logs: nvcc's fast-math lowers logf() to lg2.approx (error ~2^-22), which near u = 1 is larger than
// -log(u) itself (2^-24), so the inner log could be zero, negative or wrong. A double log is exact enough there and the
// same on the host and the device.
GGML_GUMBEL_HD float ggml_gumbel_noise(uint32_t bits) {
    return (float) -log(-log((double) ggml_gumbel_unit(bits)));
}
