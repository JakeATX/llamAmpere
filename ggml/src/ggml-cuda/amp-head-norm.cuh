#pragma once
// Sum of the squares of a head of 128 (N = 1) or 256 values (N = 2) by one warp, in the order of rms_norm_rows_f32 and rms_norm_f32<256> (norm.cu): there lane j
// of part w holds value 32*w + j, the lanes of a part are added first, highest bit of j first, then the parts. Here lane l holds values 4*l .. 4*l + 3, and
// 128 + 4*l .. in v[1]. Products by __fmul_rn: they must not melt into the sums.
#include "common.cuh"

template <int N>
static __device__ __forceinline__ float amp_head_squares(const float4 (&v)[N]) {
    static_assert(N == 1 || N == 2, "heads of 128 or 256");
    float s[4*N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        s[4*k]     = __fmul_rn(v[k].x, v[k].x);
        s[4*k + 1] = __fmul_rn(v[k].y, v[k].y);
        s[4*k + 2] = __fmul_rn(v[k].z, v[k].z);
        s[4*k + 3] = __fmul_rn(v[k].w, v[k].w);
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) {
#pragma unroll
        for (int e = 0; e < 4*N; ++e) {
            s[e] += __shfl_xor_sync(0xffffffffu, s[e], m);
        }
    }
    float t = (s[0] + s[2]) + (s[1] + s[3]); // of part lane/8
    if constexpr (N == 2) {
        t += (s[4] + s[6]) + (s[5] + s[7]);  // and of part 4 + lane/8
    }
    t += __shfl_xor_sync(0xffffffffu, t, 16);
    t += __shfl_xor_sync(0xffffffffu, t, 8);
    return t;
}
