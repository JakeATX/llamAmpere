#pragma once
// The 128-point rotation of the SJ-KVaRN cache for one warp (amp-sj.cu: queries and results, amp-qkv.cu: K and V on their way into the cache)
#include "common.cuh"
#include "turbo-quant.cuh"

// signs, 128-point Hadamard, signs; one warp per vector, lane holds values 4*lane .. (same operations and order as turbo-wht.cu)
template <int back>
static __device__ __forceinline__ float4 amp_rotate(float4 v, const int lane) {
    const auto flip = [](const float x, const uint32_t bit) { return __uint_as_float(__float_as_uint(x) ^ (bit << 31)); };
    const uint32_t s0 = (back ? TURBO_WHT_SIGNBITS2 : TURBO_WHT_SIGNBITS1)[lane >> 3] >> (4*(lane & 7));
    const uint32_t s1 = (back ? TURBO_WHT_SIGNBITS1 : TURBO_WHT_SIGNBITS2)[lane >> 3] >> (4*(lane & 7));
    v = make_float4(flip(v.x, s0 & 1u), flip(v.y, (s0 >> 1) & 1u), flip(v.z, (s0 >> 2) & 1u), flip(v.w, (s0 >> 3) & 1u));
    v = make_float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = make_float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float4 p = make_float4(__shfl_xor_sync(0xffffffffu, v.x, m), __shfl_xor_sync(0xffffffffu, v.y, m),
                __shfl_xor_sync(0xffffffffu, v.z, m), __shfl_xor_sync(0xffffffffu, v.w, m));
        const bool hi = (lane & m) != 0;
        v = make_float4(hi ? p.x - v.x : v.x + p.x, hi ? p.y - v.y : v.y + p.y, hi ? p.z - v.z : v.z + p.z, hi ? p.w - v.w : v.w + p.w);
    }
    constexpr float norm = 0.08838834764831845f; // 1/sqrt(128)
    return make_float4(flip(v.x*norm, s1 & 1u), flip(v.y*norm, (s1 >> 1) & 1u), flip(v.z*norm, (s1 >> 2) & 1u), flip(v.w*norm, (s1 >> 3) & 1u));
}

// The plain 256-point rotation (Hadamard, no signs: its own inverse) of heads of 256; one warp per vector, v[0] holds values 4*lane .., v[1] values
// 128 + 4*lane .. (same operations and order as k_turbo_wht_f32_plain256)
static __device__ __forceinline__ void amp_rotate256(float4 (&v)[2], const int lane) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float4 a = make_float4(v[e].x + v[e].y, v[e].x - v[e].y, v[e].z + v[e].w, v[e].z - v[e].w);
        v[e] = make_float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float4 p = make_float4(__shfl_xor_sync(0xffffffffu, v[e].x, m), __shfl_xor_sync(0xffffffffu, v[e].y, m),
                    __shfl_xor_sync(0xffffffffu, v[e].z, m), __shfl_xor_sync(0xffffffffu, v[e].w, m));
            v[e] = make_float4(hi ? p.x - v[e].x : v[e].x + p.x, hi ? p.y - v[e].y : v[e].y + p.y, hi ? p.z - v[e].z : v[e].z + p.z, hi ? p.w - v[e].w : v[e].w + p.w);
        }
    }
    const float4 a = v[0], b = v[1];
    v[0] = make_float4(0.0625f*(a.x + b.x), 0.0625f*(a.y + b.y), 0.0625f*(a.z + b.z), 0.0625f*(a.w + b.w));
    v[1] = make_float4(0.0625f*(a.x - b.x), 0.0625f*(a.y - b.y), 0.0625f*(a.z - b.z), 0.0625f*(a.w - b.w));
}
