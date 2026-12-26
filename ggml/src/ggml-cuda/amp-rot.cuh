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

// amp_rotate<1> for a row held by four lanes, lane t values 8 i + 2 t and 8 i + 2 t + 1 (tensor core fragments): the same operations in the same order
static __device__ __forceinline__ void amp_rotate_back4(float (&v)[16][2], const int t) {
    const auto flip = [](const float x, const uint32_t bit) { return __uint_as_float(__float_as_uint(x) ^ (bit << 31)); };
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t s = TURBO_WHT_SIGNBITS2[i/4] >> (8*(i%4) + 2*t);
        const float a = flip(v[i][0], s & 1u), b = flip(v[i][1], (s >> 1) & 1u);
        v[i][0] = a + b;
        v[i][1] = a - b;
#pragma unroll
        for (int m = 1; m <= 2; m <<= 1) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i][0], m), q = __shfl_xor_sync(0xffffffffu, v[i][1], m);
            v[i][0] = t & m ? p - v[i][0] : v[i][0] + p;
            v[i][1] = t & m ? q - v[i][1] : v[i][1] + q;
        }
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & m) == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float a = v[i][j], b = v[i | m][j];
                    v[i][j]     = a + b;
                    v[i | m][j] = a - b;
                }
            }
        }
    }
    constexpr float norm = 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t s = TURBO_WHT_SIGNBITS1[i/4] >> (8*(i%4) + 2*t);
        v[i][0] = flip(v[i][0]*norm, s & 1u);
        v[i][1] = flip(v[i][1]*norm, (s >> 1) & 1u);
    }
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

// every 256 channels by themselves
template <int SIDES>
static __device__ __forceinline__ void amp_rotate_sides(float4 (&x)[SIDES], const int lane) {
#pragma unroll
    for (int e = 0; e < SIDES; e += 2) {
        amp_rotate256(*(float4 (*)[2]) &x[e], lane);
    }
}

// One warp holds a head of 128, lane i of four values: v[0], v[1] and v[2], v[3] of the 32-value blocks b0 and b1 (the same one if the four lie together).
// As quantize_f32_q8_0_block
template <bool APART>
static __device__ __forceinline__ void amp_sjp_store(const float4 v, const bool q8, char * dst, const int lane) {
    if (!q8) {
        const half2    h[2] = { __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w) };
        const uint32_t a = reinterpret_cast<const uint32_t &>(h[0]), b = reinterpret_cast<const uint32_t &>(h[1]);
        if constexpr (APART) {
            ((uint32_t *) dst)[lane]      = a;
            ((uint32_t *) dst)[32 + lane] = b;
        } else {
            ((uint2 *) dst)[lane] = make_uint2(a, b);
        }
        return;
    }
    constexpr int BLOCK = 2 + 32, LANES = APART ? 16 : 8;
    float m0 = fmaxf(fabsf(v.x), fabsf(v.y)), m1 = fmaxf(fabsf(v.z), fabsf(v.w));
    if constexpr (!APART) {
        m0 = fmaxf(m0, m1);
    }
#pragma unroll
    for (int k = LANES/2; k > 0; k >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, k));
        if constexpr (APART) {
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, k));
        }
    }
    const auto two = [](const float a, const float b, const float id) { return (uint16_t) (((int) roundf(a*id) & 0xff) | ((int) roundf(b*id) & 0xff) << 8); };
    const int   b  = lane/LANES, i = lane % LANES;
    const float d0 = m0/((1 << 7) - 1), id0 = d0 ? 1.0f/d0 : 0.0f;
    char * const p = dst + b*BLOCK;
    if (i == 0) {
        *(half *) p = __float2half(d0);
    }
    if constexpr (APART) {
        const float d1 = m1/((1 << 7) - 1), id1 = d1 ? 1.0f/d1 : 0.0f;
        if (i == 0) {
            *(half *) (p + 2*BLOCK) = __float2half(d1);
        }
        *(uint16_t *) (p + 2 + 2*i)           = two(v.x, v.y, id0);
        *(uint16_t *) (p + 2*BLOCK + 2 + 2*i) = two(v.z, v.w, id1);
    } else {
        *(uint16_t *) (p + 2 + 4*i) = two(v.x, v.y, id0);
        *(uint16_t *) (p + 4 + 4*i) = two(v.z, v.w, id0);
    }
}
