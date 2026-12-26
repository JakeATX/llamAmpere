#pragma once
// One head of 128 of a token on its way into an SJ-KVaRN 4/4 cache of paired heads, or the query against it: bias, norm, rotation by position, rotation of the cache.
// A warp holds the head in its lanes (amp-sjp.cu: a launch of its own, amp-fa-kernel.cuh: where the attention loads its queries)
#include "amp-rot.cuh"

struct amp_sjp_row {
    const float *   x;     // [128, H, T]
    const float *   bias;
    const float *   gamma; // or nullptr: no norm
    float           eps;
    const int32_t * pos;
    const float *   freq_factors;
    int             H, T;
    int             mode; // 0 pairs (2i, 2i + 1), 1 pairs (i, i + 64), -1 no rope
    float           freq_scale, ext_factor, attn_factor, corr0, corr1, theta_scale;
};

// as rope_neox and rope_norm
static __device__ __forceinline__ void amp_sjp_turn(const amp_sjp_row & a, const int tok, const int pair, const float power, float & c, float & s) {
    const float base   = a.pos[tok]*power; // powf(theta_scale, pair)
    const float extrap = a.freq_factors ? base/a.freq_factors[pair] : base;
    const float interp = a.freq_scale*extrap;
    float theta = interp, mscale = a.attn_factor;
    if (a.ext_factor != 0.0f) {
        const float y   = (pair - a.corr0)/max(0.001f, a.corr1 - a.corr0);
        const float mix = (1.0f - min(1.0f, max(0.0f, y)))*a.ext_factor;
        theta   = interp*(1 - mix) + extrap*mix;
        mscale *= 1.0f + 0.1f*logf(1.0f/a.freq_scale);
    }
    c = cosf(theta)*mscale;
    s = sinf(theta)*mscale;
}

// amp_rotate<0> for a lane that holds values 2l, 2l + 1, 64 + 2l, 65 + 2l: the same sums, bit 6 of the index ahead of bits 1 to 5
static __device__ __forceinline__ float4 amp_sjp_rotate_apart(float4 v, const int lane) {
    const auto flip = [](const float x, const uint32_t bit) { return __uint_as_float(__float_as_uint(x) ^ (bit << 31)); };
    const int w = lane >> 4, b = 2*(lane & 15);
    const uint32_t s0 = (uint32_t) TURBO_WHT_SIGNBITS1[w] >> b, s1 = (uint32_t) TURBO_WHT_SIGNBITS1[w + 2] >> b;
    const uint32_t t0 = (uint32_t) TURBO_WHT_SIGNBITS2[w] >> b, t1 = (uint32_t) TURBO_WHT_SIGNBITS2[w + 2] >> b;
    v = make_float4(flip(v.x, s0 & 1u), flip(v.y, (s0 >> 1) & 1u), flip(v.z, s1 & 1u), flip(v.w, (s1 >> 1) & 1u));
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
    return make_float4(flip(v.x*norm, t0 & 1u), flip(v.y*norm, (t0 >> 1) & 1u), flip(v.z*norm, t1 & 1u), flip(v.w*norm, (t1 >> 1) & 1u));
}

static __device__ __forceinline__ float4 amp_sjp_get(const float * row, const bool apart, const int lane) {
    if (!apart) {
        return *(const float4 *) (row + 4*lane);
    }
    const float2 a = *(const float2 *) (row + 2*lane), b = *(const float2 *) (row + 64 + 2*lane);
    return make_float4(a.x, a.y, b.x, b.y);
}

struct amp_sjp_lane { // what a lane keeps from row to row
    bool   apart;
    float  power[2];
    float4 g1;
    __device__ __forceinline__ amp_sjp_lane(const amp_sjp_row & a, const int lane) :
        apart(a.mode == 1), power{ a.mode >= 0 ? powf(a.theta_scale, (float) (2*lane)) : 0.0f, a.mode >= 0 ? powf(a.theta_scale, (float) (2*lane + 1)) : 0.0f },
        g1(a.gamma ? amp_sjp_get(a.gamma, a.mode == 1, lane) : float4{}) {}
};

struct amp_sjp_angle { float c[2], s[2]; };
static __device__ __forceinline__ amp_sjp_angle amp_sjp_angles(const amp_sjp_row & a, const amp_sjp_lane & l, const int tok, const int lane) {
    amp_sjp_angle r = {};
    if (a.mode >= 0) {
        amp_sjp_turn(a, tok, 2*lane,     l.power[0], r.c[0], r.s[0]);
        amp_sjp_turn(a, tok, 2*lane + 1, l.power[1], r.c[1], r.s[1]);
    }
    return r;
}

// head h of a token whose heads start at x. The lane gets values 2l, 2l + 1, 64 + 2l, 65 + 2l if l.apart, else 4l to 4l + 3. CACHE = false: without the rotation of the cache
template <bool CACHE = true>
static __device__ __forceinline__ float4 amp_sjp_head(const amp_sjp_row & a, const amp_sjp_lane & l, const amp_sjp_angle & r, const float * x, const int h, const int lane) {
    float4 v = amp_sjp_get(x + h*128, l.apart, lane);
    if (a.bias) {
        const float4 b = amp_sjp_get(a.bias + h*128, l.apart, lane);
        v = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
    }
    if (a.gamma) { // as amp_qkp_kernel
        const float s2 = rsqrtf(warp_reduce_sum<32>(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w)/128 + a.eps);
        v = make_float4(s2*v.x*l.g1.x, s2*v.y*l.g1.y, s2*v.z*l.g1.z, s2*v.w*l.g1.w);
    }
    if (l.apart) { // pairs (x, z) and (y, w)
        v = make_float4(v.x*r.c[0] - v.z*r.s[0], v.y*r.c[1] - v.w*r.s[1], v.x*r.s[0] + v.z*r.c[0], v.y*r.s[1] + v.w*r.c[1]);
        return CACHE ? amp_sjp_rotate_apart(v, lane) : v;
    }
    if (a.mode == 0) { // pairs (x, y) and (z, w)
        v = make_float4(v.x*r.c[0] - v.y*r.s[0], v.x*r.s[0] + v.y*r.c[0], v.z*r.c[1] - v.w*r.s[1], v.z*r.s[1] + v.w*r.c[1]);
    }
    return CACHE ? amp_rotate<0>(v, lane) : v;
}
