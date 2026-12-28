#pragma once
#include "amp-iq-types.cuh"

// Q8_0 with an F32 activation: lane l takes values 8*(l%4) .. of block l/4 of eight. The weights start on any even byte: the two aligned words around them
struct amp_q8_0f {
    static constexpr ggml_type type = GGML_TYPE_Q8_0;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_NONE;
    static constexpr int qk = 32, step = 8, bs = sizeof(block_q8_0);
    struct lane { int q; };
    struct act { float4 a, b; };
    struct hot { uint2 lo, hi; uint32_t d; };

    static __device__ __forceinline__ lane mk_lane(const int i) { return { i & 3 }; }
    static __device__ __forceinline__ int  blk(const int i) { return i >> 2; }
    static __device__ __forceinline__ uint32_t off(const char * b, const lane & L) { return (uint32_t) (((uintptr_t) b + 2 + 8*L.q) & 7); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        const uint32_t o = off(b, L);
        const char *   p = b + 2 + 8*L.q - o;
        w.lo = __ldg((const uint2 *) p);
        w.hi = __ldg((const uint2 *) (p + (o ? 8 : 0)));
        w.d  = __ldg((const uint16_t *) b);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int, const int k, const lane & L) {
        const float4 * p = (const float4 *) a + 8*k + 2*L.q;
        return { __ldg(p), __ldg(p + 1) };
    }
    static __device__ __forceinline__ float val(const uint32_t u, const uint32_t sel) { return __uint_as_float(__byte_perm(u, 0x4B000000u, sel)) - 8388736.0f; }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char * b) {
        const uint32_t o  = off(b, L);
        const uint32_t w0 = o & 4 ? w.lo.y : w.lo.x, w1 = o & 4 ? w.hi.x : w.lo.y, w2 = o & 4 ? w.hi.y : w.hi.x;
        const uint32_t u0 = __funnelshift_r(w0, w1, 8*(o & 3)) ^ 0x80808080u, u1 = __funnelshift_r(w1, w2, 8*(o & 3)) ^ 0x80808080u;
        float p = val(u0, 0x7540)*y.a.x;
        p = fmaf(val(u0, 0x7541), y.a.y, p);
        p = fmaf(val(u0, 0x7542), y.a.z, p);
        p = fmaf(val(u0, 0x7543), y.a.w, p);
        p = fmaf(val(u1, 0x7540), y.b.x, p);
        p = fmaf(val(u1, 0x7541), y.b.y, p);
        p = fmaf(val(u1, 0x7542), y.b.z, p);
        p = fmaf(val(u1, 0x7543), y.b.w, p);
        half h;
        *(uint16_t *) &h = (uint16_t) w.d;
        return __half2float(h)*p;
    }
};
