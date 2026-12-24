#pragma once
// Weight types of the amp-mv kernels (amp-mv.cuh): per-lane constants, aligned loads of one step, and the dot of one step.
#include "amp-mv.cuh"

static __device__ __forceinline__ float amp_lo(const uint32_t h) {
    half2 v;
    memcpy(&v, &h, sizeof(v));
    return __low2float(v);
}
static __device__ __forceinline__ float amp_hi(const uint32_t h) {
    half2 v;
    memcpy(&v, &h, sizeof(v));
    return __high2float(v);
}

// Exact int to float for |i| < 2^22 without the conversion unit: compute capability 8.6 converts 16 lanes per clock and SM, but
// adds 64 integer and 128 FP32 lanes (CUDA C++ Programming Guide 5.4.1, table 4). The integer is added to the mantissa of
// 1.5*2^23, and the addend folds into the multiply-add or the dp4a accumulator that produces it.
#define AMP_I2F_BIAS GGML_CUDA_AMP_I2F_BIAS
static __device__ __forceinline__ float amp_i2f(const int biased) {
    return __int_as_float(biased) - 12582912.0f;
}

// ---- weight types. lane: per-thread constants; hot: the weight words of one step; act: the activation words of one step.
// A warp step covers `step` blocks, thread i works on block `blk(i)` of the step.

struct amp_act_k64 {
    int4   u;
    float4 f;
};

struct amp_lane_k {
    int  t;    // lane in the 256-value superblock, 16 lanes of 16 values
    int  j;    // 64-value group
    int  shs;  // shift to the two 6-bit scales
    int  shm;  // shift to the 6-bit min of the lane pair
    int  rot;  // Q5_K: rotation that brings the fifth bits to bit 4
    bool lo;   // groups 0 and 1 keep the low six bits of their scale bytes, groups 2 and 3 are split over two words
    bool ms;   // which 32-value half of the group this lane adds the min term for (two lanes per half, hence the 0.5)
};

static __device__ __forceinline__ amp_lane_k amp_mk_lane_k(const int i) {
    amp_lane_k L;
    L.t   = i & 15;
    L.j   = L.t >> 2;
    L.shs = 16 * (L.j & 1);
    L.shm = 8 * ((L.t >> 1) & 3);
    L.rot = (4 - 2*L.j) & 31;
    L.lo  = L.j < 2;
    L.ms  = (L.t >> 1) & 1;
    return L;
}

static __device__ __forceinline__ amp_act_k64 amp_load_act_k64(const char * act, const int K, const int blk, const amp_lane_k & L) {
    amp_act_k64 a;
    a.u = __ldg((const int4 *) act + blk*16 + L.t);
    a.f = __ldg((const float4 *) (act + K) + blk*4 + L.j);
    return a;
}

// dm (2 x F16), 6-bit scales and mins of Q4_K / Q5_K: s = the 16-byte head of the superblock
static __device__ __forceinline__ float amp_scale_k(const uint4 & s, const int d0, const int d1, const amp_act_k64 & a, const amp_lane_k & L) {
    uint32_t S;
    uint32_t M;
    if (L.lo) {
        S = s.y & 0x3f3f3f3fu;
        M = s.z & 0x3f3f3f3fu;
    } else {
        S = ( s.w       & 0x0f0f0f0fu) | ((s.y >> 2) & 0x30303030u);
        M = ((s.w >> 4) & 0x0f0f0f0fu) | ((s.z >> 2) & 0x30303030u);
    }
    S >>= L.shs;
    const float v = a.f.x * amp_i2f(d0 * (int) (S & 0xff) + AMP_I2F_BIAS) + a.f.y * amp_i2f(d1 * (int) ((S >> 8) & 0xff) + AMP_I2F_BIAS);
    const float m = (L.ms ? a.f.w : a.f.z) * amp_i2f((int) ((M >> L.shm) & 0xff) | AMP_I2F_BIAS);
    return amp_lo(s.x)*v - amp_hi(s.x)*m;
}

struct amp_q4_k {
    static constexpr ggml_type type = GGML_TYPE_Q4_K;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_K64;
    static constexpr int qk = 256, step = 2, bs = sizeof(block_q4_K);
    typedef amp_lane_k  lane;
    typedef amp_act_k64 act;
    struct hot { uint4 s; int2 q; };

    static __device__ __forceinline__ lane mk_lane(const int i) { return amp_mk_lane_k(i); }
    static __device__ __forceinline__ int  blk(const int i) { return i >> 4; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.s = __ldg((const uint4 *) b);
        w.q = __ldg((const int2 *) (b + 16) + L.t);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane & L) { return amp_load_act_k64(a, K, k, L); }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane & L, const char *) {
        const int m4 = 0x0F0F0F0F;
        const int d0 = __dp4a( w.q.y       & m4, a.u.y, __dp4a( w.q.x       & m4, a.u.x, 0));
        const int d1 = __dp4a((w.q.y >> 4) & m4, a.u.w, __dp4a((w.q.x >> 4) & m4, a.u.z, 0));
        return amp_scale_k(w.s, d0, d1, a, L);
    }
};

struct amp_q5_k {
    static constexpr ggml_type type = GGML_TYPE_Q5_K;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_K64;
    static constexpr int qk = 256, step = 2, bs = sizeof(block_q5_K);
    typedef amp_lane_k  lane;
    typedef amp_act_k64 act;
    struct hot { uint4 s; int2 h; int2 q; };

    static __device__ __forceinline__ lane mk_lane(const int i) { return amp_mk_lane_k(i); }
    static __device__ __forceinline__ int  blk(const int i) { return i >> 4; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.s = __ldg((const uint4 *) b);
        w.h = __ldg((const int2 *) (b + 16) + (L.t & 3));
        w.q = __ldg((const int2 *) (b + 48) + L.t);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane & L) { return amp_load_act_k64(a, K, k, L); }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane & L, const char *) {
        const int m4 = 0x0F0F0F0F;
        const int m1 = 0x10101010;
        // rotation: bits that wrap around never land on bit 4 of a byte
        const uint32_t hx = __funnelshift_l(w.h.x, w.h.x, L.rot);
        const uint32_t hy = __funnelshift_l(w.h.y, w.h.y, L.rot);
        const int l0 = ( w.q.x       & m4) | (hx & m1);
        const int l1 = ( w.q.y       & m4) | (hy & m1);
        const int h0 = ((w.q.x >> 4) & m4) | (__funnelshift_r(hx, hx, 1) & m1);
        const int h1 = ((w.q.y >> 4) & m4) | (__funnelshift_r(hy, hy, 1) & m1);
        const int d0 = __dp4a(l1, a.u.y, __dp4a(l0, a.u.x, 0));
        const int d1 = __dp4a(h1, a.u.w, __dp4a(h0, a.u.z, 0));
        return amp_scale_k(w.s, d0, d1, a, L);
    }
};

// Q6_K: 210-byte superblocks, so only 2-byte alignment: three aligned words cover the eight bytes of a lane
struct amp_q6_k {
    static constexpr ggml_type type = GGML_TYPE_Q6_K;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_K64;
    static constexpr int qk = 256, step = 2, bs = sizeof(block_q6_K);
    struct lane { int t, ql, qh, sc, s0, j0, lo2; };
    struct act { int2 u0, u1; float d0, d1; };
    struct hot { uint32_t l[3], h[3]; int8_t s0, s1; half d; };

    static __device__ __forceinline__ lane mk_lane(const int i) {
        lane L;
        L.t   = i & 15;
        const int half = L.t >> 3, g = (L.t >> 2) & 1, e = L.t & 3;
        L.ql  = 8*L.t;                    // 128-value halves of 64 bytes: bytes 0..31 = values 0..31 | 64..95, 32..63 = 32..63 | 96..127
        L.qh  = 128 + 32*half + 8*e;
        L.s0  = 4*half + g;               // 32-value group of the low nibbles, the high nibbles are group s0 + 2
        L.sc  = 192 + 2*L.s0 + (e >> 1);  // one int8 scale per 16 values
        L.j0  = e;
        L.lo2 = 2*g;                      // bit position of the upper two bits
        return L;
    }
    static __device__ __forceinline__ int blk(const int i) { return i >> 4; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        const uint32_t * l = (const uint32_t *) ((uintptr_t) (b + L.ql) & ~(uintptr_t) 3);
        const uint32_t * h = (const uint32_t *) ((uintptr_t) (b + L.qh) & ~(uintptr_t) 3);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w.l[i] = __ldg(l + i);
            w.h[i] = __ldg(h + i);
        }
        w.s0 = ((const int8_t *) b)[L.sc];
        w.s1 = ((const int8_t *) b)[L.sc + 4];
        w.d  = *(const half *) (b + 208);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane & L) {
        act r;
        // group s of the superblock: 64-value pair s/2, half s&1
        const int o0 = k*256 + (L.s0 >> 1)*64 + L.j0*16 + (L.s0 & 1)*8;
        r.u0 = __ldg((const int2 *) (a + o0));
        r.u1 = __ldg((const int2 *) (a + o0 + 64));
        const float * f = (const float *) (a + K) + k*16 + (L.s0 >> 1)*4 + (L.s0 & 1);
        r.d0 = __ldg(f);
        r.d1 = __ldg(f + 4);
        return r;
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane & L, const char * b) {
        const int sh = 8 * (int) ((uintptr_t) b & 2);
        const uint32_t l0 = __funnelshift_r(w.l[0], w.l[1], sh), l1 = __funnelshift_r(w.l[1], w.l[2], sh);
        const uint32_t h0 = __funnelshift_r(w.h[0], w.h[1], sh) >> L.lo2, h1 = __funnelshift_r(w.h[1], w.h[2], sh) >> L.lo2;
        const uint32_t m4 = 0x0F0F0F0Fu, m2 = 0x30303030u;
        // per byte v - 32 for v in 0..63: v + 0x60 has no carry, then bit 7 flips
        auto val = [&](const uint32_t lo, const uint32_t hi) {
            return (int) ((((lo & m4) | (hi & m2)) + 0x60606060u) ^ 0x80808080u);
        };
        const int d0 = __dp4a(val(l1, h1 << 4), a.u0.y, __dp4a(val(l0, h0 << 4), a.u0.x, 0));
        const int d1 = __dp4a(val(l1 >> 4, h1), a.u1.y, __dp4a(val(l0 >> 4, h0), a.u1.x, 0));
        return __half2float(w.d) * (a.d0 * amp_i2f(d0 * w.s0 + AMP_I2F_BIAS) + a.d1 * amp_i2f(d1 * w.s1 + AMP_I2F_BIAS));
    }
};

// IQ4_XS: 136-byte superblocks (8-byte aligned). Byte j of a 32-value group holds values j and j + 16, and a byte permute turns four
// nibbles into four table values in nibble order, so the activation comes interleaved the same way (fmt IQ32)
struct amp_iq4_xs {
    static constexpr ggml_type type = GGML_TYPE_IQ4_XS;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_IQ32;
    static constexpr int qk = 256, step = 2, bs = sizeof(block_iq4_xs);
    struct lane { int t, i; };
    struct act { int4 u; float d; };
    struct hot { uint2 h; uint2 q; };

    static __device__ __forceinline__ lane mk_lane(const int i) { return { i & 15, (i & 15) >> 1 }; }
    static __device__ __forceinline__ int  blk(const int i) { return i >> 4; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.h = __ldg((const uint2 *) b);
        w.q = __ldg((const uint2 *) (b + 8) + L.t);
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane & L) {
        return { __ldg((const int4 *) a + k*16 + L.t), __ldg((const float *) (a + K) + k*8 + L.i) };
    }
    // eight nibbles to eight int8 of the 16-entry table: two byte permutes over its halves, one to pick the half
    static __device__ __forceinline__ int2 lut(const uint32_t q) {
        const uint32_t * T   = (const uint32_t *) kvalues_iq4nl;
        const uint32_t   idx = q & 0x77777777u;
        const uint32_t   sel = 0x32103210u | ((q & 0x88888888u) >> 1);
        const uint32_t a0 = __byte_perm(T[0], T[1], idx),       b0 = __byte_perm(T[2], T[3], idx);
        const uint32_t a1 = __byte_perm(T[0], T[1], idx >> 16), b1 = __byte_perm(T[2], T[3], idx >> 16);
        return make_int2(__byte_perm(a0, b0, sel), __byte_perm(a1, b1, sel >> 16));
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane & L, const char *) {
        const int2 v0 = lut(w.q.x);
        const int2 v1 = lut(w.q.y);
        int s = __dp4a(v0.x, a.u.x, AMP_I2F_BIAS);
        s = __dp4a(v0.y, a.u.y, s);
        s = __dp4a(v1.x, a.u.z, s);
        s = __dp4a(v1.y, a.u.w, s);
        const int ls = (int) (((w.h.y >> (4*L.i)) & 15) | (((w.h.x >> (16 + 2*L.i)) & 3) << 4)) - 32;
        // |sum| < 2^18 and |ls| <= 32: both conversions and the product are exact
        return amp_lo(w.h.x) * (a.d * (amp_i2f(s) * amp_i2f(ls + AMP_I2F_BIAS)));
    }
};

// Q8_0: one lane per 34-byte block, five aligned 8-byte words around it; the F16 scale is in the first word
struct amp_q8_0 {
    static constexpr ggml_type type = GGML_TYPE_Q8_0;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_B34;
    static constexpr int qk = 32, step = 32, bs = sizeof(block_q8_0);
    struct lane {};
    struct act { int2 w[5]; float d; };
    struct hot { uint2 w[5]; };

    static __device__ __forceinline__ lane mk_lane(const int) { return {}; }
    static __device__ __forceinline__ int  blk(const int i) { return i; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane &) {
        const uint2 * p = (const uint2 *) ((uintptr_t) b & ~(uintptr_t) 7);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w.w[i] = __ldg(p + i);
        }
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane &) {
        act r;
        const int2 * p = (const int2 *) a + 5*k;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            r.w[i] = __ldg(p + i);
        }
        r.d = __ldg((const float *) (a + (K/32)*40) + k);
        return r;
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane &, const char * b) {
        int s = AMP_I2F_BIAS;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            s = __dp4a((int) w.w[i].x, a.w[i].x, s);
            s = __dp4a((int) w.w[i].y, a.w[i].y, s);
        }
        const uintptr_t r = (uintptr_t) b;
        const uint32_t  v = ((r & 4) ? w.w[0].y : w.w[0].x) >> (8 * (r & 2));
        return amp_lo(v) * (a.d * amp_i2f(s));
    }
};

// the F16 scale of an 18-byte block at address b, from the first of the aligned 8-byte words around it
static __device__ __forceinline__ float amp_n18_d(const uint2 & w0, const char * b) {
    const uintptr_t r = (uintptr_t) b;
    return amp_lo(((r & 4) ? w0.y : w0.x) >> (8 * (r & 2)));
}

// Q4_0: one lane per 18-byte block, value = nibble - 8: the 8 is in the start value of the sum
struct amp_q4_0 {
    static constexpr ggml_type type = GGML_TYPE_Q4_0;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_N18_LH;
    static constexpr int qk = 32, step = 32, bs = sizeof(block_q4_0);
    struct lane {};
    struct act { int4 w[3]; float2 d; };
    struct hot { uint2 w[3]; };

    static __device__ __forceinline__ lane mk_lane(const int) { return {}; }
    static __device__ __forceinline__ int  blk(const int i) { return i; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane &) {
        const uint2 * p = (const uint2 *) ((uintptr_t) b & ~(uintptr_t) 7);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            w.w[i] = __ldg(p + i);
        }
    }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane &) {
        act r;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            r.w[i] = __ldg((const int4 *) a + 3*k + i);
        }
        r.d = __ldg((const float2 *) (a + (K/32)*48) + k);
        return r;
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane &, const char * b) {
        const uint32_t m4 = 0x0F0F0F0Fu;
        const int lo[6] = { a.w[0].x, a.w[0].y, a.w[0].z, a.w[0].w, a.w[1].x, a.w[1].y };
        const int hi[6] = { a.w[1].z, a.w[1].w, a.w[2].x, a.w[2].y, a.w[2].z, a.w[2].w };
        int s = __float_as_int(a.d.y);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            s = __dp4a((int) ( w.w[i].x       & m4), lo[2*i],     s);
            s = __dp4a((int) ((w.w[i].x >> 4) & m4), hi[2*i],     s);
            s = __dp4a((int) ( w.w[i].y       & m4), lo[2*i + 1], s);
            s = __dp4a((int) ((w.w[i].y >> 4) & m4), hi[2*i + 1], s);
        }
        return amp_n18_d(w.w[0], b) * (a.d.x * amp_i2f(s));
    }
};

// IQ4_NL: the same blocks through the 16-entry table of IQ4_XS
struct amp_iq4_nl {
    static constexpr ggml_type type = GGML_TYPE_IQ4_NL;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_N18_IL;
    static constexpr int qk = 32, step = 32, bs = sizeof(block_iq4_nl);
    typedef amp_q4_0::lane lane;
    typedef amp_q4_0::hot  hot;
    struct act { int4 w[3]; float d; };

    static __device__ __forceinline__ lane mk_lane(const int) { return {}; }
    static __device__ __forceinline__ int  blk(const int i) { return i; }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) { amp_q4_0::load(w, b, L); }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane &) {
        act r;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            r.w[i] = __ldg((const int4 *) a + 3*k + i);
        }
        r.d = __ldg((const float *) (a + (K/32)*48) + k);
        return r;
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & a, const lane &, const char * b) {
        int s = AMP_I2F_BIAS;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int2 v0 = amp_iq4_xs::lut(w.w[i].x);
            const int2 v1 = amp_iq4_xs::lut(w.w[i].y);
            s = __dp4a(v0.x, a.w[i].x, s);
            s = __dp4a(v0.y, a.w[i].y, s);
            s = __dp4a(v1.x, a.w[i].z, s);
            s = __dp4a(v1.y, a.w[i].w, s);
        }
        return amp_n18_d(w.w[0], b) * (a.d * amp_i2f(s));
    }
};
