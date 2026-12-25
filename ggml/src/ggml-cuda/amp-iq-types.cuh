#pragma once
// Codebook weight types of the amp-mv kernels: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, 32 values per lane.
//  - the codebook sits in shared memory, one copy per block, so these types share a block between several rows
//  - signs go into the codebook word before the dot: a byte or nibble XOR, no per-byte subtraction
//  - blocks have 2-byte alignment: aligned words around every field, never a word that holds none of its bytes
#include "amp-mv-types.cuh"
#include "amp-iq-tables.cuh"

struct amp_lane_cb {
    int t; // 32-value group in the 256-value block
    const uint32_t * T;
};

struct amp_act_b32 {
    int4  a, b;
    float d;
    int   sum;
};

template <int words>
static __device__ __forceinline__ const uint32_t * amp_cb_copy(const uint32_t * table) {
    __shared__ uint4 T[words/4];
    for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < words/4; i += blockDim.x*blockDim.y) {
        T[i] = ((const uint4 *) table)[i];
    }
    __syncthreads();
    return (const uint32_t *) T;
}

static __device__ __forceinline__ amp_act_b32 amp_load_act_b32(const char * act, const int K, const int k, const amp_lane_cb & L) {
    const int4 * u = (const int4 *) (act + (size_t) k*256 + 32*L.t);
    const float2 m = __ldg((const float2 *) (act + K) + k*8 + L.t);
    return { __ldg(u), __ldg(u + 1), m.x, __float_as_int(m.y) };
}
static __device__ __forceinline__ int amp_u4(const amp_act_b32 & y, const int g) { // values 4g .. 4g+3
    return g < 4 ? (&y.a.x)[g] : (&y.b.x)[g - 4];
}

// 4 and 8 bytes at a 2-byte aligned address
static __device__ __forceinline__ uint32_t amp_cb_w32(const char * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t x = __ldg((const uint32_t *) (a       & ~(uintptr_t) 3));
    const uint32_t y = __ldg((const uint32_t *) ((a + 3) & ~(uintptr_t) 3));
    return __funnelshift_r(x, y, 8*(uint32_t) (a & 2));
}
static __device__ __forceinline__ uint2 amp_cb_w64(const char * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * q = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t x = __ldg(q);
    const uint32_t y = __ldg(q + 1);
    const uint32_t z = __ldg((const uint32_t *) ((a + 7) & ~(uintptr_t) 3));
    const uint32_t s = 8*(uint32_t) (a & 2);
    return make_uint2(__funnelshift_r(x, y, s), __funnelshift_r(y, z, s));
}
static __device__ __forceinline__ float amp_cb_half(const char * p) {
    return amp_lo(__ldg((const uint16_t *) p));
}

// sign bits of values 0..3 / 4..7 in bits 0..3 / 4..7 of s: byte masks. The product puts them on the top bits of four bytes, and a
// byte permute with bit 3 of the selectors set copies each top bit over its byte
static __device__ __forceinline__ uint32_t amp_top_mask(const uint32_t x) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(r) : "r"(x));
    return r;
}
static __device__ __forceinline__ uint32_t amp_sgn_lo(const uint32_t s) { return amp_top_mask((s & 0x0f)*0x10204080u); }
static __device__ __forceinline__ uint32_t amp_sgn_hi(const uint32_t s) { return amp_top_mask((s & 0xf0)*0x01020408u); }

// the eighth sign of a group is the parity of the seven stored ones (bits 0..6 of each byte)
static __device__ __forceinline__ uint32_t amp_sgn_parity(const uint32_t y, const uint32_t top) {
    uint32_t z = y ^ (y >> 4);
    z ^= z >> 2;
    z ^= z >> 1;
    return y | ((z << 7) & top);
}
static __device__ __forceinline__ uint32_t amp_sgn_4x7(const uint32_t aux) { // four 7-bit groups to four bytes
    uint32_t y = (aux & 0x3fffu) | ((aux << 2) & 0x3fff0000u);
    y = (y & 0x007f007fu) | ((y << 1) & 0x7f007f00u);
    return amp_sgn_parity(y, 0x80808080u);
}

// IQ2: the sign of value i on bit 2 of nibble i, next to its 2-bit code. The nibbles then pick bytes of { 8, 25, 43, 0, -8, -25, -43, 0 }
static __device__ __forceinline__ uint32_t amp_sgn_nib(const uint32_t s) {
    return (((s & 0x55)*0x00104104u) & 0x04040404u) | (((s & 0xaa)*0x00820820u) & 0x40404040u);
}
static __device__ __forceinline__ int amp_iq2_dot(const uint32_t sel, const int u0, const int u1, const int s) {
    const uint32_t P = 0x002b1908u;
    const uint32_t N = 0x00d5e7f8u;
    return __dp4a((int) __byte_perm(P, N, sel >> 16), u1, __dp4a((int) __byte_perm(P, N, sel), u0, s));
}

// two 16-value halves, 4-bit scales in l. Each factor and product is exact, the sum of both products can pass 2^22
static __device__ __forceinline__ float amp_iq2_scale(const int s0, const int s1, const uint32_t l) {
    return amp_i2f(s0 + AMP_I2F_BIAS)*amp_i2f(2*(int) (l & 15) + 1 + AMP_I2F_BIAS) + amp_i2f(s1 + AMP_I2F_BIAS)*amp_i2f(2*(int) (l >> 4) + 1 + AMP_I2F_BIAS);
}

// Warps per block: a warp step covers 512 values, 1024 for the types with step 4. IQ2 keeps four warps, which also copy the table
template <typename C>
static constexpr int amp_mv_warps() {
    constexpr bool iq2 = C::type == GGML_TYPE_IQ2_XXS || C::type == GGML_TYPE_IQ2_XS || C::type == GGML_TYPE_IQ2_S;
    return C::step == 4 && !iq2 ? 2 : 4;
}

template <ggml_type T, int block_bytes, int table_words>
struct amp_cb_base {
    static constexpr ggml_type type = T;
    static constexpr ggml_cuda_amp_fmt fmt = GGML_CUDA_AMP_FMT_B32;
    static constexpr int qk = 256, step = 4, bs = block_bytes;
    typedef amp_lane_cb lane;
    typedef amp_act_b32 act;
    static __device__ __forceinline__ int blk(const int i) { return i >> 3; }
    static __device__ __forceinline__ act load_act(const char * a, const int K, const int k, const lane & L) { return amp_load_act_b32(a, K, k, L); }
    static __device__ __forceinline__ lane mk_lane_cb(const int i, const uint32_t * table) { return { i & 7, amp_cb_copy<table_words>(table) }; }
};

// 98 bytes { d, idx[64], 8 x { 4 x 7 sign bits, 4-bit scale } }
struct amp_iq3_xxs : amp_cb_base<GGML_TYPE_IQ3_XXS, sizeof(block_iq3_xxs), 256> {
    struct hot { uint2 q; uint32_t x; float d; };
    static __device__ __forceinline__ lane mk_lane(const int i) { return mk_lane_cb(i, iq3xxs_grid); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.q = amp_cb_w64(b + 2 + 8*L.t);
        w.x = amp_cb_w32(b + 66 + 4*L.t);
        w.d = amp_cb_half(b);
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char *) {
        const uint32_t S = amp_sgn_4x7(w.x);
        int s = 0;
        int n = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q  = (j < 2 ? w.q.x : w.q.y) >> (16*(j & 1));
            const uint32_t m0 = amp_sgn_lo(S >> (8*j));
            const uint32_t m1 = amp_sgn_hi(S >> (8*j));
            const int      u0 = amp_u4(y, 2*j);
            const int      u1 = amp_u4(y, 2*j + 1);
            // (g ^ -1) = -g - 1: the ones go into n
            s = __dp4a((int) (L.T[q & 0xff] ^ m0), u0, s);
            s = __dp4a((int) (L.T[(q >> 8) & 0xff] ^ m1), u1, s);
            n = __dp4a((int) m0, u0, n);
            n = __dp4a((int) m1, u1, n);
        }
        return 0.25f*w.d*(y.d*(amp_i2f(s - n + AMP_I2F_BIAS)*amp_i2f(2*(int) (w.x >> 28) + 1 + AMP_I2F_BIAS)));
    }
};

// 110 bytes { d, idx[64], idx bit 8 [8], signs[32], scales[4] }. Codebook values are odd: +-(2k + 1) = 2*(k ^ sign) + 1, and the ones
// add up to the stored sum of the activation
struct amp_iq3_s : amp_cb_base<GGML_TYPE_IQ3_S, sizeof(block_iq3_s), 512> {
    struct hot { uint2 q; uint32_t s, h, l; float d; };
    static __device__ __forceinline__ lane mk_lane(const int i) { return mk_lane_cb(i, iq3s_grid); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.q = amp_cb_w64(b + 2 + 8*L.t);
        w.s = amp_cb_w32(b + 74 + 4*L.t);
        w.h = __ldg((const uint8_t *) b + 66 + L.t);
        w.l = __ldg((const uint8_t *) b + 106 + L.t/2);
        w.d = amp_cb_half(b);
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char *) {
        int s = 0;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t q = g ? w.q.y : w.q.x;
            const uint32_t H = (((w.h >> (4*g)) & 15)*0x00204081u) & 0x01010101u; // bit 8 of index j in byte j
            const uint32_t i[2] = { __byte_perm(q, H, 0x5140), __byte_perm(q, H, 0x7362) };
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t f = w.s >> (16*g + 8*j);
                s = __dp4a((int) (k3(L.T[i[j] & 0xffff]) ^ amp_sgn_lo(f)), amp_u4(y, 4*g + 2*j),     s);
                s = __dp4a((int) (k3(L.T[i[j] >> 16])    ^ amp_sgn_hi(f)), amp_u4(y, 4*g + 2*j + 1), s);
            }
        }
        const int ls = 2*(int) ((w.l >> (4*(L.t & 1))) & 15) + 1;
        return w.d*(y.d*amp_i2f((2*s + y.sum)*ls + AMP_I2F_BIAS)); // |sum| <= 15*128*32*31 < 2^22
    }
    static __device__ __forceinline__ uint32_t k3(const uint32_t g) { return (g >> 1) & 0x07070707u; }
};

// 66 bytes { d, 8 x { idx[4], 4 x 7 sign bits, 4-bit scale } }
struct amp_iq2_xxs : amp_cb_base<GGML_TYPE_IQ2_XXS, sizeof(block_iq2_xxs), 256> {
    struct hot { uint2 q; float d; };
    static __device__ __forceinline__ lane mk_lane(const int i) { return mk_lane_cb(i, amp_iq2xxs_codes); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.q = amp_cb_w64(b + 2 + 8*L.t);
        w.d = amp_cb_half(b);
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char *) {
        const uint32_t S = amp_sgn_4x7(w.q.y);
        int s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s = amp_iq2_dot(L.T[(w.q.x >> (8*j)) & 0xff] ^ amp_sgn_nib(S >> (8*j)), amp_u4(y, 2*j), amp_u4(y, 2*j + 1), s);
        }
        return 0.125f*w.d*(y.d*(amp_i2f(s + AMP_I2F_BIAS)*amp_i2f(2*(int) (w.q.y >> 28) + 1 + AMP_I2F_BIAS)));
    }
};

// 74 bytes { d, 32 x { 9-bit idx, 7 sign bits }, scales[8] }
struct amp_iq2_xs : amp_cb_base<GGML_TYPE_IQ2_XS, sizeof(block_iq2_xs), 512> {
    struct hot { uint2 q; uint32_t l; float d; };
    static __device__ __forceinline__ lane mk_lane(const int i) { return mk_lane_cb(i, amp_iq2xs_codes); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.q = amp_cb_w64(b + 2 + 8*L.t);
        w.l = __ldg((const uint8_t *) b + 66 + L.t);
        w.d = amp_cb_half(b);
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char *) {
        int s[2];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t q = g ? w.q.y : w.q.x;
            const uint32_t f = amp_sgn_parity((q >> 9) & 0x007f007fu, 0x00800080u);
            s[g] = amp_iq2_dot(L.T[q & 0x1ff]         ^ amp_sgn_nib(f),       amp_u4(y, 4*g),     amp_u4(y, 4*g + 1), 0);
            s[g] = amp_iq2_dot(L.T[(q >> 16) & 0x1ff] ^ amp_sgn_nib(f >> 16), amp_u4(y, 4*g + 2), amp_u4(y, 4*g + 3), s[g]);
        }
        return 0.125f*w.d*(y.d*amp_iq2_scale(s[0], s[1], w.l));
    }
};

// 82 bytes { d, idx[32], signs[32], idx bits 8 and 9 [8], scales[8] }
struct amp_iq2_s : amp_cb_base<GGML_TYPE_IQ2_S, sizeof(block_iq2_s), 1024> {
    struct hot { uint32_t q, s, h, l; float d; };
    static __device__ __forceinline__ lane mk_lane(const int i) { return mk_lane_cb(i, amp_iq2s_codes); }
    static __device__ __forceinline__ void load(hot & w, const char * b, const lane & L) {
        w.q = amp_cb_w32(b + 2 + 4*L.t);
        w.h = __ldg((const uint8_t *) b + 66 + L.t);
        w.s = amp_cb_w32(b + 34 + 4*L.t);
        w.l = __ldg((const uint8_t *) b + 74 + L.t);
        w.d = amp_cb_half(b);
    }
    static __device__ __forceinline__ float dot(const hot & w, const act & y, const lane & L, const char *) {
        int s[2] = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t idx = ((w.q >> (8*j)) & 0xff) | ((w.h << (8 - 2*j)) & 0x300);
            s[j/2] = amp_iq2_dot(L.T[idx] ^ amp_sgn_nib(w.s >> (8*j)), amp_u4(y, 2*j), amp_u4(y, 2*j + 1), s[j/2]);
        }
        return 0.125f*w.d*(y.d*amp_iq2_scale(s[0], s[1], w.l));
    }
};
