#pragma once
// Q8_0 cache for amp-attn-kernel.cuh, heads of 128. A head of one cell is 4 blocks { half d, 32 values } = 136 bytes, 17 words of 8 bytes. A lane loads
// whole words and the products run over all 136 byte positions, not over the 128 values: the query is zero where a d lies, and the sums of V at
// those places are dropped. Each value goes to the tensor core as F16 of d*x, so the only rounding is that of an F16 cache.
//   word 4b holds d of block b at bytes 2b, 2b + 1; its bytes below are the last 2b values of block b - 1
#include "amp-attn-kernel.cuh"

static __device__ __forceinline__ half2 amp_u2h(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

// p: two values as x + 128 in bytes 0 and 1 (hi: 2 and 3). 0x64nn is 1024 + nn as F16, so this is exact up to the product with d
static __device__ __forceinline__ uint32_t amp_q8_f16(const uint32_t p, const bool hi, const uint32_t d) {
    const half2 h = __hmul2(__hsub2(amp_u2h(__byte_perm(p, 0x64646464u, hi ? 0x4342 : 0x4140)), amp_u2h(0x64806480u)), amp_u2h(d));
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

template <int D>
struct amp_cache_q8 {
    static_assert(D == 128, "17 words per head");
    static constexpr int NQ = 10; // positions 0..159, the last 24 are empty
    static constexpr int NO = 17;
    static constexpr int ROW = 136; // bytes of a head of one cell
    struct tile {
        uint2 k[2][5]; // cells g and g + 8, words 4j + q; word 16 only for q = 0
        uint2 v[4][3]; // cells 2q, 2q + 1, 2q + 8, 2q + 9, words 8j + g; word 16
    };
    struct scales {
        uint32_t k[2][4]; // d of the four blocks of cells g and g + 8, twice each
        uint32_t v[2][4]; // d of the four blocks of cells 2q, 2q + 1 and 2q + 8, 2q + 9
    };

    // position p of the 136 bytes: dim, or -1
    static __device__ __forceinline__ int dim(const int p) {
        const int b = p/34;
        const int r = p - 34*b;
        return p < 136 && r >= 2 ? 32*b + r - 2 : -1;
    }

    static __device__ __forceinline__ float4 query(const float * x, const int s, const int q) {
        const int p  = 32*(s >> 1) + 8*q + 4*(s & 1);
        const int d0 = dim(p);
        const int d1 = dim(p + 2);
        const float2 a = d0 >= 0 ? __ldg((const float2 *) (x + d0)) : make_float2(0.0f, 0.0f);
        const float2 b = d1 >= 0 ? __ldg((const float2 *) (x + d1)) : make_float2(0.0f, 0.0f);
        return make_float4(a.x, a.y, b.x, b.y);
    }

    // the same by way of shared memory: values 4 lane .. of query row go in, product s of row g comes out. 80 pairs of F16 per row, in byte positions
    static __device__ __forceinline__ void put_query(void * mem, const int row, const int lane, const float4 x) {
        uint32_t * w = (uint32_t *) mem + row*80;
        const int  p = 2*lane + (lane >> 3) + 1;
        w[p]     = amp_h2u(x.x, x.y);
        w[p + 1] = amp_h2u(x.z, x.w);
        if (lane < 16) { // where a d lies, and behind the last block
            w[lane < 4 ? 17*lane : 64 + lane] = 0;
        }
    }
    static __device__ __forceinline__ void get_query(uint32_t (&a)[2], const void * mem, const int g, const int s, const int q) {
        const uint2 w = *(const uint2 *) ((const uint32_t *) mem + g*80 + 16*(s >> 1) + 4*q + 2*(s & 1));
        a[0] = w.x;
        a[1] = w.y;
    }

    static __device__ __forceinline__ void load(tile & t, const char * k, const char * v, const size_t nbk1, const size_t nbv1, const int g, const int q) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2 * kc = (const uint2 *) (k + (size_t) (g + 8*e)*nbk1) + q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t.k[e][j] = __ldg(kc + 4*j);
            }
            t.k[e][4] = q == 0 ? __ldg(kc + 16) : make_uint2(0, 0);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint2 * vc = (const uint2 *) (v + (size_t) (2*q + (e & 1) + 8*(e >> 1))*nbv1);
            t.v[e][0] = __ldg(vc + g);
            t.v[e][1] = __ldg(vc + g + 8);
            t.v[e][2] = __ldg(vc + 16);
        }
    }

    static __device__ __forceinline__ void prepare(scales & sc, const tile & t, const int g, const int q) {
        GGML_UNUSED(g);
        constexpr uint32_t all = 0xffffffffu;
#pragma unroll
        for (int e = 0; e < 2; ++e) { // lane q = 0 of the cell has the words 4b
            const uint32_t d01 = __shfl_sync(all, __byte_perm(t.k[e][0].x, t.k[e][1].x, 0x7610), 0, 4);
            const uint32_t d23 = __shfl_sync(all, __byte_perm(t.k[e][2].y, t.k[e][3].y, 0x7610), 0, 4);
            sc.k[e][0] = __byte_perm(d01, 0, 0x1010);
            sc.k[e][1] = __byte_perm(d01, 0, 0x3232);
            sc.k[e][2] = __byte_perm(d23, 0, 0x1010);
            sc.k[e][3] = __byte_perm(d23, 0, 0x3232);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) { // group 0 has words 0 and 8, group 4 words 4 and 12, for the same cells
            const uint2 * a = t.v[2*e];
            const uint2 * b = t.v[2*e + 1];
            sc.v[e][0] = __shfl_sync(all, __byte_perm(a[0].x, b[0].x, 0x5410), q);
            sc.v[e][1] = __shfl_sync(all, __byte_perm(a[0].x, b[0].x, 0x7632), 16 + q);
            sc.v[e][2] = __shfl_sync(all, __byte_perm(a[1].y, b[1].y, 0x5410), q);
            sc.v[e][3] = __shfl_sync(all, __byte_perm(a[1].y, b[1].y, 0x7632), 16 + q);
        }
    }

    static __device__ __forceinline__ void k_frag(const tile & t, const scales & sc, const int e, const int s, const int q, uint32_t & b0, uint32_t & b1) {
        const int      j = s >> 1; // word 4j + q: block j, below byte 2j of word 4j block j - 1
        const uint32_t x = ((s & 1) ? t.k[e][j].y : t.k[e][j].x) ^ 0x80808080u;
        const int      m = 2*(s & 1);
        const uint32_t d = sc.k[e][j < 4 ? j : 3];
        const uint32_t l = sc.k[e][j > 0 ? j - 1 : 0];
        b0 = amp_q8_f16(x, false, m     < j && q == 0 ? l : d);
        b1 = amp_q8_f16(x, true,  m + 1 < j && q == 0 ? l : d);
    }

    static __device__ __forceinline__ void v_frag(const tile & t, const scales & sc, const int i, const int g, uint32_t & b0, uint32_t & b1) {
        uint32_t * out[2] = { &b0, &b1 };
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2 * a = t.v[2*e];
            const uint2 * b = t.v[2*e + 1];
            const uint32_t * d = sc.v[e];
            if (i == 16) { // byte g of word 16
                const uint32_t x = g < 4 ? a[2].x : a[2].y;
                const uint32_t y = g < 4 ? b[2].x : b[2].y;
                *out[e] = amp_q8_f16(__byte_perm(x, y, (g & 3) | ((4 + (g & 3)) << 4)) ^ 0x80808080u, false, d[3]);
                continue;
            }
            const int j = i >> 3; // word 8j + g, byte i & 7
            const int m = (i & 7) >> 1;
            const uint32_t x = (i & 4) ? a[j].y : a[j].x;
            const uint32_t y = (i & 4) ? b[j].y : b[j].x;
            const uint32_t p = __byte_perm(x, y, (i & 2) ? 0x7362 : 0x5140) ^ 0x80808080u;
            // block of the pair m: words 0..3 (g < 4) and 4..7, 8..11 and 12..15; the first word of each starts with the end of the block before
            uint32_t s;
            if (j == 0) {
                s = m == 0 ? (g <= 4 ? d[0] : d[1]) : (g < 4 ? d[0] : d[1]);
            } else {
                s = m <= 1 ? (g == 0 ? d[1] : g <= 4 ? d[2] : d[3]) : m == 2 ? (g <= 4 ? d[2] : d[3]) : (g < 4 ? d[2] : d[3]);
            }
            *out[e] = amp_q8_f16(p, (i & 1) != 0, s);
        }
    }

    // sums of the warps, by query and byte position; what lies at the places of a d is never read
    struct sums {
        float x[AMP_ATTN_WARPS][8][136];

        // as amp_attn_sums::get
        template <int SIDES = 1>
        __device__ __forceinline__ float4 get(const int j, const int lane, const int side = 0) const {
            const int p = 34*(lane & 3) + 2 + 4*j; // j = 4u + i: dims 32q + 16u + 4i ..
            float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int l = 0; l < AMP_ATTN_WARPS; l += SIDES) {
                const float * at = x[l + side][lane >> 2] + p;
                const float2 y = *(const float2 *) at;
                const float2 z = *(const float2 *) (at + 2);
                r.x += y.x;
                r.y += y.y;
                r.z += z.x;
                r.w += z.y;
            }
            return r;
        }
    };

    static __device__ __forceinline__ void put(sums & so, const int warp, const float (&o)[NO][2], const float f, const int g, const int q) {
        float * to = so.x[warp][g];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int n = 2*q + u; // column of the product
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                *(float4 *) (to + 64*(i >> 3) + 8*n + (i & 7)) = make_float4(o[i][u]*f, o[i + 1][u]*f, o[i + 2][u]*f, o[i + 3][u]*f);
            }
            to[128 + n] = o[16][u]*f;
        }
    }
    // the same by channels
    static __device__ __forceinline__ void put_plain(amp_attn_sums<D> & so, const int warp, const float (&o)[NO][2], const float f, const int g, const int q) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int i = 0; i < NO; ++i) {
                const int n = 2*q + u; // column of the product, as in put
                const int d = dim(i < 16 ? 64*(i >> 3) + 8*n + (i & 7) : 128 + n);
                if (d >= 0) {
                    ((float *) &so.x[warp][((d >> 4) & 1)*(D/32) + ((d >> 2) & 3)][4*g + (d >> 5)])[d & 3] = o[i][u]*f;
                }
            }
        }
    }
};
