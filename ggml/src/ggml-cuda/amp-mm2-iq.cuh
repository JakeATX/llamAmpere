#pragma once
// Weight types of amp-mm2-kernel.cuh for the experts of a prompt (amp-mx.cu, GGML_CUDA_AMP_MX_IQ): IQ4_XS and IQ3_S become signed 8-bit values with one scale per
// 32 values on the way, exactly. Rows of the experts are short, so a full tile of them needs no larger blocks and one kernel does for all kinds of tiles.
#include "amp-mm2-kernel.cuh"

namespace amp_mm2 {

// IQ4_XS: 8 bytes with d and eight 6-bit scales, 128 bytes of indices, byte l of block i of 16 holds those of values 32*i + l and 32*i + 16 + l. Superblocks begin
// at multiples of 8. raw: five words with the 64 bytes of indices of a step, then the word with the scales
struct iq4_xs_bytes {
    static constexpr bool conv  = true;
    static constexpr int  block = 136;
    static constexpr int  hdr   = 0;
    struct state {};
    AMP_MM_FN uint32_t start(const int kc) { return 136*(uint32_t) (kc >> 1); }
    template <bool P> AMP_MM_FN void copy(const uint32_t raw, const char * wx, const uint64_t dx, const int m0, const uint32_t nbx, const int kc, const int gt) {
        const uint32_t half = 64*(kc & 1);
        const uint64_t b = (uint64_t) wx + start(kc);
        const int      r = gt >> 2, q = gt & 3;
        const uint64_t p = ((mad(m0 + r, nbx, b) + 8) & ~(uint64_t) 15) + half + 16*q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            amp_mm_copy16_at<0>(raw + (r + 32*i)*RAW + 16*q, (const char *) down<P>(32*i, nbx, p, dx));
        }
        const int      r2 = gt >> 1, q2 = gt & 1;
        const uint64_t s  = mad(m0 + r2, nbx, b);
        if (q2 == 1 || (s & 15) == 0) { // else the fifth word is not needed and may lie behind the weights
            const uint64_t p2 = q2 ? s & ~(uint64_t) 15 : s + half + 64;
            const uint32_t d2 = raw + r2*RAW + 64 + 16*q2;
            amp_mm_copy16(d2, (const char *) p2);
            amp_mm_copy16(d2 + 64*RAW, (const char *) down<P>(64, nbx, p2, dx));
        }
    }
    AMP_MM_FN void convert(char * x, const char * raw, const uint32_t m, const int kc, const int lane, const int) { // m: 0 or 8
        const int      c = lane & 3, t = 4*(kc & 1) + c; // 32 values per lane
        const uint2    h = *(const uint2 *) (raw + 80 + m);
        const int      s = (int) (((h.y >> 4*t) & 15) | (((h.x >> (16 + 2*t)) & 3) << 4)) - 32;
        ((float *) x)[c] = amp_mm_half0(h.x)*(float) s;
        const uint2 *  p = (const uint2 *) (raw + ((m + 8) & 15) + 16*c);
        const uint2    v0 = p[0], v1 = p[1];
        const uint32_t v[4] = { v0.x, v0.y, v1.x, v1.y };
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            iq4_values(lo[i], hi[i], v[i]);
        }
        *(uint4 *) (x + 16 + 32*c)      = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *(uint4 *) (x + 16 + 32*c + 16) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
};

// IQ3_S: 110 bytes { d, 64 x index, 8 x ninth bits, 32 x signs, 4 x two scales }, a table entry holds four odd values 1 .. 15. Superblocks begin at any even address,
// eight words hold one wherever it lies
struct iq3_s {
    static constexpr bool conv  = true;
    static constexpr int  block = 110;
    static constexpr int  hdr   = 0;
    struct state {};
    AMP_MM_FN uint32_t start(const int kc) { return 110*(uint32_t) (kc >> 1); }
    template <bool P> AMP_MM_FN void copy(const uint32_t raw, const char * wx, const uint64_t dx, const int m0, const uint32_t nbx, const int kc, const int gt) {
        const uint64_t b = (uint64_t) wx + start(kc);
        const int      r = gt >> 2, q = gt & 3; // rows 32 apart begin at the same place of a word
        const uint64_t s = mad(m0 + r, nbx, b);
        const uint64_t p = (s & ~(uint64_t) 15) + 16*q;
        const bool  last = q < 3 || (s & 15) > 2; // else the eighth word is not needed and may lie behind the weights
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t d  = raw + (r + 32*i)*RAW + 16*q;
            const uint64_t pi = down<P>(32*i, nbx, p, dx);
            amp_mm_copy16(d, (const char *) pi);
            if (last) {
                amp_mm_copy16(d + 64, (const char *) (pi + 64));
            }
        }
    }
    AMP_MM_FN void convert(char * x, const char * raw, const uint32_t m, const int kc, const int lane, const int) {
        const int      c = lane & 3, t = 4*(kc & 1) + c; // 32 values per lane
        const char *   p = raw + m;
        const uint32_t q[2] = { word_at(p + 2 + 8*t), word_at(p + 6 + 8*t) };
        const uint32_t n = *(const uint8_t *) (p + 66 + t);
        const uint32_t f = word_at(p + 74 + 4*t);
        const uint32_t s = (*(const uint8_t *) (p + 106 + (t >> 1)) >> 4*(t & 1)) & 15;
        ((float *) x)[c] = amp_mm_half0(*(const uint16_t *) p)*(float) (int) (2*s + 1);
        uint32_t v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t i = ((q[j >> 2] >> 8*(j & 3)) & 0xff) | (((n >> j) & 1) << 8);
            const uint32_t o = (((f >> 4*j) & 15)*0x00204081u) & 0x01010101u; // 1 in the bytes of the negative values
            v[j] = (__ldg(iq3s_grid + i) ^ (o*0xff)) + o;
        }
        *(uint4 *) (x + 16 + 32*c)      = make_uint4(v[0], v[1], v[2], v[3]);
        *(uint4 *) (x + 16 + 32*c + 16) = make_uint4(v[4], v[5], v[6], v[7]);
    }
};

} // namespace amp_mm2
