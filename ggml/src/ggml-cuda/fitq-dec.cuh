#pragma once
// FITQ code table and stream decoders for the GPU (formulas: docs/fitq.md, layout: ggml-fitq.h).
// No ggml dependencies: tests/test-fitq-cuda.cu includes this file directly.
//
// A 16x16 tile is 256/V steps in row-major order. The mma.sync m16n8k16 integer fragment of the 16x16 operand puts
// row lane/4 and row lane/4 + 8, columns 4*(lane%4) .. +3 into a lane, i.e. exactly the two groups of four values that are
// half a tile apart. Phase, hash constants, shifts and masks are therefore the same for both and constant per lane, and the
// stream words of the second group are those of the first plus half a ring.
#include "../ggml-fitq.h"

#include <cstdint>

// codes 0..14: the table of ggml-fitq.h. 15..18: the FITQ 1.0 codes that have no 2.0 twin
// (t3p5, t4, t5 have the formulas of fq3p5, fq4, fq5).
enum fitq_code_id {
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ2P5,
    FITQ_FQ3, FITQ_FQ3P5, FITQ_FQ4, FITQ_FQ4P5, FITQ_FQ5, FITQ_FQ5P5, FITQ_FQ6,
    FITQ_T2, FITQ_T2P5, FITQ_T3, FITQ_T6,
    FITQ_N_PACKED,
    FITQ_BYTES = GGML_FITQ_CODE_NONE, // PLAIN8 / INT8ROW: u8 [N][K]
};

enum fitq_fam { FITQ_FAM_LIN16, FITQ_FAM_TERN16, FITQ_FAM_U4X2, FITQ_FAM_2N, FITQ_FAM_3N, FITQ_FAM_4N, FITQ_FAM_HASH1, FITQ_FAM_BYTES };

template <int CODE> struct fitq_ct;
#define FITQ_CT(ID, FAM, V_, L_, KS_, FB_, SC_, DE_) \
    template <> struct fitq_ct<ID> { \
        static constexpr int fam = FAM, V = V_, L = L_, kS = KS_, fb = FB_, sc = SC_, delta = DE_; \
        static constexpr int WC = 8*KS_/V_, W = WC + 2*V_*FB_; /* coarse and all words of a tile (fine only with V = 4) */ \
    };
//      code         family           V   L  kS fb sc delta
FITQ_CT(FITQ_FQ0P5,  FITQ_FAM_LIN16,  16, 32,  8, 0, 1, 0)
FITQ_CT(FITQ_FQ0P75, FITQ_FAM_TERN16, 16, 32, 12, 0, 1, 0)
FITQ_CT(FITQ_FQ1,    FITQ_FAM_U4X2,    8, 32,  8, 0, 1, 0)
FITQ_CT(FITQ_FQ1P25, FITQ_FAM_2N,      8, 32, 10, 0, 1, 0)
FITQ_CT(FITQ_FQ1P5,  FITQ_FAM_2N,      8, 32, 12, 0, 1, 0)
FITQ_CT(FITQ_FQ1P75, FITQ_FAM_2N,      4, 32,  7, 0, 1, 0)
FITQ_CT(FITQ_FQ2,    FITQ_FAM_3N,      4, 32,  8, 0, 1, 0)
FITQ_CT(FITQ_FQ2P5,  FITQ_FAM_3N,      4, 32, 10, 0, 1, 0)
FITQ_CT(FITQ_FQ3,    FITQ_FAM_2N,      4, 32,  8, 1, 1, 8)
FITQ_CT(FITQ_FQ3P5,  FITQ_FAM_2N,      4, 24,  6, 2, 1, 4)
FITQ_CT(FITQ_FQ4,    FITQ_FAM_3N,      4, 32,  8, 2, 1, 4)
FITQ_CT(FITQ_FQ4P5,  FITQ_FAM_3N,      4, 32, 10, 2, 1, 4)
FITQ_CT(FITQ_FQ5,    FITQ_FAM_3N,      4, 32,  8, 3, 4, 7)
FITQ_CT(FITQ_FQ5P5,  FITQ_FAM_3N,      4, 24,  6, 4, 3, 4)
FITQ_CT(FITQ_FQ6,    FITQ_FAM_4N,      4, 32,  8, 4, 3, 4)
FITQ_CT(FITQ_T2,     FITQ_FAM_HASH1,   4, 32,  8, 0, 1, 0)
FITQ_CT(FITQ_T2P5,   FITQ_FAM_HASH1,   4, 32, 10, 0, 1, 0)
FITQ_CT(FITQ_T3,     FITQ_FAM_HASH1,   4, 32, 12, 0, 1, 0)
FITQ_CT(FITQ_T6,     FITQ_FAM_3N,      4, 32,  8, 4, 4, 3)
FITQ_CT(FITQ_BYTES,  FITQ_FAM_BYTES,   4, 32, 32, 0, 1, 0)
#undef FITQ_CT

static __device__ __forceinline__ uint32_t fitq_hash(const int which, const int ph) {
    switch (4*which + ph) {
        case 0:  return 0xA4B0A0D3u;
        case 1:  return 0x56A38BFBu;
        case 2:  return 0x67BC822Du;
        case 3:  return 0xED744423u;
        case 4:  return 0xCA260199u;
        case 5:  return 0xE0A3BAE7u;
        case 6:  return 0x30541CA5u;
        case 7:  return 0x6764AA37u;
        case 8:  return 0x229C08B7u; // FITQ 1.0 single-hash codes
        case 9:  return 0x1721C301u;
        case 10: return 0x1CBE79B1u;
        default: return 0xEF93FDEDu;
    }
}

static __device__ __forceinline__ uint32_t fitq_nibsum(const uint32_t x) { // per byte: low + high nibble
    return x - 15u*((x >> 4) & 0x0F0F0F0Fu);
}

// what a group of four values needs besides its stream words
template <int CODE> struct fitq_quad {
    using C = fitq_ct<CODE>;
    uint32_t k0, k1; // hash constants
    int      cs;     // shift inside a step of 8 or 16 values
    int      fs, fs2;
    uint32_t fm, fm2;

    // t: step in the ring, sub: which group of four of the step
    __device__ __forceinline__ void init(const int t, const int sub) {
        const int ph = t & 3;
        cs = C::fam == FITQ_FAM_U4X2 ? 4*sub : 2*sub;
        k0 = C::fam == FITQ_FAM_HASH1 ? fitq_hash(2, ph) : fitq_hash(C::fam == FITQ_FAM_2N ? sub : 0, ph);
        k1 = fitq_hash(1, ph);
        const int s = t & 7;
        fs = fs2 = 0;
        fm = fm2 = 0;
        if (C::fb == 1) { fs = s;       fm = 0x01010101u; }
        if (C::fb == 2) { fs = 2*(t&3); fm = 0x03030303u; }
        if (C::fb == 4) { fs = 4*(t&1); fm = 0x0F0F0F0Fu; }
        if (C::fb == 3) {
            fs  = s < 6 ? 3*(s & 1)   : s;
            fm  = s < 6 ? 0x07070707u : s == 6 ? 0x03030303u : 0x01010101u;
            fs2 = s == 6 ? 4 : 5;
            fm2 = s < 6 ? 0u : s == 6 ? 0x04040404u : 0x06060606u;
        }
    }

    // index of the first fine word of step t (relative to the fine words)
    static __device__ __forceinline__ int fine_word(const int t) {
        const int s = t & 7;
        return C::fb == 1 ? t >> 3 : C::fb == 2 ? t >> 2 : C::fb == 4 ? t >> 1 : C::fb == 3 ? 3*(t >> 3) + (s < 6 ? s >> 1 : s - 6) : 0;
    }

    // st: window (low L bits), f, f2: fine words
    __device__ __forceinline__ uint32_t value(const uint32_t st, const uint32_t f, const uint32_t f2) const {
        const uint32_t a = st*k0;
        uint32_t c;
        if constexpr (C::fam == FITQ_FAM_LIN16) {
            c = (a >> cs) & 0x03030303u;
        } else if constexpr (C::fam == FITQ_FAM_TERN16) {
            c = ((a - ((a >> 1) & 0x55555555u)) >> cs) & 0x03030303u;
        } else if constexpr (C::fam == FITQ_FAM_U4X2) {
            c = (a >> cs) & 0x0F0F0F0Fu;
        } else if constexpr (C::fam == FITQ_FAM_2N) {
            c = fitq_nibsum(a);
        } else if constexpr (C::fam == FITQ_FAM_3N) {
            c = fitq_nibsum(a) + ((st*k1) & 0x0F0F0F0Fu);
        } else if constexpr (C::fam == FITQ_FAM_4N) {
            c = fitq_nibsum(a) + fitq_nibsum(st*k1);
        } else {
            c = (a & 0x87878787u)*0x11u + a;
        }
        if constexpr (C::fb > 0) {
            uint32_t v = (f >> fs) & fm;
            if constexpr (C::fb == 3) {
                v |= (f2 >> fs2) & fm2;
            }
            c = uint32_t(C::sc)*c + uint32_t(C::delta)*v;
        }
        return c;
    }
};

// a lane's part of a full tile: the two registers of the 16x16 operand of mma.sync.aligned.m16n8k16 (u8)
template <int CODE> struct fitq_tile_lane {
    using C = fitq_ct<CODE>;
    static constexpr int HC = C::WC/2, HF = (C::W - C::WC)/2; // words per half tile
    static constexpr int NW = C::fam == FITQ_FAM_BYTES ? 2 : 4 + (C::fb == 0 ? 0 : C::fb == 3 ? 4 : 2);
    fitq_quad<CODE> q;
    int i0, i1, j0, j1, sh, f0, f1;

    __device__ __forceinline__ void init(const int lane) {
        const int steps = 256/C::V, t = lane*4/C::V, bits = steps*C::kS;
        q.init(t, lane & (C::V/4 - 1));
        const int b = (t + 1)*C::kS - C::L, p = b < 0 ? b + bits : b; // first bit of the window
        i0 = p >> 5;
        sh = p & 31;
        i1 = i0 + 1 == C::WC ? 0 : i0 + 1;
        j0 = i0 + HC >= C::WC ? i0 + HC - C::WC : i0 + HC;
        j1 = i1 + HC >= C::WC ? i1 + HC - C::WC : i1 + HC;
        f0 = C::WC + fitq_quad<CODE>::fine_word(t);
        f1 = f0 + ((t & 7) >= 6 ? 1 : 0); // second word of fb == 3
    }

    __device__ __forceinline__ void load(uint32_t (&r)[NW], const uint32_t * __restrict__ w) const {
        r[0] = w[i0];
        r[1] = w[i1];
        r[2] = w[j0];
        r[3] = w[j1];
        if constexpr (C::fb > 0) {
            r[4] = w[f0];
            r[5] = w[f0 + HF];
        }
        if constexpr (C::fb == 3) {
            r[6] = w[f1];
            r[7] = w[f1 + HF];
        }
    }

    __device__ __forceinline__ void decode(uint32_t & a0, uint32_t & a1, const uint32_t (&r)[NW]) const {
        uint32_t s0 = __funnelshift_l(r[1], r[0], sh);
        uint32_t s1 = __funnelshift_l(r[3], r[2], sh);
        if constexpr (C::L == 24) {
            s0 >>= 8;
            s1 >>= 8;
        }
        if constexpr (C::fb == 0) {
            a0 = q.value(s0, 0, 0);
            a1 = q.value(s1, 0, 0);
        } else if constexpr (C::fb == 3) {
            a0 = q.value(s0, r[4], r[6]);
            a1 = q.value(s1, r[5], r[7]);
        } else {
            a0 = q.value(s0, r[4], 0);
            a1 = q.value(s1, r[5], 0);
        }
    }
};

// The same two registers when a warp reads each word of a tile once: lane l holds word l of the coarse part and, where a tile has more
// than 32 words, word l + OFF of its end, which has all fine words. What a lane needs comes from the lane that holds it.
template <int CODE> struct fitq_tile_warp {
    using C = fitq_ct<CODE>;
    using D = fitq_tile_lane<CODE>;
    static constexpr bool BYTES = C::fam == FITQ_FAM_BYTES;
    static constexpr int  NL  = BYTES ? 2 : (C::W + 31)/32; // registers of a tile in flight
    static constexpr int  OFF = !BYTES && NL == 2 ? C::W - 32 : 0;
    static_assert(BYTES || (C::WC <= 32 && C::W <= 64 && OFF <= C::WC), "the words of a tile do not fit this way of reading");

    static __device__ __forceinline__ int word(const int lane) { return lane < C::W ? lane : 0; } // no lane reads behind the tile

    // from(p, l): register p of lane l
    template <typename F>
    static __device__ __forceinline__ void gather(const D & d, uint32_t (&r)[D::NW], const F & from) {
        r[0] = from(0, d.i0);
        r[1] = from(0, d.i1);
        r[2] = from(0, d.j0);
        r[3] = from(0, d.j1);
        if constexpr (C::fb > 0) {
            r[4] = from(NL - 1, d.f0 - OFF);
            r[5] = from(NL - 1, d.f0 + D::HF - OFF);
        }
        if constexpr (C::fb == 3) {
            r[6] = from(NL - 1, d.f1 - OFF);
            r[7] = from(NL - 1, d.f1 + D::HF - OFF);
        }
    }
};

// general form for any ring (rows of a table end in a shorter ring): values 4*iq .. 4*iq + 3 of a ring of nv values
template <int CODE>
static __device__ __forceinline__ uint32_t fitq_ring_quad(const uint32_t * __restrict__ w, const int nv, const int iq) {
    using C = fitq_ct<CODE>;
    const int steps = nv/C::V, bits = steps*C::kS, wc = (bits + 31) >> 5;
    const int t = iq*4/C::V, e = (t + 1)*C::kS;
    const auto get32 = [&](const int p) { // 32 bits from bit p on, bits after the last word are undefined
        const int i = p >> 5;
        return __funnelshift_l(w[i + 1 < wc ? i + 1 : i], w[i], p & 31);
    };
    uint32_t st;
    if (e >= C::L) {
        st = get32(e - C::L) >> (32 - C::L);
    } else { // the window wraps at the last used bit, not at the word end
        st = ((get32(bits - (C::L - e)) >> (32 - (C::L - e))) << e) | (w[0] >> (32 - e));
    }
    fitq_quad<CODE> q;
    q.init(t, iq & (C::V/4 - 1));
    uint32_t f = 0, f2 = 0;
    if constexpr (C::fb > 0) {
        const int i = wc + fitq_quad<CODE>::fine_word(t);
        f = w[i];
        if (C::fb == 3 && (t & 7) >= 6) {
            f2 = w[i + 1];
        }
    }
    return q.value(st, f, f2);
}
