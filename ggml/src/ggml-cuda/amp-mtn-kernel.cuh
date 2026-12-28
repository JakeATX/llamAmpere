#pragma once
// Mat-muls of Q4_K, Q5_K, Q6_K or Q4_0 weights with 9 and more rows (the next turn of a chat, a tool result) on the int8 tensor cores of Ampere, see amp-mtn.cuh.
// No ggml includes: microbenches use it as it is.
//
// One block per SM, 8 warps of 16 weight rows each. It walks K in steps of a superblock of 256 values; the weights and the activation of a step lie in shared
// memory, so the activation comes once per 128 weight rows. (Read once per 16 rows it is three times the bytes of the weights at 24 columns, all through the
// L2.) ST steps in flight: one is computed, the others are copied (cp.async, PTX ISA 9.7.9.25), so the card's memory sets the pace.
//
// Every SM gets the same number of steps, whatever the tiles of 128 rows are: a block walks on from tile to tile and from item to item, and a tile that
// several blocks have worked on is added up by the warp that comes last. One tile per block instead: 96 tiles on 82 SMs take the time of two.
//
// Products, scales and sums as in amp-mm-kernel.cuh; the activation is the one of the generic prompt kernels (block_q8_1_mmq, per 128 values and column
// 144 bytes: scale and scale*sum of 4 groups as F16 for Q4_K, Q5_K and Q4_0 or their scales as F32 for Q6_K, then the values).
#include "amp-mm-kernel.cuh"

namespace amp_mtn {

constexpr int ROWS = 128, NW = 8, NT = 32*NW, ITEMS = 12;

#if __CUDA_ARCH__ >= 800
template <int N> AMP_MM_FN void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
AMP_MM_FN void mma_s8(int (&d)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
#else
template <int N> AMP_MM_FN void cp_wait() {}
AMP_MM_FN void mma_s8(int (&)[4], uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const int (&)[4]) {}
#endif

// The weight types. PIECES: words of 16 bytes copied per row and superblock, STRIDE: bytes from row to row in shared memory, an odd number of them (the 8 rows of a
// load lie in 8 bank groups). H: products per 32 values, one per scale. scales(): what is computed once per row, dx: H*8 scales times the superblock's.
// state, begin(half), frag(j, p): the fragments of the values 64*j + 32*p of rows g and g + 8 of the warp
// MINS: a minimum per 32 values. PAIRS: the activation has F16 pairs of scale and sum. SIGNED: the fragments are int8, not uint8
// GROUP: rows that lie together in memory, 16 are a warp's (BLOCK, STRIDE and PIECES are theirs then). EVEN_ODD: of 32 values the 16 even ones come first

template <bool Q5> struct q45_k {
    static constexpr int  BLOCK = Q5 ? 176 : 144, HDR = Q5 ? 48 : 16, STRIDE = BLOCK, PIECES = BLOCK/16;
    static constexpr int  H = 1, GROUP = 1;
    static constexpr bool MINS = true, PAIRS = true, SIGNED = false, ALIGNED = true, EVEN_ODD = false;
    struct state { uint32_t h[4], r[4]; const char * x; };

    // -dmin*m of the 8 groups as F16 take the place of the first 16 bytes
    AMP_MM_FN void scales(char * x, float (*dx)[4], uint32_t) {
        const uint4    u  = *(const uint4 *) x;
        const float    d  = amp_mm_half0(u.x), dh = Q5 ? d : d*0.0625f, dm = -amp_mm_half1(u.x); // Q4_K: the high nibbles stay where they are
        uint32_t f[4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t v = amp_mm_scales(u, e), n = amp_mm_mins(u, e);
            *(float4 *) dx[e] = make_float4(d*amp_mm_u8(v & 0xff), dh*amp_mm_u8((v >> 8) & 0xff), d*amp_mm_u8((v >> 16) & 0xff), dh*amp_mm_u8(v >> 24)); // exact: 6 + 11 bits
            f[2*e]     = amp_mm_h2u(dm*amp_mm_u8(n & 0xff),         dm*amp_mm_u8((n >> 8) & 0xff));
            f[2*e + 1] = amp_mm_h2u(dm*amp_mm_u8((n >> 16) & 0xff), dm*amp_mm_u8(n >> 24));
        }
        *(uint4 *) x = make_uint4(f[0], f[1], f[2], f[3]);
    }
    AMP_MM_FN uint32_t mins(const char * x, const int row, const int q) { return ((const uint32_t *) (x + row*STRIDE))[q]; } // of groups 2*q and 2*q + 1
    AMP_MM_FN void begin(state & s, const char * x, const int half, uint32_t, uint32_t) {
        s.x = x;
        if (Q5 && half == 0) { // bits 2*j + p of byte l of the 32 behind the scales are bit 4 of the values 64*j + 32*p + l
            amp_mm_ldmatrix(s.h, x + (threadIdx.x & 15)*STRIDE + 16 + (threadIdx.x & 16));
        }
    }
    AMP_MM_FN void frag(uint32_t (&f)[4], state & s, const int j, const int p) {
        if (p == 0) {
            amp_mm_ldmatrix(s.r, s.x + (threadIdx.x & 15)*STRIDE + HDR + 32*j + (threadIdx.x & 16));
        }
        const int b = 2*j + p;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (Q5) {
                f[i] = ((p ? s.r[i] >> 4 : s.r[i]) & 0x0F0F0F0Fu) | ((b < 4 ? s.h[i] << (4 - b) : s.h[i] >> (b - 4)) & 0x10101010u);
            } else {
                f[i] = s.r[i] & (p ? 0xF0F0F0F0u : 0x0F0F0F0Fu);
            }
        }
    }
};

struct q6_k { // 128 bytes with the low 4 bits, 64 with the high 2, 16 scales, d: 210 bytes that begin at any even address, `at` in the first word of 16 bytes
    static constexpr int  BLOCK = 210, STRIDE = 240, PIECES = 14;
    static constexpr int  H = 2, GROUP = 1;
    static constexpr bool MINS = false, PAIRS = false, SIGNED = true, ALIGNED = false, EVEN_ODD = false;
    struct state { uint32_t l[2][2][2], h[2][2]; }; // [32 values][row][first or second 16]

    AMP_MM_FN uint32_t word(const char * p, const uint32_t sh) { // sh: 0 or 16, how far p lies behind a multiple of 4
        const uint32_t * w = (const uint32_t *) (p - (sh >> 3));
        return __funnelshift_r(w[0], w[1], sh);
    }
    AMP_MM_FN void scales(char * x, float (*dx)[4], const uint32_t at) {
        const uint32_t sh = 8*(at & 2);
        const char *   s  = x + at + 192;
        const float    d  = 0.25f*amp_mm_half0(*(const uint16_t *) (s + 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = word(s + 4*i, sh) ^ 0x80808080u;
            const auto f = [&](const uint32_t b) { return d*(__uint_as_float(b | 0x4B000000u) - 8388736.0f); }; // exact: 8 + 11 bits
            *(float4 *) dx[i] = make_float4(f(v & 0xff), f((v >> 8) & 0xff), f((v >> 16) & 0xff), f(v >> 24));
        }
    }
    AMP_MM_FN void begin(state & s, const char * x, const int half, const uint32_t at0, const uint32_t at1) {
        const int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t at = r ? at1 : at0, sh = 8*(at & 2);
            const char *   b  = x + (g + 8*r)*STRIDE + at + 4*q;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                s.l[0][r][z] = word(b + 64*half + 16*z, sh);
                s.l[1][r][z] = word(b + 64*half + 32 + 16*z, sh);
                s.h[r][z]    = word(b + 128 + 32*half + 16*z, sh);
            }
        }
    }
    AMP_MM_FN void frag(uint32_t (&f)[4], state & s, const int j, const int p) { // 4*(value - 32) as int8
        const int up = 6 - 4*(j & 1) - 2*p;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t l = s.l[p][i & 1][i >> 1], h = s.h[i & 1][i >> 1];
            f[i] = ((((j & 1) ? l >> 2 : l << 2) & 0x3C3C3C3Cu) | ((h << up) & 0xC0C0C0C0u)) ^ 0x80808080u;
        }
    }
};

struct q4_0 { // 8 blocks of 32 values: d as F16, then 16 bytes with the values l and l + 16, 8 above what they are
    static constexpr int  BLOCK = 144, STRIDE = BLOCK, PIECES = BLOCK/16;
    static constexpr int  H = 1, GROUP = 1;
    static constexpr bool MINS = false, PAIRS = true, SIGNED = true, ALIGNED = true, EVEN_ODD = false;
    struct state { const char * x; };

    AMP_MM_FN void scales(char * x, float (*dx)[4], uint32_t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dx[i >> 2][i & 3] = 0.0625f*amp_mm_half0(*(const uint16_t *) (x + 18*i)); // exact
        }
    }
    AMP_MM_FN void begin(state & s, const char * x, int, uint32_t, uint32_t) { s.x = x; }
    AMP_MM_FN void frag(uint32_t (&f)[4], state & s, const int j, const int p) { // 16*(value - 8) as int8
        const int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint32_t * w = (const uint32_t *) (s.x + (g + 8*r)*STRIDE + 36*j + (p ? 20 : 0)) + q; // of the first block of a pair the values begin 2 bytes later
            const uint32_t   v = p ? w[0] : __funnelshift_r(w[0], w[1], 16);
            f[r]     = ((v << 4) & 0xF0F0F0F0u) ^ 0x80808080u;
            f[r + 2] = (v & 0xF0F0F0F0u) ^ 0x80808080u;
        }
    }
};

// Q4_K whose 256 values share a scale and a minimum, packed for the few-row kernels (g15-q4u-s4.cuh): 16 rows of a superblock are 2128 bytes, for thread
// 4*g + t of a warp 4 times 16 of them (values 8*t.. of rows g and g + 8, the same of the 32 values behind, as value - 8), then d and dmin of the rows and
// their m. A word has 8 neighbouring values in its half bytes, so the even ones and the odd ones come out as bytes.
struct q4_k_packed {
    static constexpr int  BLOCK = 2128, STRIDE = BLOCK, PIECES = BLOCK/16;
    static constexpr int  H = 1, GROUP = 16;
    static constexpr bool MINS = true, PAIRS = true, SIGNED = false, ALIGNED = true, EVEN_ODD = true;
    struct state { uint4 u; const char * x; };

    AMP_MM_FN void scales(char * x, float (*dx)[4], uint32_t) { // -dmin*m takes the place of d and dmin
        const int      row = threadIdx.x & 15;
        uint32_t *     p   = (uint32_t *) (x + 2048) + row;
        const uint32_t v   = *p;
        const float    d   = amp_mm_half0(v), m = -amp_mm_half1(v)*amp_mm_u8(((const uint8_t *) x)[2112 + row] & 63u);
        *(float4 *) dx[0] = make_float4(d, d, d, d);
        *(float4 *) dx[1] = make_float4(d, d, d, d);
        *p = amp_mm_h2u(m, m);
    }
    AMP_MM_FN void begin(state & s, const char * x, int, uint32_t, uint32_t) { s.x = x; }
    AMP_MM_FN void frag(uint32_t (&f)[4], state & s, const int j, const int p) {
        if (p == 0) {
            s.u = *(const uint4 *) (s.x + 512*j + 16*(threadIdx.x & 31));
        }
        const uint32_t a = p ? s.u.z : s.u.x, b = p ? s.u.w : s.u.y;
        f[0] = (a & 0x0F0F0F0Fu) ^ 0x08080808u;
        f[1] = (b & 0x0F0F0F0Fu) ^ 0x08080808u;
        f[2] = ((a >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
        f[3] = ((b >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
    }
    AMP_MM_FN uint32_t mins(const char * x, const int row, int) { return ((const uint32_t *) (x + 2048))[row]; }
};

typedef q45_k<false> q4_k;
typedef q45_k<true>  q5_k;

template <typename T, int NC, int ST> struct smem {
    char   x[ST][ROWS/T::GROUP][T::STRIDE];
    char   y[ST][2][8*NC][AMP_MM_YCHUNK]; // MINS: scale*sum of 4 groups as F16 take the place of the first 8 bytes
    float  dx[ROWS][2*T::H][4];           // of the step that is computed
    float4 dy[4][4*NC];                   // [64 values][column pair]: scales of the two halves of the even column, then of the odd one
};
// an SM has 100 KB of shared memory and keeps 1 KB of it per block
constexpr size_t SMEM_MAX = 101376;
// as many steps in shared memory as an SM has room for
template <typename T, int NC> constexpr int STEPS = sizeof(smem<T, NC, 3>) <= SMEM_MAX ? 3 : 2;

struct item { // one matrix times n columns of the activation
    const char *  x;    // [m][K/256] weight blocks, or [m/16][K/256] of 16 rows
    size_t        nbx;  // bytes a row
    float *       dst;  // [n][ld]
    const float * bias; // [m] or null
    int64_t       ld;
    int           m;    // >= ROWS
    int           end;  // tiles of this and the items before it
    int           col;  // the first of the columns
    int           skip; // so many of them belong to the item before
};
struct args {
    const char * y;     // [K/128][ny] activation chunks
    int          ny;
    int          n, K;
    int          tiles; // of all items
    int          blocks;
    float *      part;  // [blocks][2][NW][4*NC][32] sums of the first and of the last tile of a block
    uint32_t *   count; // [blocks][NW], zero before and after a launch
    item         it[ITEMS];
};
template <int NC> constexpr size_t part_bytes = (size_t) 2*NW*4*NC*32*sizeof(float); // per block

// (the arguments lie in constant memory, which a thread cannot index)
template <int N> AMP_MM_FN item pick(const args & a, const int tile, int & first) {
    item it = a.it[0];
    first = 0;
    if constexpr (N > 1) {
#pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            if (tile >= a.it[i - 1].end) {
                it    = a.it[i];
                first = a.it[i - 1].end;
            }
        }
    }
    return it;
}

template <typename T, int NC, int ST, int N> // N: 1 or ITEMS matrices
__launch_bounds__(NT, 1)
static __global__ void kernel(const args a) {
    extern __shared__ __align__(16) char mem[];
    smem<T, NC, ST> & S = *reinterpret_cast<smem<T, NC, ST> *>(mem);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const int nb = a.K/256, total = a.tiles*nb, b = blockIdx.x;
    const auto start = [&](const int i) { return (int) ((int64_t) total*i/a.blocks); };                  // first step of a block
    const auto owner = [&](const int s) { return (int) (((int64_t) (s + 1)*a.blocks - 1)/total); };      // the block that computes step s
    const int s0 = start(b), s1 = start(b + 1);

    // What this thread copies: pieces tid + 256*i of a step, neighbouring threads neighbouring bytes
    constexpr int XP = ROWS/T::GROUP*T::PIECES, YP = 8*NC*2*(AMP_MM_YCHUNK/16), XN = (XP + NT - 1)/NT, YN = (YP + NT - 1)/NT;
    uint32_t yo[YN];
#pragma unroll
    for (int i = 0; i < YN; ++i) {
        const int p = tid + NT*i, c = p/(AMP_MM_YCHUNK/16);
        yo[i] = (uint32_t) (((c >= 8*NC ? a.ny : 0) + min(c % (8*NC), a.n - 1))*AMP_MM_YCHUNK + 16*(p % (AMP_MM_YCHUNK/16)));
    }
    int ft = s0/nb, fk = s0 - ft*nb; // tile and superblock of the step that is copied next
    const char * fx;                 // that tile
    uint32_t     fn;                 // bytes from row to row
    int          fy = 0;             // its first column
    const auto rows = [&](const int tile, uint32_t & nbx, int & col) { // the weights of a tile; the last one of a matrix has moved up if it would not be full
        int first;
        const item it = pick<N>(a, tile, first);
        nbx = (uint32_t) it.nbx;
        if constexpr (N > 1) {
            col = it.col;
        }
        return it.x + (size_t) min((tile - first)*ROWS, it.m - ROWS)*it.nbx;
    };
    fx = rows(ft, fn, fy);
    const auto fetch = [&](const int slot) {
        const char *   px = fx + (size_t) fk*T::BLOCK;
        const char *   py = a.y + ((size_t) (2*fk)*a.ny + fy)*AMP_MM_YCHUNK;
        const uint32_t dx = (uint32_t) __cvta_generic_to_shared(S.x[0][0]) + slot*(uint32_t) sizeof(S.x[0]);
        const uint32_t dy = (uint32_t) __cvta_generic_to_shared(S.y[0][0][0]) + slot*(uint32_t) sizeof(S.y[0]) + 16*tid;
#pragma unroll
        for (int i = 0; i < XN; ++i) {
            const int p = tid + NT*i, r = p/T::PIECES, z = p % T::PIECES;
            if (p < XP) {
                const uint64_t from = (uint64_t) (px + (uint32_t) (r*T::GROUP)*fn);
                amp_mm_copy16(dx + r*T::STRIDE + 16*z, (const char *) (T::ALIGNED ? from : from & ~(uint64_t) 15) + 16*z);
            }
        }
#pragma unroll
        for (int i = 0; i < YN; ++i) {
            if (tid + NT*i < YP) {
                amp_mm_copy16(dy + 16*NT*i, py + yo[i]);
            }
        }
        if (++fk == nb) {
            fk = 0;
            if (++ft < a.tiles) {
                fx = rows(ft, fn, fy);
            }
        }
    };

    float acc[NC][4] = {}; // rows g + 8(l >> 1) of the warp's 16, columns 8c + 2q + (l & 1)
    int bias[4]; // a sum that starts at the bits of 1.5*2^23 is a float already
    asm volatile("mov.b32 %0, 0x4B400000; mov.b32 %1, 0x4B400000; mov.b32 %2, 0x4B400000; mov.b32 %3, 0x4B400000;"
        : "=r"(bias[0]), "=r"(bias[1]), "=r"(bias[2]), "=r"(bias[3]));

    int tile = ft, k = fk, slot = 0;
    const int first = tile;
    uint32_t low = (uint32_t) (uintptr_t) fx, nbx = fn; // address of the tile that is computed, its low bits decide where a row begins
#pragma unroll
    for (int i = 0; i < ST - 1; ++i) {
        if (s0 + i < s1) {
            fetch(i);
        }
        amp_mm_commit();
    }
    for (int s = s0; s < s1; ++s) {
        cp_wait<ST - 2>();
        __syncthreads(); // everybody has left the step before and has got this one
        if (s + ST - 1 < s1) {
            fetch(slot == 0 ? ST - 1 : slot - 1);
        }
        amp_mm_commit();
        const auto at = [&](const int row) { return T::ALIGNED ? 0u : (low + row*nbx + k*(uint32_t) T::BLOCK) & 15u; };
        if (tid < ROWS) {
            T::scales(S.x[slot][tid/T::GROUP], S.dx[tid], at(tid));
        } else if (tid - ROWS < 16*NC) {
            const int c = (tid - ROWS) % (8*NC), e = (tid - ROWS)/(8*NC);
            char * const h = S.y[slot][e][c];
            const uint4  u = *(const uint4 *) h;
            const auto   f = [](const uint32_t v) { return T::PAIRS ? amp_mm_half0(v) : __uint_as_float(v); };
            ((float2 *) &S.dy[2*e][c >> 1])[c & 1]     = make_float2(f(u.x), f(u.y));
            ((float2 *) &S.dy[2*e + 1][c >> 1])[c & 1] = make_float2(f(u.z), f(u.w));
            if constexpr (T::MINS) {
                *(uint2 *) h = make_uint2(__byte_perm(u.x, u.y, 0x7632), __byte_perm(u.z, u.w, 0x7632));
            }
        }
        if constexpr (T::EVEN_ODD) { // the 32 values of an activation's group in the order of the weights
#pragma unroll
            for (int i = 0; i < (64*NC + NT - 1)/NT; ++i) {
                const int p = tid + NT*i;
                if (p < 64*NC) {
                    uint4 * const h = (uint4 *) (S.y[slot][p/(32*NC)][(p >> 2) % (8*NC)] + 16 + 32*(p & 3));
                    const uint4 u = h[0], v = h[1];
                    h[0] = make_uint4(__byte_perm(u.x, u.y, 0x6420), __byte_perm(u.z, u.w, 0x6420), __byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420));
                    h[1] = make_uint4(__byte_perm(u.x, u.y, 0x7531), __byte_perm(u.z, u.w, 0x7531), __byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531));
                }
            }
        }
        __syncthreads();
        const char * const xs = S.x[slot][16*w/T::GROUP];
        typename T::state st;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & 1) == 0) {
                T::begin(st, xs, j >> 1, at(16*w + g), at(16*w + g + 8));
            }
            float l[2][T::H][2]; // [32 values][scale][row]
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float * d = S.dx[16*w + g + 8*r][0] + 2*T::H*j;
                if constexpr (T::H == 1) {
                    const float2 v = *(const float2 *) d;
                    l[0][0][r] = v.x;
                    l[1][0][r] = v.y;
                } else {
                    const float4 v = *(const float4 *) d;
                    l[0][0][r] = v.x;
                    l[0][1][r] = v.y;
                    l[1][0][r] = v.z;
                    l[1][1][r] = v.w;
                }
            }
            uint32_t fa[2][4];
            T::frag(fa[0], st, j, 0);
            T::frag(fa[1], st, j, 1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                uint32_t fb[4];
                amp_mm_ldmatrix(fb, S.y[slot][j >> 1][8*c + (lane & 7)] + 16 + 64*(j & 1) + 16*(lane >> 3));
                const float4 e = S.dy[j][4*c + q];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float y0 = p ? e.y : e.x, y1 = p ? e.w : e.z;
#pragma unroll
                    for (int h = 0; h < T::H; ++h) {
                        int z[4];
                        if constexpr (T::H == 1 && T::SIGNED) {
                            mma_s8(z, fa[p][0], fa[p][1], fa[p][2], fa[p][3], fb[2*p], fb[2*p + 1], bias);
                        } else if constexpr (T::H == 1) {
                            amp_mm_mma_i8(z, fa[p], fb[2*p], fb[2*p + 1], bias);
                        } else {
                            mma_s8(z, h ? 0 : fa[p][0], h ? 0 : fa[p][1], h ? fa[p][2] : 0, h ? fa[p][3] : 0, fb[2*p], fb[2*p + 1], bias);
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float d = l[p][h][r];
                            acc[c][2*r]     = fmaf(fmaf(__int_as_float(z[2*r]),     d, -AMP_MM_BIAS*d), y0, acc[c][2*r]);
                            acc[c][2*r + 1] = fmaf(fmaf(__int_as_float(z[2*r + 1]), d, -AMP_MM_BIAS*d), y1, acc[c][2*r + 1]);
                        }
                    }
                }
            }
        }
        if constexpr (T::MINS) {
            const uint32_t ma[4] = { T::mins(xs, g, q), T::mins(xs, g + 8, q), 0, 0 };
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                amp_mm_mma_f16(acc[c], ma, ((const uint32_t *) S.y[slot][q >> 1][8*c + g])[q & 1], 0);
            }
        }
        slot = slot == ST - 1 ? 0 : slot + 1;
        if (++k < nb && s + 1 < s1) {
            continue;
        }

        // The end of the tile, or of this block's part of it
        const int b0 = owner(tile*nb), b1 = owner(tile*nb + nb - 1);
        bool out = b0 == b1;
        if (!out) {
            const auto part = [&](const int o, const bool second) { return a.part + (size_t) ((2*o + second)*NW + w)*(4*NC*32) + lane; };
            float * const to = part(b, tile != first);
#pragma unroll
            for (int i = 0; i < 4*NC; ++i) {
                to[32*i] = acc[i >> 2][i & 3];
            }
            __threadfence();
            __syncwarp();
            uint32_t n = 0;
            if (lane == 0) {
                n = atomicAdd(a.count + b0*NW + w, 1u);
            }
            out = __shfl_sync(0xffffffffu, n, 0) == (uint32_t) (b1 - b0);
            if (out) {
                if (lane == 0) {
                    a.count[b0*NW + w] = 0;
                }
                __threadfence();
#pragma unroll
                for (int i = 0; i < 4*NC; ++i) {
                    acc[i >> 2][i & 3] = 0.0f;
                }
                for (int o = b0; o <= b1; ++o) { // in the order of K, so the result does not depend on who comes last
                    const volatile float * const from = part(o, start(o)/nb != tile);
#pragma unroll
                    for (int i = 0; i < 4*NC; ++i) {
                        acc[i >> 2][i & 3] += from[32*i];
                    }
                }
            }
        }
        if (out) {
            int from;
            const item it = pick<N>(a, tile, from);
            const int  top = (tile - from)*ROWS, m0 = min(top, it.m - ROWS) + 16*w + g;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = m0 + 8*i;
                if (row < top) {
                    continue; // a last tile that has moved up: the one before writes these
                }
                const float y0 = it.bias ? it.bias[row] : 0.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int col = 8*c + 2*q + l;
                        if (col < a.n && (N == 1 || col >= it.skip)) {
                            it.dst[(size_t) col*it.ld + row] = acc[c][2*i + l] + y0;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4*NC; ++i) {
            acc[i >> 2][i & 3] = 0.0f;
        }
        if (s + 1 < s1) {
            k = 0;
            ++tile;
            if constexpr (!T::ALIGNED) {
                int col;
                low = (uint32_t) (uintptr_t) rows(tile, nbx, col);
            }
        }
    }
}
} // namespace amp_mtn
