#pragma once
// Prompt mat-mul of Q4_K / Q5_K weights on the int8 tensor cores of Ampere, see amp-mm.cuh. No ggml includes: microbenches use it as it is.
//
// One block computes 128 rows x 64 columns with 4 warps of 32 x 64 and walks K in steps of 128 values, two steps in shared memory:
// one is computed while the other is copied (cp.async, PTX ISA 9.7.9.25). Two blocks fit on an SM (64K registers, 100 KB shared memory).
// The tensor cores take 16 clocks for one m16n8k32 product, a warp scheduler issues one instruction per clock, and two FMAs per output
// and 32 values are needed to scale the sums, so instructions decide the speed:
//  - the accumulator of every product starts at the bits of 1.5*2^23, so the sum is a float already: f = C + sum, exact below 2^22;
//    fma(f, d, -C*d) removes C and applies the weight scale d (17 bits: C*d is exact), the next FMA applies the activation scale
//  - neighbouring threads copy neighbouring bytes (whole sectors: one row per thread instead costs 40% of the speed), and every thread
//    copies the same place of every step, so a step costs a few pointer additions
//  - the min term of K-quants, sum over the 32-value groups of (-dmin*m) * (d*sum), is an F16 tensor-core product every 512 values
//  - blocks run in panels of 8 column tiles, so blocks that run together share their rows and columns in L2
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

#define AMP_MM_FN static __device__ __forceinline__

static constexpr int AMP_MM_ROWS    = 128;
static constexpr int AMP_MM_COLS    = 64;
#ifndef AMP_MM_CG
#define AMP_MM_CG 1 // column groups: warps per block = 4 row groups x this (2: 11% slower, mb24)
#endif
static constexpr int AMP_MM_THREADS = 128*AMP_MM_CG;
static constexpr int AMP_MM_YCHUNK  = 144; // block_q8_1_mmq: 4 x { half d, half d*sum } of 32 values, 128 values
static constexpr float AMP_MM_BIAS  = 12582912.0f; // 1.5*2^23

#if __CUDA_ARCH__ >= 800
AMP_MM_FN void amp_mm_copy16(const uint32_t dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
template <int o> // a constant offset goes into the instruction
AMP_MM_FN void amp_mm_copy16_at(const uint32_t dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%2], 16;" :: "r"(dst), "l"(src), "n"(o));
}
AMP_MM_FN void amp_mm_commit() { asm volatile("cp.async.commit_group;"); }
AMP_MM_FN void amp_mm_wait1()  { asm volatile("cp.async.wait_group 1;"); }
// four 8x8 matrices of 16-bit elements: lanes 0-7, 8-15, 16-23 and 24-31 give the row addresses of r[0], r[1], r[2] and r[3]
AMP_MM_FN void amp_mm_ldmatrix(uint32_t (&r)[4], const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t) __cvta_generic_to_shared(p)));
}
AMP_MM_FN void amp_mm_mma_i8(int (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const int (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
AMP_MM_FN void amp_mm_mma_f16(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
AMP_MM_FN void amp_mm_copy16(uint32_t, const void *) {}
template <int o> AMP_MM_FN void amp_mm_copy16_at(uint32_t, const void *) {}
AMP_MM_FN void amp_mm_commit() {}
AMP_MM_FN void amp_mm_wait1() {}
AMP_MM_FN void amp_mm_ldmatrix(uint32_t (&)[4], const void *) {}
AMP_MM_FN void amp_mm_mma_i8(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t, const int (&)[4]) {}
AMP_MM_FN void amp_mm_mma_f16(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) {}
#endif

AMP_MM_FN uint32_t amp_mm_h2u(const float a, const float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}
AMP_MM_FN float amp_mm_half0(const uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(__low2half(h));
}
AMP_MM_FN float amp_mm_half1(const uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(__high2half(h));
}
// 0 .. 255 to float without the 16-lane converter
AMP_MM_FN float amp_mm_u8(const uint32_t v) {
    return __uint_as_float(v | 0x4B000000u) - 8388608.0f;
}

// Q4_K and Q5_K start with { half d, half dmin, 12 bytes of 6-bit scales and mins }
AMP_MM_FN uint32_t amp_mm_scales(const uint4 & h, const int half) {
    return half ? (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u) : h.y & 0x3f3f3f3fu;
}
AMP_MM_FN uint32_t amp_mm_mins(const uint4 & h, const int half) {
    return half ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u) : h.z & 0x3f3f3f3fu;
}

// Weight superblocks start with a header of `hdr` bytes (16: d, dmin and scales; Q5_K: also the fifth bits) and end with 4-bit values: byte l of
// group i of 64 values holds values 64*i + l (low nibble) and 64*i + 32 + l (high nibble). frag() makes the A fragments (rows g and g + 8 of 16)
// of the first (lo) and second (hi) 32 values of group jj of a step; hi_scale: the factor missing in hi
struct amp_mm_q4_k {
    static constexpr bool  conv     = false; // amp-mm2-kernel.cuh
    static constexpr int   block    = 144;
    static constexpr int   hdr      = 16;
    static constexpr int   mins     = 4; // steps per min product
    static constexpr float hi_scale = 0.0625f; // the high nibbles stay where they are
    struct state {};
    AMP_MM_FN void begin(state &, const char *, int, int) {}
    AMP_MM_FN void frag(uint32_t (&lo)[4], uint32_t (&hi)[4], const uint32_t (&r)[4], const state &, const int) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = r[i] & 0x0F0F0F0Fu;
            hi[i] = r[i] & 0xF0F0F0F0u;
        }
    }
};

struct amp_mm_q5_k { // qh[32]: bits 2*i and 2*i + 1 of qh[l] are bit 4 of values 64*i + l and 64*i + 32 + l
    static constexpr bool  conv     = false; // amp-mm2-kernel.cuh
    static constexpr int   block    = 176;
    static constexpr int   hdr      = 48;
    static constexpr int   mins     = 2; // 4 would need 1 KB more shared memory: then a second block no longer fits on the SM
    static constexpr float hi_scale = 1.0f;
    struct state { uint32_t h[4]; };
    AMP_MM_FN void begin(state & s, const char * hdr16, const int lane, const int half) {
        amp_mm_ldmatrix(s.h, hdr16 + (lane & 15)*hdr + 16 + (lane & 16));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s.h[i] >>= 4*half;
        }
    }
    AMP_MM_FN void frag(uint32_t (&lo)[4], uint32_t (&hi)[4], const uint32_t (&r)[4], const state & s, const int jj) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = (r[i] & 0x0F0F0F0Fu)        | ((s.h[i] << (4 - 2*jj)) & 0x10101010u);
            hi[i] = ((r[i] >> 4) & 0x0F0F0F0Fu) | ((s.h[i] << (3 - 2*jj)) & 0x10101010u);
        }
    }
};

template <typename T>
struct __align__(16) amp_mm_shared {
    char     h[2][AMP_MM_ROWS][T::hdr];           // headers of two superblocks
    char     x[2][AMP_MM_ROWS][64];               // values of two steps
    char     y[2][AMP_MM_COLS][AMP_MM_YCHUNK];    // activation of two steps; their first 16 bytes become the scales, F32
    float    dx[AMP_MM_ROWS][4];                  // d*scale of the step
    uint32_t s[AMP_MM_COLS][2*T::mins];           // d*sum of the last steps, F16

    // -dmin*m of a row and superblock slot, 8 x F16: behind the struct with two superblocks per product, else in place of the header
    static constexpr size_t extra = T::mins == 4 ? AMP_MM_ROWS*32 : 0;
    __device__ __forceinline__ uint32_t * mins(const int row, const int slot) {
        return T::mins == 4 ? (uint32_t *) (this + 1) + 8*row + 4*slot : (uint32_t *) h[slot][row];
    }
};

struct amp_mm_args {
    const char * x;     // [m][K/256] weight blocks
    size_t       nbx;   // bytes from row to row
    const char * y;     // [K/128][n] activation chunks
    float *      dst;   // [n][ld]
    int64_t      ld;
    int          m, n, K;
    int          panel; // column tiles per panel
};

// Which columns a block computes. amp_mm_all: tile by tile through one product. amp_mm_experts: the columns of one expert from a route map
// (amp-mx.cu): the rows of the activation and of the result lie anywhere
struct amp_mm_all {
    static constexpr bool ids = false;
    static constexpr int  glu = 0;
    static constexpr bool f16 = false;
    static constexpr bool chunks = false;
    static constexpr bool pair = false; // amp-mm2-kernel.cuh, pair_args
};
enum { AMP_MX_PRODUCT = 0, AMP_MX_CHUNKS = 1, AMP_MX_GLU = 2, AMP_MX_CHUNKS_D4 = 3, AMP_MX_PRODUCT_F16 = 4 };
// OUT: AMP_MX_PRODUCT: the product with x. Else x and x2 are the gate and up weights and the launch computes act(gate)*up; dst takes the gate product on
// the way. AMP_MX_CHUNKS: the result goes to act as the 8-bit activation of the next mat-mul, AMP_MX_GLU: to act as F32.
// AMP_MX_PRODUCT_F16: the product divided by AMP_MX_F16_DIV as F16, for the sum over the experts behind it (amp-mx.cu)
// AMP_MX_CHUNKS_D4: as CHUNKS for a next mat-mul with Q6_K or Q8_0 weights, F32 scales without sums instead of F16 scales with d*sum
static constexpr float AMP_MX_F16_DIV = 16.0f;
// BIAS: every expert has one value per row that is added to its products, bias for gate or the only weights, bias2 for up
template <int OUT, bool BIAS = false> struct amp_mm_experts {
    static constexpr bool ids = true;
    static constexpr bool biased = BIAS;
    static constexpr bool f16 = OUT == AMP_MX_PRODUCT_F16;
    static constexpr int  glu = f16 ? 0 : OUT;
    static constexpr bool d4  = OUT == AMP_MX_CHUNKS_D4;
    static constexpr bool chunks = OUT == AMP_MX_CHUNKS || d4;
    static constexpr bool pair = false;
    const int * n_tiles;
    const int * tiles;  // [n_tiles][2]: active expert, its first column
    const int * exps;   // number of an active expert
    const int * off;    // [active + 1] first entry in rows and cols
    const int * rows;   // row of the activation
    const int * cols;   // row of the result
    int64_t     nb2;    // bytes from expert to expert
    const char * x2;
    char *      act;    // chunks [m/128][n_act] or F32 [n_act][m]
    int         n_act;
    bool        gate16; // chunks: the gate product lies in dst as F16
    int         op;     // ggml_glu_op, see amp_mm_act
    const float * bias; // [experts][nbb/4]
    const float * bias2;
    int64_t     nbb;    // bytes from expert to expert
    float       alpha;  // op 3, only with biases
    float       limit;
};
AMP_MM_FN float amp_mm_act(const int op, const float g) { // of REGLU, GEGLU and SWIGLU
    if (op == 2) {
        return g/(1.0f + expf(-g));
    }
    if (op == 1) {
        return 0.5f*g*(1.0f + tanhf(0.79788456080286535587989211986876f*g*(1.0f + 0.044715f*g*g)));
    }
    return fmaxf(g, 0.0f);
}

template <typename E>
AMP_MM_FN int amp_mm_result_row(const E & e, const int i, const int n) { // of entry i of the map, or column n
    if constexpr (E::ids) {
        return e.cols[i];
    } else {
        return n;
    }
}

template <typename E>
AMP_MM_FN void amp_mm_store(const E & e, const amp_mm_args & a, const size_t at, const float v) {
    if constexpr (E::chunks) {
        if (e.gate16) { // silu takes the bound 65504 and anything above it for the same
            reinterpret_cast<half *>(a.dst)[at] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
            return;
        }
    }
    if constexpr (E::f16) {
        reinterpret_cast<half *>(a.dst)[at] = __float2half(fminf(fmaxf(v*(1.0f/AMP_MX_F16_DIV), -65504.0f), 65504.0f)); // no inf
    } else {
        a.dst[at] = v;
    }
}

// act(gate)*up of the 32 rows of a warp (rows 16t + g + 8(l >> 1) from m0, columns c0 + 8j + 2q + (l & 1)): sum holds up, a.dst the gate product.
// rows: the tile has that many, the ones behind them do not exist (zero in the chunks, not written to F32).
// CHUNKS: 8-bit values with one scale per column, part w of the chunks at y. The arithmetic of the GLU launch and of the quantizing launch
// OP: ggml_glu_op, -1: REGLU or GEGLU, see e.op
template <int OP, typename E>
AMP_MM_FN void amp_mx_glu_as(const float (&sum)[2][8][4], const amp_mm_args & a, const E & e, const int * co, const int nc, const int c0, const int m0, const int rows, const int w,
        char * y, const int expert) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    float in[4];        // 0 for rows behind the end
    float bg[4], bu[4]; // biased: of the four rows
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        in[i] = 32*w + g + 8*i < rows ? 1.0f : 0.0f;
        if constexpr (E::biased) {
            const int64_t at = expert*e.nbb + (int64_t) sizeof(float)*(m0 + min(32*w + g + 8*i, rows - 1));
            bg[i] = *(const float *) ((const char *) e.bias + at);
            bu[i] = *(const float *) ((const char *) e.bias2 + at);
        }
    }
    const auto columns = [&](const int j) {
#pragma unroll
        for (int l1 = 0; l1 < 2; ++l1) {
            const int     cc   = c0 + 8*j + 2*q + l1;
            const size_t  row  = (size_t) co[cc]*a.ld + m0 + 32*w + g;
            const float * gate = a.dst + row;
            const half  * gate16 = (const half *) a.dst + row;
            float v[4], am = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float x = E::chunks && e.gate16 ? __half2float(gate16[8*i]) : gate[8*i];
                float u = sum[i >> 1][j][2*(i & 1) + l1];
                if constexpr (E::biased) {
                    x += bg[i];
                    u += bu[i];
                }
                if constexpr (OP == 3) { // SWIGLU_OAI: silu with a slope of a gate bounded above, times 1 + the bounded up product
                    x = fminf(x, e.limit);
                    x = x/(1.0f + expf(-e.alpha*x));
                    u = 1.0f + fmaxf(fminf(u, e.limit), -e.limit);
                } else if constexpr (OP == 2) {
                    x = x/(1.0f + expf(-x));
                } else {
                    x = amp_mm_act(e.op, x);
                }
                v[i] = in[i]*x*u;
                am = fmaxf(am, fabsf(v[i]));
            }
            if constexpr (E::glu == AMP_MX_GLU) {
                if (cc < nc) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (32*w + g + 8*i < rows) {
                            ((float *) e.act)[row + 8*i] = v[i];
                        }
                    }
                }
                continue;
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const float id = am > 0.0f ? 127.0f/am : 0.0f;
            const float d  = am > 0.0f ? 1.0f/id : 0.0f;
            int n = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = (int) roundf(v[i]*id);
                n += k;
                y[cc*AMP_MM_YCHUNK + 16 + 32*w + g + 8*i] = (char) k;
            }
            n += __shfl_xor_sync(0xffffffffu, n, 16);
            n += __shfl_xor_sync(0xffffffffu, n, 8);
            n += __shfl_xor_sync(0xffffffffu, n, 4);
            if (g == 0) {
                *(uint32_t *) (y + cc*AMP_MM_YCHUNK + 4*w) = E::d4 ? __float_as_uint(d) : amp_mm_h2u(d, d*(float) n);
            }
        }
    };
    // by hand: a loop of this size stays a loop, and an index that is not constant puts the sums of the whole kernel into local memory
    columns(0); columns(1); columns(2); columns(3); columns(4); columns(5); columns(6); columns(7);
}
template <typename E>
AMP_MM_FN void amp_mx_glu(const float (&sum)[2][8][4], const amp_mm_args & a, const E & e, const int * co, const int nc, const int c0, const int m0, const int rows, const int w,
        char * y, const int expert = 0) {
    if constexpr (E::biased) {
        if (e.op == 3) {
            amp_mx_glu_as<3>(sum, a, e, co, nc, c0, m0, rows, w, y, expert);
            return;
        }
    }
    if (e.op == 2) {
        amp_mx_glu_as<2>(sum, a, e, co, nc, c0, m0, rows, w, y, expert);
    } else {
        amp_mx_glu_as<-1>(sum, a, e, co, nc, c0, m0, rows, w, y, expert);
    }
}
template <int THREADS, typename E>
AMP_MM_FN void amp_mx_chunks(const E & e, const int * co, const int nc, const int m0, const char * y) { // neighbouring threads write neighbouring bytes
    char * const out = e.act + (size_t) (m0/128)*e.n_act*AMP_MM_YCHUNK;
    if (m0 % 128 != 0) { // 64 rows behind the start of a chunk: the upper half of that one and the lower half of the next
        for (int p = threadIdx.x; p < 8*nc; p += THREADS) {
            const int    c = p >> 3, i = p & 3, hi = (p >> 2) & 1;
            const char * f = y + c*AMP_MM_YCHUNK;
            char * const t = out + ((size_t) co[c] + (hi ? (size_t) e.n_act : 0))*AMP_MM_YCHUNK;
            *(uint4 *) (t + 16 + (hi ? 0 : 64) + 16*i) = *(const uint4 *) (f + 16 + 64*hi + 16*i);
            if (i == 0) {
                *(uint2 *) (t + (hi ? 0 : 8)) = *(const uint2 *) (f + 8*hi);
            }
        }
        return;
    }
    for (int p = threadIdx.x; p < nc*(AMP_MM_YCHUNK/16); p += THREADS) {
        *(uint4 *) (out + (size_t) co[p/(AMP_MM_YCHUNK/16)]*AMP_MM_YCHUNK + 16*(p % (AMP_MM_YCHUNK/16))) = *(const uint4 *) (y + 16*p);
    }
}

template <typename T, typename E>
__launch_bounds__(AMP_MM_THREADS, 2)
static __global__ void amp_mm_kernel(const amp_mm_args a, const E e) {
    extern __shared__ __align__(16) char amp_mm_smem[];
    amp_mm_shared<T> & S = *reinterpret_cast<amp_mm_shared<T> *>(amp_mm_smem);

    const int nk   = a.K/128;
    const int mt   = (a.m + AMP_MM_ROWS - 1)/AMP_MM_ROWS;
    int m0, n0 = 0;
    int o = 0, nc = 0;       // E::ids: first entry of the tile in e.rows and e.cols, its columns
    const char * wx = a.x;
    if constexpr (E::ids) {
        const int ti = blockIdx.x/mt;
        if (ti >= *e.n_tiles) {
            return;
        }
        const int ex = e.tiles[2*ti];
        m0  = (int) (blockIdx.x % mt)*AMP_MM_ROWS;
        o   = e.off[ex] + e.tiles[2*ti + 1];
        nc  = min(e.off[ex + 1] - o, AMP_MM_COLS);
        wx += (size_t) e.exps[ex]*e.nb2;
    } else {
        const int nt  = (a.n + AMP_MM_COLS - 1)/AMP_MM_COLS;
        const int bid = blockIdx.x;
        const int pan = bid/(mt*a.panel);
        const int pw  = min(a.panel, nt - pan*a.panel);
        const int in  = bid - pan*mt*a.panel;
        m0 = (in/pw)*AMP_MM_ROWS;
        n0 = (pan*a.panel + in%pw)*AMP_MM_COLS;
        nc = min(a.n - n0, AMP_MM_COLS);
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = (tid >> 5) & 3; // 32 rows
    const int cg   = tid >> 7;       // 32 or 64 columns
    constexpr int NJ = 8/AMP_MM_CG;
    const int g    = lane >> 2; // fragment layout of m16n8k*: rows g and g + 8, columns 2q and 2q + 1
    const int q    = lane & 3;
    const int nrow = min(a.m - m0, AMP_MM_ROWS);

    // What this thread copies: piece tid & 3 of rows (tid >> 2) + 32*i, and pieces tid + 128*i of the activation (its columns lie side by side)
    const int      r0    = tid >> 2;
    const int      piece = 16*(tid & 3);
    const char *   sx    = wx + (size_t) (m0 + r0)*a.nbx + piece;
    const char *   sy    = a.y + (E::ids ? 0 : (size_t) n0*AMP_MM_YCHUNK + 16*tid);
    const size_t   xstep = 32*a.nbx;
    const size_t   ystep = (size_t) a.n*AMP_MM_YCHUNK;
    const uint32_t ah    = (uint32_t) __cvta_generic_to_shared(T::hdr == 16 ? S.h[0][tid] : S.h[0][r0] + piece);
    const uint32_t ax    = (uint32_t) __cvta_generic_to_shared(S.x[0][r0] + piece);
    const uint32_t ay    = (uint32_t) __cvta_generic_to_shared(S.y[0][0] + 16*tid);
    const char *   sh    = wx + (size_t) (m0 + tid)*a.nbx; // 16-byte headers: one row per thread
    const bool     cp    = cg == 0;                         // the first 128 threads copy the weights
    // E::ids: the first 128 bytes of columns (tid >> 3) + 16*i, the last 16 of column tid
    uint32_t ry[5] = {};
    if constexpr (E::ids) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ry[i] = (uint32_t) e.rows[o + min((tid >> 3) + 16*i, nc - 1)]*AMP_MM_YCHUNK + 16*(tid & 7);
        }
        ry[4] = (uint32_t) e.rows[o + min(tid & 63, nc - 1)]*AMP_MM_YCHUNK + 128;
    }
    auto fetch = [&](const int kc) {
        const int half = kc & 1;
        if (!half) {
            const uint32_t o = ((kc >> 1) & 1)*(uint32_t) sizeof(S.h[0]);
            if constexpr (T::hdr == 16) {
                if (tid < nrow && cp) {
                    amp_mm_copy16(ah + o, sh);
                }
                sh += T::block;
            } else {
                const char * p = sx;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + 32*i < nrow && (tid & 3) < T::hdr/16 && cp) {
                        amp_mm_copy16(ah + o + 32*T::hdr*i, p);
                    }
                    p += xstep;
                }
            }
        }
        const char * p = sx + T::hdr + 64*half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + 32*i < nrow && cp) {
                amp_mm_copy16(ax + half*(uint32_t) sizeof(S.x[0]) + 32*64*i, p);
            }
            p += xstep;
        }
        // up to 63 columns behind the last one are copied too: the activation buffer is padded for tiles at least this wide
        const uint32_t dy = ay + half*(uint32_t) sizeof(S.y[0]);
        if constexpr (E::ids) {
            const uint32_t yb = dy - 16*tid;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                amp_mm_copy16(yb + ((tid >> 3) + 16*i)*AMP_MM_YCHUNK + 16*(tid & 7), sy + ry[i]);
            }
            if (tid < 64) {
                amp_mm_copy16(yb + tid*AMP_MM_YCHUNK + 128, sy + ry[4]);
            }
        } else {
            amp_mm_copy16_at<0>(dy, sy);
            amp_mm_copy16_at<2048>(dy, sy);
            amp_mm_copy16_at<4096>(dy, sy);
            amp_mm_copy16_at<6144>(dy, sy);
            if (tid < 64) {
                amp_mm_copy16_at<8192>(dy, sy);
            }
        }
        sx += half ? T::block : 0;
        sy += ystep;
    };

    float sum[2][NJ][4]; // rows 16t + g + 8(l >> 1) of the warp, columns 8j + 2q + (l & 1)
    int bias[4];
    asm volatile("mov.b32 %0, 0x4B400000; mov.b32 %1, 0x4B400000; mov.b32 %2, 0x4B400000; mov.b32 %3, 0x4B400000;"
        : "=r"(bias[0]), "=r"(bias[1]), "=r"(bias[2]), "=r"(bias[3]));

    for (int turn = 0; turn < (E::glu ? 2 : 1); ++turn) { // the gate weights, then the up weights
        if constexpr (E::glu != 0) {
            if (turn == 1) {
                sx += (int64_t) (e.x2 - a.x) - (int64_t) (nk/2)*T::block;
                sh += (int64_t) (e.x2 - a.x) - (int64_t) (nk/2)*T::block;
                sy  = a.y;
            }
        }
#pragma unroll
        for (int i = 0; i < 8*NJ; ++i) {
            sum[i & 1][i >> 3][(i >> 1) & 3] = 0.0f;
        }
        fetch(0);
        amp_mm_commit();
        for (int kc = 0; kc < nk; ++kc) {
            const int half = kc & 1;
            const int sp   = (kc >> 1) & 1;
            if (kc + 1 < nk) {
                fetch(kc + 1);
            }
            amp_mm_commit();
            amp_mm_wait1();
            __syncthreads();
            if (cp) {
                const uint4  h  = *(const uint4 *) S.h[sp][tid];
                const uint32_t s = amp_mm_scales(h, half);
                const float d  = amp_mm_half0(h.x);
                const float dh = d*T::hi_scale;
                *(float4 *) S.dx[tid] = make_float4(d*amp_mm_u8(s & 0xff), dh*amp_mm_u8((s >> 8) & 0xff), d*amp_mm_u8((s >> 16) & 0xff), dh*amp_mm_u8(s >> 24));
                if (half) {
                    const float dm = -amp_mm_half1(h.x);
                    uint32_t f[4];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t v = amp_mm_mins(h, e);
                        f[2*e]     = amp_mm_h2u(dm*amp_mm_u8(v & 0xff),         dm*amp_mm_u8((v >> 8) & 0xff));
                        f[2*e + 1] = amp_mm_h2u(dm*amp_mm_u8((v >> 16) & 0xff), dm*amp_mm_u8(v >> 24));
                    }
                    *(uint4 *) S.mins(tid, sp) = make_uint4(f[0], f[1], f[2], f[3]);
                }
            }
            {
                const int col = tid - (AMP_MM_THREADS - AMP_MM_COLS);
                if (col >= 0) {
                    char * const yr = S.y[half][col];
                    const uint4  u  = *(const uint4 *) yr;
                    *(float4 *) yr = make_float4(amp_mm_half0(u.x), amp_mm_half0(u.y), amp_mm_half0(u.z), amp_mm_half0(u.w));
                    *(uint2 *) (S.s[col] + 2*(kc & (T::mins - 1))) = make_uint2(__byte_perm(u.x, u.y, 0x7632), __byte_perm(u.z, u.w, 0x7632));
                }
            }
            __syncthreads();
            const char * const xs = S.x[half][w*32];
            const char * const ys = S.y[half][8*NJ*cg];
            float dx[4][4]; // rows g + 8r of the warp
            float cx[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 v = *(const float4 *) S.dx[w*32 + g + 8*r];
                dx[r][0] = v.x;
                dx[r][1] = v.y;
                dx[r][2] = v.z;
                dx[r][3] = v.w;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    cx[r][i] = -AMP_MM_BIAS*dx[r][i];
                }
            }
            typename T::state st[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                T::begin(st[t], S.h[sp][w*32 + 16*t], lane, half);
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                uint32_t fa[2][2][4]; // [low / high 32 values][t]
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    uint32_t r[4];
                    amp_mm_ldmatrix(r, xs + (16*t + (lane & 15))*64 + 32*jj + (lane & 16));
                    T::frag(fa[0][t], fa[1][t], r, st[t], jj);
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    uint32_t fb[4];
                    amp_mm_ldmatrix(fb, ys + (8*j + (lane & 7))*AMP_MM_YCHUNK + 16 + 64*jj + 16*(lane >> 3));
                    const float2 e0 = *(const float2 *) (ys + (8*j + 2*q)*AMP_MM_YCHUNK     + 8*jj);
                    const float2 e1 = *(const float2 *) (ys + (8*j + 2*q + 1)*AMP_MM_YCHUNK + 8*jj);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            int c[4];
                            amp_mm_mma_i8(c, fa[p][t], fb[2*p], fb[2*p + 1], bias);
                            const int   i  = 2*jj + p;
                            const float y0 = p ? e0.y : e0.x;
                            const float y1 = p ? e1.y : e1.x;
                            float * s = sum[t][j];
                            s[0] = fmaf(fmaf(__int_as_float(c[0]), dx[2*t][i],     cx[2*t][i]),     y0, s[0]);
                            s[1] = fmaf(fmaf(__int_as_float(c[1]), dx[2*t][i],     cx[2*t][i]),     y1, s[1]);
                            s[2] = fmaf(fmaf(__int_as_float(c[2]), dx[2*t + 1][i], cx[2*t + 1][i]), y0, s[2]);
                            s[3] = fmaf(fmaf(__int_as_float(c[3]), dx[2*t + 1][i], cx[2*t + 1][i]), y1, s[3]);
                        }
                    }
                }
            }
            if ((kc & (T::mins - 1)) == T::mins - 1 || kc == nk - 1) { // min term of the last 512 or 256 values
                const bool two = (kc & 3) == 3 && T::mins == 4;
                uint32_t ma[2][4];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int row = w*32 + 16*t + g + 8*i;
                        ma[t][i]     = S.mins(row, T::mins == 4 ? 0 : sp)[q];
                        ma[t][2 + i] = two ? S.mins(row, 1)[q] : 0;
                    }
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const uint32_t * b  = S.s[8*NJ*cg + 8*j + g];
                    const uint32_t   b1 = two ? b[(2*T::mins - 4) + q] : 0; // K of one superblock: nobody has written that half
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        amp_mm_mma_f16(sum[t][j], ma[t], b[q], b1);
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (E::glu != 0) {
            if (turn == 1) {
                int * const co = (int *) S.x[0][0];
                if (tid < 64) {
                    co[tid] = e.cols[o + min(tid, nc - 1)];
                }
                __syncthreads();
                amp_mx_glu(sum, a, e, co, nc, 0, m0, nrow, w, S.y[0][0]);
                if constexpr (E::chunks) {
                    __syncthreads();
                    amp_mx_chunks<AMP_MM_THREADS>(e, co, nc, m0, S.y[0][0]);
                }
                return;
            }
        }
        const auto put = [&](const int t) { // twice by hand: as a loop the compiler moves the sums to local memory
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int r = w*32 + 16*t + g + 8*(l >> 1);
                    const int c = 8*NJ*cg + 8*j + 2*q + (l & 1);
                    if (r < nrow && c < nc) {
                        amp_mm_store(e, a, (size_t) amp_mm_result_row(e, o + c, n0 + c)*a.ld + m0 + r, sum[t][j][l]);
                    }
                }
            }
        };
        put(0);
        put(1);
    }
}
