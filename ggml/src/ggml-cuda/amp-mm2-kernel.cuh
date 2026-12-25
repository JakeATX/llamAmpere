#pragma once
// Prompt mat-mul of Q5_K weights on the int8 tensor cores of Ampere, for products with enough rows and columns to fill the card with larger
// blocks (amp-mm2.cu decides): one block per SM computes 128 rows x 128 columns with 8 warps in two groups of 4, 32 rows x 64 columns per warp.
// Same products, scales and sums as amp-mm-kernel.cuh, which it uses; per product it copies the weights half as often.
//
// The groups take turns on the tensor cores: one issues 16 products (256 clocks) while the other scales the 64 sums per thread of its last 16.
// The turn is a token (named barriers): it goes out before the last products of a group, so the products of the next one queue behind them.
// Every K step of 128 values has four turns per group. The token also orders all other work, there is no block-wide barrier inside the loop:
//   group 1, turn 0: copies the activation of the next step (both groups have left the step before), turn 2: unpacks its scales
//   group 0, turn 1: copies the weights of the next step, turn 3: unpacks their scales
// RTX 3090, 300 W: 6 to 11% less time than amp-mm-kernel.cuh for Q5_K with 5120 to 17408 rows, no difference for Q4_K.
#include "amp-mm-kernel.cuh"

namespace amp_mm2 {

constexpr int ROWS = 128, COLS = 128, NW = 8, NT = NW*32, ST = 2;

constexpr int EARLY = 3; // column blocks (of 8) computed after the token is passed on

constexpr int XP = 80; // bytes from row to row: an odd number of 16-byte words, so the 8 rows of an ldmatrix lie in 8 different bank groups
template <typename T> struct smem {
    char     x[ST][ROWS][XP];
    char     y[ST][COLS][AMP_MM_YCHUNK];
    float    dx[ST][ROWS][4];
    char     h[2][ROWS][T::hdr];
    uint32_t mn[2][ROWS][8]; // -dmin*m of 512 values, F16
    uint32_t sm[2][COLS][8]; // d*sum of 512 values, F16
};

AMP_MM_FN void bar_sync(const int id, const int n)   { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
AMP_MM_FN void bar_arrive(const int id, const int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#if __CUDA_ARCH__ >= 800
AMP_MM_FN void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
#else
AMP_MM_FN void cp_wait0() {}
#endif

enum { TOK = 1 /* + group */ };

template <typename T>
__launch_bounds__(NT, 1)
static __global__ void kernel(const amp_mm_args a) {
    extern __shared__ __align__(16) char mem[];
    smem<T> & S = *reinterpret_cast<smem<T> *>(mem);
    const int nk   = a.K/128;
    const int mt   = (a.m + ROWS - 1)/ROWS;
    const int nt   = (a.n + COLS - 1)/COLS;
    const int bid  = blockIdx.x;
    const int pan  = bid/(mt*a.panel);
    const int pw   = min(a.panel, nt - pan*a.panel);
    const int in   = bid - pan*mt*a.panel;
    const int m0   = (in/pw)*ROWS;
    const int n0   = (pan*a.panel + in%pw)*COLS;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int grp  = tid >> 7, w = (tid >> 5) & 3, gt = tid & 127;
    const int g    = lane >> 2, q = lane & 3; // fragment layout of m16n8k*: rows g and g + 8, columns 2q and 2q + 1
    const int nrow = min(a.m - m0, ROWS);
    const int ncol = min(a.n - n0, COLS);

    // neighbouring threads copy neighbouring bytes
    const int r0 = gt >> 2, piece = 16*(gt & 3);
    auto copy_w = [&](const int kc) { // rows r0 + 32 i, group 0
        const int half = kc & 1;
        const char * p = a.x + (size_t) (m0 + r0)*a.nbx + (size_t) (kc >> 1)*T::block + piece;
        char * const h = S.h[(kc >> 1) & 1][0], * const x = S.x[kc % ST][0];
        if (!half) {
            if constexpr (T::hdr == 16) { // one row per thread
                if (gt < nrow) {
                    amp_mm_copy16((uint32_t) __cvta_generic_to_shared(h + 16*gt), a.x + (size_t) (m0 + gt)*a.nbx + (size_t) (kc >> 1)*T::block);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (r0 + 32*i < nrow && (gt & 3) < T::hdr/16) {
                        amp_mm_copy16((uint32_t) __cvta_generic_to_shared(h + (r0 + 32*i)*T::hdr + piece), p + 32*i*a.nbx);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + 32*i < nrow) {
                amp_mm_copy16((uint32_t) __cvta_generic_to_shared(x + (r0 + 32*i)*XP + piece), p + 32*i*a.nbx + T::hdr + 64*half);
            }
        }
        amp_mm_commit();
    };
    auto copy_y = [&](const int kc) { // group 1
        const char * p = a.y + ((size_t) kc*a.n + n0)*AMP_MM_YCHUNK + 16*gt;
        char * const y = S.y[kc % ST][0] + 16*gt;
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            if (16*gt + 2048*i < ncol*AMP_MM_YCHUNK) {
                amp_mm_copy16((uint32_t) __cvta_generic_to_shared(y + 2048*i), p + 2048*i);
            }
        }
        amp_mm_commit();
    };
    auto scales_w = [&](const int kc) {
        const int half = kc & 1, sp = (kc >> 1) & 1;
        const uint4 h = *(const uint4 *) S.h[sp][gt];
        const uint32_t s = amp_mm_scales(h, half);
        const float d  = amp_mm_half0(h.x);
        const float dh = d*T::hi_scale;
        *(float4 *) S.dx[kc % ST][gt] = make_float4(d*amp_mm_u8(s & 0xff), dh*amp_mm_u8((s >> 8) & 0xff), d*amp_mm_u8((s >> 16) & 0xff), dh*amp_mm_u8(s >> 24));
        if (half) {
            const float dm = -amp_mm_half1(h.x);
            uint32_t f[4];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t v = amp_mm_mins(h, u);
                f[2*u]     = amp_mm_h2u(dm*amp_mm_u8(v & 0xff),         dm*amp_mm_u8((v >> 8) & 0xff));
                f[2*u + 1] = amp_mm_h2u(dm*amp_mm_u8((v >> 16) & 0xff), dm*amp_mm_u8(v >> 24));
            }
            *(uint4 *) (S.mn[(kc >> 2) & 1][gt] + 4*sp) = make_uint4(f[0], f[1], f[2], f[3]);
        }
    };
    auto scales_y = [&](const int kc) {
        char * const yr = S.y[kc % ST][gt];
        const uint4  u  = *(const uint4 *) yr;
        *(float4 *) yr = make_float4(amp_mm_half0(u.x), amp_mm_half0(u.y), amp_mm_half0(u.z), amp_mm_half0(u.w));
        *(uint2 *) (S.sm[(kc >> 2) & 1][gt] + 2*(kc & 3)) = make_uint2(__byte_perm(u.x, u.y, 0x7632), __byte_perm(u.z, u.w, 0x7632));
    };

    if (grp == 0) {
        copy_w(0);
    } else {
        copy_y(0);
    }
    cp_wait0();
    __syncthreads();
    if (grp == 0) {
        scales_w(0);
    } else {
        scales_y(0);
    }
    __syncthreads();

    float sum[2][8][4]; // rows 16t + g + 8(l >> 1) of the warp, columns 8j + 2q + (l & 1)
    int   c[2][8][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        sum[i & 1][i >> 3][(i >> 1) & 3] = 0.0f;
        c[i & 1][i >> 3][(i >> 1) & 3] = 0;
    }
    int bias[4];
    asm volatile("mov.b32 %0, 0x4B400000; mov.b32 %1, 0x4B400000; mov.b32 %2, 0x4B400000; mov.b32 %3, 0x4B400000;"
        : "=r"(bias[0]), "=r"(bias[1]), "=r"(bias[2]), "=r"(bias[3]));
    // The conditions of these are always true: branches keep the assembler from moving products over the barriers
    auto take = [&]() { if (a.K > 0) { bar_sync(TOK + grp, NT); } };
    auto pass = [&]() { if (a.m > 0) { bar_arrive(TOK + 1 - grp, NT); } };
    if (grp == 1) {
        bar_arrive(TOK, NT); // group 0 starts
    }
    for (int kc = 0; kc < nk; ++kc) {
        const int st = kc % ST, half = kc & 1, sp = (kc >> 1) & 1, mb = (kc >> 2) & 1;
        const char * const xs = S.x[st][w*32];
        const char * const ys = S.y[st][64*grp];
        const bool more = kc + 1 < nk;
        typename T::state hs[2];
        uint32_t fa[2][2][4]; // [low / high 32 values][t]
        uint32_t fb[8][4];    // both 32-value groups of a pair of phases
        float2   dy[8][2];
        float2   dw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int jj = i >> 1, p = i & 1;
            // group 0 sees what group 1 wrote only after its token: in phase 0 the fragments are loaded after it
            if (i == 0) {
                take();
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    T::begin(hs[t], S.h[sp][w*32 + 16*t], lane, half);
                }
            }
            if (p == 0) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    uint32_t r[4];
                    amp_mm_ldmatrix(r, xs + (16*t + (lane & 15))*XP + 32*jj + (lane & 16));
                    T::frag(fa[0][t], fa[1][t], r, hs[t], jj);
                }
            }
            if (p == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amp_mm_ldmatrix(fb[j], ys + (8*j + (lane & 7))*AMP_MM_YCHUNK + 16 + 64*jj + 16*(lane >> 3));
                }
            }
            if (i == 2 && grp == 1 && more) {
                cp_wait0();
            }
            if (i == 3 && grp == 0 && more) {
                cp_wait0();
            }
            if (i != 0) {
                take();
            }
            auto products = [&](const int j0, const int j1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < j0 || j >= j1) {
                        continue;
                    }
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        amp_mm_mma_i8(c[t][j], fa[p][t], fb[j][2*p], fb[j][2*p + 1], bias);
                    }
                }
            };
            if (a.n > 0) {
                products(0, 8 - EARLY);
            }
            pass();
            if (a.nbx > 0) {
                products(8 - EARLY, 8);
            }
            if (more) {
                if (i == 0 && grp == 1) {
                    copy_y(kc + 1);
                }
                if (i == 1 && grp == 0) {
                    copy_w(kc + 1);
                }
                if (i == 2 && grp == 1) {
                    scales_y(kc + 1);
                }
                if (i == 3 && grp == 0) {
                    scales_w(kc + 1);
                }
            }
            if (p == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    dw[r] = *(const float2 *) (S.dx[st][w*32 + g + 8*r] + 2*jj);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dy[j][0] = *(const float2 *) (ys + (8*j + 2*q)*AMP_MM_YCHUNK     + 8*jj);
                    dy[j][1] = *(const float2 *) (ys + (8*j + 2*q + 1)*AMP_MM_YCHUNK + 8*jj);
                }
            }
            float dx[4], cx[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                dx[r] = p ? dw[r].y : dw[r].x;
                cx[r] = -AMP_MM_BIAS*dx[r];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float y0 = p ? dy[j][0].y : dy[j][0].x;
                const float y1 = p ? dy[j][1].y : dy[j][1].x;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float * s = sum[t][j];
                    s[0] = fmaf(fmaf(__int_as_float(c[t][j][0]), dx[2*t],     cx[2*t]),     y0, s[0]);
                    s[1] = fmaf(fmaf(__int_as_float(c[t][j][1]), dx[2*t],     cx[2*t]),     y1, s[1]);
                    s[2] = fmaf(fmaf(__int_as_float(c[t][j][2]), dx[2*t + 1], cx[2*t + 1]), y0, s[2]);
                    s[3] = fmaf(fmaf(__int_as_float(c[t][j][3]), dx[2*t + 1], cx[2*t + 1]), y1, s[3]);
                }
            }
        }
        if ((kc & 3) == 3 || kc == nk - 1) { // sum over the 32-value groups of (-dmin*m) * (d*sum): an F16 product
            const bool two = (kc & 3) == 3;
            uint32_t ma[2][4], b[8][2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t * r = S.mn[mb][w*32 + 16*t + g + 8*i];
                    ma[t][i]     = r[q];
                    ma[t][2 + i] = two ? r[4 + q] : 0;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t * r = S.sm[mb][64*grp + 8*j + g];
                b[j][0] = r[q];
                b[j][1] = two ? r[4 + q] : 0;
            }
            take();
            if (a.n > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        amp_mm_mma_f16(sum[t][j], ma[t], b[j][0], b[j][1]);
                    }
                }
            }
            pass();
        }
    }
    if (grp == 0) {
        take(); // the last token of group 1
    }

#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int r = w*32 + 16*t + g + 8*(l >> 1);
                const int cc = 64*grp + 8*j + 2*q + (l & 1);
                if (r < nrow && cc < ncol) {
                    a.dst[(size_t) (n0 + cc)*a.ld + m0 + r] = sum[t][j][l];
                }
            }
        }
    }
}

} // namespace amp_mm2
