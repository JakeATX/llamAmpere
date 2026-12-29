// Prompt attention for F16 K and V with heads of 512 values on Ampere (compute capability 8.6), also with K of 576 (latent attention: 512 values and 64
// with the position): softmax(scale Q K^T + mask) V for 64 queries of one head per block. See amp-fa.cuh.
//
// 128 queries of 512 values do not fit into shared memory and their sums of P V not into registers. So a warp has 16 queries and one half of the
// channels: the queries stay in its registers as fragments of the products (all but a few), and so do the sums of its half. The two warps of 16
// queries add their halves of Q K^T through shared memory and then both do the same softmax.
//
// The rest is the plan of amp-fa-kernel.cuh: two groups of 4 warps take turns on the tensor cores, each scheduler has one warp of each group; group 1
// is the last reader of a tile of K or V and writes the next one over it. The last products of a turn go out after the token.
#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh"
#include "ggml-defaults.h"

#include <atomic>

#ifndef GGML_CUDA_AMP_FA_WIDE_QR
#define GGML_CUDA_AMP_FA_WIDE_QR 15
#endif

namespace amp_fa_wide {
using namespace amp_fa;

constexpr int DV = 512, DVH = DV/2;                     // channels of V in a head, in a warp
constexpr int BN = GGML_CUDA_AMP_FA_WIDE_KEYS;          // keys per tile
constexpr int BQ = GGML_CUDA_AMP_FA_WIDE_ROWS;          // queries per block
constexpr int STRIPS   = BQ/16;
constexpr int HALF_SUM = 16*BN*(int) sizeof(float);     // Q K^T of one warp
constexpr int PAIR     = 4;                             // + strip: barrier of its two warps
static_assert(2*STRIPS == NW && PAIR + STRIPS <= 16);

// QR: of the DK/32 steps of 16 channels a warp has, the queries of this many stay in registers, those of the others lie in shared memory
template <int DK, int QR> struct layout {
    static constexpr int NS    = DK/32;
    static constexpr int k_row = 2*DK + 16, v_row = 2*DV + 16;  // padded: the rows of one ldmatrix lie in different banks
    static constexpr int q     = 2*STRIPS*HALF_SUM;             // fragments of the queries that are not in registers: 16 bytes a thread and step
    static constexpr int k     = q + NW*(NS - QR)*512;
    static constexpr int v     = k + BN*k_row;
    static constexpr int bytes = v + BN*v_row;
    static_assert(DK % 32 == 0 && QR <= NS && bytes <= 102400);  // the most a block may have on 8.6
};

// The same value, but not known to be the same: what is derived from it is computed in place. Without it the parts of the addresses of the copies and of
// the mask are taken out of the loop over the tiles, where the products have every register, and end up on the stack.
static __device__ __forceinline__ int in_place(const int x) {
    int y;
    asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

// SUMS: 0 = F32 sums, else P V in F16 within a key tile (cards that add in F32 at half the rate). AHEAD: fragments of K or V loaded ahead of their
// products, the products of as many are issued after the token has gone
template <int DK, int QR, int SUMS, int AHEAD>
__launch_bounds__(NT, 1) static __global__ void amp_fa_wide_prompt(const amp_fa_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr float L2E = 1.4426950408889634f;
    constexpr float PS  = p_exp(SUMS);
    using M = layout<DK, QR>;
    constexpr int NS = M::NS, NV = DVH/16; // steps along the channels of K, of V
    extern __shared__ __align__(16) char mem[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32, grp = warp/(NW/2);
    const int g = lane/4, t = lane%4, r8 = lane%8, m4 = lane/8;
    const int strip = warp/2, half_of = warp%2;
    const int h = blockIdx.y, hkv = h/a.gqa, q0 = blockIdx.x*BQ + strip*16 + g; // rows q0 and q0 + 8
    const uint8_t * fl = a.flags + (size_t) (blockIdx.x*BQ/ROWS)*a.n_ktiles;     // made for tiles of ROWS queries

    // group 0 copies the first K tile and group 1 the first V tile, from then on group 1 copies all: pieces of 16 bytes, 64 to a row (K of 576: 72)
    const auto copy = [&](const uint32_t to, const uint64_t p, const uint32_t nb, const auto row, const auto rows) { // rows/row more rows below p
        constexpr int R = decltype(row)::value, RS = decltype(rows)::value;
#pragma unroll
        for (int i = 0; i < BN/RS; ++i) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to + i*RS*R), "l"(mad(i*RS, nb, p)));
        }
    };
    const auto load = [&](const int v, const int j) {
        const int at = in_place(tid) % GT, hk = in_place(hkv);
        const uint32_t piece = 16*(at % 64), r0 = at/64;
        const uint32_t nb = v ? (uint32_t) a.v_nb1 : (uint32_t) a.k_nb1;
        const uint64_t b  = v ? (uint64_t) a.V + hk*a.v_nb2 : (uint64_t) a.K + hk*a.k_nb2;
        if (v) {
            copy(sp(mem + M::v) + r0*M::v_row + piece, mad(j*BN + r0, nb, b + piece), nb, std::integral_constant<int, M::v_row>(), std::integral_constant<int, GT/64>());
        } else {
            copy(sp(mem + M::k) + r0*M::k_row + piece, mad(j*BN + r0, nb, b + piece), nb, std::integral_constant<int, M::k_row>(), std::integral_constant<int, GT/64>());
            if constexpr (DK == 576) {
                const uint32_t piece8 = 1024 + 16*(at % 8), r8k = at/8;
                copy(sp(mem + M::k) + r8k*M::k_row + piece8, mad(j*BN + r8k, nb, b + piece8), nb, std::integral_constant<int, M::k_row>(), std::integral_constant<int, GT/8>());
            }
        }
    };
    static_assert(DK == 512 || DK == 576);
    const int k_end = (int) ((int64_t) (blockIdx.z + 1)*a.n_ktiles/a.segs);
    const auto next = [&](int j) { // the next tile with a visible cell from j on, -1 at the end
        for (; j < k_end; ++j) {
            if (fl[j]) {
                return j;
            }
        }
        return -1;
    };
    int j = next((int) ((int64_t) blockIdx.z*a.n_ktiles/a.segs)), j1 = j < 0 ? -1 : next(j + 1); // this tile and the next one
    if (j >= 0) {
        load(grp, j);
    }
    cp_commit();

    uint32_t A[QR][4]; // the queries, times scale log2(e), as mma takes them: rows g and g + 8, values 2 t of 0-7, then of 8-15
    uint4 * const qs = (uint4 *) (mem + M::q) + warp*(NS - QR)*32 + lane;
    {
        const float s = a.scale*L2E;
        const bool in[2] = { q0 < a.n_q, q0 + 8 < a.n_q };
        const float * qr[2] = { (const float *) (a.Q + q0*a.q_nb1 + h*a.q_nb2) + half_of*(DK/2) + 2*t, (const float *) (a.Q + (q0 + 8)*a.q_nb1 + h*a.q_nb2) + half_of*(DK/2) + 2*t };
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            uint32_t f[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float2 x = make_float2(0.0f, 0.0f);
                if (in[n%2]) {
                    x = *(const float2 *) (qr[n%2] + 16*i + 8*(n/2));
                }
                f[n] = pack(x.x*s, x.y*s);
            }
            if (i < QR) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    A[i][n] = f[n];
                }
            } else {
                qs[(i - QR)*32] = make_uint4(f[0], f[1], f[2], f[3]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    const uint32_t ka = sp(mem + M::k) + half_of*DK    + (r8 + (m4 >> 1)*8)*M::k_row + (m4 & 1)*16;  // keys 0-7 (values 0-7, 8-15), keys 8-15
    const uint32_t va = sp(mem + M::v) + half_of*DVH*2 + (r8 + (m4 & 1)*8)*M::v_row + (m4 >> 1)*16;  // keys 0-7, 8-15 of values 0-7, then of 8-15
    float4 * const xs = (float4 *) (mem + strip*2*HALF_SUM);                                         // Q K^T of the two warps

    float O[DVH/8][4];
#pragma unroll
    for (int i = 0; i < DVH/8; ++i) {
        O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f; // rows g and g + 8: running maximum, this lane's part of the sum
    // The branches around the products are always taken: they keep the assembler from moving products over the token
    const auto take = [&]() { bar_sync(TOK + grp, NT); };
    const auto pass = [&]() { bar_arrive(TOK + 1 - grp, NT); };
    if (grp == 1) {
        bar_arrive(TOK, NT);
    }

    while (j >= 0) {
        float C[BN/8][4];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            C[i][0] = C[i][1] = C[i][2] = C[i][3] = 0.0f;
        }
        if (grp == 1) {
            cp_wait<0>(); // V of this step, for group 0
        }
        take();
        uint32_t F[AHEAD + 1][4];
        constexpr int NK = NS*(BN/16), NP = NV*(BN/16); // fragments of a turn
        uint32_t As[4]; // the queries of a step that are not in registers: the first steps of a turn
        const auto kf = [&](const int e) { ldm(F[e % (AHEAD + 1)], ka + (e % (BN/16))*16*M::k_row + (NS - 1 - e/(BN/16))*32); };
        const auto qk = [&](const int e) {
            const uint32_t (&f)[4] = F[e % (AHEAD + 1)];
            const int n = e % (BN/16), s = NS - 1 - e/(BN/16);
            if (s >= QR && n == 0) {
                const uint4 x = qs[(s - QR)*32];
                As[0] = x.x;
                As[1] = x.y;
                As[2] = x.z;
                As[3] = x.w;
            }
            const uint32_t (&q)[4] = s >= QR ? As : A[s >= QR ? 0 : s];
            mma(C[2*n + 0], q, f[0], f[1]);
            mma(C[2*n + 1], q, f[2], f[3]);
        };
        if (a.n_q > 0) {
#pragma unroll
            for (int e = 0; e < AHEAD; ++e) {
                kf(e);
            }
#pragma unroll
            for (int e = 0; e < NK - AHEAD; ++e) {
                kf(e + AHEAD);
                qk(e);
            }
        }
        if (a.n_kv > 0) {
            pass();
        }
        if (a.gqa > 0) {
#pragma unroll
            for (int e = NK - AHEAD; e < NK; ++e) {
                qk(e);
            }
        }
        if (grp == 1) {
            if (j1 >= 0) {
                bar_sync(READ, GT);
                load(0, j1);
            }
            cp_commit();
        }
        if (half_of == 0 && fl[j] == 2) { // the mask goes into one of the halves
            const int id = in_place(tid), q_at = blockIdx.x*BQ + id/64*16 + id % 32/4; // q0
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float2 x = make_float2(0.0f, 0.0f);
                    if (q_at + 8*u < a.n_q) {
                        x = __half22float2(mask2(a, q_at + 8*u, j*BN + i*8 + 2*t));
                    }
                    C[i][2*u + 0] += x.x*L2E;
                    C[i][2*u + 1] += x.y*L2E;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            xs[(half_of*(BN/8) + i)*32 + lane] = make_float4(C[i][0], C[i][1], C[i][2], C[i][3]);
        }
        bar_sync(PAIR + strip, 64);
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            const float4 x = xs[((1 - half_of)*(BN/8) + i)*32 + lane];
            C[i][0] += x.x;
            C[i][1] += x.y;
            C[i][2] += x.z;
            C[i][3] += x.w;
        }

        float n0 = m0, n1 = m1;
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            n0 = fmaxf(n0, fmaxf(C[i][0], C[i][1]));
            n1 = fmaxf(n1, fmaxf(C[i][2], C[i][3]));
        }
        n0 = fmaxf(n0, __shfl_xor_sync(0xFFFFFFFFu, n0, 1));
        n0 = fmaxf(n0, __shfl_xor_sync(0xFFFFFFFFu, n0, 2));
        n1 = fmaxf(n1, __shfl_xor_sync(0xFFFFFFFFu, n1, 1));
        n1 = fmaxf(n1, __shfl_xor_sync(0xFFFFFFFFu, n1, 2));
        if (__any_sync(0xFFFFFFFFu, n0 > m0 || n1 > m1)) { // a new row maximum rescales the sums so far
            const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - n0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - n1);
            m0 = n0;
            m1 = n1;
            l0 *= f0;
            l1 *= f1;
#pragma unroll
            for (int i = 0; i < DVH/8; ++i) {
                O[i][0] *= f0;
                O[i][1] *= f0;
                O[i][2] *= f1;
                O[i][3] *= f1;
            }
        }
        const float s0 = m0 == -INFINITY ? 0.0f : PS - m0, s1 = m1 == -INFINITY ? 0.0f : PS - m1;
        uint32_t P[BN/16][4];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            const float p0 = ex2(C[i][0] + s0), p1 = ex2(C[i][1] + s0), p2 = ex2(C[i][2] + s1), p3 = ex2(C[i][3] + s1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            P[i/2][(i%2)*2 + 0] = pack(p0, p1);
            P[i/2][(i%2)*2 + 1] = pack(p2, p3);
        }

        if (grp == 1) {
            cp_wait<0>(); // K of the next step, for group 0
        }
        take();
        acc<true> T[2]; // SUMS: 16 columns of this tile
        // F32 sums: all channels of 16 keys, then of the next 16. F16 sums: all keys of 16 channels, then those into the F32 sums
        const auto n_of = [&](const int e) { return SUMS ? e % (BN/16) : e/NV; };
        const auto d_of = [&](const int e) { return SUMS ? e/(BN/16) : e % NV; };
        const auto vf = [&](const int e) { ldm_t(F[e % (AHEAD + 1)], va + n_of(e)*16*M::v_row + d_of(e)*32); };
        const auto pv = [&](const int e) {
            const uint32_t (&f)[4] = F[e % (AHEAD + 1)];
            const int n = n_of(e), d = d_of(e);
            if constexpr (SUMS != 0) {
                if (n == 0) {
                    T[0].x[0] = T[0].x[1] = T[1].x[0] = T[1].x[1] = 0;
                }
                mma(T[0].x, P[n], f[0], f[1]);
                mma(T[1].x, P[n], f[2], f[3]);
                if (n == BN/16 - 1) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 u = unpack(T[i].x[0]), w = unpack(T[i].x[1]);
                        O[2*d + i][0] += u.x;
                        O[2*d + i][1] += u.y;
                        O[2*d + i][2] += w.x;
                        O[2*d + i][3] += w.y;
                    }
                }
            } else {
                mma(O[2*d + 0], P[n], f[0], f[1]);
                mma(O[2*d + 1], P[n], f[2], f[3]);
            }
        };
        if (a.n_q > 0) {
#pragma unroll
            for (int e = 0; e < AHEAD; ++e) {
                vf(e);
            }
#pragma unroll
            for (int e = 0; e < NP - AHEAD; ++e) {
                vf(e + AHEAD);
                pv(e);
            }
        }
        if (a.n_kv > 0) {
            pass();
        }
        if (a.gqa > 0) {
#pragma unroll
            for (int e = NP - AHEAD; e < NP; ++e) {
                pv(e);
            }
        }
        if (grp == 1) {
            if (j1 >= 0) {
                bar_sync(READ, GT);
                load(1, j1);
            }
            cp_commit();
        }
        j  = j1;
        j1 = j < 0 ? -1 : next(j + 1);
    }
    cp_wait<0>();
    if (grp == 0) {
        take(); // the last token of group 1
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const bool whole = a.segs == 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int at = q0 + 8*u;
        if (at < a.n_q) {
            const float m = u ? m1 : m0, l = u ? l1 : l0;
            const int64_t pr = ((int64_t) blockIdx.z*a.n_q + at)*gridDim.y + h; // row of the partial sums
            float * o = (whole ? a.dst + at*a.dst_q + h*a.dst_h : a.part + pr*DV) + half_of*DVH + 2*t;
            const float f = !whole ? 1.0f : l > 0.0f ? 1.0f/(l + sink_p(a, h, m)) : 0.0f;
            if (!whole && t == 0 && half_of == 0) {
                a.part_ml[pr] = make_float2(m, l);
            }
#pragma unroll
            for (int i = 0; i < DVH/8; ++i) {
                *(float2 *) (o + i*8) = make_float2(O[i][2*u + 0]*f, O[i][2*u + 1]*f);
            }
        }
    }
#endif
}

template <int DK, int SUMS, int AHEAD>
static void launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const dim3 grid) {
    constexpr int QR = GGML_CUDA_AMP_FA_WIDE_QR;
    constexpr int smem = layout<DK, QR>::bytes;
    static bool raised[GGML_CUDA_MAX_DEVICES] = {};
    if (!raised[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(amp_fa_wide_prompt<DK, QR, SUMS, AHEAD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        raised[ctx.device] = true;
    }
    amp_fa_wide_prompt<DK, QR, SUMS, AHEAD><<<grid, NT, smem, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int DK>
static void run(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int sums, const dim3 grid) {
    static const int ahead = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_WIDE_AHEAD");
        return e && *e ? atoi(e) : 2;
    }();
    switch (2*(ahead > 1 ? 1 : 0) + (sums != 0)) {
        case 0:  launch<DK, 0, 1>(ctx, a, grid); break;
        case 1:  launch<DK, 1, 1>(ctx, a, grid); break;
        case 2:  launch<DK, 0, 2>(ctx, a, grid); break;
        default: launch<DK, 1, 2>(ctx, a, grid); break;
    }
}

} // namespace amp_fa_wide

bool ggml_cuda_amp_fa_wide_takes(const int64_t DK, const int64_t DV) {
    static const int which = [] {
        const char * e = getenv("GGML_CUDA_AMP_FA_WIDE"); // 1 = K and V of 512 (default), 2 = K of 576 with V of 512, 0 (or LLAMA_DEFAULTS=legacy) = off
        return e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 1;
    }();
    return DV == 512 && ((DK == 512 && (which & 1)) || (DK == 576 && (which & 2)));
}

void ggml_cuda_amp_fa_wide_launch(ggml_backend_cuda_context & ctx, const amp_fa_args & a, const int64_t DK, const int sums, const dim3 grid) {
    DK == 512 ? amp_fa_wide::run<512>(ctx, a, sums, grid) : amp_fa_wide::run<576>(ctx, a, sums, grid);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_FA_WIDE] prompt attention for heads of 512 (K of %d, %d heads, %d of them on one of K, %d queries, %d cells, sums %d); GGML_CUDA_AMP_FA_WIDE=0 turns it off\n",
                (int) DK, (int) grid.y, a.gqa, a.n_q, a.n_kv, sums != 0);
    }
}
