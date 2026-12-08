#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace magic2 {
template<int B, int V> constexpr int tile_words = 4 * B / V;
template<int B, int V> constexpr int unit_bytes = 32 + 64 * tile_words<B, V>;

template<uint32_t C>
static __device__ __forceinline__ uint32_t level_byte(uint32_t state) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(state * C, 0x40404040u, 128u - 32768u);
#else
    const uint32_t v = state * C;
    return (128u - 32768u) + (((v & 0xffu) + ((v >> 8) & 0xffu) + ((v >> 16) & 0xffu) + ((v >> 24) & 0xffu)) << 6);
#endif
}

template<int B, int V, uint32_t C>
static __device__ __forceinline__ uint32_t fragment(const uint32_t * tile, int row, int half) {
    static_assert(V == 1 || V == 2 || (B == 7 && V == 4), "computed scalar or pair schedule");
    static_assert(4 * B % V == 0 && B * (4 / V - 1) + 16 <= 32, "four weights fit one window");
    constexpr int bits = 128 * B / V, words = tile_words<B, V>;
    int start = B * ((8 * row + 4 * half + 4) / V) - 32;
    if (start < 0) start += bits;
    const int word = start >> 5, next = word + 1 == words ? 0 : word + 1;
    const uint32_t f = __funnelshift_l(tile[next], tile[word], start & 31);
    uint32_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int shift = V == 4 ? (j < 2 ? 4 : 0) : B * ((3 - j) / V);
        const uint32_t state = (f >> shift) & 0xffffu;
        if constexpr (V == 2 || V == 4) {
            q[j] = (j & 1) ? level_byte<uint32_t(uint64_t(C) * C)>(state) : level_byte<C>(state);
        } else {
            q[j] = level_byte<C>(state);
        }
    }
    return __byte_perm(__byte_perm(q[0], q[1], 0x0051), __byte_perm(q[2], q[3], 0x0051), 0x5410);
}

static __device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Rotated, quantized activations; per-token scales are indexed by 128-column unit.
// [K126] PF: each warp loads its next weight unit into registers while it decodes the current one (the loads of unit
// u + 4 are issued right after unit u is in shared memory). Same bytes, same arithmetic and order: y is bit-identical.
// [KAIFUSE R2] MASK: blocks whose 16-row unit has group_mask[blockIdx.x] == 0 exit at once (whole block, before any
// barrier) and write nothing; the other blocks run unchanged, so their rows are bit-identical to the unmasked launch.
template<int B, int V, uint32_t C, int XSH = 0, bool ROW_SCALE = false, int SCALE_CHUNKS = 5, bool PF = false, bool MASK = false>
static __global__ void __launch_bounds__(128) mmv(const uint8_t * weights, const int8_t * x,
        const float * xs, float * y, int M, int K, int N, const uint8_t * __restrict__ group_mask = nullptr) {
    if constexpr (MASK) {
        if (group_mask[blockIdx.x] == 0) return;
    }
    static_assert(XSH == 0 || XSH == 1, "activation scale covers 128 or 256 columns");
    static_assert(!ROW_SCALE || (B == 5 && V == 2 && (SCALE_CHUNKS == 5 || SCALE_CHUNKS == 4)) ||
        (B == 7 && V == 4 && SCALE_CHUNKS == 4), "row-scale pair layout");
    constexpr int UW = unit_bytes<B, V> / 4, TW = tile_words<B, V>;
    __shared__ uint32_t tiles[4][UW];
    __shared__ float partial[4][8][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = lane >> 2, col = lane & 3, nu = K / 128;
    const int64_t nbase = int64_t(blockIdx.y) * 8, mbase = int64_t(blockIdx.x) * 16;
    float sum[4] = {0, 0, 0, 0};
    constexpr int LW = (UW + 31) / 32;
    uint32_t pre[LW];
    auto fetch = [&](int uu) {
#pragma unroll
        for (int k = 0; k < LW; ++k) {
            const int i = lane + 32 * k;
            if (i < UW) {
                if constexpr (ROW_SCALE) {
                    constexpr int BW = 8 + SCALE_CHUNKS*(UW - 8);
                    const uint32_t * block = reinterpret_cast<const uint32_t *>(weights) +
                        (int64_t(blockIdx.x)*(nu/SCALE_CHUNKS) + uu/SCALE_CHUNKS)*BW;
                    pre[k] = __ldg(i < 8 ? block + i : block + 8 + (uu%SCALE_CHUNKS)*(UW - 8) + i - 8);
                } else {
                    pre[k] = __ldg(reinterpret_cast<const uint32_t *>(weights) + (int64_t(blockIdx.x) * nu + uu) * UW + i);
                }
            }
        }
    };
    if constexpr (PF) {
        if (warp < nu) fetch(warp);
    }
    for (int u = warp; u < nu; u += 4) {
        if constexpr (PF) {
#pragma unroll
            for (int k = 0; k < LW; ++k) {
                if (lane + 32 * k < UW) tiles[warp][lane + 32 * k] = pre[k];
            }
        } else if constexpr (ROW_SCALE) {
            constexpr int BW = 8 + SCALE_CHUNKS*(UW - 8);
            const uint32_t * block = reinterpret_cast<const uint32_t *>(weights) +
                (int64_t(blockIdx.x)*(nu/SCALE_CHUNKS) + u/SCALE_CHUNKS)*BW;
            const uint32_t * payload = block + 8 + (u%SCALE_CHUNKS)*(UW - 8);
            for (int i = lane; i < UW; i += 32) {
                tiles[warp][i] = __ldg(i < 8 ? block + i : payload + i - 8);
            }
        } else {
            const uint32_t * source = reinterpret_cast<const uint32_t *>(weights) + (int64_t(blockIdx.x) * nu + u) * UW;
            for (int i = lane; i < UW; i += 32) tiles[warp][i] = __ldg(source + i);
        }
        __syncwarp();
        if constexpr (PF) {
            if (u + 4 < nu) fetch(u + 4);
        }
        int c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * a0 = tiles[warp] + 8 + (4 * j + (col >> 1)) * TW;
            const uint32_t * a1 = a0 + 2 * TW;
            const uint32_t a[4] = {fragment<B,V,C>(a0, row, col & 1), fragment<B,V,C>(a0, row + 8, col & 1),
                fragment<B,V,C>(a1, row, col & 1), fragment<B,V,C>(a1, row + 8, col & 1)};
            uint32_t b0 = 0, b1 = 0;
            if (nbase + row < N) {
                const int8_t * p = x + (nbase + row) * K + int64_t(u) * 128 + j * 32 + col * 4;
                b0 = __ldg(reinterpret_cast<const uint32_t *>(p));
                b1 = __ldg(reinterpret_cast<const uint32_t *>(p + 16));
            }
            mma(c, a, b0, b1);
        }
        const __half * scales = reinterpret_cast<const __half *>(tiles[warp]);
        const float d0 = __half2float(scales[row]), d1 = __half2float(scales[row + 8]);
        const float s0 = nbase + 2 * col < N ? xs[(nbase + 2 * col) * (nu >> XSH) + (u >> XSH)] : 0;
        const float s1 = nbase + 2 * col + 1 < N ? xs[(nbase + 2 * col + 1) * (nu >> XSH) + (u >> XSH)] : 0;
        sum[0] += c[0] * d0 * s0; sum[1] += c[1] * d0 * s1;
        sum[2] += c[2] * d1 * s0; sum[3] += c[3] * d1 * s1;
        __syncwarp();
    }
    partial[warp][2 * col][row] = sum[0]; partial[warp][2 * col + 1][row] = sum[1];
    partial[warp][2 * col][row + 8] = sum[2]; partial[warp][2 * col + 1][row + 8] = sum[3];
    __syncthreads();
    const int n = threadIdx.x / 16, r = threadIdx.x % 16;
    if (nbase + n < N) y[(nbase + n) * M + mbase + r] =
        (partial[0][n][r] + partial[1][n][r]) + (partial[2][n][r] + partial[3][n][r]);
}

// [WREAD08] Decode widths (N <= 8 rows per 8-token block) at small M. mmv gives each 16-row strip four warps, one per sum
// chain k (units u = k, k + 4, k + 8, ...), each decoding one unit at a time; where M is small (ffn_down and ssm_out,
// M = 5120: 320 strips = 15 warps per SM on a 3090) too few warps are in flight and the 27B decode reads weights at
// 250-340 GB/s. mmvx runs G groups of four warps per strip. A step covers 4 G consecutive units; group g decodes unit
// 4 (G s + g) + k and hands its exact int32 IMMA sums and fp16 row scales to the group-0 warp of chain k through shared
// memory (double-buffered, one barrier per step); that warp adds every term in unit order with the mmv expression
// (sum += c * d * s). Same terms, same order, same final (p0 + p1) + (p2 + p3): y is bit-identical to mmv.
// Needs nu % (4 G) == 0 (host-checked). grid (M / 16, ceil(N / 8)), 128 G threads.
template<int B, int V, uint32_t C, int XSH, bool ROW_SCALE, int SCALE_CHUNKS, int G>
static __global__ void __launch_bounds__(128 * G) mmvx(const uint8_t * weights, const int8_t * x,
        const float * xs, float * y, int M, int K, int N) {
    static_assert(XSH == 0 || XSH == 1, "activation scale covers 128 or 256 columns");
    static_assert(!ROW_SCALE || (B == 5 && V == 2 && (SCALE_CHUNKS == 5 || SCALE_CHUNKS == 4)) ||
        (B == 7 && V == 4 && SCALE_CHUNKS == 4), "row-scale pair layout");
    static_assert(G >= 2 && G <= 4, "two to four groups");
    constexpr int UW = unit_bytes<B, V> / 4, TW = tile_words<B, V>, LW = (UW + 31) / 32, STEP = 4 * G;
    __shared__ uint32_t tiles[4 * G][UW];
    __shared__ int4 xc[2][G - 1][4][32];
    __shared__ float2 xd[2][G - 1][4][32];
    __shared__ float partial[4][8][16];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, k = wid & 3, g = wid >> 2;
    const int row = lane >> 2, col = lane & 3, nu = K / 128;
    const int64_t nbase = int64_t(blockIdx.y) * 8;
    float sum[4] = {0, 0, 0, 0};
    uint32_t pre[LW];
    auto fetch = [&](int uu) {
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            const int i = lane + 32 * q;
            if (i < UW) {
                if constexpr (ROW_SCALE) {
                    constexpr int BW = 8 + SCALE_CHUNKS*(UW - 8);
                    const uint32_t * block = reinterpret_cast<const uint32_t *>(weights) +
                        (int64_t(blockIdx.x)*(nu/SCALE_CHUNKS) + uu/SCALE_CHUNKS)*BW;
                    pre[q] = __ldg(i < 8 ? block + i : block + 8 + (uu%SCALE_CHUNKS)*(UW - 8) + i - 8);
                } else {
                    pre[q] = __ldg(reinterpret_cast<const uint32_t *>(weights) + (int64_t(blockIdx.x) * nu + uu) * UW + i);
                }
            }
        }
    };
    auto add = [&](int uu, const int (&c)[4], float d0, float d1) {
        const float s0 = nbase + 2 * col < N ? xs[(nbase + 2 * col) * (nu >> XSH) + (uu >> XSH)] : 0;
        const float s1 = nbase + 2 * col + 1 < N ? xs[(nbase + 2 * col + 1) * (nu >> XSH) + (uu >> XSH)] : 0;
        sum[0] += c[0] * d0 * s0; sum[1] += c[1] * d0 * s1;
        sum[2] += c[2] * d1 * s0; sum[3] += c[3] * d1 * s1;
    };
    fetch(4 * g + k);
    for (int base = 0; base < nu; base += STEP) {
        const int u = base + 4 * g + k;
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            if (lane + 32 * q < UW) tiles[wid][lane + 32 * q] = pre[q];
        }
        __syncwarp();
        if (u + STEP < nu) fetch(u + STEP);
        int c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t * a0 = tiles[wid] + 8 + (4 * j + (col >> 1)) * TW;
            const uint32_t * a1 = a0 + 2 * TW;
            const uint32_t a[4] = {fragment<B,V,C>(a0, row, col & 1), fragment<B,V,C>(a0, row + 8, col & 1),
                fragment<B,V,C>(a1, row, col & 1), fragment<B,V,C>(a1, row + 8, col & 1)};
            uint32_t b0 = 0, b1 = 0;
            if (nbase + row < N) {
                const int8_t * p = x + (nbase + row) * K + int64_t(u) * 128 + j * 32 + col * 4;
                b0 = __ldg(reinterpret_cast<const uint32_t *>(p));
                b1 = __ldg(reinterpret_cast<const uint32_t *>(p + 16));
            }
            mma(c, a, b0, b1);
        }
        const __half * scales = reinterpret_cast<const __half *>(tiles[wid]);
        const float d0 = __half2float(scales[row]), d1 = __half2float(scales[row + 8]);
        const int buf = (base / STEP) & 1;
        if (g > 0) {
            xc[buf][g - 1][k][lane] = make_int4(c[0], c[1], c[2], c[3]);
            xd[buf][g - 1][k][lane] = make_float2(d0, d1);
        }
        __syncthreads();
        if (g == 0) {
            add(u, c, d0, d1);
#pragma unroll
            for (int gg = 1; gg < G; ++gg) {
                const int4 v = xc[buf][gg - 1][k][lane];
                const float2 dd = xd[buf][gg - 1][k][lane];
                const int cc[4] = {v.x, v.y, v.z, v.w};
                add(base + 4 * gg + k, cc, dd.x, dd.y);
            }
        }
        __syncwarp();
    }
    if (g == 0) {
        partial[k][2 * col][row] = sum[0]; partial[k][2 * col + 1][row] = sum[1];
        partial[k][2 * col][row + 8] = sum[2]; partial[k][2 * col + 1][row + 8] = sum[3];
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        const int n = threadIdx.x / 16, r = threadIdx.x % 16;
        const int64_t mbase = int64_t(blockIdx.x) * 16;
        if (nbase + n < N) y[(nbase + n) * M + mbase + r] =
            (partial[0][n][r] + partial[1][n][r]) + (partial[2][n][r] + partial[3][n][r]);
    }
}

// [WREAD08] mmvx launcher: G groups (2..4); false if the shape does not qualify (caller runs mmv).
template<int B, int V, uint32_t C, int XSH, bool ROW_SCALE, int SCALE_CHUNKS>
static bool mmvx_launch(int G, const uint8_t * w, const int8_t * x, const float * xs, float * y, int M, int K, int N,
                        cudaStream_t stream) {
    if ((K / 128) % (4 * G) != 0) return false;
    const dim3 grid(M / 16, (N + 7) / 8);
    switch (G) {
        case 2: mmvx<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS,2><<<grid, 256, 0, stream>>>(w, x, xs, y, M, K, N); return true;
        case 3: mmvx<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS,3><<<grid, 384, 0, stream>>>(w, x, xs, y, M, K, N); return true;
        case 4: mmvx<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS,4><<<grid, 512, 0, stream>>>(w, x, xs, y, M, K, N); return true;
        default: return false;
    }
}

// [PP27] Prompt widths. mmv decodes a 16-row weight unit once per 8 tokens, so a 1,024-token prompt batch decodes the
// whole matrix 128 times. mmq is the same unit loop with each block covering S strips of 16 rows and TN = 8 NB tokens:
// a warp decodes its unit once and runs it against NB 8-token blocks. Every (row, token) output takes exactly the mmv
// arithmetic: the same exact int32 IMMA sum per unit, the same float scaling, the same split of units over the four
// warps of a strip (u = warp, warp + 4, ...) and the same (p0 + p1) + (p2 + p3) partial sum, so y is bit-identical
// to the mmv result. grid (ceil(M/16 / S), ceil(N / TN)), 128 S threads.
// [K126] ROW_SCALE / SCALE_CHUNKS: the row-scale block layouts (AIF25_U2 5 chunks, AIF25_U2_512 and AIF175_U2 4 chunks),
// addressed exactly as mmv addresses them (ms in place of blockIdx.x), so the unit bytes, and thus y, are the same.
// [KAIMULTI] PF: the mmv register prefetch (each warp loads unit u + 4 into registers while it decodes unit u). Only the
// load timing changes, so y stays bit-identical. Used with NB 2-4 at verify widths 9..32, where the weight decode is
// done once per unit for all the tokens instead of once per 8 tokens.
template<int B, int V, uint32_t C, int XSH, int NB, int S, bool ROW_SCALE = false, int SCALE_CHUNKS = 5, bool PF = false>
static __global__ void __launch_bounds__(128 * S) mmq(const uint8_t * weights, const int8_t * x,
        const float * xs, float * y, int M, int K, int N) {
    static_assert(XSH == 0 || XSH == 1, "activation scale covers 128 or 256 columns");
    static_assert(S == 1 || S == 2, "one or two 16-row strips per block");
    static_assert(!ROW_SCALE || (B == 5 && V == 2 && (SCALE_CHUNKS == 5 || SCALE_CHUNKS == 4)) ||
        (B == 7 && V == 4 && SCALE_CHUNKS == 4), "row-scale pair layout");
    constexpr int UW = unit_bytes<B, V> / 4, TW = tile_words<B, V>, TN = 8 * NB;
    __shared__ uint32_t tiles[S][4][UW];
    __shared__ float partial[S][4][TN][16];
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, strip = threadIdx.x >> 7;
    const int row = lane >> 2, col = lane & 3, nu = K / 128;
    const int64_t ms = int64_t(blockIdx.x) * S + strip, nbase = int64_t(blockIdx.y) * TN;
    float sum[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        sum[nb][0] = sum[nb][1] = sum[nb][2] = sum[nb][3] = 0;
    }
    constexpr int LW = (UW + 31) / 32;
    uint32_t pre[LW];   // unused (and eliminated) without PF
    auto fetch = [&](int uu) {
#pragma unroll
        for (int k = 0; k < LW; ++k) {
            const int i = lane + 32 * k;
            if (i < UW) {
                if constexpr (ROW_SCALE) {
                    constexpr int BW = 8 + SCALE_CHUNKS*(UW - 8);
                    const uint32_t * block = reinterpret_cast<const uint32_t *>(weights) +
                        (ms*(nu/SCALE_CHUNKS) + uu/SCALE_CHUNKS)*BW;
                    pre[k] = __ldg(i < 8 ? block + i : block + 8 + (uu%SCALE_CHUNKS)*(UW - 8) + i - 8);
                } else {
                    pre[k] = __ldg(reinterpret_cast<const uint32_t *>(weights) + (ms * nu + uu) * UW + i);
                }
            }
        }
    };
    if (ms < M / 16) {
        if constexpr (PF) {
            if (warp < nu) fetch(warp);
        }
        for (int u = warp; u < nu; u += 4) {
            if constexpr (PF) {
#pragma unroll
                for (int k = 0; k < LW; ++k) {
                    if (lane + 32 * k < UW) tiles[strip][warp][lane + 32 * k] = pre[k];
                }
            } else if constexpr (ROW_SCALE) {
                constexpr int BW = 8 + SCALE_CHUNKS*(UW - 8);
                const uint32_t * block = reinterpret_cast<const uint32_t *>(weights) +
                    (ms*(nu/SCALE_CHUNKS) + u/SCALE_CHUNKS)*BW;
                const uint32_t * payload = block + 8 + (u%SCALE_CHUNKS)*(UW - 8);
                for (int i = lane; i < UW; i += 32) {
                    tiles[strip][warp][i] = __ldg(i < 8 ? block + i : payload + i - 8);
                }
            } else {
                const uint32_t * source = reinterpret_cast<const uint32_t *>(weights) + (ms * nu + u) * UW;
                for (int i = lane; i < UW; i += 32) tiles[strip][warp][i] = __ldg(source + i);
            }
            __syncwarp();
            if constexpr (PF) {
                if (u + 4 < nu) fetch(u + 4);
            }
            int c[NB][4];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                c[nb][0] = c[nb][1] = c[nb][2] = c[nb][3] = 0;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t * a0 = tiles[strip][warp] + 8 + (4 * j + (col >> 1)) * TW;
                const uint32_t * a1 = a0 + 2 * TW;
                const uint32_t a[4] = {fragment<B,V,C>(a0, row, col & 1), fragment<B,V,C>(a0, row + 8, col & 1),
                    fragment<B,V,C>(a1, row, col & 1), fragment<B,V,C>(a1, row + 8, col & 1)};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int64_t t = nbase + 8 * nb + row;
                    uint32_t b0 = 0, b1 = 0;
                    if (t < N) {
                        const int8_t * p = x + t * K + int64_t(u) * 128 + j * 32 + col * 4;
                        b0 = __ldg(reinterpret_cast<const uint32_t *>(p));
                        b1 = __ldg(reinterpret_cast<const uint32_t *>(p + 16));
                    }
                    mma(c[nb], a, b0, b1);
                }
            }
            const __half * scales = reinterpret_cast<const __half *>(tiles[strip][warp]);
            const float d0 = __half2float(scales[row]), d1 = __half2float(scales[row + 8]);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int64_t t = nbase + 8 * nb + 2 * col;
                const float s0 = t < N ? xs[t * (nu >> XSH) + (u >> XSH)] : 0;
                const float s1 = t + 1 < N ? xs[(t + 1) * (nu >> XSH) + (u >> XSH)] : 0;
                sum[nb][0] += c[nb][0] * d0 * s0; sum[nb][1] += c[nb][1] * d0 * s1;
                sum[nb][2] += c[nb][2] * d1 * s0; sum[nb][3] += c[nb][3] * d1 * s1;
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        partial[strip][warp][8 * nb + 2 * col][row] = sum[nb][0]; partial[strip][warp][8 * nb + 2 * col + 1][row] = sum[nb][1];
        partial[strip][warp][8 * nb + 2 * col][row + 8] = sum[nb][2]; partial[strip][warp][8 * nb + 2 * col + 1][row + 8] = sum[nb][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < S * TN * 16; i += 128 * S) {
        const int s = i / (TN * 16), n = (i / 16) % TN, r = i % 16;
        const int64_t m = (int64_t(blockIdx.x) * S + s) * 16 + r, t = nbase + n;
        if (m < M && t < N) y[t * M + m] =
            (partial[s][0][n][r] + partial[s][1][n][r]) + (partial[s][2][n][r] + partial[s][3][n][r]);
    }
}

// =================================================================================================
// Fast Ampere (SM >= 80) fractional MMQ: 2-stage cp.async.16 double-buffering + whole-row 8-weight
// levels8_frac decode (single LDG.64 activation load per 8-token block) + magic_i2f (zero I2FP).
// 0-ULP bit-identical to magic2::mmv / magic2::mmq (exact int32 dot over 128 K, same float order).
// =================================================================================================

static __device__ __forceinline__ float magic_i2f(int x) {
    return __fsub_rn(__int_as_float(x + 0x4B400000), 12582912.0f);
}

static __device__ __forceinline__ void cp_async_ca_16(void * smem_ptr, const void * gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

struct frac_win_t {
    int w0;
    int w1;
    int sh;
};

template <int B, int V>
static __device__ __forceinline__ frac_win_t frac_row_win(int r) {
    constexpr int BITS  = 128 * B / V;
    constexpr int WORDS = tile_words<B, V>;
    int s = (B * 8 / V) * (r + 1) - 32;
    if (s < 0) s += BITS;
    frac_win_t w;
    w.w0 = s >> 5;
    w.sh = s & 31;
    w.w1 = (w.w0 + 1 == WORDS) ? 0 : (w.w0 + 1);
    return w;
}

template <int B, int V, uint32_t C>
static __device__ __forceinline__ void levels8_frac(uint32_t f, uint32_t & lo, uint32_t & hi) {
    static_assert((B == 5 && V == 2) || (B == 7 && V == 4), "fractional pair layout");
    constexpr uint32_t C2 = static_cast<uint32_t>(static_cast<uint64_t>(C) * C);
    constexpr int sh0 = (B == 7 && V == 4) ? 11 : 15;
    constexpr int sh1 = (B == 7 && V == 4) ?  7 : 10;
    constexpr int sh2 = (B == 7 && V == 4) ?  4 :  5;
    const uint32_t s0 = (f >> sh0) & 0xFFFFu;
    const uint32_t s1 = (f >> sh1) & 0xFFFFu;
    const uint32_t s2 = (f >> sh2) & 0xFFFFu;
    const uint32_t s3 =  f         & 0xFFFFu;
    lo = __byte_perm(__byte_perm(level_byte<C>(s0), level_byte<C2>(s0), 0x0051),
                     __byte_perm(level_byte<C>(s1), level_byte<C2>(s1), 0x0051), 0x5410);
    hi = __byte_perm(__byte_perm(level_byte<C>(s2), level_byte<C2>(s2), 0x0051),
                     __byte_perm(level_byte<C>(s3), level_byte<C2>(s3), 0x0051), 0x5410);
}

template <int B, int V, bool ROW_SCALE, int SCALE_CHUNKS>
struct unit_cursor {
    static constexpr int UB        = unit_bytes<B, V>;
    static constexpr int PAYLOAD_B = UB - 32;
    static constexpr int BLOCK_B   = 32 + SCALE_CHUNKS * PAYLOAD_B;
    static_assert(UB % 16 == 0 && PAYLOAD_B % 16 == 0, "16-byte aligned fractional unit");

    const uint8_t * ptr;
    int rem;

    __device__ __forceinline__ void init(const uint8_t * weights, int64_t ms, int nu, int warp) {
        if constexpr (ROW_SCALE) {
            ptr = weights + (ms * (nu / SCALE_CHUNKS)) * int64_t(BLOCK_B);
            rem = warp;
        } else {
            ptr = weights + (ms * nu + warp) * int64_t(UB);
            rem = 0;
        }
    }

    __device__ __forceinline__ void advance() {
        if constexpr (ROW_SCALE) {
            if constexpr (SCALE_CHUNKS == 4) {
                ptr += BLOCK_B;
            } else {
                static_assert(SCALE_CHUNKS == 5, "unit_cursor supports SCALE_CHUNKS 4 or 5");
                if (rem == 0) {
                    rem = 4;
                } else {
                    rem -= 1;
                    ptr += BLOCK_B;
                }
            }
        } else {
            ptr += 4 * UB;
        }
    }

    __device__ __forceinline__ void load_async(uint32_t * __restrict__ dst_tile, int lane, int warp) const {
        constexpr int UW16   = UB / 16;
        constexpr int PASSES = (UW16 + 31) / 32;
        if constexpr (ROW_SCALE) {
            const int chunk = (SCALE_CHUNKS == 4) ? warp : rem;
            const uint8_t * payload = ptr + 32 + chunk * PAYLOAD_B;
            if (UW16 >= 32 || lane < UW16) {
                const uint8_t * src = (lane < 2) ? (ptr + lane * 16) : (payload + (lane - 2) * 16);
                cp_async_ca_16(dst_tile + lane * 4, src);
            }
#pragma unroll
            for (int p = 1; p < PASSES; ++p) {
                const int idx = lane + 32 * p;
                if (idx < UW16) {
                    cp_async_ca_16(dst_tile + idx * 4, payload + (idx - 2) * 16);
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int idx = lane + 32 * p;
                if (idx < UW16) {
                    cp_async_ca_16(dst_tile + idx * 4, ptr + idx * 16);
                }
            }
        }
    }
};

template <int NB, int S>
constexpr int mmq_fast_min_blocks = (S == 1) ? (NB <= 2 ? 6 : NB <= 4 ? 4 : NB <= 8 ? 2 : 1) : (NB <= 4 ? 2 : 1);

template <int B, int V, uint32_t C, int XSH, int NB, int S, bool ROW_SCALE = false, int SCALE_CHUNKS = 5>
static __global__ void __launch_bounds__(128 * S, mmq_fast_min_blocks<NB, S>) mmq_fast(
        const uint8_t * __restrict__ weights, const int8_t * __restrict__ x,
        const float * __restrict__ xs, float * __restrict__ y, int M, int K, int N) {
    static_assert(XSH == 0 || XSH == 1, "activation scale covers 128 or 256 columns");
    static_assert(S == 1 || S == 2, "one or two 16-row strips per block");
    static_assert(!ROW_SCALE || (B == 5 && V == 2 && (SCALE_CHUNKS == 5 || SCALE_CHUNKS == 4)) ||
        (B == 7 && V == 4 && SCALE_CHUNKS == 4), "row-scale pair layout");
    constexpr int UW = unit_bytes<B, V> / 4, TW = tile_words<B, V>, TN = 8 * NB;
    __shared__ __align__(16) union {
        uint32_t tiles[S][2][4][UW];
        float    partial[S][4][TN][16];
    } smem;

    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, strip = threadIdx.x >> 7;
    const int row = lane >> 2, col = lane & 3, nu = K / 128;
    const int64_t ms = int64_t(blockIdx.x) * S + strip, nbase = int64_t(blockIdx.y) * TN;
    const frac_win_t wa = frac_row_win<B, V>(row);
    const frac_win_t wb = frac_row_win<B, V>(row + 8);

    float sum[NB][4];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        sum[nb][0] = sum[nb][1] = sum[nb][2] = sum[nb][3] = 0.0f;
    }

    if (ms < M / 16) {
        unit_cursor<B, V, ROW_SCALE, SCALE_CHUNKS> cur;
        cur.init(weights, ms, nu, warp);
        const int64_t x_nb_stride = int64_t(K) * 8;
        const int64_t xs_stride   = int64_t(nu >> XSH);
        const int8_t * x_row_base = x + (nbase + row) * int64_t(K) + col * 8;
        const float * xs_col_base = xs + (nbase + 2 * col) * xs_stride;
        int stage = 0;
        if (warp < nu) {
            cur.load_async(smem.tiles[strip][0][warp], lane, warp);
        }
        cp_async_commit();
        for (int u = warp; u < nu; u += 4) {
            if (u + 4 < nu) {
                cur.advance();
                cur.load_async(smem.tiles[strip][1 - stage][warp], lane, warp);
            }
            cp_async_commit();
            cp_async_wait<1>();
            __syncwarp();

            const uint32_t * cur_tile = smem.tiles[strip][stage][warp];
            const uint32_t * tl_base  = cur_tile + 8 + col * TW;
            int c[NB][4];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                c[nb][0] = c[nb][1] = c[nb][2] = c[nb][3] = 0;
            }
            const int8_t * x_u = x_row_base + int64_t(u) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t * tj = tl_base + (4 * j) * TW;
                uint32_t a[4];
                levels8_frac<B, V, C>(__funnelshift_l(tj[wa.w1], tj[wa.w0], wa.sh), a[0], a[2]);
                levels8_frac<B, V, C>(__funnelshift_l(tj[wb.w1], tj[wb.w0], wb.sh), a[1], a[3]);
                const int8_t * p = x_u + j * 32;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int64_t t = nbase + 8 * nb + row;
                    uint2 bv = make_uint2(0u, 0u);
                    if (t < N) {
                        bv = __ldg(reinterpret_cast<const uint2 *>(p));
                    }
                    mma(c[nb], a, bv.x, bv.y);
                    p += x_nb_stride;
                }
            }
            const __half * scales = reinterpret_cast<const __half *>(cur_tile);
            const float d0 = __half2float(scales[row]), d1 = __half2float(scales[row + 8]);
            const float * xsp = xs_col_base + (u >> XSH);
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int64_t t = nbase + 8 * nb + 2 * col;
                const float s0 = t < N ? __ldg(xsp) : 0.0f;
                const float s1 = t + 1 < N ? __ldg(xsp + xs_stride) : 0.0f;
                sum[nb][0] += magic_i2f(c[nb][0]) * d0 * s0; sum[nb][1] += magic_i2f(c[nb][1]) * d0 * s1;
                sum[nb][2] += magic_i2f(c[nb][2]) * d1 * s0; sum[nb][3] += magic_i2f(c[nb][3]) * d1 * s1;
                xsp += 8 * xs_stride;
            }
            __syncwarp();
            stage ^= 1;
        }
        cp_async_wait<0>();
    }
    __syncthreads();
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        smem.partial[strip][warp][8 * nb + 2 * col][row]     = sum[nb][0];
        smem.partial[strip][warp][8 * nb + 2 * col + 1][row] = sum[nb][1];
        smem.partial[strip][warp][8 * nb + 2 * col][row + 8]     = sum[nb][2];
        smem.partial[strip][warp][8 * nb + 2 * col + 1][row + 8] = sum[nb][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < S * TN * 16; i += 128 * S) {
        const int s = i / (TN * 16), n = (i / 16) % TN, r = i % 16;
        const int64_t m = (int64_t(blockIdx.x) * S + s) * 16 + r, t = nbase + n;
        if (m < M && t < N) y[t * M + m] =
            (smem.partial[s][0][n][r] + smem.partial[s][1][n][r]) +
            (smem.partial[s][2][n][r] + smem.partial[s][3][n][r]);
    }
}
}
