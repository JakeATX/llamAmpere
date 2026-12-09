#pragma once
// [Q8P] Device kernels and row-local plane index bijections for bit-identical planar Q8_0.
// Included by q8p.cu and mmq-load-tiles.cuh (only the index helpers are needed by mmq-load-tiles.cuh).

#include "common.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "q8a16-kern.cuh"
#include "q8p-layout.cuh"
#include "unary.cuh"

#include <cstdint>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// In-place row pack through shared memory (+0 extra VRAM): 1 CTA per row, 256 threads.
// Requires row_bytes = 34 * nb <= max dynamic SMEM and nb % 8 == 0 (row_bytes % 16 == 0).
static __global__ void __launch_bounds__(256) k_q8p_pack_rows_smem(
        char * __restrict__ base, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    extern __shared__ uint4 s_row[];
    char * rptr = base + row * row_bytes;
    const int n16 = (int) (row_bytes >> 4);
    const uint4 * g_in = (const uint4 *) rptr;
    for (int i = (int) threadIdx.x; i < n16; i += 256) {
        s_row[i] = g_in[i];
    }
    __syncthreads();

    const block_q8_0 * s_blk = (const block_q8_0 *) s_row;
    int32_t * g_qs = (int32_t *) rptr;
    half    * g_d  = (half *) (rptr + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        g_qs[q8p_qs_word_idx(ib, kqs, ni)] = get_int_b2(s_blk[ib].qs, kqs);
    }
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        g_d[q8p_d_idx(ib, ni)] = s_blk[ib].d;
    }
}

// In-place row unpack through shared memory (+0 extra VRAM): exact inverse of k_q8p_pack_rows_smem.
static __global__ void __launch_bounds__(256) k_q8p_unpack_rows_smem(
        char * __restrict__ base, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    extern __shared__ uint4 s_row[];
    char * rptr = base + row * row_bytes;
    const int n16 = (int) (row_bytes >> 4);
    const uint4 * g_in = (const uint4 *) rptr;
    for (int i = (int) threadIdx.x; i < n16; i += 256) {
        s_row[i] = g_in[i];
    }
    __syncthreads();

    const int32_t * s_qs = (const int32_t *) s_row;
    const half    * s_d  = (const half *) ((const char *) s_row + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        uint16_t * dst16 = (uint16_t *) (rptr + (size_t) ib * sizeof(block_q8_0));
        dst16[0] = __half_as_ushort(s_d[q8p_d_idx(ib, ni)]);
#pragma unroll
        for (int kqs = 0; kqs < 8; ++kqs) {
            const uint32_t v = (uint32_t) s_qs[q8p_qs_word_idx(ib, kqs, ni)];
            dst16[1 + 2 * kqs] = (uint16_t) (v & 0xFFFFu);
            dst16[2 + 2 * kqs] = (uint16_t) (v >> 16);
        }
    }
}

// Out-of-place fallback pack/unpack for giant rows exceeding 48 KB SMEM (scratch allocated and freed immediately).
static __global__ void __launch_bounds__(256) k_q8p_pack_rows_oop(
        const char * __restrict__ src, char * __restrict__ dst, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    const block_q8_0 * s_blk = (const block_q8_0 *) (src + row * row_bytes);
    char * d_row = dst + row * row_bytes;
    int32_t * g_qs = (int32_t *) d_row;
    half    * g_d  = (half *) (d_row + (size_t) nb * QK8_0);
    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        g_qs[q8p_qs_word_idx(ib, kqs, ni)] = get_int_b2(s_blk[ib].qs, kqs);
    }
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        g_d[q8p_d_idx(ib, ni)] = s_blk[ib].d;
    }
}

static __global__ void __launch_bounds__(256) k_q8p_unpack_rows_oop(
        const char * __restrict__ src, char * __restrict__ dst, const int64_t nrows, const int nb, const int64_t row_bytes) {
    const int64_t row = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row >= nrows) {
        return;
    }
    const char * s_row = src + row * row_bytes;
    const int32_t * s_qs = (const int32_t *) s_row;
    const half    * s_d  = (const half *) (s_row + (size_t) nb * QK8_0);
    char * d_row = dst + row * row_bytes;
    const int ni = nb >> 3;
    for (int ib = (int) threadIdx.x; ib < nb; ib += 256) {
        uint16_t * dst16 = (uint16_t *) (d_row + (size_t) ib * sizeof(block_q8_0));
        dst16[0] = __half_as_ushort(s_d[q8p_d_idx(ib, ni)]);
#pragma unroll
        for (int kqs = 0; kqs < 8; ++kqs) {
            const uint32_t v = (uint32_t) s_qs[q8p_qs_word_idx(ib, kqs, ni)];
            dst16[1 + 2 * kqs] = (uint16_t) (v & 0xFFFFu);
            dst16[2 + 2 * kqs] = (uint16_t) (v >> 16);
        }
    }
}

static __device__ __forceinline__ float q8p_lo_half_to_float(const uint32_t u) {
    return __half2float(__ushort_as_half((uint16_t) (u & 0xFFFFu)));
}

static __device__ __forceinline__ float q8p_hi_half_to_float(const uint32_t u) {
    return __half2float(__ushort_as_half((uint16_t) (u >> 16)));
}

static __device__ __forceinline__ float q8p_shfl_scale(
        const uint32_t d_pack, const int s, const int b0_half, const int b0_hi) {
    const uint32_t du = __shfl_sync(0xffffffffu, d_pack, (s << 2) | b0_half);
    return b0_hi ? q8p_hi_half_to_float(du) : q8p_lo_half_to_float(du);
}

// Single 8-block iteration across RW rows and NT <= 4 contiguous columns [T0 .. T0 + NT - 1].
// Preserves the exact k_q8a16 per-(row, col) FMA chain order (f[0]*x0.x -> 7x fmaf -> fmaf(d, p, acc)) to 0 ULP,
// while sharing activation loads across RW rows and interleaving independent column chains across NT.
template <int RW, int T, int T0, int NT>
static __device__ __forceinline__ void q8p_step_rows_chunk(
        const uint2 (&w)[RW], const float (&d)[RW],
        const float * __restrict__ x_cur, const int64_t sx,
        float (&acc)[RW][T]) {
    if constexpr (NT <= 2) {
        // NT = 1 or 2: issue both x0 and x1 halves together (8..16 regs total) to halve L1 latency.
        float4 x0[NT], x1[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float4 * xp = (const float4 *) (x_cur + (int64_t) (T0 + j) * sx);
            x0[j] = __ldg(xp + 0);
            x1[j] = __ldg(xp + 1);
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float f[4];
            q8a16_cvt4((int) w[r].x, f);
            float p[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = f[0] * x0[j].x; }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[1], x0[j].y, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[2], x0[j].z, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[3], x0[j].w, p[j]); }
            q8a16_cvt4((int) w[r].y, f);
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[0], x1[j].x, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[1], x1[j].y, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[2], x1[j].z, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[j] = fmaf(f[3], x1[j].w, p[j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { acc[r][T0 + j] = fmaf(d[r], p[j], acc[r][T0 + j]); }
        }
    } else {
        // NT = 3 or 4: split x0 and x1 halves so peak activation regs stay <= 16 (zero spills, high occupancy).
        float4 xv[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            xv[j] = __ldg((const float4 *) (x_cur + (int64_t) (T0 + j) * sx));
        }
        float p[RW][NT];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float f[4];
            q8a16_cvt4((int) w[r].x, f);
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = f[0] * xv[j].x; }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[1], xv[j].y, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[2], xv[j].z, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[3], xv[j].w, p[r][j]); }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            xv[j] = __ldg((const float4 *) (x_cur + (int64_t) (T0 + j) * sx + 4));
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float f[4];
            q8a16_cvt4((int) w[r].y, f);
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[0], xv[j].x, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[1], xv[j].y, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[2], xv[j].z, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { p[r][j] = fmaf(f[3], xv[j].w, p[r][j]); }
#pragma unroll
            for (int j = 0; j < NT; ++j) { acc[r][T0 + j] = fmaf(d[r], p[r][j], acc[r][T0 + j]); }
        }
    }
}

template <int RW, int T>
static __device__ __forceinline__ void q8p_step_rows(
        const uint2 (&w)[RW], const float (&d)[RW],
        const float * __restrict__ x_cur, const int64_t sx,
        float (&acc)[RW][T]) {
    if constexpr (T <= 4) {
        q8p_step_rows_chunk<RW, T, 0, T>(w, d, x_cur, sx, acc);
    } else {
        q8p_step_rows_chunk<RW, T, 0, 4>(w, d, x_cur, sx, acc);
        q8p_step_rows_chunk<RW, T, 4, T - 4>(w, d, x_cur, sx, acc);
    }
}

// Planar Q8_0 decode GEMV: RW rows/warp, NW warps/CTA, HOIST in {1, 2, 8} rolling prefetch depth, MIN_BLKS occupancy bound.
// Reads natural row-local planes with __ldcg (bypasses L1 so activations stay L1-resident; caches cleanly in L2).
// Bit-identical (0 ULP) to k_q8a16 across single MUL_MAT, grouped launches (a.n > 1), and MUL_MAT_ID (a.ids != nullptr).
template <int T, int RW, int NW, int HOIST, int MIN_BLKS>
__launch_bounds__(32 * NW, MIN_BLKS)
static __global__ void k_q8p_mmv(const q8a16_args a, const int nb) {
    static_assert(T >= 1 && T <= Q8A16_MAX_COLS && RW >= 1 && RW * T <= 32, "columns");
    static_assert(HOIST == 1 || HOIST == 2 || HOIST == 8, "hoist");
    static_assert(HOIST != 8 || RW == 1, "hoist 8 requires RW=1");

    const uint32_t b = blockIdx.x;
    int      k      = 0;
    uint32_t b0_blk = 0;
    while (k < a.n - 1 && b >= a.blk_end[k]) {
        b0_blk = a.blk_end[k];
        ++k;
    }
    const int warp  = (NW == 1) ? 0 : (int) (threadIdx.x >> 5);
    const int lane  = (int) (threadIdx.x & 31);
    const int nrows = a.nrows[k];
    const int row0  = ((int) (b - b0_blk) * NW + warp) * RW;
    if (row0 >= nrows) {
        return;
    }

    if (a.ids && a.ids[k] < 0) { // [EP2C] skipped route (id < 0): no weight reads, exact zeros in this warp's rows
        if (lane < RW*T && row0 + lane / T < nrows) {
            a.dst[k][row0 + lane / T + (int64_t) (lane % T) * a.sd[k]] = 0.0f;
        }
        return;
    }
    const char * vxk = a.ids ? a.vx[0] + (int64_t) a.ids[k] * a.sexp : a.vx[k];
    const char * rptr[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (row0 + r < nrows) ? (row0 + r) : (nrows - 1);
        rptr[r] = vxk + (int64_t) row * a.srow[k];
    }

    const int b0      = lane >> 2;
    const int iq      = lane & 3;
    const int b0_half = b0 >> 1;
    const int b0_hi   = b0 & 1;

    const float * x_cur = a.x[k] + (int64_t) b0 * QK8_0 + iq * 8;
    const int64_t sx    = a.sx[k];
    const size_t  d_off = (size_t) nb * QK8_0;
    const int     ni    = nb >> 3;
    const int     ng    = ni >> 3;
    const int     rem   = ni & 7;

    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    if constexpr (HOIST == 8) {
        // Small-M regime (RW=1, NW=1): rolling 8-iteration ring buffer keeps 2 KB/warp (>= 6 KB/SM on 260x8192)
        // continuously in flight while holding only 16 weight regs + 2 scale regs.
        const uint2    * q8  = (const uint2 *) rptr[0];
        const uint32_t * d32 = (const uint32_t *) (rptr[0] + d_off);
        if (ng > 0) {
            uint2 w[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                w[s] = __ldcg(q8 + s * 32 + lane);
            }
            uint32_t d_cur = __ldcg(d32 + lane);
#pragma unroll 1
            for (int g = 0; g < ng; ++g) {
                const bool has_next = (g + 1 < ng);
                const uint32_t d_next = has_next ? __ldcg(d32 + (g + 1) * 32 + lane) : 0u;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    uint2 wv[RW];
                    wv[0] = w[s];
                    if (has_next) {
                        w[s] = __ldcg(q8 + (((g + 1) << 3) + s) * 32 + lane);
                    }
                    float dv[RW];
                    dv[0] = q8p_shfl_scale(d_cur, s, b0_half, b0_hi);
                    q8p_step_rows<RW, T>(wv, dv, x_cur, sx, acc);
                    x_cur += 256;
                }
                d_cur = d_next;
            }
        }
        if (rem > 0) {
            const uint32_t d_tail = (lane < (rem << 2)) ? __ldcg(d32 + ng * 32 + lane) : 0u;
            const uint2 * q8_t = q8 + (ng << 3) * 32 + lane;
            uint2 w_cur = __ldcg(q8_t);
#pragma unroll 1
            for (int s = 0; s < rem; ++s) {
                const uint2 w_nxt = (s + 1 < rem) ? __ldcg(q8_t + (s + 1) * 32) : w_cur;
                uint2 wv[RW];
                wv[0] = w_cur;
                float dv[RW];
                dv[0] = q8p_shfl_scale(d_tail, s, b0_half, b0_hi);
                q8p_step_rows<RW, T>(wv, dv, x_cur, sx, acc);
                x_cur += 256;
                w_cur = w_nxt;
            }
        }
    } else if constexpr (HOIST == 2) {
        // Double-buffered 2-iteration software pipeline across RW rows (zero unroll blowup, 12.2-24 KB/SM in flight).
        uint2 w_cur[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            w_cur[r] = __ldcg((const uint2 *) rptr[r] + lane);
        }
#pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            uint32_t d_cur[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                d_cur[r] = __ldcg((const uint32_t *) (rptr[r] + d_off) + g * 32 + lane);
            }
            const int i_base = g << 3;
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int i_next = i_base + s + 1;
                uint2 w_nxt[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_nxt[r] = (i_next < ni) ? __ldcg((const uint2 *) rptr[r] + i_next * 32 + lane) : w_cur[r];
                }
                float dv[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    dv[r] = q8p_shfl_scale(d_cur[r], s, b0_half, b0_hi);
                }
                q8p_step_rows<RW, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_cur[r] = w_nxt[r];
                }
            }
        }
        if (rem > 0) {
            uint32_t d_cur[RW];
            const int d_lim = rem << 2;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                d_cur[r] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[r] + d_off) + ng * 32 + lane) : 0u;
            }
            const int i_base = ng << 3;
#pragma unroll 1
            for (int s = 0; s < rem; ++s) {
                const int i_next = i_base + s + 1;
                uint2 w_nxt[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_nxt[r] = (i_next < ni) ? __ldcg((const uint2 *) rptr[r] + i_next * 32 + lane) : w_cur[r];
                }
                float dv[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    dv[r] = q8p_shfl_scale(d_cur[r], s, b0_half, b0_hi);
                }
                q8p_step_rows<RW, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_cur[r] = w_nxt[r];
                }
            }
        }
    } else {
        // High-occupancy single-buffered pipeline for large-M, T >= 3 (20-24 warps/SM -> 15-18 KB/SM in flight).
#pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            uint32_t d_cur[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                d_cur[r] = __ldcg((const uint32_t *) (rptr[r] + d_off) + g * 32 + lane);
            }
            const int i_base = g << 3;
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                uint2 w_cur[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_cur[r] = __ldcg((const uint2 *) rptr[r] + (i_base + s) * 32 + lane);
                }
                float dv[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    dv[r] = q8p_shfl_scale(d_cur[r], s, b0_half, b0_hi);
                }
                q8p_step_rows<RW, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
            }
        }
        if (rem > 0) {
            uint32_t d_cur[RW];
            const int d_lim = rem << 2;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                d_cur[r] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[r] + d_off) + ng * 32 + lane) : 0u;
            }
            const int i_base = ng << 3;
#pragma unroll 1
            for (int s = 0; s < rem; ++s) {
                uint2 w_cur[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    w_cur[r] = __ldcg((const uint2 *) rptr[r] + (i_base + s) * 32 + lane);
                }
                float dv[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    dv[r] = q8p_shfl_scale(d_cur[r], s, b0_half, b0_hi);
                }
                q8p_step_rows<RW, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
            }
        }
    }

    // Same butterfly reduction and lane->(row, col) output assignment as k_q8a16.
    float out = 0.0f;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_reduce_sum<32>(acc[r][t]);
            out = (lane == r * T + t) ? s : out;
        }
    }
    if (lane < RW * T) {
        const int r = lane / T;
        const int t = lane % T;
        if (row0 + r < nrows) {
            a.dst[k][row0 + r + (int64_t) t * a.sd[k]] = out;
        }
    }
}

// Planar Q8_0 dot product helper for fused T=1 MMVQ (0 ULP identical to vec_dot_q8_0_q8_1).
template <bool PLANAR>
static __device__ __forceinline__ float q8p_dot_q8_1_row(
        const char * __restrict__ row_ptr, const block_q8_1 * __restrict__ bq8_1,
        const int kbx, const int kqs, const int nb, const int ni) {
    if constexpr (PLANAR) {
        const int idx0 = q8p_qs_word_idx(kbx, kqs, ni);
        const uint2 v2 = __ldcg((const uint2 *) ((const int *) row_ptr + idx0));
        int v[2];
        v[0] = (int) v2.x;
        v[1] = (int) v2.y;
        int u[2];
        u[0] = get_int_b4(bq8_1->qs, kqs + 0);
        u[1] = get_int_b4(bq8_1->qs, kqs + 1);
        const half d8_0 = __ushort_as_half(__ldcg((const uint16_t *) (row_ptr + (size_t) nb * QK8_0) + q8p_d_idx(kbx, ni)));
        return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, d8_0, __low2half(bq8_1->ds));
    } else {
        return vec_dot_q8_0_q8_1(row_ptr, bq8_1, kbx, kqs);
    }
}

// Fused T=1 MMVQ for planar Q8_0 (GLU gate+up and/or bias ADD).
// Matches mul_mat_vec_q<GGML_TYPE_Q8_0, 1> (nwarps=4, 1 row/CTA, kbx=tid/4 stride 32, tmp_shared[3][32], warp_reduce_sum<32>)
// to 0 ULP. Supports both-planar and mixed planar/GGUF up+gate pairs.
template <bool UP_PLANAR, bool HAS_GATE, bool GATE_PLANAR>
__launch_bounds__(128)
static __global__ void k_q8p_mmvq_fused_t1(
        const char * __restrict__ vx, const char * __restrict__ vgate,
        const block_q8_1 * __restrict__ vy, float * __restrict__ dst,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const ggml_glu_op glu_op, const float glu_limit,
        const int nb, const int64_t srow_x, const int64_t srow_gate, const int nrows) {
    const int row = (int) blockIdx.x;
    if (row >= nrows) {
        return;
    }
    constexpr int nwarps = 4;
    const int tid = 32 * (int) threadIdx.y + (int) threadIdx.x;
    const int kqs = 2 * (tid & 3);
    const int ni  = nb >> 3;

    const char * x_row = vx + (int64_t) row * srow_x;
    const char * g_row = HAS_GATE ? (vgate + (int64_t) row * srow_gate) : nullptr;

    float x_b = 0.0f;
    float g_b = 0.0f;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        if (x_bias != nullptr) {
            x_b = x_bias[row];
        }
        if constexpr (HAS_GATE) {
            if (gate_bias != nullptr) {
                g_b = gate_bias[row];
            }
        }
    }

    float tmp = 0.0f;
    float tmp_gate = 0.0f;
    for (int kbx = tid >> 2; kbx < nb; kbx += 32) {
        const block_q8_1 * by = vy + kbx;
        tmp += q8p_dot_q8_1_row<UP_PLANAR>(x_row, by, kbx, kqs, nb, ni);
        if constexpr (HAS_GATE) {
            tmp_gate += q8p_dot_q8_1_row<GATE_PLANAR>(g_row, by, kbx, kqs, nb, ni);
        }
    }

    __shared__ float tmp_shared[nwarps - 1][32];
    __shared__ float tmp_shared_gate[HAS_GATE ? (nwarps - 1) : 1][32];

    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
        if constexpr (HAS_GATE) {
            tmp_shared_gate[threadIdx.y - 1][threadIdx.x] = tmp_gate;
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int l = 0; l < nwarps - 1; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
        if constexpr (HAS_GATE) {
            tmp_gate += tmp_shared_gate[l][threadIdx.x];
        }
    }
    tmp = warp_reduce_sum<32>(tmp);
    if constexpr (HAS_GATE) {
        tmp_gate = warp_reduce_sum<32>(tmp_gate);
    }

    if (threadIdx.x == 0) {
        float result = tmp + x_b;
        if constexpr (HAS_GATE) {
            const float gate_value = tmp_gate + g_b;
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                    break;
                default:
                    result = result * gate_value;
                    break;
            }
        }
        dst[row] = result;
    }
}

// Planar Q8_0 dequantization to F16, BF16, or F32 for cuBLAS fallback (0 ULP vs convert.cu).
template <typename dst_t>
__launch_bounds__(256)
static __global__ void k_q8p_dequant(
        const char * __restrict__ src, dst_t * __restrict__ dst,
        const int nb, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t nb01, const int64_t nb02, const int64_t nb03) {
    const int64_t total_rows = ne01 * ne02 * ne03;
    const int64_t row_linear = (int64_t) blockIdx.x + (int64_t) blockIdx.y * gridDim.x;
    if (row_linear >= total_rows) {
        return;
    }
    const int64_t i1  = row_linear % ne01;
    const int64_t rem = row_linear / ne01;
    const int64_t i2  = rem % ne02;
    const int64_t i3  = rem / ne02;

    const char * rptr = src + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const int32_t * rqs = (const int32_t *) rptr;
    const half    * rd  = (const half *) (rptr + (size_t) nb * QK8_0);
    dst_t * out_row = dst + row_linear * ((int64_t) nb * QK8_0);

    const int ni = nb >> 3;
    const int n_words = nb << 3;
    for (int idx = (int) threadIdx.x; idx < n_words; idx += 256) {
        const int ib  = idx >> 3;
        const int kqs = idx & 7;
        const uint32_t q = (uint32_t) rqs[q8p_qs_word_idx(ib, kqs, ni)];
        const half dh = rd[q8p_d_idx(ib, ni)];
        const int8_t c0 = (int8_t) (q & 0xFFu);
        const int8_t c1 = (int8_t) ((q >> 8) & 0xFFu);
        const int8_t c2 = (int8_t) ((q >> 16) & 0xFFu);
        const int8_t c3 = (int8_t) (q >> 24);
        if constexpr (std::is_same_v<dst_t, half>) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
            half2 * out2 = (half2 *) (out_row + (size_t) idx * 4);
            const half2 d2 = __half2half2(dh);
            out2[0] = __hmul2(__floats2half2_rn((float) c0, (float) c1), d2);
            out2[1] = __hmul2(__floats2half2_rn((float) c2, (float) c3), d2);
#else
            const float df = __half2float(dh);
            out_row[(size_t) idx * 4 + 0] = __float2half((float) c0 * df);
            out_row[(size_t) idx * 4 + 1] = __float2half((float) c1 * df);
            out_row[(size_t) idx * 4 + 2] = __float2half((float) c2 * df);
            out_row[(size_t) idx * 4 + 3] = __float2half((float) c3 * df);
#endif
        } else {
            const float df = __half2float(dh);
            out_row[(size_t) idx * 4 + 0] = ggml_cuda_cast<dst_t>((float) c0 * df);
            out_row[(size_t) idx * 4 + 1] = ggml_cuda_cast<dst_t>((float) c1 * df);
            out_row[(size_t) idx * 4 + 2] = ggml_cuda_cast<dst_t>((float) c2 * df);
            out_row[(size_t) idx * 4 + 3] = ggml_cuda_cast<dst_t>((float) c3 * df);
        }
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
