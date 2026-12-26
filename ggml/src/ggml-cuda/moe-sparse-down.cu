#include "moe-sparse-down.cuh"

// CUDA only: the HIP and MUSA builds run the dense MUL_MAT_ID (moe-sparse-down-bank.cu never calls in here)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {

constexpr int MSD_WARPS   = 8;
constexpr int MSD_THREADS = MSD_WARPS * 32;
constexpr int MSD_MAX_G   = GGML_CUDA_MSD_MAX_K / 32;
constexpr int MSD_CHUNK   = 4; // tokens per route chunk, and routes sharing one weight pass

template <int FMT> struct msd_fmt;
template <> struct msd_fmt<GGML_CUDA_MSD_MXFP4> { static constexpr int BLK = 17; static constexpr int SB = 1; };
template <> struct msd_fmt<GGML_CUDA_MSD_Q4_0>  { static constexpr int BLK = 18; static constexpr int SB = 2; };

// ggml_e8m0_to_fp32_half: the scale of the doubled E2M1 weights
__device__ __forceinline__ float msd_e8m0_half(uint32_t e) {
    return __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1u) << 23));
}

template <typename T> __device__ __forceinline__ float msd_to_f32(T v);
template <> __device__ __forceinline__ float msd_to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float msd_to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T msd_from_f32(float v);
template <> __device__ __forceinline__ float msd_from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 msd_from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// bit i set when element i of the 32-element span is not +-0 (NaN counts as non-zero)
template <typename TI>
__device__ __forceinline__ uint32_t msd_nonzero_bits(const TI * p, bool vec);

template <>
__device__ __forceinline__ uint32_t msd_nonzero_bits<float>(const float * p, bool vec) {
    uint32_t nz = 0;
    if (vec) {
        const uint4 * q = reinterpret_cast<const uint4 *>(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 v = __ldg(q + i);
            nz |= (uint32_t) ((v.x << 1) != 0) << (4 * i + 0);
            nz |= (uint32_t) ((v.y << 1) != 0) << (4 * i + 1);
            nz |= (uint32_t) ((v.z << 1) != 0) << (4 * i + 2);
            nz |= (uint32_t) ((v.w << 1) != 0) << (4 * i + 3);
        }
    } else {
        const uint32_t * q = reinterpret_cast<const uint32_t *>(p);
#pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            nz |= (uint32_t) ((__ldg(q + i) << 1) != 0) << i;
        }
    }
    return nz;
}

template <>
__device__ __forceinline__ uint32_t msd_nonzero_bits<__nv_bfloat16>(const __nv_bfloat16 * p, bool vec) {
    uint32_t nz = 0;
    if (vec) {
        const uint4 * q = reinterpret_cast<const uint4 *>(p);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = __ldg(q + i);
            const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                nz |= (uint32_t) ((w[j] & 0x7fffu) != 0) << (8 * i + 2 * j);
                nz |= (uint32_t) ((w[j] & 0x7fff0000u) != 0) << (8 * i + 2 * j + 1);
            }
        }
    } else {
        const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
#pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            nz |= (uint32_t) ((__ldg(q + i) & 0x7fffu) != 0) << i;
        }
    }
    return nz;
}

template <int RPL>
__device__ __forceinline__ uint32_t msd_ld_rows(const uint8_t * p) {
    if constexpr (RPL == 4) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    } else if constexpr (RPL == 2) {
        return __ldg(reinterpret_cast<const uint16_t *>(p));
    } else {
        return __ldg(p);
    }
}

// RPL bytes of plane p of block g for rows r..r+RPL-1 (byte j = row r + j); offsets within a slot are 32-bit
template <int FMT, int RPL>
__device__ __forceinline__ uint32_t msd_ld_plane(const uint8_t * slot, uint32_t M, uint32_t rb, int g, int p, uint32_t r, bool cm) {
    constexpr int BLK = msd_fmt<FMT>::BLK;
    constexpr int SB  = msd_fmt<FMT>::SB;
    if (cm) {
        return msd_ld_rows<RPL>(slot + ((uint32_t) (g * BLK + SB + p) * M + r));
    }
    // row-major slot: the same bytes, gathered per row
    const uint8_t * q = slot + (r * rb + (uint32_t) (g * BLK + SB + p));
    uint32_t v = 0;
#pragma unroll
    for (int j = 0; j < RPL; ++j) {
        v |= (uint32_t) __ldg(q + j * rb) << (8 * j);
    }
    return v;
}

// raw scale bits of block g for rows r..r+RPL-1, packed little-endian (E8M0 bytes or FP16 halves)
template <int FMT, int RPL>
struct msd_scales {
    static constexpr int NW = (RPL * msd_fmt<FMT>::SB + 3) / 4;
    uint32_t w[NW];

    __device__ __forceinline__ float get(int j) const {
        if constexpr (msd_fmt<FMT>::SB == 1) {
            return msd_e8m0_half((w[0] >> (8 * j)) & 0xffu);
        } else {
            return __half2float(__ushort_as_half((unsigned short) ((w[j >> 1] >> (16 * (j & 1))) & 0xffffu)));
        }
    }
};

template <int FMT, int RPL>
__device__ __forceinline__ void msd_ld_scales(const uint8_t * slot, uint32_t M, uint32_t rb, int g, uint32_t r, bool cm, msd_scales<FMT, RPL> & sc) {
    constexpr int BLK = msd_fmt<FMT>::BLK;
    constexpr int SB  = msd_fmt<FMT>::SB;
    if (cm) {
        const uint8_t * sp = slot + ((uint32_t) (g * BLK) * M + SB * r);
        if constexpr (SB == 1) {
            sc.w[0] = msd_ld_rows<RPL>(sp);
        } else if constexpr (RPL == 4) {
            const uint2 d = __ldg(reinterpret_cast<const uint2 *>(sp));
            sc.w[0] = d.x;
            sc.w[1] = d.y;
        } else if constexpr (RPL == 2) {
            sc.w[0] = __ldg(reinterpret_cast<const uint32_t *>(sp));
        } else {
            sc.w[0] = __ldg(reinterpret_cast<const uint16_t *>(sp));
        }
        return;
    }
    const uint8_t * q = slot + (r * rb + (uint32_t) (g * BLK));
#pragma unroll
    for (int i = 0; i < msd_scales<FMT, RPL>::NW; ++i) { sc.w[i] = 0; }
#pragma unroll
    for (int j = 0; j < RPL; ++j) {
        if constexpr (SB == 1) {
            sc.w[0] |= (uint32_t) __ldg(q + j * rb) << (8 * j);
        } else {
            sc.w[j >> 1] |= (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(q + j * rb)) << (16 * (j & 1));
        }
    }
}

// both nibbles of plane p: s = fma(w_lo, h[32g+p], s), then fma(w_hi, h[32g+p+16], s)
template <int RPL, int NT>
__device__ __forceinline__ void msd_plane_fma(uint32_t w, int p, const float (&hv)[NT], const float * lut, float (&s)[NT][RPL]) {
    float hl[NT], hh[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        hl[t] = __shfl_sync(0xffffffffu, hv[t], p);
        hh[t] = __shfl_sync(0xffffffffu, hv[t], p + 16);
    }
#pragma unroll
    for (int j = 0; j < RPL; ++j) {
        const uint32_t b = (w >> (8 * j)) & 0xffu;
        const float wl = lut[b & 15u];
        const float wh = lut[b >> 4];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            s[t][j] = __fmaf_ieee_rn(wl, hl[t], s[t][j]);
            s[t][j] = __fmaf_ieee_rn(wh, hh[t], s[t][j]);
        }
    }
}

// One warp: RPL rows per lane over the active blocks of its slice of the K range. Inside a block the
// set bits of the pair mask are popped two at a time, lowest first, and both plane loads are issued
// before either is decoded, so the FMA order is the ascending pair order of the dense sequence.
// Member t reads its activation at hb + ho[t]; partial sums go to s_part[(warp * PS + t) * RT + row].
template <int FMT, int RPL, int NT, int PS, typename TI>
__device__ __forceinline__ void msd_warp_slice(
        const ggml_cuda_msd_args & a, const uint8_t * slot, bool cm, const TI * hb, const int (&ho)[NT],
        const uint16_t * s_mask, const float * s_lut, float * s_part, int r_tile) {
    constexpr int RT = 32 * RPL;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int G    = (int) (a.K / 32);
    const int gps  = (G + MSD_WARPS - 1) / MSD_WARPS;
    const int g_lo = min(G, warp * gps);
    const int g_hi = min(G, g_lo + gps);
    const uint32_t M  = (uint32_t) a.M;
    const uint32_t rb = (uint32_t) G * msd_fmt<FMT>::BLK;
    const uint32_t r  = (uint32_t) (r_tile + lane * RPL);
    const bool row_ok = r < M; // M % RPL == 0, so a lane's rows are all in range or all out

    float acc[NT][RPL];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int j = 0; j < RPL; ++j) { acc[t][j] = 0.0f; }
    }

    for (int g = g_lo; g < g_hi; ++g) {
        uint32_t m = s_mask[g]; // warp-uniform
        if (m == 0) {
            continue;
        }
        float hv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            hv[t] = msd_to_f32<TI>(hb[ho[t] + 32 * g + lane]);
        }
        msd_scales<FMT, RPL> sc;
        if (row_ok) {
            msd_ld_scales<FMT, RPL>(slot, M, rb, g, r, cm, sc);
        } else {
#pragma unroll
            for (int i = 0; i < msd_scales<FMT, RPL>::NW; ++i) { sc.w[i] = 0; }
        }
        float s[NT][RPL];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int j = 0; j < RPL; ++j) { s[t][j] = 0.0f; }
        }
        do {
            const int  p0     = __ffs(m) - 1;
            m &= m - 1;
            const bool has_p1 = m != 0;
            const int  p1     = has_p1 ? __ffs(m) - 1 : p0;
            m &= m - 1;
            const uint32_t w0 = row_ok ? msd_ld_plane<FMT, RPL>(slot, M, rb, g, p0, r, cm) : 0u;
            const uint32_t w1 = row_ok && has_p1 ? msd_ld_plane<FMT, RPL>(slot, M, rb, g, p1, r, cm) : 0u;
            msd_plane_fma<RPL, NT>(w0, p0, hv, s_lut, s);
            if (has_p1) {
                msd_plane_fma<RPL, NT>(w1, p1, hv, s_lut, s);
            }
        } while (m != 0);
#pragma unroll
        for (int j = 0; j < RPL; ++j) {
            const float scj = sc.get(j);
#pragma unroll
            for (int t = 0; t < NT; ++t) { acc[t][j] = __fmaf_ieee_rn(scj, s[t][j], acc[t][j]); }
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int j = 0; j < RPL; ++j) {
            s_part[(warp * PS + t) * RT + lane * RPL + j] = acc[t][j];
        }
    }
}

template <int FMT>
__device__ __forceinline__ void msd_init_lut(float * s_lut) {
    const int tid = threadIdx.x;
    if (tid < 16) {
        float v;
        if constexpr (FMT == GGML_CUDA_MSD_MXFP4) {
            v = (float) ((0x0c08060403020100ull >> (8 * (tid & 7))) & 0xffu); // 0 1 2 3 4 6 8 12
            v = (tid & 8) ? -v : v;
            v = (tid == 8) ? 0.0f : v;
        } else {
            v = (float) (tid - 8);
        }
        s_lut[tid] = v;
    }
}

// sum of the warp partials of output row rr of member t, in warp order, then + 0.0f (-0 -> +0)
template <int PS, int RT>
__device__ __forceinline__ float msd_reduce_row(const float * s_part, int t, int rr) {
    float sum = s_part[t * RT + rr];
#pragma unroll
    for (int w = 1; w < MSD_WARPS; ++w) {
        sum = __fmaf_ieee_rn(s_part[(w * PS + t) * RT + rr], 1.0f, sum);
    }
    return __fmaf_ieee_rn(sum, 1.0f, 0.0f);
}

template <typename TI>
__device__ __forceinline__ void msd_zero_rows(const ggml_cuda_msd_args & a, int r_tile, int rt, int k, int t) {
    TI * dst = static_cast<TI *>(a.dst);
    for (int i = threadIdx.x; i < rt && r_tile + i < a.M; i += MSD_THREADS) {
        dst[r_tile + i + k * a.d_s1 + t * a.d_s2] = msd_from_f32<TI>(0.0f);
    }
}

// one token: one CTA per (row tile, route), one activation row per CTA
template <int FMT, int RPL, typename TI>
__global__ void __launch_bounds__(MSD_THREADS, 5) k_msd_down_t1(const ggml_cuda_msd_args a, const bool vec_h) {
    constexpr int RT = 32 * RPL;
    __shared__ uint16_t s_mask[MSD_MAX_G];
    __shared__ float    s_lut[16];
    __shared__ float    s_part[MSD_WARPS * RT];

    const int r_tile = blockIdx.x * RT;
    const int k      = blockIdx.y;
    const int id     = a.ids[k];
    if (id < 0 || id >= a.n_slots) {
        msd_zero_rows<TI>(a, r_tile, RT, k, 0);
        return;
    }
    const TI * hb = static_cast<const TI *>(a.h);
    const int  ho[1] = { (int) (k * a.h_s1) };

    msd_init_lut<FMT>(s_lut);
    const int G = (int) (a.K / 32);
    for (int g = threadIdx.x; g < G; g += MSD_THREADS) {
        const uint32_t nz = a.dense ? 0xffffffffu : msd_nonzero_bits<TI>(hb + ho[0] + 32 * g, vec_h);
        s_mask[g] = (uint16_t) ((nz | (nz >> 16)) & 0xffffu);
    }
    __syncthreads();

    const uint8_t * slot = static_cast<const uint8_t *>(a.bank) + (size_t) id * a.slot_stride;
    const bool cm = a.layout == nullptr || *(volatile const int *) a.layout == GGML_CUDA_MSD_LAYOUT_CM;
    msd_warp_slice<FMT, RPL, 1, 1, TI>(a, slot, cm, hb, ho, s_mask, s_lut, s_part, r_tile);
    __syncthreads();

    TI * dst = static_cast<TI *>(a.dst);
    for (int rr = threadIdx.x; rr < RT && r_tile + rr < a.M; rr += MSD_THREADS) {
        dst[r_tile + rr + k * a.d_s1] = msd_from_f32<TI>(msd_reduce_row<1, RT>(s_part, 0, rr));
    }
}

// several tokens: the routes of a chunk of 4 tokens that select the same slot are served in passes of up
// to 4 members; the first route of each pass computes all of them and the others exit
template <int FMT, int RPL, typename TI>
__global__ void __launch_bounds__(MSD_THREADS, 3) k_msd_down_multi(const ggml_cuda_msd_args a, const bool vec_h) {
    constexpr int RT = 32 * RPL;
    __shared__ uint16_t s_mask[MSD_MAX_G];
    __shared__ float    s_lut[16];
    __shared__ float    s_part[MSD_WARPS * MSD_CHUNK * RT];

    const int tid    = threadIdx.x;
    const int r_tile = blockIdx.x * RT;
    const int route  = blockIdx.y;
    const int t_self = route / a.n_used;
    const int k_self = route - t_self * a.n_used;
    const int id     = a.ids[k_self + (int64_t) t_self * a.ids_s1];

    if (id < 0 || id >= a.n_slots) {
        msd_zero_rows<TI>(a, r_tile, RT, k_self, t_self);
        return;
    }

    const int t0   = t_self - t_self % MSD_CHUNK;
    const int t1   = min(t0 + MSD_CHUNK, a.n_tokens);
    int rank = 0;
    for (int t = t0; t < t1; ++t) {
        for (int k = 0; k < a.n_used; ++k) {
            if (t * a.n_used + k >= route) { break; }
            rank += a.ids[k + (int64_t) t * a.ids_s1] == id;
        }
    }
    if (rank % MSD_CHUNK != 0) {
        return;
    }
    // members as (t << 16 | k), kept in scalars so nothing is indexed at run time
    int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
    int nm = 0;
    int seen = 0;
    for (int t = t0; t < t1 && nm < MSD_CHUNK; ++t) {
        for (int k = 0; k < a.n_used && nm < MSD_CHUNK; ++k) {
            if (a.ids[k + (int64_t) t * a.ids_s1] != id) { continue; }
            if (seen++ >= rank) {
                const int v = (t << 16) | k;
                m0 = nm == 0 ? v : m0;
                m1 = nm == 1 ? v : m1;
                m2 = nm == 2 ? v : m2;
                m3 = nm == 3 ? v : m3;
                ++nm;
            }
        }
    }
    m1 = nm > 1 ? m1 : m0;
    m2 = nm > 2 ? m2 : m0;
    m3 = nm > 3 ? m3 : m0;

    const TI * hb = static_cast<const TI *>(a.h);
    auto h_of = [&](int v) { return (int) ((v & 0xffff) * a.h_s1 + (v >> 16) * a.h_s2); };
    const int ho0 = h_of(m0), ho1 = h_of(m1), ho2 = h_of(m2), ho3 = h_of(m3);

    msd_init_lut<FMT>(s_lut);
    const int G = (int) (a.K / 32);
    for (int g = tid; g < G; g += MSD_THREADS) {
        uint32_t nz = 0;
        if (a.dense) {
            nz = 0xffffffffu;
        } else {
            nz |= msd_nonzero_bits<TI>(hb + ho0 + 32 * g, vec_h);
            if (nm > 1) { nz |= msd_nonzero_bits<TI>(hb + ho1 + 32 * g, vec_h); }
            if (nm > 2) { nz |= msd_nonzero_bits<TI>(hb + ho2 + 32 * g, vec_h); }
            if (nm > 3) { nz |= msd_nonzero_bits<TI>(hb + ho3 + 32 * g, vec_h); }
        }
        s_mask[g] = (uint16_t) ((nz | (nz >> 16)) & 0xffffu);
    }
    __syncthreads();

    const uint8_t * slot = static_cast<const uint8_t *>(a.bank) + (size_t) id * a.slot_stride;
    const bool cm = a.layout == nullptr || *(volatile const int *) a.layout == GGML_CUDA_MSD_LAYOUT_CM;
    switch (nm) {
        case 1: { const int o[1] = { ho0 };
                  msd_warp_slice<FMT, RPL, 1, MSD_CHUNK, TI>(a, slot, cm, hb, o, s_mask, s_lut, s_part, r_tile); } break;
        case 2: { const int o[2] = { ho0, ho1 };
                  msd_warp_slice<FMT, RPL, 2, MSD_CHUNK, TI>(a, slot, cm, hb, o, s_mask, s_lut, s_part, r_tile); } break;
        case 3: { const int o[3] = { ho0, ho1, ho2 };
                  msd_warp_slice<FMT, RPL, 3, MSD_CHUNK, TI>(a, slot, cm, hb, o, s_mask, s_lut, s_part, r_tile); } break;
        default: { const int o[4] = { ho0, ho1, ho2, ho3 };
                   msd_warp_slice<FMT, RPL, 4, MSD_CHUNK, TI>(a, slot, cm, hb, o, s_mask, s_lut, s_part, r_tile); } break;
    }
    __syncthreads();

    TI * dst = static_cast<TI *>(a.dst);
    for (int i = tid; i < nm * RT; i += MSD_THREADS) {
        const int t = i / RT;
        const int rr = i - t * RT;
        if (r_tile + rr >= a.M) { continue; }
        const int v = t == 0 ? m0 : t == 1 ? m1 : t == 2 ? m2 : m3;
        dst[r_tile + rr + (v & 0xffff) * a.d_s1 + (v >> 16) * a.d_s2] = msd_from_f32<TI>(msd_reduce_row<MSD_CHUNK, RT>(s_part, t, rr));
    }
}

// Transpose tile: 128 rows x 8 blocks. The smem row pitch is an odd number of words, so the
// column-wise (plane) pass hits 32 different banks.
constexpr int MSD_PACK_ROWS = 128;
constexpr int MSD_PACK_BLKS = 8;

template <int FMT, bool TO_ROWS>
__global__ void __launch_bounds__(256) k_msd_pack(
        const uint8_t * __restrict__ src, size_t src_stride, uint8_t * __restrict__ dst, size_t dst_stride,
        int64_t M, int G, const int2 * fills) {
    constexpr int BLK   = msd_fmt<FMT>::BLK;
    constexpr int SB    = msd_fmt<FMT>::SB;
    constexpr int PITCH = MSD_PACK_BLKS * BLK + 4; // 140 or 148 bytes: 35 or 37 words
    __shared__ uint8_t tile[MSD_PACK_ROWS * PITCH];

    const int64_t r0 = (int64_t) blockIdx.x * MSD_PACK_ROWS;
    const int     g0 = blockIdx.y * MSD_PACK_BLKS;
    const int     z  = blockIdx.z;
    const int     ss = fills ? fills[z].x : z;
    const int     ds = fills ? fills[z].y : z;
    const int     nr = (int) min((int64_t) MSD_PACK_ROWS, M - r0);
    const int     ng = min(MSD_PACK_BLKS, G - g0);
    const int     cb = ng * BLK;
    const size_t  rb = (size_t) G * BLK;
    const uint8_t * s = src + (size_t) ss * src_stride;
    uint8_t *       d = dst + (size_t) ds * dst_stride;

    // channel-major address of (row, block g, byte b of the block)
    auto cm_off = [&](int row, int g, int b) -> size_t {
        const size_t gb = (size_t) (g0 + g) * BLK * (size_t) M;
        return b < SB ? gb + (size_t) (r0 + row) * SB + b : gb + (size_t) SB * M + (size_t) (b - SB) * M + (size_t) (r0 + row);
    };

    if (!TO_ROWS) {
        for (int i = threadIdx.x; i < nr * cb; i += blockDim.x) {
            const int row = i / cb;
            const int col = i - row * cb;
            tile[row * PITCH + col] = s[(size_t) (r0 + row) * rb + (size_t) g0 * BLK + col];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nr * cb; i += blockDim.x) {
            const int row  = i % nr;
            const int rest = i / nr;
            const int b    = rest % BLK;
            const int g    = rest / BLK;
            d[cm_off(row, g, b)] = tile[row * PITCH + g * BLK + b];
        }
    } else {
        for (int i = threadIdx.x; i < nr * cb; i += blockDim.x) {
            const int row  = i % nr;
            const int rest = i / nr;
            const int b    = rest % BLK;
            const int g    = rest / BLK;
            tile[row * PITCH + g * BLK + b] = s[cm_off(row, g, b)];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < nr * cb; i += blockDim.x) {
            const int row = i / cb;
            const int col = i - row * cb;
            d[(size_t) (r0 + row) * rb + (size_t) g0 * BLK + col] = tile[row * PITCH + col];
        }
    }
}

template <int FMT>
void msd_pack_launch(const void * src, size_t src_stride, void * dst, size_t dst_stride,
                     int64_t M, int64_t K, int n, const int2 * fills, bool to_rows, cudaStream_t stream) {
    const int G = (int) (K / 32);
    const dim3 grid((unsigned) ((M + MSD_PACK_ROWS - 1) / MSD_PACK_ROWS), (unsigned) ((G + MSD_PACK_BLKS - 1) / MSD_PACK_BLKS), (unsigned) n);
    if (to_rows) {
        k_msd_pack<FMT, true><<<grid, 256, 0, stream>>>((const uint8_t *) src, src_stride, (uint8_t *) dst, dst_stride, M, G, fills);
    } else {
        k_msd_pack<FMT, false><<<grid, 256, 0, stream>>>((const uint8_t *) src, src_stride, (uint8_t *) dst, dst_stride, M, G, fills);
    }
}

template <int FMT, typename TI>
void msd_down_launch(const ggml_cuda_msd_args & a, int rpl, bool vec_h, cudaStream_t stream) {
    const int rt = 32 * rpl;
    const dim3 grid((unsigned) ((a.M + rt - 1) / rt), (unsigned) (a.n_tokens * a.n_used));
    if (a.n_tokens == 1) {
        switch (rpl) {
            case 4:  k_msd_down_t1<FMT, 4, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
            case 2:  k_msd_down_t1<FMT, 2, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
            default: k_msd_down_t1<FMT, 1, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
        }
        return;
    }
    switch (rpl) {
        case 4:  k_msd_down_multi<FMT, 4, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
        case 2:  k_msd_down_multi<FMT, 2, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
        default: k_msd_down_multi<FMT, 1, TI><<<grid, MSD_THREADS, 0, stream>>>(a, vec_h); break;
    }
}

// widest row vector (4, 2 or 1 rows per lane) the slot alignment allows
static int msd_rows_per_lane(const ggml_cuda_msd_args & a) {
    const uintptr_t base = (uintptr_t) a.bank;
    const size_t    sb   = a.fmt == GGML_CUDA_MSD_Q4_0 ? 2 : 1; // scale bytes per row
    for (int rpl : { 4, 2 }) {
        const size_t al = sb * (size_t) rpl; // the scale load is the widest
        if (a.M % rpl == 0 && base % al == 0 && a.slot_stride % al == 0) {
            return rpl;
        }
    }
    return 1;
}

} // namespace

size_t ggml_cuda_msd_block_bytes(int fmt) {
    return fmt == GGML_CUDA_MSD_Q4_0 ? 18 : 17;
}

size_t ggml_cuda_msd_slot_bytes(int fmt, int64_t M, int64_t K) {
    return ggml_cuda_msd_block_bytes(fmt) * (size_t) (K / 32) * (size_t) M;
}

void ggml_cuda_msd_pack(int fmt, const void * src, size_t src_stride, void * dst, size_t dst_stride,
                        int64_t M, int64_t K, int n, const int2 * fills, bool to_rows, cudaStream_t stream) {
    if (n <= 0 || M <= 0 || K < 32) {
        return;
    }
    if (fmt == GGML_CUDA_MSD_Q4_0) {
        msd_pack_launch<GGML_CUDA_MSD_Q4_0>(src, src_stride, dst, dst_stride, M, K, n, fills, to_rows, stream);
    } else {
        msd_pack_launch<GGML_CUDA_MSD_MXFP4>(src, src_stride, dst, dst_stride, M, K, n, fills, to_rows, stream);
    }
}

void ggml_cuda_msd_flip(int fmt, void * bank, size_t slot_stride, int64_t M, int64_t K, int n_slots,
                        void * scratch, bool to_rows, cudaStream_t stream) {
    const size_t nb = ggml_cuda_msd_slot_bytes(fmt, M, K);
    for (int s = 0; s < n_slots; ++s) {
        uint8_t * p = (uint8_t *) bank + (size_t) s * slot_stride;
        cudaMemcpyAsync(scratch, p, nb, cudaMemcpyDeviceToDevice, stream);
        ggml_cuda_msd_pack(fmt, scratch, nb, p, nb, M, K, 1, nullptr, to_rows, stream);
    }
}

bool ggml_cuda_msd_supported(const ggml_cuda_msd_args & a) {
    if (a.fmt != GGML_CUDA_MSD_MXFP4 && a.fmt != GGML_CUDA_MSD_Q4_0) {
        return false;
    }
    if (a.K < 32 || a.K % 32 != 0 || a.K > GGML_CUDA_MSD_MAX_K || a.M <= 0 || a.M > INT32_MAX / 2) {
        return false;
    }
    if (a.n_tokens < 1 || a.n_tokens > GGML_CUDA_MSD_MAX_TOKENS || a.n_used < 1 || a.n_tokens * a.n_used > 65535) {
        return false;
    }
    if (!a.bank || !a.h || !a.ids || !a.dst || a.n_slots < 1 || a.slot_stride < ggml_cuda_msd_slot_bytes(a.fmt, a.M, a.K)) {
        return false;
    }
    // the kernels address a slot and the activations with 32-bit offsets
    const int64_t h_end = (int64_t) (a.n_used - 1) * a.h_s1 + (int64_t) (a.n_tokens - 1) * a.h_s2 + a.K;
    if (ggml_cuda_msd_slot_bytes(a.fmt, a.M, a.K) > UINT32_MAX || a.h_s1 < 0 || a.h_s2 < 0 || h_end > INT32_MAX) {
        return false;
    }
    // the Q4_0 scale is read as 16-bit words
    if (a.fmt == GGML_CUDA_MSD_Q4_0 && (((uintptr_t) a.bank & 1) != 0 || (a.slot_stride & 1) != 0)) {
        return false;
    }
    return true;
}

bool ggml_cuda_msd_launch(const ggml_cuda_msd_args & a, cudaStream_t stream) {
    if (!ggml_cuda_msd_supported(a)) {
        return false;
    }
    const size_t es = a.bf16 ? 2 : 4;
    const bool vec_h = ((uintptr_t) a.h % 16 == 0) && ((size_t) a.h_s1 * es) % 16 == 0 && ((size_t) a.h_s2 * es) % 16 == 0;
    const int rpl = msd_rows_per_lane(a);
    if (a.fmt == GGML_CUDA_MSD_Q4_0) {
        if (a.bf16) { msd_down_launch<GGML_CUDA_MSD_Q4_0, __nv_bfloat16>(a, rpl, vec_h, stream); }
        else        { msd_down_launch<GGML_CUDA_MSD_Q4_0, float>(a, rpl, vec_h, stream); }
    } else {
        if (a.bf16) { msd_down_launch<GGML_CUDA_MSD_MXFP4, __nv_bfloat16>(a, rpl, vec_h, stream); }
        else        { msd_down_launch<GGML_CUDA_MSD_MXFP4, float>(a, rpl, vec_h, stream); }
    }
    return true;
}

#endif
