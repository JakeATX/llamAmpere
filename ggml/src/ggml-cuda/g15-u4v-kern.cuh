#pragma once
// Device code of the Q4U few-column verify path (1..32 columns), self-contained (CUDA headers only) so that a standalone
// microbenchmark can include it. Weights: the packed uniform-G256 Q4_K tile of g15-q4u-s4 (16 rows x 256 K per 2,144 B tile:
// 4 x 512 B of m16n8k64 s4 A fragments, 16 half2 (d, dmin), 16 uchar2 (s0, m0)). Activations: integers of 4*P bits (P = 3 or 4) with
// one scale per 256 values, split into P nibble planes that are the B fragments of the MMA; the int32 sums are exact.
//
// u4v_pack layout, one per (unit of 256 K, group of 8 columns): plane p, half h (K 0..127 / 128..255), fragment lane l:
// one uint4 = {b0, b1} of K chunk 2h and {b0, b1} of K chunk 2h + 1, so a lane loads a whole plane in two 16 B loads.
// meta[t] = {scale of column 2t, of 2t + 1, scale * sum(q) of column 2t, of 2t + 1} (t = lane % 4 of the MMA output).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

static constexpr int U4V_TILE_ROWS  = 16;
static constexpr int U4V_UNIT_K     = 256;
static constexpr int U4V_TILE_BYTES = 2144;
static constexpr int U4V_DM_OFF     = 2048;
static constexpr int U4V_SM_OFF     = 2112;
static constexpr int U4V_MAX_NCG    = 4;
static constexpr int U4V_GRP_MAX    = 12;

struct u4v_group_desc {
    const uint8_t * w[U4V_GRP_MAX];
    float         * y[U4V_GRP_MAX];
    int             n_rt[U4V_GRP_MAX];
    int             y_ld[U4V_GRP_MAX];
    int             grp_end[U4V_GRP_MAX];
    int             n_mem;
};

template <int P>
struct __align__(16) u4v_pack {
    uint4  b[P][2][32];
    float4 meta[4];
};

static __device__ __forceinline__ void u4v_mma(int (&c)[4], const uint4 & a, const uint32_t b0, const uint32_t b1, const bool sgn) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (sgn) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
#else
    (void) c; (void) a; (void) b0; (void) b1; (void) sgn;
#endif
}

// Weight fragments are read exactly once per launch: keep them out of L1 so the activation packs stay there.
static __device__ __forceinline__ uint4 u4v_ld_stream(const void * p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// One warp quantizes 256 values of one column: lane l holds K 8l .. 8l + 7 of the unit (contiguous, so the f32 reads are
// coalesced). Lane l = 8 kc + 4 sel + t supplies word sel of K chunk kc for fragment lane 4 gc + t.
template <int P>
static __device__ __forceinline__ void u4v_quant_unit(const float (&v)[8], u4v_pack<P> & dst, const int gc, const int lane) {
    constexpr float qmax = float((1 << (4*P - 1)) - 1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float inv = amax > 0.0f ? qmax / amax : 0.0f;
    int q[8];
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __float2int_rn(v[i] * inv);
        s += q[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    const int kc = lane >> 3, sel = (lane >> 2) & 1, t = lane & 3;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        uint32_t wd = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wd |= (uint32_t(q[i] >> (4*p)) & 0xFu) << (4*i);
        }
        reinterpret_cast<uint32_t *>(&dst.b[p][kc >> 1][4*gc + t])[2*(kc & 1) + sel] = wd;
    }
    if (lane == 0) {
        const float sc = amax / qmax;
        float * m = reinterpret_cast<float *>(&dst.meta[gc >> 1]);
        m[gc & 1]     = sc;
        m[2 + (gc & 1)] = sc * float(s);
    }
}

// x: column c at x + c*x_ld; packs: [unit][ncg]. grid (n_units, ncg), block (32, 8): warp y = column of the group.
template <int P>
static __global__ void __launch_bounds__(256) k_u4v_quant(const float * __restrict__ x, u4v_pack<P> * __restrict__ packs,
                                                         const int ncols, const int x_ld, const int ncg) {
    const int u = blockIdx.x, cg = blockIdx.y, gc = threadIdx.y, lane = threadIdx.x;
    const int col = cg*8 + gc;
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (col < ncols) {
        const float4 * p = reinterpret_cast<const float4 *>(x + (int64_t) col*x_ld + u*U4V_UNIT_K + 8*lane);
        const float4 a = p[0], b = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    u4v_quant_unit<P>(v, packs[(int64_t) u*ncg + cg], gc, lane);
}

// Few-column GEMM: y[c][r] = sum_k W[r][k] x[c][k] for NCG groups of 8 columns.
// Block: NRW warp rows x NKW warps. A warp row owns NT row tiles (GLU: NT/2 tiles of w0 and the same NT/2 tiles of w1); the NKW
// warps of a row split the units of the block's K range and reduce in shared memory. blockIdx.y = K split (gridDim.y splits):
// with more than one, every block stores its partial sums and the last block of a row group adds them in split order
// (deterministic) and writes y. GLU: y = silu(w0 x) * (w1 x).
template <int P, int NCG, int NT, int NKW, int NRW, bool GLU>
static __global__ void __launch_bounds__(32*NKW*NRW, 1) k_u4v_gemm(
        const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1, const u4v_pack<P> * __restrict__ packs,
        float * __restrict__ y, float * __restrict__ part, unsigned int * __restrict__ arrive,
        const int n_rt, const int n_units, const int ncols, const int y_ld, const int ncg_all, const int cg0) {
    constexpr int NR  = GLU ? NT/2 : NT;     // output row tiles per warp row
    constexpr int NA  = NT*NCG*4;            // accumulators per lane
    const int lane = threadIdx.x, wk = threadIdx.y, wr = threadIdx.z;
    const int g = lane >> 2, t = lane & 3;
    const int rt0 = (blockIdx.x*NRW + wr)*NR;
    const int nks = gridDim.y, ks = blockIdx.y;
    const int u_beg = (int) (((int64_t) n_units*ks)/nks), u_end = (int) (((int64_t) n_units*(ks + 1))/nks);

    const uint8_t * tp[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        const int rt = min(rt0 + (m % NR), n_rt - 1);
        tp[m] = ((GLU && m >= NR) ? w1 : w0) + (int64_t) rt*n_units*U4V_TILE_BYTES;
    }

    float acc[NT][NCG][4];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[m][c][i] = 0.0f;
            }
        }
    }

    for (int u = u_beg + wk; u < u_end; u += NKW) {
        uint4 a[NT][4];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[m][j] = u4v_ld_stream(tp[m] + (int64_t) u*U4V_TILE_BYTES + j*512 + lane*16);
            }
        }
        float dd[NT][2], zz[NT][2];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            const uint8_t * tile = tp[m] + (int64_t) u*U4V_TILE_BYTES;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(tile + U4V_DM_OFF + 4*(g + 8*r)));
                const uchar2 sm = *reinterpret_cast<const uchar2 *>(tile + U4V_SM_OFF + 2*(g + 8*r));
                const float d_eff = dm.x*float(sm.x);
                dd[m][r] = d_eff;
                zz[m][r] = fmaf(8.0f, d_eff, -dm.y*float(sm.y));
            }
        }
        const u4v_pack<P> * pk = packs + (int64_t) u*ncg_all + cg0;
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            uint4 b[P][2];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                b[p][0] = __ldg(&pk[c].b[p][0][lane]);
                b[p][1] = __ldg(&pk[c].b[p][1][lane]);
            }
            const float4 mt = __ldg(&pk[c].meta[t]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                int q[4] = {0, 0, 0, 0};
#pragma unroll
                for (int p = P - 1; p >= 0; --p) {
                    if (p < P - 1) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[i] *= 16;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 & bh = b[p][j >> 1];
                        u4v_mma(q, a[m][j], (j & 1) ? bh.z : bh.x, (j & 1) ? bh.w : bh.y, p == P - 1);
                    }
                }
                // w = d*(q - 8) + (8 d - dmin m0): the stored nibbles are q - 8
                acc[m][c][0] = fmaf(dd[m][0], mt.x*float(q[0]), fmaf(zz[m][0], mt.z, acc[m][c][0]));
                acc[m][c][1] = fmaf(dd[m][0], mt.y*float(q[1]), fmaf(zz[m][0], mt.w, acc[m][c][1]));
                acc[m][c][2] = fmaf(dd[m][1], mt.x*float(q[2]), fmaf(zz[m][1], mt.z, acc[m][c][2]));
                acc[m][c][3] = fmaf(dd[m][1], mt.y*float(q[3]), fmaf(zz[m][1], mt.w, acc[m][c][3]));
            }
        }
    }

    float * fa = &acc[0][0][0];
    if constexpr (NKW > 1) {
        __shared__ float s_red[NRW][NKW - 1][NA][32];
        if (wk > 0) {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                s_red[wr][wk - 1][i][lane] = fa[i];
            }
        }
        __syncthreads();
        if (wk > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < NKW - 1; ++w) {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                fa[i] += s_red[wr][w][i][lane];
            }
        }
    }

    if (nks > 1) {
        // partial sums: [row group][split][warp row][NA][32]
        const int64_t grp = blockIdx.x;
        float * mine = part + ((grp*nks + ks)*NRW + wr)*NA*32;
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            mine[i*32 + lane] = fa[i];
        }
        __threadfence();
        __shared__ unsigned int s_last;
        // all warp rows of the block must have stored before the block arrives
        if constexpr (NRW > 1) {
            asm volatile("bar.sync 1, %0;\n" :: "r"(32*NRW));
        }
        if (wr == 0 && lane == 0) {
            const unsigned int prev = atomicAdd(&arrive[grp], 1u);
            s_last = (prev == (unsigned int) nks - 1) ? 1u : 0u;
            if (s_last) {
                arrive[grp] = 0u;
            }
        }
        if constexpr (NRW > 1) {
            asm volatile("bar.sync 1, %0;\n" :: "r"(32*NRW));
        } else {
            __syncwarp();
        }
        if (!s_last) {
            return;
        }
        __threadfence();
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            fa[i] = 0.0f;
        }
        for (int k = 0; k < nks; ++k) {
            const float * pp = part + ((grp*nks + k)*NRW + wr)*NA*32;
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                fa[i] += __ldcg(pp + i*32 + lane);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < NR; ++m) {
        const int rt = rt0 + m;
        if (rt >= n_rt) {
            break;
        }
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = (cg0 + c)*8 + 2*t + (i & 1);
                if (col < ncols) {
                    float f = acc[m][c][i];
                    if constexpr (GLU) {
                        f = f/(1.0f + expf(-f))*acc[m + NR][c][i];
                    }
                    y[(int64_t) col*y_ld + rt*U4V_TILE_ROWS + g + 8*(i >> 1)] = f;
                }
            }
        }
    }
}

// Segmented grouped few-column GEMM: 2..U4V_GRP_MAX packed Q4U matmuls sharing one activation pack in one launch.
// Each block maps blockIdx.x to its member mi via desc.grp_end and executes the exact same inner loop as k_u4v_gemm.
template <int P, int NCG, int NT, int NKW, int NRW>
static __global__ void __launch_bounds__(32*NKW*NRW, 1) k_u4v_gemm_group(
        const u4v_group_desc desc, const u4v_pack<P> * __restrict__ packs,
        float * __restrict__ part, unsigned int * __restrict__ arrive,
        const int n_units, const int ncols, const int ncg_all, const int cg0) {
    constexpr int NA = NT*NCG*4;
    int mi = 0;
    while (mi + 1 < desc.n_mem && (int) blockIdx.x >= desc.grp_end[mi]) {
        ++mi;
    }
    const int loc_bx     = (int) blockIdx.x - (mi > 0 ? desc.grp_end[mi - 1] : 0);
    const uint8_t * w0   = desc.w[mi];
    float         * y    = desc.y[mi];
    const int       n_rt = desc.n_rt[mi];
    const int       y_ld = desc.y_ld[mi];

    const int lane = threadIdx.x, wk = threadIdx.y, wr = threadIdx.z;
    const int g = lane >> 2, t = lane & 3;
    const int rt0 = (loc_bx*NRW + wr)*NT;
    const int nks = gridDim.y, ks = blockIdx.y;
    const int u_beg = (int) (((int64_t) n_units*ks)/nks), u_end = (int) (((int64_t) n_units*(ks + 1))/nks);

    const uint8_t * tp[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        const int rt = min(rt0 + m, n_rt - 1);
        tp[m] = w0 + (int64_t) rt*n_units*U4V_TILE_BYTES;
    }

    float acc[NT][NCG][4];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[m][c][i] = 0.0f;
            }
        }
    }

    for (int u = u_beg + wk; u < u_end; u += NKW) {
        uint4 a[NT][4];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[m][j] = u4v_ld_stream(tp[m] + (int64_t) u*U4V_TILE_BYTES + j*512 + lane*16);
            }
        }
        float dd[NT][2], zz[NT][2];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            const uint8_t * tile = tp[m] + (int64_t) u*U4V_TILE_BYTES;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(tile + U4V_DM_OFF + 4*(g + 8*r)));
                const uchar2 sm = *reinterpret_cast<const uchar2 *>(tile + U4V_SM_OFF + 2*(g + 8*r));
                const float d_eff = dm.x*float(sm.x);
                dd[m][r] = d_eff;
                zz[m][r] = fmaf(8.0f, d_eff, -dm.y*float(sm.y));
            }
        }
        const u4v_pack<P> * pk = packs + (int64_t) u*ncg_all + cg0;
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            uint4 b[P][2];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                b[p][0] = __ldg(&pk[c].b[p][0][lane]);
                b[p][1] = __ldg(&pk[c].b[p][1][lane]);
            }
            const float4 mt = __ldg(&pk[c].meta[t]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                int q[4] = {0, 0, 0, 0};
#pragma unroll
                for (int p = P - 1; p >= 0; --p) {
                    if (p < P - 1) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[i] *= 16;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 & bh = b[p][j >> 1];
                        u4v_mma(q, a[m][j], (j & 1) ? bh.z : bh.x, (j & 1) ? bh.w : bh.y, p == P - 1);
                    }
                }
                acc[m][c][0] = fmaf(dd[m][0], mt.x*float(q[0]), fmaf(zz[m][0], mt.z, acc[m][c][0]));
                acc[m][c][1] = fmaf(dd[m][0], mt.y*float(q[1]), fmaf(zz[m][0], mt.w, acc[m][c][1]));
                acc[m][c][2] = fmaf(dd[m][1], mt.x*float(q[2]), fmaf(zz[m][1], mt.z, acc[m][c][2]));
                acc[m][c][3] = fmaf(dd[m][1], mt.y*float(q[3]), fmaf(zz[m][1], mt.w, acc[m][c][3]));
            }
        }
    }

    float * fa = &acc[0][0][0];
    if constexpr (NKW > 1) {
        __shared__ float s_red[NRW][NKW - 1][NA][32];
        if (wk > 0) {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                s_red[wr][wk - 1][i][lane] = fa[i];
            }
        }
        __syncthreads();
        if (wk > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < NKW - 1; ++w) {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                fa[i] += s_red[wr][w][i][lane];
            }
        }
    }

    if (nks > 1) {
        const int64_t grp = blockIdx.x;
        float * mine = part + ((grp*nks + ks)*NRW + wr)*NA*32;
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            mine[i*32 + lane] = fa[i];
        }
        __threadfence();
        __shared__ unsigned int s_last;
        if constexpr (NRW > 1) {
            asm volatile("bar.sync 1, %0;\n" :: "r"(32*NRW));
        }
        if (wr == 0 && lane == 0) {
            const unsigned int prev = atomicAdd(&arrive[grp], 1u);
            s_last = (prev == (unsigned int) nks - 1) ? 1u : 0u;
            if (s_last) {
                arrive[grp] = 0u;
            }
        }
        if constexpr (NRW > 1) {
            asm volatile("bar.sync 1, %0;\n" :: "r"(32*NRW));
        } else {
            __syncwarp();
        }
        if (!s_last) {
            return;
        }
        __threadfence();
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            fa[i] = 0.0f;
        }
        for (int k = 0; k < nks; ++k) {
            const float * pp = part + ((grp*nks + k)*NRW + wr)*NA*32;
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                fa[i] += __ldcg(pp + i*32 + lane);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < NT; ++m) {
        const int rt = rt0 + m;
        if (rt >= n_rt) {
            break;
        }
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = (cg0 + c)*8 + 2*t + (i & 1);
                if (col < ncols) {
                    y[(int64_t) col*y_ld + rt*U4V_TILE_ROWS + g + 8*(i >> 1)] = acc[m][c][i];
                }
            }
        }
    }
}
