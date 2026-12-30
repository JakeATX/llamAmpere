#include "lsa-page-sum.cuh"
#include "../ggml-lsa-page.h"
#include "lsa-q8-lse.cuh"

// Float steps use the _rn intrinsics (the CUDA build uses -use_fast_math) so codes and scores match the CPU op bit
// for bit; the dot products are integer (dp4a).

#define LSA_PW_THREADS 128 // writer: 4 warps, warp w sums rows w, w + 4, ... (GGML_LSA_PAGE_WARPS)
#define LSA_PS_THREADS 64  // scorer: one page per thread; 64-thread CTAs spread 784 pages (100K) over 13 SMs
#define LSA_PS_ROWS    8   // query rows per CTA (int8 copies in shared memory)

static_assert(LSA_PW_THREADS == GGML_LSA_PAGE_WARPS*WARP_SIZE, "writer sum order");

// channel i of one index row as (scale, value), hardware fp16 conversion (exact, same values as ggml_lsa_page_row_val)
template <ggml_type type>
static __device__ __forceinline__ float2 lsa_pw_val(const uint8_t * row, const int i) {
    if constexpr (type == GGML_TYPE_F32) {
        return make_float2(1.0f, ((const float *) row)[i]);
    } else if constexpr (type == GGML_TYPE_F16) {
        return make_float2(1.0f, __half2float(((const half *) row)[i]));
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const uint8_t * b = row + (i/32)*34;
        return make_float2(__half2float(__ushort_as_half((unsigned short) (b[0] | (b[1] << 8)))), (float) (int8_t) b[2 + i%32]);
    } else {
        const uint8_t * b = row + (i/32)*18;
        const int j = i%32;
        return make_float2(__half2float(__ushort_as_half((unsigned short) (b[0] | (b[1] << 8)))),
            (float) ((j < 16 ? (b[2 + j] & 0x0f) : (b[2 + j - 16] >> 4)) - 8));
    }
}

// page id of writer CTA blockIdx.x: -1 / out of range / a repeat of an earlier id = nothing to write
static __device__ __forceinline__ int lsa_pw_page(const int32_t * __restrict__ ids, const int npages) {
    if (!ids) {
        return blockIdx.x;
    }
    const int page = ids[blockIdx.x];
    if (page < 0 || page >= npages) {
        return -1;
    }
    for (int j = 0; j < (int) blockIdx.x; ++j) {
        if (ids[j] == page) {
            return -1; // written by the first CTA with this id
        }
    }
    return page;
}

// rows [r0, r0 + n) of the index into shared memory (16-byte loads when the rows are packed and aligned)
static __device__ __forceinline__ void lsa_pw_stage(const char * __restrict__ rows, const size_t nb1, const int rb,
        const size_t r0, const int n, uint8_t * __restrict__ sp) {
    const char * src = rows + r0*nb1;
    const int bytes = n*rb;
    if (nb1 == (size_t) rb && ((uintptr_t) src) % 16 == 0 && bytes % 16 == 0) {
        for (int i = threadIdx.x; i < bytes/16; i += blockDim.x) {
            ((uint4 *) sp)[i] = ((const uint4 *) src)[i];
        }
    } else if (rb % 4 == 0 && nb1 % 4 == 0 && ((uintptr_t) src) % 4 == 0) {
        const int w = rb/4;
        for (int i = threadIdx.x; i < n*w; i += blockDim.x) {
            const int r = i / w;
            ((uint32_t *) sp)[i] = ((const uint32_t *) (src + (size_t) r*nb1))[i - r*w];
        }
    } else {
        for (int i = threadIdx.x; i < bytes; i += blockDim.x) {
            const int r = i / rb;
            sp[i] = (uint8_t) src[(size_t) r*nb1 + (i - r*rb)];
        }
    }
    __syncthreads();
}

// writer: 4 warps, warp w sums rows w, w + 4, ... of the page per channel (fmaf chain), lane-group totals in fixed
// order; codes OR-packed by warp shuffles (word j holds 32/bits consecutive channels) and stored by the group's first
// lane. STAGE: the page rows are staged in shared memory first (dynamic, B*row bytes).
template <int D, ggml_type type, bool STAGE>
static __global__ void __launch_bounds__(LSA_PW_THREADS) k_lsa_page_write(
        const char * __restrict__ rows, const size_t nb1, const int rb, const int B, const int32_t * __restrict__ ids,
        const int npages, uint32_t * __restrict__ ps, const int ldw, const int bits, const float f) {
    extern __shared__ uint8_t s_rows[];
    __shared__ float part[GGML_LSA_PAGE_WARPS][D];

    const int page = lsa_pw_page(ids, npages);
    if (page < 0) {
        return;
    }
    const int w    = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if constexpr (STAGE) {
        lsa_pw_stage(rows, nb1, rb, (size_t) page*B, B, s_rows);
    }

    float acc[D/WARP_SIZE];
#pragma unroll
    for (int k = 0; k < D/WARP_SIZE; ++k) {
        acc[k] = 0.0f;
    }
    for (int r = w; r < B; r += GGML_LSA_PAGE_WARPS) {
        const uint8_t * row = STAGE ? s_rows + (size_t) r*rb : (const uint8_t *) rows + ((size_t) page*B + r)*nb1;
#pragma unroll
        for (int k = 0; k < D/WARP_SIZE; ++k) {
            const float2 v = lsa_pw_val<type>(row, lane + WARP_SIZE*k);
            acc[k] = __fmaf_rn(v.x, v.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < D/WARP_SIZE; ++k) {
        part[w][lane + WARP_SIZE*k] = acc[k];
    }
    __syncthreads();
    const int per = 32/bits; // channels per word
    for (int i = threadIdx.x; i < D; i += LSA_PW_THREADS) {
        float tot = part[0][i];
#pragma unroll
        for (int g = 1; g < GGML_LSA_PAGE_WARPS; ++g) {
            tot = __fadd_rn(tot, part[g][i]);
        }
        int wd = 0, sh = 0;
        ggml_lsa_page_pos(i, bits, &wd, &sh);
        uint32_t x = ggml_lsa_page_field(__fmul_rn(tot, f), bits) << sh;
        for (int off = 1; off < per; off <<= 1) {
            x |= __shfl_xor_sync(0xffffffffu, x, off);
        }
        if (lane % per == 0) {
            ps[(size_t) page*ldw + wd] = x;
        }
    }
}

// sub-page writer: 8 warps, warp w = rows 16 w .. 16 w + 15 of the page, lane l = channels 2l, 2l + 1. Centroids
// (FMT GGML_LSA_SUB8_N / _HYB): sub-page w by one fmaf chain over its rows in order, as ggml_lsa_sub8_build_ref. Box
// (FMT _BOX4 / _HYB): the warp's channel min / max go to shared memory, then warp j < 4 builds box sub-page j from warps
// 2j, 2j + 1 as ggml_lsa_box4_build_ref. Words OR-packed over 4-lane groups.
template <ggml_type type, bool STAGE, int FMT>
static __global__ void __launch_bounds__(GGML_LSA_SUB8_N*WARP_SIZE) k_lsa_sub_write(
        const char * __restrict__ rows, const size_t nb1, const int rb, const int32_t * __restrict__ ids,
        const int npages, uint32_t * __restrict__ ps, const int ldw) {
    constexpr bool CENT = FMT != GGML_LSA_PAGE_FMT_BOX4;
    constexpr bool BOX  = FMT != GGML_LSA_SUB8_N;
    constexpr int  B    = GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS;
    static_assert(GGML_LSA_BOX4_ROWS == 2*GGML_LSA_SUB8_ROWS && GGML_LSA_BOX4_N*GGML_LSA_BOX4_ROWS == B, "box rows");
    extern __shared__ uint8_t s_rows[];
    __shared__ float2 s_mn[BOX ? GGML_LSA_SUB8_N : 1][WARP_SIZE];
    __shared__ float2 s_mx[BOX ? GGML_LSA_SUB8_N : 1][WARP_SIZE];
    const int page = lsa_pw_page(ids, npages);
    if (page < 0) {
        return;
    }
    const int sp   = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if constexpr (STAGE) {
        lsa_pw_stage(rows, nb1, rb, (size_t) page*B, B, s_rows);
    }
    float a0 = 0.0f, a1 = 0.0f;
    float2 mn = make_float2(INFINITY, INFINITY), mx = make_float2(-INFINITY, -INFINITY);
#pragma unroll 4
    for (int r = 0; r < GGML_LSA_SUB8_ROWS; ++r) {
        const int rr = sp*GGML_LSA_SUB8_ROWS + r;
        const uint8_t * row = STAGE ? s_rows + (size_t) rr*rb : (const uint8_t *) rows + ((size_t) page*B + rr)*nb1;
        const float2 v0 = lsa_pw_val<type>(row, 2*lane);
        const float2 v1 = lsa_pw_val<type>(row, 2*lane + 1);
        if constexpr (CENT) {
            a0 = __fmaf_rn(v0.x, v0.y, a0);
            a1 = __fmaf_rn(v1.x, v1.y, a1);
        }
        if constexpr (BOX) {
            const float x0 = __fmul_rn(v0.x, v0.y), x1 = __fmul_rn(v1.x, v1.y);
            mn = make_float2(fminf(mn.x, x0), fminf(mn.y, x1));
            mx = make_float2(fmaxf(mx.x, x0), fmaxf(mx.y, x1));
        }
    }
    int wd = 0, s0 = 0, s1 = 0;
    ggml_lsa_page_pos(2*lane, 4, &wd, &s0);
    ggml_lsa_page_pos(2*lane + 1, 4, &wd, &s1);
    if constexpr (CENT) {
        const float f = ggml_lsa_page_inv_step(4)/(float) GGML_LSA_SUB8_ROWS;
        uint32_t x = (ggml_lsa_page_field(__fmul_rn(a0, f), 4) << s0) | (ggml_lsa_page_field(__fmul_rn(a1, f), 4) << s1);
        x |= __shfl_xor_sync(0xffffffffu, x, 1);
        x |= __shfl_xor_sync(0xffffffffu, x, 2);
        if (lane % 4 == 0) {
            ps[(size_t) page*ldw + sp*GGML_LSA_SUB8_W + wd] = x;
        }
    }
    if constexpr (BOX) {
        s_mn[sp][lane] = mn;
        s_mx[sp][lane] = mx;
        __syncthreads();
        if (sp >= GGML_LSA_BOX4_N) {
            return;
        }
        const float2 n0 = s_mn[2*sp][lane], n1 = s_mn[2*sp + 1][lane];
        const float2 m0 = s_mx[2*sp][lane], m1 = s_mx[2*sp + 1][lane];
        const float lo0 = fminf(n0.x, n1.x), lo1 = fminf(n0.y, n1.y);
        const float hi0 = fmaxf(m0.x, m1.x), hi1 = fmaxf(m0.y, m1.y);
        const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(lo0), fabsf(lo1)), fmaxf(fabsf(hi0), fabsf(hi1))));
        unsigned short h = __half_as_ushort(__float2half_ru(fmaxf(__fdiv_rn(amax, 7.0f), 1e-7f)));
        h = h > 0x7bffu ? (unsigned short) 0x7bffu : h;
        while (h < 0x7bffu && __fmul_rn(7.0f, __half2float(__ushort_as_half(h))) < amax) {
            ++h;
        }
        const float sb = __half2float(__ushort_as_half(h));
        uint32_t lw = (ggml_lsa_box_lo(lo0, sb) << s0) | (ggml_lsa_box_lo(lo1, sb) << s1);
        uint32_t hw = (ggml_lsa_box_hi(hi0, sb) << s0) | (ggml_lsa_box_hi(hi1, sb) << s1);
        lw |= __shfl_xor_sync(0xffffffffu, lw, 1);
        lw |= __shfl_xor_sync(0xffffffffu, lw, 2);
        hw |= __shfl_xor_sync(0xffffffffu, hw, 1);
        hw |= __shfl_xor_sync(0xffffffffu, hw, 2);
        uint32_t * pb = ps + (size_t) page*ldw + (FMT == GGML_LSA_PAGE_FMT_HYB ? GGML_LSA_SUB8_N*GGML_LSA_SUB8_W : 0);
        if (lane % 4 == 0) {
            pb[4 + 16*sp + wd]  = lw;
            pb[12 + 16*sp + wd] = hw;
        }
        if (lane == 0) {
            ((unsigned short *) pb)[sp] = h; // little endian: half sp%2 of word sp/2
        } else if (lane == 1 && sp < 2) {
            pb[2 + sp] = 0;
        }
    }
}

// int8 query rows for the sub-page dot: one warp per row (d = 64), same steps as ggml_lsa_page_quant_q (bits 4)
static __global__ void k_lsa_sub8_quant(const float * __restrict__ Q, const float tau, int * __restrict__ q8w,
        float * __restrict__ sf, int * __restrict__ qoff) {
    __shared__ int s8w[GGML_LSA_SUB8_D/4];
    int8_t * s8 = (int8_t *) s8w;
    const int t = blockIdx.x, lane = threadIdx.x;
    const float x0 = Q[(size_t) t*GGML_LSA_SUB8_D + lane];
    const float x1 = Q[(size_t) t*GGML_LSA_SUB8_D + lane + 32];
    const float amax = warp_reduce_max(fmaxf(fabsf(x0), fabsf(x1)));
    const bool  live = amax > 0.0f;
    const float inv  = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    const int y0 = (int) fminf(fmaxf(rintf(__fmul_rn(x0, inv)), -127.0f), 127.0f);
    const int y1 = (int) fminf(fmaxf(rintf(__fmul_rn(x1, inv)), -127.0f), 127.0f);
    s8[lane]      = (int8_t) y0;
    s8[lane + 32] = (int8_t) y1;
    const int qs = warp_reduce_sum(y0 + y1);
    __syncwarp();
    if (lane < GGML_LSA_SUB8_D/4) {
        q8w[t*(GGML_LSA_SUB8_D/4) + lane] = s8w[lane];
    }
    if (lane == 0) {
        sf[t]   = live ? __fmul_rn(__fmul_rn(__fdiv_rn(amax, 127.0f), ggml_lsa_page_unit(4)), tau) : 0.0f;
        qoff[t] = ggml_lsa_page_off(4)*qs;
    }
}

void ggml_cuda_lsa_sub8_quant(const float * Q, int T, float tau, int * q8w, float * sf, int * qoff, cudaStream_t stream) {
    k_lsa_sub8_quant<<<T, WARP_SIZE, 0, stream>>>(Q, tau, q8w, sf, qoff);
    CUDA_CHECK(cudaGetLastError());
}

// sub-page scorer: 8 lanes per page (lane & 7 = sub-page, two 16-byte loads), 4 pages per warp, best sub-page by
// shuffle max; query rows from ggml_cuda_lsa_sub8_quant
#define LSA_S8_THREADS 128
static __global__ void __launch_bounds__(LSA_S8_THREADS) k_lsa_sub8_score(
        const uint4 * __restrict__ ps, const int ld4, const int * __restrict__ q8w, const float * __restrict__ sf,
        const int * __restrict__ qoff, const int T, float * __restrict__ out, const int nbs) {
    __shared__ int sq[LSA_PS_ROWS][GGML_LSA_SUB8_D/4];
    const int t0 = blockIdx.y*LSA_PS_ROWS;
    const int nr = min(LSA_PS_ROWS, T - t0);
    for (int i = threadIdx.x; i < nr*(GGML_LSA_SUB8_D/4); i += LSA_S8_THREADS) {
        sq[i/(GGML_LSA_SUB8_D/4)][i%(GGML_LSA_SUB8_D/4)] = q8w[t0*(GGML_LSA_SUB8_D/4) + i];
    }
    __syncthreads();
    const int lane = threadIdx.x % WARP_SIZE;
    const int b    = blockIdx.x*(LSA_S8_THREADS/8) + threadIdx.x/8;
    const int s    = lane & 7;
    uint4 a = make_uint4(0, 0, 0, 0), c = a;
    if (b < nbs) {
        a = ps[(size_t) b*ld4 + 2*s];
        c = ps[(size_t) b*ld4 + 2*s + 1];
    }
    const uint32_t u[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
    for (int r = 0; r < nr; ++r) {
        int acc = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = ggml_cuda_dp4a((int) (u[j] & 0x0F0F0F0Fu),        sq[r][2*j],     acc);
            acc = ggml_cuda_dp4a((int) ((u[j] >> 4) & 0x0F0F0F0Fu), sq[r][2*j + 1], acc);
        }
        acc = max(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
        acc = max(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
        acc = max(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
        if (s == 0 && b < nbs) {
            out[(size_t) (t0 + r)*nbs + b] = __fmul_rn((float) (acc - qoff[t0 + r]), sf[t0 + r]);
        }
    }
}

// box scorer: 4 lanes per page (lane & 3 = sub-page: its fp16 scale, lo and hi as 2 + 2 16-byte loads), 16 pages per
// CTA. ub = sum(q8 > 0 ? q8*hi : q8*lo) from dp4a of the query split by sign, mid = sum(q8*(lo + hi)) from one dp4a of
// the summed nibbles (<= 30 per byte); best sub-page by shuffle max. MID: c1 = page mid (hybrid: only the ub)
#define LSA_BX_THREADS 64
template <bool MID>
static __global__ void __launch_bounds__(LSA_BX_THREADS) k_lsa_box4_score(
        const uint4 * __restrict__ ps, const int ld4, const int * __restrict__ q8w, const float * __restrict__ sf,
        const int * __restrict__ qoff, const int T, float * __restrict__ c0, float * __restrict__ c1, const int nbs) {
    constexpr int QW = GGML_LSA_SUB8_D/4;
    __shared__ int sq[LSA_PS_ROWS][QW];
    __shared__ int sp[LSA_PS_ROWS][QW];
    __shared__ int sn[LSA_PS_ROWS][QW];
    const int t0 = blockIdx.y*LSA_PS_ROWS;
    const int nr = min(LSA_PS_ROWS, T - t0);
    for (int i = threadIdx.x; i < nr*QW; i += LSA_BX_THREADS) {
        const uint32_t w = (uint32_t) q8w[t0*QW + i];
        uint32_t p = 0, n = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = (w >> (8*k)) & 0xffu;
            if (x < 0x80u) {
                p |= x << (8*k);
            } else {
                n |= x << (8*k);
            }
        }
        sq[i/QW][i%QW] = (int) w;
        sp[i/QW][i%QW] = (int) p;
        sn[i/QW][i%QW] = (int) n;
    }
    __syncthreads();
    const int lane = threadIdx.x % WARP_SIZE;
    const int b    = blockIdx.x*(LSA_BX_THREADS/4) + threadIdx.x/4;
    const int s    = lane & 3;
    uint4 l0 = make_uint4(0, 0, 0, 0), l1 = l0, h0 = l0, h1 = l0;
    uint32_t hw = 0;
    if (b < nbs) {
        const uint4 * p = ps + (size_t) b*ld4;
        hw = ((const uint32_t *) p)[s/2];
        l0 = p[1 + 4*s];
        l1 = p[2 + 4*s];
        h0 = p[3 + 4*s];
        h1 = p[4 + 4*s];
    }
    const float sb = __half2float(__ushort_as_half((unsigned short) (hw >> (16*(s & 1)))));
    const uint32_t lo[8] = { l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w };
    const uint32_t hi[8] = { h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w };
    for (int r = 0; r < nr; ++r) {
        int au = 0, am = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ll = (int) (lo[j] & 0x0F0F0F0Fu), lh = (int) ((lo[j] >> 4) & 0x0F0F0F0Fu);
            const int hl = (int) (hi[j] & 0x0F0F0F0Fu), hh = (int) ((hi[j] >> 4) & 0x0F0F0F0Fu);
            au = ggml_cuda_dp4a(hl, sp[r][2*j],     au);
            au = ggml_cuda_dp4a(hh, sp[r][2*j + 1], au);
            au = ggml_cuda_dp4a(ll, sn[r][2*j],     au);
            au = ggml_cuda_dp4a(lh, sn[r][2*j + 1], au);
            if constexpr (MID) {
                am = ggml_cuda_dp4a(ll + hl, sq[r][2*j],     am);
                am = ggml_cuda_dp4a(lh + hh, sq[r][2*j + 1], am);
            }
        }
        const float f  = sf[t0 + r];
        const int   qo = qoff[t0 + r];
        float u = __fmul_rn(__fmul_rn((float) (au - qo), sb), __fmul_rn(f, 4.0f));
        u = fmaxf(u, __shfl_xor_sync(0xffffffffu, u, 1));
        u = fmaxf(u, __shfl_xor_sync(0xffffffffu, u, 2));
        float m = 0.0f;
        if constexpr (MID) {
            m = __fmul_rn(__fmul_rn((float) (am - 2*qo), sb), __fmul_rn(f, 2.0f));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        }
        if (s == 0 && b < nbs) {
            c0[(size_t) (t0 + r)*nbs + b] = u;
            if constexpr (MID) {
                c1[(size_t) (t0 + r)*nbs + b] = m;
            }
        }
    }
}

// CTA sum of one value per thread in the order of ggml_lsa_z_tree: xor shuffles give lane 0 of each warp the same pairs,
// then every warp reduces the warp sums the same way and takes its lane 0
static __device__ __forceinline__ float lsa_z_sum(float v, float * s_w) {
    static_assert(GGML_LSA_Z_LANES == WARP_SIZE*WARP_SIZE, "z sum order");
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        s_w[threadIdx.x / WARP_SIZE] = v;
    }
    __syncthreads();
    v = s_w[threadIdx.x % WARP_SIZE];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    v = __shfl_sync(0xffffffffu, v, 0);
    __syncthreads();
    return v;
}

#define LSA_Z_REG 8 // pages per thread held in registers: nbs <= LSA_Z_REG*GGML_LSA_Z_LANES reads a and b once

// channel values of the pages c + threadIdx.x + i*GGML_LSA_Z_LANES (sum: the row sums in order); returns the mask of
// the pages below nbs that are eligible for row t (or any row; cp == nullptr: every page)
static __device__ __forceinline__ uint32_t lsa_z_load(const float * __restrict__ a, const float * __restrict__ b,
        const int nbs, const int r0, const int r1, const bool sum, const int c, const float * __restrict__ cp, const int cps,
        const float * __restrict__ qp, const int B, const int win, const int snk, float (&xa)[LSA_Z_REG],
        float (&xb)[LSA_Z_REG]) {
    float pc[LSA_Z_REG];
    uint32_t in = 0;
#pragma unroll
    for (int i = 0; i < LSA_Z_REG; ++i) {
        const int p = c + threadIdx.x + i*GGML_LSA_Z_LANES;
        xa[i] = 0.0f;
        xb[i] = 0.0f;
        pc[i] = cp != nullptr && p < nbs ? cp[(size_t) p*cps] : 0.0f;
        in   |= p < nbs ? 1u << i : 0u;
    }
    uint32_t el = cp == nullptr ? in : 0u;
    for (int r = r0; r < r1; ++r) {
        const float * ar = a + (size_t) r*nbs;
        const float * br = b + (size_t) r*nbs;
        const float   q  = cp != nullptr ? qp[r] : 0.0f;
#pragma unroll
        for (int i = 0; i < LSA_Z_REG; ++i) {
            const int p = c + threadIdx.x + i*GGML_LSA_Z_LANES;
            if (p < nbs) {
                xa[i] = sum ? __fadd_rn(xa[i], ar[p]) : ar[p];
                xb[i] = sum ? __fadd_rn(xb[i], br[p]) : br[p];
                if (cp != nullptr && ggml_lsa_page_elig(pc[i], q, B, win, snk)) {
                    el |= 1u << i;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < LSA_Z_REG; ++i) {
        if (!isfinite(xa[i]) || !isfinite(xb[i])) {
            el &= ~(1u << i); // ggml_lsa_zmax_ref: non-finite pages stay out of the statistics
        }
    }
    return el;
}

// z-max fusion of the two channels (ggml_lsa_zmax_ref): one CTA per row, or one over the row sums (sum); thread l is
// lane l of the fixed sum order. Up to LSA_Z_REG*GGML_LSA_Z_LANES pages stay in registers across the three passes,
// more are read again per pass in chunks of that size (same per-lane page order)
static __global__ void __launch_bounds__(GGML_LSA_Z_LANES) k_lsa_zmax(const float * __restrict__ a,
        const float * __restrict__ b, const int nbs, const int T, const float * __restrict__ cp, const int cps,
        const float * __restrict__ qp, const int B, const int win, const int snk, const bool sum, float * __restrict__ out) {
    constexpr int CH = LSA_Z_REG*GGML_LSA_Z_LANES;
    __shared__ float s_w[GGML_LSA_Z_LANES/WARP_SIZE];
    __shared__ int   s_c[GGML_LSA_Z_LANES/WARP_SIZE];
    const int  t   = blockIdx.x;
    const int  r0  = sum ? 0 : t, r1 = sum ? T : t + 1;
    const bool one = nbs <= CH;
    float xa[LSA_Z_REG], xb[LSA_Z_REG];
    uint32_t el = 0;
    if (one) {
        el = lsa_z_load(a, b, nbs, r0, r1, sum, 0, cp, cps, qp, B, win, snk, xa, xb);
    }
    float pa = 0.0f, pb = 0.0f;
    int cnt = 0;
    for (int c = 0; c < nbs; c += CH) {
        if (!one) {
            el = lsa_z_load(a, b, nbs, r0, r1, sum, c, cp, cps, qp, B, win, snk, xa, xb);
        }
#pragma unroll
        for (int i = 0; i < LSA_Z_REG; ++i) {
            if (el & (1u << i)) {
                pa = __fadd_rn(pa, xa[i]);
                pb = __fadd_rn(pb, xb[i]);
                ++cnt;
            }
        }
    }
    cnt = warp_reduce_sum(cnt);
    if (threadIdx.x % WARP_SIZE == 0) {
        s_c[threadIdx.x / WARP_SIZE] = cnt;
    }
    __syncthreads();
    cnt = warp_reduce_sum(s_c[threadIdx.x % WARP_SIZE]);
    const float n  = (float) cnt;
    const float ta = lsa_z_sum(pa, s_w);
    const float tb = lsa_z_sum(pb, s_w);
    const float ma = cnt ? __fdiv_rn(ta, n) : 0.0f;
    const float mb = cnt ? __fdiv_rn(tb, n) : 0.0f;
    pa = 0.0f;
    pb = 0.0f;
    for (int c = 0; c < nbs; c += CH) {
        if (!one) {
            el = lsa_z_load(a, b, nbs, r0, r1, sum, c, cp, cps, qp, B, win, snk, xa, xb);
        }
#pragma unroll
        for (int i = 0; i < LSA_Z_REG; ++i) {
            if (el & (1u << i)) {
                const float da = __fsub_rn(xa[i], ma), db = __fsub_rn(xb[i], mb);
                pa = __fmaf_rn(da, da, pa);
                pb = __fmaf_rn(db, db, pb);
            }
        }
    }
    const float va = lsa_z_sum(pa, s_w);
    const float vb = lsa_z_sum(pb, s_w);
    const float ia = __fdiv_rn(1.0f, __fadd_rn(cnt ? __fsqrt_rn(__fdiv_rn(va, n)) : 0.0f, 1e-12f));
    const float ib = __fdiv_rn(1.0f, __fadd_rn(cnt ? __fsqrt_rn(__fdiv_rn(vb, n)) : 0.0f, 1e-12f));
    for (int c = 0; c < nbs; c += CH) {
        if (!one) {
            lsa_z_load(a, b, nbs, r0, r1, sum, c, nullptr, 0, nullptr, 0, 0, 0, xa, xb);
        }
#pragma unroll
        for (int i = 0; i < LSA_Z_REG; ++i) {
            const int p = c + threadIdx.x + i*GGML_LSA_Z_LANES;
            if (p < nbs) {
                const float za = isfinite(xa[i]) ? __fmul_rn(__fsub_rn(xa[i], ma), ia) : -INFINITY;
                const float zb = isfinite(xb[i]) ? __fmul_rn(__fsub_rn(xb[i], mb), ib) : -INFINITY;
                out[(size_t) t*nbs + p] = __fadd_rn(fmaxf(za, zb), 0.0f);
                for (int r = 1; sum && r < T; ++r) {
                    out[(size_t) r*nbs + p] = 0.0f;
                }
            }
        }
    }
}

template <int bits, int D>
static __device__ __forceinline__ uint32_t lsa_page_word(const uint4 (&v)[D*bits/128], const int j) {
    const uint4 & x = v[j/4];
    return j%4 == 0 ? x.x : j%4 == 1 ? x.y : j%4 == 2 ? x.z : x.w;
}

template <int bits, int D>
static __global__ void __launch_bounds__(LSA_PS_THREADS) k_lsa_page_score(
        const uint4 * __restrict__ ps, const int ld4, const float * __restrict__ Q, const int T, const float tau,
        float * __restrict__ out, const int nbs) {
    constexpr int N4  = D*bits/128; // uint4 loads per page
    constexpr int QW  = D/4;        // int8x4 query words per row
    constexpr int MUL = bits == 2 ? 2 : 1;
    constexpr int OFF = bits == 2 ? 3 : bits == 4 ? 8 : 0;
    __shared__ int   sq[LSA_PS_ROWS][QW];
    __shared__ float sf[LSA_PS_ROWS];
    __shared__ int   sc[LSA_PS_ROWS];

    const int t0 = blockIdx.y*LSA_PS_ROWS;
    const int nr = min(LSA_PS_ROWS, T - t0);
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    for (int r = warp; r < nr; r += LSA_PS_THREADS/WARP_SIZE) {
        const float * q = Q + (size_t) (t0 + r)*D;
        float x[D/WARP_SIZE];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < D/WARP_SIZE; ++k) {
            x[k] = q[lane + WARP_SIZE*k];
            amax = fmaxf(amax, fabsf(x[k]));
        }
        amax = warp_reduce_max(amax);
        const bool  live = amax > 0.0f;
        const float inv  = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        int8_t * s8 = (int8_t *) sq[r];
        int qsum = 0;
#pragma unroll
        for (int k = 0; k < D/WARP_SIZE; ++k) {
            const float y  = fminf(fmaxf(rintf(__fmul_rn(x[k], inv)), -127.0f), 127.0f);
            const int   iy = (int) y;
            s8[lane + WARP_SIZE*k] = (int8_t) iy;
            qsum += iy;
        }
        qsum = warp_reduce_sum(qsum);
        if (lane == 0) {
            sf[r] = live ? __fmul_rn(__fmul_rn(__fdiv_rn(amax, 127.0f), ggml_lsa_page_unit(bits)), tau) : 0.0f;
            sc[r] = OFF*qsum;
        }
    }
    __syncthreads();

    const int b = blockIdx.x*LSA_PS_THREADS + threadIdx.x;
    if (b >= nbs) {
        return;
    }
    uint4 v[N4];
#pragma unroll
    for (int j = 0; j < N4; ++j) {
        v[j] = ps[(size_t) b*ld4 + j];
    }
    for (int r = 0; r < nr; ++r) {
        const int * qr = sq[r];
        int acc = 0;
#pragma unroll
        for (int g = 0; g < D/16; ++g) {
            if constexpr (bits == 2) {
                const uint32_t u = lsa_page_word<bits, D>(v, g);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc = ggml_cuda_dp4a((int) ((u >> (2*m)) & 0x03030303u), qr[4*g + m], acc);
                }
            } else if constexpr (bits == 4) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t u = lsa_page_word<bits, D>(v, 2*g + j);
                    acc = ggml_cuda_dp4a((int) (u & 0x0F0F0F0Fu),        qr[4*g + 2*j],     acc);
                    acc = ggml_cuda_dp4a((int) ((u >> 4) & 0x0F0F0F0Fu), qr[4*g + 2*j + 1], acc);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc = ggml_cuda_dp4a((int) lsa_page_word<bits, D>(v, 4*g + j), qr[4*g + j], acc);
                }
            }
        }
        out[(size_t) (t0 + r)*nbs + b] = __fmul_rn((float) (MUL*acc - sc[r]), sf[r]);
    }
}

static int lsa_page_bits(const ggml_tensor * op) {
    return ggml_get_op_params_i32(op, GGML_LSA_PAGE_P_BITS);
}

// sub-page summary format (param GGML_LSA_PAGE_P_SUB): GGML_LSA_SUB8_N, GGML_LSA_PAGE_FMT_BOX4, GGML_LSA_PAGE_FMT_HYB; 0 = page centroids
static int lsa_page_fmt(const ggml_tensor * op) {
    const int fmt = ggml_get_op_params_i32(op, GGML_LSA_PAGE_P_SUB);
    return ggml_lsa_sub_words(fmt) > 0 ? fmt : 0;
}

bool ggml_cuda_lsa_page_supported(const ggml_tensor * op) {
    const int mode = ggml_get_op_params_i32(op, 5);
    const int bits = lsa_page_bits(op);
    const bool write = mode == GGML_LSA_PAGE_MODE_WRITE;
    const int  fmt   = lsa_page_fmt(op);
    const bool sub8  = fmt != 0;
    const ggml_tensor * ps = write ? op : op->src[5];
    const ggml_tensor * a  = op->src[0];
    if (!ps || !a || ps->type != GGML_TYPE_I32 || ps->nb[0] != 4 || ps->nb[1] % 16 != 0) {
        return false;
    }
    const int64_t d = a->ne[0];
    if (sub8) {
        if (d != GGML_LSA_SUB8_D || bits != 4 || ps->ne[0] != ggml_lsa_sub_words(fmt) ||
                ggml_get_op_params_i32(op, 0) != GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS) {
            return false;
        }
    } else if ((d != 64 && d != 128 && d != 256) || !ggml_lsa_page_dim_ok(d, bits) || ps->ne[0] != ggml_lsa_page_words(d, bits)) {
        return false;
    }
    if (write) {
        const ggml_tensor * ids = op->src[1];
        return ggml_lsa_page_row_type_ok(a->type) && a->nb[0] == ggml_type_size(a->type) &&
            (ids == nullptr || (ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ids->ne[0] <= INT32_MAX)) &&
            ps->ne[1] <= INT32_MAX && ggml_get_op_params_i32(op, 0) >= 1;
    }
    if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || op->type != GGML_TYPE_F32 || op->ne[0] > ps->ne[1] ||
            (a->ne[1] + LSA_PS_ROWS - 1)/LSA_PS_ROWS > 65535 || ps->nb[1]/16 > INT32_MAX) {
        return false;
    }
    if (mode == GGML_LSA_PAGE_MODE_SCORE) {
        // box formats: optional cell / query positions (src 1 / 2) restrict the z statistics to the eligible pages
        const ggml_tensor * cp = op->src[1];
        const ggml_tensor * qp = op->src[2];
        return op->ne[1] == a->ne[1] && (cp == nullptr) == (qp == nullptr) && (cp == nullptr || (ggml_lsa_sub_box(fmt) &&
            cp->type == GGML_TYPE_F32 && qp->type == GGML_TYPE_F32 && ggml_is_contiguous(cp) && ggml_is_contiguous(qp) &&
            (ggml_nelements(cp) == op->ne[0] || ggml_nelements(cp) > (op->ne[0] - 1)*ggml_get_op_params_i32(op, 0)) &&
            ggml_nelements(qp) >= a->ne[1]));
    }
    const bool sel_in = op->src[1] && op->src[2] && op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 &&
        op->src[4] == nullptr;
    if (mode == GGML_LSA_PAGE_MODE_RERANK) {
        const ggml_tensor * k = op->src[6];
        const ggml_tensor * m = op->src[3];
        return sub8 && sel_in && k && ggml_cuda_lsa_q8_lse_ok(k, GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS) &&
            k->ne[1] >= op->ne[0]*GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS && ggml_get_op_params_i32(op, 4) != 2 &&
            (m == nullptr || ((m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32) && m->nb[0] == ggml_type_size(m->type) &&
                m->ne[0] >= op->ne[0]*GGML_LSA_SUB8_N*GGML_LSA_SUB8_ROWS && m->ne[1] >= a->ne[1]));
    }
    // page-summary select: the regular select inputs, no mask or gate
    return mode == 2 && sel_in && op->src[3] == nullptr;
}

template <int D, ggml_type type>
static void lsa_pw_launch(const ggml_tensor * a, const int32_t * ids, int n, int B, int npages, uint32_t * ps, int ldw,
        int bits, float f, cudaStream_t stream) {
    const int rb = (int) ggml_row_size(a->type, D);
    const size_t stage = (size_t) B*rb;
    if (type == GGML_TYPE_Q8_0 && stage <= 40*1024) {
        k_lsa_page_write<D, type, true><<<n, LSA_PW_THREADS, stage, stream>>>((const char *) a->data, a->nb[1], rb, B, ids,
            npages, ps, ldw, bits, f);
    } else {
        k_lsa_page_write<D, type, false><<<n, LSA_PW_THREADS, 0, stream>>>((const char *) a->data, a->nb[1], rb, B, ids,
            npages, ps, ldw, bits, f);
    }
}

template <int D>
static void lsa_pw_launch_type(const ggml_tensor * a, const int32_t * ids, int n, int B, int npages, uint32_t * ps, int ldw,
        int bits, float f, cudaStream_t stream) {
    switch (a->type) {
        case GGML_TYPE_F32:  lsa_pw_launch<D, GGML_TYPE_F32>(a, ids, n, B, npages, ps, ldw, bits, f, stream);  break;
        case GGML_TYPE_F16:  lsa_pw_launch<D, GGML_TYPE_F16>(a, ids, n, B, npages, ps, ldw, bits, f, stream);  break;
        case GGML_TYPE_Q8_0: lsa_pw_launch<D, GGML_TYPE_Q8_0>(a, ids, n, B, npages, ps, ldw, bits, f, stream); break;
        default:             lsa_pw_launch<D, GGML_TYPE_Q4_0>(a, ids, n, B, npages, ps, ldw, bits, f, stream); break;
    }
}

void ggml_cuda_lsa_page_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_lsa_page_supported(dst));
    const ggml_tensor * a   = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const int bits = lsa_page_bits(dst);
    const int B    = ggml_get_op_params_i32(dst, 0);
    const int n    = ids ? (int) ids->ne[0] : ggml_get_op_params_i32(dst, GGML_LSA_PAGE_P_NFULL);
    if (n <= 0) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    const int npages = (int) dst->ne[1];
    const int ldw    = (int) (dst->nb[1]/4);
    const int32_t * id = ids ? (const int32_t *) ids->data : nullptr;
    uint32_t * ps = (uint32_t *) dst->data;
    if (const int fmt = lsa_page_fmt(dst)) {
        const int rb = (int) ggml_row_size(a->type, GGML_LSA_SUB8_D);
        const size_t stage = (size_t) B*rb;
#define LSA_SW(TY, ST, F) k_lsa_sub_write<TY, ST, F><<<n, GGML_LSA_SUB8_N*WARP_SIZE, ST ? stage : 0, stream>>>( \
            (const char *) a->data, a->nb[1], rb, id, npages, ps, ldw)
#define LSA_SW_TYPES(F) \
        switch (a->type) { \
            case GGML_TYPE_F32:  LSA_SW(GGML_TYPE_F32, false, F);  break; \
            case GGML_TYPE_F16:  LSA_SW(GGML_TYPE_F16, false, F);  break; \
            case GGML_TYPE_Q8_0: LSA_SW(GGML_TYPE_Q8_0, true, F);  break; \
            default:             LSA_SW(GGML_TYPE_Q4_0, false, F); break; \
        }
        switch (fmt) {
            case GGML_LSA_PAGE_FMT_BOX4: LSA_SW_TYPES(GGML_LSA_PAGE_FMT_BOX4); break;
            case GGML_LSA_PAGE_FMT_HYB:  LSA_SW_TYPES(GGML_LSA_PAGE_FMT_HYB);  break;
            default:                     LSA_SW_TYPES(GGML_LSA_SUB8_N);        break;
        }
#undef LSA_SW_TYPES
#undef LSA_SW
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const float f = ggml_lsa_page_inv_step(bits)/(float) B;
    switch (a->ne[0]) {
        case 64:  lsa_pw_launch_type<64>(a, id, n, B, npages, ps, ldw, bits, f, stream);  break;
        case 128: lsa_pw_launch_type<128>(a, id, n, B, npages, ps, ldw, bits, f, stream); break;
        default:  lsa_pw_launch_type<256>(a, id, n, B, npages, ps, ldw, bits, f, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_lsa_sub8_score(const uint32_t * ps, int ldw, const lsa_sub8_q & q, int T, float * out, int nbs,
        cudaStream_t stream) {
    GGML_ASSERT(((uintptr_t) ps) % 16 == 0 && ldw % 4 == 0);
    const dim3 grid((nbs + LSA_S8_THREADS/8 - 1)/(LSA_S8_THREADS/8), (T + LSA_PS_ROWS - 1)/LSA_PS_ROWS);
    k_lsa_sub8_score<<<grid, LSA_S8_THREADS, 0, stream>>>((const uint4 *) ps, ldw/4, q.q8w, q.sf, q.qoff, T, out, nbs);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_lsa_page_score(ggml_backend_cuda_context & ctx, const ggml_tensor * op, float * out) {
    GGML_ASSERT(ggml_cuda_lsa_page_supported(op));
    const ggml_tensor * a  = op->src[0];
    const ggml_tensor * ps = op->src[5];
    const int nbs  = (int) op->ne[0];
    const int T    = (int) a->ne[1];
    const int bits = lsa_page_bits(op);
    const float tau = ggml_get_op_params_f32(op, 6);
    GGML_ASSERT(((uintptr_t) ps->data) % 16 == 0);
    cudaStream_t stream = ctx.stream();
    if (const int fmt = lsa_page_fmt(op)) {
        ggml_cuda_pool_alloc<int>   q8w(ctx.pool(), (size_t) T*(GGML_LSA_SUB8_D/4));
        ggml_cuda_pool_alloc<float> sf(ctx.pool(), T);
        ggml_cuda_pool_alloc<int>   qoff(ctx.pool(), T);
        ggml_cuda_lsa_sub8_quant((const float *) a->data, T, tau, q8w.get(), sf.get(), qoff.get(), stream);
        const lsa_sub8_q q = { q8w.get(), sf.get(), qoff.get() };
        if (fmt == GGML_LSA_SUB8_N) {
            ggml_cuda_lsa_sub8_score((const uint32_t *) ps->data, (int) (ps->nb[1]/4), q, T, out, nbs, stream);
            return;
        }
        ggml_cuda_lsa_box_score(ctx, op, q, out);
        return;
    }
    const int ld4 = (int) (ps->nb[1]/16);
    const dim3 grid((nbs + LSA_PS_THREADS - 1)/LSA_PS_THREADS, (T + LSA_PS_ROWS - 1)/LSA_PS_ROWS);
#define LSA_PS_LAUNCH(BITS, D) k_lsa_page_score<BITS, D><<<grid, LSA_PS_THREADS, 0, stream>>>( \
        (const uint4 *) ps->data, ld4, (const float *) a->data, T, tau, out, nbs)
#define LSA_PS_DIMS(BITS) \
    switch (a->ne[0]) { \
        case 64:  LSA_PS_LAUNCH(BITS, 64);  break; \
        case 128: LSA_PS_LAUNCH(BITS, 128); break; \
        default:  LSA_PS_LAUNCH(BITS, 256); break; \
    }
    switch (bits) {
        case 2:  LSA_PS_DIMS(2); break;
        case 4:  LSA_PS_DIMS(4); break;
        default: LSA_PS_DIMS(8); break;
    }
#undef LSA_PS_DIMS
#undef LSA_PS_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_lsa_box_score(ggml_backend_cuda_context & ctx, const ggml_tensor * op, const lsa_sub8_q & q, float * out) {
    const ggml_tensor * a  = op->src[0];
    const ggml_tensor * ps = op->src[5];
    const int fmt  = lsa_page_fmt(op);
    const int nbs  = (int) op->ne[0];
    const int T    = (int) a->ne[1];
    const int ld4  = (int) (ps->nb[1]/16);
    const int mode = ggml_get_op_params_i32(op, 5);
    GGML_ASSERT(ggml_lsa_sub_box(fmt) && ((uintptr_t) ps->data) % 16 == 0);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> ch(ctx.pool(), 2*(size_t) nbs*T);
    float * c0 = ch.get();
    float * c1 = ch.get() + (size_t) nbs*T;
    const uint4 * p4 = (const uint4 *) ps->data;
    const dim3 grid((nbs + LSA_BX_THREADS/4 - 1)/(LSA_BX_THREADS/4), (T + LSA_PS_ROWS - 1)/LSA_PS_ROWS);
    if (fmt == GGML_LSA_PAGE_FMT_BOX4) {
        k_lsa_box4_score<true><<<grid, LSA_BX_THREADS, 0, stream>>>(p4, ld4, q.q8w, q.sf, q.qoff, T, c0, c1, nbs);
    } else {
        k_lsa_box4_score<false><<<grid, LSA_BX_THREADS, 0, stream>>>(p4 + GGML_LSA_SUB8_N*GGML_LSA_SUB8_W/4, ld4, q.q8w,
            q.sf, q.qoff, T, c0, nullptr, nbs);
        CUDA_CHECK(cudaGetLastError());
        const dim3 g8((nbs + LSA_S8_THREADS/8 - 1)/(LSA_S8_THREADS/8), (T + LSA_PS_ROWS - 1)/LSA_PS_ROWS);
        k_lsa_sub8_score<<<g8, LSA_S8_THREADS, 0, stream>>>(p4, ld4, q.q8w, q.sf, q.qoff, T, c1, nbs);
    }
    CUDA_CHECK(cudaGetLastError());
    // select / rerank: eligibility and shared mode of the op; score: eligibility only with positions given, shared
    // mode 0 or 1 (param 4, ggml_lsa_sub_score)
    const bool  el  = mode != GGML_LSA_PAGE_MODE_SCORE || (op->src[1] && op->src[2]);
    const int   shr = ggml_get_op_params_i32(op, 4);
    const int   B   = ggml_get_op_params_i32(op, 0);
    const float * cp = el ? (const float *) op->src[1]->data : nullptr;
    const float * qp = el ? (const float *) op->src[2]->data : nullptr;
    const int cps = el && ggml_nelements(op->src[1]) == nbs ? 1 : B;
    const bool sum = shr == 1 && T > 1;
    k_lsa_zmax<<<sum ? 1 : T, GGML_LSA_Z_LANES, 0, stream>>>(c0, c1, nbs, T, cp, cps, qp, B, ggml_get_op_params_i32(op, 1),
        ggml_get_op_params_i32(op, 2), sum, out);
    CUDA_CHECK(cudaGetLastError());
}
