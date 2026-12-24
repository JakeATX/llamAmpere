#pragma once
// Prompt attention for F16 K and V on Ampere (compute capability 8.6): softmax(scale Q K^T + mask) V for 128 queries of one head per block.
//
// Two groups of 4 warps share one key tile in shared memory. Each scheduler holds one warp of each group, and group 1 trails group 0 by about
// one softmax, so its tensor cores work for one group while the other one runs scalar code. One buffer for K and one for V: group 1 is the
// last reader of both and starts every copy.
//   group 0:  [K full] Q K^T  (K free)  softmax  [V full] P V  (V free)
//   group 1:  Q K^T  wait V (V full)  [K free] load next K  softmax  wait K (K full)  P V  [V free] load next V
// [x] = bar.sync of all 8 warps, (x) = bar.arrive.
//
// Numbers: Q K^T and P V are F16 products with F32 sums (mma.sync m16n8k16). log2(e) and the softmax scale are part of the F16 query, so the
// exponent is one ex2 per value. P is stored times 2^15: that uses the range of F16 (largest 65504), values down to 2^-29 of the row maximum
// stay normal numbers.

#include <cstdint>

struct amp_fa_args {
    const char    * Q;       // F32 [D, n_q, heads]
    const char    * K;       // F16 rows of D values
    const char    * V;
    const uint16_t * mask;   // F16 [n_kv, n_q], values added to the scaled product; not read where the flags say 1
    const uint8_t * flags;   // [n_ktiles, n_qtiles]: 0 = no visible cell, 1 = all visible (mask 0), 2 = read the mask
    float         * dst;     // [D, heads, n_q]
    int64_t         q_nb1, q_nb2, k_nb1, k_nb2, v_nb1, v_nb2;
    int64_t         mask_stride; // values per row
    int64_t         dst_q, dst_h; // floats between queries, between heads
    int             n_q, n_kv, gqa, n_ktiles;
    float           scale;
    int             segs;    // the key tiles of a row are split into this many blocks (blockIdx.z); above 1 the blocks write partial sums
    float         * part;    // [D, heads, n_q, segs]: sums of P V, not divided
    float2        * part_ml; // [heads, n_q, segs]: exponent of the row maximum, sum of P
};

namespace amp_fa {

constexpr int ROWS = 128, NW = 8, NT = NW*32, GT = NT/2;
template <int D> constexpr int KEYS = 8192/D; // per tile: 128 x 64, 64 x 128, 32 x 256

// shared memory: rows padded so that the rows of one ldmatrix fall into different banks
template <int D> struct smem {
    static constexpr int q_row = 2*D + 16, k_row = 2*D + 16;
    static constexpr int k = ROWS*q_row, v = k + KEYS<D>*k_row, bytes = v + KEYS<D>*k_row;
};

static __device__ __forceinline__ uint32_t sp(const void * p) { return (uint32_t) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ void cp16(void * s, const void * g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sp(s)), "l"(g)); }
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
static __device__ __forceinline__ void cp_wait()   { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
static __device__ __forceinline__ void bar_sync(const int id, const int n)   { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
static __device__ __forceinline__ void bar_arrive(const int id, const int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
static __device__ __forceinline__ void ldm(uint32_t (&r)[4], const uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void ldm_t(uint32_t (&r)[4], const uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
static __device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float ex2(const float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ uint32_t pack(const float a, const float b) { const half2 h = __floats2half2_rn(a, b); return *(const uint32_t *) &h; }

enum { K_FULL = 1, K_FREE = 2, V_FULL = 3, V_FREE = 4, START = 5 };

template <int D>
__launch_bounds__(NT, 1) static __global__ void amp_fa_prompt(const amp_fa_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using S = smem<D>;
    constexpr int BN = KEYS<D>;
    constexpr float L2E = 1.4426950408889634f;
    extern __shared__ __align__(16) char mem[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32, grp = warp/(NW/2), gtid = tid % GT;
    const int g = lane/4, t = lane%4, r8 = lane%8, m4 = lane/8;
    const int qt = blockIdx.x, h = blockIdx.y, hkv = h/a.gqa, q0 = qt*ROWS;
    const char * Kh = a.K + hkv*a.k_nb2, * Vh = a.V + hkv*a.v_nb2;
    const uint8_t * fl = a.flags + (size_t) qt*a.n_ktiles;
    char * const Kt = mem + S::k, * const Vt = mem + S::v;

    auto load = [&](char * tile, const char * src, const int64_t nb1, const int j, const int i0, const int n) {
        constexpr int per_row = 2*D/16;
        for (int i = i0; i < BN*per_row; i += n) {
            cp16(tile + (i/per_row)*S::k_row + (i%per_row)*16, src + ((int64_t) j*BN + i/per_row)*nb1 + (i%per_row)*16);
        }
    };
    const int k_end = (int) ((int64_t) (blockIdx.z + 1)*a.n_ktiles/a.segs);
    auto next = [&](int j) {
        for (++j; j < k_end; ++j) {
            if (fl[j]) {
                return j;
            }
        }
        return -1;
    };

    int j = next((int) ((int64_t) blockIdx.z*a.n_ktiles/a.segs) - 1);
    if (j >= 0) {
        load(Kt, Kh, a.k_nb1, j, tid, NT);
        load(Vt, Vh, a.v_nb1, j, tid, NT);
    }
    cp_commit();
    { // queries to F16, times scale log2(e)
        const float s = a.scale*L2E;
        for (int r = 0; r < 16; ++r) {
            const int row = warp*16 + r, q = q0 + row;
            const float * qr = (const float *) (a.Q + q*a.q_nb1 + h*a.q_nb2);
            if constexpr (D == 64) {
                float2 x = make_float2(0.0f, 0.0f);
                if (q < a.n_q) {
                    x = ((const float2 *) qr)[lane];
                }
                ((uint32_t *) (mem + row*S::q_row))[lane] = pack(x.x*s, x.y*s);
            } else {
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (q < a.n_q) {
                        x = ((const float4 *) qr)[i*32 + lane];
                    }
                    ((uint2 *) (mem + row*S::q_row))[i*32 + lane] = make_uint2(pack(x.x*s, x.y*s), pack(x.z*s, x.w*s));
                }
            }
        }
    }
    cp_wait();
    __syncthreads();

    const uint32_t qa = sp(mem + (warp*16 + r8 + (m4 & 1)*8)*S::q_row + (m4 >> 1)*16); // rows by matrix: 0-7, 8-15, values 0-7 / 8-15
    const uint32_t ka = sp(Kt + (r8 + (m4 >> 1)*8)*S::k_row + (m4 & 1)*16);           // keys 0-7 (values 0-7, 8-15), keys 8-15
    const uint32_t va = sp(Vt + (r8 + (m4 & 1)*8)*S::k_row + (m4 >> 1)*16);           // keys 0-7, 8-15 of values 0-7, then of 8-15

    float O[D/8][4];
#pragma unroll
    for (int i = 0; i < D/8; ++i) {
        O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f; // rows g and g + 8: running maximum, this lane's part of the sum
    bool first = true;

    while (j >= 0) {
        const int jn = next(j);
        const int flag = fl[j];
        if (grp == 0) {
            if (!first) {
                bar_sync(K_FULL, NT);
            }
        } else if (first) {
            bar_sync(START, NT);
        }

        float C[BN/8][4];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            C[i][0] = C[i][1] = C[i][2] = C[i][3] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < D/16; ++s) {
            uint32_t A[4], B[4];
            ldm(A, qa + s*32);
#pragma unroll
            for (int n = 0; n < BN/16; ++n) {
                ldm(B, ka + n*16*S::k_row + s*32);
                mma(C[2*n + 0], A, B[0], B[1]);
                mma(C[2*n + 1], A, B[2], B[3]);
            }
        }

        if (grp == 0) {
            if (first) {
                bar_arrive(START, NT);
            }
            bar_arrive(K_FREE, NT);
        } else {
            cp_wait();
            bar_arrive(V_FULL, NT);
            bar_sync(K_FREE, NT);
            if (jn >= 0) {
                load(Kt, Kh, a.k_nb1, jn, gtid, GT);
            }
            cp_commit();
        }

        if (flag == 2) {
            const int q = q0 + warp*16 + g;
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
                const int k = j*BN + i*8 + 2*t;
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float2 x = make_float2(0.0f, 0.0f);
                    if (q + 8*u < a.n_q) {
                        const uint32_t w = *(const uint32_t *) (a.mask + (int64_t) (q + 8*u)*a.mask_stride + k);
                        x = __half22float2(*(const half2 *) &w);
                    }
                    C[i][2*u + 0] += x.x*L2E;
                    C[i][2*u + 1] += x.y*L2E;
                }
            }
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
            for (int i = 0; i < D/8; ++i) {
                O[i][0] *= f0;
                O[i][1] *= f0;
                O[i][2] *= f1;
                O[i][3] *= f1;
            }
        }
        const float s0 = m0 == -INFINITY ? 0.0f : 15.0f - m0, s1 = m1 == -INFINITY ? 0.0f : 15.0f - m1;
        uint32_t P[BN/16][4];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            const float p0 = ex2(C[i][0] + s0), p1 = ex2(C[i][1] + s0), p2 = ex2(C[i][2] + s1), p3 = ex2(C[i][3] + s1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            P[i/2][(i%2)*2 + 0] = pack(p0, p1);
            P[i/2][(i%2)*2 + 1] = pack(p2, p3);
        }

        if (grp == 0) {
            bar_sync(V_FULL, NT);
        } else {
            cp_wait();
            if (jn >= 0) {
                bar_arrive(K_FULL, NT);
            }
        }
#pragma unroll
        for (int n = 0; n < BN/16; ++n) {
#pragma unroll
            for (int d = 0; d < D/16; ++d) {
                uint32_t B[4];
                ldm_t(B, va + n*16*S::k_row + d*32);
                mma(O[2*d + 0], P[n], B[0], B[1]);
                mma(O[2*d + 1], P[n], B[2], B[3]);
            }
        }
        if (grp == 0) {
            bar_arrive(V_FREE, NT);
        } else {
            bar_sync(V_FREE, NT);
            if (jn >= 0) {
                load(Vt, Vh, a.v_nb1, jn, gtid, GT);
            }
            cp_commit();
        }
        first = false;
        j = jn;
    }
    cp_wait();

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    const bool whole = a.segs == 1;
    const float i0 = !whole ? 1.0f : l0 > 0.0f ? 1.0f/l0 : 0.0f, i1 = !whole ? 1.0f : l1 > 0.0f ? 1.0f/l1 : 0.0f;
    const int q = q0 + warp*16 + g, heads = gridDim.y;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (q + 8*u < a.n_q) {
            const int64_t pr = ((int64_t) blockIdx.z*a.n_q + q + 8*u)*heads + h; // row of the partial sums
            float * o = (whole ? a.dst + (q + 8*u)*a.dst_q + h*a.dst_h : a.part + pr*D) + 2*t;
            const float f = u ? i1 : i0;
            if (!whole && t == 0) {
                a.part_ml[pr] = make_float2(u ? m1 : m0, u ? l1 : l0);
            }
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                *(float2 *) (o + i*8) = make_float2(O[i][2*u + 0]*f, O[i][2*u + 1]*f);
            }
        }
    }
#endif
}

// rows of partial sums to one result: every part times 2^(its maximum - the largest one), then divided by the sum of P. One warp per (query, head).
template <int D>
static __global__ void amp_fa_merge(const amp_fa_args a, const int heads) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (row >= (int64_t) a.n_q*heads) {
        return;
    }
    float m = -INFINITY, l = 0.0f, o[D/32];
#pragma unroll
    for (int i = 0; i < D/32; ++i) {
        o[i] = 0.0f;
    }
    for (int s = 0; s < a.segs; ++s) {
        m = fmaxf(m, a.part_ml[s*((int64_t) a.n_q*heads) + row].x);
    }
    for (int s = 0; s < a.segs && m > -INFINITY; ++s) {
        const int64_t pr = s*((int64_t) a.n_q*heads) + row;
        const float2 ml = a.part_ml[pr];
        if (ml.x == -INFINITY) {
            continue;
        }
        const float f = exp2f(ml.x - m);
        l += f*ml.y;
#pragma unroll
        for (int i = 0; i < D/32; ++i) {
            o[i] += f*a.part[pr*D + i*32 + threadIdx.x];
        }
    }
    const float f = l > 0.0f ? 1.0f/l : 0.0f;
    float * d = a.dst + (row / heads)*a.dst_q + (row % heads)*a.dst_h + threadIdx.x;
#pragma unroll
    for (int i = 0; i < D/32; ++i) {
        d[i*32] = f*o[i];
    }
}

// one byte per (query tile, key tile) of the mask: 0 = every value -inf, 1 = every value 0, 2 = anything else
template <int BN>
static __global__ void amp_fa_flags(const uint16_t * mask, const int64_t stride, uint8_t * flags, const int n_q, const int n_kv, const int n_ktiles) {
    // block: one query tile (x) and 256 cells (y), a warp takes 16 rows, lane l the 8 cells at 8 l
    const int q0 = blockIdx.x*ROWS, k0 = blockIdx.y*256;
    extern __shared__ uint32_t acc[]; // per key tile: bit 0 = a hidden cell, bit 1 = a visible one, bit 2 = another value
    constexpr int nt = 256/BN;
    if (threadIdx.x < nt && threadIdx.y == 0) {
        acc[threadIdx.x] = 0;
    }
    __syncthreads();
    uint32_t f = 0;
    const int k = k0 + threadIdx.x*8;
    if (k < n_kv) {
        for (int r = 0; r < 16; ++r) {
            const int q = q0 + threadIdx.y*16 + r;
            if (q < n_q) {
                const uint4 x = *(const uint4 *) (mask + (int64_t) q*stride + k);
                const uint32_t a = x.x & x.y & x.z & x.w, o = x.x | x.y | x.z | x.w;
                f |= o == 0 ? 2u : (a == 0xFC00FC00u && o == 0xFC00FC00u) ? 1u : 7u;
            }
        }
    }
    atomicOr(&acc[threadIdx.x*8/BN], f);
    __syncthreads();
    if (threadIdx.x < nt && threadIdx.y == 0) {
        const uint32_t v = acc[threadIdx.x];
        const int kt = k0/BN + threadIdx.x;
        if (kt < n_ktiles) {
            flags[(size_t) blockIdx.x*n_ktiles + kt] = v <= 1u ? 0 : v == 2u ? 1 : 2;
        }
    }
}

} // namespace amp_fa
