#pragma once
// Prompt attention for F16 K and V on Ampere (compute capability 8.6) with Q K^T in int8: half the tensor-core time of the F16 products of
// amp-fa-kernel.cuh, on every card. P V stays in F16.
//
// Numbers: amp_fa8_rows makes the 8-bit rows first. Q and K are multiplied by the same Hadamard matrix, which leaves the products alone and spreads
// values that stick out, then every row gets one scale. The means are taken off before, so the rows are shorter and the scales finer:
// q k = (q - mq)(k - mk) + mq (k - mk) + q mk. The second term is exact, one number per key and head (k_bias), the last one is the same for all
// keys of a query and the softmax drops it.
//
// Order: two groups of 4 warps take turns on the tensor cores, each scheduler holds one warp of each group. A turn is P V of the last key tile, then
// Q K^T of the next one; the softmax in between has the whole turn of the other group. (In the order of the F16 kernel it has only the Q K^T of the
// other group, which is too short in int8 with 64 or 128 keys in a tile.) The last products of a turn are issued after the token has gone.
// Both groups read the same tiles. Group 1 is the last reader: when its 4 warps are through, it copies the tiles for the turn after the next one over
// those it has read, so a copy has the time of two turns.

#include "amp-fa-kernel.cuh"

namespace amp_fa {

template <int D> struct smem8 { // rows padded so that the rows of one ldmatrix fall into different banks
    static constexpr int q_row = D + 16, k_row = D + 16, v_row = 2*D + 16;
    static constexpr int k = ROWS*q_row, k_slot = KEYS<D>*k_row, v = k + 2*k_slot, v_slot = KEYS<D>*v_row, bytes = v + 2*v_slot;
};

static __device__ __forceinline__ void mma(int (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) { // 32 pairs of 8-bit values
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct acc_i { int x[4]; };

// SUMS: 0 = P V with F32 sums, 1 = with F16 sums within a key tile and F32 sums over the tiles
template <int D, int SUMS>
__launch_bounds__(NT, 1) static __global__ void amp_fa8_prompt(const amp_fa_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using M = smem8<D>;
    constexpr int   BN = KEYS<D>, NS = D/32;
    constexpr float L2E = 1.4426950408889634f;
    constexpr float PS  = SUMS ? 0.0f : 15.0f; // P is stored times 2^PS; F16 sums of a tile stay finite for |V| up to 65504/KEYS
    extern __shared__ __align__(16) char mem[];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32, grp = warp/(NW/2), gtid = tid % GT;
    const int g = lane/4, t = lane%4, r8 = lane%8, m4 = lane/8;
    const int qt = blockIdx.x, h = blockIdx.y, hkv = h/a.gqa, q0 = qt*ROWS;
    const uint8_t * fl = a.flags + (size_t) qt*a.n_ktiles;
    const uint32_t s0 = sp(mem);

    // one group copies a tile: thread and copy i take row r + i*(GT/pieces of a row), 16 bytes
    constexpr int kp = D/16, vp = D/8, kstep = GT/kp, vstep = GT/vp;
    auto load_k = [&](const int j, const int slot) {
        const int r = gtid/kp;
        const uint32_t to = s0 + M::k + slot*M::k_slot + r*M::k_row + 16*(gtid % kp);
        const uint64_t p  = (uint64_t) (a.K + hkv*a.k_nb2 + (int64_t) (j*BN + r)*D + 16*(gtid % kp));
        cp16<0*kstep*M::k_row>(to, p);
        cp16<1*kstep*M::k_row>(to, p + 1*kstep*D);
        cp16<2*kstep*M::k_row>(to, p + 2*kstep*D);
        cp16<3*kstep*M::k_row>(to, p + 3*kstep*D);
    };
    auto load_v = [&](const int j, const int slot) {
        const int r = gtid/vp;
        const uint32_t to = s0 + M::v + slot*M::v_slot + r*M::v_row + 16*(gtid % vp), nb = (uint32_t) a.v_nb1;
        const uint64_t p  = mad(j*BN + r, nb, (uint64_t) a.V + hkv*a.v_nb2 + 16*(gtid % vp));
        cp16<0*vstep*M::v_row>(to, p);
        cp16<1*vstep*M::v_row>(to, mad(1*vstep, nb, p));
        cp16<2*vstep*M::v_row>(to, mad(2*vstep, nb, p));
        cp16<3*vstep*M::v_row>(to, mad(3*vstep, nb, p));
        cp16<4*vstep*M::v_row>(to, mad(4*vstep, nb, p));
        cp16<5*vstep*M::v_row>(to, mad(5*vstep, nb, p));
        cp16<6*vstep*M::v_row>(to, mad(6*vstep, nb, p));
        cp16<7*vstep*M::v_row>(to, mad(7*vstep, nb, p));
    };
    const int k_end = (int) ((int64_t) (blockIdx.z + 1)*a.n_ktiles/a.segs);
    auto next = [&](int j, int & f) { // the next tile with a visible cell, -1 at the end
        if (j < 0) {
            return -1;
        }
        for (++j; j < k_end; ++j) {
            f = fl[j];
            if (f) {
                return j;
            }
        }
        return -1;
    };

    int f0 = 0, f1 = 0, f2 = 0, j = -1, j1 = -1, j2 = -1; // this tile and the next two
    for (int i = (int) ((int64_t) blockIdx.z*a.n_ktiles/a.segs); i < k_end; ++i) {
        f0 = fl[i];
        if (f0) {
            j = i;
            break;
        }
    }
    j1 = next(j, f1);
    j2 = next(j1, f2);
    if (grp == 0) {
        if (j  >= 0) { load_k(j,  0); }
        if (j1 >= 0) { load_k(j1, 1); }
    } else {
        if (j  >= 0) { load_v(j,  0); }
        if (j1 >= 0) { load_v(j1, 1); }
    }
    cp_commit();
    const int q = q0 + warp*16 + g;
    const float * qs = a.q_scale + (int64_t) h*a.n_q + q;
    const float sq0 = q < a.n_q ? qs[0] : 0.0f, sq1 = q + 8 < a.n_q ? qs[8] : 0.0f; // scales of rows g and g + 8
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
        const int row = warp*16 + r;
        const char * qr = a.Q + ((int64_t) h*a.n_q + q0 + row)*D;
        const bool ok = q0 + row < a.n_q;
        if constexpr (D == 256) {
            uint2 x = make_uint2(0u, 0u);
            if (ok) {
                x = ((const uint2 *) qr)[lane];
            }
            ((uint2 *) (mem + row*M::q_row))[lane] = x;
        } else if (lane < D/4) {
            uint32_t x = 0;
            if (ok) {
                x = ((const uint32_t *) qr)[lane];
            }
            ((uint32_t *) (mem + row*M::q_row))[lane] = x;
        }
    }
    cp_wait<0>();
    __syncthreads();

    const uint32_t qa = s0 + (warp*16 + r8 + (m4 & 1)*8)*M::q_row + (m4 >> 1)*16;  // rows by matrix: 0-7, 8-15, bytes 0-15 / 16-31
    const uint32_t kl = s0 + M::k + (r8 + (m4 >> 1)*8)*M::k_row + (m4 & 1)*16;     // keys 0-7 (bytes 0-15, 16-31), keys 8-15
    const uint32_t vl = s0 + M::v + (r8 + (m4 & 1)*8)*M::v_row + (m4 >> 1)*16;     // keys 0-7, 8-15 of values 0-7, then of 8-15

    float O[D/8][4];
#pragma unroll
    for (int i = 0; i < D/8; ++i) {
        O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f; // rows g and g + 8: running maximum, this lane's part of the sum
    uint32_t P[BN/16][4];
#pragma unroll
    for (int i = 0; i < BN/16; ++i) {
        P[i][0] = P[i][1] = P[i][2] = P[i][3] = 0;
    }
    // The branches around the products are always taken: they keep the assembler from moving products over the token
    auto take = [&]() { bar_sync(TOK + grp, NT); };
    auto pass = [&]() { bar_arrive(TOK + 1 - grp, NT); };
    if (grp == 1) {
        bar_arrive(TOK, NT);
    }

    int n = 0; // turn: Q K^T of tile n of the list in slot n % 2, P V of tile n - 1
    bool more = j >= 0, pv = false;
    while (more) {
        const bool qk = j >= 0;
        const uint32_t ka = kl + (n & 1)*M::k_slot, va = vl + (1 - (n & 1))*M::v_slot;
        float2 sk[BN/8], bk[BN/8]; // scales and bias of this lane's keys
        if (qk) {
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
                sk[i] = ((const float2 *) (a.k_scale + (int64_t) hkv*a.n_kv + j*BN + i*8))[t];
                bk[i] = ((const float2 *) (a.k_bias  + (int64_t) h*a.n_kv   + j*BN + i*8))[t];
            }
        }
        if (grp == 1) {
            cp_wait<0>(); // the tiles of the next turn, for group 0
        }
        take();
        if (pv) {
            acc<true> T[SUMS ? D/8 : 1];
#pragma unroll
            for (int i = 0; i < (SUMS ? D/8 : 1); ++i) {
                T[i].x[0] = T[i].x[1] = 0;
            }
            uint32_t B[4];
#pragma unroll
            for (int k = 0; k < BN/16; ++k) {
#pragma unroll
                for (int d = 0; d < D/16; ++d) {
                    ldm_t(B, va + k*16*M::v_row + d*32);
                    if constexpr (SUMS) {
                        mma(T[2*d + 0].x, P[k], B[0], B[1]);
                        mma(T[2*d + 1].x, P[k], B[2], B[3]);
                    } else {
                        mma(O[2*d + 0], P[k], B[0], B[1]);
                        mma(O[2*d + 1], P[k], B[2], B[3]);
                    }
                }
            }
            if constexpr (SUMS != 0) {
#pragma unroll
                for (int i = 0; i < D/8; ++i) {
                    const float2 u = unpack(T[i].x[0]), w = unpack(T[i].x[1]);
                    O[i][0] += u.x;
                    O[i][1] += u.y;
                    O[i][2] += w.x;
                    O[i][3] += w.y;
                }
            }
        }
        acc_i Q[BN/8];
#pragma unroll
        for (int i = 0; i < BN/8; ++i) {
            Q[i].x[0] = Q[i].x[1] = Q[i].x[2] = Q[i].x[3] = 0;
        }
        uint32_t EA[E2][4], EB[E2][4];
        if (qk) {
            uint32_t A[4], B[4]; // the last pairs of products are issued after the token, their fragments are loaded before it
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                ldm(A, qa + s*32);
#pragma unroll
                for (int k = 0; k < BN/16; ++k) {
                    const int e = s*(BN/16) + k - (NS*(BN/16) - E2);
                    if (e >= 0) {
                        ldm(EB[e], ka + k*16*M::k_row + s*32);
#pragma unroll
                        for (int x = 0; x < 4; ++x) {
                            EA[e][x] = A[x];
                        }
                        continue;
                    }
                    ldm(B, ka + k*16*M::k_row + s*32);
                    mma(Q[2*k + 0].x, A, B[0], B[1]);
                    mma(Q[2*k + 1].x, A, B[2], B[3]);
                }
            }
        }
        if (a.n_kv > 0) {
            pass();
        }
        if (qk) {
#pragma unroll
            for (int e = 0; e < E2; ++e) {
                const int k = (NS*(BN/16) - E2 + e) % (BN/16);
                mma(Q[2*k + 0].x, EA[e], EB[e][0], EB[e][1]);
                mma(Q[2*k + 1].x, EA[e], EB[e][2], EB[e][3]);
            }
        }
        if (grp == 1 && qk) { // K tile n + 2 over n, V tile n + 1 over n - 1
            bar_sync(READ, GT);
            if (j2 >= 0) {
                load_k(j2, n & 1);
            }
            if (j1 >= 0 && n > 0) {
                load_v(j1, (n + 1) & 1);
            }
            cp_commit();
        }
        if (qk) {
            float C[BN/8][4];
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
                C[i][0] = (float) Q[i].x[0]*(sq0*sk[i].x) + bk[i].x;
                C[i][1] = (float) Q[i].x[1]*(sq0*sk[i].y) + bk[i].y;
                C[i][2] = (float) Q[i].x[2]*(sq1*sk[i].x) + bk[i].x;
                C[i][3] = (float) Q[i].x[3]*(sq1*sk[i].y) + bk[i].y;
            }
            if (f0 == 2) {
#pragma unroll
                for (int i = 0; i < BN/8; ++i) {
                    const int k = j*BN + i*8 + 2*t;
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        float2 x = make_float2(0.0f, 0.0f);
                        if (q + 8*u < a.n_q) {
                            const uint32_t w = *(const uint32_t *) (a.mask + (int64_t) (q + 8*u)*a.mask_stride + k);
                            x = unpack(w);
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
                const float x0 = m0 == -INFINITY ? 0.0f : ex2(m0 - n0), x1 = m1 == -INFINITY ? 0.0f : ex2(m1 - n1);
                m0 = n0;
                m1 = n1;
                l0 *= x0;
                l1 *= x1;
#pragma unroll
                for (int i = 0; i < D/8; ++i) {
                    O[i][0] *= x0;
                    O[i][1] *= x0;
                    O[i][2] *= x1;
                    O[i][3] *= x1;
                }
            }
            const float z0 = m0 == -INFINITY ? 0.0f : PS - m0, z1 = m1 == -INFINITY ? 0.0f : PS - m1;
#pragma unroll
            for (int i = 0; i < BN/8; ++i) {
                const float p0 = ex2(C[i][0] + z0), p1 = ex2(C[i][1] + z0), p2 = ex2(C[i][2] + z1), p3 = ex2(C[i][3] + z1);
                l0 += p0 + p1;
                l1 += p2 + p3;
                P[i/2][(i%2)*2 + 0] = pack(p0, p1);
                P[i/2][(i%2)*2 + 1] = pack(p2, p3);
            }
        }
        more = qk; // one more turn for the last P V
        pv   = qk;
        j  = j1;
        f0 = f1;
        j1 = j2;
        f1 = f2;
        j2 = next(j2, f2);
        ++n;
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
    const float i0 = !whole ? 1.0f : l0 > 0.0f ? 1.0f/l0 : 0.0f, i1 = !whole ? 1.0f : l1 > 0.0f ? 1.0f/l1 : 0.0f;
    const int heads = gridDim.y;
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

// 8-bit rows: (x - mean) times the Hadamard matrix / sqrt(D), one scale per row (written times mul). One warp per row, a lane holds D/32
// neighbours. Rows of K: bias = (x - mean) times the mean query of each of the gqa heads that read them, times mul_bias
template <int D, typename T>
static __global__ void amp_fa8_rows(const char * in, const int64_t nb1, const int64_t nb2, const float * mean, const float mul, int8_t * out, float * scale, const int n, const int heads,
        const float * mean_q, const int gqa, const float mul_bias, float * bias) {
    constexpr int N = D/32;
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (i >= (int64_t) n*heads) {
        return;
    }
    const int h = (int) (i / n), lane = threadIdx.x;
    const T * x = (const T *) (in + h*nb2 + (i % n)*nb1) + lane*N;
    const float * mu = mean ? mean + h*D + lane*N : nullptr;
    float v[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        v[k] = (float) x[k];
    }
    if (mu) {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            v[k] -= mu[k];
        }
    }
    if (mean_q) {
        for (int g = 0; g < gqa; ++g) {
            const float * mq = mean_q + (h*gqa + g)*D + lane*N;
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < N; ++k) {
                t += v[k]*mq[k];
            }
#pragma unroll
            for (int b = 1; b < 32; b *= 2) {
                t += __shfl_xor_sync(0xFFFFFFFFu, t, b);
            }
            if (lane == 0) {
                bias[(int64_t) (h*gqa + g)*n + i % n] = t*mul_bias;
            }
        }
    }
#pragma unroll
    for (int b = 1; b < N; b *= 2) {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            if (!(k & b)) {
                const float p = v[k], q = v[k | b];
                v[k]     = p + q;
                v[k | b] = p - q;
            }
        }
    }
#pragma unroll
    for (int b = 1; b < 32; b *= 2) {
        const float sign = lane & b ? -1.0f : 1.0f;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            v[k] = __shfl_xor_sync(0xFFFFFFFFu, v[k], b) + sign*v[k];
        }
    }
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        m = fmaxf(m, fabsf(v[k]));
    }
#pragma unroll
    for (int b = 1; b < 32; b *= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, b));
    }
    const float inv = m > 0.0f ? 127.0f/m : 0.0f;
    int8_t * o = out + i*D + lane*N;
    uint32_t w[N/4 > 0 ? N/4 : 1] = {};
#pragma unroll
    for (int k = 0; k < N; ++k) {
        w[k/4] |= ((uint32_t) __float2int_rn(v[k]*inv) & 0xFFu) << (8*(k%4));
    }
    if constexpr (N == 2) {
        *(uint16_t *) o = (uint16_t) w[0];
    } else if constexpr (N == 4) {
        *(uint32_t *) o = w[0];
    } else {
        *(uint2 *) o = make_uint2(w[0], w[1]);
    }
    if (lane == 0) {
        scale[i] = m/127.0f*mul/sqrtf((float) D);
    }
}

// mean of up to 2048 rows of K or Q, spread over all n, per head (block) and value. Any vector would be right, the mean makes the rows short
template <int D, typename T>
static __global__ void amp_fa8_mean(const char * in, const int64_t nb1, const int64_t nb2, float * mean, const int n_rows) {
    constexpr int R = 256/32; // warps
    extern __shared__ float part[]; // [R][D]
    const int step = max(1, n_rows/2048), n = n_rows/step, lane = threadIdx.x, warp = threadIdx.y;
    float s[D/32] = {};
    for (int c = warp; c < n; c += R) {
        const T * x = (const T *) (in + blockIdx.x*nb2 + (int64_t) c*step*nb1) + lane;
#pragma unroll
        for (int k = 0; k < D/32; ++k) {
            s[k] += (float) x[k*32];
        }
    }
#pragma unroll
    for (int k = 0; k < D/32; ++k) {
        part[warp*D + k*32 + lane] = s[k];
    }
    __syncthreads();
    if (warp < D/32) {
        float t = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            t += part[r*D + warp*32 + lane];
        }
        mean[blockIdx.x*D + warp*32 + lane] = t/n;
    }
}

} // namespace amp_fa
