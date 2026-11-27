// INKATTN-RAG (fork, D2): SM86 ragged multi-stream GQA-grouped tensor-core decode attention in one node.
//
// Node form (distinct from one-plane GGML_CUDA_INKATTN_MU / GGML_SJKVARN_MU_SPLIT by K->ne[3] > 1):
//   - Q    : F32 [128, T_total, H, 1], stream-major rows (all rows of stream 0, then stream 1, ..., stream S-1)
//   - K, V : F16 or Q8_0 [128, n_kv, Hkv, S], S in 2..8 (row group s attends only K/V plane s)
//   - mask : F16 [>= n_kv, >= T_total, ne32, 1] (H % ne32 == 0)
//   - sinks: optional F32 [H] (src[4]); LSE: optional contiguous F32 [H, T_total, 1] (src[9])
//   - row groups: op_params[12] (ggml_flash_attn_ext_set_row_groups), bit r set iff row r starts a stream
//                 (bit 0 set, no bits >= T_total, S streams, each 1..8 rows, T_total <= 32)
//
// Two single-launch decode paths:
//   1. Fast 4-warp/CTA (4 CTAs/SM, 4.2 KB SMEM): used when max_s(g*rows_s) <= 16 (e.g. rows_s <= 5 at g=3).
//      Equal-row {5,5,5,5} is bit-identical to stock inkattn-fast.cu at the same S and W.
//   2. Paired 8-warp/CTA shared-KV (2 CTAs/SM, 16.7 KB SMEM): used when any stream has g*rows_s > 16 (rows_s 6..8).
//      Streams with 6..8 rows split into 2 balanced groups sharing one K/V read via pair-local bar.sync;
//      streams with 1..5 rows use slot 0 while slot 1 assists K/V loads with zero MMA/softmax/Op-store work.
//
// Switch: GGML_CUDA_INKATTN_RAG=1 (default OFF).

#include "inkattn-rag.cuh"
#include "inkattn-fast.cuh"
#include "ggml-inkrel.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int INKATTN_RAG_D           = 128;
constexpr int INKATTN_RAG_FAST_WARPS  = 4;
constexpr int INKATTN_RAG_PAIRS       = 4;
constexpr int INKATTN_RAG_PAIR_WARPS  = 2 * INKATTN_RAG_PAIRS;
constexpr int INKATTN_RAG_MAX_S       = 8;
constexpr int INKATTN_RAG_MAX_T_PER_S = 8;
constexpr int INKATTN_RAG_MAX_T       = 32;
constexpr int INKATTN_RAG_MAX_PAIRS   = 24;

struct inkattn_rag_fast_params {
    const char * Q; int64_t nbq1, nbq2;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2;
    int ne32;
    int mask_al4;
    int kv_al4;
    int n_kv, g, H, Hkv, S, W;
    uint8_t stream_off[INKATTN_RAG_MAX_S];
    uint8_t stream_len[INKATTN_RAG_MAX_S];
    float scale;
    float  * Op;         // [S][Hkv][W][16][D]
    float2 * Mp;         // [S][Hkv][W][16]
};

struct inkattn_rag_pair {
    uint8_t seq;         // K/V plane index 0..S-1
    uint8_t off0;        // start row in Q/mask for group 0
    uint8_t len0;        // row count for group 0 (1..8)
    uint8_t grp0;        // global group index in Op/Mp
    uint8_t off1;        // start row in Q/mask for group 1
    uint8_t len1;        // row count for group 1 (0..8; 0 = empty partner)
    uint8_t grp1;        // global group index in Op/Mp
    uint8_t pad;
};

struct inkattn_rag_paired_params {
    const char * Q; int64_t nbq1, nbq2;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2;
    int ne32;
    int mask_al4;
    int kv_al4;
    int n_kv, g, H, Hkv, W;
    int n_pairs;
    inkattn_rag_pair pairs[INKATTN_RAG_MAX_PAIRS];
    float scale;
    float  * Op;         // [total_groups][Hkv][W][16][D]
    float2 * Mp;         // [total_groups][Hkv][W][16]
};

struct inkattn_rag_comb_map {
    uint8_t row_grp[INKATTN_RAG_MAX_T];
    uint8_t row_loc[INKATTN_RAG_MAX_T];
};

struct inkattn_rag_plan {
    int S;
    int T_total;
    int max_rows;
    int row_off[INKATTN_RAG_MAX_S];
    int row_cnt[INKATTN_RAG_MAX_S];
};

static __device__ __forceinline__ void inkattn_rag_mma(
        float (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void inkattn_rag_pair_sync(const int pair) {
#ifdef AMPERE_MMA_AVAILABLE
    const int bar = pair + 1;
    asm volatile("bar.sync %0, 64;" :: "r"(bar) : "memory");
#else
    GGML_UNUSED(pair);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t inkattn_rag_h2u(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ uint4 inkattn_rag_ld16(const char * p) {
    return __ldg(reinterpret_cast<const uint4 *>(p));
}

static __device__ __forceinline__ void inkattn_rag_q8x4_to_h2(
        const uint32_t q, const half2 dh, uint32_t & out0, uint32_t & out1) {
    const uint32_t u     = q ^ 0x80808080u;
    const uint32_t magic = 0x64006400u;
    const half2    m1152 = make_half2(1152.0f, 1152.0f);
    const uint32_t p0    = __byte_perm(u, magic, 0x5150);
    const uint32_t p1    = __byte_perm(u, magic, 0x5352);
    const half2    h0    = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&p0), m1152), dh);
    const half2    h1    = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&p1), m1152), dh);
    out0 = *reinterpret_cast<const uint32_t *>(&h0);
    out1 = *reinterpret_cast<const uint32_t *>(&h1);
}

static __device__ __forceinline__ uint4 inkattn_rag_q8_load8_with_d(const char * qptr, const half2 dh, const bool al4) {
    uint32_t q0, q1;
    if (al4 && ((reinterpret_cast<uintptr_t>(qptr) & 3u) == 0u)) {
        q0 = __ldg(reinterpret_cast<const uint32_t *>(qptr + 0));
        q1 = __ldg(reinterpret_cast<const uint32_t *>(qptr + 4));
    } else {
        const unsigned short * qs = reinterpret_cast<const unsigned short *>(qptr);
        const uint32_t s0 = __ldg(qs + 0);
        const uint32_t s1 = __ldg(qs + 1);
        const uint32_t s2 = __ldg(qs + 2);
        const uint32_t s3 = __ldg(qs + 3);
        q0 = s0 | (s1 << 16);
        q1 = s2 | (s3 << 16);
    }
    uint32_t w0, w1, w2, w3;
    inkattn_rag_q8x4_to_h2(q0, dh, w0, w1);
    inkattn_rag_q8x4_to_h2(q1, dh, w2, w3);
    return make_uint4(w0, w1, w2, w3);
}

template <bool q8>
static __device__ __forceinline__ uint4 inkattn_rag_ld8(const char * row, const int dim0, const bool kv_al4) {
    if constexpr (!q8) {
        return inkattn_rag_ld16(row + dim0*sizeof(half));
    } else {
        const char * b = row + (dim0 / 32)*34;
        const half2 dh = __half2half2(__ldg(reinterpret_cast<const half *>(b)));
        return inkattn_rag_q8_load8_with_d(b + 2 + (dim0 & 31), dh, kv_al4);
    }
}

// Fast 4-warp/CTA decode (4 CTAs/SM): all streams satisfy g*rows_s <= 16.
template <bool rows16, bool q8>
static __global__ void __launch_bounds__(INKATTN_RAG_FAST_WARPS*WARP_SIZE, 4)
inkattn_rag_decode_fast(const inkattn_rag_fast_params p) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int D = INKATTN_RAG_D;
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int kvh   = blockIdx.y;
    const int seq   = blockIdx.z;
    const int c     = lane & 3;
    const int ln    = lane >> 2;
    const int t_off = (int) p.stream_off[seq];
    const int R     = p.g * (int) p.stream_len[seq];

    const int r0 = ln;
    const int r1 = ln + 8;

    __shared__ uint4        s_qa[8][32];
    __shared__ const half * s_mrow[16];
    {
        const int s = warp;
        uint32_t q0_r0 = 0, q0_r1 = 0, q0_z0 = 0, q0_z1 = 0;
        uint32_t q1_r0 = 0, q1_r1 = 0, q1_z0 = 0, q1_z1 = 0;

        if (r0 < R) {
            const float * q = reinterpret_cast<const float *>(
                p.Q + (int64_t)(t_off + r0 / p.g)*p.nbq1 + (int64_t)(kvh*p.g + r0 % p.g)*p.nbq2);
            const float4 x0 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c);
            const float4 x1 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c + 4);
            q0_r0 = inkattn_rag_h2u(x0.x*p.scale, x0.y*p.scale);
            q0_z0 = inkattn_rag_h2u(x0.z*p.scale, x0.w*p.scale);
            q1_r0 = inkattn_rag_h2u(x1.x*p.scale, x1.y*p.scale);
            q1_z0 = inkattn_rag_h2u(x1.z*p.scale, x1.w*p.scale);
        }
        if constexpr (rows16) {
            if (r1 < R) {
                const float * q = reinterpret_cast<const float *>(
                    p.Q + (int64_t)(t_off + r1 / p.g)*p.nbq1 + (int64_t)(kvh*p.g + r1 % p.g)*p.nbq2);
                const float4 x0 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c);
                const float4 x1 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c + 4);
                q0_r1 = inkattn_rag_h2u(x0.x*p.scale, x0.y*p.scale);
                q0_z1 = inkattn_rag_h2u(x0.z*p.scale, x0.w*p.scale);
                q1_r1 = inkattn_rag_h2u(x1.x*p.scale, x1.y*p.scale);
                q1_z1 = inkattn_rag_h2u(x1.z*p.scale, x1.w*p.scale);
            }
        }
        s_qa[2*s + 0][lane] = make_uint4(q0_r0, q0_r1, q0_z0, q0_z1);
        s_qa[2*s + 1][lane] = make_uint4(q1_r0, q1_r1, q1_z0, q1_z1);

        if (threadIdx.x < 16) {
            const int rr = (int)threadIdx.x < R ? (int)threadIdx.x : R - 1;
            const int hh = kvh*p.g + rr % p.g;
            const int tq = t_off + rr / p.g;
            s_mrow[threadIdx.x] = reinterpret_cast<const half *>(
                p.M + (int64_t)(hh % p.ne32)*p.nbm2 + (int64_t)tq*p.nbm1);
        }
    }
    __syncthreads();

    const int wi = blockIdx.x*INKATTN_RAG_FAST_WARPS + warp;
    if (wi >= p.W) {
        return;
    }

    const char * Kh = p.K + (int64_t)seq*p.nbk3 + (int64_t)kvh*p.nbk2;
    const char * Vh = p.V + (int64_t)seq*p.nbv3 + (int64_t)kvh*p.nbv2;

    const int NT = (p.n_kv + 15) / 16;

    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
    float sm0 = 0.0f,      sm1 = 0.0f;

    const bool kv_al4 = p.kv_al4 != 0;

    for (int t = wi; t < NT; t += p.W) {
        const int  k0   = 16*t;
        const bool full = k0 + 16 <= p.n_kv;

        const half * mrow0 = s_mrow[r0];
        const half * mrow1 = rows16 ? s_mrow[r1] : mrow0;
        float2 mk00, mk10, mk01, mk11;
        const int key_m0 = k0 + 2*c;
        const int key_m1 = k0 + 8 + 2*c;
        if (full && p.mask_al4) {
            mk00 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow0 + key_m0)));
            mk10 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow0 + key_m1)));
            if constexpr (rows16) {
                mk01 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow1 + key_m0)));
                mk11 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow1 + key_m1)));
            } else {
                mk01 = make_float2(-INFINITY, -INFINITY);
                mk11 = make_float2(-INFINITY, -INFINITY);
            }
        } else {
            mk00.x = key_m0 + 0 < p.n_kv ? __half2float(__ldg(mrow0 + key_m0 + 0)) : -INFINITY;
            mk00.y = key_m0 + 1 < p.n_kv ? __half2float(__ldg(mrow0 + key_m0 + 1)) : -INFINITY;
            mk10.x = key_m1 + 0 < p.n_kv ? __half2float(__ldg(mrow0 + key_m1 + 0)) : -INFINITY;
            mk10.y = key_m1 + 1 < p.n_kv ? __half2float(__ldg(mrow0 + key_m1 + 1)) : -INFINITY;
            if constexpr (rows16) {
                mk01.x = key_m0 + 0 < p.n_kv ? __half2float(__ldg(mrow1 + key_m0 + 0)) : -INFINITY;
                mk01.y = key_m0 + 1 < p.n_kv ? __half2float(__ldg(mrow1 + key_m0 + 1)) : -INFINITY;
                mk11.x = key_m1 + 0 < p.n_kv ? __half2float(__ldg(mrow1 + key_m1 + 0)) : -INFINITY;
                mk11.y = key_m1 + 1 < p.n_kv ? __half2float(__ldg(mrow1 + key_m1 + 1)) : -INFINITY;
            } else {
                mk01 = make_float2(-INFINITY, -INFINITY);
                mk11 = make_float2(-INFINITY, -INFINITY);
            }
        }

        bool any_live = (mk00.x != -INFINITY) | (mk00.y != -INFINITY) | (mk10.x != -INFINITY) | (mk10.y != -INFINITY);
        if constexpr (rows16) {
            any_live |= (mk01.x != -INFINITY) | (mk01.y != -INFINITY) | (mk11.x != -INFINITY) | (mk11.y != -INFINITY);
        }
        if (!__any_sync(0xFFFFFFFF, any_live)) {
            continue;
        }

        float S0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float S1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int key_k0 = (k0 + ln     < p.n_kv) ? (k0 + ln)     : (p.n_kv - 1);
        const int key_k1 = (k0 + 8 + ln < p.n_kv) ? (k0 + 8 + ln) : (p.n_kv - 1);
        const char * Krow0 = Kh + (int64_t)key_k0*p.nbk1;
        const char * Krow1 = Kh + (int64_t)key_k1*p.nbk1;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 kk0 = inkattn_rag_ld8<q8>(Krow0, 32*s + 8*c, kv_al4);
            const uint4 kk1 = inkattn_rag_ld8<q8>(Krow1, 32*s + 8*c, kv_al4);
            const uint4 qa0 = s_qa[2*s + 0][lane];
            const uint4 qa1 = s_qa[2*s + 1][lane];
            inkattn_rag_mma(S0, qa0.x, qa0.y, qa0.z, qa0.w, kk0.x, kk0.y);
            inkattn_rag_mma(S0, qa1.x, qa1.y, qa1.z, qa1.w, kk0.z, kk0.w);
            inkattn_rag_mma(S1, qa0.x, qa0.y, qa0.z, qa0.w, kk1.x, kk1.y);
            inkattn_rag_mma(S1, qa1.x, qa1.y, qa1.z, qa1.w, kk1.z, kk1.w);
        }

        S0[0] += mk00.x; S0[1] += mk00.y;
        S1[0] += mk10.x; S1[1] += mk10.y;
        if constexpr (rows16) {
            S0[2] += mk01.x; S0[3] += mk01.y;
            S1[2] += mk11.x; S1[3] += mk11.y;
        }

        float m0 = fmaxf(fmaxf(S0[0], S0[1]), fmaxf(S1[0], S1[1]));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFF, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFF, m0, 2));
        const float mn0 = fmaxf(mx0, m0);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0;

        float mn1 = -INFINITY, mu1 = 0.0f;
        if constexpr (rows16) {
            float m1 = fmaxf(fmaxf(S0[2], S0[3]), fmaxf(S1[2], S1[3]));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFF, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFF, m1, 2));
            mn1 = fmaxf(mx1, m1);
            mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        }

        const bool chg = (mn0 != mx0) || (rows16 && mn1 != mx1);
        if (__any_sync(0xFFFFFFFF, chg)) {
            const float a0 = __expf(mx0 - mu0);
            mx0 = mn0;
            sm0 *= a0;
            if constexpr (rows16) {
                const float a1 = __expf(mx1 - mu1);
                mx1 = mn1;
                sm1 *= a1;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O[j][0] *= a0; O[j][1] *= a0;
                    O[j][2] *= a1; O[j][3] *= a1;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O[j][0] *= a0; O[j][1] *= a0;
                }
            }
        }

        S0[0] = __expf(S0[0] - mu0); S0[1] = __expf(S0[1] - mu0);
        S1[0] = __expf(S1[0] - mu0); S1[1] = __expf(S1[1] - mu0);
        sm0 += (S0[0] + S0[1] + S1[0] + S1[1]);
        if constexpr (rows16) {
            S0[2] = __expf(S0[2] - mu1); S0[3] = __expf(S0[3] - mu1);
            S1[2] = __expf(S1[2] - mu1); S1[3] = __expf(S1[3] - mu1);
            sm1 += (S0[2] + S0[3] + S1[2] + S1[3]);
        }

        const uint32_t pa0 = inkattn_rag_h2u(S0[0], S0[1]);
        const uint32_t pa1 = rows16 ? inkattn_rag_h2u(S0[2], S0[3]) : 0u;
        const uint32_t pa2 = inkattn_rag_h2u(S1[0], S1[1]);
        const uint32_t pa3 = rows16 ? inkattn_rag_h2u(S1[2], S1[3]) : 0u;

        const int kv0 = (k0 + 2*c + 0 < p.n_kv) ? (k0 + 2*c + 0) : (p.n_kv - 1);
        const int kv1 = (k0 + 2*c + 1 < p.n_kv) ? (k0 + 2*c + 1) : (p.n_kv - 1);
        const int kv2 = (k0 + 2*c + 8 < p.n_kv) ? (k0 + 2*c + 8) : (p.n_kv - 1);
        const int kv3 = (k0 + 2*c + 9 < p.n_kv) ? (k0 + 2*c + 9) : (p.n_kv - 1);
        const char * Vrow0 = Vh + (int64_t)kv0*p.nbv1;
        const char * Vrow1 = Vh + (int64_t)kv1*p.nbv1;
        const char * Vrow2 = Vh + (int64_t)kv2*p.nbv1;
        const char * Vrow3 = Vh + (int64_t)kv3*p.nbv1;

        half2 vd0, vd1, vd2, vd3;
        const int v_blk_off = (16*ln / 32)*34;
        const int v_in_blk  = (16*ln) & 31;
        if constexpr (q8) {
            vd0 = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow0 + v_blk_off)));
            vd1 = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow1 + v_blk_off)));
            vd2 = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow2 + v_blk_off)));
            vd3 = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow3 + v_blk_off)));
        }

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint4 vr0, vr1, vr2, vr3;
            if constexpr (!q8) {
                const int dv = (16*ln + 8*u)*(int)sizeof(half);
                vr0 = inkattn_rag_ld16(Vrow0 + dv);
                vr1 = inkattn_rag_ld16(Vrow1 + dv);
                vr2 = inkattn_rag_ld16(Vrow2 + dv);
                vr3 = inkattn_rag_ld16(Vrow3 + dv);
            } else {
                const int qoff = v_blk_off + 2 + v_in_blk + 8*u;
                vr0 = inkattn_rag_q8_load8_with_d(Vrow0 + qoff, vd0, kv_al4);
                vr1 = inkattn_rag_q8_load8_with_d(Vrow1 + qoff, vd1, kv_al4);
                vr2 = inkattn_rag_q8_load8_with_d(Vrow2 + qoff, vd2, kv_al4);
                vr3 = inkattn_rag_q8_load8_with_d(Vrow3 + qoff, vd3, kv_al4);
            }
            const uint32_t * va = reinterpret_cast<const uint32_t *>(&vr0);
            const uint32_t * vb = reinterpret_cast<const uint32_t *>(&vr1);
            const uint32_t * vc = reinterpret_cast<const uint32_t *>(&vr2);
            const uint32_t * vd = reinterpret_cast<const uint32_t *>(&vr3);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int j = 8*u + 2*w;
                inkattn_rag_mma(O[j + 0], pa0, pa1, pa2, pa3, __byte_perm(va[w], vb[w], 0x5410), __byte_perm(vc[w], vd[w], 0x5410));
                inkattn_rag_mma(O[j + 1], pa0, pa1, pa2, pa3, __byte_perm(va[w], vb[w], 0x7632), __byte_perm(vc[w], vd[w], 0x7632));
            }
        }
    }

    sm0 += __shfl_xor_sync(0xFFFFFFFF, sm0, 1);
    sm0 += __shfl_xor_sync(0xFFFFFFFF, sm0, 2);
    if constexpr (rows16) {
        sm1 += __shfl_xor_sync(0xFFFFFFFF, sm1, 1);
        sm1 += __shfl_xor_sync(0xFFFFFFFF, sm1, 2);
    }

    const int64_t base = ((int64_t)(seq*p.Hkv + kvh)*p.W + wi)*16;

    if (r0 < R) {
        if (c == 0) {
            p.Mp[base + r0] = make_float2(mx0, sm0);
        }
        if (mx0 != -INFINITY) {
            float * o = p.Op + (base + r0)*D;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4*k;
                *reinterpret_cast<float4 *>(o + 32*c + j)      = make_float4(O[j+0][0], O[j+1][0], O[j+2][0], O[j+3][0]);
                *reinterpret_cast<float4 *>(o + 32*c + 16 + j) = make_float4(O[j+0][1], O[j+1][1], O[j+2][1], O[j+3][1]);
            }
        }
    }
    if constexpr (rows16) {
        if (r1 < R) {
            if (c == 0) {
                p.Mp[base + r1] = make_float2(mx1, sm1);
            }
            if (mx1 != -INFINITY) {
                float * o = p.Op + (base + r1)*D;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = 4*k;
                    *reinterpret_cast<float4 *>(o + 32*c + j)      = make_float4(O[j+0][2], O[j+1][2], O[j+2][2], O[j+3][2]);
                    *reinterpret_cast<float4 *>(o + 32*c + 16 + j) = make_float4(O[j+0][3], O[j+1][3], O[j+2][3], O[j+3][3]);
                }
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// Paired 8-warp/CTA shared-KV decode (2 CTAs/SM): handles mixed streams up to 8 rows/stream (single K/V read per stream).
template <bool q8>
static __global__ void __launch_bounds__(INKATTN_RAG_PAIR_WARPS*WARP_SIZE, 2)
inkattn_rag_decode_paired(const inkattn_rag_paired_params p) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int D = INKATTN_RAG_D;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int pair = warp & 3;
    const int slot = warp >> 2;
    const int c    = lane & 3;
    const int ln   = lane >> 2;

    const int kvh = blockIdx.y;
    const inkattn_rag_pair pd = p.pairs[blockIdx.z];
    const int seq = (int) pd.seq;
    const int t0  = (int) pd.off0;
    const int R0  = p.g * (int) pd.len0;
    const int t1  = (int) pd.off1;
    const int R1  = p.g * (int) pd.len1;

    const int my_t   = slot == 0 ? t0 : t1;
    const int my_R   = slot == 0 ? R0 : R1;
    const int my_grp = slot == 0 ? (int) pd.grp0 : (int) pd.grp1;

    const int r0 = ln;
    const int r1 = ln + 8;

    __shared__ uint4        s_qa[2][8][32];
    __shared__ uint4        s_kv[INKATTN_RAG_PAIRS][4][32];
    __shared__ const half * s_mrow[2][16];
    __shared__ uint32_t     s_live[INKATTN_RAG_PAIRS][2][2];

    {
        const int s = pair;
        uint32_t q0_r0 = 0, q0_r1 = 0, q0_z0 = 0, q0_z1 = 0;
        uint32_t q1_r0 = 0, q1_r1 = 0, q1_z0 = 0, q1_z1 = 0;

        if (r0 < my_R) {
            const float * q = reinterpret_cast<const float *>(
                p.Q + (int64_t)(my_t + r0 / p.g)*p.nbq1 + (int64_t)(kvh*p.g + r0 % p.g)*p.nbq2);
            const float4 x0 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c);
            const float4 x1 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c + 4);
            q0_r0 = inkattn_rag_h2u(x0.x*p.scale, x0.y*p.scale);
            q0_z0 = inkattn_rag_h2u(x0.z*p.scale, x0.w*p.scale);
            q1_r0 = inkattn_rag_h2u(x1.x*p.scale, x1.y*p.scale);
            q1_z0 = inkattn_rag_h2u(x1.z*p.scale, x1.w*p.scale);
        }
        if (r1 < my_R) {
            const float * q = reinterpret_cast<const float *>(
                p.Q + (int64_t)(my_t + r1 / p.g)*p.nbq1 + (int64_t)(kvh*p.g + r1 % p.g)*p.nbq2);
            const float4 x0 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c);
            const float4 x1 = *reinterpret_cast<const float4 *>(q + 32*s + 8*c + 4);
            q0_r1 = inkattn_rag_h2u(x0.x*p.scale, x0.y*p.scale);
            q0_z1 = inkattn_rag_h2u(x0.z*p.scale, x0.w*p.scale);
            q1_r1 = inkattn_rag_h2u(x1.x*p.scale, x1.y*p.scale);
            q1_z1 = inkattn_rag_h2u(x1.z*p.scale, x1.w*p.scale);
        }
        s_qa[slot][2*s + 0][lane] = make_uint4(q0_r0, q0_r1, q0_z0, q0_z1);
        s_qa[slot][2*s + 1][lane] = make_uint4(q1_r0, q1_r1, q1_z0, q1_z1);

        if (threadIdx.x < 32) {
            const int mslot = threadIdx.x >> 4;
            const int mr    = threadIdx.x & 15;
            const int mR    = mslot == 0 ? R0 : R1;
            const int mt    = mslot == 0 ? t0 : t1;
            if (mR > 0) {
                const int rr = mr < mR ? mr : mR - 1;
                const int hh = kvh*p.g + rr % p.g;
                const int tq = mt + rr / p.g;
                s_mrow[mslot][mr] = reinterpret_cast<const half *>(
                    p.M + (int64_t)(hh % p.ne32)*p.nbm2 + (int64_t)tq*p.nbm1);
            } else {
                s_mrow[mslot][mr] = nullptr;
            }
        }
    }
    __syncthreads();

    const int wi = blockIdx.x*INKATTN_RAG_PAIRS + pair;
    if (wi >= p.W) {
        return;
    }

    const char * Kh = p.K + (int64_t)seq*p.nbk3 + (int64_t)kvh*p.nbk2;
    const char * Vh = p.V + (int64_t)seq*p.nbv3 + (int64_t)kvh*p.nbv2;

    const int NT = (p.n_kv + 15) / 16;

    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
    float sm0 = 0.0f,      sm1 = 0.0f;

    const bool kv_al4 = p.kv_al4 != 0;
    int iter = 0;

    for (int t = wi; t < NT; t += p.W, ++iter) {
        const int  k0   = 16*t;
        const bool full = k0 + 16 <= p.n_kv;

        float2 mk00 = make_float2(-INFINITY, -INFINITY);
        float2 mk10 = make_float2(-INFINITY, -INFINITY);
        float2 mk01 = make_float2(-INFINITY, -INFINITY);
        float2 mk11 = make_float2(-INFINITY, -INFINITY);
        bool warp_live = false;

        if (my_R > 0) {
            const half * mrow0 = s_mrow[slot][r0];
            const half * mrow1 = s_mrow[slot][r1];
            const int key_m0 = k0 + 2*c;
            const int key_m1 = k0 + 8 + 2*c;
            if (full && p.mask_al4) {
                mk00 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow0 + key_m0)));
                mk10 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow0 + key_m1)));
                mk01 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow1 + key_m0)));
                mk11 = __half22float2(__ldg(reinterpret_cast<const half2 *>(mrow1 + key_m1)));
            } else {
                mk00.x = key_m0 + 0 < p.n_kv ? __half2float(__ldg(mrow0 + key_m0 + 0)) : -INFINITY;
                mk00.y = key_m0 + 1 < p.n_kv ? __half2float(__ldg(mrow0 + key_m0 + 1)) : -INFINITY;
                mk10.x = key_m1 + 0 < p.n_kv ? __half2float(__ldg(mrow0 + key_m1 + 0)) : -INFINITY;
                mk10.y = key_m1 + 1 < p.n_kv ? __half2float(__ldg(mrow0 + key_m1 + 1)) : -INFINITY;
                mk01.x = key_m0 + 0 < p.n_kv ? __half2float(__ldg(mrow1 + key_m0 + 0)) : -INFINITY;
                mk01.y = key_m0 + 1 < p.n_kv ? __half2float(__ldg(mrow1 + key_m0 + 1)) : -INFINITY;
                mk11.x = key_m1 + 0 < p.n_kv ? __half2float(__ldg(mrow1 + key_m1 + 0)) : -INFINITY;
                mk11.y = key_m1 + 1 < p.n_kv ? __half2float(__ldg(mrow1 + key_m1 + 1)) : -INFINITY;
            }
            const bool any_live =
                (mk00.x != -INFINITY) | (mk00.y != -INFINITY) | (mk10.x != -INFINITY) | (mk10.y != -INFINITY) |
                (mk01.x != -INFINITY) | (mk01.y != -INFINITY) | (mk11.x != -INFINITY) | (mk11.y != -INFINITY);
            warp_live = __any_sync(0xFFFFFFFF, any_live) != 0;
        }

        const int lbuf = iter & 1;
        if (lane == 0) {
            s_live[pair][lbuf][slot] = warp_live ? 1u : 0u;
        }
        inkattn_rag_pair_sync(pair);
        if ((s_live[pair][lbuf][0] | s_live[pair][lbuf][1]) == 0u) {
            continue;
        }

        float S0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float S1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int key_k = (k0 + 8*slot + ln < p.n_kv) ? (k0 + 8*slot + ln) : (p.n_kv - 1);
        const char * Krow = Kh + (int64_t)key_k*p.nbk1;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int sb = (s & 1) * 2;
            const uint4 my_kk = inkattn_rag_ld8<q8>(Krow, 32*s + 8*c, kv_al4);
            s_kv[pair][sb + slot][lane] = my_kk;
            inkattn_rag_pair_sync(pair);
            if (warp_live) {
                const uint4 kk0 = slot == 0 ? my_kk : s_kv[pair][sb + 0][lane];
                const uint4 kk1 = slot == 1 ? my_kk : s_kv[pair][sb + 1][lane];
                const uint4 qa0 = s_qa[slot][2*s + 0][lane];
                const uint4 qa1 = s_qa[slot][2*s + 1][lane];
                inkattn_rag_mma(S0, qa0.x, qa0.y, qa0.z, qa0.w, kk0.x, kk0.y);
                inkattn_rag_mma(S0, qa1.x, qa1.y, qa1.z, qa1.w, kk0.z, kk0.w);
                inkattn_rag_mma(S1, qa0.x, qa0.y, qa0.z, qa0.w, kk1.x, kk1.y);
                inkattn_rag_mma(S1, qa1.x, qa1.y, qa1.z, qa1.w, kk1.z, kk1.w);
            }
        }

        uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
        if (warp_live) {
            S0[0] += mk00.x; S0[1] += mk00.y;
            S1[0] += mk10.x; S1[1] += mk10.y;
            S0[2] += mk01.x; S0[3] += mk01.y;
            S1[2] += mk11.x; S1[3] += mk11.y;

            float m0 = fmaxf(fmaxf(S0[0], S0[1]), fmaxf(S1[0], S1[1]));
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFF, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFF, m0, 2));
            const float mn0 = fmaxf(mx0, m0);
            const float mu0 = mn0 == -INFINITY ? 0.0f : mn0;

            float m1 = fmaxf(fmaxf(S0[2], S0[3]), fmaxf(S1[2], S1[3]));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFF, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFF, m1, 2));
            const float mn1 = fmaxf(mx1, m1);
            const float mu1 = mn1 == -INFINITY ? 0.0f : mn1;

            const bool chg = (mn0 != mx0) || (mn1 != mx1);
            if (__any_sync(0xFFFFFFFF, chg)) {
                const float a0 = __expf(mx0 - mu0);
                const float a1 = __expf(mx1 - mu1);
                mx0 = mn0;
                mx1 = mn1;
                sm0 *= a0;
                sm1 *= a1;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    O[j][0] *= a0; O[j][1] *= a0;
                    O[j][2] *= a1; O[j][3] *= a1;
                }
            }

            S0[0] = __expf(S0[0] - mu0); S0[1] = __expf(S0[1] - mu0);
            S1[0] = __expf(S1[0] - mu0); S1[1] = __expf(S1[1] - mu0);
            sm0 += (S0[0] + S0[1] + S1[0] + S1[1]);

            S0[2] = __expf(S0[2] - mu1); S0[3] = __expf(S0[3] - mu1);
            S1[2] = __expf(S1[2] - mu1); S1[3] = __expf(S1[3] - mu1);
            sm1 += (S0[2] + S0[3] + S1[2] + S1[3]);

            pa0 = inkattn_rag_h2u(S0[0], S0[1]);
            pa1 = inkattn_rag_h2u(S0[2], S0[3]);
            pa2 = inkattn_rag_h2u(S1[0], S1[1]);
            pa3 = inkattn_rag_h2u(S1[2], S1[3]);
        }

        const int kva = (k0 + 8*slot + 2*c + 0 < p.n_kv) ? (k0 + 8*slot + 2*c + 0) : (p.n_kv - 1);
        const int kvb = (k0 + 8*slot + 2*c + 1 < p.n_kv) ? (k0 + 8*slot + 2*c + 1) : (p.n_kv - 1);
        const char * Vrow_a = Vh + (int64_t)kva*p.nbv1;
        const char * Vrow_b = Vh + (int64_t)kvb*p.nbv1;

        half2 vd_a, vd_b;
        const int v_blk_off = (16*ln / 32)*34;
        const int v_in_blk  = (16*ln) & 31;
        if constexpr (q8) {
            vd_a = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow_a + v_blk_off)));
            vd_b = __half2half2(__ldg(reinterpret_cast<const half *>(Vrow_b + v_blk_off)));
        }

        inkattn_rag_pair_sync(pair);

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1) {
                inkattn_rag_pair_sync(pair);
            }
            uint4 my_va, my_vb;
            if constexpr (!q8) {
                const int dv = (16*ln + 8*u)*(int)sizeof(half);
                my_va = inkattn_rag_ld16(Vrow_a + dv);
                my_vb = inkattn_rag_ld16(Vrow_b + dv);
            } else {
                const int qoff = v_blk_off + 2 + v_in_blk + 8*u;
                my_va = inkattn_rag_q8_load8_with_d(Vrow_a + qoff, vd_a, kv_al4);
                my_vb = inkattn_rag_q8_load8_with_d(Vrow_b + qoff, vd_b, kv_al4);
            }
            s_kv[pair][2*slot + 0][lane] = my_va;
            s_kv[pair][2*slot + 1][lane] = my_vb;
            inkattn_rag_pair_sync(pair);

            if (warp_live) {
                const uint4 vr0 = slot == 0 ? my_va : s_kv[pair][0][lane];
                const uint4 vr1 = slot == 0 ? my_vb : s_kv[pair][1][lane];
                const uint4 vr2 = slot == 1 ? my_va : s_kv[pair][2][lane];
                const uint4 vr3 = slot == 1 ? my_vb : s_kv[pair][3][lane];
                const uint32_t * va = reinterpret_cast<const uint32_t *>(&vr0);
                const uint32_t * vb = reinterpret_cast<const uint32_t *>(&vr1);
                const uint32_t * vc = reinterpret_cast<const uint32_t *>(&vr2);
                const uint32_t * vd = reinterpret_cast<const uint32_t *>(&vr3);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int j = 8*u + 2*w;
                    inkattn_rag_mma(O[j + 0], pa0, pa1, pa2, pa3, __byte_perm(va[w], vb[w], 0x5410), __byte_perm(vc[w], vd[w], 0x5410));
                    inkattn_rag_mma(O[j + 1], pa0, pa1, pa2, pa3, __byte_perm(va[w], vb[w], 0x7632), __byte_perm(vc[w], vd[w], 0x7632));
                }
            }
        }
    }

    if (my_R == 0) {
        return;
    }

    sm0 += __shfl_xor_sync(0xFFFFFFFF, sm0, 1);
    sm0 += __shfl_xor_sync(0xFFFFFFFF, sm0, 2);
    sm1 += __shfl_xor_sync(0xFFFFFFFF, sm1, 1);
    sm1 += __shfl_xor_sync(0xFFFFFFFF, sm1, 2);

    const int64_t base = (((int64_t)my_grp*p.Hkv + kvh)*p.W + wi)*16;

    if (r0 < my_R) {
        if (c == 0) {
            p.Mp[base + r0] = make_float2(mx0, sm0);
        }
        if (mx0 != -INFINITY) {
            float * o = p.Op + (base + r0)*D;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4*k;
                *reinterpret_cast<float4 *>(o + 32*c + j)      = make_float4(O[j+0][0], O[j+1][0], O[j+2][0], O[j+3][0]);
                *reinterpret_cast<float4 *>(o + 32*c + 16 + j) = make_float4(O[j+0][1], O[j+1][1], O[j+2][1], O[j+3][1]);
            }
        }
    }
    if (r1 < my_R) {
        if (c == 0) {
            p.Mp[base + r1] = make_float2(mx1, sm1);
        }
        if (mx1 != -INFINITY) {
            float * o = p.Op + (base + r1)*D;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4*k;
                *reinterpret_cast<float4 *>(o + 32*c + j)      = make_float4(O[j+0][2], O[j+1][2], O[j+2][2], O[j+3][2]);
                *reinterpret_cast<float4 *>(o + 32*c + 16 + j) = make_float4(O[j+0][3], O[j+1][3], O[j+2][3], O[j+3][3]);
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(INKATTN_RAG_D, 4)
inkattn_rag_combine(
        const float * __restrict__ Op, const float2 * __restrict__ Mp, const float * __restrict__ sinks,
        char * __restrict__ dst, const int64_t nbd1, const int64_t nbd2,
        float * __restrict__ lse, const inkattn_rag_comb_map cmap,
        const int W, const int g, const int Hkv) {
    constexpr int D = INKATTN_RAG_D;
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int H   = gridDim.x;
    const int tid = threadIdx.x;
    const int kvh = h / g;
    const int grp = (int) cmap.row_grp[t];
    const int r   = (int) cmap.row_loc[t]*g + h % g;

    const int64_t base = (int64_t)(grp*Hkv + kvh)*W*16 + r;

    extern __shared__ float smem_c[];
    float2 * s_mp = reinterpret_cast<float2 *>(smem_c);

    float my_max = -INFINITY;
    for (int w = tid; w < W; w += D) {
        const float2 ms = __ldg(Mp + base + (int64_t)w*16);
        s_mp[w] = ms;
        my_max = fmaxf(my_max, ms.x);
    }
    my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFF, my_max, 1));
    my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFF, my_max, 2));
    my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFF, my_max, 4));
    my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFF, my_max, 8));
    my_max = fmaxf(my_max, __shfl_xor_sync(0xFFFFFFFF, my_max, 16));
    __shared__ float warp_max[4];
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = my_max;
    }
    __syncthreads();
    float M = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));

    float L   = 0.0f;
    float acc = 0.0f;
    if (M != -INFINITY) {
        for (int w = 0; w < W; ++w) {
            const float2 ms = s_mp[w];
            if (ms.x == -INFINITY) {
                continue;
            }
            const float f = __expf(ms.x - M);
            L   += f*ms.y;
            acc += f*__ldg(Op + (base + (int64_t)w*16)*D + tid);
        }
    }
    if (sinks) {
        const float s  = sinks[h];
        const float M2 = fmaxf(M, s);
        const float f  = M == -INFINITY ? 0.0f : __expf(M - M2);
        L   = L*f + __expf(s - M2);
        acc = acc*f;
        M   = M2;
    }
    float * d = reinterpret_cast<float *>(dst + (int64_t)t*nbd2 + (int64_t)h*nbd1);
    d[tid] = L > 0.0f ? acc / L : 0.0f;
    if (lse && tid == 0) {
        lse[(int64_t)t*H + h] = L > 0.0f ? M + logf(L) : -INFINITY;
    }
}

static bool inkattn_rag_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_INKATTN_RAG");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static int inkattn_rag_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

static int inkattn_rag_mode() {
    static const int mode = inkattn_rag_env_int("GGML_CUDA_INKATTN", 1);
    return mode;
}

static bool inkattn_rag_aligned(const void * ptr, const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return (reinterpret_cast<uintptr_t>(ptr) % n) == 0 && a % n == 0 && b % n == 0 && c % n == 0;
}

static bool inkattn_rag_check(const int cc, const ggml_tensor * dst, inkattn_rag_plan * out_plan) {
    if (!inkattn_rag_enabled()) {
        return false;
    }
    const int mode = inkattn_rag_mode();
    if (mode == 0 || !ggml_cuda_inkattn_fast_enabled()) {
        return false;
    }
    if (ggml_flash_attn_ext_is_inkrel(dst)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    // Marker: multi-plane K/V (S in 2..8) with 1-stream Q and 1-stream mask.
    if (Q->ne[3] != 1 || mask->ne[3] != 1 || K->ne[3] != V->ne[3] ||
            K->ne[3] < 2 || K->ne[3] > INKATTN_RAG_MAX_S) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }
    const bool q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || !(q8 || (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16)) ||
            mask->type != GGML_TYPE_F16 || (snk && snk->type != GGML_TYPE_F32)) {
        return false;
    }
    if (Q->ne[0] != INKATTN_RAG_D || K->ne[0] != INKATTN_RAG_D || V->ne[0] != INKATTN_RAG_D ||
            K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] || K->ne[1] < 1 || K->ne[2] < 1 ||
            Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Never touch SJ-KVaRN (src[6]) or other fork extras (src[5..8]).
    for (int i = 5; i <= 8; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    if (dst->src[9] != nullptr && lse == nullptr) {
        return false;
    }
    static const int min_kv = inkattn_rag_env_int("GGML_CUDA_INKATTN_MIN_KV", 0);
    if (lse == nullptr && K->ne[1] < min_kv) {
        return false;
    }
    // Every op param >= 4 must be 0 except op_params[12] (row_groups).
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
        if (i != 12 && ggml_get_op_params_i32(dst, i) != 0) {
            return false;
        }
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }

    const int T_total = (int) Q->ne[1];
    const int H       = (int) Q->ne[2];
    const int Hkv     = (int) K->ne[2];
    const int S       = (int) K->ne[3];
    const int g       = H / Hkv;
    const int n_kv    = (int) K->ne[1];

    if (g < 1 || g > 16 || T_total < S || T_total > INKATTN_RAG_MAX_T) {
        return false;
    }
    const uint32_t groups = ggml_flash_attn_ext_get_row_groups(dst);
    if ((groups & 1u) == 0u) {
        return false;
    }
    if (T_total < 32 && (groups >> T_total) != 0u) {
        return false;
    }
    int starts[INKATTN_RAG_MAX_S + 1];
    int n_starts = 0;
    for (int r = 0; r < T_total; ++r) {
        if ((groups >> r) & 1u) {
            if (n_starts >= INKATTN_RAG_MAX_S) {
                return false;
            }
            starts[n_starts++] = r;
        }
    }
    if (n_starts != S) {
        return false;
    }
    starts[S] = T_total;
    int max_rows = 0;
    for (int s = 0; s < S; ++s) {
        const int cnt = starts[s + 1] - starts[s];
        if (cnt < 1 || cnt > INKATTN_RAG_MAX_T_PER_S) {
            return false;
        }
        max_rows = std::max(max_rows, cnt);
    }

    if (mask->ne[0] < n_kv || mask->ne[1] < T_total || H % mask->ne[2] != 0) {
        return false;
    }
    if (!(mask->ne[2] > 1 || (lse != nullptr && mode >= 2) || mode >= 3)) {
        return false;
    }
    if (!inkattn_rag_aligned(Q->data, Q->nb[1], Q->nb[2], Q->nb[3], 16) || Q->nb[0] != sizeof(float) ||
            !inkattn_rag_aligned(K->data, K->nb[1], K->nb[2], K->nb[3], q8 ? 2 : 16) || K->nb[0] != ggml_type_size(K->type) ||
            !inkattn_rag_aligned(V->data, V->nb[1], V->nb[2], V->nb[3], q8 ? 2 : 16) || V->nb[0] != ggml_type_size(V->type) ||
            mask->nb[0] != sizeof(half)) {
        return false;
    }
    if (lse && (!ggml_is_contiguous(lse) || lse->ne[0] != H || lse->ne[1] != T_total || lse->ne[2] != 1)) {
        return false;
    }
    if (out_plan) {
        out_plan->S        = S;
        out_plan->T_total  = T_total;
        out_plan->max_rows = max_rows;
        for (int s = 0; s < S; ++s) {
            out_plan->row_off[s] = starts[s];
            out_plan->row_cnt[s] = starts[s + 1] - starts[s];
        }
    }
    return true;
}

static void inkattn_rag_log_once(const inkattn_rag_plan & plan, const char * mode_str,
        const int n_pairs, const int total_groups, const void * fn, const int block_threads) {
    static bool logged_fast   = false;
    static bool logged_paired = false;
    bool & logged = (mode_str[0] == 'p') ? logged_paired : logged_fast;
    if (logged) {
        return;
    }
    logged = true;
    char rows_str[64];
    int pos = 0;
    for (int s = 0; s < plan.S && pos < (int) sizeof(rows_str) - 6; ++s) {
        pos += snprintf(rows_str + pos, sizeof(rows_str) - pos, "%s%d", s ? "," : "", plan.row_cnt[s]);
    }
    int regs = 0, ctas_sm = 0;
    size_t smem_b = 0, loc_b = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) {
        regs   = attr.numRegs;
        smem_b = attr.sharedSizeBytes;
        loc_b  = attr.localSizeBytes;
    } else {
        (void) cudaGetLastError();
    }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_sm, fn, block_threads, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        ctas_sm = 0;
    }
#else
    GGML_UNUSED_VARS(fn, block_threads);
#endif
    GGML_LOG_INFO("INKATTN RAG: S=%d T=%d rows=[%s] mode=%s pairs=%d groups=%d %d regs / %zu B smem (%zu B local) / %d CTAs per SM\n",
        plan.S, plan.T_total, rows_str, mode_str, n_pairs, total_groups, regs, smem_b, loc_b, ctas_sm);
}

} // namespace

bool ggml_cuda_inkattn_rag_supported(int device, const ggml_tensor * dst) {
    return inkattn_rag_check(ggml_cuda_info().devices[device].cc, dst, nullptr);
}

bool ggml_cuda_inkattn_rag_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    inkattn_rag_plan plan{};
    if (!inkattn_rag_check(cc, dst, &plan)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    const bool q8 = K->type == GGML_TYPE_Q8_0;

    const int H    = (int) Q->ne[2];
    const int Hkv  = (int) K->ne[2];
    const int S    = plan.S;
    const int g    = H / Hkv;
    const int n_kv = (int) K->ne[1];

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    static const int tgt_wps = inkattn_rag_env_int("GGML_CUDA_INKATTN_WPS", 16);
    static const int min_tpw = inkattn_rag_env_int("GGML_CUDA_INKATTN_TPW", 4);
    const int NT = (n_kv + 15) / 16;
    int W = (nsm*tgt_wps + S*Hkv - 1) / (S*Hkv);
    W = std::min(W, std::max(1, NT / std::max(1, min_tpw)));
    W = std::max(W, 1);

    const int mask_al4 = inkattn_rag_aligned(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 4) ? 1 : 0;
    const int kv_al4   = (inkattn_rag_aligned(K->data, K->nb[1], K->nb[2], K->nb[3], 4) &&
                          inkattn_rag_aligned(V->data, V->nb[1], V->nb[2], V->nb[3], 4)) ? 1 : 0;
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();
    inkattn_rag_comb_map cmap{};

    if (g * plan.max_rows <= 16) {
        // Regime A: every stream fits a single 16-row MMA tile -> 4-warp/CTA fast path (bit-exact to stock on equal rows).
        const bool rows16 = g * plan.max_rows > 8;
        ggml_cuda_pool_alloc<float>  Op(ctx.pool(), (size_t) S*Hkv*W*16*INKATTN_RAG_D);
        ggml_cuda_pool_alloc<float2> Mp(ctx.pool(), (size_t) S*Hkv*W*16);

        inkattn_rag_fast_params p{};
        p.Q = (const char *) Q->data; p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2];
        p.K = (const char *) K->data; p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
        p.V = (const char *) V->data; p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
        p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2];
        p.ne32 = (int) mask->ne[2];
        p.mask_al4 = mask_al4;
        p.kv_al4   = kv_al4;
        p.n_kv = n_kv; p.g = g; p.H = H; p.Hkv = Hkv; p.S = S; p.W = W;
        p.scale = scale;
        p.Op = Op.get(); p.Mp = Mp.get();

        for (int s = 0; s < S; ++s) {
            p.stream_off[s] = (uint8_t) plan.row_off[s];
            p.stream_len[s] = (uint8_t) plan.row_cnt[s];
            for (int loc = 0; loc < plan.row_cnt[s]; ++loc) {
                cmap.row_grp[plan.row_off[s] + loc] = (uint8_t) s;
                cmap.row_loc[plan.row_off[s] + loc] = (uint8_t) loc;
            }
        }

        const void * fn = q8
            ? (rows16 ? (const void *) inkattn_rag_decode_fast<true,  true>  : (const void *) inkattn_rag_decode_fast<false, true>)
            : (rows16 ? (const void *) inkattn_rag_decode_fast<true,  false> : (const void *) inkattn_rag_decode_fast<false, false>);
        inkattn_rag_log_once(plan, "fast4w", S, S, fn, INKATTN_RAG_FAST_WARPS*WARP_SIZE);

        const dim3 grid((W + INKATTN_RAG_FAST_WARPS - 1)/INKATTN_RAG_FAST_WARPS, Hkv, S);
        if (q8) {
            if (rows16) { inkattn_rag_decode_fast<true,  true> <<<grid, INKATTN_RAG_FAST_WARPS*WARP_SIZE, 0, stream>>>(p); }
            else        { inkattn_rag_decode_fast<false, true> <<<grid, INKATTN_RAG_FAST_WARPS*WARP_SIZE, 0, stream>>>(p); }
        } else {
            if (rows16) { inkattn_rag_decode_fast<true,  false><<<grid, INKATTN_RAG_FAST_WARPS*WARP_SIZE, 0, stream>>>(p); }
            else        { inkattn_rag_decode_fast<false, false><<<grid, INKATTN_RAG_FAST_WARPS*WARP_SIZE, 0, stream>>>(p); }
        }
        CUDA_CHECK(cudaGetLastError());

        const size_t combine_smem = (size_t) W * sizeof(float2);
        inkattn_rag_combine<<<dim3(H, plan.T_total, 1), INKATTN_RAG_D, combine_smem, stream>>>(
            Op.get(), Mp.get(), snk ? (const float *) snk->data : nullptr,
            (char *) dst->data, dst->nb[1], dst->nb[2],
            lse ? (float *) lse->data : nullptr, cmap,
            W, g, Hkv);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Regime B: at least one stream has g*rows_s > 16 -> paired 8-warp/CTA shared-KV path.
    const int r_max = 16 / g;
    inkattn_rag_paired_params p{};
    int total_groups = 0;
    int n_pairs      = 0;

    for (int s = 0; s < S; ++s) {
        const int cnt   = plan.row_cnt[s];
        const int n_grp = (cnt + r_max - 1) / r_max;
        const int base  = cnt / n_grp;
        const int rem   = cnt % n_grp;

        int goff[INKATTN_RAG_MAX_T_PER_S];
        int glen[INKATTN_RAG_MAX_T_PER_S];
        int gid [INKATTN_RAG_MAX_T_PER_S];
        int cur = plan.row_off[s];
        for (int j = 0; j < n_grp; ++j) {
            const int len = base + (j >= n_grp - rem ? 1 : 0);
            goff[j] = cur;
            glen[j] = len;
            gid [j] = total_groups++;
            for (int loc = 0; loc < len; ++loc) {
                cmap.row_grp[cur + loc] = (uint8_t) gid[j];
                cmap.row_loc[cur + loc] = (uint8_t) loc;
            }
            cur += len;
        }
        for (int j = 0; j < n_grp; j += 2) {
            if (n_pairs >= INKATTN_RAG_MAX_PAIRS) {
                return false;
            }
            inkattn_rag_pair pd{};
            pd.seq  = (uint8_t) s;
            pd.off0 = (uint8_t) goff[j];
            pd.len0 = (uint8_t) glen[j];
            pd.grp0 = (uint8_t) gid[j];
            if (j + 1 < n_grp) {
                pd.off1 = (uint8_t) goff[j + 1];
                pd.len1 = (uint8_t) glen[j + 1];
                pd.grp1 = (uint8_t) gid[j + 1];
            } else {
                pd.off1 = 0;
                pd.len1 = 0;
                pd.grp1 = 0;
            }
            p.pairs[n_pairs++] = pd;
        }
    }

    ggml_cuda_pool_alloc<float>  Op(ctx.pool(), (size_t) total_groups*Hkv*W*16*INKATTN_RAG_D);
    ggml_cuda_pool_alloc<float2> Mp(ctx.pool(), (size_t) total_groups*Hkv*W*16);

    p.Q = (const char *) Q->data; p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2];
    p.K = (const char *) K->data; p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
    p.V = (const char *) V->data; p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
    p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2];
    p.ne32 = (int) mask->ne[2];
    p.mask_al4 = mask_al4;
    p.kv_al4   = kv_al4;
    p.n_kv = n_kv; p.g = g; p.H = H; p.Hkv = Hkv; p.W = W;
    p.n_pairs = n_pairs;
    p.scale = scale;
    p.Op = Op.get(); p.Mp = Mp.get();

    const void * fn = q8 ? (const void *) inkattn_rag_decode_paired<true> : (const void *) inkattn_rag_decode_paired<false>;
    inkattn_rag_log_once(plan, "paired8w", n_pairs, total_groups, fn, INKATTN_RAG_PAIR_WARPS*WARP_SIZE);

    const dim3 grid((W + INKATTN_RAG_PAIRS - 1)/INKATTN_RAG_PAIRS, Hkv, n_pairs);
    if (q8) {
        inkattn_rag_decode_paired<true> <<<grid, INKATTN_RAG_PAIR_WARPS*WARP_SIZE, 0, stream>>>(p);
    } else {
        inkattn_rag_decode_paired<false><<<grid, INKATTN_RAG_PAIR_WARPS*WARP_SIZE, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());

    const size_t combine_smem = (size_t) W * sizeof(float2);
    inkattn_rag_combine<<<dim3(H, plan.T_total, 1), INKATTN_RAG_D, combine_smem, stream>>>(
        Op.get(), Mp.get(), snk ? (const float *) snk->data : nullptr,
        (char *) dst->data, dst->nb[1], dst->nb[2],
        lse ? (float *) lse->data : nullptr, cmap,
        W, g, Hkv);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
