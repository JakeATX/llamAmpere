// Fast SM 8.6 SWA & near-window decode attention (F16 K/V, D=128, g*T <= 32).
// - Dead-tile (-inf mask) early skip before K/V/rel loads and MMAs
// - Coalesced cp.async K/V into bank-swizzled SMEM + ldmatrix.x4 / ldmatrix.x4.trans
// - Overlapped K cp.async with rel-bias gather, V cp.async with QK^T + softmax
// - In-CTA 4-warp SMEM reduction (4x smaller Op/Mp -> L2-resident, coalesced float4 stores)
// - Single-wave 4-warp/CTA parallel combine (30 CTAs on Inkling T=5)
// - Supports g*T <= 32 via 16-row Q-tiling (eliminates the T>=6 fallback cliff)

#include "inkattn-hc.cuh"
#include "ggml-inkrel.h"

#include <atomic>
#include <cstdlib>
#include <cstdint>

namespace {

constexpr int IF_D       = 128;
constexpr int IF_WARPS   = 4;
constexpr int IF_SWARP_B = 8192; // 4096 B sK + 4096 B sV per warp -> 32 KB/CTA
constexpr int IF_SMEM_B  = IF_WARPS * IF_SWARP_B;

struct if_params {
    const char * Q; int64_t nbq1, nbq2, nbq3;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2, nbm3;
    int ne32, ne33;
    int mask_al4;
    const float   * tab; int64_t tab_h1, tab_t;
    const int32_t * rp;  int64_t rp_t;
    int n_kv, T, g, H, Hkv, W, n_cta, n_qt, R_pad;
    int strided;
    float scale;
    float  * Op;   // [S][Hkv][n_cta][R_pad][D]
    float2 * Mp;   // [S][Hkv][n_cta][R_pad]
};

static __device__ __forceinline__ void if_mma(float (&c)[4], const uint32_t a0, const uint32_t a1,
        const uint32_t a2, const uint32_t a3, const uint32_t b0, const uint32_t b1) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void if_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void if_ldm_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void if_cp16(const uint32_t saddr, const void * gaddr) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gaddr) : "memory");
#else
    GGML_UNUSED_VARS(saddr, gaddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void if_cp_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void if_cp_wait() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ uint32_t if_h2u(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

template <bool rows16, bool rel>
static __global__ void __launch_bounds__(IF_WARPS * WARP_SIZE, 2)
k_inkattn_hc_decode(const if_params p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char smem[];
    constexpr int D = IF_D;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int cta_i  = blockIdx.x;
    const int wi     = cta_i * IF_WARPS + warp;
    const int kvh    = blockIdx.y;
    const int seq    = blockIdx.z / p.n_qt;
    const int q_tile = blockIdx.z - seq * p.n_qt;
    const int q_off  = q_tile * 16;
    const int c      = lane & 3;
    const int ln     = lane >> 2;
    const int R      = p.g * p.T;

    const int r0 = q_off + ln;
    const int r1 = q_off + ln + 8;

    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = i == 0 ? r0 : r1;
        const bool live = r < R && (i == 0 || rows16);
        const int rc = r < R ? r : R - 1;
        const float * q = (const float *) (p.Q + seq * p.nbq3 + (int64_t) (rc / p.g) * p.nbq1 +
                                           (int64_t) (kvh * p.g + rc % p.g) * p.nbq2);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            float2 v0 = make_float2(0.0f, 0.0f);
            float2 v1 = make_float2(0.0f, 0.0f);
            if (live) {
                v0 = *reinterpret_cast<const float2 *>(q + 16 * ks + 2 * c);
                v1 = *reinterpret_cast<const float2 *>(q + 16 * ks + 8 + 2 * c);
            }
            qa[ks][0 + i] = if_h2u(v0.x * p.scale, v0.y * p.scale);
            qa[ks][2 + i] = if_h2u(v1.x * p.scale, v1.y * p.scale);
        }
    }

    const int rc0 = r0 < R ? r0 : R - 1;
    const int rc1 = r1 < R ? r1 : R - 1;
    const int tok0 = rc0 / p.g, h0 = kvh * p.g + rc0 % p.g;
    const int tok1 = rc1 / p.g, h1 = kvh * p.g + rc1 % p.g;
    const char * Mseq = p.M + (int64_t) (seq % p.ne33) * p.nbm3;
    const half * mrow0 = reinterpret_cast<const half *>(Mseq + (int64_t) (h0 % p.ne32) * p.nbm2 + (int64_t) tok0 * p.nbm1);
    const half * mrow1 = reinterpret_cast<const half *>(Mseq + (int64_t) (h1 % p.ne32) * p.nbm2 + (int64_t) tok1 * p.nbm1);
    const float   * trow0 = rel ? (p.tab + h0 + (int64_t) tok0 * p.tab_t) : nullptr;
    const float   * trow1 = rel ? (p.tab + h1 + (int64_t) tok1 * p.tab_t) : nullptr;
    const int32_t * rrow0 = rel ? (p.rp + (int64_t) tok0 * p.rp_t) : nullptr;
    const int32_t * rrow1 = rel ? (p.rp + (int64_t) tok1 * p.rp_t) : nullptr;

    const char * Kh = p.K + seq * p.nbk3 + kvh * p.nbk2;
    const char * Vh = p.V + seq * p.nbv3 + kvh * p.nbv2;

    const uint32_t sK_s = (uint32_t) __cvta_generic_to_shared(smem + warp * IF_SWARP_B);
    const uint32_t sV_s = sK_s + 4096u;

    const int ldm_m   = lane >> 3;
    const int ldm_row = lane & 7;
    const int k_row   = ((ldm_m >> 1) << 3) + ldm_row;
    const int k_joff  = ldm_m & 1;
    const int v_row   = ((ldm_m & 1) << 3) + ldm_row;
    const int v_joff  = ldm_m >> 1;

    const int NT = (p.n_kv + 15) / 16;
    const int t_start = p.strided ? wi : (int) ((int64_t) wi * NT / p.W);
    const int t_end   = wi < p.W ? (p.strided ? NT : (int) ((int64_t) (wi + 1) * NT / p.W)) : t_start;
    const int t_step  = p.strided ? p.W : 1;

    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    }
    float mx[2] = {-INFINITY, -INFINITY};
    float sm[2] = {0.0f, 0.0f};

    for (int t = t_start; t < t_end; t += t_step) {
        const int k0 = 16 * t;
        const bool full = k0 + 16 <= p.n_kv;

        float2 mk[2][2];
        bool any_live = false;
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (i == 1 && !rows16) {
                    mk[nb][i] = make_float2(0.0f, 0.0f);
                    continue;
                }
                const int key = k0 + 8 * nb + 2 * c;
                const half * mr = i == 0 ? mrow0 : mrow1;
                if (full && p.mask_al4) {
                    mk[nb][i] = __half22float2(*reinterpret_cast<const half2 *>(mr + key));
                } else {
                    mk[nb][i].x = key + 0 < p.n_kv ? __half2float(mr[key + 0]) : -INFINITY;
                    mk[nb][i].y = key + 1 < p.n_kv ? __half2float(mr[key + 1]) : -INFINITY;
                }
                const int r = i == 0 ? r0 : r1;
                if (r < R) {
                    any_live = any_live || (mk[nb][i].x > -INFINITY) || (mk[nb][i].y > -INFINITY);
                }
            }
        }
        if (!__any_sync(0xFFFFFFFF, any_live)) {
            continue;
        }

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 32 + lane;
            const int row = idx >> 4;
            const int j   = idx & 15;
            const int key = k0 + row < p.n_kv ? k0 + row : p.n_kv - 1;
            if_cp16(sK_s + row * 256u + (uint32_t) (j ^ (row & 7)) * 16u, Kh + (int64_t) key * p.nbk1 + j * 16);
        }
        if_cp_commit();

        if constexpr (rel) {
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (i == 1 && !rows16) {
                        continue;
                    }
                    const int key = k0 + 8 * nb + 2 * c;
                    const float   * tr = i == 0 ? trow0 : trow1;
                    const int32_t * rr = i == 0 ? rrow0 : rrow1;
                    if (key + 0 < p.n_kv && mk[nb][i].x > -INFINITY) {
                        mk[nb][i].x = __half2float(__float2half_rn(mk[nb][i].x + tr[(int64_t) rr[key + 0] * p.tab_h1]));
                    }
                    if (key + 1 < p.n_kv && mk[nb][i].y > -INFINITY) {
                        mk[nb][i].y = __half2float(__float2half_rn(mk[nb][i].y + tr[(int64_t) rr[key + 1] * p.tab_h1]));
                    }
                }
            }
        }

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 32 + lane;
            const int row = idx >> 4;
            const int j   = idx & 15;
            const int key = k0 + row < p.n_kv ? k0 + row : p.n_kv - 1;
            if_cp16(sV_s + row * 256u + (uint32_t) (j ^ (row & 7)) * 16u, Vh + (int64_t) key * p.nbv1 + j * 16);
        }
        if_cp_commit();

        if_cp_wait<1>();
        __syncwarp();

        float S[2][4];
        S[0][0] = S[0][1] = S[0][2] = S[0][3] = 0.0f;
        S[1][0] = S[1][1] = S[1][2] = S[1][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int j = 2 * ks + k_joff;
            uint32_t b00, b10, b01, b11;
            if_ldm_x4(b00, b10, b01, b11, sK_s + k_row * 256u + (uint32_t) (j ^ (k_row & 7)) * 16u);
            if_mma(S[0], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b00, b10);
            if_mma(S[1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b01, b11);
        }
        S[0][0] += mk[0][0].x; S[0][1] += mk[0][0].y; S[0][2] += mk[0][1].x; S[0][3] += mk[0][1].y;
        S[1][0] += mk[1][0].x; S[1][1] += mk[1][0].y; S[1][2] += mk[1][1].x; S[1][3] += mk[1][1].y;

        float alpha[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float m = fmaxf(fmaxf(S[0][2 * i], S[0][2 * i + 1]), fmaxf(S[1][2 * i], S[1][2 * i + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 2));
            const float mn = fmaxf(mx[i], m);
            const float mu = mn == -INFINITY ? 0.0f : mn;
            alpha[i] = __expf(mx[i] - mu);
            mx[i] = mn;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                S[nb][2 * i + 0] = __expf(S[nb][2 * i + 0] - mu);
                S[nb][2 * i + 1] = __expf(S[nb][2 * i + 1] - mu);
            }
            sm[i] = sm[i] * alpha[i] + (S[0][2 * i] + S[0][2 * i + 1] + S[1][2 * i] + S[1][2 * i + 1]);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            O[j][0] *= alpha[0]; O[j][1] *= alpha[0];
            O[j][2] *= alpha[1]; O[j][3] *= alpha[1];
        }

        const uint32_t pa0 = if_h2u(S[0][0], S[0][1]);
        const uint32_t pa1 = if_h2u(S[0][2], S[0][3]);
        const uint32_t pa2 = if_h2u(S[1][0], S[1][1]);
        const uint32_t pa3 = if_h2u(S[1][2], S[1][3]);

        if_cp_wait<0>();
        __syncwarp();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = 2 * u + v_joff;
            uint32_t b00, b10, b01, b11;
            if_ldm_x4_trans(b00, b10, b01, b11, sV_s + v_row * 256u + (uint32_t) (j ^ (v_row & 7)) * 16u);
            if_mma(O[2 * u + 0], pa0, pa1, pa2, pa3, b00, b10);
            if_mma(O[2 * u + 1], pa0, pa1, pa2, pa3, b01, b11);
        }
        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 1);
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 2);
    }

    // In-CTA 4-warp SMEM reduction: collapses 4 warp partials into 1 CTA partial (4x less Op traffic!)
    __syncthreads();
    float2 * sMp = reinterpret_cast<float2 *>(smem);             // 4 * 16 * 8 = 512 B
    float  * sOp = reinterpret_cast<float  *>(smem + 512);       // 4 * 8 * 128 * 4 = 16384 B (total 16896 <= 32768 B)
    if (c == 0) {
        sMp[warp * 16 + ln] = make_float2(mx[0], sm[0]);
        if constexpr (rows16) {
            sMp[warp * 16 + ln + 8] = make_float2(mx[1], sm[1]);
        }
    }

    const int64_t cta_base = ((int64_t) (seq * p.Hkv + kvh) * p.n_cta + cta_i) * p.R_pad + q_off;

#pragma unroll
    for (int i = 0; i < (rows16 ? 2 : 1); ++i) {
        const int r_loc = 8 * i + ln;
        if (q_off + r_loc < R) {
            float * so = sOp + (warp * 8 + ln) * D;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                *reinterpret_cast<float2 *>(so + 8 * j + 2 * c) = make_float2(O[j][2 * i + 0], O[j][2 * i + 1]);
            }
        }
        __syncthreads();

        // 4 warps cooperatively reduce the 8 rows (2 rows per warp, 32 lanes x float4 = 128 floats)
#pragma unroll
        for (int p_row = 0; p_row < 2; ++p_row) {
            const int rl = warp + 4 * p_row; // 0..7
            const int r_in_tile = 8 * i + rl;
            if (q_off + r_in_tile < R) {
                const float2 m0 = sMp[0 * 16 + r_in_tile];
                const float2 m1 = sMp[1 * 16 + r_in_tile];
                const float2 m2 = sMp[2 * 16 + r_in_tile];
                const float2 m3 = sMp[3 * 16 + r_in_tile];
                const float M = fmaxf(fmaxf(m0.x, m1.x), fmaxf(m2.x, m3.x));
                float L = 0.0f;
                if (M != -INFINITY) {
                    const float f0 = m0.x != -INFINITY ? __expf(m0.x - M) : 0.0f;
                    const float f1 = m1.x != -INFINITY ? __expf(m1.x - M) : 0.0f;
                    const float f2 = m2.x != -INFINITY ? __expf(m2.x - M) : 0.0f;
                    const float f3 = m3.x != -INFINITY ? __expf(m3.x - M) : 0.0f;
                    L = f0 * m0.y + f1 * m1.y + f2 * m2.y + f3 * m3.y;
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (f0 != 0.0f) {
                        const float4 v = reinterpret_cast<const float4 *>(sOp + (0 * 8 + rl) * D)[lane];
                        acc.x += f0 * v.x; acc.y += f0 * v.y; acc.z += f0 * v.z; acc.w += f0 * v.w;
                    }
                    if (f1 != 0.0f) {
                        const float4 v = reinterpret_cast<const float4 *>(sOp + (1 * 8 + rl) * D)[lane];
                        acc.x += f1 * v.x; acc.y += f1 * v.y; acc.z += f1 * v.z; acc.w += f1 * v.w;
                    }
                    if (f2 != 0.0f) {
                        const float4 v = reinterpret_cast<const float4 *>(sOp + (2 * 8 + rl) * D)[lane];
                        acc.x += f2 * v.x; acc.y += f2 * v.y; acc.z += f2 * v.z; acc.w += f2 * v.w;
                    }
                    if (f3 != 0.0f) {
                        const float4 v = reinterpret_cast<const float4 *>(sOp + (3 * 8 + rl) * D)[lane];
                        acc.x += f3 * v.x; acc.y += f3 * v.y; acc.z += f3 * v.z; acc.w += f3 * v.w;
                    }
                    reinterpret_cast<float4 *>(p.Op + (cta_base + r_in_tile) * D)[lane] = acc;
                }
                if (lane == 0) {
                    p.Mp[cta_base + r_in_tile] = make_float2(M, L);
                }
            }
        }
        if constexpr (rows16) {
            if (i == 0) {
                __syncthreads();
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// Single-wave 4-warp/CTA combine: 30 CTAs x 128 threads for H=24, T=5 (vs 120 1-warp CTAs),
// looping over only n_cta (~6) L2-resident CTA partials instead of 32 DRAM warp partials!
static __global__ void __launch_bounds__(128, 8)
k_inkattn_hc_combine(const float * __restrict__ Op, const float2 * __restrict__ Mp,
        const float * __restrict__ sinks, char * __restrict__ dst,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3, float * __restrict__ lse,
        const float * __restrict__ gate, const int64_t gate_t,
        const int n_cta, const int R_pad, const int g, const int H, const int T, const int Hkv) {
    constexpr int D = IF_D;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 4 + warp;
    if (idx >= H * T) {
        return;
    }
    const int h    = idx % H;
    const int j    = idx / H;
    const int seq  = blockIdx.y;
    const int kvh  = h / g;
    const int r    = j * g + h % g;
    const int64_t base = (int64_t) (seq * Hkv + kvh) * n_cta * R_pad + r;

    float M = -INFINITY;
    for (int u = lane; u < n_cta; u += WARP_SIZE) {
        M = fmaxf(M, Mp[base + (int64_t) u * R_pad].x);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        M = fmaxf(M, __shfl_xor_sync(0xFFFFFFFF, M, off));
    }

    float  L   = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (M != -INFINITY) {
        for (int u0 = 0; u0 < n_cta; u0 += WARP_SIZE) {
            const int nu = min(WARP_SIZE, n_cta - u0);
            const float2 msl = lane < nu ? Mp[base + (int64_t) (u0 + lane) * R_pad] : make_float2(-INFINITY, 0.0f);
            for (int u = 0; u < nu; ++u) {
                const float msx = __shfl_sync(0xFFFFFFFF, msl.x, u);
                const float msy = __shfl_sync(0xFFFFFFFF, msl.y, u);
                if (msx != -INFINITY) {
                    const float f = __expf(msx - M);
                    const float4 ov = reinterpret_cast<const float4 *>(Op + (base + (int64_t) (u0 + u) * R_pad) * D)[lane];
                    L     += f * msy;
                    acc.x += f * ov.x;
                    acc.y += f * ov.y;
                    acc.z += f * ov.z;
                    acc.w += f * ov.w;
                }
            }
        }
    }
    if (sinks) {
        const float s  = sinks[h];
        const float M2 = fmaxf(M, s);
        const float f  = M == -INFINITY ? 0.0f : __expf(M - M2);
        L     = L * f + __expf(s - M2);
        acc.x *= f; acc.y *= f; acc.z *= f; acc.w *= f;
        M = M2;
    }
    const float inv = L > 0.0f ? (1.0f / L) : 0.0f;
    float4 res = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
    if (gate) {
        const float4 gv = *reinterpret_cast<const float4 *>(gate + (int64_t) j * gate_t + h * D + 4 * lane);
        res.x *= 1.0f / (1.0f + expf(-gv.x));
        res.y *= 1.0f / (1.0f + expf(-gv.y));
        res.z *= 1.0f / (1.0f + expf(-gv.z));
        res.w *= 1.0f / (1.0f + expf(-gv.w));
    }
    *reinterpret_cast<float4 *>(dst + seq * nbd3 + j * nbd2 + h * nbd1 + 16 * lane) = res;
    if (lse && lane == 0) {
        lse[((int64_t) seq * T + j) * H + h] = L > 0.0f ? M + logf(L) : -INFINITY;
    }
}

static int if_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : def;
}

static bool if_enabled() {
    static const bool on = if_env_int("GGML_CUDA_INKATTN_HC", 0) != 0;
    return on;
}

static bool if_aligned(const void * ptr, const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return (reinterpret_cast<uintptr_t>(ptr) % n) == 0 && a % n == 0 && b % n == 0 && c % n == 0;
}

static void if_ensure_smem(const int dev) {
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    if (!init[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_inkattn_hc_decode<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, IF_SMEM_B));
        CUDA_CHECK(cudaFuncSetAttribute(k_inkattn_hc_decode<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, IF_SMEM_B));
        CUDA_CHECK(cudaFuncSetAttribute(k_inkattn_hc_decode<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, IF_SMEM_B));
        CUDA_CHECK(cudaFuncSetAttribute(k_inkattn_hc_decode<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, IF_SMEM_B));
        init[dev] = true;
    }
}

} // namespace

bool ggml_cuda_inkattn_hc_enabled() {
    return if_enabled();
}

bool ggml_cuda_inkattn_hc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!if_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    ggml_tensor * lse        = ggml_flash_attn_ext_get_lse(dst);
    const bool inkrel        = ggml_flash_attn_ext_is_inkrel(dst);

    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 ||
            K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
            !mask || mask->type != GGML_TYPE_F16 || (snk && snk->type != GGML_TYPE_F32)) {
        return false;
    }
    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int Hkv  = (int) K->ne[2];
    const int S    = (int) Q->ne[3];
    const int g    = H / Hkv;
    const int n_kv = (int) K->ne[1];
    const int R    = g * T;

    if (R > 32 || !if_aligned(dst->data, dst->nb[1], dst->nb[2], dst->nb[3], 16)) {
        return false;
    }
    const ggml_tensor * gate = inkrel ? ggml_flash_attn_ext_inkrel_gate(dst) : nullptr;
    if (gate && ((reinterpret_cast<uintptr_t>(gate->data) % 16) != 0 || (gate->nb[1] % 16) != 0)) {
        return false;
    }

    if_ensure_smem(ctx.device);

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_qt   = (R + 15) / 16;
    const int R_pad  = n_qt * 16;
    const bool rows16 = R > 8;
    const int  nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int  NT     = (n_kv + 15) / 16;

    static const int w_override = if_env_int("GGML_CUDA_INKATTN_HC_W", 32);
    static const int strided_on = if_env_int("GGML_CUDA_INKATTN_HC_STRIDE", 1);
    int W;
    if (w_override > 0) {
        W = std::min(w_override, std::max(1, NT));
    } else {
        const int ctas_per_hkv = std::max(1, (nsm + S * Hkv * n_qt - 1) / (S * Hkv * n_qt));
        W = std::min(ctas_per_hkv * IF_WARPS, std::max(1, NT / 2));
        W = std::min(W, 32);
        W = std::max(W, 1);
    }
    const int n_cta = (W + IF_WARPS - 1) / IF_WARPS;

    ggml_cuda_pool_alloc<float>  Op(ctx.pool(), (size_t) S * Hkv * n_cta * R_pad * IF_D);
    ggml_cuda_pool_alloc<float2> Mp(ctx.pool(), (size_t) S * Hkv * n_cta * R_pad);

    if_params p;
    p.Q = (const char *) Q->data; p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.K = (const char *) K->data; p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
    p.V = (const char *) V->data; p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
    p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2]; p.nbm3 = mask->nb[3];
    p.ne32 = (int) mask->ne[2]; p.ne33 = (int) mask->ne[3];
    p.mask_al4 = if_aligned(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 4);
    p.n_kv = n_kv; p.T = T; p.g = g; p.H = H; p.Hkv = Hkv; p.W = W; p.n_cta = n_cta; p.n_qt = n_qt; p.R_pad = R_pad;
    p.strided = strided_on; p.scale = scale;
    p.Op = Op.get(); p.Mp = Mp.get();
    p.tab = nullptr; p.tab_h1 = 0; p.tab_t = 0; p.rp = nullptr; p.rp_t = 0;
    if (inkrel) {
        const ggml_tensor * tab = ggml_flash_attn_ext_inkrel_table(dst);
        const ggml_tensor * rp  = ggml_flash_attn_ext_inkrel_pos(dst);
        p.tab = (const float *) tab->data; p.tab_h1 = tab->nb[1] / sizeof(float); p.tab_t = tab->nb[2] / sizeof(float);
        p.rp  = (const int32_t *) rp->data; p.rp_t = rp->nb[1] / sizeof(int32_t);
    }

    cudaStream_t stream = ctx.stream();
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        // WARN, not INFO: llama-server drops INFO lines, and A/B screens grep this line (engage proof)
        GGML_LOG_WARN("GGML_CUDA_INKATTN_HC_ENGAGED: k_inkattn_hc_decode first launch T=%d H=%d Hkv=%d n_kv=%d\n",
            T, H, Hkv, n_kv);
    }
    const dim3 grid(n_cta, Hkv, S * n_qt);
    if (inkrel) {
        if (rows16) {
            k_inkattn_hc_decode<true,  true><<<grid, IF_WARPS * WARP_SIZE, IF_SMEM_B, stream>>>(p);
        } else {
            k_inkattn_hc_decode<false, true><<<grid, IF_WARPS * WARP_SIZE, IF_SMEM_B, stream>>>(p);
        }
    } else {
        if (rows16) {
            k_inkattn_hc_decode<true,  false><<<grid, IF_WARPS * WARP_SIZE, IF_SMEM_B, stream>>>(p);
        } else {
            k_inkattn_hc_decode<false, false><<<grid, IF_WARPS * WARP_SIZE, IF_SMEM_B, stream>>>(p);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3 cgrid((H * T + 3) / 4, S, 1);
    k_inkattn_hc_combine<<<cgrid, 128, 0, stream>>>(
        Op.get(), Mp.get(), snk ? (const float *) snk->data : nullptr,
        (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3],
        lse ? (float *) lse->data : nullptr,
        gate ? (const float *) gate->data : nullptr,
        gate ? (int64_t) (gate->nb[1] / sizeof(float)) : 0,
        n_cta, R_pad, g, H, T, Hkv);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
