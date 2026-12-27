// Direct Ampere+ Tensor Core Q8_0 / Q4_0 KV verify FlashAttention (D=128, T <= 32, arbitrary GQA).
//
// Designed for speculative verify and multi-query decode where g*T exceeds the 32-row cap of
// fattn-q8-tc (e.g. GQA=16 x T=8 -> 128 query rows, or tree verify T=16..32 -> 256..512 rows):
//   - Q_WARPS in {2, 4, 8} warps/CTA -> 32 / 64 / 128 query rows per CTA, 1.0x raw Q8_0 KV read!
//   - No in-CTA warp reduction: each warp owns 16 query rows over the full 32-token KV tile.
//   - Coalesced 8-byte cp.async.ca staging of raw Q8_0 (136 B/row) / Q4_0 (72 B/row) into SMEM,
//     overlapped with m16n8k16 F16 MMA (V staged during QK^T+softmax, K[t+1] staged during PV).
//   - 256-thread parallel bank-swizzled inline dequant to F16 SMEM + ldmatrix.x4 / ldmatrix.x4.trans.
//   - Full mask parity: causal, SWA, arbitrary tree masks (GGML_FA_MASK_ARBITRARY_BIT), per-head masks,
//     optional F32 sinks, and logit softcapping. Zero-overhead direct write when n_cta == 1.
//
// Default ON on sm_80..sm_88 (=1 forces it on newer cards); kill switch: GGML_CUDA_FATTN_Q8_VERIFY=0 or LLAMA_DEFAULTS=legacy.

#include "fattn-q8-verify.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inkrel.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int Q8V_D          = 128;
constexpr int Q8V_KV_T       = 32;
constexpr int Q8V_SKV_B      = Q8V_KV_T * Q8V_D * 2; // 8,192 B bank-swizzled F16 K or V
constexpr int Q8V_RAW_STRIDE = 144;                  // 16B-aligned stride for 136B Q8_0 (+8B head align pad)
constexpr int Q8V_RAW_B      = Q8V_KV_T * Q8V_RAW_STRIDE; // 4,608 B raw Q8_0 (or Q4_0)
constexpr int Q8V_SMEM_B     = Q8V_SKV_B + Q8V_RAW_B;     // 12,800 B base SMEM (+ 4096*Q_WARPS for sQ)

struct q8v_params {
    const char * Q; int64_t nbq1, nbq2, nbq3;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2, nbm3;
    const float * sinks;
    char       * dst; int64_t nbd1, nbd2, nbd3;
    int ne32, ne33;
    int mask_al4;
    int n_kv, T, g, H, Hkv, n_cta, n_qblk, R;
    float scale;
    float logit_softcap;
    float  * Op; // [S][Hkv][n_cta][R][D] (only when n_cta > 1)
    float2 * Mp; // [S][Hkv][n_cta][R]    (only when n_cta > 1)
};

static __device__ __forceinline__ void q8v_mma(float (&c)[4], const uint32_t a0, const uint32_t a1,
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

static __device__ __forceinline__ void q8v_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void q8v_ldm_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void q8v_cp8(const uint32_t saddr, const void * gaddr) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(saddr), "l"(gaddr) : "memory");
#else
    GGML_UNUSED_VARS(saddr, gaddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void q8v_cp16_cg(const uint32_t saddr, const void * gaddr) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gaddr) : "memory");
#else
    GGML_UNUSED_VARS(saddr, gaddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void q8v_cp_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

static __device__ __forceinline__ void q8v_cp_wait0() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint32_t q8v_h2u(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void q8v_i8x4_h2(const uint32_t q, half2 & h0, half2 & h1) {
    const uint32_t u  = q ^ 0x80808080u;
    const uint32_t r0 = __byte_perm(u, 0x00000064u, 0x4140);
    const uint32_t r1 = __byte_perm(u, 0x00000064u, 0x4342);
    constexpr uint32_t BIAS = 0x64806480u; // 1024 + 128 = 1152.0 in FP16
    h0 = __hsub2(*reinterpret_cast<const half2 *>(&r0), *reinterpret_cast<const half2 *>(&BIAS));
    h1 = __hsub2(*reinterpret_cast<const half2 *>(&r1), *reinterpret_cast<const half2 *>(&BIAS));
}

template <bool IS_Q4, int Q_WARPS>
static __device__ __forceinline__ void q8v_stage_raw(
        const uint32_t raw_s, const char * __restrict__ src, const int64_t nb1,
        const int k0, const int n_kv, const int tid) {
    constexpr int NTHR = Q_WARPS * WARP_SIZE;
    if constexpr (!IS_Q4) {
        // Per-row 16-byte cp.async.cg path (256 x 16B + 32 x 8B, zero integer division):
        // Works for ALL 8B-aligned Q8_0 layouts including contiguous nb1 = 136!
        //   r_off8==0: bytes [0..127] (16B-aligned) -> raw_s + r*144 + 0..112;  bytes [128..135] -> +128
        //   r_off8==8: bytes [0..7] -> raw_s + r*144 + 8;  bytes [8..135] (16B-aligned) -> +16..128
#pragma unroll
        for (int idx = tid; idx < Q8V_KV_T * 8; idx += NTHR) {
            const int row = idx >> 3;
            const int q16 = idx & 7;
            const int key = k0 + row < n_kv ? k0 + row : n_kv - 1;
            const char * rp = src + (int64_t) key * nb1;
            const int r_off8  = (int) ((uintptr_t) rp & 8u);
            const int s16_off = r_off8 ? 16 : 0;
            q8v_cp16_cg(raw_s + (uint32_t) (row * Q8V_RAW_STRIDE + s16_off + q16 * 16),
                        rp + r_off8 + q16 * 16);
        }
        if (tid < Q8V_KV_T) {
            const int key = k0 + tid < n_kv ? k0 + tid : n_kv - 1;
            const char * rp = src + (int64_t) key * nb1;
            const int r_off8 = (int) ((uintptr_t) rp & 8u);
            const int g8_off = r_off8 ? 0 : 128;
            const int s8_off = r_off8 ? 8 : 128;
            q8v_cp8(raw_s + (uint32_t) (tid * Q8V_RAW_STRIDE + s8_off), rp + g8_off);
        }
        q8v_cp_commit();
        return;
    } else {
        constexpr int ROW_Q = 9;
#pragma unroll
        for (int idx = tid; idx < Q8V_KV_T * ROW_Q; idx += NTHR) {
            const int row = idx / ROW_Q;
            const int q   = idx - row * ROW_Q;
            const int key = k0 + row < n_kv ? k0 + row : n_kv - 1;
            q8v_cp8(raw_s + (uint32_t) (row * 72 + q * 8), src + (int64_t) key * nb1 + q * 8);
        }
        q8v_cp_commit();
    }
}

template <bool IS_Q4, int Q_WARPS>
static __device__ __forceinline__ void q8v_dequant_smem(
        char * __restrict__ sKV, const char * __restrict__ raw_s,
        const char * __restrict__ src, const int64_t nb1, const int k0, const int n_kv, const int tid) {
    constexpr int NTHR = Q_WARPS * WARP_SIZE;
    if constexpr (!IS_Q4) {
        // 32 rows x 4 blocks x 2 half-blocks = 256 half-blocks of 16 int8s -> exact fit for 256 threads!
#pragma unroll
        for (int hb = tid; hb < 256; hb += NTHR) {
            const int row = hb >> 3;
            const int blk = (hb >> 1) & 3;
            const int sub = hb & 1;
            const int key = k0 + row < n_kv ? k0 + row : n_kv - 1;
            const int r_off8 = (int) ((uintptr_t) (src + (int64_t) key * nb1) & 8u);
            const char * b = raw_s + row * Q8V_RAW_STRIDE + r_off8 + blk * 34;
            const half2 dh2 = __half2half2(*reinterpret_cast<const half *>(b));
            char * dst_row = sKV + row * 256;
            const int sw = row & 7;
            const int j0 = 4 * blk + 2 * sub + 0;
            const int j1 = 4 * blk + 2 * sub + 1;
            half2 * out0 = reinterpret_cast<half2 *>(dst_row + (j0 ^ sw) * 16);
            half2 * out1 = reinterpret_cast<half2 *>(dst_row + (j1 ^ sw) * 16);
            uint32_t q0, q1, q2, q3;
            if ((blk & 1) == 1) {
                // b+2 is 4-byte aligned (offsets 36, 104 within 8-byte aligned row)
                const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(b + 2) + 4 * sub;
                q0 = qs32[0]; q1 = qs32[1]; q2 = qs32[2]; q3 = qs32[3];
            } else {
                // b is 4-byte aligned (offsets 0, 68): 5 aligned 32-bit loads + funnelshift
                const uint32_t * w = reinterpret_cast<const uint32_t *>(b) + 4 * sub;
                const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
                q0 = __funnelshift_r(w0, w1, 16);
                q1 = __funnelshift_r(w1, w2, 16);
                q2 = __funnelshift_r(w2, w3, 16);
                q3 = __funnelshift_r(w3, w4, 16);
            }
            half2 a0, a1, a2, a3, a4, a5, a6, a7;
            q8v_i8x4_h2(q0, a0, a1);
            q8v_i8x4_h2(q1, a2, a3);
            q8v_i8x4_h2(q2, a4, a5);
            q8v_i8x4_h2(q3, a6, a7);
            out0[0] = __hmul2(dh2, a0);
            out0[1] = __hmul2(dh2, a1);
            out0[2] = __hmul2(dh2, a2);
            out0[3] = __hmul2(dh2, a3);
            out1[0] = __hmul2(dh2, a4);
            out1[1] = __hmul2(dh2, a5);
            out1[2] = __hmul2(dh2, a6);
            out1[3] = __hmul2(dh2, a7);
        }
    } else {
        GGML_UNUSED_VARS(src, nb1, k0, n_kv);
        // 32 rows x 4 Q4_0 blocks = 128 blocks
        for (int bi = tid; bi < 128; bi += NTHR) {
            const int row = bi >> 2;
            const int blk = bi & 3;
            const char * b = raw_s + row * 72 + blk * 18;
            const half2 dh2 = __half2half2(*reinterpret_cast<const half *>(b));
            char * dst_row = sKV + row * 256;
            const int sw = row & 7;
            const uint8_t * qs = reinterpret_cast<const uint8_t *>(b + 2);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                half2 * out_lo = reinterpret_cast<half2 *>(dst_row + ((4 * blk + g) ^ sw) * 16);
                half2 * out_hi = reinterpret_cast<half2 *>(dst_row + ((4 * blk + 2 + g) ^ sw) * 16);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint8_t v0 = qs[8 * g + 2 * s + 0];
                    const uint8_t v1 = qs[8 * g + 2 * s + 1];
                    const half2 lo = __floats2half2_rn((float) ((int) (v0 & 0x0F) - 8), (float) ((int) (v1 & 0x0F) - 8));
                    const half2 hi = __floats2half2_rn((float) ((int) (v0 >> 4)   - 8), (float) ((int) (v1 >> 4)   - 8));
                    out_lo[s] = __hmul2(dh2, lo);
                    out_hi[s] = __hmul2(dh2, hi);
                }
            }
        }
    }
}

static __device__ __forceinline__ uint32_t q8v_load_mask2_u32(
        const half * __restrict__ mr, const int key, const int n_kv, const bool full_tile, const int mask_al4) {
    if (full_tile && mask_al4) {
        return *reinterpret_cast<const uint32_t *>(mr + key);
    }
    const uint16_t lo = key + 0 < n_kv ? *reinterpret_cast<const uint16_t *>(mr + key + 0) : 0xFC00u;
    const uint16_t hi = key + 1 < n_kv ? *reinterpret_cast<const uint16_t *>(mr + key + 1) : 0xFC00u;
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

static __device__ __forceinline__ bool q8v_mask2_any_live(const uint32_t u) {
    return ((u & 0xFFFFu) != 0xFC00u) || ((u >> 16) != 0xFC00u);
}

template <bool IS_Q4, int Q_WARPS>
static __global__ void __launch_bounds__(Q_WARPS * WARP_SIZE, Q_WARPS == 8 ? 2 : (Q_WARPS == 4 ? 4 : 6))
k_fattn_q8_verify(const q8v_params p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char smem[];
    constexpr int D = Q8V_D;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int cta_i = blockIdx.x;
    const int kvh   = blockIdx.y / p.n_qblk;
    const int qblk  = blockIdx.y - kvh * p.n_qblk;
    const int seq   = blockIdx.z;
    const int c     = lane & 3;
    const int ln    = lane >> 2;
    const int R     = p.R;
    const int q_off = (qblk * Q_WARPS + warp) * 16;
    const int r0    = q_off + ln;
    const int r1    = q_off + ln + 8;
    const bool warp_live = q_off < R;

    // Store 16 query rows x 128 dims as FP16 MMA A-fragments: in registers for Q_WARPS=2 (0 spills),
    // or in bank-conflict-free SMEM (uint4 per lane per ks = 4096 B/warp) for Q_WARPS>=4 to keep
    // REG<=128, STACK:0, LOCAL:0 at 2 CTAs/SM (16 warps/SM).
    constexpr bool Q_IN_SMEM = (Q_WARPS >= 4);
    uint32_t qa[Q_IN_SMEM ? 1 : 8][4];
    uint4 * sQ = Q_IN_SMEM ? reinterpret_cast<uint4 *>(smem + Q8V_SMEM_B) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t qx[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i == 0 ? r0 : r1;
            const bool live = r < R;
            const int rc = live ? r : R - 1;
            const float * q = (const float *) (p.Q + (int64_t) seq * p.nbq3 +
                                               (int64_t) (rc / p.g) * p.nbq1 +
                                               (int64_t) (kvh * p.g + rc % p.g) * p.nbq2);
            float2 v0 = make_float2(0.0f, 0.0f);
            float2 v1 = make_float2(0.0f, 0.0f);
            if (live) {
                v0 = *reinterpret_cast<const float2 *>(q + 16 * ks + 2 * c);
                v1 = *reinterpret_cast<const float2 *>(q + 16 * ks + 8 + 2 * c);
            }
            qx[0 + i] = q8v_h2u(v0.x * p.scale, v0.y * p.scale);
            qx[2 + i] = q8v_h2u(v1.x * p.scale, v1.y * p.scale);
        }
        if constexpr (Q_IN_SMEM) {
            sQ[(warp * 8 + ks) * WARP_SIZE + lane] = make_uint4(qx[0], qx[1], qx[2], qx[3]);
        } else {
            qa[ks][0] = qx[0]; qa[ks][1] = qx[1]; qa[ks][2] = qx[2]; qa[ks][3] = qx[3];
        }
    }

    const int rc0 = r0 < R ? r0 : R - 1;
    const int rc1 = r1 < R ? r1 : R - 1;
    const int tok0 = rc0 / p.g, h0 = kvh * p.g + rc0 % p.g;
    const int tok1 = rc1 / p.g, h1 = kvh * p.g + rc1 % p.g;
    const char * Mseq = p.M + (int64_t) (seq % p.ne33) * p.nbm3;
    const half * mrow0 = reinterpret_cast<const half *>(Mseq + (int64_t) (h0 % p.ne32) * p.nbm2 + (int64_t) tok0 * p.nbm1);
    const half * mrow1 = reinterpret_cast<const half *>(Mseq + (int64_t) (h1 % p.ne32) * p.nbm2 + (int64_t) tok1 * p.nbm1);

    const char * Kh = p.K + (int64_t) seq * p.nbk3 + (int64_t) kvh * p.nbk2;
    const char * Vh = p.V + (int64_t) seq * p.nbv3 + (int64_t) kvh * p.nbv2;

    char * sKV = smem;
    char * raw = smem + Q8V_SKV_B;
    const uint32_t sKV_s = (uint32_t) __cvta_generic_to_shared(sKV);
    const uint32_t raw_s = (uint32_t) __cvta_generic_to_shared(raw);

    const int ldm_m   = lane >> 3;
    const int ldm_row = lane & 7;
    const int k_row   = ((ldm_m >> 1) << 3) + ldm_row;
    const int k_joff  = ldm_m & 1;
    const int v_row   = ((ldm_m & 1) << 3) + ldm_row;
    const int v_joff  = ldm_m >> 1;

    const int NT      = (p.n_kv + Q8V_KV_T - 1) / Q8V_KV_T;
    const int t_start = (int) ((int64_t) cta_i * NT / p.n_cta);
    const int t_end   = (int) ((int64_t) (cta_i + 1) * NT / p.n_cta);

    float O[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        O[j][0] = O[j][1] = O[j][2] = O[j][3] = 0.0f;
    }
    float mx[2] = {-INFINITY, -INFINITY};
    float sm[2] = {0.0f, 0.0f};

    bool k_prefetched = false;
    for (int t = t_start; t < t_end; ++t) {
        const int  k0        = Q8V_KV_T * t;
        const bool full_tile = k0 + Q8V_KV_T <= p.n_kv;

        // 1. Load each thread's 8 mask pairs ONCE into registers (cached for step 4) + check any_live.
        // If K[t] was prefetched during the previous tile's P@V, wait for it before the single
        // __syncthreads_or barrier so that barrier serves both the skip check and the K[t] ready sync!
        if (k_prefetched) {
            q8v_cp_wait0();
        }
        uint32_t m0_u[4] = { 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u };
        uint32_t m1_u[4] = { 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u };
        bool any_live = false;
        if (warp_live) {
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int key = k0 + 8 * nb + 2 * c;
                if (r0 < R) {
                    m0_u[nb] = q8v_load_mask2_u32(mrow0, key, p.n_kv, full_tile, p.mask_al4);
                    any_live = any_live || q8v_mask2_any_live(m0_u[nb]);
                }
                if (r1 < R) {
                    m1_u[nb] = q8v_load_mask2_u32(mrow1, key, p.n_kv, full_tile, p.mask_al4);
                    any_live = any_live || q8v_mask2_any_live(m1_u[nb]);
                }
            }
        }
        if (!__syncthreads_or(any_live)) {
            k_prefetched = false;
            continue;
        }

        // 2. Stage K[t] (only if not already prefetched) and dequant 32 rows into bank-swizzled sKV
        if (!k_prefetched) {
            q8v_stage_raw<IS_Q4, Q_WARPS>(raw_s, Kh, p.nbk1, k0, p.n_kv, tid);
            q8v_cp_wait0();
            __syncthreads();
        }
        k_prefetched = false;
        q8v_dequant_smem<IS_Q4, Q_WARPS>(sKV, raw, Kh, p.nbk1, k0, p.n_kv, tid);
        __syncthreads();

        // 3. Stage V[t] asynchronously into raw_s while computing Q @ K^T + softmax!
        q8v_stage_raw<IS_Q4, Q_WARPS>(raw_s, Vh, p.nbv1, k0, p.n_kv, tid);

        // 4. Q @ K^T across all 32 keys (two 16-key halves: S0 = keys 0..15, S1 = keys 16..31)
        uint32_t pa00 = 0, pa01 = 0, pa02 = 0, pa03 = 0;
        uint32_t pa10 = 0, pa11 = 0, pa12 = 0, pa13 = 0;
        if (warp_live) {
            float S[4][4];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                S[nb][0] = S[nb][1] = S[nb][2] = S[nb][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t q0, q1, q2, q3;
                if constexpr (Q_IN_SMEM) {
                    const uint4 qv = sQ[(warp * 8 + ks) * WARP_SIZE + lane];
                    q0 = qv.x; q1 = qv.y; q2 = qv.z; q3 = qv.w;
                } else {
                    q0 = qa[ks][0]; q1 = qa[ks][1]; q2 = qa[ks][2]; q3 = qa[ks][3];
                }
                const int j = 2 * ks + k_joff;
                const uint32_t s_off = (uint32_t) k_row * 256u + (uint32_t) (j ^ ldm_row) * 16u;
                uint32_t b00, b10, b01, b11;
                q8v_ldm_x4(b00, b10, b01, b11, sKV_s + s_off);
                q8v_mma(S[0], q0, q1, q2, q3, b00, b10);
                q8v_mma(S[1], q0, q1, q2, q3, b01, b11);
                q8v_ldm_x4(b00, b10, b01, b11, sKV_s + 16u * 256u + s_off);
                q8v_mma(S[2], q0, q1, q2, q3, b00, b10);
                q8v_mma(S[3], q0, q1, q2, q3, b01, b11);
            }
            if (p.logit_softcap != 0.0f) {
                const float cap  = p.logit_softcap;
                const float icap = 1.0f / cap;
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        S[nb][k] = cap * tanhf(S[nb][k] * icap);
                    }
                }
            }
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const float2 m0 = __half22float2(*reinterpret_cast<const half2 *>(&m0_u[nb]));
                const float2 m1 = __half22float2(*reinterpret_cast<const half2 *>(&m1_u[nb]));
                S[nb][0] += m0.x; S[nb][1] += m0.y;
                S[nb][2] += m1.x; S[nb][3] += m1.y;
            }

            // One online softmax + one O rescale per 32 KV tokens!
            float alpha[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float m01 = fmaxf(fmaxf(S[0][2 * i], S[0][2 * i + 1]), fmaxf(S[1][2 * i], S[1][2 * i + 1]));
                float m23 = fmaxf(fmaxf(S[2][2 * i], S[2][2 * i + 1]), fmaxf(S[3][2 * i], S[3][2 * i + 1]));
                float m   = fmaxf(m01, m23);
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, 2));
                const float mn = fmaxf(mx[i], m);
                const float mu = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = __expf(mx[i] - mu);
                mx[i] = mn;
                float psum = 0.0f;
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    const float e0 = __expf(S[nb][2 * i + 0] - mu);
                    const float e1 = __expf(S[nb][2 * i + 1] - mu);
                    S[nb][2 * i + 0] = e0;
                    S[nb][2 * i + 1] = e1;
                    psum += e0 + e1;
                }
                sm[i] = sm[i] * alpha[i] + psum;
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                O[j][0] *= alpha[0]; O[j][1] *= alpha[0];
                O[j][2] *= alpha[1]; O[j][3] *= alpha[1];
            }

            pa00 = q8v_h2u(S[0][0], S[0][1]);
            pa01 = q8v_h2u(S[0][2], S[0][3]);
            pa02 = q8v_h2u(S[1][0], S[1][1]);
            pa03 = q8v_h2u(S[1][2], S[1][3]);
            pa10 = q8v_h2u(S[2][0], S[2][1]);
            pa11 = q8v_h2u(S[2][2], S[2][3]);
            pa12 = q8v_h2u(S[3][0], S[3][1]);
            pa13 = q8v_h2u(S[3][2], S[3][3]);
        }

        // 5. Wait for V[t], dequant into sKV, prefetch K[t+1], compute O += P0 @ V[0..15] + P1 @ V[16..31]
        q8v_cp_wait0();
        __syncthreads();
        q8v_dequant_smem<IS_Q4, Q_WARPS>(sKV, raw, Vh, p.nbv1, k0, p.n_kv, tid);
        __syncthreads();

        if (t + 1 < t_end) {
            q8v_stage_raw<IS_Q4, Q_WARPS>(raw_s, Kh, p.nbk1, k0 + Q8V_KV_T, p.n_kv, tid);
            k_prefetched = true;
        }

        if (warp_live) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int j = 2 * u + v_joff;
                const uint32_t s_off = (uint32_t) v_row * 256u + (uint32_t) (j ^ ldm_row) * 16u;
                uint32_t b00, b10, b01, b11;
                q8v_ldm_x4_trans(b00, b10, b01, b11, sKV_s + s_off);
                q8v_mma(O[2 * u + 0], pa00, pa01, pa02, pa03, b00, b10);
                q8v_mma(O[2 * u + 1], pa00, pa01, pa02, pa03, b01, b11);
                q8v_ldm_x4_trans(b00, b10, b01, b11, sKV_s + 16u * 256u + s_off);
                q8v_mma(O[2 * u + 0], pa10, pa11, pa12, pa13, b00, b10);
                q8v_mma(O[2 * u + 1], pa10, pa11, pa12, pa13, b01, b11);
            }
        }
    }
    if (k_prefetched) {
        q8v_cp_wait0();
    }

    if (!warp_live) {
        return;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 1);
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 2);
    }

    if (p.n_cta == 1) {
        // Direct output write (no Op/Mp traffic, no combine launch)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i == 0 ? r0 : r1;
            if (r < R) {
                const int tok = r / p.g;
                const int h   = kvh * p.g + r % p.g;
                float M = mx[i];
                float L = sm[i];
                float scale_o = 1.0f;
                if (p.sinks) {
                    const float s  = p.sinks[h];
                    const float M2 = fmaxf(M, s);
                    const float f  = M == -INFINITY ? 0.0f : __expf(M - M2);
                    L       = L * f + __expf(s - M2);
                    scale_o = f;
                }
                const float inv = L > 0.0f ? (scale_o / L) : 0.0f;
                float * out = reinterpret_cast<float *>(p.dst + (int64_t) seq * p.nbd3 +
                                                        (int64_t) tok * p.nbd2 + (int64_t) h * p.nbd1);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    *reinterpret_cast<float2 *>(out + 8 * j + 2 * c) =
                        make_float2(O[j][2 * i + 0] * inv, O[j][2 * i + 1] * inv);
                }
            }
        }
    } else {
        const int64_t cta_base = ((int64_t) (seq * p.Hkv + kvh) * p.n_cta + cta_i) * R;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i == 0 ? r0 : r1;
            if (r < R) {
                if (c == 0) {
                    p.Mp[cta_base + r] = make_float2(mx[i], sm[i]);
                }
                if (mx[i] != -INFINITY) {
                    float * op = p.Op + (cta_base + r) * D;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        *reinterpret_cast<float2 *>(op + 8 * j + 2 * c) =
                            make_float2(O[j][2 * i + 0], O[j][2 * i + 1]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(128, 8)
k_fattn_q8v_combine(const float * __restrict__ Op, const float2 * __restrict__ Mp,
        const float * __restrict__ sinks, char * __restrict__ dst,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int n_cta, const int R, const int g, const int H, const int T, const int Hkv) {
    constexpr int D = Q8V_D;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx  = blockIdx.x * 4 + warp;
    if (idx >= H * T) {
        return;
    }
    const int h   = idx % H;
    const int j   = idx / H;
    const int seq = blockIdx.y;
    const int kvh = h / g;
    const int r   = j * g + h % g;
    const int64_t base = (int64_t) (seq * Hkv + kvh) * n_cta * R + r;

    float M = -INFINITY;
    for (int u = lane; u < n_cta; u += WARP_SIZE) {
        M = fmaxf(M, Mp[base + (int64_t) u * R].x);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        M = fmaxf(M, __shfl_xor_sync(0xFFFFFFFF, M, off));
    }

    float L = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (M != -INFINITY) {
        for (int u0 = 0; u0 < n_cta; u0 += WARP_SIZE) {
            const int nu = min(WARP_SIZE, n_cta - u0);
            const float2 msl = lane < nu ? Mp[base + (int64_t) (u0 + lane) * R] : make_float2(-INFINITY, 0.0f);
            for (int u = 0; u < nu; ++u) {
                const float msx = __shfl_sync(0xFFFFFFFF, msl.x, u);
                const float msy = __shfl_sync(0xFFFFFFFF, msl.y, u);
                if (msx != -INFINITY) {
                    const float f = __expf(msx - M);
                    const float4 ov = reinterpret_cast<const float4 *>(Op + (base + (int64_t) (u0 + u) * R) * D)[lane];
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
    }
    const float inv = L > 0.0f ? (1.0f / L) : 0.0f;
    *reinterpret_cast<float4 *>(dst + (int64_t) seq * nbd3 + (int64_t) j * nbd2 + (int64_t) h * nbd1 + 16 * lane) =
        make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

// measured on Ampere only: newer cards take it with an explicit GGML_CUDA_FATTN_Q8_VERIFY=1
static bool q8v_enabled(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_FATTN_Q8_VERIFY");
        return !e || !*e ? (ggml_defaults_legacy() ? 0 : -1) : (atoi(e) != 0 ? 1 : 0);
    }();
    return mode > 0 || (mode < 0 && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE);
}

static bool q8v_al_strides(const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return a % n == 0 && b % n == 0 && c % n == 0;
}

static bool q8v_al(const void * ptr, const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return (reinterpret_cast<uintptr_t>(ptr) % n) == 0 && q8v_al_strides(a, b, c, n);
}

static bool q8v_check_meta(const int device, const ggml_tensor * dst, const bool check_ptrs) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!q8v_enabled(cc) || !GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc) ||
            (size_t) Q8V_SMEM_B > ggml_cuda_info().devices[device].smpbo) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lse(dst) != nullptr || ggml_flash_attn_ext_is_inkrel(dst)) {
        return false;
    }
    // Decline any extra sources (SJ-KVaRN body/desc, LSA means/blocks/recall, kv_rows/LSE)
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    // Decline any extended op_params except GGML_FA_MASK_ARBITRARY_BIT (TREE1SEQ arbitrary tree masks, bit 30 of [13])
    for (int i = 4; i < (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)); ++i) {
        int32_t v = ggml_get_op_params_i32(dst, i);
        if (i == GGML_FA_MASK_ARBITRARY_PARAM) {
            v &= ~GGML_FA_MASK_ARBITRARY_BIT;
        }
        if (v != 0) {
            return false;
        }
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    if (!Q || !K || !V || !mask || dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 ||
            mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (snk && (snk->type != GGML_TYPE_F32 || snk->nb[0] != sizeof(float) || snk->ne[0] != Q->ne[2])) {
        return false;
    }
    const bool is_q8 = K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0;
    const bool is_q4 = K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0;
    if (!is_q8 && !is_q4) {
        return false;
    }
    if (Q->ne[0] != Q8V_D || K->ne[0] != Q8V_D || V->ne[0] != Q8V_D) {
        return false;
    }
    if (K->ne[1] < 1 || K->ne[1] > INT_MAX || K->ne[1] != V->ne[1] ||
            K->ne[2] < 1 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] ||
            Q->ne[1] < 1 || Q->ne[1] > 32 ||
            Q->ne[2] < 1 || Q->ne[2] > INT_MAX || Q->ne[2] % K->ne[2] != 0 ||
            Q->ne[3] < 1 || Q->ne[3] > 65535 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (dst->ne[0] != Q8V_D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->ne[3] != Q->ne[3]) {
        return false;
    }
    float max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    const int64_t g64 = Q->ne[2] / K->ne[2];
    const int64_t R64 = g64 * Q->ne[1];
    // For single-token narrow-GQA (T==1 && R < 8), stock fattn-vec already reads Q8_0 natively without F16 conversion.
    // For T >= 2 (all verify / multi-query paths) or R >= 8 (GQA >= 8 decode), Tensor Core direct Q8_0 dominates.
    if (R64 < 8 && Q->ne[1] == 1) {
        return false;
    }
    if (R64 > 2048) {
        return false;
    }
    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int S    = (int) Q->ne[3];
    const int n_kv = (int) K->ne[1];
    if (mask->ne[0] < n_kv || mask->ne[1] < T || mask->ne[2] < 1 || mask->ne[3] < 1 ||
            H % mask->ne[2] != 0 || S % mask->ne[3] != 0) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) ||
            V->nb[0] != ggml_type_size(V->type) || dst->nb[0] != sizeof(float) ||
            mask->nb[0] != sizeof(half)) {
        return false;
    }
    if (check_ptrs) {
        if (!q8v_al(Q->data, Q->nb[1], Q->nb[2], Q->nb[3], 16) ||
                !q8v_al(K->data, K->nb[1], K->nb[2], K->nb[3], 8) ||
                !q8v_al(V->data, V->nb[1], V->nb[2], V->nb[3], 8) ||
                !q8v_al(dst->data, dst->nb[1], dst->nb[2], dst->nb[3], 16)) {
            return false;
        }
    } else {
        if (!q8v_al_strides(Q->nb[1], Q->nb[2], Q->nb[3], 16) ||
                !q8v_al_strides(K->nb[1], K->nb[2], K->nb[3], 8) ||
                !q8v_al_strides(V->nb[1], V->nb[2], V->nb[3], 8) ||
                !q8v_al_strides(dst->nb[1], dst->nb[2], dst->nb[3], 16)) {
            return false;
        }
    }
    return true;
}

template <bool IS_Q4, int Q_WARPS>
static void q8v_launch(const dim3 grid, const q8v_params & p, cudaStream_t stream) {
    constexpr size_t smem_b = Q8V_SMEM_B + (Q_WARPS >= 4 ? (size_t) Q_WARPS * 4096u : 0u);
    k_fattn_q8_verify<IS_Q4, Q_WARPS><<<grid, Q_WARPS * WARP_SIZE, smem_b, stream>>>(p);
}

} // namespace

bool ggml_cuda_fattn_q8_verify_would_run(int device, const ggml_tensor * dst) {
    return q8v_check_meta(device, dst, /*check_ptrs=*/false);
}

bool ggml_cuda_fattn_q8_verify_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!q8v_check_meta(ctx.device, dst, /*check_ptrs=*/true)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];

    const bool is_q4 = K->type == GGML_TYPE_Q4_0;
    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int Hkv  = (int) K->ne[2];
    const int S    = (int) Q->ne[3];
    const int g    = H / Hkv;
    const int n_kv = (int) K->ne[1];
    const int R    = g * T;

    const int q_warps = R > 64 ? 8 : (R > 32 ? 4 : 2);
    const int rows_per_cta = 16 * q_warps;
    const int n_qblk = (R + rows_per_cta - 1) / rows_per_cta;
    if ((int64_t) Hkv * n_qblk > 65535) {
        return false;
    }

    static const int min_tiles = []() {
        const char * e = std::getenv("GGML_CUDA_FATTN_Q8V_MIN_TILES");
        return (e && *e) ? std::max(2, std::atoi(e)) : 12;
    }();
    static const int max_cta = []() {
        const char * e = std::getenv("GGML_CUDA_FATTN_Q8V_MAX_CTA");
        return (e && *e) ? std::max(1, std::atoi(e)) : 128;
    }();
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int NT  = (n_kv + Q8V_KV_T - 1) / Q8V_KV_T;
    const int ctas_per_sm = q_warps == 8 ? 2 : (q_warps == 4 ? 4 : 6);
    const int target_ctas = nsm * ctas_per_sm;
    int n_cta = 1;
    if (NT >= min_tiles * 2) {
        n_cta = std::max(1, target_ctas / std::max(1, S * Hkv * n_qblk));
        n_cta = std::min(n_cta, std::max(1, NT / min_tiles));
        n_cta = std::min(n_cta, max_cta);
    }

    float scale, softcap;
    memcpy(&scale,   (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));

    ggml_cuda_pool_alloc<float>  Op(ctx.pool());
    ggml_cuda_pool_alloc<float2> Mp(ctx.pool());
    if (n_cta > 1) {
        Op.alloc((size_t) S * Hkv * n_cta * R * Q8V_D);
        Mp.alloc((size_t) S * Hkv * n_cta * R);
    }

    q8v_params p;
    p.Q = (const char *) Q->data;    p.nbq1 = Q->nb[1];    p.nbq2 = Q->nb[2];    p.nbq3 = Q->nb[3];
    p.K = (const char *) K->data;    p.nbk1 = K->nb[1];    p.nbk2 = K->nb[2];    p.nbk3 = K->nb[3];
    p.V = (const char *) V->data;    p.nbv1 = V->nb[1];    p.nbv2 = V->nb[2];    p.nbv3 = V->nb[3];
    p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2]; p.nbm3 = mask->nb[3];
    p.sinks = snk ? (const float *) snk->data : nullptr;
    p.dst   = (char *) dst->data;    p.nbd1 = dst->nb[1];  p.nbd2 = dst->nb[2];  p.nbd3 = dst->nb[3];
    p.ne32  = (int) mask->ne[2];     p.ne33 = (int) mask->ne[3];
    p.mask_al4 = q8v_al(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 4);
    p.n_kv = n_kv; p.T = T; p.g = g; p.H = H; p.Hkv = Hkv; p.n_cta = n_cta; p.n_qblk = n_qblk; p.R = R;
    p.scale = scale; p.logit_softcap = softcap;
    p.Op = n_cta > 1 ? Op.get() : nullptr;
    p.Mp = n_cta > 1 ? Mp.get() : nullptr;

    static std::atomic<int> logged_epoch{-1};
    const int ep = ggml_log_once_epoch();
    if (logged_epoch.exchange(ep) != ep) {
        GGML_LOG_INFO("[Q8-VERIFY] direct %s KV verify FA engaged (D=128, T=%d, g=%d, Hkv=%d, S=%d, n_kv=%d, n_qblk=%d, n_cta=%d, Q_WARPS=%d; GGML_CUDA_FATTN_Q8_VERIFY=0 off)\n",
                is_q4 ? "Q4_0" : "Q8_0", T, g, Hkv, S, n_kv, n_qblk, n_cta, q_warps);
    }

    cudaStream_t stream = ctx.stream();
    const dim3 grid(n_cta, Hkv * n_qblk, S);
    if (is_q4) {
        if (q_warps == 8)      q8v_launch<true, 8>(grid, p, stream);
        else if (q_warps == 4) q8v_launch<true, 4>(grid, p, stream);
        else                   q8v_launch<true, 2>(grid, p, stream);
    } else {
        if (q_warps == 8)      q8v_launch<false, 8>(grid, p, stream);
        else if (q_warps == 4) q8v_launch<false, 4>(grid, p, stream);
        else                   q8v_launch<false, 2>(grid, p, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    if (n_cta > 1) {
        const dim3 cgrid((H * T + 3) / 4, S, 1);
        k_fattn_q8v_combine<<<cgrid, 128, 0, stream>>>(
            Op.get(), Mp.get(), p.sinks,
            (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3],
            n_cta, R, g, H, T, Hkv);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}
