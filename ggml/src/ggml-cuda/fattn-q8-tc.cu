// Fast SM 8.6 Tensor Core Q8_0 / Q4_0 KV decode attention (D=128, g*T <= 32).
// - Shares every quantized K/V read across all GQA heads x T tokens (e.g. DSpark L1: 24 queries in 1 pass!)
// - Coalesced cp.async.ca staging of raw Q8_0 (136 B/row) / Q4_0 (72 B/row) into SMEM overlapped with MMA
// - Inline dequant to bank-swizzled F16 SMEM + ldmatrix.x4 / ldmatrix.x4.trans + m16n8k16 F16 MMA
// - In-CTA 2-warp SMEM reduction + single-wave 4-warp/CTA parallel combine

#include "fattn-q8-tc.cuh"
#include "ggml-inkrel.h"

#include <climits>
#include <cstdlib>
#include <cstdint>
#include <cmath>

namespace {

constexpr int FQ8_D     = 128;
constexpr int FQ8_WARPS = 4; // 2 Q-groups (rows 0..15, 16..31) x 2 KV-strips (tokens 0..15, 16..31)
constexpr int FQ8_KV_T  = 32;
constexpr int FQ8_SKV_B = FQ8_KV_T * FQ8_D * 2; // 8192 B bank-swizzled F16 K or V
constexpr int FQ8_RAW_B = FQ8_KV_T * 136;       // 4352 B raw Q8_0 (or 2304 B Q4_0)
// End-of-kernel 2-warp reduction reuses SMEM: 512 B sMp + 2 * 8 * 128 * 4 = 8192 B -> 8704 B <= 12544 B
constexpr int FQ8_SMEM_B = FQ8_SKV_B + FQ8_RAW_B; // 12544 B

struct fq8_params {
    const char * Q; int64_t nbq1, nbq2, nbq3;
    const char * K; int64_t nbk1, nbk2, nbk3;
    const char * V; int64_t nbv1, nbv2, nbv3;
    const char * M; int64_t nbm1, nbm2, nbm3;
    int ne32, ne33;
    int mask_al4;
    int n_kv, T, g, H, Hkv, n_cta, R_pad;
    float scale;
    float logit_softcap;
    float  * Op; // [S][Hkv][n_cta][R_pad][D]
    float2 * Mp; // [S][Hkv][n_cta][R_pad]
};

static __device__ __forceinline__ void fq8_mma(float (&c)[4], const uint32_t a0, const uint32_t a1,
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

static __device__ __forceinline__ void fq8_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_ldm_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
        const uint32_t saddr) {
#ifdef AMPERE_MMA_AVAILABLE
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, saddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_cp8(const uint32_t saddr, const void * gaddr) {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(saddr), "l"(gaddr) : "memory");
#else
    GGML_UNUSED_VARS(saddr, gaddr);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void fq8_cp_commit() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

static __device__ __forceinline__ void fq8_cp_wait0() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint32_t fq8_h2u(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t *>(&h);
}

static __device__ __forceinline__ void fq8_i8x4_h2(const uint32_t q, half2 & h0, half2 & h1) {
    const uint32_t u  = q ^ 0x80808080u;
    const uint32_t r0 = __byte_perm(u, 0x00000064u, 0x4140);
    const uint32_t r1 = __byte_perm(u, 0x00000064u, 0x4342);
    constexpr uint32_t BIAS = 0x64806480u; // 1024 + 128 = 1152.0 in FP16
    h0 = __hsub2(*reinterpret_cast<const half2 *>(&r0), *reinterpret_cast<const half2 *>(&BIAS));
    h1 = __hsub2(*reinterpret_cast<const half2 *>(&r1), *reinterpret_cast<const half2 *>(&BIAS));
}

template <bool IS_Q4>
static __device__ __forceinline__ void fq8_stage_raw(
        const uint32_t raw_s, const char * __restrict__ src, const int64_t nb1,
        const int k0, const int n_kv, const int tid) {
    constexpr int ROW_B = IS_Q4 ? 72 : 136;
    constexpr int ROW_Q = ROW_B / 8; // 9 (Q4_0) or 17 (Q8_0) 8-byte chunks per row
    constexpr int TOT_Q = FQ8_KV_T * ROW_Q;
    for (int idx = tid; idx < TOT_Q; idx += FQ8_WARPS * WARP_SIZE) {
        const int row = idx / ROW_Q;
        const int q   = idx - row * ROW_Q;
        const int key = k0 + row < n_kv ? k0 + row : n_kv - 1;
        fq8_cp8(raw_s + (uint32_t) idx * 8u, src + (int64_t) key * nb1 + q * 8);
    }
    fq8_cp_commit();
}

template <bool IS_Q4>
static __device__ __forceinline__ void fq8_dequant_smem(
        char * __restrict__ sKV, const char * __restrict__ raw_s, const int tid) {
    // 32 rows x 4 blocks = 128 blocks -> 1 thread = 1 block!
    const int row = tid >> 2;
    const int blk = tid & 3;
    constexpr int ROW_B = IS_Q4 ? 72 : 136;
    constexpr int BLK_B = IS_Q4 ? 18 : 34;
    const char * b = raw_s + row * ROW_B + blk * BLK_B;
    const half2 dh2 = __half2half2(*reinterpret_cast<const half *>(b));
    char * dst_row = sKV + row * 256;
    const int sw = row & 7;
    if constexpr (!IS_Q4) {
        if ((blk & 1) == 1) {
            // b+2 is 4-byte aligned (offsets 36, 104 within 4-byte aligned row): direct 32-bit LDS
            const uint32_t * qs32 = reinterpret_cast<const uint32_t *>(b + 2);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int j = 4 * blk + g;
                half2 * out = reinterpret_cast<half2 *>(dst_row + (j ^ sw) * 16);
                half2 a0, a1, a2, a3;
                fq8_i8x4_h2(qs32[2 * g + 0], a0, a1);
                fq8_i8x4_h2(qs32[2 * g + 1], a2, a3);
                out[0] = __hmul2(dh2, a0);
                out[1] = __hmul2(dh2, a1);
                out[2] = __hmul2(dh2, a2);
                out[3] = __hmul2(dh2, a3);
            }
        } else {
            // b is 4-byte aligned (offsets 0, 68): 9 aligned 32-bit LDS + funnelshift (0 LDS.U16)
            const uint32_t * w = reinterpret_cast<const uint32_t *>(b);
            uint32_t prev = w[0];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int j = 4 * blk + g;
                half2 * out = reinterpret_cast<half2 *>(dst_row + (j ^ sw) * 16);
                const uint32_t cur0 = w[2 * g + 1];
                const uint32_t cur1 = w[2 * g + 2];
                const uint32_t q0 = __funnelshift_r(prev, cur0, 16);
                const uint32_t q1 = __funnelshift_r(cur0, cur1, 16);
                prev = cur1;
                half2 a0, a1, a2, a3;
                fq8_i8x4_h2(q0, a0, a1);
                fq8_i8x4_h2(q1, a2, a3);
                out[0] = __hmul2(dh2, a0);
                out[1] = __hmul2(dh2, a1);
                out[2] = __hmul2(dh2, a2);
                out[3] = __hmul2(dh2, a3);
            }
        }
    } else {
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

template <bool IS_Q4, bool TWO_QG>
static __global__ void __launch_bounds__(FQ8_WARPS * WARP_SIZE, 3)
k_fattn_q8_tc_decode(const fq8_params p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    extern __shared__ __align__(16) char smem[];
    constexpr int D = FQ8_D;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qg     = TWO_QG ? (warp >> 1) : 0; // Q-group: 0 (rows 0..15) or 1 (rows 16..31)
    const int ks_w   = TWO_QG ? (warp & 1)  : (warp & 1); // KV sub-strip: 0 (0..15) or 1 (16..31)
    const int cta_i  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int seq    = blockIdx.z;
    const int c      = lane & 3;
    const int ln     = lane >> 2;
    const int R      = p.g * p.T;
    const int q_off  = qg * 16;
    const int r0     = q_off + ln;
    const int r1     = q_off + ln + 8;

    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = i == 0 ? r0 : r1;
        const bool live = r < R;
        const int rc = live ? r : R - 1;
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
            qa[ks][0 + i] = fq8_h2u(v0.x * p.scale, v0.y * p.scale);
            qa[ks][2 + i] = fq8_h2u(v1.x * p.scale, v1.y * p.scale);
        }
    }

    const int rc0 = r0 < R ? r0 : R - 1;
    const int rc1 = r1 < R ? r1 : R - 1;
    const int tok0 = rc0 / p.g, h0 = kvh * p.g + rc0 % p.g;
    const int tok1 = rc1 / p.g, h1 = kvh * p.g + rc1 % p.g;
    const char * Mseq = p.M + (int64_t) (seq % p.ne33) * p.nbm3;
    const half * mrow0 = reinterpret_cast<const half *>(Mseq + (int64_t) (h0 % p.ne32) * p.nbm2 + (int64_t) tok0 * p.nbm1);
    const half * mrow1 = reinterpret_cast<const half *>(Mseq + (int64_t) (h1 % p.ne32) * p.nbm2 + (int64_t) tok1 * p.nbm1);

    const char * Kh = p.K + seq * p.nbk3 + kvh * p.nbk2;
    const char * Vh = p.V + seq * p.nbv3 + kvh * p.nbv2;

    char * sKV = smem;
    char * raw = smem + FQ8_SKV_B;
    const uint32_t sKV_s = (uint32_t) __cvta_generic_to_shared(sKV);
    const uint32_t raw_s = (uint32_t) __cvta_generic_to_shared(raw);

    const int ldm_m   = lane >> 3;
    const int ldm_row = lane & 7;
    const int k_row   = ((ldm_m >> 1) << 3) + ldm_row;
    const int k_joff  = ldm_m & 1;
    const int v_row   = ((ldm_m & 1) << 3) + ldm_row;
    const int v_joff  = ldm_m >> 1;

    const int NT = (p.n_kv + FQ8_KV_T - 1) / FQ8_KV_T;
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
        const int k0 = FQ8_KV_T * t;
        const int kw0 = k0 + 16 * ks_w;
        const bool full_w = kw0 + 16 <= p.n_kv;

        // 1. Read mask for this warp's 16-token sub-strip; CTA skips tile only if ALL warps dead
        float2 mk[2][2];
        bool any_live = false;
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int key = kw0 + 8 * nb + 2 * c;
                const half * mr = i == 0 ? mrow0 : mrow1;
                if (full_w && p.mask_al4) {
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
        if (!__syncthreads_or(any_live)) {
            if (k_prefetched) {
                fq8_cp_wait0();
                k_prefetched = false;
            }
            continue;
        }

        // 2. Wait for prefetched K[t] (or stage if first live tile), then dequant K into sKV
        if (!k_prefetched) {
            fq8_stage_raw<IS_Q4>(raw_s, Kh, p.nbk1, k0, p.n_kv, tid);
        }
        fq8_cp_wait0();
        __syncthreads();
        k_prefetched = false;
        fq8_dequant_smem<IS_Q4>(sKV, raw, tid);
        __syncthreads();

        // 3. Stage V (32 rows) into raw_s while computing S = Q K^T + softmax!
        fq8_stage_raw<IS_Q4>(raw_s, Vh, p.nbv1, k0, p.n_kv, tid);

        // 4. S = Q K^T on this warp's 16-token sub-strip (shared between qg=0 and qg=1!)
        const uint32_t sK_w = sKV_s + (uint32_t) (16 * ks_w) * 256u;
        float S[2][4];
        S[0][0] = S[0][1] = S[0][2] = S[0][3] = 0.0f;
        S[1][0] = S[1][1] = S[1][2] = S[1][3] = 0.0f;
        if (!TWO_QG && warp >= 2) {
            // Single Q-group with 4 warps: warps 2,3 don't duplicate work (handled only when TWO_QG==true)
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int j = 2 * ks + k_joff;
                uint32_t b00, b10, b01, b11;
                fq8_ldm_x4(b00, b10, b01, b11, sK_w + k_row * 256u + (uint32_t) (j ^ (k_row & 7)) * 16u);
                fq8_mma(S[0], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b00, b10);
                fq8_mma(S[1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b01, b11);
            }
            if (p.logit_softcap != 0.0f) {
                const float cap = p.logit_softcap;
                const float icap = 1.0f / cap;
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        S[nb][k] = cap * tanhf(S[nb][k] * icap);
                    }
                }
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
        }

        const uint32_t pa0 = fq8_h2u(S[0][0], S[0][1]);
        const uint32_t pa1 = fq8_h2u(S[0][2], S[0][3]);
        const uint32_t pa2 = fq8_h2u(S[1][0], S[1][1]);
        const uint32_t pa3 = fq8_h2u(S[1][2], S[1][3]);

        // 5. Wait for V raw staging, dequant into sKV, prefetch K[t+1] into raw_s, compute O += P V!
        fq8_cp_wait0();
        __syncthreads();
        fq8_dequant_smem<IS_Q4>(sKV, raw, tid);
        __syncthreads();

        if (t + 1 < t_end) {
            fq8_stage_raw<IS_Q4>(raw_s, Kh, p.nbk1, k0 + FQ8_KV_T, p.n_kv, tid);
            k_prefetched = true;
        }

        if (!(!TWO_QG && warp >= 2)) {
            const uint32_t sV_w = sKV_s + (uint32_t) (16 * ks_w) * 256u;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int j = 2 * u + v_joff;
                uint32_t b00, b10, b01, b11;
                fq8_ldm_x4_trans(b00, b10, b01, b11, sV_w + v_row * 256u + (uint32_t) (j ^ (v_row & 7)) * 16u);
                fq8_mma(O[2 * u + 0], pa0, pa1, pa2, pa3, b00, b10);
                fq8_mma(O[2 * u + 1], pa0, pa1, pa2, pa3, b01, b11);
            }
        }
    }
    if (k_prefetched) {
        fq8_cp_wait0();
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 1);
        sm[i] += __shfl_xor_sync(0xFFFFFFFF, sm[i], 2);
    }

    // In-CTA 2-warp reduction per Q-group (merges ks_w=0 and ks_w=1 -> 1 CTA partial!)
    // SMEM layout: sMp[4][16] = 512 B; sOp[4][4][128] = 8192 B -> 4 rows per pass x 4 passes = 16 rows!
    float2 * sMp = reinterpret_cast<float2 *>(smem);
    float  * sOp = reinterpret_cast<float  *>(smem + 512);
    if (c == 0) {
        sMp[warp * 16 + ln]     = make_float2(mx[0], sm[0]);
        sMp[warp * 16 + ln + 8] = make_float2(mx[1], sm[1]);
    }
    const int64_t cta_base = ((int64_t) (seq * p.Hkv + kvh) * p.n_cta + cta_i) * p.R_pad;

    // 2 halves (i=0: rows 0..7, i=1: rows 8..15); within each half do 2 passes of 4 rows (sub=0: ln 0..3, sub=1: ln 4..7)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r_loc = 8 * i + 4 * sub + (ln & 3);
            if ((ln >> 2) == sub && q_off + r_loc < R && (TWO_QG || warp < 2)) {
                float * so = sOp + (warp * 4 + (ln & 3)) * D;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    *reinterpret_cast<float2 *>(so + 8 * j + 2 * c) = make_float2(O[j][2 * i + 0], O[j][2 * i + 1]);
                }
            }
            __syncthreads();

            // 4 warps cooperatively reduce 4 rows x (TWO_QG ? 2 : 1) Q-groups:
            // warp 0,1 reduce qg=0 (2 rows each); warp 2,3 reduce qg=1 (2 rows each)
            if (TWO_QG || warp < 2) {
                const int w0 = qg * 2;
                const int w1 = w0 + 1;
#pragma unroll
                for (int p_row = 0; p_row < 2; ++p_row) {
                    const int rl4 = (warp & 1) * 2 + p_row; // 0..3
                    const int r_in_tile = 8 * i + 4 * sub + rl4;
                    const int r_glob = q_off + r_in_tile;
                    if (r_glob < R) {
                        const float2 m0 = sMp[w0 * 16 + r_in_tile];
                        const float2 m1 = sMp[w1 * 16 + r_in_tile];
                        const float M = fmaxf(m0.x, m1.x);
                        float L = 0.0f;
                        if (M != -INFINITY) {
                            const float f0 = m0.x != -INFINITY ? __expf(m0.x - M) : 0.0f;
                            const float f1 = m1.x != -INFINITY ? __expf(m1.x - M) : 0.0f;
                            L = f0 * m0.y + f1 * m1.y;
                            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (f0 != 0.0f) {
                                const float4 v = reinterpret_cast<const float4 *>(sOp + (w0 * 4 + rl4) * D)[lane];
                                acc.x += f0 * v.x; acc.y += f0 * v.y; acc.z += f0 * v.z; acc.w += f0 * v.w;
                            }
                            if (f1 != 0.0f) {
                                const float4 v = reinterpret_cast<const float4 *>(sOp + (w1 * 4 + rl4) * D)[lane];
                                acc.x += f1 * v.x; acc.y += f1 * v.y; acc.z += f1 * v.z; acc.w += f1 * v.w;
                            }
                            reinterpret_cast<float4 *>(p.Op + (cta_base + r_glob) * D)[lane] = acc;
                        }
                        if (lane == 0) {
                            p.Mp[cta_base + r_glob] = make_float2(M, L);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(128, 8)
k_fattn_q8_tc_combine(const float * __restrict__ Op, const float2 * __restrict__ Mp,
        const float * __restrict__ sinks, char * __restrict__ dst,
        const int64_t nbd1, const int64_t nbd2, const int64_t nbd3,
        const int n_cta, const int R_pad, const int g, const int H, const int T, const int Hkv) {
    constexpr int D = FQ8_D;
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
    const int64_t base = (int64_t) (seq * Hkv + kvh) * n_cta * R_pad + r;

    float M = -INFINITY;
    for (int u = lane; u < n_cta; u += WARP_SIZE) {
        M = fmaxf(M, Mp[base + (int64_t) u * R_pad].x);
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
    }
    const float inv = L > 0.0f ? (1.0f / L) : 0.0f;
    *reinterpret_cast<float4 *>(dst + seq * nbd3 + j * nbd2 + h * nbd1 + 16 * lane) =
        make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

static bool fq8_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FATTN_Q8_TC");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static bool fq8_al(const void * ptr, const int64_t a, const int64_t b, const int64_t c, const int64_t n) {
    return (reinterpret_cast<uintptr_t>(ptr) % n) == 0 && a % n == 0 && b % n == 0 && c % n == 0;
}

} // namespace

bool ggml_cuda_fattn_q8_tc_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!fq8_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !cp_async_available(cc) ||
            (size_t) FQ8_SMEM_B > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lse(dst) != nullptr || ggml_flash_attn_ext_is_inkrel(dst)) {
        return false;
    }
    // Decline any extra sources (SJ-KVaRN body/desc, LSA means/blocks/recall, kv_rows/LSE) or extended op params.
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    for (int i = 4; i < (int) (GGML_MAX_OP_PARAMS / sizeof(int32_t)); ++i) {
        if (ggml_get_op_params_i32(dst, i) != 0) {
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
    if (Q->ne[0] != FQ8_D || K->ne[0] != FQ8_D || V->ne[0] != FQ8_D) {
        return false;
    }
    if (K->ne[1] < 1 || K->ne[1] > INT_MAX || K->ne[1] != V->ne[1] ||
            K->ne[2] < 1 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] ||
            Q->ne[1] < 1 || Q->ne[1] > 32 ||
            Q->ne[2] < 1 || Q->ne[2] > INT_MAX || Q->ne[2] % K->ne[2] != 0 ||
            Q->ne[3] < 1 || Q->ne[3] > 65535 || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (dst->ne[0] != FQ8_D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->ne[3] != Q->ne[3]) {
        return false;
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    const int64_t g64 = Q->ne[2] / K->ne[2];
    const int64_t R64 = g64 * Q->ne[1];
    if (R64 < 1 || R64 > 32) {
        return false;
    }
    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int Hkv  = (int) K->ne[2];
    const int S    = (int) Q->ne[3];
    const int g    = (int) g64;
    const int n_kv = (int) K->ne[1];
    const int R    = (int) R64;
    if (mask->ne[0] < n_kv || mask->ne[1] < T || mask->ne[2] < 1 || mask->ne[3] < 1 ||
            H % mask->ne[2] != 0 || S % mask->ne[3] != 0) {
        return false;
    }
    if (!fq8_al(Q->data, Q->nb[1], Q->nb[2], Q->nb[3], 16) || Q->nb[0] != sizeof(float) ||
            !fq8_al(K->data, K->nb[1], K->nb[2], K->nb[3], 8) || K->nb[0] != ggml_type_size(K->type) ||
            !fq8_al(V->data, V->nb[1], V->nb[2], V->nb[3], 8) || V->nb[0] != ggml_type_size(V->type) ||
            !fq8_al(dst->data, dst->nb[1], dst->nb[2], dst->nb[3], 16) || dst->nb[0] != sizeof(float) ||
            mask->nb[0] != sizeof(half)) {
        return false;
    }

    const int nsm  = ggml_cuda_info().devices[ctx.device].nsm;
    const int NT   = (n_kv + FQ8_KV_T - 1) / FQ8_KV_T;
    const int target_ctas = nsm * 3; // 3 CTAs/SM = 246 CTAs on RTX 3090
    int n_cta = std::max(1, target_ctas / std::max(1, S * Hkv));
    n_cta = std::min(n_cta, std::max(1, NT / 2));
    n_cta = std::min(n_cta, 64);
    const int R_pad = R > 16 ? 32 : 16;

    ggml_cuda_pool_alloc<float>  Op(ctx.pool(), (size_t) S * Hkv * n_cta * R_pad * FQ8_D);
    ggml_cuda_pool_alloc<float2> Mp(ctx.pool(), (size_t) S * Hkv * n_cta * R_pad);

    fq8_params p;
    p.Q = (const char *) Q->data; p.nbq1 = Q->nb[1]; p.nbq2 = Q->nb[2]; p.nbq3 = Q->nb[3];
    p.K = (const char *) K->data; p.nbk1 = K->nb[1]; p.nbk2 = K->nb[2]; p.nbk3 = K->nb[3];
    p.V = (const char *) V->data; p.nbv1 = V->nb[1]; p.nbv2 = V->nb[2]; p.nbv3 = V->nb[3];
    p.M = (const char *) mask->data; p.nbm1 = mask->nb[1]; p.nbm2 = mask->nb[2]; p.nbm3 = mask->nb[3];
    p.ne32 = (int) mask->ne[2]; p.ne33 = (int) mask->ne[3];
    p.mask_al4 = fq8_al(mask->data, mask->nb[1], mask->nb[2], mask->nb[3], 4);
    p.n_kv = n_kv; p.T = T; p.g = g; p.H = H; p.Hkv = Hkv; p.n_cta = n_cta; p.R_pad = R_pad;
    p.scale = scale; p.logit_softcap = softcap;
    p.Op = Op.get(); p.Mp = Mp.get();

    cudaStream_t stream = ctx.stream();
    const dim3 grid(n_cta, Hkv, S);
    const bool two_qg = R > 16;
    if (is_q4) {
        if (two_qg) {
            k_fattn_q8_tc_decode<true, true><<<grid, FQ8_WARPS * WARP_SIZE, FQ8_SMEM_B, stream>>>(p);
        } else {
            k_fattn_q8_tc_decode<true, false><<<grid, FQ8_WARPS * WARP_SIZE, FQ8_SMEM_B, stream>>>(p);
        }
    } else {
        if (two_qg) {
            k_fattn_q8_tc_decode<false, true><<<grid, FQ8_WARPS * WARP_SIZE, FQ8_SMEM_B, stream>>>(p);
        } else {
            k_fattn_q8_tc_decode<false, false><<<grid, FQ8_WARPS * WARP_SIZE, FQ8_SMEM_B, stream>>>(p);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3 cgrid((H * T + 3) / 4, S, 1);
    k_fattn_q8_tc_combine<<<cgrid, 128, 0, stream>>>(
        Op.get(), Mp.get(), snk ? (const float *) snk->data : nullptr,
        (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3],
        n_cta, R_pad, g, H, T, Hkv);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
