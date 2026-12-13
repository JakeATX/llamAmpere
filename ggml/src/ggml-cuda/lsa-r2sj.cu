// GGML_OP_LSA_R2_MASS SJ-KVaRN 4/4 K-only scorer (opt-in LLAMA_LSA_R2_SJ=1; see ggml.h).
// Single-pass K-only read over 128-cell chunks (never touches V payload or V metadata):
//   - Dead records and dead 16-cell strips are skipped before any K load.
//   - Sealed 4/4 body records: 2-term int8 Q' fold + Ampere mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32
//     directly on raw 4-bit fragment-ordered k_payload strips (no dequantization of codes).
//   - Exact sink [0, S) and ring [B, n_kv) rows (F16 / Q8_0 / TQ6_0, optional appended F16 sink): warp-uniform
//     fp32 decode + dot.
//   - Finishes via shared deterministic ggml_cuda_lsa_r2m_finish (no atomics, fixed reduction order).

#include "lsa-r2sj.cuh"
#include "lsa-r2mass.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "qsa-resident.cuh"
#include "turbo-quant.cuh"
#include "../ggml-sjkvarn.h"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int LSA_R2SJ_D        = 256;
static constexpr int LSA_R2SJ_G        = 128;
static constexpr int LSA_R2SJ_NTC      = 16;
static constexpr int LSA_R2SJ_WARPS    = 4;
static constexpr int LSA_R2SJ_MAX_T    = 8;
static constexpr int LSA_R2SJ_MAX_COLS = 64;

// Shared memory layout (fixed 25,872 B <= 48 KiB smpb -> 3 CTAs/SM on Ampere):
//   s_strip  [8 * 512] uint32_t = 16,384 B (live body strips; aliased with s_act[128] on exact chunks)
//   s_kscale [256]     half     =    512 B
//   s_kzero  [256]     half     =    512 B
//   s_ktok   [128]     half     =    256 B
//   s_logits [8 * 128] float    =  4,096 B (current 8-column nt tile)
//   s_msk    [8 * 128] float    =  4,096 B (shortlist mask for T <= 8 rows)
//   s_live   [4]       uint32_t =     16 B
static constexpr size_t LSA_R2SJ_SMEM_BYTES =
    (size_t) 8 * 512 * sizeof(uint32_t) +
    (size_t) (256 + 256 + 128) * sizeof(half) +
    (size_t) (8 * 128 + 8 * 128) * sizeof(float) +
    (size_t) 4 * sizeof(uint32_t);

static __device__ __forceinline__ void lsa_r2sj_imma_u8s8(
        int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ float lsa_r2sj_tq6_shfl(const float tq6_mag, const int idx) {
    const int neg = ((idx >> 5) & 1) - 1;
    const float v = __shfl_sync(0xffffffffu, tq6_mag, (idx ^ neg) & 31, 32);
    return __uint_as_float(__float_as_uint(v) ^ ((uint32_t) neg & 0x80000000u));
}

// Warp-uniform fp32 decode of 2 consecutive channels at `pair` (0..127) from an exact sink/ring row.
static __device__ __forceinline__ float2 lsa_r2sj_decode_exact_pair(
        const char * row, const int pair, const int row_type, const float tq6_mag) {
    if (row_type == GGML_TYPE_TQ6_0) {
        const block_tq6_0 * b = ((const block_tq6_0 *) row) + pair / (QK_TQ6 / 2);
        const int i = 2 * (pair % (QK_TQ6 / 2));
        const float norm = __half2float(b->norm);
        const int qs = b->qs[i / 2];
        const int qh = b->qh[i / 4] >> ((i % 4) * 2);
        const int q0 = (qs & 0xF) | ((qh & 3) << 4);
        const int q1 = (qs >> 4)  | (((qh >> 2) & 3) << 4);
        return make_float2(lsa_r2sj_tq6_shfl(tq6_mag, q0) * norm, lsa_r2sj_tq6_shfl(tq6_mag, q1) * norm);
    }
    if (row_type == GGML_TYPE_F16) {
        return __half22float2(((const half2 *) row)[pair]);
    }
    const block_q8_0 & b = ((const block_q8_0 *) row)[pair / (QK8_0 / 2)];
    const int i = 2 * (pair % (QK8_0 / 2));
    const float d = __half2float(b.d);
    return make_float2(d * (float) b.qs[i], d * (float) b.qs[i + 1]);
}

// Pack 4 clamped int8 values in B-fragment channel order [2j, 2j+8, 2j+1, 2j+9].
static __device__ __forceinline__ uint32_t lsa_r2sj_pack4_i8(
        const int i0, const int i1, const int i2, const int i3) {
    return ((uint32_t) (uint8_t) (int8_t) i0)
         | ((uint32_t) (uint8_t) (int8_t) i2 << 8)
         | ((uint32_t) (uint8_t) (int8_t) i1 << 16)
         | ((uint32_t) (uint8_t) (int8_t) i3 << 24);
}

static __global__ void __launch_bounds__(WARP_SIZE * LSA_R2SJ_WARPS, 3) k_lsa_r2sj_score(
        const char    * __restrict__ k_ring,
        const float   * __restrict__ q,
        const float   * __restrict__ msk,
        const char    * __restrict__ body,
        const int32_t * __restrict__ desc,
        float2        * __restrict__ part,
        half          * __restrict__ p_ch,
        const int64_t  nb11,
        const int64_t  nb12,
        const int      k_ring_type,
        const int      n_kv,
        const int      n_chunk,
        const int      H,
        const int      H_kv,
        const int      g,
        const int      T,
        const float    scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t * s_strip  = (uint32_t *) smem;
    half     * s_kscale = (half *) (s_strip + 8 * 512);
    half     * s_kzero  = s_kscale + LSA_R2SJ_D;
    half     * s_ktok   = s_kzero  + LSA_R2SJ_D;
    float    * s_logits = (float *) (s_ktok + LSA_R2SJ_G);
    float    * s_msk    = s_logits + 8 * LSA_R2SJ_G;
    uint32_t * s_live   = (uint32_t *) (s_msk + LSA_R2SJ_MAX_T * LSA_R2SJ_G);

    const int lane   = threadIdx.x;
    const int w      = threadIdx.y;
    const int tid    = w * WARP_SIZE + lane;
    const int ch     = blockIdx.x;
    const int hk     = blockIdx.y;
    const int p_base = ch * LSA_R2SJ_G;
    const int len    = min(LSA_R2SJ_G, n_kv - p_base);
    const int n_cols = g * T;
    const int n_nt   = (n_cols + 7) / 8;

    // Step 1: load chunk mask into smem and compute 8-bit strip liveness (1 bit per 16-cell strip).
    bool cell_live = false;
    for (int t = 0; t < T; ++t) {
        const float mv = (tid < len) ? msk[(int64_t) t * n_kv + p_base + tid] : -INFINITY;
        s_msk[t * LSA_R2SJ_G + tid] = mv;
        cell_live = cell_live || (mv > -1e29f);
    }
    const uint32_t wball = __ballot_sync(0xffffffffu, cell_live);
    if (lane == 0) {
        uint32_t bits = 0u;
        if (wball & 0x0000ffffu) { bits |= 1u << (2 * w); }
        if (wball & 0xffff0000u) { bits |= 1u << (2 * w + 1); }
        s_live[w] = bits;
    }
    __syncthreads();

    const uint32_t strip_live = s_live[0] | s_live[1] | s_live[2] | s_live[3];
    if (strip_live == 0u) {
        for (int col = tid; col < n_cols; col += WARP_SIZE * LSA_R2SJ_WARPS) {
            const int r = col / T;
            const int t = col % T;
            part[((int64_t) t * H + hk * g + r) * n_chunk + ch] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }

    const int S         = desc[GGML_SJKVARN_DESC_S];
    const int cap       = desc[GGML_SJKVARN_DESC_CAP];
    const int B         = desc[GGML_SJKVARN_DESC_B];
    const int rec_bytes = desc[GGML_SJKVARN_DESC_RECBYTES];
    const int sink_type = desc[GGML_SJKVARN_DESC_SINK_TYPE];
    const int32_t * tbl = desc[GGML_SJKVARN_DESC_TABLE] ? (desc + GGML_SJKVARN_DESC_N_ENTRIES) : nullptr;
    const size_t rec_stride = (size_t) H_kv * (size_t) rec_bytes;

    // 4/4 scalar layout offsets inside one record (D = 256, G = 128, bits_k = bits_v = 4).
    constexpr int OFF_KSCALE = 2 * LSA_R2SJ_G * (LSA_R2SJ_D / 2); // 32,768
    constexpr int OFF_KZERO  = OFF_KSCALE + 2 * LSA_R2SJ_D;       // 33,280
    constexpr int OFF_KTOK   = OFF_KZERO  + 2 * LSA_R2SJ_D;       // 33,792

    const bool pure_body = (p_base >= S) && (p_base + LSA_R2SJ_G <= B) && (len == LSA_R2SJ_G) &&
                           (((p_base - S) & (LSA_R2SJ_G - 1)) == 0);

    if (pure_body) {
        // Stage record K metadata (1,280 B) and live 16-cell K strips (<= 16 KiB) ONCE from global memory.
        const int grp = (p_base - S) / LSA_R2SJ_G;
        const int gr  = tbl ? tbl[grp] : grp;
        const char * rec = body + (size_t) gr * rec_stride + (size_t) hk * (size_t) rec_bytes;
        if (tid < 64) {
            ((uint4 *) s_kscale)[tid] = ((const uint4 *) (rec + OFF_KSCALE))[tid]; // 512 B k_scale + 512 B k_zero
        }
        if (tid < 16) {
            ((uint4 *) s_ktok)[tid] = ((const uint4 *) (rec + OFF_KTOK))[tid];     // 256 B k_tok
        }
        for (int s = 0; s < 8; ++s) {
            if ((strip_live >> s) & 1u) {
                ((uint4 *) (s_strip + s * 512))[tid] = ((const uint4 *) (rec + s * 2048))[tid];
            }
        }
        __syncthreads();

        const int col_n = lane >> 2; // 0..7
        const int j     = lane & 3;  // 0..3
        const int r_tok = lane >> 2; // 0..7
        const int c0    = 2 * j;
        const int c1    = 2 * j + 1;

        for (int nt = 0; nt < n_nt; ++nt) {
            // 2-term int8 quantization of Q' = Q * scale * k_scale in exact B-fragment channel order.
            const int col_q  = nt * 8 + col_n;
            const bool vcol  = col_q < n_cols;
            const float * qp = vcol ? (q + ((int64_t) (col_q % T) * H + hk * g + (col_q / T)) * LSA_R2SJ_D) : nullptr;

            float amax = 0.0f;
            float cr   = 0.0f;
#pragma unroll
            for (int c = 0; c < LSA_R2SJ_NTC; ++c) {
                if (vcol) {
                    const int d0 = 16 * c + 2 * j;
                    const half * ks = s_kscale + 64 * j + 4 * c;
                    const half * kz = s_kzero  + 64 * j + 4 * c;
                    const float q0 = qp[d0]     * scale;
                    const float q1 = qp[d0 + 1] * scale;
                    const float q2 = qp[d0 + 8] * scale;
                    const float q3 = qp[d0 + 9] * scale;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q0 * __half2float(ks[0])), fabsf(q1 * __half2float(ks[1]))),
                                             fmaxf(fabsf(q2 * __half2float(ks[2])), fabsf(q3 * __half2float(ks[3])))));
                    cr += q0 * __half2float(kz[0]) + q1 * __half2float(kz[1])
                        + q2 * __half2float(kz[2]) + q3 * __half2float(kz[3]);
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, WARP_SIZE));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, WARP_SIZE));
            const float sq_hi  = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
            const float isq_hi = amax > 0.0f ? 127.0f / amax : 0.0f;

            uint32_t qi_hi[LSA_R2SJ_NTC];
            float amax_r = 0.0f;
#pragma unroll
            for (int c = 0; c < LSA_R2SJ_NTC; ++c) {
                if (vcol) {
                    const int d0 = 16 * c + 2 * j;
                    const half * ks = s_kscale + 64 * j + 4 * c;
                    const float p0 = qp[d0]     * scale * __half2float(ks[0]);
                    const float p1 = qp[d0 + 1] * scale * __half2float(ks[1]);
                    const float p2 = qp[d0 + 8] * scale * __half2float(ks[2]);
                    const float p3 = qp[d0 + 9] * scale * __half2float(ks[3]);
                    const int i0 = max(-127, min(127, __float2int_rn(p0 * isq_hi)));
                    const int i1 = max(-127, min(127, __float2int_rn(p1 * isq_hi)));
                    const int i2 = max(-127, min(127, __float2int_rn(p2 * isq_hi)));
                    const int i3 = max(-127, min(127, __float2int_rn(p3 * isq_hi)));
                    qi_hi[c] = lsa_r2sj_pack4_i8(i0, i1, i2, i3);
                    amax_r = fmaxf(amax_r, fmaxf(fmaxf(fabsf(fmaf(-sq_hi, (float) i0, p0)), fabsf(fmaf(-sq_hi, (float) i1, p1))),
                                                 fmaxf(fabsf(fmaf(-sq_hi, (float) i2, p2)), fabsf(fmaf(-sq_hi, (float) i3, p3)))));
                } else {
                    qi_hi[c] = 0u;
                }
            }
            amax_r = fmaxf(amax_r, __shfl_xor_sync(0xffffffffu, amax_r, 1, WARP_SIZE));
            amax_r = fmaxf(amax_r, __shfl_xor_sync(0xffffffffu, amax_r, 2, WARP_SIZE));
            const float sq_lo  = amax_r > 0.0f ? amax_r * (1.0f / 127.0f) : 0.0f;
            const float isq_lo = amax_r > 0.0f ? 127.0f / amax_r : 0.0f;

            uint32_t qi_lo[LSA_R2SJ_NTC];
            float eps_sum = 0.0f;
#pragma unroll
            for (int c = 0; c < LSA_R2SJ_NTC; ++c) {
                if (vcol) {
                    const int d0 = 16 * c + 2 * j;
                    const half * ks = s_kscale + 64 * j + 4 * c;
                    const float p0 = qp[d0]     * scale * __half2float(ks[0]);
                    const float p1 = qp[d0 + 1] * scale * __half2float(ks[1]);
                    const float p2 = qp[d0 + 8] * scale * __half2float(ks[2]);
                    const float p3 = qp[d0 + 9] * scale * __half2float(ks[3]);
                    const uint32_t qh = qi_hi[c];
                    const float r0 = fmaf(-sq_hi, (float) (int8_t) (qh & 0xffu),         p0);
                    const float r2 = fmaf(-sq_hi, (float) (int8_t) ((qh >> 8) & 0xffu),  p2);
                    const float r1 = fmaf(-sq_hi, (float) (int8_t) ((qh >> 16) & 0xffu), p1);
                    const float r3 = fmaf(-sq_hi, (float) (int8_t) ((qh >> 24) & 0xffu), p3);
                    const int j0 = max(-127, min(127, __float2int_rn(r0 * isq_lo)));
                    const int j1 = max(-127, min(127, __float2int_rn(r1 * isq_lo)));
                    const int j2 = max(-127, min(127, __float2int_rn(r2 * isq_lo)));
                    const int j3 = max(-127, min(127, __float2int_rn(r3 * isq_lo)));
                    qi_lo[c] = lsa_r2sj_pack4_i8(j0, j1, j2, j3);
                    eps_sum += fmaf(-sq_lo, (float) j0, r0) + fmaf(-sq_lo, (float) j1, r1)
                             + fmaf(-sq_lo, (float) j2, r2) + fmaf(-sq_lo, (float) j3, r3);
                } else {
                    qi_lo[c] = 0u;
                }
            }
            cr += 7.5f * eps_sum;
            cr += __shfl_xor_sync(0xffffffffu, cr, 1, WARP_SIZE);
            cr += __shfl_xor_sync(0xffffffffu, cr, 2, WARP_SIZE);

            const float cr0   = __shfl_sync(0xffffffffu, cr,     8 * j,     WARP_SIZE);
            const float cr1   = __shfl_sync(0xffffffffu, cr,     8 * j + 4, WARP_SIZE);
            const float sqh0  = __shfl_sync(0xffffffffu, sq_hi,  8 * j,     WARP_SIZE);
            const float sqh1  = __shfl_sync(0xffffffffu, sq_hi,  8 * j + 4, WARP_SIZE);
            const float sql0  = __shfl_sync(0xffffffffu, sq_lo,  8 * j,     WARP_SIZE);
            const float sql1  = __shfl_sync(0xffffffffu, sq_lo,  8 * j + 4, WARP_SIZE);

            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            const int t0   = col0 < n_cols ? (col0 % T) : 0;
            const int t1   = col1 < n_cols ? (col1 % T) : 0;

            for (int s = w; s < 8; s += LSA_R2SJ_WARPS) {
                if (((strip_live >> s) & 1u) == 0u) {
                    continue;
                }
                const uint32_t * kwp = s_strip + s * 512 + lane;
                int32_t kh0 = 0, kh1 = 0, kh2 = 0, kh3 = 0;
                int32_t kl0 = 0, kl1 = 0, kl2 = 0, kl3 = 0;
#pragma unroll
                for (int c = 0; c < LSA_R2SJ_NTC; c += 2) {
                    const uint32_t x0 = kwp[c * WARP_SIZE];
                    const uint32_t x1 = kwp[(c + 1) * WARP_SIZE];
                    const uint32_t a0 = x0 & 0x0F0F0F0FU;
                    const uint32_t a1 = x0 & 0xF0F0F0F0U;
                    const uint32_t a2 = x1 & 0x0F0F0F0FU;
                    const uint32_t a3 = x1 & 0xF0F0F0F0U;
                    lsa_r2sj_imma_u8s8(kh0, kh1, kh2, kh3, a0, a1, a2, a3, qi_hi[c], qi_hi[c + 1]);
                    lsa_r2sj_imma_u8s8(kl0, kl1, kl2, kl3, a0, a1, a2, a3, qi_lo[c], qi_lo[c + 1]);
                }
                const int lp0 = s * 16 + r_tok;
                const int lp1 = lp0 + 8;
                const float tok0 = __half2float(s_ktok[lp0]);
                const float tok1 = __half2float(s_ktok[lp1]);
                if (col0 < n_cols) {
                    const float m00 = s_msk[t0 * LSA_R2SJ_G + lp0];
                    const float m10 = s_msk[t0 * LSA_R2SJ_G + lp1];
                    s_logits[c0 * LSA_R2SJ_G + lp0] = (m00 > -1e29f)
                        ? (tok0 * (sqh0 * (float) kh0 + sql0 * (float) kl0 + cr0) + m00) : -INFINITY;
                    s_logits[c0 * LSA_R2SJ_G + lp1] = (m10 > -1e29f)
                        ? (tok1 * (0.0625f * (sqh0 * (float) kh2 + sql0 * (float) kl2) + cr0) + m10) : -INFINITY;
                }
                if (col1 < n_cols) {
                    const float m01 = s_msk[t1 * LSA_R2SJ_G + lp0];
                    const float m11 = s_msk[t1 * LSA_R2SJ_G + lp1];
                    s_logits[c1 * LSA_R2SJ_G + lp0] = (m01 > -1e29f)
                        ? (tok0 * (sqh1 * (float) kh1 + sql1 * (float) kl1 + cr1) + m01) : -INFINITY;
                    s_logits[c1 * LSA_R2SJ_G + lp1] = (m11 > -1e29f)
                        ? (tok1 * (0.0625f * (sqh1 * (float) kh3 + sql1 * (float) kl3) + cr1) + m11) : -INFINITY;
                }
            }
            __syncthreads();

            // Deterministic per-column reduction across the 128-cell chunk -> part + fp16 p_ch.
            for (int cl = w; cl < 8; cl += LSA_R2SJ_WARPS) {
                const int col = nt * 8 + cl;
                if (col >= n_cols) {
                    continue;
                }
                const int r = col / T;
                const int t = col % T;
                const int h = hk * g + r;
                const int64_t th = (int64_t) t * H + h;
                float lv[4];
                float mx = -INFINITY;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int lp = k * WARP_SIZE + lane;
                    const float mv = s_msk[t * LSA_R2SJ_G + lp];
                    lv[k] = (mv > -1e29f) ? s_logits[cl * LSA_R2SJ_G + lp] : -INFINITY;
                    mx = fmaxf(mx, lv[k]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, WARP_SIZE));
                }
                float ev[4];
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ev[k] = (mx == -INFINITY || lv[k] == -INFINITY) ? 0.0f : expf(lv[k] - mx);
                    sm += ev[k];
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    sm += __shfl_xor_sync(0xffffffffu, sm, o, WARP_SIZE);
                }
                if (lane == 0) {
                    part[th * n_chunk + ch] = make_float2(mx, sm);
                }
                half * ph = p_ch + th * n_kv + p_base;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int lp = k * WARP_SIZE + lane;
                    if (s_msk[t * LSA_R2SJ_G + lp] > -1e29f) {
                        ph[lp] = __float2half_rn(ev[k]);
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    // Exact sink/ring (or boundary-straddling) chunk: compact active cells into s_act (aliases s_strip).
    int * s_act = (int *) s_strip;
    __shared__ int s_n_act;
    if (tid == 0) {
        int n = 0;
        for (int lp = 0; lp < len; ++lp) {
            bool any = false;
            for (int t = 0; t < T; ++t) {
                any = any || (s_msk[t * LSA_R2SJ_G + lp] > -1e29f);
            }
            if (any) {
                s_act[n++] = lp;
            }
        }
        s_n_act = n;
    }
    __syncthreads();

    const int n_act = s_n_act;
    const char * Kh = k_ring + (size_t) hk * (size_t) nb12;
    const float tq6_mag = (k_ring_type == GGML_TYPE_TQ6_0) ? TQ6_CENTROIDS[32 + lane] : 0.0f;

    for (int nt = 0; nt < n_nt; ++nt) {
        for (int ai = w; ai < n_act; ai += LSA_R2SJ_WARPS) {
            const int lp = s_act[ai];
            const int p  = p_base + lp;
            float kf[8];
            if (p >= S && p < B) {
                // Rare non-128-aligned S straddling a body record: direct scalar 4-bit decode.
                const int grp = (p - S) / LSA_R2SJ_G;
                const int tok = (p - S) % LSA_R2SJ_G;
                const int gr  = tbl ? tbl[grp] : grp;
                const uint8_t * rec = (const uint8_t *) (body + (size_t) gr * rec_stride + (size_t) hk * (size_t) rec_bytes);
                const float tok_s = __half2float(((const half *) (rec + OFF_KTOK))[tok]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = 8 * lane + i;
                    const uint32_t bit = ggml_sj_kvarn::code_bit(tok, d, false, LSA_R2SJ_D, LSA_R2SJ_G, 4);
                    const uint32_t code = (rec[bit >> 3] >> (bit & 7u)) & 0xFu;
                    const int di = ggml_sj_kvarn::k_ch_idx(d, LSA_R2SJ_D, LSA_R2SJ_G, 4);
                    const float ks = __half2float(((const half *) (rec + OFF_KSCALE))[di]);
                    const float kz = __half2float(((const half *) (rec + OFF_KZERO))[di]);
                    kf[i] = ((float) code * ks + kz) * tok_s;
                }
            } else {
                const bool f16_sink = (p < S) && (sink_type == GGML_TYPE_F16);
                const int row_type  = f16_sink ? GGML_TYPE_F16 : k_ring_type;
                const char * row_p  = f16_sink
                    ? (k_ring + (size_t) (S + cap) * (size_t) nb11 + (size_t) (p * H_kv + hk) * (size_t) LSA_R2SJ_D * sizeof(half))
                    : (Kh + (size_t) (p < S ? p : S + (p - S) % cap) * (size_t) nb11);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = lsa_r2sj_decode_exact_pair(row_p, 4 * lane + i, row_type, tq6_mag);
                    kf[2 * i]     = f2.x;
                    kf[2 * i + 1] = f2.y;
                }
            }
            for (int cl = 0; cl < 8; ++cl) {
                const int col = nt * 8 + cl;
                if (col >= n_cols) {
                    break;
                }
                const int t = col % T;
                const float mv = s_msk[t * LSA_R2SJ_G + lp];
                if (mv <= -1e29f) {
                    continue;
                }
                const int h = hk * g + (col / T);
                const float * qp = q + ((int64_t) t * H + h) * LSA_R2SJ_D + 8 * lane;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(kf[i], qp[i], dot);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, o, WARP_SIZE);
                }
                if (lane == 0) {
                    s_logits[cl * LSA_R2SJ_G + lp] = scale * dot + mv;
                }
            }
        }
        __syncthreads();

        for (int cl = w; cl < 8; cl += LSA_R2SJ_WARPS) {
            const int col = nt * 8 + cl;
            if (col >= n_cols) {
                continue;
            }
            const int r = col / T;
            const int t = col % T;
            const int h = hk * g + r;
            const int64_t th = (int64_t) t * H + h;
            float lv[4];
            float mx = -INFINITY;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int lp = k * WARP_SIZE + lane;
                const float mv = (lp < len) ? s_msk[t * LSA_R2SJ_G + lp] : -INFINITY;
                lv[k] = (mv > -1e29f) ? s_logits[cl * LSA_R2SJ_G + lp] : -INFINITY;
                mx = fmaxf(mx, lv[k]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, WARP_SIZE));
            }
            float ev[4];
            float sm = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                ev[k] = (mx == -INFINITY || lv[k] == -INFINITY) ? 0.0f : expf(lv[k] - mx);
                sm += ev[k];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sm += __shfl_xor_sync(0xffffffffu, sm, o, WARP_SIZE);
            }
            if (lane == 0) {
                part[th * n_chunk + ch] = make_float2(mx, sm);
            }
            half * ph = p_ch + th * n_kv + p_base;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int lp = k * WARP_SIZE + lane;
                if (lp < len && s_msk[t * LSA_R2SJ_G + lp] > -1e29f) {
                    ph[lp] = __float2half_rn(ev[k]);
                }
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(k_ring, q, msk, body, desc, part, p_ch, nb11, nb12, k_ring_type, n_kv, n_chunk, H, H_kv, g, T, scale);
    NO_DEVICE_CODE;
#endif
}

static bool lsa_r2sj_env_on(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && *e && atoi(e) != 0;
}

bool ggml_cuda_lsa_r2_sj_supported(const ggml_tensor * op, int device) {
    const ggml_tensor * k_ring = op->src[0];
    const ggml_tensor * q      = op->src[1];
    const ggml_tensor * msk    = op->src[2];
    const ggml_tensor * body   = op->src[3];
    const ggml_tensor * desc   = op->src[4];
    if (!k_ring || !q || !msk || !body || !desc) {
        return false;
    }
    if (k_ring->type != GGML_TYPE_F16 && k_ring->type != GGML_TYPE_Q8_0 && k_ring->type != GGML_TYPE_TQ6_0) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || msk->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || desc->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(q) || !ggml_is_contiguous(msk) || !ggml_is_contiguous(op) || !ggml_is_contiguous(desc)) {
        return false;
    }
    if (desc->ne[0] < GGML_SJKVARN_DESC_N_ENTRIES || desc->ne[1] != 1 || desc->ne[2] != 1 || desc->ne[3] != 1) {
        return false;
    }
    // Scalar 4/4 F32 body only (refuse trellis I16, TURBO4_0, and non-4/4 widths).
    const int32_t bits      = ggml_get_op_params_i32(op, 2);
    const int32_t body_type = ggml_get_op_params_i32(op, 3);
    const int32_t rot_group = ggml_get_op_params_i32(op, 4);
    if (bits != ((4 << 8) | 4) || body_type != GGML_TYPE_F32 || body->op_params[7] != GGML_TYPE_F32) {
        return false;
    }
    if (rot_group != 0 && rot_group != LSA_R2SJ_D) {
        return false;
    }
    // Guard parity with fattn.cu / fattn-sjkvarn-direct.cuh: refuse resident/strip/clock bodies and live-walk envs.
    if (body->buffer) {
        const auto buft = ggml_backend_buffer_get_type(body->buffer);
        if (ggml_cuda_qsa_resident_is_buft(buft) || ggml_cuda_qsa_clock_is_buft(buft)) {
            return false;
        }
    }
    if (ggml_cuda_qsa_strip_body(body)) {
        return false;
    }
    if (body->data && ((uintptr_t) body->data & 15u) != 0u) {
        return false;
    }
    if (lsa_r2sj_env_on("GGML_SJKVARN_LIVE_RECORDS") || lsa_r2sj_env_on("GGML_SJKVARN_LIVE_STRIPS") ||
        lsa_r2sj_env_on("GGML_SJKVARN_TILE_SKIP")) {
        return false;
    }
    const int32_t H_kv = ggml_get_op_params_i32(op, 0);
    const int64_t D    = q->ne[0];
    const int64_t H    = q->ne[1];
    const int64_t T    = q->ne[2];
    if (D != LSA_R2SJ_D || H_kv <= 0 || H <= 0 || H % H_kv != 0 || T < 1 || T > LSA_R2SJ_MAX_T) {
        return false;
    }
    if (k_ring->ne[0] != D || k_ring->ne[2] != H_kv || k_ring->ne[3] != 1) {
        return false;
    }
    if (msk->ne[0] <= 0 || msk->ne[0] > INT32_MAX || msk->ne[1] != T) {
        return false;
    }
    const int g = (int) (H / H_kv);
    if (g < 1 || g > 8 || g * (int) T > LSA_R2SJ_MAX_COLS) {
        return false;
    }
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    return LSA_R2SJ_SMEM_BYTES <= ggml_cuda_info().devices[device].smpb;
}

void ggml_cuda_lsa_r2_sj(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k_ring = dst->src[0];
    const ggml_tensor * q      = dst->src[1];
    const ggml_tensor * msk    = dst->src[2];
    const ggml_tensor * body   = dst->src[3];
    const ggml_tensor * desc   = dst->src[4];
    const int   H_kv      = ggml_get_op_params_i32(dst, 0);
    const float scale     = ggml_get_op_params_f32(dst, 1);
    const int   rot_group = ggml_get_op_params_i32(dst, 4);
    const int   H         = (int) q->ne[1];
    const int   T         = (int) q->ne[2];
    const int   n_kv      = (int) msk->ne[0];
    const int   g         = H / H_kv;
    const int   n_ch      = (n_kv + LSA_R2SJ_G - 1) / LSA_R2SJ_G;

    ggml_cuda_pool_alloc<float> q_rot(ctx.pool());
    ggml_tensor q2;
    const float * qp = (const float *) q->data;
    if (rot_group == LSA_R2SJ_D) {
        q_rot.alloc(ggml_nelements(q));
        ggml_cuda_sj_kvarn_rot256_q_pass(ctx, q, q_rot.get(), &q2);
        qp = q_rot.get();
    }

    ggml_cuda_pool_alloc<float2> part(ctx.pool(), (size_t) H * T * n_ch);
    ggml_cuda_pool_alloc<half>   p_ch(ctx.pool(), (size_t) H * T * n_kv);
    cudaStream_t stream = ctx.stream();

    const float * mp = (const float *) msk->data;
    k_lsa_r2sj_score<<<dim3(n_ch, H_kv), dim3(WARP_SIZE, LSA_R2SJ_WARPS), LSA_R2SJ_SMEM_BYTES, stream>>>(
        (const char *) k_ring->data, qp, mp, (const char *) body->data, (const int32_t *) desc->data,
        part.get(), p_ch.get(), k_ring->nb[1], k_ring->nb[2], (int) k_ring->type,
        n_kv, n_ch, H, H_kv, g, T, scale);
    CUDA_CHECK(cudaGetLastError());

    const float masked_val = ggml_get_op_params_i32(dst, 5) != 0 ? 0.0f : -1e30f;
    ggml_cuda_lsa_r2m_finish(ctx, part.get(), p_ch.get(), mp, (float *) dst->data, n_kv, n_ch, LSA_R2SJ_G, H, T, masked_val);
}

#else

bool ggml_cuda_lsa_r2_sj_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_lsa_r2_sj(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_LSA_R2_MASS SJ-KVaRN path is not implemented on this backend");
}

#endif
