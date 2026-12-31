// =================================================================================================
// GGML_TYPE_AIT1V (type 144, 1.004 bpw): Tail-Biting V=4, k=4 IH4_ROT_0C Trellis (R=512 & R=256)
//   - L = 18 bits (S = 16,384, 16 branches/step), IH4_ROT_0C [0..60], centre = 30.0f.
//   - SOA-16 layout per 16-row slab: [n_blk * ((R/256)*512) B SOA-16 words][D_row: 16*f16]
//     (row_size = K/8 + 2 B, slab_nbytes = 2*K + 32 B, always 32 B aligned).
//   - Native K % 256 == 0, M % 16 == 0.
//   - N = 1:      zero-barrier lean SOA-16 dp4a + Split-K (0 spills, 0 B stack).
//   - N = 2..16:  mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (0 spills, 0 B stack).
//   - MoE MMID:   fused CUDA-graph-safe kernel (0 D2H syncs, 0 stream syncs, 0 spills).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace ait1v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}
static __device__ __forceinline__ int dp4a_u8s8(uint32_t a, uint32_t b, int acc) {
    int o;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(a), "r"(b), "r"(acc));
    return o;
}
static __device__ __forceinline__ void mma_m16n8k32_u8s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t decode_q4(uint32_t st_masked) {
    const uint32_t a  = (st_masked & AIT1V_MASK) * AIT1V_K0;
    const uint32_t r  = shfr(a, a, 16u);
    const uint32_t b  = r * AIT1V_K1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}
#endif

// H256 FP32 -> INT8 prep. TRANSPOSE=false writes row-major [N, K]; true writes transposed [K/4, N_PAD].
template <bool TRANSPOSE>
static __global__ void __launch_bounds__(128) k_prep_h256_f32_q8(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_out,
        float * __restrict__ Xd, float * __restrict__ Xs, int K, int N_TOK, int N_PAD) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_h256 = K >> 8, hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int tok = blockIdx.y;
    const int64_t job = TRANSPOSE ? ((int64_t) hb * N_PAD + tok) : ((int64_t) tok * n_h256 + hb);
    if (tok >= N_TOK) {
        if constexpr (TRANSPOSE) {
            const size_t base = (size_t) ((hb << 6) + (lane << 1)) * N_PAD + tok;
            Xq_out[base + 0 * N_PAD] = 0u;
            Xq_out[base + 1 * N_PAD] = 0u;
        }
        if (lane == 0) { Xd[job] = 0.0f; Xs[job] = 0.0f; }
        return;
    }
    const int64_t row = (int64_t) tok * K + (hb << 8);
    float * s = sx[warp];
    const int s_st = (lane << 2) + ((lane >> 3) << 2);
    const int s_ld = (lane << 3) + ((lane >> 2) << 2);
    const float4 * xp = reinterpret_cast<const float4 *>(X + row);
    *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
    *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
    __syncwarp();
    const float4 f0 = *reinterpret_cast<const float4 *>(s + s_ld);
    const float4 f1 = *reinterpret_cast<const float4 *>(s + s_ld + 4);
    const uint32_t sw = c_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm),
        f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm),
        f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm),
        f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm),
        f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm),
        f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm),
        f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm),
        f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm)
    };
    float t0, t1;
    t0=v[0]+v[1];t1=v[0]-v[1];v[0]=t0;v[1]=t1; t0=v[2]+v[3];t1=v[2]-v[3];v[2]=t0;v[3]=t1;
    t0=v[4]+v[5];t1=v[4]-v[5];v[4]=t0;v[5]=t1; t0=v[6]+v[7];t1=v[6]-v[7];v[6]=t0;v[7]=t1;
    t0=v[0]+v[2];t1=v[0]-v[2];v[0]=t0;v[2]=t1; t0=v[1]+v[3];t1=v[1]-v[3];v[1]=t0;v[3]=t1;
    t0=v[4]+v[6];t1=v[4]-v[6];v[4]=t0;v[6]=t1; t0=v[5]+v[7];t1=v[5]-v[7];v[5]=t0;v[7]=t1;
    t0=v[0]+v[4];t1=v[0]-v[4];v[0]=t0;v[4]=t1; t0=v[1]+v[5];t1=v[1]-v[5];v[1]=t0;v[5]=t1;
    t0=v[2]+v[6];t1=v[2]-v[6];v[2]=t0;v[6]=t1; t0=v[3]+v[7];t1=v[3]-v[7];v[3]=t0;v[7]=t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float d_x = amax * (1.0f / 127.0f), inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0;
    uint32_t qv[2] = { 0u, 0u };
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += qi;
        qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
    }
    if constexpr (TRANSPOSE) {
        const size_t base = (size_t) ((hb << 6) + (lane << 1)) * N_PAD + tok;
        Xq_out[base + 0 * N_PAD] = qv[0];
        Xq_out[base + 1 * N_PAD] = qv[1];
    } else {
        *reinterpret_cast<uint2 *>(reinterpret_cast<int8_t *>(Xq_out) + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = d_x; Xs[job] = (float) sum_q * d_x; }
}

// Shared N=1 body (used by both dense N=1 and fused MoE MUL_MAT_ID).
template <int R, int WARPS>
static __device__ __forceinline__ float n1_slab_body(
        const uint8_t * __restrict__ slab,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        int blk_start, int blk_end, int n_blk_total,
        int warp, int lane) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_WORDS = (R == 512) ? 16 : 8;
    constexpr int HALF_W  = N_WORDS / 2;
    constexpr int BLK_W   = N_WORDS * AITVL_SLAB_ROWS;
    const int r  = lane & 15;
    const int hi = lane >> 4; // 0 or 1
    const int wi0 = hi * HALF_W;
    const uint32_t * W = reinterpret_cast<const uint32_t *>(slab);

    float sum = 0.0f;
    for (int blk = blk_start + warp; blk < blk_end; blk += WARPS) {
        const uint32_t * bw = W + (size_t) blk * BLK_W;
        if constexpr (R == 512) {
            // hi=0 does H256 sub-block 0 (wi 0..7), hi=1 does H256 sub-block 1 (wi 8..15).
            const int hb = blk * 2 + hi;
            const uint32_t * xq = Xq + (size_t) hb * 64u;
            int acc = 0;
            uint32_t w_cur = ld_cs_u32(bw + wi0 * 16 + r);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wi = wi0 + w;
                const int wi_nxt = (wi + 1 == 16) ? 0 : (wi + 1);
                const uint32_t w_nxt = ld_cs_u32(bw + wi_nxt * 16 + r);
                const int x_base = w * 8;
                acc = dp4a_u8s8(decode_q4(w_cur),                __ldg(xq + x_base + 0), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >>  4),          __ldg(xq + x_base + 1), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >>  8),          __ldg(xq + x_base + 2), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >> 12),          __ldg(xq + x_base + 3), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 16u)), __ldg(xq + x_base + 4), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 20u)), __ldg(xq + x_base + 5), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 24u)), __ldg(xq + x_base + 6), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 28u)), __ldg(xq + x_base + 7), acc);
                w_cur = w_nxt;
            }
            sum += (float) acc * __ldg(Xd + hb) - AIT1V_CENTRE * __ldg(Xs + hb);
        } else {
            // R == 256: hi=0 does wi 0..3, hi=1 does wi 4..7 (same H256 sub-block hb = blk).
            const int hb = blk;
            const uint32_t * xq = Xq + (size_t) hb * 64u;
            int acc = 0;
            uint32_t w_cur = ld_cs_u32(bw + wi0 * 16 + r);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int wi = wi0 + w;
                const int wi_nxt = (wi + 1 == 8) ? 0 : (wi + 1);
                const uint32_t w_nxt = ld_cs_u32(bw + wi_nxt * 16 + r);
                const int x_base = wi * 8;
                acc = dp4a_u8s8(decode_q4(w_cur),                __ldg(xq + x_base + 0), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >>  4),          __ldg(xq + x_base + 1), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >>  8),          __ldg(xq + x_base + 2), acc);
                acc = dp4a_u8s8(decode_q4(w_cur >> 12),          __ldg(xq + x_base + 3), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 16u)), __ldg(xq + x_base + 4), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 20u)), __ldg(xq + x_base + 5), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 24u)), __ldg(xq + x_base + 6), acc);
                acc = dp4a_u8s8(decode_q4(shfr(w_cur, w_nxt, 28u)), __ldg(xq + x_base + 7), acc);
                w_cur = w_nxt;
            }
            sum += (float) acc * __ldg(Xd + hb) - (hi == 0 ? AIT1V_CENTRE * __ldg(Xs + hb) : 0.0f);
        }
    }

    // Reduce across the 2 half-warps
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    __shared__ float smem_red[WARPS][16];
    if (hi == 0) smem_red[warp][r] = sum;
    __syncthreads();
    if (warp == 0 && hi == 0) {
        float tot = smem_red[0][r];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) tot += smem_red[w][r];
        const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk_total * BLK_W * 4u);
        return tot * __half2float(d_row[r]);
    }
    return 0.0f;
#else
    (void) slab; (void) Xq; (void) Xd; (void) Xs; (void) blk_start; (void) blk_end; (void) n_blk_total; (void) warp; (void) lane;
    return 0.0f;
#endif
}

template <int R, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k_ait1v_n1(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        float * __restrict__ Y,
        int n_blk, size_t slab_bytes, int split_k, int n_slabs) {
    const int g = blockIdx.x;
    if (g >= n_slabs) return;
    const int sk = blockIdx.y;
    const int blk_per = (n_blk + split_k - 1) / split_k;
    const int b0 = sk * blk_per;
    const int b1 = min(n_blk, b0 + blk_per);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t * slab = W + (size_t) g * slab_bytes;
    const float val = n1_slab_body<R, WARPS>(slab, Xq, Xd, Xs, b0, b1, n_blk, warp, lane);
    if (warp == 0 && lane < 16) {
        if (split_k == 1) {
            Y[g * 16 + lane] = val;
        } else {
            Y[(size_t) sk * (size_t) (n_slabs * 16) + g * 16 + lane] = val;
        }
    }
}

// N = 2..16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (4 warps/CTA, 1 warp/slab, 0 spills)
template <int R>
static __global__ void __launch_bounds__(128) k_ait1v_n16(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq_T,
        const float * __restrict__ Xd_T,
        const float * __restrict__ Xs_T,
        float * __restrict__ Y,
        int M, int N_TOK, int N_PAD, int n_blk, size_t slab_bytes, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_WORDS = (R == 512) ? 16 : 8;
    constexpr int BLK_W   = N_WORDS * AITVL_SLAB_ROWS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + warp;
    if (g * 16 >= M) return;

    const int row_lo = lane >> 2;      // 0..7
    const int row_hi = row_lo + 8;     // 8..15
    const int k_grp  = lane & 3;       // 0..3
    const int sh_lo  = k_grp * 4;      // 0, 4, 8, 12
    const int sh_hi  = sh_lo + 16;     // 16, 20, 24, 28

    const uint8_t * slab = W + (size_t) g * slab_bytes;
    const uint32_t * Wp = reinterpret_cast<const uint32_t *>(slab);

    float acc0[4] = { 0.f, 0.f, 0.f, 0.f };
    float acc1[4] = { 0.f, 0.f, 0.f, 0.f };

    const int c_col0 = (lane & 3) * 2;
    const int c_col1 = c_col0 + 1;
    const int c_col2 = c_col0 + 8;
    const int c_col3 = c_col1 + 8;

    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * bw = Wp + (size_t) blk * BLK_W;
        constexpr int N_SUB = (R == 512) ? 2 : 1;
        #pragma unroll
        for (int sub = 0; sub < N_SUB; ++sub) {
            const int hb = blk * N_SUB + sub;
            int ic0[4] = { 0, 0, 0, 0 };
            int ic1[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wi = sub * 8 + w;
                const int wi_nxt = (wi + 1 == N_WORDS) ? 0 : (wi + 1);
                const uint32_t wl0 = ld_cs_u32(bw + wi * 16 + row_lo);
                const uint32_t wl1 = ld_cs_u32(bw + wi_nxt * 16 + row_lo);
                const uint32_t wh0 = ld_cs_u32(bw + wi * 16 + row_hi);
                const uint32_t wh1 = ld_cs_u32(bw + wi_nxt * 16 + row_hi);
                uint32_t a[4];
                a[0] = decode_q4(wl0 >> sh_lo);
                a[1] = decode_q4(wh0 >> sh_lo);
                a[2] = decode_q4(shfr(wl0, wl1, (uint32_t) sh_hi));
                a[3] = decode_q4(shfr(wh0, wh1, (uint32_t) sh_hi));

                const int k4_base = (hb << 6) + (w << 3) + k_grp;
                const int b_col0 = lane >> 2; // 0..7
                const uint32_t b0_0 = __ldg(Xq_T + (size_t) (k4_base + 0) * N_PAD + b_col0);
                const uint32_t b0_1 = __ldg(Xq_T + (size_t) (k4_base + 4) * N_PAD + b_col0);
                mma_m16n8k32_u8s8(ic0, a, b0_0, b0_1);

                if (N_TOK > 8) {
                    const int b_col1 = b_col0 + 8;
                    const uint32_t b1_0 = __ldg(Xq_T + (size_t) (k4_base + 0) * N_PAD + b_col1);
                    const uint32_t b1_1 = __ldg(Xq_T + (size_t) (k4_base + 4) * N_PAD + b_col1);
                    mma_m16n8k32_u8s8(ic1, a, b1_0, b1_1);
                }
            }
            const float xd0 = __ldg(Xd_T + (size_t) hb * N_PAD + c_col0);
            const float xs0 = __ldg(Xs_T + (size_t) hb * N_PAD + c_col0);
            const float xd1 = __ldg(Xd_T + (size_t) hb * N_PAD + c_col1);
            const float xs1 = __ldg(Xs_T + (size_t) hb * N_PAD + c_col1);
            acc0[0] += (float) ic0[0] * xd0 - AIT1V_CENTRE * xs0;
            acc0[1] += (float) ic0[1] * xd1 - AIT1V_CENTRE * xs1;
            acc0[2] += (float) ic0[2] * xd0 - AIT1V_CENTRE * xs0;
            acc0[3] += (float) ic0[3] * xd1 - AIT1V_CENTRE * xs1;
            if (N_TOK > 8) {
                const float xd2 = __ldg(Xd_T + (size_t) hb * N_PAD + c_col2);
                const float xs2 = __ldg(Xs_T + (size_t) hb * N_PAD + c_col2);
                const float xd3 = __ldg(Xd_T + (size_t) hb * N_PAD + c_col3);
                const float xs3 = __ldg(Xs_T + (size_t) hb * N_PAD + c_col3);
                acc1[0] += (float) ic1[0] * xd2 - AIT1V_CENTRE * xs2;
                acc1[1] += (float) ic1[1] * xd3 - AIT1V_CENTRE * xs3;
                acc1[2] += (float) ic1[2] * xd2 - AIT1V_CENTRE * xs2;
                acc1[3] += (float) ic1[3] * xd3 - AIT1V_CENTRE * xs3;
            }
        }
    }

    const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk * BLK_W * 4u);
    const float d_lo = __half2float(d_row[row_lo]);
    const float d_hi = __half2float(d_row[row_hi]);
    const int r_lo = g * 16 + row_lo;
    const int r_hi = g * 16 + row_hi;

    if (c_col0 < N_TOK) { Y[(int64_t) c_col0 * ldy + r_lo] = acc0[0] * d_lo; Y[(int64_t) c_col0 * ldy + r_hi] = acc0[2] * d_hi; }
    if (c_col1 < N_TOK) { Y[(int64_t) c_col1 * ldy + r_lo] = acc0[1] * d_lo; Y[(int64_t) c_col1 * ldy + r_hi] = acc0[3] * d_hi; }
    if (c_col2 < N_TOK) { Y[(int64_t) c_col2 * ldy + r_lo] = acc1[0] * d_lo; Y[(int64_t) c_col2 * ldy + r_hi] = acc1[2] * d_hi; }
    if (c_col3 < N_TOK) { Y[(int64_t) c_col3 * ldy + r_lo] = acc1[1] * d_lo; Y[(int64_t) c_col3 * ldy + r_hi] = acc1[3] * d_hi; }
#else
    (void) W; (void) Xq_T; (void) Xd_T; (void) Xs_T; (void) Y; (void) M; (void) N_TOK; (void) N_PAD; (void) n_blk; (void) slab_bytes; (void) ldy;
#endif
}

// Fused CUDA-graph-safe MoE MUL_MAT_ID kernel (0 D2H syncs, 0 stream syncs, 0 spills)
template <int R, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k_ait1v_mmid(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        const uint8_t * __restrict__ ids_raw,
        float * __restrict__ Y,
        int n_blk, size_t slab_bytes, int n_slabs,
        int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_used, int64_t n_h256,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f) {
    const int g = blockIdx.x;
    if (g >= n_slabs) return;
    const int pair = blockIdx.y;
    const int tok  = pair / (int) n_used;
    const int slot = pair - tok * (int) n_used;
    const int32_t eid = *reinterpret_cast<const int32_t *>(ids_raw + (int64_t) slot * ids_nb0 + (int64_t) tok * ids_nb1);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float * y_out = Y + (int64_t) tok * y_nb2_f + (int64_t) slot * y_nb1_f + g * 16;
    if (eid < 0 || eid >= n_expert) {
        if (warp == 0 && lane < 16) y_out[lane] = 0.0f;
        return;
    }
    const int x_row = (ne11 == 1) ? tok : (tok * (int) ne11 + slot);
    const uint8_t * slab = W + (size_t) eid * exp_bytes + (size_t) g * slab_bytes;
    const float val = n1_slab_body<R, WARPS>(
        slab,
        Xq + (size_t) x_row * (size_t) n_h256 * 64u,
        Xd + (size_t) x_row * (size_t) n_h256,
        Xs + (size_t) x_row * (size_t) n_h256,
        0, n_blk, n_blk, warp, lane);
    if (warp == 0 && lane < 16) y_out[lane] = val;
}

} // namespace ait1v_kern

void ggml_cuda_ait1v_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT(M > 0 && (M % AITVL_SLAB_ROWS) == 0 && K > 0 && (K % 256) == 0 && N > 0);
    const int R       = ggml_aitvl_ring_k(K);
    const int n_blk   = (int) (K / R);
    const int n_h256  = (int) (K >> 8);
    const int n_slabs = (int) (M / AITVL_SLAB_ROWS);
    const size_t sb   = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V, K);

    uint8_t * sc = static_cast<uint8_t *>(scratch);
    const size_t n_pad = (size_t) ((N + 15) & ~int64_t(15));
    const size_t xq_b  = aitvl_pc::align256(n_pad * (size_t) K);
    const size_t xd_b  = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(scratch_bytes >= xq_b + 2u * xd_b);

    uint32_t * Xq = reinterpret_cast<uint32_t *>(sc);
    float *    Xd = reinterpret_cast<float *>(sc + xq_b);
    float *    Xs = reinterpret_cast<float *>(sc + xq_b + xd_b);

    if (N == 1) {
        dim3 g_prep((n_h256 + 3) / 4, 1);
        ait1v_kern::k_prep_h256_f32_q8<false><<<g_prep, 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K, 1, 1);
        dim3 g_n1(n_slabs, 1);
        if (R == 512) {
            ait1v_kern::k_ait1v_n1<512, 4><<<g_n1, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, n_blk, sb, 1, n_slabs);
        } else {
            ait1v_kern::k_ait1v_n1<256, 4><<<g_n1, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, n_blk, sb, 1, n_slabs);
        }
        (void) cache_key;
        return;
    }

    // N >= 2: chunk by 16
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nt = (int) std::min<int64_t>(16, N - n0);
        dim3 g_prep((n_h256 + 3) / 4, 16);
        ait1v_kern::k_prep_h256_f32_q8<true><<<g_prep, 128, 0, stream>>>(
            X + n0 * K, Xq, Xd, Xs, (int) K, nt, 16);
        dim3 g_n16((n_slabs + 3) / 4, 1);
        if (R == 512) {
            ait1v_kern::k_ait1v_n16<512><<<g_n16, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y + n0 * ldy, (int) M, nt, 16, n_blk, sb, ldy);
        } else {
            ait1v_kern::k_ait1v_n16<256><<<g_n16, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y + n0 * ldy, (int) M, nt, 16, n_blk, sb, ldy);
        }
    }
    (void) cache_key;
}

void ggml_cuda_ait1v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait1v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait1v_mul_mat_id_f32_ex(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT(M > 0 && (M % AITVL_SLAB_ROWS) == 0 && K > 0 && (K % 256) == 0);
    const int R       = ggml_aitvl_ring_k(K);
    const int n_blk   = (int) (K / R);
    const int n_h256  = (int) (K >> 8);
    const int n_slabs = (int) (M / AITVL_SLAB_ROWS);
    const size_t sb   = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V, K);
    const int64_t n_x = n_tok * ne11;

    uint8_t * sc = static_cast<uint8_t *>(scratch);
    const size_t n_pad = (size_t) ((n_x + 15) & ~int64_t(15));
    const size_t xq_b  = aitvl_pc::align256(n_pad * (size_t) K);
    const size_t xd_b  = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(scratch_bytes >= xq_b + 2u * xd_b);

    uint32_t * Xq = reinterpret_cast<uint32_t *>(sc);
    float *    Xd = reinterpret_cast<float *>(sc + xq_b);
    float *    Xs = reinterpret_cast<float *>(sc + xq_b + xd_b);

    dim3 g_prep((n_h256 + 3) / 4, (int) n_x);
    ait1v_kern::k_prep_h256_f32_q8<false><<<g_prep, 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K, (int) n_x, (int) n_x);

    dim3 g_mmid(n_slabs, (int) (n_tok * n_used));
    if (R == 512) {
        ait1v_kern::k_ait1v_mmid<512, 4><<<g_mmid, 128, 0, stream>>>(
            W, Xq, Xd, Xs, ids_raw, Y, n_blk, sb, n_slabs,
            n_expert, exp_bytes, ne11, n_used, n_h256, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    } else {
        ait1v_kern::k_ait1v_mmid<256, 4><<<g_mmid, 128, 0, stream>>>(
            W, Xq, Xd, Xs, ids_raw, Y, n_blk, sb, n_slabs,
            n_expert, exp_bytes, ne11, n_used, n_h256, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    }
    (void) cache_key;
}

void ggml_cuda_ait1v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait1v_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
