// =================================================================================================
// GGML_TYPE_AIT175V (type 138, 1.752 bpw): Linear-Stream IH3_4BIT_D16 (gen_id=0, L=20)
//   - Single canonical default profile: 92.81% N(0,1) / 92.35% t5+H256 @ 1.75241 bpw
//   - Per 16-row slab: [W_pay: n_blk * 896 B (384 cw + 512 fw)][W_tail: 16*u32][D_row: 16*f16]
//   - Native K % 256 == 0 (handles K=768, 4096, 14336, 19968, ...)
//   - N = 1: zero-barrier lean SOA-16 dp4a (0 spills)
//   - N = 2..16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (0 spills)
//   - MoE MUL_MAT_ID: fused CUDA-graph-safe kernel (0 D2H syncs, 0 stream syncs, 0 spills)
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace ait175v_kern {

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
static __device__ __forceinline__ uint32_t merge_fine_ih3(uint32_t c, uint32_t fw, int m) {
    switch (m) {
        case 0:  return c + (fw & 0x01010101u) * 16u;
        case 1:  return c + (fw & 0x02020202u) *  8u;
        case 2:  return c + (fw & 0x04040404u) *  4u;
        case 3:  return c + (fw & 0x08080808u) *  2u;
        case 4:  return c + (fw & 0x10101010u);
        case 5:  return c + ((fw >> 1) & 0x10101010u);
        case 6:  return c + ((fw >> 2) & 0x10101010u);
        default: return c + ((fw >> 3) & 0x10101010u);
    }
}
static __device__ __forceinline__ uint32_t decode_q4_ih3(uint32_t st_raw, uint32_t fw, int m) {
    const uint32_t a = (st_raw & AIT175V_MASK) * AIT175V_K0;
    const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
    return merge_fine_ih3(c, fw, m);
}
static __device__ __forceinline__ uint32_t decode_q4_ih3_rt(uint32_t st_raw, uint32_t fw, int m_rt) {
    const uint32_t a = (st_raw & AIT175V_MASK) * AIT175V_K0;
    const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
    return c + ((fw >> m_rt) & 0x01010101u) * AIT175V_DELTA;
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
template <int WARPS>
static __device__ __forceinline__ void ait175v_slab_n1_body(
        const uint8_t * __restrict__ W_slab,
        const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        float * __restrict__ Y_slab,
        int K) {
#if __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in = lane & 15, hf = lane >> 4;
    const int n_blk = K >> 8;
    const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_slab + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail_w = __ldg(W_tail + r_in);
    constexpr float neg_c = -AIT175V_CENTRE;
    float acc = 0.0f;
    for (int blk = warp; blk < n_blk; blk += WARPS) {
        const uint8_t * bp = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp) + (hf * 3) * 16 + r_in;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES) + (hf * 4) * 16 + r_in;
        const uint32_t c0 = ld_cs_u32(cw), c1 = ld_cs_u32(cw + 16), c2 = ld_cs_u32(cw + 32);
        const uint32_t c3 = (hf == 0) ? ld_cs_u32(cw + 48)
                          : ((blk + 1 < n_blk) ? ld_cs_u32(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + r_in) : tail_w);
        const uint32_t * xb = reinterpret_cast<const uint32_t *>(Xq + blk * 256 + hf * 128);
        int dp = 0;
        { const uint32_t f=ld_cs_u32(fw); const uint4 x0=__ldg(reinterpret_cast<const uint4*>(xb)), x1=__ldg(reinterpret_cast<const uint4*>(xb+4));
          dp=dp4a_u8s8(decode_q4_ih3(c0,f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,3),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,6),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,9),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,12),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,15),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,18),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,21),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+16); const uint4 x0=__ldg(reinterpret_cast<const uint4*>(xb+8)), x1=__ldg(reinterpret_cast<const uint4*>(xb+12));
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,24),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,27),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,30),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,1),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,4),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,7),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,10),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,13),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+32); const uint4 x0=__ldg(reinterpret_cast<const uint4*>(xb+16)), x1=__ldg(reinterpret_cast<const uint4*>(xb+20));
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,16),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,19),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,22),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,25),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,28),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,31),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,2),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,5),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+48); const uint4 x0=__ldg(reinterpret_cast<const uint4*>(xb+24)), x1=__ldg(reinterpret_cast<const uint4*>(xb+28));
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,8),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,11),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,14),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,17),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,20),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,23),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,26),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,29),f,7),x1.w,dp); }
        const float cc = (hf == 0) ? (__ldg(Xs + blk) * neg_c) : 0.0f;
        acc += fmaf((float) dp, __ldg(Xd + blk), cc);
    }
    const float o = __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (hf == 0) acc += o;
    __shared__ float s_red[WARPS][16];
    if (hf == 0) s_red[warp][r_in] = acc;
    __syncthreads();
    if (warp == 0 && hf == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_red[w][r_in];
        Y_slab[r_in] = __half2float(__ldg(D_row + r_in)) * tot;
    }
#endif
}

template <int WARPS, int MIN_CTAS>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_t1_lean(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K) {
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const size_t slab_b = (size_t) (K >> 8) * AIT175V_BLOCK_BYTES + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    ait175v_slab_n1_body<WARPS>(W + (size_t) slab * slab_b, Xq, Xd, Xs, Y + slab * 16, K);
}

// Fused, CUDA-graph-safe MoE MUL_MAT_ID kernel (0 D2H syncs, 0 stream syncs, 0 spills).
template <int WARPS, int MIN_CTAS>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_mmid(
        const uint8_t * __restrict__ W_base, const int8_t * __restrict__ Xq_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int64_t s   = (int64_t) blockIdx.y;
    const int64_t tok = tok0 + (int64_t) blockIdx.z;
    float * Y_slab = Y_base + tok * y_nb2_f + s * y_nb1_f + slab * 16;
    const int32_t ex = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= n_expert) {
        if (threadIdx.x < 16) Y_slab[threadIdx.x] = 0.0f;
        return;
    }
    const int64_t n_h256 = K >> 8;
    const int64_t x_row  = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const size_t slab_b  = (size_t) n_h256 * AIT175V_BLOCK_BYTES + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    ait175v_slab_n1_body<WARPS>(
        W_base + (size_t) ex * exp_bytes + (size_t) slab * slab_b,
        Xq_base + x_row * K, Xd_base + x_row * n_h256, Xs_base + x_row * n_h256, Y_slab, K);
}

// Direct SOA-16 Tensor Core kernel (wins N=2..6, 0 spills).
template <int NTILES, int WARPS, int MIN_CTAS>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_imma_lean(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    const int slab = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (slab * 16 >= M) return;
    const int g = lane >> 2, t = lane & 3, n_blk = K >> 8;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t  * W_sl   = W + (size_t) slab * slab_b;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_sl + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_sl + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail0 = __ldg(W_tail + g);
    const uint32_t tail1 = __ldg(W_tail + g + 8);
    constexpr float neg_c = -AIT175V_CENTRE;

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    const int sh_a = t * 3, sh_b = (t + 4) * 3;
    for (int blk = warp; blk < n_blk; blk += WARPS) {
        const uint8_t  * bp = W_sl + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);

        int ci[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;

        auto do_half = [&](int jb, int w0, uint32_t nxt_a, uint32_t nxt_b) {
            const uint32_t a0 = ld_cs_u32(cw + (w0 + 0) * 16 + g);
            const uint32_t a1 = ld_cs_u32(cw + (w0 + 1) * 16 + g);
            const uint32_t a2 = ld_cs_u32(cw + (w0 + 2) * 16 + g);
            const uint32_t b0 = ld_cs_u32(cw + (w0 + 0) * 16 + g + 8);
            const uint32_t b1 = ld_cs_u32(cw + (w0 + 1) * 16 + g + 8);
            const uint32_t b2 = ld_cs_u32(cw + (w0 + 2) * 16 + g + 8);
            uint32_t a[4];

            auto exec = [&](int j, uint32_t la0, uint32_t ha0, uint32_t lb0, uint32_t hb0,
                            uint32_t la1, uint32_t ha1, uint32_t lb1, uint32_t hb1, int bsh) {
                const uint32_t fa = ld_cs_u32(fw + j * 16 + g);
                const uint32_t fb = ld_cs_u32(fw + j * 16 + g + 8);
                a[0] = decode_q4_ih3_rt(shfr(la0, ha0, (bsh + sh_a) & 31), fa, t);
                a[1] = decode_q4_ih3_rt(shfr(lb0, hb0, (bsh + sh_a) & 31), fb, t);
                a[2] = decode_q4_ih3_rt(shfr(la1, ha1, (bsh + sh_b) & 31), fa, t + 4);
                a[3] = decode_q4_ih3_rt(shfr(lb1, hb1, (bsh + sh_b) & 31), fb, t + 4);
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tok = nt * 8 + g;
                    uint32_t x0 = 0u, x1 = 0u;
                    if (tok < N) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) tok * K + blk * 256 + j * 32 + t * 4);
                        x0 = __ldg(xp); x1 = __ldg(xp + 4);
                    }
                    mma_m16n8k32_u8s8(ci[nt], a, x0, x1);
                }
            };
            exec(jb + 0, a0, a1, b0, b1, a0, a1, b0, b1, 0);
            const bool w12 = (t == 3);
            exec(jb + 1, w12 ? a1 : a0, w12 ? a2 : a1, w12 ? b1 : b0, w12 ? b2 : b1, a1, a2, b1, b2, 24);
            const bool w23 = (t >= 2);
            exec(jb + 2, a1, a2, b1, b2, w23 ? a2 : a1, w23 ? nxt_a : a2, w23 ? b2 : b1, w23 ? nxt_b : b2, 16);
            exec(jb + 3, a2, nxt_a, b2, nxt_b, a2, nxt_a, b2, nxt_b, 8);
        };
        const uint32_t mid_a = ld_cs_u32(cw + 3 * 16 + g);
        const uint32_t mid_b = ld_cs_u32(cw + 3 * 16 + g + 8);
        do_half(0, 0, mid_a, mid_b);
        uint32_t nxt_a, nxt_b;
        if (blk + 1 < n_blk) {
            const uint32_t * cwn = reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES);
            nxt_a = ld_cs_u32(cwn + g);
            nxt_b = ld_cs_u32(cwn + g + 8);
        } else {
            nxt_a = tail0;
            nxt_b = tail1;
        }
        do_half(4, 3, nxt_a, nxt_b);

        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
            if (col0 < N) {
                const float xd0 = __ldg(Xd + (int64_t) col0 * n_blk + blk);
                const float c0  = __ldg(Xs + (int64_t) col0 * n_blk + blk) * neg_c;
                acc[nt][0] += fmaf((float) ci[nt][0], xd0, c0);
                acc[nt][2] += fmaf((float) ci[nt][2], xd0, c0);
            }
            if (col1 < N) {
                const float xd1 = __ldg(Xd + (int64_t) col1 * n_blk + blk);
                const float c1  = __ldg(Xs + (int64_t) col1 * n_blk + blk) * neg_c;
                acc[nt][1] += fmaf((float) ci[nt][1], xd1, c1);
                acc[nt][3] += fmaf((float) ci[nt][3], xd1, c1);
            }
        }
    }

    constexpr int LD_RED = NTILES * 8;
    __shared__ float s_red[(WARPS - 1) * 16 * LD_RED];
    if (warp > 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 0]     = acc[nt][0];
            s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 1]     = acc[nt][1];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 0] = acc[nt][2];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float d_lo = __half2float(__ldg(D_row + g));
        const float d_hi = __half2float(__ldg(D_row + g + 8));
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
            if (col0 < N) {
                float s0 = acc[nt][0], s2 = acc[nt][2];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) {
                    s0 += s_red[(w * 16 + g) * LD_RED + col0];
                    s2 += s_red[(w * 16 + g + 8) * LD_RED + col0];
                }
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = d_lo * s0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = d_hi * s2;
            }
            if (col1 < N) {
                float s1 = acc[nt][1], s3 = acc[nt][3];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) {
                    s1 += s_red[(w * 16 + g) * LD_RED + col1];
                    s3 += s_red[(w * 16 + g + 8) * LD_RED + col1];
                }
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = d_lo * s1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = d_hi * s3;
            }
        }
    }
#endif
}

// Transposed Xq_T Tensor Core kernel (wins N=7..16, branchless uint4 STS.128, 0 spills).
template <int N_PAD, int WARPS, int MIN_CTAS>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_imma_god(
        const uint8_t * __restrict__ W, const uint32_t * __restrict__ Xq_T,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int NTILES = N_PAD / 8;
    constexpr int STR = 12;
    const int slab = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (slab * 16 >= M) return;
    const int row = lane & 15, sub = lane >> 4, g = lane >> 2, k4 = lane & 3, n_blk = K >> 8;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t  * W_sl   = W + (size_t) slab * slab_b;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_sl + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_sl + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail_r = __ldg(W_tail + row);
    constexpr float neg_c = -AIT175V_CENTRE;
    const uint32_t bs_sub = sub ? 24u : 0u;

    __shared__ __align__(16) uint32_t s_a[WARPS][2][16 * STR];
    uint32_t * const dst = s_a[warp][sub] + row * STR;
    const uint32_t * const sa0 = s_a[warp][0] + g * STR + k4;
    const uint32_t * const sa1 = s_a[warp][1] + g * STR + k4;

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    for (int blk = warp; blk < n_blk; blk += WARPS) {
        const uint8_t  * bp = W_sl + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
        const uint32_t c0 = ld_cs_u32(cw + row),      c1 = ld_cs_u32(cw + 16 + row), c2 = ld_cs_u32(cw + 32 + row);
        const uint32_t c3 = ld_cs_u32(cw + 48 + row), c4 = ld_cs_u32(cw + 64 + row), c5 = ld_cs_u32(cw + 80 + row);
        const uint32_t c6 = (blk + 1 < n_blk)
            ? ld_cs_u32(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + row)
            : tail_r;

        int ci[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;

        auto step_pair = [&](int p, uint32_t wa, uint32_t wb, uint32_t wc, uint32_t bs) {
            const uint32_t u0 = shfr(wa, wb, bs), u1 = shfr(wb, wc, bs);
            const uint32_t fv = ld_cs_u32(fw + (p * 2 + sub) * 16 + row);
            *reinterpret_cast<uint4 *>(dst + 0) = make_uint4(
                decode_q4_ih3(u0,              fv, 0), decode_q4_ih3(shfr(u0, u1,  3), fv, 1),
                decode_q4_ih3(shfr(u0, u1, 6), fv, 2), decode_q4_ih3(shfr(u0, u1,  9), fv, 3));
            *reinterpret_cast<uint4 *>(dst + 4) = make_uint4(
                decode_q4_ih3(shfr(u0, u1, 12), fv, 4), decode_q4_ih3(shfr(u0, u1, 15), fv, 5),
                decode_q4_ih3(shfr(u0, u1, 18), fv, 6), decode_q4_ih3(shfr(u0, u1, 21), fv, 7));
            __syncwarp();
            uint32_t a0[4] = { sa0[0], sa0[8 * STR], sa0[4], sa0[8 * STR + 4] };
            uint32_t a1[4] = { sa1[0], sa1[8 * STR], sa1[4], sa1[8 * STR + 4] };
            const uint32_t * xp0 = Xq_T + (size_t) (blk * 64 + (p * 2 + 0) * 8 + k4) * N_PAD + g;
            const uint32_t * xp1 = Xq_T + (size_t) (blk * 64 + (p * 2 + 1) * 8 + k4) * N_PAD + g;
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + g;
                uint32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                if (tok < N) {
                    b00 = __ldg(xp0 + nt * 8); b01 = __ldg(xp0 + nt * 8 + 4 * N_PAD);
                    b10 = __ldg(xp1 + nt * 8); b11 = __ldg(xp1 + nt * 8 + 4 * N_PAD);
                }
                mma_m16n8k32_u8s8(ci[nt], a0, b00, b01);
                mma_m16n8k32_u8s8(ci[nt], a1, b10, b11);
            }
            __syncwarp();
        };
        step_pair(0, c0, c1, c2, bs_sub);
        step_pair(1, sub ? c2 : c1, sub ? c3 : c2, sub ? c4 : c3, sub ? 8u : 16u);
        step_pair(2, c3, c4, c5, bs_sub);
        step_pair(3, sub ? c5 : c4, sub ? c6 : c5, c6, sub ? 8u : 16u);

        const int xbase = blk * N_PAD;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0i = nt * 8 + 2 * k4, c1i = c0i + 1;
            if (c0i < N) {
                const float xd0 = __ldg(Xd + xbase + c0i), cc0 = __ldg(Xs + xbase + c0i) * neg_c;
                acc[nt][0] += fmaf((float) ci[nt][0], xd0, cc0);
                acc[nt][2] += fmaf((float) ci[nt][2], xd0, cc0);
            }
            if (c1i < N) {
                const float xd1 = __ldg(Xd + xbase + c1i), cc1 = __ldg(Xs + xbase + c1i) * neg_c;
                acc[nt][1] += fmaf((float) ci[nt][1], xd1, cc1);
                acc[nt][3] += fmaf((float) ci[nt][3], xd1, cc1);
            }
        }
    }

    __syncthreads();
    constexpr int LD_RED = NTILES * 8;
    float * s_red = reinterpret_cast<float *>(s_a);
    if (warp > 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0i = nt * 8 + 2 * k4;
            s_red[((warp - 1) * 16 + g) * LD_RED + c0i + 0]     = acc[nt][0];
            s_red[((warp - 1) * 16 + g) * LD_RED + c0i + 1]     = acc[nt][1];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0i + 0] = acc[nt][2];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0i + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float d_lo = __half2float(__ldg(D_row + g));
        const float d_hi = __half2float(__ldg(D_row + g + 8));
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * k4, col1 = col0 + 1;
            if (col0 < N) {
                float s0 = acc[nt][0], s2 = acc[nt][2];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) {
                    s0 += s_red[(w * 16 + g) * LD_RED + col0];
                    s2 += s_red[(w * 16 + g + 8) * LD_RED + col0];
                }
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = d_lo * s0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = d_hi * s2;
            }
            if (col1 < N) {
                float s1 = acc[nt][1], s3 = acc[nt][3];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) {
                    s1 += s_red[(w * 16 + g) * LD_RED + col1];
                    s3 += s_red[(w * 16 + g + 8) * LD_RED + col1];
                }
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = d_lo * s1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = d_hi * s3;
            }
        }
    }
#endif
}

// Split-K N=1 kernel (optional fused H256 prep, L2-coherent partials, self-resetting acq_rel lock).
template <int WARPS, int MIN_CTAS, bool FUSED_PREP>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_t1_sk(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X_raw,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float * __restrict__ partials,
        uint32_t * __restrict__ locks,
        float * __restrict__ Y,
        int M, int K) {
#if __CUDA_ARCH__ >= 800
    const int slab = blockIdx.x;
    const int k_id = blockIdx.z;
    const int ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_in = lane & 15, hf = lane >> 4;
    const int n_blk = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t  * W_slab = W + (size_t) slab * slab_b;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_slab + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail_w = __ldg(W_tail + r_in);
    constexpr float neg_c = -AIT175V_CENTRE;

    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? WARPS : 1][64];
    float acc = 0.0f;
    for (int blk = b0 + warp; blk < b1; blk += WARPS) {
        const uint8_t * bp = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp) + (hf * 3) * 16 + r_in;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES) + (hf * 4) * 16 + r_in;
        const uint32_t c0 = ld_cs_u32(cw), c1 = ld_cs_u32(cw + 16), c2 = ld_cs_u32(cw + 32);
        const uint32_t c3 = (hf == 0) ? ld_cs_u32(cw + 48)
                          : ((blk + 1 < n_blk) ? ld_cs_u32(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + r_in) : tail_w);
        const uint32_t * xb;
        float xd_v, xs_v;
        if constexpr (FUSED_PREP) {
            uint32_t q0, q1;
            aitvl_sk::h256_warp_f32_to_q8(X_raw + (size_t) (blk << 8), c_sign_bits, lane, q0, q1, xd_v, xs_v);
            s_xq[warp][lane * 2 + 0] = q0;
            s_xq[warp][lane * 2 + 1] = q1;
            __syncwarp();
            xb = s_xq[warp] + hf * 32;
        } else {
            xb = reinterpret_cast<const uint32_t *>(Xq + blk * 256 + hf * 128);
            xd_v = __ldg(Xd + blk);
            xs_v = (hf == 0) ? __ldg(Xs + blk) : 0.0f;
        }
        auto ldx4 = [&](int off) -> uint4 {
            if constexpr (FUSED_PREP) return *reinterpret_cast<const uint4 *>(xb + off);
            else return __ldg(reinterpret_cast<const uint4 *>(xb + off));
        };
        int dp = 0;
        { const uint32_t f=ld_cs_u32(fw); const uint4 x0=ldx4(0), x1=ldx4(4);
          dp=dp4a_u8s8(decode_q4_ih3(c0,f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,3),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,6),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,9),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,12),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,15),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,18),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,21),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+16); const uint4 x0=ldx4(8), x1=ldx4(12);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,24),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,27),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c0,c1,30),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,1),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,4),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,7),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,10),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,13),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+32); const uint4 x0=ldx4(16), x1=ldx4(20);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,16),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,19),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,22),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,25),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,28),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c1,c2,31),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,2),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,5),f,7),x1.w,dp); }
        { const uint32_t f=ld_cs_u32(fw+48); const uint4 x0=ldx4(24), x1=ldx4(28);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,8),f,0),x0.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,11),f,1),x0.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,14),f,2),x0.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,17),f,3),x0.w,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,20),f,4),x1.x,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,23),f,5),x1.y,dp);
          dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,26),f,6),x1.z,dp); dp=dp4a_u8s8(decode_q4_ih3(shfr(c2,c3,29),f,7),x1.w,dp); }
        const float cc = (hf == 0) ? (xs_v * neg_c) : 0.0f;
        acc += fmaf((float) dp, xd_v, cc);
        if constexpr (FUSED_PREP) __syncwarp();
    }
    const float o = __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (hf == 0) acc += o;
    __shared__ float s_red[WARPS][16];
    if (hf == 0) s_red[warp][r_in] = acc;
    __syncthreads();
    if (ksplit == 1) {
        if (warp == 0 && hf == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += s_red[w][r_in];
            Y[slab * 16 + r_in] = __half2float(__ldg(D_row + r_in)) * tot;
        }
        return;
    }
    if (warp == 0 && hf == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_red[w][r_in];
        aitvl_sk::st_cg_f32(partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * 16u + r_in, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        if (warp == 0 && hf == 0) {
            const float * pb = partials + (size_t) slab * (size_t) ksplit * 16u + r_in;
            float tot = 0.0f;
            for (int k = 0; k < ksplit; ++k) tot += aitvl_sk::ld_cg_f32(pb + (size_t) k * 16u);
            Y[slab * 16 + r_in] = __half2float(__ldg(D_row + r_in)) * tot;
        }
    }
#endif
}

// Split-K N=2..6 Tensor Core kernel (optional fused H256 prep, L2-coherent partials).
template <int WARPS, int MIN_CTAS, bool FUSED_PREP>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_imma_lean_sk(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X_raw,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float * __restrict__ partials,
        uint32_t * __restrict__ locks,
        float * __restrict__ Y,
        int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int NTILES = 1;
    constexpr int N_PAD  = 8;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, n_blk = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t  * W_sl   = W + (size_t) slab * slab_b;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_sl + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_sl + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail0 = __ldg(W_tail + g);
    const uint32_t tail1 = __ldg(W_tail + g + 8);
    constexpr float neg_c = -AIT175V_CENTRE;

    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? WARPS : 1][FUSED_PREP ? 6 : 1][FUSED_PREP ? 64 : 1];
    __shared__ float s_xd[FUSED_PREP ? WARPS : 1][FUSED_PREP ? 6 : 1];
    __shared__ float s_xs[FUSED_PREP ? WARPS : 1][FUSED_PREP ? 6 : 1];

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const int sh_a = t * 3, sh_b = (t + 4) * 3;
    for (int blk = b0 + warp; blk < b1; blk += WARPS) {
        if constexpr (FUSED_PREP) {
            for (int tok = 0; tok < N; ++tok) {
                uint32_t q0, q1; float dx_v, sx_v;
                aitvl_sk::h256_warp_f32_to_q8(X_raw + (int64_t) tok * K + (blk << 8), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                s_xq[warp][tok][lane * 2 + 0] = q0;
                s_xq[warp][tok][lane * 2 + 1] = q1;
                if (lane == 0) { s_xd[warp][tok] = dx_v; s_xs[warp][tok] = sx_v; }
            }
            __syncwarp();
        }
        const uint8_t  * bp = W_sl + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);

        int ci[4] = { 0, 0, 0, 0 };
        auto do_half = [&](int jb, int w0, uint32_t nxt_a, uint32_t nxt_b) {
            const uint32_t a0 = ld_cs_u32(cw + (w0 + 0) * 16 + g);
            const uint32_t a1 = ld_cs_u32(cw + (w0 + 1) * 16 + g);
            const uint32_t a2 = ld_cs_u32(cw + (w0 + 2) * 16 + g);
            const uint32_t b0w = ld_cs_u32(cw + (w0 + 0) * 16 + g + 8);
            const uint32_t b1w = ld_cs_u32(cw + (w0 + 1) * 16 + g + 8);
            const uint32_t b2w = ld_cs_u32(cw + (w0 + 2) * 16 + g + 8);
            uint32_t a[4];

            auto exec = [&](int j, uint32_t la0, uint32_t ha0, uint32_t lb0, uint32_t hb0,
                            uint32_t la1, uint32_t ha1, uint32_t lb1, uint32_t hb1, int bsh) {
                const uint32_t fa = ld_cs_u32(fw + j * 16 + g);
                const uint32_t fb = ld_cs_u32(fw + j * 16 + g + 8);
                a[0] = decode_q4_ih3_rt(shfr(la0, ha0, (bsh + sh_a) & 31), fa, t);
                a[1] = decode_q4_ih3_rt(shfr(lb0, hb0, (bsh + sh_a) & 31), fb, t);
                a[2] = decode_q4_ih3_rt(shfr(la1, ha1, (bsh + sh_b) & 31), fa, t + 4);
                a[3] = decode_q4_ih3_rt(shfr(lb1, hb1, (bsh + sh_b) & 31), fb, t + 4);
                uint32_t x0 = 0u, x1 = 0u;
                if (g < N) {
                    if constexpr (FUSED_PREP) {
                        const uint32_t * xp = s_xq[warp][g] + j * 8 + t;
                        x0 = xp[0]; x1 = xp[4];
                    } else {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) g * K + blk * 256 + j * 32 + t * 4);
                        x0 = __ldg(xp); x1 = __ldg(xp + 4);
                    }
                }
                mma_m16n8k32_u8s8(ci, a, x0, x1);
            };
            exec(jb + 0, a0, a1, b0w, b1w, a0, a1, b0w, b1w, 0);
            const bool w12 = (t == 3);
            exec(jb + 1, w12 ? a1 : a0, w12 ? a2 : a1, w12 ? b1w : b0w, w12 ? b2w : b1w, a1, a2, b1w, b2w, 24);
            const bool w23 = (t >= 2);
            exec(jb + 2, a1, a2, b1w, b2w, w23 ? a2 : a1, w23 ? nxt_a : a2, w23 ? b2w : b1w, w23 ? nxt_b : b2w, 16);
            exec(jb + 3, a2, nxt_a, b2w, nxt_b, a2, nxt_a, b2w, nxt_b, 8);
        };
        const uint32_t mid_a = ld_cs_u32(cw + 3 * 16 + g);
        const uint32_t mid_b = ld_cs_u32(cw + 3 * 16 + g + 8);
        do_half(0, 0, mid_a, mid_b);
        uint32_t nxt_a, nxt_b;
        if (blk + 1 < n_blk) {
            const uint32_t * cwn = reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES);
            nxt_a = ld_cs_u32(cwn + g);
            nxt_b = ld_cs_u32(cwn + g + 8);
        } else {
            nxt_a = tail0; nxt_b = tail1;
        }
        do_half(4, 3, nxt_a, nxt_b);

        const int col0 = 2 * t, col1 = col0 + 1;
        if (col0 < N) {
            const float xd0 = FUSED_PREP ? s_xd[warp][col0] : __ldg(Xd + (int64_t) col0 * n_blk + blk);
            const float c0  = (FUSED_PREP ? s_xs[warp][col0] : __ldg(Xs + (int64_t) col0 * n_blk + blk)) * neg_c;
            acc[0] += fmaf((float) ci[0], xd0, c0);
            acc[2] += fmaf((float) ci[2], xd0, c0);
        }
        if (col1 < N) {
            const float xd1 = FUSED_PREP ? s_xd[warp][col1] : __ldg(Xd + (int64_t) col1 * n_blk + blk);
            const float c1  = (FUSED_PREP ? s_xs[warp][col1] : __ldg(Xs + (int64_t) col1 * n_blk + blk)) * neg_c;
            acc[1] += fmaf((float) ci[1], xd1, c1);
            acc[3] += fmaf((float) ci[3], xd1, c1);
        }
        if constexpr (FUSED_PREP) __syncwarp();
    }

    constexpr int LD_RED = NTILES * 8;
    __shared__ float s_red[(WARPS - 1) * 16 * LD_RED];
    if (warp > 0) {
        const int c0 = 2 * t;
        s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 0]     = acc[0];
        s_red[((warp - 1) * 16 + g) * LD_RED + c0 + 1]     = acc[1];
        s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 0] = acc[2];
        s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0 + 1] = acc[3];
    }
    __syncthreads();
    if (ksplit == 1) {
        if (warp == 0) {
            const float d_lo = __half2float(__ldg(D_row + g));
            const float d_hi = __half2float(__ldg(D_row + g + 8));
            const int col0 = 2 * t, col1 = col0 + 1;
            if (col0 < N) {
                float s0 = acc[0], s2 = acc[2];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) { s0 += s_red[(w * 16 + g) * LD_RED + col0]; s2 += s_red[(w * 16 + g + 8) * LD_RED + col0]; }
                Y[(int64_t) col0 * ldy + slab * 16 + g] = d_lo * s0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = d_hi * s2;
            }
            if (col1 < N) {
                float s1 = acc[1], s3 = acc[3];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) { s1 += s_red[(w * 16 + g) * LD_RED + col1]; s3 += s_red[(w * 16 + g + 8) * LD_RED + col1]; }
                Y[(int64_t) col1 * ldy + slab * 16 + g] = d_lo * s1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = d_hi * s3;
            }
        }
        return;
    }
    constexpr size_t TILE_F = 16u * (size_t) N_PAD;
    float * k_base = partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * TILE_F;
    if (warp == 0) {
        const int col0 = 2 * t, col1 = col0 + 1;
        if (col0 < N) {
            float s0 = acc[0], s2 = acc[2];
            #pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) { s0 += s_red[(w * 16 + g) * LD_RED + col0]; s2 += s_red[(w * 16 + g + 8) * LD_RED + col0]; }
            aitvl_sk::st_cg_f32(k_base + col0 * 16 + g, s0);
            aitvl_sk::st_cg_f32(k_base + col0 * 16 + g + 8, s2);
        }
        if (col1 < N) {
            float s1 = acc[1], s3 = acc[3];
            #pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) { s1 += s_red[(w * 16 + g) * LD_RED + col1]; s3 += s_red[(w * 16 + g + 8) * LD_RED + col1]; }
            aitvl_sk::st_cg_f32(k_base + col1 * 16 + g, s1);
            aitvl_sk::st_cg_f32(k_base + col1 * 16 + g + 8, s3);
        }
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) slab * (size_t) ksplit * TILE_F;
        for (int f4 = tid; f4 < (int) (N * 4); f4 += WARPS * 32) {
            const int col = f4 >> 2, r0 = (f4 & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < ksplit; ++k) {
                const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * 16 + r0);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            const float d0 = __half2float(__ldg(D_row + r0 + 0));
            const float d1 = __half2float(__ldg(D_row + r0 + 1));
            const float d2 = __half2float(__ldg(D_row + r0 + 2));
            const float d3 = __half2float(__ldg(D_row + r0 + 3));
            float * yp = Y + (int64_t) col * ldy + slab * 16 + r0;
            yp[0] = sum.x * d0; yp[1] = sum.y * d1; yp[2] = sum.z * d2; yp[3] = sum.w * d3;
        }
    }
#endif
}

// Split-K transposed Xq_T Tensor Core kernel (N=7..16, branchless uint4 STS.128, L2-coherent partials).
template <int N_PAD, int WARPS, int MIN_CTAS>
static __global__ void __launch_bounds__(WARPS * 32, MIN_CTAS) k_ait175v_imma_god_sk(
        const uint8_t * __restrict__ W, const uint32_t * __restrict__ Xq_T,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int NTILES = N_PAD / 8;
    constexpr int STR = 12;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, sub = lane >> 4, g = lane >> 2, k4 = lane & 3, n_blk = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const uint8_t  * W_sl   = W + (size_t) slab * slab_b;
    const uint32_t * W_tail = reinterpret_cast<const uint32_t *>(W_sl + pay_b);
    const half     * D_row  = reinterpret_cast<const half     *>(W_sl + pay_b + AITVL_SLAB_ROWS * 4u);
    const uint32_t tail_r = __ldg(W_tail + row);
    constexpr float neg_c = -AIT175V_CENTRE;
    const uint32_t bs_sub = sub ? 24u : 0u;

    __shared__ __align__(16) uint32_t s_a[WARPS][2][16 * STR];
    uint32_t * const dst = s_a[warp][sub] + row * STR;
    const uint32_t * const sa0 = s_a[warp][0] + g * STR + k4;
    const uint32_t * const sa1 = s_a[warp][1] + g * STR + k4;

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    for (int blk = b0 + warp; blk < b1; blk += WARPS) {
        const uint8_t  * bp = W_sl + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
        const uint32_t c0 = ld_cs_u32(cw + row),      c1 = ld_cs_u32(cw + 16 + row), c2 = ld_cs_u32(cw + 32 + row);
        const uint32_t c3 = ld_cs_u32(cw + 48 + row), c4 = ld_cs_u32(cw + 64 + row), c5 = ld_cs_u32(cw + 80 + row);
        const uint32_t c6 = (blk + 1 < n_blk)
            ? ld_cs_u32(reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES) + row)
            : tail_r;

        int ci[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;

        auto step_pair = [&](int p, uint32_t wa, uint32_t wb, uint32_t wc, uint32_t bs) {
            const uint32_t u0 = shfr(wa, wb, bs), u1 = shfr(wb, wc, bs);
            const uint32_t fv = ld_cs_u32(fw + (p * 2 + sub) * 16 + row);
            *reinterpret_cast<uint4 *>(dst + 0) = make_uint4(
                decode_q4_ih3(u0,              fv, 0), decode_q4_ih3(shfr(u0, u1,  3), fv, 1),
                decode_q4_ih3(shfr(u0, u1, 6), fv, 2), decode_q4_ih3(shfr(u0, u1,  9), fv, 3));
            *reinterpret_cast<uint4 *>(dst + 4) = make_uint4(
                decode_q4_ih3(shfr(u0, u1, 12), fv, 4), decode_q4_ih3(shfr(u0, u1, 15), fv, 5),
                decode_q4_ih3(shfr(u0, u1, 18), fv, 6), decode_q4_ih3(shfr(u0, u1, 21), fv, 7));
            __syncwarp();
            uint32_t a0[4] = { sa0[0], sa0[8 * STR], sa0[4], sa0[8 * STR + 4] };
            uint32_t a1[4] = { sa1[0], sa1[8 * STR], sa1[4], sa1[8 * STR + 4] };
            const uint32_t * xp0 = Xq_T + (size_t) (blk * 64 + (p * 2 + 0) * 8 + k4) * N_PAD + g;
            const uint32_t * xp1 = Xq_T + (size_t) (blk * 64 + (p * 2 + 1) * 8 + k4) * N_PAD + g;
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + g;
                uint32_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                if (tok < N) {
                    b00 = __ldg(xp0 + nt * 8); b01 = __ldg(xp0 + nt * 8 + 4 * N_PAD);
                    b10 = __ldg(xp1 + nt * 8); b11 = __ldg(xp1 + nt * 8 + 4 * N_PAD);
                }
                mma_m16n8k32_u8s8(ci[nt], a0, b00, b01);
                mma_m16n8k32_u8s8(ci[nt], a1, b10, b11);
            }
            __syncwarp();
        };
        step_pair(0, c0, c1, c2, bs_sub);
        step_pair(1, sub ? c2 : c1, sub ? c3 : c2, sub ? c4 : c3, sub ? 8u : 16u);
        step_pair(2, c3, c4, c5, bs_sub);
        step_pair(3, sub ? c5 : c4, sub ? c6 : c5, c6, sub ? 8u : 16u);

        const int xbase = blk * N_PAD;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0i = nt * 8 + 2 * k4, c1i = c0i + 1;
            if (c0i < N) {
                const float xd0 = __ldg(Xd + xbase + c0i), cc0 = __ldg(Xs + xbase + c0i) * neg_c;
                acc[nt][0] += fmaf((float) ci[nt][0], xd0, cc0);
                acc[nt][2] += fmaf((float) ci[nt][2], xd0, cc0);
            }
            if (c1i < N) {
                const float xd1 = __ldg(Xd + xbase + c1i), cc1 = __ldg(Xs + xbase + c1i) * neg_c;
                acc[nt][1] += fmaf((float) ci[nt][1], xd1, cc1);
                acc[nt][3] += fmaf((float) ci[nt][3], xd1, cc1);
            }
        }
    }

    __syncthreads();
    constexpr int LD_RED = NTILES * 8;
    float * s_red = reinterpret_cast<float *>(s_a);
    if (warp > 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0i = nt * 8 + 2 * k4;
            s_red[((warp - 1) * 16 + g) * LD_RED + c0i + 0]     = acc[nt][0];
            s_red[((warp - 1) * 16 + g) * LD_RED + c0i + 1]     = acc[nt][1];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0i + 0] = acc[nt][2];
            s_red[((warp - 1) * 16 + g + 8) * LD_RED + c0i + 1] = acc[nt][3];
        }
    }
    __syncthreads();
    constexpr size_t TILE_F = 16u * (size_t) N_PAD;
    float * k_base = partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * TILE_F;
    if (warp == 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * k4, col1 = col0 + 1;
            if (col0 < N) {
                float s0 = acc[nt][0], s2 = acc[nt][2];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) { s0 += s_red[(w * 16 + g) * LD_RED + col0]; s2 += s_red[(w * 16 + g + 8) * LD_RED + col0]; }
                aitvl_sk::st_cg_f32(k_base + col0 * 16 + g, s0);
                aitvl_sk::st_cg_f32(k_base + col0 * 16 + g + 8, s2);
            }
            if (col1 < N) {
                float s1 = acc[nt][1], s3 = acc[nt][3];
                #pragma unroll
                for (int w = 0; w < WARPS - 1; ++w) { s1 += s_red[(w * 16 + g) * LD_RED + col1]; s3 += s_red[(w * 16 + g + 8) * LD_RED + col1]; }
                aitvl_sk::st_cg_f32(k_base + col1 * 16 + g, s1);
                aitvl_sk::st_cg_f32(k_base + col1 * 16 + g + 8, s3);
            }
        }
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) slab * (size_t) ksplit * TILE_F;
        for (int f4 = tid; f4 < (int) (N * 4); f4 += WARPS * 32) {
            const int col = f4 >> 2, r0 = (f4 & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < ksplit; ++k) {
                const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * 16 + r0);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            const float d0 = __half2float(__ldg(D_row + r0 + 0));
            const float d1 = __half2float(__ldg(D_row + r0 + 1));
            const float d2 = __half2float(__ldg(D_row + r0 + 2));
            const float d3 = __half2float(__ldg(D_row + r0 + 3));
            float * yp = Y + (int64_t) col * ldy + slab * 16 + r0;
            yp[0] = sum.x * d0; yp[1] = sum.y * d1; yp[2] = sum.z * d2; yp[3] = sum.w * d3;
        }
    }
#endif
}

} // namespace ait175v_kern

void ggml_cuda_ait175v_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const int64_t n_h256 = K >> 8;
    const int n_slabs = (int) (M >> 4);
    const size_t n_pad_max = (size_t) ((N + 15) & ~int64_t(15));
    const size_t base_xq_b = aitvl_pc::align256(n_pad_max * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256(n_pad_max * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const int fused_env = aitvl_sk::env_fused_prep_mode();

    if (N == 1) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int target_k = (n_slabs > 256) ? 4 : ((n_slabs >= 128) ? 3 : 1);
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, (int) n_h256, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            if (ks > 1) {
                ait175v_kern::k_ait175v_t1_sk<4, 4, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K);
            } else {
                ait175v_kern::k_ait175v_t1_sk<4, 4, true><<<n_slabs, 128, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, nullptr, nullptr, Y, (int) M, (int) K);
            }
            return;
        }
        if (!pv.hit) {
            pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        }
        uint8_t  * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256((size_t) K);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256((size_t) n_h256 * sizeof(float));
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            ait175v_kern::k_prep_h256_f32_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), 1), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, 1, 1);
        }
        if (ks > 1) {
            ait175v_kern::k_ait175v_t1_sk<4, 4, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                W, nullptr, reinterpret_cast<const int8_t *>(Xq), Xd, Xs, parts, locks, Y, (int) M, (int) K);
        } else {
            ait175v_kern::k_ait175v_t1_lean<4, 4><<<n_slabs, 128, 0, stream>>>(
                W, reinterpret_cast<const int8_t *>(Xq), Xd, Xs, Y, (int) M, (int) K);
        }
        return;
    }

    if (N <= 6) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int target_k = (n_slabs >= 128) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 8, (int) n_h256, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            ait175v_kern::k_ait175v_imma_lean_sk<4, 4, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            return;
        }
        if (!pv.hit) {
            pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        }
        uint8_t  * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256((size_t) N * (size_t) K);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            ait175v_kern::k_prep_h256_f32_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) N), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, (int) N, (int) N);
        }
        if (ks > 1) {
            ait175v_kern::k_ait175v_imma_lean_sk<4, 4, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                W, nullptr, reinterpret_cast<const int8_t *>(Xq), Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
        } else {
            ait175v_kern::k_ait175v_imma_lean<1, 4, 4><<<n_slabs, 128, 0, stream>>>(
                W, reinterpret_cast<const int8_t *>(Xq), Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
        }
        return;
    }

    if (N <= 8) {
        const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_TRANS_8, N, K, X, stream);
        uint8_t  * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256(8u * (size_t) K);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256(8u * (size_t) n_h256 * sizeof(float));
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            ait175v_kern::k_prep_h256_f32_q8<true><<<dim3((unsigned) ((n_h256 + 3) / 4), 8), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, (int) N, 8);
        }
        const int target_k = (n_slabs >= 128) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 8, (int) n_h256, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (ks > 1) {
            ait175v_kern::k_ait175v_imma_god_sk<8, 8, 2><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(
                W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
        } else {
            ait175v_kern::k_ait175v_imma_god<8, 8, 2><<<n_slabs, 256, 0, stream>>>(
                W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
        }
        return;
    }

    if (N <= 16) {
        const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_TRANS_16, N, K, X, stream);
        uint8_t  * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256(16u * (size_t) K);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256(16u * (size_t) n_h256 * sizeof(float));
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            ait175v_kern::k_prep_h256_f32_q8<true><<<dim3((unsigned) ((n_h256 + 3) / 4), 16), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, (int) N, 16);
        }
        const int target_k = (n_slabs >= 128 && n_slabs <= 256) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 16, (int) n_h256, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (ks > 1) {
            if (n_slabs <= 256) {
                ait175v_kern::k_ait175v_imma_god_sk<16, 4, 4><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                    W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait175v_kern::k_ait175v_imma_god_sk<16, 8, 3><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(
                    W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            if (n_slabs <= 256) {
                ait175v_kern::k_ait175v_imma_god<16, 4, 4><<<n_slabs, 128, 0, stream>>>(
                    W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait175v_kern::k_ait175v_imma_god<16, 8, 3><<<n_slabs, 256, 0, stream>>>(
                    W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
            }
        }
        return;
    }

    // N > 16: chunked LAYOUT_TRANS_16 (supports cache reuse across all N <= 512).
    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_TRANS_16, N, K, X, stream);
    const size_t c_xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256(16u * (size_t) K);
    const size_t c_xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256(16u * (size_t) n_h256 * sizeof(float));
    const size_t c_stride = c_xq_b + 2u * c_xd_b;
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        uint8_t  * pb = pv.from_cache ? (pv.base + (size_t) (n0 >> 4) * c_stride) : scr_base;
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + c_xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + c_xq_b + c_xd_b);
        float    * Y_c = Y + n0 * ldy;
        if (!pv.hit) {
            ait175v_kern::k_prep_h256_f32_q8<true><<<dim3((unsigned) ((n_h256 + 3) / 4), 16), 128, 0, stream>>>(
                X + n0 * K, Xq, Xd, Xs, (int) K, nc, 16);
        }
        if (n_slabs <= 256) {
            ait175v_kern::k_ait175v_imma_god<16, 4, 4><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            ait175v_kern::k_ait175v_imma_god<16, 8, 3><<<n_slabs, 256, 0, stream>>>(
                W, Xq, Xd, Xs, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait175v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait175v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait175v_mul_mat_id_f32_ex(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && n_tok > 0 && n_used > 0 && ne11 > 0);
    const int64_t n_h256 = K >> 8;
    const int64_t n_x    = ne11 * n_tok;
    const size_t base_xq_b = aitvl_pc::align256((size_t) n_x * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) n_x * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_xq_b + 2u * base_xd_b);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, n_x, K, X, stream);
    uint8_t  * base = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    uint32_t * Xq   = reinterpret_cast<uint32_t *>(base);
    float    * Xd   = reinterpret_cast<float    *>(base + xq_b);
    float    * Xs   = reinterpret_cast<float    *>(base + xq_b + xd_b);

    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            ait175v_kern::k_prep_h256_f32_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq + (y0 * K) / 4, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K, ny, ny);
        }
    }
    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        ait175v_kern::k_ait175v_mmid<4, 4><<<g, 128, 0, stream>>>(
            W, reinterpret_cast<const int8_t *>(Xq), Xd, Xs, ids_raw, Y,
            (int) M, (int) K, n_expert, exp_bytes, ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    }
}

void ggml_cuda_ait175v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait175v_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
