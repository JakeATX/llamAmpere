// =================================================================================================
// GGML_TYPE_AIT1V_T2B (type 145, 1.004 bpw): Fast Ampere (sm_80/86/89) Tail-Biting V=4, k=4 Trellis
//   - L = 18 bits (S = 16,384, 16 branches/step), TRI-2B (sum of two u8 bytes, [0..510]), centre = 255.0f.
//   - Legacy GGML_TYPE_AIT1V (type 144, IH4_ROT_0C [0..60] or pre-split TRI-2B) is retired and refused on load.
//   - SOA-16 layout per 16-row slab: [n_blk * ((R/256)*512) B SOA-16 words][D_row: 16*f16]
//     (row_size = K/8 + 2 B, slab_nbytes = 2*K + 32 B, always 32 B aligned).
//   - Native K % 256 == 0, M % 16 == 0.
//   - Key Ampere optimizations:
//       1. Register-only H256 Walsh-Hadamard prep (0 SMEM tmp, 0 __syncwarp) wired through the
//          CUDA-graph-safe 2-slot activation-prep cache (aitvl_pc, natural layout, zero transpose).
//       2. Direct TRI-2B raw unsigned-byte sum (a + b, [0..510]): zero nibble masks, zero shift
//          corrections, 2 dp4a (N=1) / 2 MMA (N=2..16) directly from registers.
//       3. Half-slab 8-row CTA (512x4w for R=512, 256x4w for R=256) at N=1 for exact 32 B
//          coalesced weight sectors, vectorized uint4 activation loads, and early d_row load.
//       4. N = 2..16: 4/8 warps per 16-row slab, branchless masked ring preload, padded SMEM
//          epilogue (stride 20 avoids 4-way bank conflicts), 0 register spills.
//       5. MoE MUL_MAT_ID: 100% CUDA-graph-safe (0 D2H syncs, 0 stream syncs) with partial-
//          broadcast (slot % ne11) direct path and linked-list zero-sync expert-bucket 2-MMA.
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
static __device__ __forceinline__ uint32_t ld_ca_nv(const uint32_t * p) {
    return __ldg(p);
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
        int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void decode_ab(uint32_t st_masked, uint32_t & a, uint32_t & b) {
    a = (st_masked & AIT1V_T2B_MASK) * AIT1V_T2B_K0;
    const uint32_t r = shfr(a, a, 16u);
    b = r * AIT1V_T2B_K1;
}
#endif

// Register-only H256 FP32 -> INT8 prep (0 SMEM tmp, 0 __syncwarp, natural row-major [N, K]).
static __global__ void __launch_bounds__(128) k_prep_h256_f32_q8_fast(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_out,
        float * __restrict__ Xd, float * __restrict__ Xs, int K, int N_TOK) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_h256 = K >> 8, hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int tok = blockIdx.y;
    if (tok >= N_TOK) return;

    const float4 * xp = reinterpret_cast<const float4 *>(X + (int64_t) tok * K + (hb << 8));
    const float4 f0 = __ldg(xp + (lane << 1));
    const float4 f1 = __ldg(xp + (lane << 1) + 1);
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
    const int64_t job = (int64_t) tok * n_h256 + hb;
    uint32_t * dst = Xq_out + (size_t) job * 64u + (lane << 1);
    *reinterpret_cast<uint2 *>(dst) = make_uint2(qv[0], qv[1]);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = d_x; Xs[job] = (float) sum_q * d_x; }
}

// Fast N=1 8-row half-slab TRI-2B kernel (exact 32 B coalesced sectors, uint4 X, early d_row).
template <int R, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k_ait1v_n1_half(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        float * __restrict__ Y,
        int n_blk, size_t slab_bytes, int n_slabs) {
#if __CUDA_ARCH__ >= 800
    __shared__ float s_red[WARPS * 8];
    const int half_id = blockIdx.x;
    const int g       = half_id >> 1;
    const int r_half  = half_id & 1;
    if (g >= n_slabs) return;

    constexpr int N_WORDS = (R == 512) ? 16 : 8;
    constexpr int GRP_W   = N_WORDS / 4; // 4 for R=512, 2 for R=256
    constexpr int BLK_W   = N_WORDS * AITVL_SLAB_ROWS;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r    = lane & 7;
    const int row  = (r_half << 3) + r;
    const int grp  = lane >> 3;        // 0..3
    const int wi0  = grp * GRP_W;

    const uint8_t * slab = W + (size_t) g * slab_bytes;
    const uint32_t * Wp  = reinterpret_cast<const uint32_t *>(slab);
    const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk * BLK_W * 4u);
    const __half d_h     = (warp == 0 && grp == 0) ? __ldg(d_row + row) : __float2half(0.0f);

    float sum = 0.0f;
    for (int blk = warp; blk < n_blk; blk += WARPS) {
        const uint32_t * bw = Wp + (size_t) blk * BLK_W + row;
        const int hb = (R == 512) ? (blk * 2 + (grp >> 1)) : blk;
        const int xq4_off = (R == 512) ? ((grp & 1) * 8) : (grp * 4);
        const uint4 * xq4 = reinterpret_cast<const uint4 *>(Xq + (size_t) hb * 64u) + xq4_off;

        uint32_t ww[GRP_W + 1];
        #pragma unroll
        for (int w = 0; w <= GRP_W; ++w) {
            ww[w] = ld_ca_nv(bw + ((wi0 + w) & (N_WORDS - 1)) * 16);
        }

        int acc = 0;
        #pragma unroll
        for (int w = 0; w < GRP_W; ++w) {
            const uint32_t wc = ww[w], wn = ww[w + 1];
            const uint4 xv0 = __ldg(xq4 + w * 2 + 0);
            const uint4 xv1 = __ldg(xq4 + w * 2 + 1);
            uint32_t a, b;
            #define AIT1V_STEP(ST, XV) \
                decode_ab((ST), a, b); \
                acc = dp4a_u8s8(a, (XV), acc); \
                acc = dp4a_u8s8(b, (XV), acc);
            AIT1V_STEP(wc, xv0.x);
            AIT1V_STEP(wc >> 4, xv0.y);
            AIT1V_STEP(wc >> 8, xv0.z);
            AIT1V_STEP(wc >> 12, xv0.w);
            AIT1V_STEP(shfr(wc, wn, 16u), xv1.x);
            AIT1V_STEP(shfr(wc, wn, 20u), xv1.y);
            AIT1V_STEP(shfr(wc, wn, 24u), xv1.z);
            AIT1V_STEP(shfr(wc, wn, 28u), xv1.w);
            #undef AIT1V_STEP
        }
        const bool charge = (R == 512) ? ((grp & 1) == 0) : (grp == 0);
        sum += (float) acc * __ldg(Xd + hb) - (charge ? AIT1V_T2B_CENTRE * __ldg(Xs + hb) : 0.0f);
    }

    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    if (grp == 0) s_red[warp * 8 + r] = sum;
    __syncthreads();
    if (warp == 0 && grp == 0) {
        float tot = s_red[r];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) tot += s_red[w * 8 + r];
        Y[g * 16 + row] = tot * __half2float(d_h);
    }
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) n_blk; (void) slab_bytes; (void) n_slabs;
#endif
}

// Fast 16-row TRI-2B slab body (preloaded SOA-16 ring + uint4 X + early d_row, used by MMID direct).
template <int R, int WARPS>
static __device__ __forceinline__ float n1_slab_body_fast(
        const uint8_t * __restrict__ slab,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        int blk_start, int blk_end, int n_blk_total,
        int warp, int lane, float * s_red) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_WORDS = (R == 512) ? 16 : 8;
    constexpr int HALF_W  = N_WORDS / 2;
    constexpr int BLK_W   = N_WORDS * AITVL_SLAB_ROWS;
    const int r   = lane & 15;
    const int hi  = lane >> 4;
    const int wi0 = hi * HALF_W;
    const uint32_t * W = reinterpret_cast<const uint32_t *>(slab);
    const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk_total * BLK_W * 4u);
    const __half d_h = (warp == 0 && hi == 0) ? __ldg(d_row + r) : __float2half(0.0f);

    float sum = 0.0f;
    for (int blk = blk_start + warp; blk < blk_end; blk += WARPS) {
        const uint32_t * bw = W + (size_t) blk * BLK_W + r;
        if constexpr (R == 512) {
            const int hb = blk * 2 + hi;
            const uint4 * xq4 = reinterpret_cast<const uint4 *>(Xq + (size_t) hb * 64u);
            uint32_t ww[9];
            #pragma unroll
            for (int w = 0; w < 9; ++w) ww[w] = ld_ca_nv(bw + ((wi0 + w) & 15) * 16);
            int acc = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t wc = ww[w], wn = ww[w + 1];
                const uint4 xv0 = __ldg(xq4 + w * 2 + 0);
                const uint4 xv1 = __ldg(xq4 + w * 2 + 1);
                uint32_t a, b;
                #define AIT1V_STEP(ST, XV) \
                    decode_ab((ST), a, b); \
                    acc = dp4a_u8s8(a, (XV), acc); \
                    acc = dp4a_u8s8(b, (XV), acc);
                AIT1V_STEP(wc, xv0.x);
                AIT1V_STEP(wc >> 4, xv0.y);
                AIT1V_STEP(wc >> 8, xv0.z);
                AIT1V_STEP(wc >> 12, xv0.w);
                AIT1V_STEP(shfr(wc, wn, 16u), xv1.x);
                AIT1V_STEP(shfr(wc, wn, 20u), xv1.y);
                AIT1V_STEP(shfr(wc, wn, 24u), xv1.z);
                AIT1V_STEP(shfr(wc, wn, 28u), xv1.w);
                #undef AIT1V_STEP
            }
            sum += (float) acc * __ldg(Xd + hb) - AIT1V_T2B_CENTRE * __ldg(Xs + hb);
        } else {
            const int hb = blk;
            const uint4 * xq4 = reinterpret_cast<const uint4 *>(Xq + (size_t) hb * 64u) + hi * 8;
            uint32_t ww[5];
            #pragma unroll
            for (int w = 0; w < 5; ++w) ww[w] = ld_ca_nv(bw + ((wi0 + w) & 7) * 16);
            int acc = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t wc = ww[w], wn = ww[w + 1];
                const uint4 xv0 = __ldg(xq4 + w * 2 + 0);
                const uint4 xv1 = __ldg(xq4 + w * 2 + 1);
                uint32_t a, b;
                #define AIT1V_STEP(ST, XV) \
                    decode_ab((ST), a, b); \
                    acc = dp4a_u8s8(a, (XV), acc); \
                    acc = dp4a_u8s8(b, (XV), acc);
                AIT1V_STEP(wc, xv0.x);
                AIT1V_STEP(wc >> 4, xv0.y);
                AIT1V_STEP(wc >> 8, xv0.z);
                AIT1V_STEP(wc >> 12, xv0.w);
                AIT1V_STEP(shfr(wc, wn, 16u), xv1.x);
                AIT1V_STEP(shfr(wc, wn, 20u), xv1.y);
                AIT1V_STEP(shfr(wc, wn, 24u), xv1.z);
                AIT1V_STEP(shfr(wc, wn, 28u), xv1.w);
                #undef AIT1V_STEP
            }
            sum += (float) acc * __ldg(Xd + hb) - (hi == 0 ? AIT1V_T2B_CENTRE * __ldg(Xs + hb) : 0.0f);
        }
    }

    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    if (hi == 0) s_red[warp * 16 + r] = sum;
    __syncthreads();
    if (warp == 0 && hi == 0) {
        float tot = s_red[r];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) tot += s_red[w * 16 + r];
        return tot * __half2float(d_h);
    }
    return 0.0f;
#else
    (void) slab; (void) Xq; (void) Xd; (void) Xs; (void) blk_start; (void) blk_end; (void) n_blk_total; (void) warp; (void) lane; (void) s_red;
    return 0.0f;
#endif
}

// Fast N = 2..16: multi-warp/slab, natural Xq (no transpose), preloaded SOA-16 words, TRI-2B 2-MMA.
template <int R, int NTILES, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k_ait1v_n16_fast(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        float * __restrict__ Y,
        int K, int N_TOK, int n_blk, int n_h256,
        size_t slab_bytes, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_WORDS    = (R == 512) ? 16 : 8;
    constexpr int W_PER_WARP = N_WORDS / WARPS;
    constexpr int BLK_W      = N_WORDS * AITVL_SLAB_ROWS;
    const int g_slab = blockIdx.x;
    const int warp   = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_g    = lane >> 2;
    const int t      = lane & 3;
    const int sh_lo  = t * 4;
    const int sh_hi  = sh_lo + 16;
    const int c_col0 = t * 2, c_col1 = c_col0 + 1;
    const int k_words = K >> 2;
    const int wi0     = warp * W_PER_WARP;
    const int row_lo  = r_g, row_hi = r_g + 8;

    const uint8_t * slab = W + (size_t) g_slab * slab_bytes;
    const uint32_t * Wp  = reinterpret_cast<const uint32_t *>(slab);

    constexpr int SUB_MASK  = (R == 512) ? ((WARPS == 4) ? 1 : 3) : (WARPS - 1);
    constexpr int SUB_SHIFT = (WARPS == 4) ? 1 : 2;
    const bool charge = ((warp & SUB_MASK) == 0);

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * bw = Wp + (size_t) blk * BLK_W;
        const int hb = (R == 512) ? (blk * 2 + (warp >> SUB_SHIFT)) : blk;

        uint32_t wl[W_PER_WARP + 1], wh[W_PER_WARP + 1];
        #pragma unroll
        for (int w = 0; w <= W_PER_WARP; ++w) {
            const int wi = (wi0 + w) & (N_WORDS - 1);
            wl[w] = ld_ca_nv(bw + wi * 16 + row_lo);
            wh[w] = ld_ca_nv(bw + wi * 16 + row_hi);
        }

        int c_ab[NTILES][4];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            c_ab[nt][0] = c_ab[nt][1] = c_ab[nt][2] = c_ab[nt][3] = 0;
        }

        #pragma unroll
        for (int w = 0; w < W_PER_WARP; ++w) {
            const int wi = wi0 + w;
            const uint32_t s0 = wl[w] >> sh_lo;
            const uint32_t s1 = wh[w] >> sh_lo;
            const uint32_t s2 = shfr(wl[w], wl[w + 1], (uint32_t) sh_hi);
            const uint32_t s3 = shfr(wh[w], wh[w + 1], (uint32_t) sh_hi);
            const int k4_off  = (blk * N_WORDS + wi) * 8 + t;

            uint32_t b0[NTILES], b1[NTILES];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + r_g;
                if (tok < N_TOK) {
                    const uint32_t * xp = Xq + (size_t) tok * k_words + k4_off;
                    b0[nt] = __ldg(xp);
                    b1[nt] = __ldg(xp + 4);
                } else {
                    b0[nt] = 0u; b1[nt] = 0u;
                }
            }

            uint32_t a0, q0, a1, q1, a2, q2, a3, q3;
            decode_ab(s0, a0, q0); decode_ab(s1, a1, q1);
            decode_ab(s2, a2, q2); decode_ab(s3, a3, q3);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                mma_m16n8k32_u8s8(c_ab[nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                mma_m16n8k32_u8s8(c_ab[nt], q0, q1, q2, q3, b0[nt], b1[nt]);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok0 = nt * 8 + c_col0, tok1 = nt * 8 + c_col1;
            const float xd0 = (tok0 < N_TOK) ? __ldg(Xd + (size_t) tok0 * n_h256 + hb) : 0.0f;
            const float xd1 = (tok1 < N_TOK) ? __ldg(Xd + (size_t) tok1 * n_h256 + hb) : 0.0f;
            const float xs0 = (charge && tok0 < N_TOK) ? (__ldg(Xs + (size_t) tok0 * n_h256 + hb) * -AIT1V_T2B_CENTRE) : 0.0f;
            const float xs1 = (charge && tok1 < N_TOK) ? (__ldg(Xs + (size_t) tok1 * n_h256 + hb) * -AIT1V_T2B_CENTRE) : 0.0f;
            acc[nt][0] += fmaf((float) c_ab[nt][0], xd0, xs0);
            acc[nt][1] += fmaf((float) c_ab[nt][1], xd1, xs1);
            acc[nt][2] += fmaf((float) c_ab[nt][2], xd0, xs0);
            acc[nt][3] += fmaf((float) c_ab[nt][3], xd1, xs1);
        }
    }

    __shared__ float s_out[WARPS][NTILES * 8][20]; // stride 20 avoids 4-way bank conflicts
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col0 = nt * 8 + c_col0, col1 = nt * 8 + c_col1;
        s_out[warp][col0][r_g]     = acc[nt][0];
        s_out[warp][col1][r_g]     = acc[nt][1];
        s_out[warp][col0][r_g + 8] = acc[nt][2];
        s_out[warp][col1][r_g + 8] = acc[nt][3];
    }
    __syncthreads();
    const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk * BLK_W * 4u);
    for (int idx = threadIdx.x; idx < N_TOK * 16; idx += WARPS * 32) {
        const int col = idx >> 4, r = idx & 15;
        float sum = s_out[0][col][r];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) sum += s_out[w][col][r];
        Y[(int64_t) col * ldy + g_slab * 16 + r] = sum * __half2float(__ldg(d_row + r));
    }
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) Y; (void) K; (void) N_TOK; (void) n_blk; (void) n_h256; (void) slab_bytes; (void) ldy;
#endif
}

// Fast fused CUDA-graph-safe MoE MUL_MAT_ID direct kernel (TRI-2B, preloaded words, 0 spills).
template <int R, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32) k_ait1v_mmid_direct(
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
    __shared__ float s_red[WARPS * 16];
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
    const int x_row = (ne11 == 1) ? tok
                    : (ne11 == n_used) ? (tok * (int) ne11 + slot)
                    : (tok * (int) ne11 + slot % (int) ne11);
    const uint8_t * slab = W + (size_t) eid * exp_bytes + (size_t) g * slab_bytes;
    const float val = n1_slab_body_fast<R, WARPS>(
        slab,
        Xq + (size_t) x_row * (size_t) n_h256 * 64u,
        Xd + (size_t) x_row * (size_t) n_h256,
        Xs + (size_t) x_row * (size_t) n_h256,
        0, n_blk, n_blk, warp, lane, s_red);
    if (warp == 0 && lane < 16) y_out[lane] = val;
}

// Zero-sync linked-list expert bucketing (no max_cap, handles 100% skew & OOB IDs, CUDA-graph-safe).
static __global__ void k_ait1v_moe_bucket_ll(
        const uint8_t * __restrict__ ids_raw,
        int32_t * __restrict__ head,
        int32_t * __restrict__ next_p,
        int32_t * __restrict__ active_exps,
        int32_t * __restrict__ n_active,
        float * __restrict__ Y,
        int M, int n_pairs, int n_expert, int n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    const int tok  = i / n_used;
    const int slot = i - tok * n_used;
    const int32_t eid = *reinterpret_cast<const int32_t *>(ids_raw + (int64_t) slot * ids_nb0 + (int64_t) tok * ids_nb1);
    if (eid < 0 || eid >= n_expert) {
        float * y_out = Y + (int64_t) tok * y_nb2_f + (int64_t) slot * y_nb1_f;
        for (int r = 0; r < M; ++r) y_out[r] = 0.0f;
        return;
    }
    const int32_t old = atomicExch(head + eid, i);
    next_p[i] = old;
    if (old == -1) {
        const int32_t pos = atomicAdd(n_active, 1);
        active_exps[pos] = eid;
    }
}

// Compact linked-list expert-grouped TRI-2B 2-MMA (4 warps/slab, preloaded words, 0 spills).
template <int R>
static __global__ void __launch_bounds__(128) k_ait1v_mmid_bucket_mma(
        const uint8_t * __restrict__ W,
        const uint32_t * __restrict__ Xq,
        const float * __restrict__ Xd,
        const float * __restrict__ Xs,
        const int32_t * __restrict__ head,
        const int32_t * __restrict__ next_p,
        const int32_t * __restrict__ active_exps,
        const int32_t * __restrict__ n_active,
        float * __restrict__ Y,
        int K, int n_blk, int n_h256, int n_slabs,
        size_t slab_bytes, size_t exp_bytes, int n_used,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    const int a_idx = blockIdx.y;
    if (a_idx >= *n_active) return;
    const int eid    = active_exps[a_idx];
    const int g_slab = blockIdx.x;
    const int warp   = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_g    = lane >> 2, t = lane & 3;
    const int sh_lo  = t * 4, sh_hi = sh_lo + 16;
    const int c_col0 = t * 2, c_col1 = c_col0 + 1;
    const int k_words = K >> 2;

    constexpr int N_WORDS    = (R == 512) ? 16 : 8;
    constexpr int W_PER_WARP = N_WORDS / 4;
    constexpr int BLK_W      = N_WORDS * AITVL_SLAB_ROWS;
    const int wi0 = warp * W_PER_WARP;
    const int row_lo = r_g, row_hi = r_g + 8;
    const bool charge = (R == 512) ? ((warp & 1) == 0) : (warp == 0);

    const uint8_t * slab = W + (size_t) eid * exp_bytes + (size_t) g_slab * slab_bytes;
    const uint32_t * Wp  = reinterpret_cast<const uint32_t *>(slab);
    const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk * BLK_W * 4u);

    __shared__ int32_t s_pairs[8];
    __shared__ float   s_out[4][8][20]; // stride 20 avoids 4-way bank conflicts

    int cur = head[eid];
    while (cur != -1) {
        if (threadIdx.x == 0) {
            int p = cur, k = 0;
            while (p != -1 && k < 8) {
                s_pairs[k++] = p;
                p = next_p[p];
            }
            for (; k < 8; ++k) s_pairs[k] = -1;
        }
        __syncthreads();

        const int my_pair = s_pairs[r_g];
        const int my_tok  = (my_pair >= 0) ? (my_pair / n_used) : -1;
        const int p_c0    = s_pairs[c_col0];
        const int p_c1    = s_pairs[c_col1];
        const int tok0    = (p_c0 >= 0) ? (p_c0 / n_used) : -1;
        const int tok1    = (p_c1 >= 0) ? (p_c1 / n_used) : -1;

        float acc[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint32_t * bw = Wp + (size_t) blk * BLK_W;
            const int hb = (R == 512) ? (blk * 2 + (warp >> 1)) : blk;

            uint32_t wl[W_PER_WARP + 1], wh[W_PER_WARP + 1];
            #pragma unroll
            for (int w = 0; w <= W_PER_WARP; ++w) {
                const int wi = (wi0 + w) & (N_WORDS - 1);
                wl[w] = ld_ca_nv(bw + wi * 16 + row_lo);
                wh[w] = ld_ca_nv(bw + wi * 16 + row_hi);
            }
            int ic[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int w = 0; w < W_PER_WARP; ++w) {
                const int wi = wi0 + w;
                const uint32_t s0 = wl[w] >> sh_lo;
                const uint32_t s1 = wh[w] >> sh_lo;
                const uint32_t s2 = shfr(wl[w], wl[w + 1], (uint32_t) sh_hi);
                const uint32_t s3 = shfr(wh[w], wh[w + 1], (uint32_t) sh_hi);
                uint32_t b0 = 0u, b1 = 0u;
                if (my_tok >= 0) {
                    const uint32_t * xp = Xq + (size_t) my_tok * k_words + (blk * N_WORDS + wi) * 8 + t;
                    b0 = __ldg(xp);
                    b1 = __ldg(xp + 4);
                }
                uint32_t a0, q0, a1, q1, a2, q2, a3, q3;
                decode_ab(s0, a0, q0); decode_ab(s1, a1, q1);
                decode_ab(s2, a2, q2); decode_ab(s3, a3, q3);
                mma_m16n8k32_u8s8(ic, a0, a1, a2, a3, b0, b1);
                mma_m16n8k32_u8s8(ic, q0, q1, q2, q3, b0, b1);
            }
            const float xd0 = (tok0 >= 0) ? __ldg(Xd + (size_t) tok0 * n_h256 + hb) : 0.0f;
            const float xd1 = (tok1 >= 0) ? __ldg(Xd + (size_t) tok1 * n_h256 + hb) : 0.0f;
            const float xs0 = (charge && tok0 >= 0) ? (__ldg(Xs + (size_t) tok0 * n_h256 + hb) * -AIT1V_T2B_CENTRE) : 0.0f;
            const float xs1 = (charge && tok1 >= 0) ? (__ldg(Xs + (size_t) tok1 * n_h256 + hb) * -AIT1V_T2B_CENTRE) : 0.0f;
            acc[0] += fmaf((float) ic[0], xd0, xs0);
            acc[1] += fmaf((float) ic[1], xd1, xs1);
            acc[2] += fmaf((float) ic[2], xd0, xs0);
            acc[3] += fmaf((float) ic[3], xd1, xs1);
        }

        s_out[warp][c_col0][r_g]     = acc[0];
        s_out[warp][c_col1][r_g]     = acc[1];
        s_out[warp][c_col0][r_g + 8] = acc[2];
        s_out[warp][c_col1][r_g + 8] = acc[3];
        __syncthreads();

        for (int idx = threadIdx.x; idx < 128; idx += 128) {
            const int col = idx >> 4, r = idx & 15;
            const int pair = s_pairs[col];
            if (pair >= 0) {
                const int tok  = pair / n_used;
                const int slot = pair - tok * n_used;
                const float sum = s_out[0][col][r] + s_out[1][col][r] + s_out[2][col][r] + s_out[3][col][r];
                Y[(int64_t) tok * y_nb2_f + (int64_t) slot * y_nb1_f + g_slab * 16 + r] = sum * __half2float(__ldg(d_row + r));
            }
        }
        // Advance to next tile cleanly after all threads read s_pairs[7]
        const int last_p = s_pairs[7];
        cur = (last_p >= 0) ? next_p[last_p] : -1;
        if (cur != -1) __syncthreads();
    }
    (void) n_slabs;
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) head; (void) next_p; (void) active_exps; (void) n_active;
    (void) Y; (void) K; (void) n_blk; (void) n_h256; (void) slab_bytes; (void) exp_bytes; (void) n_used;
    (void) y_nb1_f; (void) y_nb2_f;
#endif
}

} // namespace ait1v_kern

void ggml_cuda_ait1v_t2b_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT(M > 0 && (M % AITVL_SLAB_ROWS) == 0 && K > 0 && (K % 256) == 0 && N > 0);
    const int R       = ggml_aitvl_ring_k(K);
    const int n_blk   = (int) (K / R);
    const int n_h256  = (int) (K >> 8);
    const int n_slabs = (int) (M / AITVL_SLAB_ROWS);
    const size_t sb   = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);

    const size_t n_pad     = (size_t) ((N + 15) & ~int64_t(15));
    const size_t base_xq_b = aitvl_pc::align256(n_pad * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= base_xq_b + 2u * base_xd_b);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
    uint8_t * base    = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;

    uint32_t * Xq = reinterpret_cast<uint32_t *>(base);
    float *    Xd = reinterpret_cast<float *>(base + xq_b);
    float *    Xs = reinterpret_cast<float *>(base + xq_b + xd_b);

    if (!pv.hit) {
        for (int64_t n0 = 0; n0 < N; n0 += 65535) {
            const int nt = (int) std::min<int64_t>(65535, N - n0);
            dim3 g_prep((unsigned) ((n_h256 + 3) / 4), (unsigned) nt);
            ait1v_kern::k_prep_h256_f32_q8_fast<<<g_prep, 128, 0, stream>>>(
                X + n0 * K, Xq + n0 * (K >> 2), Xd + n0 * n_h256, Xs + n0 * n_h256, (int) K, nt);
        }
    }

    if (N == 1) {
        dim3 g_n1((unsigned) (n_slabs * 2), 1);
        if (R == 512) {
            ait1v_kern::k_ait1v_n1_half<512, 4><<<g_n1, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, n_blk, sb, n_slabs);
        } else {
            ait1v_kern::k_ait1v_n1_half<256, 4><<<g_n1, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, n_blk, sb, n_slabs);
        }
        return;
    }

    const int k_words = (int) (K >> 2);
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nt = (int) std::min<int64_t>(16, N - n0);
        const uint32_t * xq_c = Xq + n0 * k_words;
        const float *    xd_c = Xd + n0 * n_h256;
        const float *    xs_c = Xs + n0 * n_h256;
        float *          y_c  = Y  + n0 * ldy;
        dim3 g_n16((unsigned) n_slabs, 1);
        if (nt <= 8) {
            if (R == 512) {
                if (n_slabs <= 64) {
                    ait1v_kern::k_ait1v_n16_fast<512, 1, 8><<<g_n16, 256, 0, stream>>>(
                        W, xq_c, xd_c, xs_c, y_c, (int) K, nt, n_blk, n_h256, sb, ldy);
                } else {
                    ait1v_kern::k_ait1v_n16_fast<512, 1, 4><<<g_n16, 128, 0, stream>>>(
                        W, xq_c, xd_c, xs_c, y_c, (int) K, nt, n_blk, n_h256, sb, ldy);
                }
            } else {
                ait1v_kern::k_ait1v_n16_fast<256, 1, 4><<<g_n16, 128, 0, stream>>>(
                    W, xq_c, xd_c, xs_c, y_c, (int) K, nt, n_blk, n_h256, sb, ldy);
            }
        } else {
            if (R == 512) {
                ait1v_kern::k_ait1v_n16_fast<512, 2, 4><<<g_n16, 128, 0, stream>>>(
                    W, xq_c, xd_c, xs_c, y_c, (int) K, nt, n_blk, n_h256, sb, ldy);
            } else {
                ait1v_kern::k_ait1v_n16_fast<256, 2, 4><<<g_n16, 128, 0, stream>>>(
                    W, xq_c, xd_c, xs_c, y_c, (int) K, nt, n_blk, n_h256, sb, ldy);
            }
        }
    }
}

void ggml_cuda_ait1v_t2b_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait1v_t2b_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait1v_t2b_mul_mat_id_f32_ex(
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
    const size_t sb   = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);
    const int64_t n_x = n_tok * ne11;
    const int64_t n_pairs = n_tok * n_used;

    const size_t n_pad     = (size_t) ((n_x + 15) & ~int64_t(15));
    const size_t base_xq_b = aitvl_pc::align256(n_pad * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    const size_t prep_end  = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= prep_end);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, n_x, K, X, stream);
    uint8_t * base    = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;

    uint32_t * Xq = reinterpret_cast<uint32_t *>(base);
    float *    Xd = reinterpret_cast<float *>(base + xq_b);
    float *    Xs = reinterpret_cast<float *>(base + xq_b + xd_b);

    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            dim3 g_prep((unsigned) ((n_h256 + 3) / 4), (unsigned) ny);
            ait1v_kern::k_prep_h256_f32_q8_fast<<<g_prep, 128, 0, stream>>>(
                X + y0 * K, Xq + y0 * (K >> 2), Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K, ny);
        }
    }

    // Batched CUDA-graph-safe linked-list expert-grouped MMA when beneficial & bucket scratch fits.
    const size_t bucket_ints = (size_t) (2 * n_expert + n_pairs + 1);
    const size_t bucket_b    = aitvl_pc::align256(bucket_ints * sizeof(int32_t));
    const bool use_bucket    = (ne11 == 1 && n_tok >= 6 && n_expert > 0 && n_expert <= 256 &&
                                n_pairs >= n_expert && scratch_bytes >= prep_end + bucket_b);
    if (use_bucket) {
        int32_t * meta   = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(scratch) + prep_end);
        int32_t * head   = meta;
        int32_t * active = head + n_expert;
        int32_t * next_p = active + n_expert;
        int32_t * n_act  = next_p + n_pairs;
        cudaMemsetAsync(head, 0xFF, (size_t) n_expert * sizeof(int32_t), stream);
        cudaMemsetAsync(n_act, 0, sizeof(int32_t), stream);
        ait1v_kern::k_ait1v_moe_bucket_ll<<<(unsigned) ((n_pairs + 63) / 64), 64, 0, stream>>>(
            ids_raw, head, next_p, active, n_act, Y,
            (int) M, (int) n_pairs, (int) n_expert, (int) n_used,
            ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        const int max_gy = (int) std::min<int64_t>(n_expert, n_pairs);
        dim3 g_mma((unsigned) n_slabs, (unsigned) max_gy);
        if (R == 512) {
            ait1v_kern::k_ait1v_mmid_bucket_mma<512><<<g_mma, 128, 0, stream>>>(
                W, Xq, Xd, Xs, head, next_p, active, n_act, Y,
                (int) K, n_blk, n_h256, n_slabs, sb, exp_bytes, (int) n_used, y_nb1_f, y_nb2_f);
        } else {
            ait1v_kern::k_ait1v_mmid_bucket_mma<256><<<g_mma, 128, 0, stream>>>(
                W, Xq, Xd, Xs, head, next_p, active, n_act, Y,
                (int) K, n_blk, n_h256, n_slabs, sb, exp_bytes, (int) n_used, y_nb1_f, y_nb2_f);
        }
        return;
    }

    dim3 g_mmid((unsigned) n_slabs, (unsigned) n_pairs);
    if (R == 512) {
        ait1v_kern::k_ait1v_mmid_direct<512, 8><<<g_mmid, 256, 0, stream>>>(
            W, Xq, Xd, Xs, ids_raw, Y, n_blk, sb, n_slabs,
            n_expert, exp_bytes, ne11, n_used, n_h256, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    } else {
        ait1v_kern::k_ait1v_mmid_direct<256, 4><<<g_mmid, 128, 0, stream>>>(
            W, Xq, Xd, Xs, ids_raw, Y, n_blk, sb, n_slabs,
            n_expert, exp_bytes, ne11, n_used, n_h256, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
    }
}

void ggml_cuda_ait1v_t2b_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait1v_t2b_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
