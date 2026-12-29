// =================================================================================================
// GGML_TYPE_AIT3V2 (type 139, 3.001 bpw): Tail-Biting V=2, k=6 IH4_ALT Trellis (R=512 & R=256)
//   - L = 21 bits (S = 32,768), K_MULT = 0x9E3779B9u, q0 = b0+b2, q1 = b1+b3 in [0..60], centre=30.
//   - SOA-16 layout per 16-row slab: [n_blk * ((R/256)*1536) B][D_row: 16*f16] (row_size = 3K/8+2 B).
//   - N = 1:      0-SMEM 1-warp float4 H256 prep + coalesced SOA-16 direct __ldg() dp4a + Split-K.
//   - N = 2..16:  8-warp LB2 static SMEM_Xq + direct __ldg() W_reg m16n8k32 u8xs8 IMMA + Split-K
//                 (0 B stack, 0 B spills, beats 3-stage/BARREL64 by eliminating L2 Xq contention).
//   - MoE MMID:   fused CUDA-graph-safe direct SOA-16 __ldg() dp4a kernel (0 D2H syncs).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ait3v2_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t sm_u32(const void * p) { return (uint32_t) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d; asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh)); return d;
}
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
static __device__ __forceinline__ uint32_t bfe21(uint32_t x, uint32_t pos) {
    uint32_t d; asm("bfe.u32 %0, %1, %2, 21;" : "=r"(d) : "r"(x), "r"(pos)); return d;
}
static __device__ __forceinline__ int dp4a_u8s8(uint32_t a, uint32_t b, int c) {
    int o; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(a), "r"(b), "r"(c)); return o;
}
static __device__ __forceinline__ void mma_u8s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void cp_ca16(uint32_t sm, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

static __device__ __forceinline__ uint32_t dec4_ih4_k6(uint32_t ua) {
    const uint32_t p0 = (ua & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t p1 = bfe21(ua, 6u) * AIT3V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

static __device__ __forceinline__ void get_u_k6(
        int j, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
        uint32_t & ua0, uint32_t & ua1, uint32_t & ub0, uint32_t & ub1) {
    if (j == 0)      { ua0 = a0;              ua1 = shfr(a0, a1, 12u); ub0 = b0;              ub1 = shfr(b0, b1, 12u); }
    else if (j == 1) { ua0 = shfr(a0,a1,24u); ua1 = shfr(a1, a2,  4u); ub0 = shfr(b0,b1,24u); ub1 = shfr(b1, b2,  4u); }
    else if (j == 2) { ua0 = shfr(a1,a2,16u); ua1 = shfr(a1, a2, 28u); ub0 = shfr(b1,b2,16u); ub1 = shfr(b1, b2, 28u); }
    else             { ua0 = shfr(a2,a3, 8u); ua1 = shfr(a2, a3, 20u); ub0 = shfr(b2,b3, 8u); ub1 = shfr(b2, b3, 20u); }
}
#endif

// 0-SMEM 1-warp float4 H256 FP32 -> natural INT8 + (Xd, Xs)
static __global__ void __launch_bounds__(32) k_prep_q8_1w(
        const float * __restrict__ X, int8_t * __restrict__ Xq,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    const int lane = threadIdx.x, n_h256 = K >> 8, hb = blockIdx.x;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8), job = (int64_t) blockIdx.y * n_h256 + hb;
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3)));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3) + 4));
    const uint32_t sw = c_sign_bits[lane >> 2]; const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x*(((sw>>(sb+0))&1u)?-nrm:nrm), f0.y*(((sw>>(sb+1))&1u)?-nrm:nrm),
        f0.z*(((sw>>(sb+2))&1u)?-nrm:nrm), f0.w*(((sw>>(sb+3))&1u)?-nrm:nrm),
        f1.x*(((sw>>(sb+4))&1u)?-nrm:nrm), f1.y*(((sw>>(sb+5))&1u)?-nrm:nrm),
        f1.z*(((sw>>(sb+6))&1u)?-nrm:nrm), f1.w*(((sw>>(sb+7))&1u)?-nrm:nrm)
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
        for (int k = 0; k < 8; ++k) { const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask); v[k] = hi ? (o - v[k]) : (v[k] + o); }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]),fabsf(v[5])),fmaxf(fabsf(v[6]),fabsf(v[7]))));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float dx = amax * (1.0f / 127.0f), inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t qp[8]; int sum_q = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const int q = max(-127, min(127, __float2int_rn(v[i] * inv))); qp[i] = (int8_t) q; sum_q += q; }
    *reinterpret_cast<int2 *>(Xq + row + (lane << 3)) = *reinterpret_cast<const int2 *>(qp);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = dx; Xs[job] = (float) sum_q * dx; }
}

// 4-warp H256 FP32 -> natural INT8 + (Xd, Xs) (for N >= 2 where 4 H256/CTA boosts wave efficiency)
static __global__ void __launch_bounds__(128) k_prep_q8_4w(
        const float * __restrict__ X, int8_t * __restrict__ Xq,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, n_h256 = K >> 8;
    const int hb = blockIdx.x * 4 + wp;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8), job = (int64_t) blockIdx.y * n_h256 + hb;
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3)));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3) + 4));
    const uint32_t sw = c_sign_bits[lane >> 2]; const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x*(((sw>>(sb+0))&1u)?-nrm:nrm), f0.y*(((sw>>(sb+1))&1u)?-nrm:nrm),
        f0.z*(((sw>>(sb+2))&1u)?-nrm:nrm), f0.w*(((sw>>(sb+3))&1u)?-nrm:nrm),
        f1.x*(((sw>>(sb+4))&1u)?-nrm:nrm), f1.y*(((sw>>(sb+5))&1u)?-nrm:nrm),
        f1.z*(((sw>>(sb+6))&1u)?-nrm:nrm), f1.w*(((sw>>(sb+7))&1u)?-nrm:nrm)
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
        for (int k = 0; k < 8; ++k) { const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask); v[k] = hi ? (o - v[k]) : (v[k] + o); }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]),fabsf(v[5])),fmaxf(fabsf(v[6]),fabsf(v[7]))));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    const float dx = amax * (1.0f / 127.0f), inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t qp[8]; int sum_q = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const int q = max(-127, min(127, __float2int_rn(v[i] * inv))); qp[i] = (int8_t) q; sum_q += q; }
    *reinterpret_cast<int2 *>(Xq + row + (lane << 3)) = *reinterpret_cast<const int2 *>(qp);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = dx; Xs[job] = (float) sum_q * dx; }
}

// N = 1: zero-SMEM direct __ldg() SOA-16 dp4a + Split-K (R=512: 256 thr, R=256: 128 thr)
template <int R>
static __global__ void __launch_bounds__((R == 512) ? 256 : 128) k_ait3v2_t1_soa_sk(
        const uint8_t * __restrict__ W_raw, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW = (R == 512) ? 48 : 24;
    constexpr int GROUPS = R >> 5;
    constexpr int WORDS_BLK = RW * 16, BLK_B = WORDS_BLK * 4;
    constexpr int BLK_SHIFT = (R == 512) ? 9 : 8;
    constexpr int NTHR = GROUPS * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int n_blk = K / R;
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
    const uint8_t * my_slab = W_raw + (size_t) slab * slab_b;
    const int r_loc = (R == 512) ? ((warp << 1) + (lane >> 4)) : ((warp << 2) + (lane >> 3));
    const int t = (R == 512) ? (lane & 15) : (lane & 7);

    float fsum = 0.0f;
    for (int blk = b0; blk < b1; ++blk) {
        const uint32_t * sb = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLK_B);
        const int wb = t * 3;
        const int w3 = (wb + 3 >= RW) ? (wb + 3 - RW) : (wb + 3);
        const uint32_t a0 = __ldg(&sb[wb * 16 + r_loc]), a1 = __ldg(&sb[(wb + 1) * 16 + r_loc]);
        const uint32_t a2 = __ldg(&sb[(wb + 2) * 16 + r_loc]), a3 = __ldg(&sb[w3 * 16 + r_loc]);
        const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(Xq + (blk << BLK_SHIFT) + t * 32));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(Xq + (blk << BLK_SHIFT) + t * 32 + 16));
        int is = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ua0, ua1, d0, d1;
            get_u_k6(j, a0, a1, a2, a3, 0u, 0u, 0u, 0u, ua0, ua1, d0, d1);
            const uint4 & xv = (j < 2) ? x0 : x1;
            is = dp4a_u8s8(dec4_ih4_k6(ua0), (j & 1) ? xv.z : xv.x, is);
            is = dp4a_u8s8(dec4_ih4_k6(ua1), (j & 1) ? xv.w : xv.y, is);
        }
        const int h_idx = (R == 512) ? (blk * 2 + (t >> 3)) : blk;
        const float xd = __ldg(Xd + h_idx);
        const float xs = __ldg(Xs + h_idx) * -AIT3V2_CENTRE;
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 4);
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 2);
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 1);
        if ((t & 7) == 0) fsum += fmaf((float) is, xd, xs);
    }
    if constexpr (R == 512) {
        fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, 8);
    }
    if (ksplit == 1) {
        if (t == 0 && slab * 16 + r_loc < M) {
            const float d = __half2float(__ldg(reinterpret_cast<const half *>(my_slab + pay_b) + r_loc));
            Y[slab * 16 + r_loc] = fsum * d;
        }
        return;
    }
    if (t == 0) aitvl_sk::st_cg_f32(partials + ((size_t) blockIdx.x * ksplit + k_id) * 16u + r_loc, fsum);
    if (aitvl_sk::arrive_is_last(locks + blockIdx.x, (uint32_t) ksplit) && tid < 16) {
        const float * tp = partials + (size_t) blockIdx.x * ksplit * 16u + tid;
        float s = 0.0f;
        for (int kk = 0; kk < ksplit; ++kk) s += aitvl_sk::ld_cg_f32(tp + (size_t) kk * 16u);
        const float d = __half2float(__ldg(reinterpret_cast<const half *>(my_slab + pay_b) + tid));
        if (slab * 16 + tid < M) Y[slab * 16 + tid] = s * d;
    }
    (void) NTHR;
#else
    (void) W_raw; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) K;
#endif
}

// Winning N = 2..16: NWARPS static double-buffered SMEM_Xq + direct __ldg() W_reg m16n8k32 u8xs8 IMMA + Split-K
template <int R, int NTILES, int NWARPS, int LB_BLKS, bool FULL_N = false>
static __global__ void __launch_bounds__(NWARPS * 32, LB_BLKS) k_ait3v2_win(
        const uint8_t * __restrict__ W_raw, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW = (R == 512) ? 48 : 24;
    constexpr int N_H = R >> 8;
    constexpr int WORDS_BLK = RW * 16, BLK_B = WORDS_BLK * 4;
    constexpr int BLK_SHIFT = (R == 512) ? 9 : 8;
    constexpr int N_PAD = NTILES * 8;
    constexpr int SX_WORDS = (N_PAD * R) / 4;
    constexpr int NU4 = (N_PAD * R) / 16;
    constexpr int U4_PER_COL = R / 16; // 32 (R=512) or 16 (R=256)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int slab = blockIdx.x * NWARPS + warp, k_id = blockIdx.z, ksplit = gridDim.z;
    const int n_slabs = M >> 4, n_blk = K / R, n_h256 = K >> 8;
    const bool valid = (slab < n_slabs);
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
    const uint8_t * my_slab_b = valid ? (W_raw + (size_t) slab * slab_b) : W_raw;
    const uint32_t * my_slab = reinterpret_cast<const uint32_t *>(my_slab_b);

    __shared__ __align__(16) uint32_t s_x[2][SX_WORDS];
    auto stage_x = [&](int buf, int blk) {
        if (!FULL_N && blk >= b1) return;
        const uint32_t sm = sm_u32(&s_x[buf][0]);
        for (int i = tid; i < NU4; i += NWARPS * 32) {
            const int n = i / U4_PER_COL, c16 = (i - n * U4_PER_COL) << 4;
            if (FULL_N || n < N) {
                cp_ca16(sm + i * 16u, Xq + (int64_t) n * K + (blk << BLK_SHIFT) + c16);
            } else {
                *reinterpret_cast<uint4 *>(&s_x[buf][i * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage_x(0, b0); cp_commit(); }
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < b1) { stage_x(buf ^ 1, blk + 1); cp_commit(); }
        if (valid) {
            const uint32_t * sb = my_slab + (size_t) blk * WORDS_BLK;
            #pragma unroll
            for (int h = 0; h < N_H; ++h) {
                int c_q[NTILES][4];
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) c_q[nt][0] = c_q[nt][1] = c_q[nt][2] = c_q[nt][3] = 0;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gq = h * 8 + sub * 4 + t;
                    uint4 xlo[NTILES], xhi[NTILES];
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint4 * xp = reinterpret_cast<const uint4 *>(&s_x[buf][((nt * 8 + g) * R + gq * 32) >> 2]);
                        xlo[nt] = xp[0]; xhi[nt] = xp[1];
                    }
                    const int wb = gq * 3;
                    const int w3 = (wb + 3 >= RW) ? (wb + 3 - RW) : (wb + 3);
                    const uint32_t a0 = __ldg(&sb[wb * 16 + g]), a1 = __ldg(&sb[(wb + 1) * 16 + g]);
                    const uint32_t a2 = __ldg(&sb[(wb + 2) * 16 + g]), a3 = __ldg(&sb[w3 * 16 + g]);
                    const uint32_t b0w = __ldg(&sb[wb * 16 + g + 8]), b1w = __ldg(&sb[(wb + 1) * 16 + g + 8]);
                    const uint32_t b2w = __ldg(&sb[(wb + 2) * 16 + g + 8]), b3w = __ldg(&sb[w3 * 16 + g + 8]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t ua0, ua1, ub0, ub1;
                        get_u_k6(j, a0, a1, a2, a3, b0w, b1w, b2w, b3w, ua0, ua1, ub0, ub1);
                        const uint32_t qq[4] = { dec4_ih4_k6(ua0), dec4_ih4_k6(ub0), dec4_ih4_k6(ua1), dec4_ih4_k6(ub1) };
                        #pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                            mma_u8s8(c_q[nt], qq, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                        }
                    }
                }
                const int h_idx = (R == 512) ? (blk * 2 + h) : blk;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                    if (FULL_N || c0 < N) {
                        const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                        const float xs0 = __ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * -AIT3V2_CENTRE;
                        acc[nt][0] += fmaf((float) c_q[nt][0], xd0, xs0);
                        acc[nt][2] += fmaf((float) c_q[nt][2], xd0, xs0);
                    }
                    if (FULL_N || c1 < N) {
                        const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                        const float xs1 = __ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * -AIT3V2_CENTRE;
                        acc[nt][1] += fmaf((float) c_q[nt][1], xd1, xs1);
                        acc[nt][3] += fmaf((float) c_q[nt][3], xd1, xs1);
                    }
                }
            }
        }
        buf ^= 1;
    }

    constexpr size_t SF = (size_t) N_PAD * 16u, CF = (size_t) NWARPS * SF;
    if (ksplit == 1) {
        if (valid) {
            const half * d_ptr = reinterpret_cast<const half *>(my_slab_b + pay_b);
            const float d0 = __half2float(__ldg(d_ptr + g)), d1 = __half2float(__ldg(d_ptr + g + 8));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) { Y[(int64_t) c0 * ldy + slab * 16 + g] = acc[nt][0] * d0; Y[(int64_t) c0 * ldy + slab * 16 + g + 8] = acc[nt][2] * d1; }
                if (c1 < N) { Y[(int64_t) c1 * ldy + slab * 16 + g] = acc[nt][1] * d0; Y[(int64_t) c1 * ldy + slab * 16 + g + 8] = acc[nt][3] * d1; }
            }
        }
        return;
    }
    if (valid) {
        float * kp = partials + ((size_t) blockIdx.x * ksplit + k_id) * CF + (size_t) warp * SF;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            aitvl_sk::st_cg_f32(kp + c0 * 16 + g, acc[nt][0]); aitvl_sk::st_cg_f32(kp + c0 * 16 + g + 8, acc[nt][2]);
            aitvl_sk::st_cg_f32(kp + c1 * 16 + g, acc[nt][1]); aitvl_sk::st_cg_f32(kp + c1 * 16 + g + 8, acc[nt][3]);
        }
    }
    if (aitvl_sk::arrive_is_last(locks + blockIdx.x, (uint32_t) ksplit) && valid) {
        const half * d_ptr = reinterpret_cast<const half *>(my_slab_b + pay_b);
        const float d0 = __half2float(__ldg(d_ptr + g)), d1 = __half2float(__ldg(d_ptr + g + 8));
        const float * tp = partials + (size_t) blockIdx.x * ksplit * CF + (size_t) warp * SF;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int kk = 0; kk < ksplit; ++kk) {
                const float * p = tp + (size_t) kk * CF;
                s0 += aitvl_sk::ld_cg_f32(p + c0 * 16 + g); s1 += aitvl_sk::ld_cg_f32(p + c0 * 16 + g + 8);
                s2 += aitvl_sk::ld_cg_f32(p + c1 * 16 + g); s3 += aitvl_sk::ld_cg_f32(p + c1 * 16 + g + 8);
            }
            if (c0 < N) { Y[(int64_t) c0 * ldy + slab * 16 + g] = s0 * d0; Y[(int64_t) c0 * ldy + slab * 16 + g + 8] = s1 * d1; }
            if (c1 < N) { Y[(int64_t) c1 * ldy + slab * 16 + g] = s2 * d0; Y[(int64_t) c1 * ldy + slab * 16 + g + 8] = s3 * d1; }
        }
    }
#else
    (void) W_raw; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// Fused CUDA-graph-safe MoE MUL_MAT_ID kernel (direct SOA-16 __ldg() dp4a, 0 D2H syncs)
template <int R>
static __global__ void __launch_bounds__((R == 512) ? 256 : 128) k_ait3v2_mmid(
        const uint8_t * __restrict__ W_raw, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW = (R == 512) ? 48 : 24;
    constexpr int WORDS_BLK = RW * 16, BLK_B = WORDS_BLK * 4;
    constexpr int BLK_SHIFT = (R == 512) ? 9 : 8;
    const int64_t slab = blockIdx.x, slot = blockIdx.y, tok = tok0 + blockIdx.z;
    const int32_t eid = *reinterpret_cast<const int32_t *>(ids_raw + slot * ids_nb0 + tok * ids_nb1);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_loc = (R == 512) ? ((warp << 1) + (lane >> 4)) : ((warp << 2) + (lane >> 3));
    const int t = (R == 512) ? (lane & 15) : (lane & 7);
    if (eid < 0 || eid >= n_expert) {
        if (t == 0 && slab * 16 + r_loc < M) Y[tok * y_nb2_f + slot * y_nb1_f + slab * 16 + r_loc] = 0.0f;
        return;
    }
    const int n_blk = K / R, n_h256 = K >> 8;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
    const uint8_t * my_slab = W_raw + (size_t) eid * exp_bytes + (size_t) slab * slab_b;
    const int64_t x_idx = tok * ne11 + (slot % ne11);
    const int8_t * Xq_r = Xq + x_idx * K;
    const float  * Xd_r = Xd + x_idx * n_h256;
    const float  * Xs_r = Xs + x_idx * n_h256;

    float fsum = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * sb = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLK_B);
        const int wb = t * 3;
        const int w3 = (wb + 3 >= RW) ? (wb + 3 - RW) : (wb + 3);
        const uint32_t a0 = __ldg(&sb[wb * 16 + r_loc]), a1 = __ldg(&sb[(wb + 1) * 16 + r_loc]);
        const uint32_t a2 = __ldg(&sb[(wb + 2) * 16 + r_loc]), a3 = __ldg(&sb[w3 * 16 + r_loc]);
        const uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(Xq_r + (blk << BLK_SHIFT) + t * 32));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4 *>(Xq_r + (blk << BLK_SHIFT) + t * 32 + 16));
        int is = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ua0, ua1, d0, d1;
            get_u_k6(j, a0, a1, a2, a3, 0u, 0u, 0u, 0u, ua0, ua1, d0, d1);
            const uint4 & xv = (j < 2) ? x0 : x1;
            is = dp4a_u8s8(dec4_ih4_k6(ua0), (j & 1) ? xv.z : xv.x, is);
            is = dp4a_u8s8(dec4_ih4_k6(ua1), (j & 1) ? xv.w : xv.y, is);
        }
        const int h_idx = (R == 512) ? (blk * 2 + (t >> 3)) : blk;
        const float xd = __ldg(Xd_r + h_idx);
        const float xs = __ldg(Xs_r + h_idx) * -AIT3V2_CENTRE;
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 4);
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 2);
        is += __shfl_xor_sync(0xFFFFFFFFu, is, 1);
        if ((t & 7) == 0) fsum += fmaf((float) is, xd, xs);
    }
    if constexpr (R == 512) {
        fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, 8);
    }
    if (t == 0 && slab * 16 + r_loc < M) {
        const float d = __half2float(__ldg(reinterpret_cast<const half *>(my_slab + pay_b) + r_loc));
        Y[tok * y_nb2_f + slot * y_nb1_f + slab * 16 + r_loc] = fsum * d;
    }
#else
    (void) W_raw; (void) Xq; (void) Xd; (void) Xs; (void) ids_raw; (void) Y;
    (void) M; (void) K; (void) n_expert; (void) exp_bytes; (void) ne11; (void) tok0;
    (void) ids_nb0; (void) ids_nb1; (void) y_nb1_f; (void) y_nb2_f;
#endif
}

} // namespace ait3v2_kern

void ggml_cuda_ait3v2_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const bool r512 = (K % 512 == 0);
    const int n_slabs = (int) (M >> 4);
    const int n_blk = (int) (r512 ? (K >> 9) : (K >> 8));
    const int64_t n_h256 = K >> 8;
    const size_t n_pad = (size_t) ((N + 15) & ~int64_t(15));
    const size_t base_xq_b = aitvl_pc::align256(n_pad * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256(n_pad * (size_t) n_h256 * sizeof(float));
    const size_t base_b = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
    uint8_t * prep_base = pv.from_cache ? pv.base : scr_base;
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t * Xq = reinterpret_cast<int8_t *>(prep_base);
    float  * Xd = reinterpret_cast<float  *>(prep_base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(prep_base + xq_b + xd_b);
    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < N; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, N - y0);
            if (N == 1) {
                ait3v2_kern::k_prep_q8_1w<<<dim3((unsigned) n_h256, (unsigned) ny), 32, 0, stream>>>(
                    X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            } else {
                ait3v2_kern::k_prep_q8_4w<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                    X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            }
        }
    }

    if (N == 1) {
        const int target_k = (n_slabs >= 384 && n_blk >= 32) ? 1 : (n_slabs >= 128 ? 3 : 2);
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (r512) ait3v2_kern::k_ait3v2_t1_soa_sk<512><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        else      ait3v2_kern::k_ait3v2_t1_soa_sk<256><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        return;
    }

    if (N <= 16) {
        const int n_pad_k = (N <= 8) ? 8 : 16;
        if (N <= 8) {
            const int n_cta_m = (n_slabs + 3) / 4;
            const int target_k = (n_slabs >= 256 && n_blk >= 24) ? 3 : ((n_slabs >= 128 && n_blk >= 16) ? 3 : 1);
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int ks = aitvl_sk::prepare_launch_exact(n_cta_m, 64, n_pad_k, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (r512) {
                if (N == 8) ait3v2_kern::k_ait3v2_win<512, 1, 4, 4, true ><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else        ait3v2_kern::k_ait3v2_win<512, 1, 4, 4, false><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait3v2_kern::k_ait3v2_win<256, 1, 4, 4, false><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            const int n_cta_m = (n_slabs + 7) / 8;
            const int target_k = (n_slabs >= 384 && n_blk >= 24) ? 3 : ((n_slabs >= 128 && n_blk >= 16) ? 4 : 1);
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int ks = aitvl_sk::prepare_launch_exact(n_cta_m, 128, n_pad_k, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (r512) {
                if (N == 16) ait3v2_kern::k_ait3v2_win<512, 2, 8, 2, true ><<<dim3(n_cta_m, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else         ait3v2_kern::k_ait3v2_win<512, 2, 8, 2, false><<<dim3(n_cta_m, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait3v2_kern::k_ait3v2_win<256, 2, 8, 2, false><<<dim3(n_cta_m, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        }
        return;
    }

    const int n_cta_m8 = (n_slabs + 7) / 8;
    const int n_cta_m4 = (n_slabs + 3) / 4;
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xq + n0 * K;
        const float  * Xd_c = Xd + n0 * n_h256;
        const float  * Xs_c = Xs + n0 * n_h256;
        float        * Y_c  = Y  + n0 * ldy;
        if (nc <= 8) {
            if (r512) ait3v2_kern::k_ait3v2_win<512, 1, 4, 4><<<dim3(n_cta_m4, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait3v2_kern::k_ait3v2_win<256, 1, 4, 4><<<dim3(n_cta_m4, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            if (r512) ait3v2_kern::k_ait3v2_win<512, 2, 8, 2><<<dim3(n_cta_m8, 1, 1), 256, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait3v2_kern::k_ait3v2_win<256, 2, 8, 2><<<dim3(n_cta_m8, 1, 1), 256, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait3v2_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait3v2_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait3v2_mul_mat_id_f32_ex(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && n_tok > 0 && n_used > 0 && ne11 > 0);
    const bool r512 = (K % 512 == 0);
    const int64_t n_h256 = K >> 8;
    const int64_t n_x    = ne11 * n_tok;
    const size_t base_xq_b = aitvl_pc::align256((size_t) n_x * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) n_x * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_xq_b + 2u * base_xd_b);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, n_x, K, X, stream);
    uint8_t * base = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t  * Xq   = reinterpret_cast<int8_t *>(base);
    float   * Xd   = reinterpret_cast<float  *>(base + xq_b);
    float   * Xs   = reinterpret_cast<float  *>(base + xq_b + xd_b);
    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            ait3v2_kern::k_prep_q8_4w<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
        }
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait3v2_kern::k_ait3v2_mmid<512><<<g, 256, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait3v2_kern::k_ait3v2_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait3v2_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait3v2_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
