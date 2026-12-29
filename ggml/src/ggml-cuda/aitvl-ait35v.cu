// =================================================================================================
// GGML_TYPE_AIT35V (type 137, 3.502 bpw): Exact V=2,k=7 IH4_4b Trellis (R=512 & R=256!)
//   - Per 16-row slab: [n_blk * ((R/256)*1792) B][D_row: 16*f32]
//   - R = 512: 56 u32/row (3,584 B/blk); R = 256: 28 u32/row (1,792 B/blk).
//   - L = 18 bits, q in [0..60], centre = 30.0f.
//   - N = 1: dp4a.u32.s32; N = 4, 6, 8, 16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (0 spills!).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"

#include <algorithm>
#include <cstdint>

namespace ait35v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

template <int PH> constexpr __host__ __device__ uint32_t c_ka() { return PH==0?AIT35V_KA_0:(PH==1?AIT35V_KA_1:(PH==2?AIT35V_KA_2:AIT35V_KA_3)); }
template <int PH> constexpr __host__ __device__ uint32_t c_kb() { return PH==0?AIT35V_KB_0:(PH==1?AIT35V_KB_1:(PH==2?AIT35V_KB_2:AIT35V_KB_3)); }

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
static __device__ __forceinline__ uint32_t sum_nibbles(uint32_t ab) { return ab - 15u * ((ab >> 4) & 0x0F0F0F0Fu); }
static __device__ __forceinline__ void cp_cg16(uint32_t sm, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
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
template <int PH0>
static __device__ __forceinline__ uint32_t dq_fast(uint32_t f) {
    constexpr int PH1 = (PH0 + 3) & 3;
    const uint32_t s0 = f & AIT35V_MASK, s1 = (f >> 7) & AIT35V_MASK;
    const uint32_t m0 = sum_nibbles(prmt_u32(s0 * c_ka<PH0>(), s0 * c_kb<PH0>(), 0x7362u)) * 0x0101u;
    const uint32_t m1 = sum_nibbles(prmt_u32(s1 * c_ka<PH1>(), s1 * c_kb<PH1>(), 0x7362u)) * 0x0101u;
    return prmt_u32(m0, m1, 0x7531u);
}
#endif

static __global__ void __launch_bounds__(128) k_prep_q8(
        const float * __restrict__ X, int8_t * __restrict__ Xq,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n_h256 = K >> 8;
    const int hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8);
    const int64_t job = (int64_t) blockIdx.y * n_h256 + hb;
    float * s = sx[warp];
    const int s_st = (lane << 2) + ((lane >> 3) << 2), s_ld = (lane << 3) + ((lane >> 2) << 2);
    const float4 * xp = reinterpret_cast<const float4 *>(X + row);
    *reinterpret_cast<float4 *>(s + s_st) = __ldg(xp + lane);
    *reinterpret_cast<float4 *>(s + 144 + s_st) = __ldg(xp + 32 + lane);
    __syncwarp();
    const float4 f0 = *reinterpret_cast<const float4 *>(s + s_ld), f1 = *reinterpret_cast<const float4 *>(s + s_ld + 4);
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
    int sum_q = 0; uint32_t qv[2] = { 0u, 0u };
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv))); sum_q += qi;
        qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
    }
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = dx; Xs[job] = (float) sum_q * dx; }
}

template <int RING_K>
static __device__ __forceinline__ void stage_blk_35v(uint32_t sm_base, const uint8_t * src, int tid) {
#if __CUDA_ARCH__ >= 800
    if constexpr (RING_K == 512) {
        cp_cg16(sm_base + tid * 16u, src + tid * 16);
        if (tid < 96) cp_cg16(sm_base + (tid + 128) * 16u, src + (tid + 128) * 16);
    } else {
        if (tid < 112) cp_cg16(sm_base + tid * 16u, src + tid * 16);
    }
#endif
}

template <int RING_K>
static __global__ void __launch_bounds__(128, 4) k_ait35v_t1(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int n_blk = K / RING_K, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_row = lane >> 1, half = lane & 1;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;
    const float * d_row = reinterpret_cast<const float *>(my_slab + pay_b);

    __shared__ __align__(16) uint32_t s_blk[2][16][ROW_WORDS];
    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const int w_base = w_loc * 14 + half * 7;
    const int w_wrap = (w_base + 7 == ROW_WORDS) ? 0 : (w_base + 7);
    const int col_base = w_loc * 128 + half * 64;
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const bool charge_c = active && ((RING_K == 512 ? (w_loc & 1) : w_loc) == 0) && (half == 0);
    constexpr float neg_c = -AIT35V_CENTRE;

    if (n_blk > 0) { stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[0][0][0]), my_slab, tid); cp_commit(); }
    float acc = 0.0f; int buf = 0;
    for (int blk = 0; blk < n_blk; ++blk) {
        uint4 x0, x1, x2, x3;
        float xd = 0.0f, cc = 0.0f;
        if (active) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + blk * RING_K + col_base);
            x0 = __ldg(xp); x1 = __ldg(xp + 1); x2 = __ldg(xp + 2); x3 = __ldg(xp + 3);
            const int h_idx = blk * H_PER_BLK + h256_w;
            xd = __ldg(Xd + h_idx);
            cc = charge_c ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;
        }
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[buf ^ 1][0][0]), my_slab + (size_t) (blk + 1) * BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * rw = s_blk[buf][r_row];
            const uint32_t u0=rw[w_base], u1=rw[w_base+1], u2=rw[w_base+2], u3=rw[w_base+3];
            const uint32_t u4=rw[w_base+4], u5=rw[w_base+5], u6=rw[w_base+6], u7=rw[w_wrap];
            int dp = 0;
            dp=dp4a_u8s8(dq_fast<3>(u0), x0.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u0,u1,14u)), x0.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u0,u1,28u)), x0.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u1,u2,10u)), x0.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u1,u2,24u)), x1.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u2,u3, 6u)), x1.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u2,u3,20u)), x1.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u3,u4, 2u)), x1.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u3,u4,16u)), x2.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u3,u4,30u)), x2.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u4,u5,12u)), x2.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u4,u5,26u)), x2.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u5,u6, 8u)), x3.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u5,u6,22u)), x3.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u6,u7, 4u)), x3.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u6,u7,18u)), x3.w, dp);
            acc += fmaf((float) dp, xd, cc);
        }
        buf ^= 1;
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(&s_blk[0][0][0]);
    if (half == 0) s_red[warp * 16 + r_row] = acc;
    __syncthreads();
    if (warp == 0 && half == 0) {
        Y[slab * 16 + r_row] = (s_red[r_row] + s_red[16 + r_row] + s_red[32 + r_row] + s_red[48 + r_row]) * __ldg(d_row + r_row);
    }
#endif
}

template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, 4) k_ait35v_imma(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;
    const float * d_row = reinterpret_cast<const float *>(my_slab + pay_b);

    __shared__ __align__(16) uint32_t s_blk[2][16][ROW_WORDS];
    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const int w_base = w_loc * 14 + ((t * 7) >> 1);
    const int w4_idx = (w_base + 4 >= ROW_WORDS) ? (w_base + 4 - ROW_WORDS) : (w_base + 4);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT35V_CENTRE;

    if (n_blk > 0) { stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[0][0][0]), my_slab, tid); cp_commit(); }
    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    int buf = 0;
    for (int blk = 0; blk < n_blk; ++blk) {
        uint4 xb_lo[NTILES], xb_hi[NTILES];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            if (active && tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + w_loc * 128 + t * 32);
                xb_lo[nt] = __ldg(xp); xb_hi[nt] = __ldg(xp + 1);
            } else { xb_lo[nt] = make_uint4(0,0,0,0); xb_hi[nt] = make_uint4(0,0,0,0); }
        }
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[buf ^ 1][0][0]), my_slab + (size_t) (blk + 1) * BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * r0 = s_blk[buf][g], * r1 = s_blk[buf][g + 8];
            const uint32_t a0=r0[w_base], b0=r0[w_base+1], c0=r0[w_base+2], d0=r0[w_base+3], e0=r0[w4_idx];
            const uint32_t u0_0=__funnelshift_r(a0,b0,sh0), u1_0=__funnelshift_r(b0,c0,sh0), u2_0=__funnelshift_r(c0,d0,sh0), u3_0=__funnelshift_r(d0,e0,sh0);
            const uint32_t a1=r1[w_base], b1=r1[w_base+1], c1=r1[w_base+2], d1=r1[w_base+3], e1=r1[w4_idx];
            const uint32_t u0_1=__funnelshift_r(a1,b1,sh0), u1_1=__funnelshift_r(b1,c1,sh0), u2_1=__funnelshift_r(c1,d1,sh0), u3_1=__funnelshift_r(d1,e1,sh0);
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            uint32_t fa[4];
            fa[0]=dq_fast<3>(u0_0); fa[2]=dq_fast<1>(__funnelshift_r(u0_0,u1_0,14u));
            fa[1]=dq_fast<3>(u0_1); fa[3]=dq_fast<1>(__funnelshift_r(u0_1,u1_1,14u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_lo[nt].x, xb_lo[nt].y);
            fa[0]=dq_fast<3>(__funnelshift_r(u0_0,u1_0,28u)); fa[2]=dq_fast<1>(__funnelshift_r(u1_0,u2_0,10u));
            fa[1]=dq_fast<3>(__funnelshift_r(u0_1,u1_1,28u)); fa[3]=dq_fast<1>(__funnelshift_r(u1_1,u2_1,10u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_lo[nt].z, xb_lo[nt].w);
            fa[0]=dq_fast<3>(__funnelshift_r(u1_0,u2_0,24u)); fa[2]=dq_fast<1>(__funnelshift_r(u2_0,u3_0,6u));
            fa[1]=dq_fast<3>(__funnelshift_r(u1_1,u2_1,24u)); fa[3]=dq_fast<1>(__funnelshift_r(u2_1,u3_1,6u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_hi[nt].x, xb_hi[nt].y);
            fa[0]=dq_fast<3>(__funnelshift_r(u2_0,u3_0,20u)); fa[2]=dq_fast<1>(u3_0 >> 2u);
            fa[1]=dq_fast<3>(__funnelshift_r(u2_1,u3_1,20u)); fa[3]=dq_fast<1>(u3_1 >> 2u);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_hi[nt].z, xb_hi[nt].w);

            const int h_idx = blk * H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
                if (col0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][0] += fmaf((float) ci[nt][0], xd0, xs0);
                    acc[nt][2] += fmaf((float) ci[nt][2], xd0, xs0);
                }
                if (col1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][1] += fmaf((float) ci[nt][1], xd1, xs1);
                    acc[nt][3] += fmaf((float) ci[nt][3], xd1, xs1);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = reinterpret_cast<float *>(&s_blk[0][0][0]);
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
        s_out[(warp * (NTILES * 8) + col0) * 16 + g]     = acc[nt][0];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g]     = acc[nt][1];
        s_out[(warp * (NTILES * 8) + col0) * 16 + g + 8] = acc[nt][2];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g + 8] = acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < N * 16; idx += 128) {
        const int n_loc = idx >> 4, row = idx & 15;
        const float sum = s_out[(0 * (NTILES * 8) + n_loc) * 16 + row]
                        + s_out[(1 * (NTILES * 8) + n_loc) * 16 + row]
                        + s_out[(2 * (NTILES * 8) + n_loc) * 16 + row]
                        + s_out[(3 * (NTILES * 8) + n_loc) * 16 + row];
        Y[(int64_t) n_loc * ldy + slab * 16 + row] = sum * __ldg(d_row + row);
    }
#endif
}

} // namespace ait35v_kern

void ggml_cuda_ait35v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const bool r512 = (K % 512 == 0);
    const int64_t n_h256 = K >> 8;
    const int n_slabs = (int) (M >> 4);
    const size_t xq_b = ((size_t) N * (size_t) K + 255u) & ~255u;
    const size_t xd_b = ((size_t) N * (size_t) n_h256 * sizeof(float) + 255u) & ~255u;
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= xq_b + 2u * xd_b);

    uint8_t * base = static_cast<uint8_t *>(scratch);
    int8_t * Xq = reinterpret_cast<int8_t *>(base);
    float  * Xd = reinterpret_cast<float  *>(base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(base + xq_b + xd_b);

    ait35v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) N), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);

    if (N == 1) {
        if (r512) ait35v_kern::k_ait35v_t1<512><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K);
        else      ait35v_kern::k_ait35v_t1<256><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K);
        return;
    }

    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xq + n0 * K;
        const float  * Xd_c = Xd + n0 * n_h256;
        const float  * Xs_c = Xs + n0 * n_h256;
        float        * Y_c  = Y  + n0 * ldy;
        if (nc <= 8) {
            if (r512) ait35v_kern::k_ait35v_imma<512, 1><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
            else      ait35v_kern::k_ait35v_imma<256, 1><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            if (r512) ait35v_kern::k_ait35v_imma<512, 2><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
            else      ait35v_kern::k_ait35v_imma<256, 2><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

namespace ait35v_kern {

// Fused, CUDA-graph-safe MoE MUL_MAT_ID kernel for R=512 (K=4096) and R=256 (K=768).
template <int RING_K>
static __global__ void __launch_bounds__(128, 4) k_ait35v_mmid(
        const uint8_t * __restrict__ W_base, const int8_t * __restrict__ Xq_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int64_t s   = (int64_t) blockIdx.y;
    const int64_t tok = tok0 + (int64_t) blockIdx.z;
    float * Y_out = Y_base + tok * y_nb2_f + s * y_nb1_f;
    const int32_t ex = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= n_expert) {
        if (threadIdx.x < 16) Y_out[slab * 16 + threadIdx.x] = 0.0f;
        return;
    }
    const int n_h256 = K >> 8;
    const int64_t x_row = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const uint8_t * W  = W_base  + (size_t) ex * exp_bytes;
    const int8_t  * Xq = Xq_base + x_row * K;
    const float   * Xd = Xd_base + x_row * n_h256;
    const float   * Xs = Xs_base + x_row * n_h256;

    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    const int n_blk = K / RING_K, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_row = lane >> 1, half = lane & 1;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;
    const float * d_row = reinterpret_cast<const float *>(my_slab + pay_b);

    __shared__ __align__(16) uint32_t s_blk[2][16][ROW_WORDS];
    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const int w_base = w_loc * 14 + half * 7;
    const int w_wrap = (w_base + 7 == ROW_WORDS) ? 0 : (w_base + 7);
    const int col_base = w_loc * 128 + half * 64;
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const bool charge_c = active && ((RING_K == 512 ? (w_loc & 1) : w_loc) == 0) && (half == 0);
    constexpr float neg_c = -AIT35V_CENTRE;

    if (n_blk > 0) { stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[0][0][0]), my_slab, tid); cp_commit(); }
    float acc = 0.0f; int buf = 0;
    for (int blk = 0; blk < n_blk; ++blk) {
        uint4 x0, x1, x2, x3;
        float xd = 0.0f, cc = 0.0f;
        if (active) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + blk * RING_K + col_base);
            x0 = __ldg(xp); x1 = __ldg(xp + 1); x2 = __ldg(xp + 2); x3 = __ldg(xp + 3);
            const int h_idx = blk * H_PER_BLK + h256_w;
            xd = __ldg(Xd + h_idx);
            cc = charge_c ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;
        }
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_35v<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[buf ^ 1][0][0]), my_slab + (size_t) (blk + 1) * BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * rw = s_blk[buf][r_row];
            const uint32_t u0=rw[w_base], u1=rw[w_base+1], u2=rw[w_base+2], u3=rw[w_base+3];
            const uint32_t u4=rw[w_base+4], u5=rw[w_base+5], u6=rw[w_base+6], u7=rw[w_wrap];
            int dp = 0;
            dp=dp4a_u8s8(dq_fast<3>(u0), x0.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u0,u1,14u)), x0.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u0,u1,28u)), x0.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u1,u2,10u)), x0.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u1,u2,24u)), x1.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u2,u3, 6u)), x1.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u2,u3,20u)), x1.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u3,u4, 2u)), x1.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u3,u4,16u)), x2.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u3,u4,30u)), x2.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u4,u5,12u)), x2.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u4,u5,26u)), x2.w, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u5,u6, 8u)), x3.x, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u5,u6,22u)), x3.y, dp);
            dp=dp4a_u8s8(dq_fast<3>(__funnelshift_r(u6,u7, 4u)), x3.z, dp);
            dp=dp4a_u8s8(dq_fast<1>(__funnelshift_r(u6,u7,18u)), x3.w, dp);
            acc += fmaf((float) dp, xd, cc);
        }
        buf ^= 1;
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(&s_blk[0][0][0]);
    if (half == 0) s_red[warp * 16 + r_row] = acc;
    __syncthreads();
    if (warp == 0 && half == 0) {
        Y_out[slab * 16 + r_row] = (s_red[r_row] + s_red[16 + r_row] + s_red[32 + r_row] + s_red[48 + r_row]) * __ldg(d_row + r_row);
    }
#endif
}

} // namespace ait35v_kern

void ggml_cuda_ait35v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && n_tok > 0 && n_used > 0 && ne11 > 0);
    const bool r512 = (K % 512 == 0);
    const int64_t n_h256 = K >> 8;
    const int64_t n_x    = ne11 * n_tok;
    const size_t xq_b = ((size_t) n_x * (size_t) K + 255u) & ~255u;
    const size_t xd_b = ((size_t) n_x * (size_t) n_h256 * sizeof(float) + 255u) & ~255u;
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= xq_b + 2u * xd_b);

    uint8_t * base = static_cast<uint8_t *>(scratch);
    int8_t  * Xq   = reinterpret_cast<int8_t *>(base);
    float   * Xd   = reinterpret_cast<float  *>(base + xq_b);
    float   * Xs   = reinterpret_cast<float  *>(base + xq_b + xd_b);

    for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
        const int ny = (int) std::min<int64_t>(65535, n_x - y0);
        ait35v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
            X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait35v_kern::k_ait35v_mmid<512><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait35v_kern::k_ait35v_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}
