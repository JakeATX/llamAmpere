// =================================================================================================
// GGML_TYPE_AIT3V (type 136, 3.001 bpw): 2+1 Vernier IH4 + 1b Planar Fine (R=512 & R=256!)
//   - Per 16-row slab: [n_blk * ((R/256)*1536) B: coarse then fine][D_row: 16*f16]
//   - R = 512: 32 cw + 16 fw u32/row (3,072 B/blk); R = 256: 16 cw + 8 fw u32/row (1,536 B/blk).
//   - N = 1: dp4a.u32.s32; N = 4, 6, 8, 16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (0 spills!).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace ait3v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
static __device__ __forceinline__ void cp_cg16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
static __device__ __forceinline__ int dp4a_u8s8(uint32_t a, uint32_t b, int acc) {
    int o; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(o) : "r"(a), "r"(b), "r"(acc)); return o;
}
static __device__ __forceinline__ void mma_m16n8k32_u8s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t decode_q_step(int m, uint32_t wp, uint32_t w0, uint32_t w1, uint32_t fw) {
    const int ph = m & 3;
    const uint32_t k0 = ph == 0 ? AIT3V_K0_0 : ph == 1 ? AIT3V_K0_1 : ph == 2 ? AIT3V_K0_2 : AIT3V_K0_3;
    const uint32_t k1 = ph == 0 ? AIT3V_K1_0 : ph == 1 ? AIT3V_K1_1 : ph == 2 ? AIT3V_K1_2 : AIT3V_K1_3;
    const uint32_t st = ptx_prmt(m < 4 ? wp : w0, m < 4 ? w0 : w1, 0x1234u + 0x1111u * (uint32_t) ph);
    const uint32_t a = st * k0, b = st * k1;
    const uint32_t c = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    const uint32_t fb = (fw >> m) & 0x01010101u;
    return c + fb * (uint32_t) AIT3V_DELTA;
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
    const float d_x = amax * (1.0f / 127.0f), inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0; uint32_t qv[2] = { 0u, 0u };
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s))); sum_q += qi;
        qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
    }
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = d_x; Xs[job] = (float) sum_q * d_x; }
}

// Unified R=512 / R=256 SMEM geometry (bank-conflict-free swizzle for coarse words + padded fine words).
template <int RING_K> struct Geom3v;
template <> struct Geom3v<512> {
    static constexpr int CW_WORDS = 32, FW_WORDS = 16, CW_BYTES = 2048, FW_BYTES = 1024, BLK_B = 3072;
    static constexpr int FW_STRIDE = 20, SMEM_B = 2048 + 16 * 20 * 4; // 3328 B
    static constexpr int CW_CHUNKS = 128, FW_CHUNKS = 64, WARPS_BLK = 4, BG = 1, H_PER_BLK = 2;
    static __device__ __forceinline__ int cw_word(int row, int w) {
        const int swz = ((row & 3) << 1) | ((row >> 2) & 1);
        return row * 32 + ((((w >> 2) ^ swz) & 7) << 2) + (w & 3);
    }
    static __device__ __forceinline__ int fw_word(int row, int w) { return 512 + row * 20 + w; }
};
template <> struct Geom3v<256> {
    static constexpr int CW_WORDS = 16, FW_WORDS = 8, CW_BYTES = 1024, FW_BYTES = 512, BLK_B = 1536;
    static constexpr int FW_STRIDE = 12, SMEM_B = 1024 + 16 * 12 * 4; // 1792 B
    static constexpr int CW_CHUNKS = 64, FW_CHUNKS = 32, WARPS_BLK = 2, BG = 2, H_PER_BLK = 1;
    static __device__ __forceinline__ int cw_word(int row, int w) {
        const int swz = row & 3;
        return row * 16 + ((((w >> 2) ^ swz) & 3) << 2) + (w & 3);
    }
    static __device__ __forceinline__ int fw_word(int row, int w) { return 256 + row * 12 + w; }
};

template <int RING_K>
static __device__ __forceinline__ void stage_blk_3v(uint32_t sm, const uint8_t * src, int tid) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    const uint64_t pol = aitvl_sk::l2_evict_first_pol();
    if constexpr (RING_K == 512) {
        aitvl_sk::cp_cg16_ef(sm + (uint32_t) (G::cw_word(tid >> 3, (tid & 7) << 2) * 4), src + tid * 16, pol);
        if (tid < 64) aitvl_sk::cp_cg16_ef(sm + (uint32_t) (G::fw_word(tid >> 2, (tid & 3) << 2) * 4), src + 2048 + tid * 16, pol);
    } else {
        if (tid < 64) aitvl_sk::cp_cg16_ef(sm + (uint32_t) (G::cw_word(tid >> 2, (tid & 3) << 2) * 4), src + tid * 16, pol);
        if (tid >= 64 && tid < 96) {
            const int fi = tid - 64;
            aitvl_sk::cp_cg16_ef(sm + (uint32_t) (G::fw_word(fi >> 1, (fi & 1) << 2) * 4), src + 1024 + fi * 16, pol);
        }
    }
#endif
}

template <int RING_K>
static __global__ void __launch_bounds__(128, 4) k_ait3v_t1(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, half = lane >> 4;
    const int n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);
    const uint32_t * xq_tok = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    const int w_loc = (RING_K == 512) ? warp : (warp & 1);
    const int bg    = (RING_K == 512) ? 0    : (warp >> 1);
    const int u     = (RING_K == 512) ? (half * 4 + w_loc) : (half * 2 + w_loc);
    const int o_cwp = G::cw_word(row, (4 * u - 1) & (G::CW_WORDS - 1));
    const int o_cw  = G::cw_word(row, 4 * u);
    const int o_fw  = G::fw_word(row, 2 * u);
    constexpr float neg_c = -AIT3V_CENTRE;

    float acc = 0.0f;
    // Process one block per CTA barrier wave (for R=256, warp pairs still read shared blk sequentially -> simple & 100% coalesced!)
    int buf = 0;
    if (n_blk > 0) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr, tid); cp_commit(); }
    for (int blk = 0; blk < n_blk; ++blk) {
        const bool active = (RING_K == 512) || (bg == 0);
        const int h_loc = (RING_K == 512) ? half : 0;
        const int h_idx = blk * G::H_PER_BLK + h_loc;
        const uint32_t * xq_u = xq_tok + (blk * RING_K + u * 64) / 4;
        uint4 xa[2], xb[2];
        if (active) {
            xa[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 0));
            xb[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 4));
            xa[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 8));
            xb[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 12));
        }
        const float xd = active ? __ldg(Xd + h_idx) : 0.0f;
        const float c_corr = (active && w_loc == 0 && (RING_K == 512 || half == 0)) ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t w_prev = img[o_cwp];
            const uint4 cw = *reinterpret_cast<const uint4 *>(img + o_cw);
            const uint2 fw = *reinterpret_cast<const uint2 *>(img + o_fw);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[0].x:(ph==1)?xa[0].y:(ph==2)?xa[0].z:xa[0].w;
                const uint32_t xvb = (ph==0)?xb[0].x:(ph==1)?xb[0].y:(ph==2)?xb[0].z:xb[0].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     w_prev, cw.x, cw.y, fw.x), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, w_prev, cw.x, cw.y, fw.x), xvb, dp1);
            }
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[1].x:(ph==1)?xa[1].y:(ph==2)?xa[1].z:xa[1].w;
                const uint32_t xvb = (ph==0)?xb[1].x:(ph==1)?xb[1].y:(ph==2)?xb[1].z:xb[1].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     cw.y, cw.z, cw.w, fw.y), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, cw.y, cw.z, cw.w, fw.y), xvb, dp1);
            }
            acc += fmaf((float) (dp0 + dp1), xd, c_corr);
        }
        buf ^= 1;
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (half == 0) s_red[warp * 16 + row] = acc;
    __syncthreads();
    if (warp == 0 && half == 0) {
        Y[slab * 16 + row] = __half2float(__ldg(d_row + row))
                           * (s_red[row] + s_red[16 + row] + s_red[32 + row] + s_red[48 + row]);
    }
#endif
}

template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, 4) k_ait3v_imma(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const int bg     = (RING_K == 512) ? 0    : (warp >> 1);
    const bool active = (RING_K == 512) || (bg == 0);
    const int gq     = w_loc * 4 + t;
    const int o_cwp  = G::cw_word(g, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw   = G::cw_word(g, gq * 2);
    const int o_fw   = G::fw_word(g, gq);
    const int o_cwp1 = G::cw_word(g + 8, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw1  = G::cw_word(g + 8, gq * 2);
    const int o_fw1  = G::fw_word(g + 8, gq);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT3V_CENTRE;

    // P0.3: ensure reduction buffer holds 4 * NTILES * 8 * 16 floats even for R=256, NTILES=2.
    constexpr int RED_B = 4 * NTILES * 8 * 16 * (int) sizeof(float);
    constexpr int STAGE_B = 2 * G::SMEM_B;
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (n_blk > 0) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr, tid); cp_commit(); }

    for (int blk = 0; blk < n_blk; ++blk) {
        uint4 xlo[NTILES], xhi[NTILES];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            if (active && tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + w_loc * 128 + t * 32);
                xlo[nt] = __ldg(xp); xhi[nt] = __ldg(xp + 1);
            } else {
                xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
                xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t wp0 = img[o_cwp],  wp1 = img[o_cwp1];
            const uint2 cw0    = *reinterpret_cast<const uint2 *>(img + o_cw);
            const uint2 cw1    = *reinterpret_cast<const uint2 *>(img + o_cw1);
            const uint32_t fw0 = img[o_fw],   fw1 = img[o_fw1];
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            uint32_t fa[4];
            fa[0] = decode_q_step(0, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(1, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(0, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(1, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xlo[nt].x, xlo[nt].y);
            fa[0] = decode_q_step(2, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(3, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(2, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(3, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xlo[nt].z, xlo[nt].w);
            fa[0] = decode_q_step(4, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(5, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(4, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(5, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xhi[nt].x, xhi[nt].y);
            fa[0] = decode_q_step(6, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(7, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(6, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(7, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xhi[nt].z, xhi[nt].w);

            const int h_idx = blk * G::H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][0] += fmaf((float) ci[nt][0], xd0, xs0);
                    acc[nt][2] += fmaf((float) ci[nt][2], xd0, xs0);
                }
                if (c1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][1] += fmaf((float) ci[nt][1], xd1, xs1);
                    acc[nt][3] += fmaf((float) ci[nt][3], xd1, xs1);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_ring[0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_ring)) >= (size_t) RED_B, "AIT3V reduction buffer overrun");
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
        Y[(int64_t) n_loc * ldy + slab * 16 + row] = sum * __half2float(__ldg(d_row + row));
    }
#endif
}

// Split-K N=1 kernel (optional fused H256 prep overlapped with cp.async, L2-coherent partials).
template <int RING_K, bool FUSED_PREP>
static __global__ void __launch_bounds__(128, 4) k_ait3v_t1_sk(
        const uint8_t * __restrict__ W,
        const float * __restrict__ X_raw,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, half = lane >> 4;
    const int n_blk = K / RING_K;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);
    const uint32_t * xq_tok = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? G::H_PER_BLK : 1][FUSED_PREP ? 64 : 1];
    __shared__ float s_xd[FUSED_PREP ? G::H_PER_BLK : 1];
    __shared__ float s_xs[FUSED_PREP ? G::H_PER_BLK : 1];

    const int w_loc = (RING_K == 512) ? warp : (warp & 1);
    const int bg    = (RING_K == 512) ? 0    : (warp >> 1);
    const int u     = (RING_K == 512) ? (half * 4 + w_loc) : (half * 2 + w_loc);
    const int o_cwp = G::cw_word(row, (4 * u - 1) & (G::CW_WORDS - 1));
    const int o_cw  = G::cw_word(row, 4 * u);
    const int o_fw  = G::fw_word(row, 2 * u);
    constexpr float neg_c = -AIT3V_CENTRE;

    float acc = 0.0f;
    int buf = 0;
    if (b0 < b1) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr + (size_t) b0 * G::BLK_B, tid); cp_commit(); }
    for (int blk = b0; blk < b1; ++blk) {
        const bool active = (RING_K == 512) || (bg == 0);
        const int h_loc = (RING_K == 512) ? half : 0;
        uint4 xa[2], xb[2];
        float xd = 0.0f, c_corr = 0.0f;
        if constexpr (FUSED_PREP) {
            if (warp < G::H_PER_BLK) {
                uint32_t q0, q1; float dx_v, sx_v;
                aitvl_sk::h256_warp_f32_to_q8(X_raw + (size_t) (blk * RING_K + warp * 256), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                s_xq[warp][lane * 2 + 0] = q0;
                s_xq[warp][lane * 2 + 1] = q1;
                if (lane == 0) { s_xd[warp] = dx_v; s_xs[warp] = sx_v; }
            }
            cp_wait<0>(); __syncthreads();
            if (active) {
                const uint32_t * xp = (RING_K == 512) ? (s_xq[h_loc] + w_loc * 16) : (s_xq[0] + u * 16);
                xa[0] = *reinterpret_cast<const uint4 *>(xp + 0);
                xb[0] = *reinterpret_cast<const uint4 *>(xp + 4);
                xa[1] = *reinterpret_cast<const uint4 *>(xp + 8);
                xb[1] = *reinterpret_cast<const uint4 *>(xp + 12);
                xd = s_xd[h_loc];
                c_corr = (w_loc == 0 && (RING_K == 512 || half == 0)) ? (s_xs[h_loc] * neg_c) : 0.0f;
            }
        } else {
            const int h_idx = blk * G::H_PER_BLK + h_loc;
            const uint32_t * xq_u = xq_tok + (blk * RING_K + u * 64) / 4;
            if (active) {
                xa[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 0));
                xb[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 4));
                xa[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 8));
                xb[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 12));
                xd = __ldg(Xd + h_idx);
                c_corr = (w_loc == 0 && (RING_K == 512 || half == 0)) ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;
            }
            cp_wait<0>(); __syncthreads();
        }
        if (blk + 1 < b1) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t w_prev = img[o_cwp];
            const uint4 cw = *reinterpret_cast<const uint4 *>(img + o_cw);
            const uint2 fw = *reinterpret_cast<const uint2 *>(img + o_fw);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[0].x:(ph==1)?xa[0].y:(ph==2)?xa[0].z:xa[0].w;
                const uint32_t xvb = (ph==0)?xb[0].x:(ph==1)?xb[0].y:(ph==2)?xb[0].z:xb[0].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     w_prev, cw.x, cw.y, fw.x), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, w_prev, cw.x, cw.y, fw.x), xvb, dp1);
            }
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[1].x:(ph==1)?xa[1].y:(ph==2)?xa[1].z:xa[1].w;
                const uint32_t xvb = (ph==0)?xb[1].x:(ph==1)?xb[1].y:(ph==2)?xb[1].z:xb[1].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     cw.y, cw.z, cw.w, fw.y), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, cw.y, cw.z, cw.w, fw.y), xvb, dp1);
            }
            acc += fmaf((float) (dp0 + dp1), xd, c_corr);
        }
        buf ^= 1;
        if constexpr (FUSED_PREP) __syncthreads();
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (half == 0) s_red[warp * 16 + row] = acc;
    __syncthreads();
    if (ksplit == 1) {
        if (warp == 0 && half == 0) {
            Y[slab * 16 + row] = __half2float(__ldg(d_row + row))
                               * (s_red[row] + s_red[16 + row] + s_red[32 + row] + s_red[48 + row]);
        }
        return;
    }
    if (warp == 0 && half == 0) {
        const float tot = s_red[row] + s_red[16 + row] + s_red[32 + row] + s_red[48 + row];
        aitvl_sk::st_cg_f32(partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * 16u + row, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        if (warp == 0 && half == 0) {
            const float * pb = partials + (size_t) slab * (size_t) ksplit * 16u + row;
            float tot = 0.0f;
            for (int k = 0; k < ksplit; ++k) tot += aitvl_sk::ld_cg_f32(pb + (size_t) k * 16u);
            Y[slab * 16 + row] = __half2float(__ldg(d_row + row)) * tot;
        }
    }
#endif
}

// Split-K IMMA kernel (NTILES in {1, 2}, optional fused H256 prep overlapped with cp.async).
template <int RING_K, int NTILES, bool FUSED_PREP>
static __global__ void __launch_bounds__(128, 4) k_ait3v_imma_sk(
        const uint8_t * __restrict__ W,
        const float * __restrict__ X_raw,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    constexpr int N_PAD = NTILES * 8;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? G::H_PER_BLK : 1][FUSED_PREP ? N_PAD : 1][FUSED_PREP ? 64 : 1];
    __shared__ float s_xd[FUSED_PREP ? G::H_PER_BLK : 1][FUSED_PREP ? N_PAD : 1];
    __shared__ float s_xs[FUSED_PREP ? G::H_PER_BLK : 1][FUSED_PREP ? N_PAD : 1];

    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const int bg     = (RING_K == 512) ? 0    : (warp >> 1);
    const bool active = (RING_K == 512) || (bg == 0);
    const int gq     = w_loc * 4 + t;
    const int o_cwp  = G::cw_word(g, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw   = G::cw_word(g, gq * 2);
    const int o_fw   = G::fw_word(g, gq);
    const int o_cwp1 = G::cw_word(g + 8, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw1  = G::cw_word(g + 8, gq * 2);
    const int o_fw1  = G::fw_word(g + 8, gq);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT3V_CENTRE;

    // P0.3: ensure reduction buffer holds 4 * NTILES * 8 * 16 floats even for R=256, NTILES=2.
    constexpr int RED_B = 4 * NTILES * 8 * 16 * (int) sizeof(float);
    constexpr int STAGE_B = 2 * G::SMEM_B;
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr + (size_t) b0 * G::BLK_B, tid); cp_commit(); }

    for (int blk = b0; blk < b1; ++blk) {
        uint4 xlo[NTILES], xhi[NTILES];
        if constexpr (FUSED_PREP) {
            const int total_jobs = G::H_PER_BLK * N;
            for (int job = warp; job < total_jobs; job += 4) {
                const int h = job / N, tok = job % N;
                uint32_t q0, q1; float dx_v, sx_v;
                aitvl_sk::h256_warp_f32_to_q8(X_raw + (int64_t) tok * K + (blk * RING_K + h * 256), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                s_xq[h][tok][lane * 2 + 0] = q0;
                s_xq[h][tok][lane * 2 + 1] = q1;
                if (lane == 0) { s_xd[h][tok] = dx_v; s_xs[h][tok] = sx_v; }
            }
            cp_wait<0>(); __syncthreads();
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + g;
                if (active && tok < N) {
                    const uint4 * xp = reinterpret_cast<const uint4 *>(s_xq[h256_w][tok] + sub_w * 32 + t * 8);
                    xlo[nt] = xp[0]; xhi[nt] = xp[1];
                } else {
                    xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
                    xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + g;
                if (active && tok < N) {
                    const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + w_loc * 128 + t * 32);
                    xlo[nt] = __ldg(xp); xhi[nt] = __ldg(xp + 1);
                } else {
                    xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
                    xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_wait<0>(); __syncthreads();
        }
        if (blk + 1 < b1) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t wp0 = img[o_cwp],  wp1 = img[o_cwp1];
            const uint2 cw0    = *reinterpret_cast<const uint2 *>(img + o_cw);
            const uint2 cw1    = *reinterpret_cast<const uint2 *>(img + o_cw1);
            const uint32_t fw0 = img[o_fw],   fw1 = img[o_fw1];
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            uint32_t fa[4];
            fa[0] = decode_q_step(0, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(1, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(0, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(1, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xlo[nt].x, xlo[nt].y);
            fa[0] = decode_q_step(2, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(3, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(2, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(3, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xlo[nt].z, xlo[nt].w);
            fa[0] = decode_q_step(4, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(5, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(4, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(5, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xhi[nt].x, xhi[nt].y);
            fa[0] = decode_q_step(6, wp0, cw0.x, cw0.y, fw0); fa[2] = decode_q_step(7, wp0, cw0.x, cw0.y, fw0);
            fa[1] = decode_q_step(6, wp1, cw1.x, cw1.y, fw1); fa[3] = decode_q_step(7, wp1, cw1.x, cw1.y, fw1);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_m16n8k32_u8s8(ci[nt], fa, xhi[nt].z, xhi[nt].w);

            const int h_idx = blk * G::H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd0 = FUSED_PREP ? s_xd[h256_w][c0] : __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                    const float xs0 = charge ? ((FUSED_PREP ? s_xs[h256_w][c0] : __ldg(Xs + (int64_t) c0 * n_h256 + h_idx)) * neg_c) : 0.0f;
                    acc[nt][0] += fmaf((float) ci[nt][0], xd0, xs0);
                    acc[nt][2] += fmaf((float) ci[nt][2], xd0, xs0);
                }
                if (c1 < N) {
                    const float xd1 = FUSED_PREP ? s_xd[h256_w][c1] : __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                    const float xs1 = charge ? ((FUSED_PREP ? s_xs[h256_w][c1] : __ldg(Xs + (int64_t) c1 * n_h256 + h_idx)) * neg_c) : 0.0f;
                    acc[nt][1] += fmaf((float) ci[nt][1], xd1, xs1);
                    acc[nt][3] += fmaf((float) ci[nt][3], xd1, xs1);
                }
            }
        }
        buf ^= 1;
        if constexpr (FUSED_PREP) __syncthreads();
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_ring[0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_ring)) >= (size_t) RED_B, "AIT3V reduction buffer overrun");
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
        s_out[(warp * (NTILES * 8) + col0) * 16 + g]     = acc[nt][0];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g]     = acc[nt][1];
        s_out[(warp * (NTILES * 8) + col0) * 16 + g + 8] = acc[nt][2];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (ksplit == 1) {
        for (int idx = tid; idx < N * 16; idx += 128) {
            const int n_loc = idx >> 4, row = idx & 15;
            const float sum = s_out[(0 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(1 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(2 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(3 * (NTILES * 8) + n_loc) * 16 + row];
            Y[(int64_t) n_loc * ldy + slab * 16 + row] = sum * __half2float(__ldg(d_row + row));
        }
        return;
    }
    constexpr size_t TILE_F = 16u * (size_t) N_PAD;
    float * k_base = partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * TILE_F;
    for (int f4 = tid; f4 < N * 4; f4 += 128) {
        const int col = f4 >> 2, r0 = (f4 & 3) << 2;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float * sp = s_out + (w * (NTILES * 8) + col) * 16 + r0;
            v.x += sp[0]; v.y += sp[1]; v.z += sp[2]; v.w += sp[3];
        }
        aitvl_sk::st_cg_f4(k_base + col * 16 + r0, v);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) slab * (size_t) ksplit * TILE_F;
        for (int f4 = tid; f4 < N * 4; f4 += 128) {
            const int col = f4 >> 2, r0 = (f4 & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < ksplit; ++k) {
                const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * 16 + r0);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            float * yp = Y + (int64_t) col * ldy + slab * 16 + r0;
            yp[0] = sum.x * __half2float(__ldg(d_row + r0 + 0));
            yp[1] = sum.y * __half2float(__ldg(d_row + r0 + 1));
            yp[2] = sum.z * __half2float(__ldg(d_row + r0 + 2));
            yp[3] = sum.w * __half2float(__ldg(d_row + r0 + 3));
        }
    }
#endif
}

// v0.9.6.1 Tensor-Core-factored IMMA kernel for AIT3V (c_ab, c_h, c_f -> 9 INT32 ops vs 12 ops, -25% ALU).
// Also uses L2::evict_first, hoisted uint4 Xq loads, and unified ksplit==1 / ksplit>1 epilogue.
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, NTILES == 1 ? 6 : 4) k_ait3v_imma_v2(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
    constexpr int N_PAD = NTILES * 8;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const int bg     = (RING_K == 512) ? 0    : (warp >> 1);
    const bool active = (RING_K == 512) || (bg == 0);
    const int gq     = w_loc * 4 + t;
    const int o_cwp  = G::cw_word(g, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw   = G::cw_word(g, gq * 2);
    const int o_fw   = G::fw_word(g, gq);
    const int o_cwp1 = G::cw_word(g + 8, (gq * 2 - 1) & (G::CW_WORDS - 1));
    const int o_cw1  = G::cw_word(g + 8, gq * 2);
    const int o_fw1  = G::fw_word(g + 8, gq);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT3V_CENTRE;

    constexpr int RED_B = 4 * NTILES * 8 * 16 * (int) sizeof(float);
    constexpr int STAGE_B = 2 * G::SMEM_B;
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr + (size_t) b0 * G::BLK_B, tid); cp_commit(); }

    for (int blk = b0; blk < b1; ++blk) {
        uint4 xlo[NTILES], xhi[NTILES];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            if (active && tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + w_loc * 128 + t * 32);
                xlo[nt] = __ldg(xp); xhi[nt] = __ldg(xp + 1);
            } else {
                xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
                xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < b1) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t wp0 = img[o_cwp],  wp1 = img[o_cwp1];
            const uint2 cw0    = *reinterpret_cast<const uint2 *>(img + o_cw);
            const uint2 cw1    = *reinterpret_cast<const uint2 *>(img + o_cw1);
            const uint32_t fw0 = img[o_fw],   fw1 = img[o_fw1];
            int c_ab[NTILES][4], c_h[NTILES][4], c_f[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                c_ab[nt][0] = c_ab[nt][1] = c_ab[nt][2] = c_ab[nt][3] = 0;
                c_h[nt][0]  = c_h[nt][1]  = c_h[nt][2]  = c_h[nt][3]  = 0;
                c_f[nt][0]  = c_f[nt][1]  = c_f[nt][2]  = c_f[nt][3]  = 0;
            }
            auto step_pair = [&](int m0, int j) {
                const int ph0 = m0 & 3, ph1 = (m0 + 1) & 3;
                const uint32_t k0a = ph0==0?AIT3V_K0_0:ph0==1?AIT3V_K0_1:ph0==2?AIT3V_K0_2:AIT3V_K0_3;
                const uint32_t k1a = ph0==0?AIT3V_K1_0:ph0==1?AIT3V_K1_1:ph0==2?AIT3V_K1_2:AIT3V_K1_3;
                const uint32_t k0b = ph1==0?AIT3V_K0_0:ph1==1?AIT3V_K0_1:ph1==2?AIT3V_K0_2:AIT3V_K0_3;
                const uint32_t k1b = ph1==0?AIT3V_K1_0:ph1==1?AIT3V_K1_1:ph1==2?AIT3V_K1_2:AIT3V_K1_3;
                const uint32_t pr0 = 0x1234u + 0x1111u * (uint32_t) ph0;
                const uint32_t pr1 = 0x1234u + 0x1111u * (uint32_t) ph1;
                const uint32_t st0_0 = ptx_prmt(m0 < 4 ? wp0 : cw0.x, m0 < 4 ? cw0.x : cw0.y, pr0);
                const uint32_t st1_0 = ptx_prmt(m0 < 4 ? wp1 : cw1.x, m0 < 4 ? cw1.x : cw1.y, pr0);
                const uint32_t st0_1 = ptx_prmt((m0+1) < 4 ? wp0 : cw0.x, (m0+1) < 4 ? cw0.x : cw0.y, pr1);
                const uint32_t st1_1 = ptx_prmt((m0+1) < 4 ? wp1 : cw1.x, (m0+1) < 4 ? cw1.x : cw1.y, pr1);
                const uint32_t aa[4] = { st0_0 * k0a, st1_0 * k0a, st0_1 * k0b, st1_1 * k0b };
                const uint32_t bb[4] = { st0_0 * k1a, st1_0 * k1a, st0_1 * k1b, st1_1 * k1b };
                const uint32_t hh[4] = {
                    ((aa[0] >> 4) & 0x0F0F0F0Fu) + ((bb[0] >> 4) & 0x0F0F0F0Fu),
                    ((aa[1] >> 4) & 0x0F0F0F0Fu) + ((bb[1] >> 4) & 0x0F0F0F0Fu),
                    ((aa[2] >> 4) & 0x0F0F0F0Fu) + ((bb[2] >> 4) & 0x0F0F0F0Fu),
                    ((aa[3] >> 4) & 0x0F0F0F0Fu) + ((bb[3] >> 4) & 0x0F0F0F0Fu)
                };
                const uint32_t ff[4] = {
                    (fw0 >> m0) & 0x01010101u, (fw1 >> m0) & 0x01010101u,
                    (fw0 >> (m0 + 1)) & 0x01010101u, (fw1 >> (m0 + 1)) & 0x01010101u
                };
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                    const uint32_t bx = (j & 1) ? xv.z : xv.x;
                    const uint32_t by = (j & 1) ? xv.w : xv.y;
                    mma_m16n8k32_u8s8(c_ab[nt], aa, bx, by);
                    mma_m16n8k32_u8s8(c_ab[nt], bb, bx, by);
                    mma_m16n8k32_u8s8(c_h[nt],  hh, bx, by);
                    mma_m16n8k32_u8s8(c_f[nt],  ff, bx, by);
                }
            };
            step_pair(0, 0); step_pair(2, 1); step_pair(4, 2); step_pair(6, 3);

            const int h_idx = blk * G::H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    const int v0 = c_ab[nt][0] - 15 * c_h[nt][0] + (int) AIT3V_DELTA * c_f[nt][0];
                    const int v2 = c_ab[nt][2] - 15 * c_h[nt][2] + (int) AIT3V_DELTA * c_f[nt][2];
                    acc[nt][0] += fmaf((float) v0, xd0, xs0);
                    acc[nt][2] += fmaf((float) v2, xd0, xs0);
                }
                if (c1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    const int v1 = c_ab[nt][1] - 15 * c_h[nt][1] + (int) AIT3V_DELTA * c_f[nt][1];
                    const int v3 = c_ab[nt][3] - 15 * c_h[nt][3] + (int) AIT3V_DELTA * c_f[nt][3];
                    acc[nt][1] += fmaf((float) v1, xd1, xs1);
                    acc[nt][3] += fmaf((float) v3, xd1, xs1);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_ring[0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_ring)) >= (size_t) RED_B, "AIT3V reduction buffer overrun");
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
        s_out[(warp * (NTILES * 8) + col0) * 16 + g]     = acc[nt][0];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g]     = acc[nt][1];
        s_out[(warp * (NTILES * 8) + col0) * 16 + g + 8] = acc[nt][2];
        s_out[(warp * (NTILES * 8) + col1) * 16 + g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (ksplit == 1) {
        for (int idx = tid; idx < N * 16; idx += 128) {
            const int n_loc = idx >> 4, row = idx & 15;
            const float sum = s_out[(0 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(1 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(2 * (NTILES * 8) + n_loc) * 16 + row]
                            + s_out[(3 * (NTILES * 8) + n_loc) * 16 + row];
            Y[(int64_t) n_loc * ldy + slab * 16 + row] = sum * __half2float(__ldg(d_row + row));
        }
        return;
    }
    constexpr size_t TILE_F = 16u * (size_t) N_PAD;
    float * k_base = partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * TILE_F;
    for (int f4 = tid; f4 < N * 4; f4 += 128) {
        const int col = f4 >> 2, r0 = (f4 & 3) << 2;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float * sp = s_out + (w * (NTILES * 8) + col) * 16 + r0;
            v.x += sp[0]; v.y += sp[1]; v.z += sp[2]; v.w += sp[3];
        }
        aitvl_sk::st_cg_f4(k_base + col * 16 + r0, v);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) slab * (size_t) ksplit * TILE_F;
        for (int f4 = tid; f4 < N * 4; f4 += 128) {
            const int col = f4 >> 2, r0 = (f4 & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < ksplit; ++k) {
                const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * 16 + r0);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            float * yp = Y + (int64_t) col * ldy + slab * 16 + r0;
            yp[0] = sum.x * __half2float(__ldg(d_row + r0 + 0));
            yp[1] = sum.y * __half2float(__ldg(d_row + r0 + 1));
            yp[2] = sum.z * __half2float(__ldg(d_row + r0 + 2));
            yp[3] = sum.w * __half2float(__ldg(d_row + r0 + 3));
        }
    }
#endif
}

} // namespace ait3v_kern

void ggml_cuda_ait3v_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const bool r512 = (K % 512 == 0);
    const int n_blk = (int) (K / (r512 ? 512 : 256));
    const int64_t n_h256 = K >> 8;
    const int n_slabs = (int) (M >> 4);
    const size_t base_xq_b = aitvl_pc::align256((size_t) N * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const int fused_env = aitvl_sk::env_fused_prep_mode();

    if (N == 1) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int target_k = (n_slabs > 256) ? 3 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            if (r512) ait3v_kern::k_ait3v_t1_sk<512, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K);
            else      ait3v_kern::k_ait3v_t1_sk<256, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K);
            return;
        }
        if (!pv.hit) pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        uint8_t * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
        const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
        int8_t * Xq = reinterpret_cast<int8_t *>(pb);
        float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
        float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            if (aitvl_sk::v0961_fast_enabled()) {
                aitvl_sk::k_prep_h256_f32_q8_1w<<<dim3((unsigned) n_h256, 1), 32, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
            } else {
                ait3v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), 1), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
            }
        }
        if (aitvl_sk::v0961_fast_enabled()) {
            const int tk_n1 = (n_slabs <= 256) ? 2 : 3;
            const int ks_n1 = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, tk_n1, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (r512) {
                static std::atomic<uint32_t> c_t1_512{0};
                aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_t1_sk<512, false>, 128, c_t1_512, stream);
                ait3v_kern::k_ait3v_t1_sk<512, false><<<dim3(n_slabs, 1, ks_n1), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
            } else {
                static std::atomic<uint32_t> c_t1_256{0};
                aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_t1_sk<256, false>, 128, c_t1_256, stream);
                ait3v_kern::k_ait3v_t1_sk<256, false><<<dim3(n_slabs, 1, ks_n1), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
            }
            return;
        }
        if (ks > 1) {
            if (r512) ait3v_kern::k_ait3v_t1_sk<512, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
            else      ait3v_kern::k_ait3v_t1_sk<256, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        } else {
            if (r512) ait3v_kern::k_ait3v_t1<512><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K);
            else      ait3v_kern::k_ait3v_t1<256><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K);
        }
        return;
    }

    if (N <= 16) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int n_pad = (N <= 8) ? 8 : 16;
        const int target_k = (n_slabs > 256 && N >= 9) ? 3 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            if (N <= 8) {
                if (r512) ait3v_kern::k_ait3v_imma_sk<512, 1, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma_sk<256, 1, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                if (r512) ait3v_kern::k_ait3v_imma_sk<512, 2, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma_sk<256, 2, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
            return;
        }
        if (!pv.hit) pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        uint8_t * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
        const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
        int8_t * Xq = reinterpret_cast<int8_t *>(pb);
        float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
        float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
        if (!pv.hit) ait3v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) N), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
        if (aitvl_sk::v0961_fast_enabled()) {
            const int tk_v2 = (n_slabs <= 256) ? 2 : ((N >= 8) ? 2 : 1);
            const int ks_v2 = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk, tk_v2, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (N <= 8) {
                if (r512) {
                    static std::atomic<uint32_t> c512_1{0};
                    aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_imma_v2<512, 1>, 128, c512_1, stream);
                    ait3v_kern::k_ait3v_imma_v2<512, 1><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    static std::atomic<uint32_t> c256_1{0};
                    aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_imma_v2<256, 1>, 128, c256_1, stream);
                    ait3v_kern::k_ait3v_imma_v2<256, 1><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                }
            } else {
                if (r512) {
                    static std::atomic<uint32_t> c512_2{0};
                    aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_imma_v2<512, 2>, 128, c512_2, stream);
                    ait3v_kern::k_ait3v_imma_v2<512, 2><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    static std::atomic<uint32_t> c256_2{0};
                    aitvl_sk::set_l1_preserving_carveout(ait3v_kern::k_ait3v_imma_v2<256, 2>, 128, c256_2, stream);
                    ait3v_kern::k_ait3v_imma_v2<256, 2><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                }
            }
            return;
        }
        if (ks > 1) {
            if (N <= 8) {
                if (r512) ait3v_kern::k_ait3v_imma_sk<512, 1, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma_sk<256, 1, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                if (r512) ait3v_kern::k_ait3v_imma_sk<512, 2, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma_sk<256, 2, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            if (N <= 8) {
                if (r512) ait3v_kern::k_ait3v_imma<512, 1><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma<256, 1><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                if (r512) ait3v_kern::k_ait3v_imma<512, 2><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
                else      ait3v_kern::k_ait3v_imma<256, 2><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
            }
        }
        return;
    }

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
    uint8_t * pb = pv.from_cache ? pv.base : scr_base;
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t * Xq = reinterpret_cast<int8_t *>(pb);
    float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
    float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
    if (!pv.hit) {
        ait3v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) N), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
    }
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xq + n0 * K;
        const float  * Xd_c = Xd + n0 * n_h256;
        const float  * Xs_c = Xs + n0 * n_h256;
        float        * Y_c  = Y  + n0 * ldy;
        if (nc <= 8) {
            if (r512) ait3v_kern::k_ait3v_imma<512, 1><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
            else      ait3v_kern::k_ait3v_imma<256, 1><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            if (r512) ait3v_kern::k_ait3v_imma<512, 2><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
            else      ait3v_kern::k_ait3v_imma<256, 2><<<n_slabs, 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait3v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait3v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

namespace ait3v_kern {

// Fused, CUDA-graph-safe MoE MUL_MAT_ID kernel for R=512 (K=4096) and R=256 (K=768).
template <int RING_K>
static __global__ void __launch_bounds__(128, 4) k_ait3v_mmid(
        const uint8_t * __restrict__ W_base, const int8_t * __restrict__ Xq_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    using G = Geom3v<RING_K>;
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

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, half = lane >> 4;
    const int n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) G::BLK_B;
    const size_t slab_b = pay_b + 32u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const __half * d_row = reinterpret_cast<const __half *>(slab_ptr + pay_b);
    const uint32_t * xq_tok = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][G::SMEM_B];
    const int w_loc = (RING_K == 512) ? warp : (warp & 1);
    const int bg    = (RING_K == 512) ? 0    : (warp >> 1);
    const int u     = (RING_K == 512) ? (half * 4 + w_loc) : (half * 2 + w_loc);
    const int o_cwp = G::cw_word(row, (4 * u - 1) & (G::CW_WORDS - 1));
    const int o_cw  = G::cw_word(row, 4 * u);
    const int o_fw  = G::fw_word(row, 2 * u);
    constexpr float neg_c = -AIT3V_CENTRE;

    float acc = 0.0f;
    int buf = 0;
    if (n_blk > 0) { stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[0]), slab_ptr, tid); cp_commit(); }
    for (int blk = 0; blk < n_blk; ++blk) {
        const bool active = (RING_K == 512) || (bg == 0);
        const int h_loc = (RING_K == 512) ? half : 0;
        const int h_idx = blk * G::H_PER_BLK + h_loc;
        const uint32_t * xq_u = xq_tok + (blk * RING_K + u * 64) / 4;
        uint4 xa[2], xb[2];
        if (active) {
            xa[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 0));
            xb[0] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 4));
            xa[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 8));
            xb[1] = __ldg(reinterpret_cast<const uint4 *>(xq_u + 12));
        }
        const float xd = active ? __ldg(Xd + h_idx) : 0.0f;
        const float c_corr = (active && w_loc == 0 && (RING_K == 512 || half == 0)) ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;
        cp_wait<0>(); __syncthreads();
        if (blk + 1 < n_blk) {
            stage_blk_3v<RING_K>((uint32_t) __cvta_generic_to_shared(s_ring[buf ^ 1]), slab_ptr + (size_t) (blk + 1) * G::BLK_B, tid);
            cp_commit();
        }
        if (active) {
            const uint32_t * img = reinterpret_cast<const uint32_t *>(s_ring[buf]);
            const uint32_t w_prev = img[o_cwp];
            const uint4 cw = *reinterpret_cast<const uint4 *>(img + o_cw);
            const uint2 fw = *reinterpret_cast<const uint2 *>(img + o_fw);
            int dp0 = 0, dp1 = 0;
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[0].x:(ph==1)?xa[0].y:(ph==2)?xa[0].z:xa[0].w;
                const uint32_t xvb = (ph==0)?xb[0].x:(ph==1)?xb[0].y:(ph==2)?xb[0].z:xb[0].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     w_prev, cw.x, cw.y, fw.x), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, w_prev, cw.x, cw.y, fw.x), xvb, dp1);
            }
            #pragma unroll
            for (int ph = 0; ph < 4; ++ph) {
                const uint32_t xva = (ph==0)?xa[1].x:(ph==1)?xa[1].y:(ph==2)?xa[1].z:xa[1].w;
                const uint32_t xvb = (ph==0)?xb[1].x:(ph==1)?xb[1].y:(ph==2)?xb[1].z:xb[1].w;
                dp0 = dp4a_u8s8(decode_q_step(ph,     cw.y, cw.z, cw.w, fw.y), xva, dp0);
                dp1 = dp4a_u8s8(decode_q_step(ph + 4, cw.y, cw.z, cw.w, fw.y), xvb, dp1);
            }
            acc += fmaf((float) (dp0 + dp1), xd, c_corr);
        }
        buf ^= 1;
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (half == 0) s_red[warp * 16 + row] = acc;
    __syncthreads();
    if (warp == 0 && half == 0) {
        Y_out[slab * 16 + row] = __half2float(__ldg(d_row + row))
                               * (s_red[row] + s_red[16 + row] + s_red[32 + row] + s_red[48 + row]);
    }
#endif
}

} // namespace ait3v_kern

void ggml_cuda_ait3v_mul_mat_id_f32_ex(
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
            ait3v_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
        }
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait3v_kern::k_ait3v_mmid<512><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait3v_kern::k_ait3v_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait3v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait3v_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
