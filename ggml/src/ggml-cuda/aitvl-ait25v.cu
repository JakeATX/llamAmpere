// =================================================================================================
// GGML_TYPE_AIT25V (type 135, 2.508 bpw): Tail-Biting V=2,k=5 IH4 Ampere Kernels (R=512 & R=256!)
//   - Per 16-row slab: [n_blk * ((R/256)*1280) B SOA-16 words][scales: 16*n_seg*f16]
//   - R = 512 if K % 512 == 0 (40 u32/row), else R = 256 (20 u32/row).
//   - N = 1: zero-PRMT duplicated-INT8 dp4a.u32.s32
//   - N = 4, 6, 8, 16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (64-reg lowreg N=16, 0 spills!)
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace ait25v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d; asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh)); return d;
}
static __device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
static __device__ __forceinline__ uint32_t ih4_s4(uint32_t st) {
    st &= AIT25V_MASK;
    const uint32_t p = st * AIT25V_K_MULT;
    return p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
}
static __device__ __forceinline__ uint32_t ih4_q4(uint32_t st0, uint32_t st1) {
    const uint32_t s0 = ih4_s4(st0);
    const uint32_t s1 = ih4_s4(st1);
    return ptx_prmt(s0, s1, 0x6420u) + ptx_prmt(s0, s1, 0x7531u);
}
static __device__ __forceinline__ uint32_t ld_cs(const uint32_t * p) {
    uint32_t v; asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
static __device__ __forceinline__ int dp4a_u8s8(uint32_t a, uint32_t b, int c) {
    int d; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
static __device__ __forceinline__ void mma_m16n8k32_u8s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// H256 FP32 -> INT8 prep: WRITE_DUP=true writes [x0,x0,x1,x1] for N=1 dp4a; false writes transposed Xq_T for IMMA.
template <bool WRITE_DUP>
static __global__ void __launch_bounds__(128) k_prep_q8(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_out,
        float * __restrict__ Xd, float * __restrict__ Xs, int K, int N_TOK, int N_PAD) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_h256 = K >> 8, hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int tok = blockIdx.y;
    const int64_t job = WRITE_DUP ? ((int64_t) tok * n_h256 + hb) : ((int64_t) hb * N_PAD + tok);
    if (tok >= N_TOK) {
        if constexpr (!WRITE_DUP) {
            const size_t base = (size_t) ((hb << 6) + (lane << 1)) * N_PAD + tok;
            Xq_out[base + 0 * N_PAD] = 0u;
            Xq_out[base + 1 * N_PAD] = 0u;
        }
        if (lane == 0) { Xd[job] = 0.0f; Xs[job] = 0.0f; }
        return;
    }
    const int64_t row = (int64_t) tok * K + (hb << 8);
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
    int q[8], sum_q = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { q[k] = max(-127, min(127, __float2int_rn(v[k] * inv_s))); sum_q += q[k]; }
    const uint32_t p0 = ((uint32_t)(uint8_t)(int8_t)q[0]) | (((uint32_t)(uint8_t)(int8_t)q[1])<<8) | (((uint32_t)(uint8_t)(int8_t)q[2])<<16) | (((uint32_t)(uint8_t)(int8_t)q[3])<<24);
    const uint32_t p1 = ((uint32_t)(uint8_t)(int8_t)q[4]) | (((uint32_t)(uint8_t)(int8_t)q[5])<<8) | (((uint32_t)(uint8_t)(int8_t)q[6])<<16) | (((uint32_t)(uint8_t)(int8_t)q[7])<<24);
#if __CUDA_ARCH__ >= 800
    if constexpr (WRITE_DUP) {
        const uint4 d4 = { ptx_prmt(p0,p0,0x1100u), ptx_prmt(p0,p0,0x3322u), ptx_prmt(p1,p1,0x1100u), ptx_prmt(p1,p1,0x3322u) };
        *reinterpret_cast<uint4 *>(Xq_out + (row >> 1) + (lane << 2)) = d4;
    } else
#endif
    {
        const size_t base = (size_t) ((hb << 6) + (lane << 1)) * N_PAD + tok;
        Xq_out[base + 0 * N_PAD] = p0;
        Xq_out[base + 1 * N_PAD] = p1;
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = d_x; Xs[job] = (float) sum_q * d_x; }
}

// 0-SMEM 1-warp-per-CTA DUP_U32 H256 prep for N=1 (lights up 56-78 SMs on K=14336..19968).
static __global__ void __launch_bounds__(32) k_prep_q8_1w_dup(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_dup,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x;
    const int n_h256 = K >> 8, hb = blockIdx.x;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) hb << 8;
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3)));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3) + 4));
    const uint32_t sw = aitvl_sk::default_sign_word(lane >> 2);
    const int sb = (lane & 3) << 3;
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
    int sum_q = 0; uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s))); sum_q += qi; p0 |= ((uint32_t)(uint8_t)(int8_t)qi) << (k << 3); }
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const int qi = max(-127, min(127, __float2int_rn(v[k + 4] * inv_s))); sum_q += qi; p1 |= ((uint32_t)(uint8_t)(int8_t)qi) << (k << 3); }
    const uint4 d4 = { ptx_prmt(p0,p0,0x1100u), ptx_prmt(p0,p0,0x3322u), ptx_prmt(p1,p1,0x1100u), ptx_prmt(p1,p1,0x3322u) };
    *reinterpret_cast<uint4 *>(Xq_dup + (row >> 1) + (lane << 2)) = d4;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[hb] = d_x; Xs[hb] = (float) sum_q * d_x; }
#else
    (void) X; (void) Xq_dup; (void) Xd; (void) Xs; (void) K;
#endif
}

#if __CUDA_ARCH__ >= 800
template <int RING_K>
static __device__ __forceinline__ void stage_blk_25v_ef(uint32_t sm_base, const uint8_t * src, int tid, uint64_t pol) {
    if constexpr (RING_K == 512) {
        // 2560 B = 160 x 16 B
        aitvl_sk::cp_cg16_ef(sm_base + (uint32_t) tid * 16u, src + (size_t) tid * 16u, pol);
        if (tid < 32) {
            aitvl_sk::cp_cg16_ef(sm_base + (uint32_t) (tid + 128) * 16u, src + (size_t) (tid + 128) * 16u, pol);
        }
    } else {
        // 1280 B = 80 x 16 B
        if (tid < 80) {
            aitvl_sk::cp_cg16_ef(sm_base + (uint32_t) tid * 16u, src + (size_t) tid * 16u, pol);
        }
    }
}
#endif

// v0.9.6.1 N=2..16 IMMA kernel: natural Xq (coalesced prep + shared prep cache!), compact double-buffered
// SOA-16 s_ring (5 KiB vs 24.5 KiB s_a!), cp.async.cg.L2::evict_first, 0 __syncwarp, TC-factored c_ab/c_h.
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, NTILES == 1 ? 8 : 6) k_ait25v_imma_v2(
        const uint8_t * __restrict__ W_raw,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_PAD      = NTILES * 8;
    constexpr int WORDS_ROW  = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK  = WORDS_ROW * 16;
    constexpr int N_BITS     = WORDS_ROW * 32;
    constexpr int H_PER_BLK  = (RING_K == 512) ? 2 : 1;
    constexpr int BLK_B      = WORDS_BLK * 4;
    constexpr int RED_B      = 4 * NTILES * 8 * 16 * (int) sizeof(float);
    constexpr int STAGE_B    = 2 * BLK_B;

    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint8_t * slab_ptr = W_raw + (size_t) slab * slab_b;
    const half    * sc0      = reinterpret_cast<const half *>(slab_ptr + pay_b) + (size_t) g * n_seg;
    const half    * sc1      = sc0 + (size_t) 8 * n_seg;

    __shared__ __align__(16) uint32_t s_ring[2][WORDS_BLK];
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const int gq     = w_loc * 4 + t;
    const int s_base = gq * 16;
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT25V_CENTRE;
    const uint64_t pol = aitvl_sk::l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
        stage_blk_25v_ef<RING_K>((uint32_t) __cvta_generic_to_shared(&s_ring[buf][0]),
                                 slab_ptr + (size_t) blk * (size_t) BLK_B, tid, pol);
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage(0, b0); asm volatile("cp.async.commit_group;" ::: "memory"); }

    for (int blk = b0; blk < b1; ++blk) {
        uint4 xlo[NTILES], xhi[NTILES];
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt * 8 + g;
            if (active && tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + gq * 32);
                xlo[nt] = __ldg(xp); xhi[nt] = __ldg(xp + 1);
            } else {
                xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
                xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
        const float rs0 = active ? __half2float(__ldg(sc0 + seg)) : 0.0f;
        const float rs1 = active ? __half2float(__ldg(sc1 + seg)) : 0.0f;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (blk + 1 < b1) {
            stage(buf ^ 1, blk + 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if (active) {
            const uint32_t * sb = s_ring[buf];
            int c_ab[NTILES][4], c_h[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                c_ab[nt][0] = c_ab[nt][1] = c_ab[nt][2] = c_ab[nt][3] = 0;
                c_h[nt][0]  = c_h[nt][1]  = c_h[nt][2]  = c_h[nt][3]  = 0;
            }
            auto get_pair = [&](int row, int st_idx, uint32_t & st0, uint32_t & st1) {
                const int bit = (st_idx * 5 - 11 + N_BITS) % N_BITS;
                const int wi  = bit >> 5;
                const int sh  = bit & 31;
                const int wi1 = (wi + 1 == WORDS_ROW) ? 0 : (wi + 1);
                const uint32_t lo = sb[wi * 16 + row];
                const uint32_t hi = sb[wi1 * 16 + row];
                const uint32_t u  = shfr(lo, hi, sh);
                st0 = u & AIT25V_MASK;
                st1 = (u >> 5) & AIT25V_MASK;
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t r0a, r0b, r0c, r0d, r1a, r1b, r1c, r1d;
                get_pair(g,     s_base + j * 4 + 0, r0a, r0b);
                get_pair(g + 8, s_base + j * 4 + 0, r1a, r1b);
                get_pair(g,     s_base + j * 4 + 2, r0c, r0d);
                get_pair(g + 8, s_base + j * 4 + 2, r1c, r1d);
                const uint32_t p0a = r0a * AIT25V_K_MULT, p0b = r0b * AIT25V_K_MULT;
                const uint32_t p1a = r1a * AIT25V_K_MULT, p1b = r1b * AIT25V_K_MULT;
                const uint32_t p0c = r0c * AIT25V_K_MULT, p0d = r0d * AIT25V_K_MULT;
                const uint32_t p1c = r1c * AIT25V_K_MULT, p1d = r1d * AIT25V_K_MULT;
                const uint32_t ev[4] = {
                    ptx_prmt(p0a, p0b, 0x6420u), ptx_prmt(p1a, p1b, 0x6420u),
                    ptx_prmt(p0c, p0d, 0x6420u), ptx_prmt(p1c, p1d, 0x6420u)
                };
                const uint32_t od[4] = {
                    ptx_prmt(p0a, p0b, 0x7531u), ptx_prmt(p1a, p1b, 0x7531u),
                    ptx_prmt(p0c, p0d, 0x7531u), ptx_prmt(p1c, p1d, 0x7531u)
                };
                const uint32_t hh[4] = {
                    ((ev[0] >> 4) & 0x0F0F0F0Fu) + ((od[0] >> 4) & 0x0F0F0F0Fu),
                    ((ev[1] >> 4) & 0x0F0F0F0Fu) + ((od[1] >> 4) & 0x0F0F0F0Fu),
                    ((ev[2] >> 4) & 0x0F0F0F0Fu) + ((od[2] >> 4) & 0x0F0F0F0Fu),
                    ((ev[3] >> 4) & 0x0F0F0F0Fu) + ((od[3] >> 4) & 0x0F0F0F0Fu)
                };
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                    const uint32_t bx = (j & 1) ? xv.z : xv.x;
                    const uint32_t by = (j & 1) ? xv.w : xv.y;
                    mma_m16n8k32_u8s8(c_ab[nt], ev, bx, by);
                    mma_m16n8k32_u8s8(c_ab[nt], od, bx, by);
                    mma_m16n8k32_u8s8(c_h[nt],  hh, bx, by);
                }
            }
            const int h_idx = blk * H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][0] = fmaf(rs0, fmaf((float) (c_ab[nt][0] - 15 * c_h[nt][0]), xd0, xs0), acc[nt][0]);
                    acc[nt][2] = fmaf(rs1, fmaf((float) (c_ab[nt][2] - 15 * c_h[nt][2]), xd0, xs0), acc[nt][2]);
                }
                if (c1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][1] = fmaf(rs0, fmaf((float) (c_ab[nt][1] - 15 * c_h[nt][1]), xd1, xs1), acc[nt][1]);
                    acc[nt][3] = fmaf(rs1, fmaf((float) (c_ab[nt][3] - 15 * c_h[nt][3]), xd1, xs1), acc[nt][3]);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_ring[0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_ring)) >= (size_t) RED_B, "AIT25V reduction buffer overrun");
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
            Y[(int64_t) n_loc * ldy + slab * 16 + row] = sum;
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
            yp[0] = sum.x; yp[1] = sum.y; yp[2] = sum.z; yp[3] = sum.w;
        }
    }
#endif
}

// Shift base for L=16, k_c=5: start_bit = (step*5 - 11 + n_bits) % n_bits; relative to word (5*c - 1) -> 21.
#define AIT25V_SHIFT_BASE 21
#define STJ(j) shfr( \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w0:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==4?w4r:w5, \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w4r:w5, \
    (AIT25V_SHIFT_BASE+5*(j))&31)

// Unified R=512 / R=256 N=1 kernel (per-slab contiguous layout matching ggml-aitvl.c).
// Each ring chunk c (32 steps = 64 weights) spans 5 words + 1 prev wrap word -> identical inner loop for R=256 (c=0..3) and R=512 (c=0..7)!
template <int RING_K>
static __global__ void __launch_bounds__(RING_K == 512 ? 256 : 128, 4) k_ait25v_t1(
        const uint8_t * __restrict__ W_raw, const uint32_t * __restrict__ Xq_dup,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int C_PER_BLK  = (RING_K == 512) ? 8 : 4;
    constexpr int WORDS_ROW  = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK  = WORDS_ROW * 16;
    constexpr int H_PER_BLK  = (RING_K == 512) ? 2 : 1;
    constexpr int X_PER_BLK  = (RING_K == 512) ? 256 : 128;
    constexpr int BG         = (RING_K == 512) ? 2 : 2;
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int tid = threadIdx.x, row = tid & 15, sub = tid >> 4;
    const int c = sub & (C_PER_BLK - 1), bg = sub / C_PER_BLK;
    const int n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS_BLK * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W  = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const half * Scales = reinterpret_cast<const half     *>(W_raw + (size_t) slab * slab_b + pay_b);
    const int wi = (c == 0) ? (WORDS_ROW - 1) : (5 * c - 1);
    const int h  = (RING_K == 512) ? (c >> 2) : 0;

    const uint32_t * W_p0 = W + (size_t) bg * WORDS_BLK + wi * 16 + row;
    const uint32_t * W_p1 = W + (size_t) bg * WORDS_BLK + (5 * c) * 16 + row;
    const uint32_t * xp   = Xq_dup + (bg * X_PER_BLK + c * 32);
    const float * xdp     = Xd + (bg * H_PER_BLK + h);
    const float * xsp     = Xs + (bg * H_PER_BLK);
    const half  * scp     = Scales + (size_t) row * n_seg;

    float acc = 0.0f, xs_sum = 0.0f;
    for (int blk = bg; blk < n_blk; blk += BG) {
        const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
        const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
        int dp0 = 0, dp1 = 0;
        auto sf = [&](uint32_t st, uint32_t x, int & dp) { dp = dp4a_u8s8(ih4_s4(st), x, dp); };
        uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp + 0)),  x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 4));
        sf(STJ(0),x0.x,dp0); sf(STJ(1),x0.y,dp1); sf(STJ(2),x0.z,dp0); sf(STJ(3),x0.w,dp1);
        sf(STJ(4),x1.x,dp0); sf(STJ(5),x1.y,dp1); sf(STJ(6),x1.z,dp0); sf(STJ(7),x1.w,dp1);
        uint4 x2 = __ldg(reinterpret_cast<const uint4 *>(xp + 8)),  x3 = __ldg(reinterpret_cast<const uint4 *>(xp + 12));
        sf(STJ(8),x2.x,dp0); sf(STJ(9),x2.y,dp1); sf(STJ(10),x2.z,dp0); sf(STJ(11),x2.w,dp1);
        sf(STJ(12),x3.x,dp0); sf(STJ(13),x3.y,dp1); sf(STJ(14),x3.z,dp0); sf(STJ(15),x3.w,dp1);
        uint4 x4 = __ldg(reinterpret_cast<const uint4 *>(xp + 16)), x5 = __ldg(reinterpret_cast<const uint4 *>(xp + 20));
        sf(STJ(16),x4.x,dp0); sf(STJ(17),x4.y,dp1); sf(STJ(18),x4.z,dp0); sf(STJ(19),x4.w,dp1);
        sf(STJ(20),x5.x,dp0); sf(STJ(21),x5.y,dp1); sf(STJ(22),x5.z,dp0); sf(STJ(23),x5.w,dp1);
        uint4 x6 = __ldg(reinterpret_cast<const uint4 *>(xp + 24)), x7 = __ldg(reinterpret_cast<const uint4 *>(xp + 28));
        sf(STJ(24),x6.x,dp0); sf(STJ(25),x6.y,dp1); sf(STJ(26),x6.z,dp0); sf(STJ(27),x6.w,dp1);
        sf(STJ(28),x7.x,dp0); sf(STJ(29),x7.y,dp1); sf(STJ(30),x7.z,dp0); sf(STJ(31),x7.w,dp1);
        const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
        const float rs = __half2float(__ldg(scp + seg));
        acc = fmaf(rs * (float) (dp0 + dp1), __ldg(xdp), acc);
        if (c == 0) {
            const float xss = (RING_K == 512) ? (__ldg(xsp) + __ldg(xsp + 1)) : __ldg(xsp);
            xs_sum = fmaf(rs, xss, xs_sum);
        }
        W_p0 += WORDS_BLK * BG; W_p1 += WORDS_BLK * BG; xp += X_PER_BLK * BG; xdp += H_PER_BLK * BG; xsp += H_PER_BLK * BG;
    }
    if (c == 0) acc = fmaf(xs_sum, -AIT25V_CENTRE, acc);
    __shared__ float red[C_PER_BLK * BG][16];
    red[sub][row] = acc;
    __syncthreads();
    if (sub == 0) {
        float s = red[0][row];
        #pragma unroll
        for (int i = 1; i < C_PER_BLK * BG; ++i) s += red[i][row];
        Y[slab * 16 + row] = s;
    }
#endif
}

// Unified R=512 / R=256 IMMA kernel (N_TILES in {1, 2}, 64-reg lowreg path -> 0 spills under CUDA 12.6!).
template <int RING_K, int N_TILES, int N_WARPS>
static __global__ void __launch_bounds__(N_WARPS * 32, 4) k_ait25v_mma(
        const uint8_t * __restrict__ W_raw, const uint32_t * __restrict__ Xq_T,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N_TOK, int K, int64_t ldy, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_PAD     = N_TILES * 8;
    constexpr int W_PER_BLK = (RING_K == 512) ? 4 : 2;
    constexpr int WORDS_ROW = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = WORDS_ROW * 16;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_U32_BLK = (RING_K == 512) ? 128 : 64;
    constexpr int BG        = N_WARPS / W_PER_BLK;

    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, sub = lane >> 4, g = lane >> 2, k4 = lane & 3;
    const int n_blk = K / RING_K, w_loc = warp & (W_PER_BLK - 1), bg = warp / W_PER_BLK;
    const int c_my = (w_loc << 1) | sub;
    const int wi   = (c_my == 0) ? (WORDS_ROW - 1) : (5 * c_my - 1);
    const int h    = (RING_K == 512) ? (w_loc >> 1) : 0;

    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS_BLK * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W  = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const half * Scales = reinterpret_cast<const half     *>(W_raw + (size_t) slab * slab_b + pay_b);
    const int row0 = slab * 16 + g, row1 = row0 + 8;

    __shared__ __align__(16) uint32_t s_a[N_WARPS][2][16 * 20];
    uint32_t * const dst = s_a[warp][sub] + row * 20;
    const uint32_t * const sa0 = s_a[warp][0] + g * 20 + k4;
    const uint32_t * const sa1 = s_a[warp][1] + g * 20 + k4;
    const uint32_t * xp0 = Xq_T + (size_t) (bg * X_U32_BLK + (w_loc * 2 + 0) * 16 + k4) * N_PAD + g;
    const uint32_t * xp1 = Xq_T + (size_t) (bg * X_U32_BLK + (w_loc * 2 + 1) * 16 + k4) * N_PAD + g;
    const float * xdp    = Xd + (bg * H_PER_BLK + h) * N_PAD;
    const float * xsp    = Xs + (bg * H_PER_BLK) * N_PAD;
    const half  * sc0    = Scales + (size_t) g * n_seg;
    const half  * sc1    = Scales + (size_t) (g + 8) * n_seg;
    const uint32_t * W_p0 = W + (size_t) bg * WORDS_BLK + wi * 16 + row;
    const uint32_t * W_p1 = W + (size_t) bg * WORDS_BLK + (5 * c_my) * 16 + row;

    float acc0[4] = { 0.f, 0.f, 0.f, 0.f };
    float acc1[4] = { 0.f, 0.f, 0.f, 0.f };

    for (int blk = bg; blk < n_blk; blk += BG) {
        const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
        const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
        *reinterpret_cast<uint4 *>(dst +  0) = make_uint4(ih4_q4(STJ( 0),STJ( 1)), ih4_q4(STJ( 2),STJ( 3)), ih4_q4(STJ( 4),STJ( 5)), ih4_q4(STJ( 6),STJ( 7)));
        *reinterpret_cast<uint4 *>(dst +  4) = make_uint4(ih4_q4(STJ( 8),STJ( 9)), ih4_q4(STJ(10),STJ(11)), ih4_q4(STJ(12),STJ(13)), ih4_q4(STJ(14),STJ(15)));
        *reinterpret_cast<uint4 *>(dst +  8) = make_uint4(ih4_q4(STJ(16),STJ(17)), ih4_q4(STJ(18),STJ(19)), ih4_q4(STJ(20),STJ(21)), ih4_q4(STJ(22),STJ(23)));
        *reinterpret_cast<uint4 *>(dst + 12) = make_uint4(ih4_q4(STJ(24),STJ(25)), ih4_q4(STJ(26),STJ(27)), ih4_q4(STJ(28),STJ(29)), ih4_q4(STJ(30),STJ(31)));
        __syncwarp();
        const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
        const float rs0 = __half2float(__ldg(sc0 + seg)), rs1 = __half2float(__ldg(sc1 + seg));
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int noff = nt * 8;
            int cc[4] = { 0, 0, 0, 0 };
            { uint32_t aa[4] = { sa0[0], sa0[160], sa0[4], sa0[164] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp0 + 0 * N_PAD + noff), __ldg(xp0 + 4 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa0[8], sa0[168], sa0[12], sa0[172] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp0 + 8 * N_PAD + noff), __ldg(xp0 + 12 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa1[0], sa1[160], sa1[4], sa1[164] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp1 + 0 * N_PAD + noff), __ldg(xp1 + 4 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa1[8], sa1[168], sa1[12], sa1[172] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp1 + 8 * N_PAD + noff), __ldg(xp1 + 12 * N_PAD + noff)); }
            const int t0 = noff + 2 * k4, t1 = t0 + 1;
            float b0 = (float) cc[0] * __ldg(xdp + t0), b1 = (float) cc[1] * __ldg(xdp + t1);
            float b2 = (float) cc[2] * __ldg(xdp + t0), b3 = (float) cc[3] * __ldg(xdp + t1);
            if (w_loc == 0) {
                const float st0 = (RING_K == 512) ? (__ldg(xsp + t0) + __ldg(xsp + N_PAD + t0)) : __ldg(xsp + t0);
                const float st1 = (RING_K == 512) ? (__ldg(xsp + t1) + __ldg(xsp + N_PAD + t1)) : __ldg(xsp + t1);
                b0 = fmaf(st0, -AIT25V_CENTRE, b0); b1 = fmaf(st1, -AIT25V_CENTRE, b1);
                b2 = fmaf(st0, -AIT25V_CENTRE, b2); b3 = fmaf(st1, -AIT25V_CENTRE, b3);
            }
            float (&ac)[4] = (nt == 0) ? acc0 : acc1;
            ac[0] = fmaf(rs0, b0, ac[0]); ac[1] = fmaf(rs0, b1, ac[1]);
            ac[2] = fmaf(rs1, b2, ac[2]); ac[3] = fmaf(rs1, b3, ac[3]);
        }
        __syncwarp();
        W_p0 += WORDS_BLK * BG; W_p1 += WORDS_BLK * BG;
        xp0  += X_U32_BLK * N_PAD * BG; xp1 += X_U32_BLK * N_PAD * BG;
        xdp  += H_PER_BLK * N_PAD * BG; xsp += H_PER_BLK * N_PAD * BG;
    }

    __shared__ float red[N_WARPS][4][32];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        float (&ac)[4] = (nt == 0) ? acc0 : acc1;
        red[warp][0][lane] = ac[0]; red[warp][1][lane] = ac[1];
        red[warp][2][lane] = ac[2]; red[warp][3][lane] = ac[3];
        __syncthreads();
        if (warp == 0) {
            const int t0 = nt * 8 + 2 * k4, t1 = t0 + 1;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                s0 += red[w][0][lane]; s1 += red[w][1][lane];
                s2 += red[w][2][lane]; s3 += red[w][3][lane];
            }
            if (t0 < N_TOK) { Y[(size_t) t0 * ldy + row0] = s0; Y[(size_t) t0 * ldy + row1] = s2; }
            if (t1 < N_TOK) { Y[(size_t) t1 * ldy + row0] = s1; Y[(size_t) t1 * ldy + row1] = s3; }
        }
        __syncthreads();
    }
#endif
}
#undef STJ

// Split-K N=1 kernel (optional fused H256 prep, L2-coherent partials, self-resetting acq_rel lock).
#define STJ(j) shfr( \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w0:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==4?w4r:w5, \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w4r:w5, \
    (AIT25V_SHIFT_BASE+5*(j))&31)
template <int RING_K, bool FUSED_PREP>
static __global__ void __launch_bounds__(RING_K == 512 ? 256 : 128, 4) k_ait25v_t1_sk(
        const uint8_t * __restrict__ W_raw,
        const float   * __restrict__ X_raw,
        const uint32_t * __restrict__ Xq_dup,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float * __restrict__ partials,
        uint32_t * __restrict__ locks,
        float * __restrict__ Y,
        int M, int K, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int C_PER_BLK = (RING_K == 512) ? 8 : 4;
    constexpr int WORDS_ROW = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = WORDS_ROW * 16;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_PER_BLK = (RING_K == 512) ? 256 : 128;
    constexpr int BG        = 2;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, row = tid & 15, sub = tid >> 4;
    const int c = sub & (C_PER_BLK - 1), bg = sub / C_PER_BLK;
    const int warp = tid >> 5, lane = tid & 31;
    const int w_loc = warp & ((C_PER_BLK / 2) - 1);
    const int n_blk = K / RING_K;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS_BLK * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W  = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const half * Scales = reinterpret_cast<const half     *>(W_raw + (size_t) slab * slab_b + pay_b);
    const int wi = (c == 0) ? (WORDS_ROW - 1) : (5 * c - 1);
    const int h  = (RING_K == 512) ? (c >> 2) : 0;

    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? BG : 1][FUSED_PREP ? H_PER_BLK : 1][FUSED_PREP ? 128 : 1];
    __shared__ float s_xd[FUSED_PREP ? BG : 1][FUSED_PREP ? H_PER_BLK : 1];
    __shared__ float s_xs[FUSED_PREP ? BG : 1][FUSED_PREP ? H_PER_BLK : 1];

    const half * scp = Scales + (size_t) row * n_seg;
    float acc = 0.0f, xs_sum = 0.0f;

    if constexpr (FUSED_PREP) {
        const int n_iters = ((b1 - b0) + BG - 1) / BG;
        for (int it = 0; it < n_iters; ++it) {
            const int blk = b0 + it * BG + bg;
            if (blk < b1 && w_loc < H_PER_BLK) {
                uint32_t q0, q1; float dx_v, sx_v;
                aitvl_sk::h256_warp_f32_to_q8(X_raw + (size_t) (blk * RING_K + w_loc * 256), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                uint32_t * dq = s_xq[bg][w_loc] + lane * 4;
                dq[0] = ptx_prmt(q0, q0, 0x1100u); dq[1] = ptx_prmt(q0, q0, 0x3322u);
                dq[2] = ptx_prmt(q1, q1, 0x1100u); dq[3] = ptx_prmt(q1, q1, 0x3322u);
                if (lane == 0) { s_xd[bg][w_loc] = dx_v; s_xs[bg][w_loc] = sx_v; }
            }
            __syncthreads();
            if (blk < b1) {
                const uint32_t * W_p0 = W + (size_t) blk * WORDS_BLK + wi * 16 + row;
                const uint32_t * W_p1 = W + (size_t) blk * WORDS_BLK + (5 * c) * 16 + row;
                const uint32_t * xp   = s_xq[bg][h] + (c & 3) * 32;
                const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
                const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
                int dp0 = 0, dp1 = 0;
                auto sf = [&](uint32_t st, uint32_t x, int & dp) { dp = dp4a_u8s8(ih4_s4(st), x, dp); };
                uint4 x0 = *reinterpret_cast<const uint4 *>(xp + 0),  x1 = *reinterpret_cast<const uint4 *>(xp + 4);
                sf(STJ(0),x0.x,dp0); sf(STJ(1),x0.y,dp1); sf(STJ(2),x0.z,dp0); sf(STJ(3),x0.w,dp1);
                sf(STJ(4),x1.x,dp0); sf(STJ(5),x1.y,dp1); sf(STJ(6),x1.z,dp0); sf(STJ(7),x1.w,dp1);
                uint4 x2 = *reinterpret_cast<const uint4 *>(xp + 8),  x3 = *reinterpret_cast<const uint4 *>(xp + 12);
                sf(STJ(8),x2.x,dp0); sf(STJ(9),x2.y,dp1); sf(STJ(10),x2.z,dp0); sf(STJ(11),x2.w,dp1);
                sf(STJ(12),x3.x,dp0); sf(STJ(13),x3.y,dp1); sf(STJ(14),x3.z,dp0); sf(STJ(15),x3.w,dp1);
                uint4 x4 = *reinterpret_cast<const uint4 *>(xp + 16), x5 = *reinterpret_cast<const uint4 *>(xp + 20);
                sf(STJ(16),x4.x,dp0); sf(STJ(17),x4.y,dp1); sf(STJ(18),x4.z,dp0); sf(STJ(19),x4.w,dp1);
                sf(STJ(20),x5.x,dp0); sf(STJ(21),x5.y,dp1); sf(STJ(22),x5.z,dp0); sf(STJ(23),x5.w,dp1);
                uint4 x6 = *reinterpret_cast<const uint4 *>(xp + 24), x7 = *reinterpret_cast<const uint4 *>(xp + 28);
                sf(STJ(24),x6.x,dp0); sf(STJ(25),x6.y,dp1); sf(STJ(26),x6.z,dp0); sf(STJ(27),x6.w,dp1);
                sf(STJ(28),x7.x,dp0); sf(STJ(29),x7.y,dp1); sf(STJ(30),x7.z,dp0); sf(STJ(31),x7.w,dp1);
                const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
                const float rs = __half2float(__ldg(scp + seg));
                acc = fmaf(rs * (float) (dp0 + dp1), s_xd[bg][h], acc);
                if (c == 0) {
                    const float xss = (RING_K == 512) ? (s_xs[bg][0] + s_xs[bg][1]) : s_xs[bg][0];
                    xs_sum = fmaf(rs, xss, xs_sum);
                }
            }
            __syncthreads();
        }
    } else {
        const uint32_t * W_p0 = W + (size_t) (b0 + bg) * WORDS_BLK + wi * 16 + row;
        const uint32_t * W_p1 = W + (size_t) (b0 + bg) * WORDS_BLK + (5 * c) * 16 + row;
        const uint32_t * xp   = Xq_dup + ((b0 + bg) * X_PER_BLK + c * 32);
        const float * xdp     = Xd + ((b0 + bg) * H_PER_BLK + h);
        const float * xsp     = Xs + ((b0 + bg) * H_PER_BLK);
        for (int blk = b0 + bg; blk < b1; blk += BG) {
            const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
            const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
            int dp0 = 0, dp1 = 0;
            auto sf = [&](uint32_t st, uint32_t x, int & dp) { dp = dp4a_u8s8(ih4_s4(st), x, dp); };
            uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp + 0)),  x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 4));
            sf(STJ(0),x0.x,dp0); sf(STJ(1),x0.y,dp1); sf(STJ(2),x0.z,dp0); sf(STJ(3),x0.w,dp1);
            sf(STJ(4),x1.x,dp0); sf(STJ(5),x1.y,dp1); sf(STJ(6),x1.z,dp0); sf(STJ(7),x1.w,dp1);
            uint4 x2 = __ldg(reinterpret_cast<const uint4 *>(xp + 8)),  x3 = __ldg(reinterpret_cast<const uint4 *>(xp + 12));
            sf(STJ(8),x2.x,dp0); sf(STJ(9),x2.y,dp1); sf(STJ(10),x2.z,dp0); sf(STJ(11),x2.w,dp1);
            sf(STJ(12),x3.x,dp0); sf(STJ(13),x3.y,dp1); sf(STJ(14),x3.z,dp0); sf(STJ(15),x3.w,dp1);
            uint4 x4 = __ldg(reinterpret_cast<const uint4 *>(xp + 16)), x5 = __ldg(reinterpret_cast<const uint4 *>(xp + 20));
            sf(STJ(16),x4.x,dp0); sf(STJ(17),x4.y,dp1); sf(STJ(18),x4.z,dp0); sf(STJ(19),x4.w,dp1);
            sf(STJ(20),x5.x,dp0); sf(STJ(21),x5.y,dp1); sf(STJ(22),x5.z,dp0); sf(STJ(23),x5.w,dp1);
            uint4 x6 = __ldg(reinterpret_cast<const uint4 *>(xp + 24)), x7 = __ldg(reinterpret_cast<const uint4 *>(xp + 28));
            sf(STJ(24),x6.x,dp0); sf(STJ(25),x6.y,dp1); sf(STJ(26),x6.z,dp0); sf(STJ(27),x6.w,dp1);
            sf(STJ(28),x7.x,dp0); sf(STJ(29),x7.y,dp1); sf(STJ(30),x7.z,dp0); sf(STJ(31),x7.w,dp1);
            const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
            const float rs = __half2float(__ldg(scp + seg));
            acc = fmaf(rs * (float) (dp0 + dp1), __ldg(xdp), acc);
            if (c == 0) {
                const float xss = (RING_K == 512) ? (__ldg(xsp) + __ldg(xsp + 1)) : __ldg(xsp);
                xs_sum = fmaf(rs, xss, xs_sum);
            }
            W_p0 += WORDS_BLK * BG; W_p1 += WORDS_BLK * BG; xp += X_PER_BLK * BG; xdp += H_PER_BLK * BG; xsp += H_PER_BLK * BG;
        }
    }
    if (c == 0) acc = fmaf(xs_sum, -AIT25V_CENTRE, acc);
    __shared__ float red[C_PER_BLK * BG][16];
    red[sub][row] = acc;
    __syncthreads();
    if (ksplit == 1) {
        if (sub == 0) {
            float s = red[0][row];
            #pragma unroll
            for (int i = 1; i < C_PER_BLK * BG; ++i) s += red[i][row];
            Y[slab * 16 + row] = s;
        }
        return;
    }
    if (sub == 0) {
        float s = red[0][row];
        #pragma unroll
        for (int i = 1; i < C_PER_BLK * BG; ++i) s += red[i][row];
        aitvl_sk::st_cg_f32(partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * 16u + row, s);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        if (sub == 0) {
            const float * pb = partials + (size_t) slab * (size_t) ksplit * 16u + row;
            float s = 0.0f;
            for (int k = 0; k < ksplit; ++k) s += aitvl_sk::ld_cg_f32(pb + (size_t) k * 16u);
            Y[slab * 16 + row] = s;
        }
    }
#endif
}

// Split-K IMMA kernel (N_TILES in {1, 2}, L2-coherent partials, self-resetting acq_rel lock).
template <int RING_K, int N_TILES, int N_WARPS>
static __global__ void __launch_bounds__(N_WARPS * 32, 4) k_ait25v_mma_sk(
        const uint8_t * __restrict__ W_raw, const uint32_t * __restrict__ Xq_T,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N_TOK, int K, int64_t ldy, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_PAD     = N_TILES * 8;
    constexpr int W_PER_BLK = (RING_K == 512) ? 4 : 2;
    constexpr int WORDS_ROW = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = WORDS_ROW * 16;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_U32_BLK = (RING_K == 512) ? 128 : 64;
    constexpr int BG        = N_WARPS / W_PER_BLK;

    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane & 15, sub = lane >> 4, g = lane >> 2, k4 = lane & 3;
    const int n_blk = K / RING_K, w_loc = warp & (W_PER_BLK - 1), bg = warp / W_PER_BLK;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const int c_my = (w_loc << 1) | sub;
    const int wi   = (c_my == 0) ? (WORDS_ROW - 1) : (5 * c_my - 1);
    const int h    = (RING_K == 512) ? (w_loc >> 1) : 0;

    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS_BLK * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W  = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const half * Scales = reinterpret_cast<const half     *>(W_raw + (size_t) slab * slab_b + pay_b);
    const int row0 = slab * 16 + g;
    (void) row0;

    __shared__ __align__(16) uint32_t s_a[N_WARPS][2][16 * 20];
    uint32_t * const dst = s_a[warp][sub] + row * 20;
    const uint32_t * const sa0 = s_a[warp][0] + g * 20 + k4;
    const uint32_t * const sa1 = s_a[warp][1] + g * 20 + k4;
    const int start_blk = b0 + bg;
    const uint32_t * xp0 = Xq_T + (size_t) (start_blk * X_U32_BLK + (w_loc * 2 + 0) * 16 + k4) * N_PAD + g;
    const uint32_t * xp1 = Xq_T + (size_t) (start_blk * X_U32_BLK + (w_loc * 2 + 1) * 16 + k4) * N_PAD + g;
    const float * xdp    = Xd + (start_blk * H_PER_BLK + h) * N_PAD;
    const float * xsp    = Xs + (start_blk * H_PER_BLK) * N_PAD;
    const half  * sc0    = Scales + (size_t) g * n_seg;
    const half  * sc1    = Scales + (size_t) (g + 8) * n_seg;
    const uint32_t * W_p0 = W + (size_t) start_blk * WORDS_BLK + wi * 16 + row;
    const uint32_t * W_p1 = W + (size_t) start_blk * WORDS_BLK + (5 * c_my) * 16 + row;

    float acc0[4] = { 0.f, 0.f, 0.f, 0.f };
    float acc1[4] = { 0.f, 0.f, 0.f, 0.f };

    for (int blk = start_blk; blk < b1; blk += BG) {
        const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
        const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
        *reinterpret_cast<uint4 *>(dst +  0) = make_uint4(ih4_q4(STJ( 0),STJ( 1)), ih4_q4(STJ( 2),STJ( 3)), ih4_q4(STJ( 4),STJ( 5)), ih4_q4(STJ( 6),STJ( 7)));
        *reinterpret_cast<uint4 *>(dst +  4) = make_uint4(ih4_q4(STJ( 8),STJ( 9)), ih4_q4(STJ(10),STJ(11)), ih4_q4(STJ(12),STJ(13)), ih4_q4(STJ(14),STJ(15)));
        *reinterpret_cast<uint4 *>(dst +  8) = make_uint4(ih4_q4(STJ(16),STJ(17)), ih4_q4(STJ(18),STJ(19)), ih4_q4(STJ(20),STJ(21)), ih4_q4(STJ(22),STJ(23)));
        *reinterpret_cast<uint4 *>(dst + 12) = make_uint4(ih4_q4(STJ(24),STJ(25)), ih4_q4(STJ(26),STJ(27)), ih4_q4(STJ(28),STJ(29)), ih4_q4(STJ(30),STJ(31)));
        __syncwarp();
        const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
        const float rs0 = __half2float(__ldg(sc0 + seg)), rs1 = __half2float(__ldg(sc1 + seg));
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int noff = nt * 8;
            int cc[4] = { 0, 0, 0, 0 };
            { uint32_t aa[4] = { sa0[0], sa0[160], sa0[4], sa0[164] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp0 + 0 * N_PAD + noff), __ldg(xp0 + 4 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa0[8], sa0[168], sa0[12], sa0[172] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp0 + 8 * N_PAD + noff), __ldg(xp0 + 12 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa1[0], sa1[160], sa1[4], sa1[164] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp1 + 0 * N_PAD + noff), __ldg(xp1 + 4 * N_PAD + noff)); }
            { uint32_t aa[4] = { sa1[8], sa1[168], sa1[12], sa1[172] }; mma_m16n8k32_u8s8(cc, aa, __ldg(xp1 + 8 * N_PAD + noff), __ldg(xp1 + 12 * N_PAD + noff)); }
            const int t0 = noff + 2 * k4, t1 = t0 + 1;
            float b0v = (float) cc[0] * __ldg(xdp + t0), b1v = (float) cc[1] * __ldg(xdp + t1);
            float b2v = (float) cc[2] * __ldg(xdp + t0), b3v = (float) cc[3] * __ldg(xdp + t1);
            if (w_loc == 0) {
                const float st0 = (RING_K == 512) ? (__ldg(xsp + t0) + __ldg(xsp + N_PAD + t0)) : __ldg(xsp + t0);
                const float st1 = (RING_K == 512) ? (__ldg(xsp + t1) + __ldg(xsp + N_PAD + t1)) : __ldg(xsp + t1);
                b0v = fmaf(st0, -AIT25V_CENTRE, b0v); b1v = fmaf(st1, -AIT25V_CENTRE, b1v);
                b2v = fmaf(st0, -AIT25V_CENTRE, b2v); b3v = fmaf(st1, -AIT25V_CENTRE, b3v);
            }
            float (&ac)[4] = (nt == 0) ? acc0 : acc1;
            ac[0] = fmaf(rs0, b0v, ac[0]); ac[1] = fmaf(rs0, b1v, ac[1]);
            ac[2] = fmaf(rs1, b2v, ac[2]); ac[3] = fmaf(rs1, b3v, ac[3]);
        }
        __syncwarp();
        W_p0 += WORDS_BLK * BG; W_p1 += WORDS_BLK * BG;
        xp0  += X_U32_BLK * N_PAD * BG; xp1 += X_U32_BLK * N_PAD * BG;
        xdp  += H_PER_BLK * N_PAD * BG; xsp += H_PER_BLK * N_PAD * BG;
    }

    constexpr size_t TILE_F = 16u * (size_t) N_PAD;
    float * k_base = partials + ((size_t) slab * (size_t) ksplit + (size_t) k_id) * TILE_F;
    __shared__ float red[N_WARPS][4][32];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        float (&ac)[4] = (nt == 0) ? acc0 : acc1;
        red[warp][0][lane] = ac[0]; red[warp][1][lane] = ac[1];
        red[warp][2][lane] = ac[2]; red[warp][3][lane] = ac[3];
        __syncthreads();
        if (warp == 0) {
            const int t0 = nt * 8 + 2 * k4, t1 = t0 + 1;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                s0 += red[w][0][lane]; s1 += red[w][1][lane];
                s2 += red[w][2][lane]; s3 += red[w][3][lane];
            }
            if (t0 < N_TOK) {
                aitvl_sk::st_cg_f32(k_base + t0 * 16 + g, s0);
                aitvl_sk::st_cg_f32(k_base + t0 * 16 + g + 8, s2);
            }
            if (t1 < N_TOK) {
                aitvl_sk::st_cg_f32(k_base + t1 * 16 + g, s1);
                aitvl_sk::st_cg_f32(k_base + t1 * 16 + g + 8, s3);
            }
        }
        __syncthreads();
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) slab * (size_t) ksplit * TILE_F;
        for (int f4 = tid; f4 < N_TOK * 4; f4 += N_WARPS * 32) {
            const int col = f4 >> 2, r0 = (f4 & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < ksplit; ++k) {
                const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * 16 + r0);
                sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
            }
            float * yp = Y + (size_t) col * ldy + slab * 16 + r0;
            yp[0] = sum.x; yp[1] = sum.y; yp[2] = sum.z; yp[3] = sum.w;
        }
    }
#endif
}
#undef STJ

} // namespace ait25v_kern

void ggml_cuda_ait25v_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const bool r512 = (K % 512 == 0);
    const int n_seg = ggml_ait25v_n_seg(K);
    const int n_blk = (int) (K / (r512 ? 512 : 256));
    const int64_t n_h256 = K >> 8;
    const int n_slabs = (int) (M >> 4);
    const size_t n_pad_max = (size_t) ((N + 15) & ~int64_t(15));
    const size_t base_xq_b = aitvl_pc::align256(n_pad_max * (size_t) K * 2u);
    const size_t base_xd_b = aitvl_pc::align256(n_pad_max * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const int fused_env = aitvl_sk::env_fused_prep_mode();

    if (N == 1) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_DUP_U32, 1, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int target_k = (n_slabs > 256) ? 3 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            if (r512) {
                ait25v_kern::k_ait25v_t1_sk<512, true><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K, n_seg);
            } else {
                ait25v_kern::k_ait25v_t1_sk<256, true><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K, n_seg);
            }
            return;
        }
        if (!pv.hit) {
            pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_DUP_U32, 1, K, X, stream);
        }
        uint8_t  * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256((size_t) K * 2u);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256((size_t) n_h256 * sizeof(float));
        uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
        float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
        float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            if (aitvl_sk::v0961_fast_enabled()) {
                ait25v_kern::k_prep_q8_1w_dup<<<dim3((unsigned) n_h256, 1), 32, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
            } else {
                ait25v_kern::k_prep_q8<true><<<dim3((unsigned) ((n_h256 + 3) / 4), 1), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K, 1, 1);
            }
        }
        if (ks > 1) {
            if (r512) ait25v_kern::k_ait25v_t1_sk<512, false><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K, n_seg);
            else      ait25v_kern::k_ait25v_t1_sk<256, false><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K, n_seg);
        } else {
            if (r512) ait25v_kern::k_ait25v_t1<512><<<n_slabs, 256, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K, n_seg);
            else      ait25v_kern::k_ait25v_t1<256><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) K, n_seg);
        }
        return;
    }

    // v0.9.6.1 fast N=2..16 IMMA path: natural Xq (coalesced prep + shared prep cache!), 5 KiB ring, TC-factored.
    if (N >= 2 && N <= 16 && aitvl_sk::v0961_fast_enabled()) {
        const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        uint8_t * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : aitvl_pc::align256((size_t) N * (size_t) K);
        const size_t xd_b = pv.from_cache ? pv.xd_b : aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
        int8_t * Xq = reinterpret_cast<int8_t *>(pb);
        float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
        float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            aitvl_sk::k_prep_h256_f32_q8_1w<<<dim3((unsigned) n_h256, (unsigned) N), 32, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
        }
        const int n_pad = (N <= 8) ? 8 : 16;
        const int target_k = (n_slabs <= 256) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (N <= 8) {
            if (r512) {
                static std::atomic<uint32_t> c512_1{0};
                aitvl_sk::set_l1_preserving_carveout(ait25v_kern::k_ait25v_imma_v2<512, 1>, 128, c512_1, stream);
                ait25v_kern::k_ait25v_imma_v2<512, 1><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            } else {
                static std::atomic<uint32_t> c256_1{0};
                aitvl_sk::set_l1_preserving_carveout(ait25v_kern::k_ait25v_imma_v2<256, 1>, 128, c256_1, stream);
                ait25v_kern::k_ait25v_imma_v2<256, 1><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            }
        } else {
            if (r512) {
                static std::atomic<uint32_t> c512_2{0};
                aitvl_sk::set_l1_preserving_carveout(ait25v_kern::k_ait25v_imma_v2<512, 2>, 128, c512_2, stream);
                ait25v_kern::k_ait25v_imma_v2<512, 2><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            } else {
                static std::atomic<uint32_t> c256_2{0};
                aitvl_sk::set_l1_preserving_carveout(ait25v_kern::k_ait25v_imma_v2<256, 2>, 128, c256_2, stream);
                ait25v_kern::k_ait25v_imma_v2<256, 2><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            }
        }
        return;
    }

    // Set max shared memory carveout once per device (outside capture) so 20-24 KB s_a fits 4 CTAs/SM.
    {
        int dev_c = 0;
        if (cudaGetDevice(&dev_c) == cudaSuccess && dev_c >= 0 && dev_c < GGML_CUDA_MAX_DEVICES) {
            static std::atomic<bool> carved[GGML_CUDA_MAX_DEVICES];
            if (!carved[dev_c].load(std::memory_order_relaxed)) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
                    const cudaError_t e0 = cudaFuncSetAttribute(ait25v_kern::k_ait25v_mma<512, 1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    const cudaError_t e1 = cudaFuncSetAttribute(ait25v_kern::k_ait25v_mma<512, 2, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    const cudaError_t e2 = cudaFuncSetAttribute(ait25v_kern::k_ait25v_mma_sk<512, 1, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    const cudaError_t e3 = cudaFuncSetAttribute(ait25v_kern::k_ait25v_mma_sk<512, 2, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    if (e0 == cudaSuccess && e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                        carved[dev_c].store(true, std::memory_order_relaxed);
                    }
                }
            }
        }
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
            ait25v_kern::k_prep_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), 8), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, (int) N, 8);
        }
        const int target_k = (n_slabs >= 128) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 8, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (ks > 1) {
            if (r512) ait25v_kern::k_ait25v_mma_sk<512, 1, 8><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            else      ait25v_kern::k_ait25v_mma_sk<256, 1, 4><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
        } else {
            if (r512) ait25v_kern::k_ait25v_mma<512, 1, 8><<<n_slabs, 256, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            else      ait25v_kern::k_ait25v_mma<256, 1, 4><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy, n_seg);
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
            ait25v_kern::k_prep_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), 16), 128, 0, stream>>>(
                X, Xq, Xd, Xs, (int) K, (int) N, 16);
        }
        const int target_k = (n_slabs > 256) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 16, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (ks > 1) {
            if (r512) ait25v_kern::k_ait25v_mma_sk<512, 2, 8><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            else      ait25v_kern::k_ait25v_mma_sk<256, 2, 4><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
        } else {
            if (r512) ait25v_kern::k_ait25v_mma<512, 2, 8><<<n_slabs, 256, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy, n_seg);
            else      ait25v_kern::k_ait25v_mma<256, 2, 4><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy, n_seg);
        }
        return;
    }

    // N > 16: chunked LAYOUT_TRANS_16 (enables prep cache across N <= 512).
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
        if (!pv.hit) {
            ait25v_kern::k_prep_q8<false><<<dim3((unsigned) ((n_h256 + 3) / 4), 16), 128, 0, stream>>>(
                X + n0 * K, Xq, Xd, Xs, (int) K, nc, 16);
        }
        float * Y_c = Y + n0 * ldy;
        if (r512) ait25v_kern::k_ait25v_mma<512, 2, 8><<<n_slabs, 256, 0, stream>>>(W, Xq, Xd, Xs, Y_c, (int) M, nc, (int) K, ldy, n_seg);
        else      ait25v_kern::k_ait25v_mma<256, 2, 4><<<n_slabs, 128, 0, stream>>>(W, Xq, Xd, Xs, Y_c, (int) M, nc, (int) K, ldy, n_seg);
    }
}

void ggml_cuda_ait25v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait25v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

namespace ait25v_kern {

#define AIT25V_SHIFT_BASE 21
#define STJ(j) shfr( \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w0:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==4?w4r:w5, \
    ((AIT25V_SHIFT_BASE+5*(j))>>5)==0?w1:((AIT25V_SHIFT_BASE+5*(j))>>5)==1?w2:((AIT25V_SHIFT_BASE+5*(j))>>5)==2?w3:((AIT25V_SHIFT_BASE+5*(j))>>5)==3?w4r:w5, \
    (AIT25V_SHIFT_BASE+5*(j))&31)

// Fused, CUDA-graph-safe MoE MUL_MAT_ID kernel for R=512 (K=4096) and R=256 (K=768).
template <int RING_K>
static __global__ void __launch_bounds__(RING_K == 512 ? 256 : 128, 4) k_ait25v_mmid(
        const uint8_t * __restrict__ W_base, const uint32_t * __restrict__ Xq_dup_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int n_seg, int64_t n_expert, size_t exp_bytes,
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
    constexpr int C_PER_BLK = (RING_K == 512) ? 8 : 4;
    constexpr int WORDS_ROW = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = WORDS_ROW * 16;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_PER_BLK = (RING_K == 512) ? 256 : 128;
    constexpr int BG        = 2;

    const int n_h256 = K >> 8;
    const int64_t x_row = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const uint8_t  * W_raw  = W_base      + (size_t) ex * exp_bytes;
    const uint32_t * Xq_dup = Xq_dup_base + (size_t) x_row * (size_t) (K >> 1);
    const float    * Xd     = Xd_base     + x_row * n_h256;
    const float    * Xs     = Xs_base     + x_row * n_h256;

    const int tid = threadIdx.x, row = tid & 15, sub = tid >> 4;
    const int c = sub & (C_PER_BLK - 1), bg = sub / C_PER_BLK;
    const int n_blk = K / RING_K;
    const size_t pay_b  = (size_t) n_blk * (size_t) WORDS_BLK * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W  = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const half * Scales = reinterpret_cast<const half     *>(W_raw + (size_t) slab * slab_b + pay_b);
    const int wi = (c == 0) ? (WORDS_ROW - 1) : (5 * c - 1);
    const int h  = (RING_K == 512) ? (c >> 2) : 0;

    const uint32_t * W_p0 = W + (size_t) bg * WORDS_BLK + wi * 16 + row;
    const uint32_t * W_p1 = W + (size_t) bg * WORDS_BLK + (5 * c) * 16 + row;
    const uint32_t * xp   = Xq_dup + (bg * X_PER_BLK + c * 32);
    const float * xdp     = Xd + (bg * H_PER_BLK + h);
    const float * xsp     = Xs + (bg * H_PER_BLK);
    const half  * scp     = Scales + (size_t) row * n_seg;

    float acc = 0.0f, xs_sum = 0.0f;
    for (int blk = bg; blk < n_blk; blk += BG) {
        const uint32_t w0 = ld_cs(W_p0), w1 = ld_cs(W_p1 + 0), w2 = ld_cs(W_p1 + 16);
        const uint32_t w3 = ld_cs(W_p1 + 32), w4r = ld_cs(W_p1 + 48), w5 = ld_cs(W_p1 + 64);
        int dp0 = 0, dp1 = 0;
        auto sf = [&](uint32_t st, uint32_t x, int & dp) { dp = dp4a_u8s8(ih4_s4(st), x, dp); };
        uint4 x0 = __ldg(reinterpret_cast<const uint4 *>(xp + 0)),  x1 = __ldg(reinterpret_cast<const uint4 *>(xp + 4));
        sf(STJ(0),x0.x,dp0); sf(STJ(1),x0.y,dp1); sf(STJ(2),x0.z,dp0); sf(STJ(3),x0.w,dp1);
        sf(STJ(4),x1.x,dp0); sf(STJ(5),x1.y,dp1); sf(STJ(6),x1.z,dp0); sf(STJ(7),x1.w,dp1);
        uint4 x2 = __ldg(reinterpret_cast<const uint4 *>(xp + 8)),  x3 = __ldg(reinterpret_cast<const uint4 *>(xp + 12));
        sf(STJ(8),x2.x,dp0); sf(STJ(9),x2.y,dp1); sf(STJ(10),x2.z,dp0); sf(STJ(11),x2.w,dp1);
        sf(STJ(12),x3.x,dp0); sf(STJ(13),x3.y,dp1); sf(STJ(14),x3.z,dp0); sf(STJ(15),x3.w,dp1);
        uint4 x4 = __ldg(reinterpret_cast<const uint4 *>(xp + 16)), x5 = __ldg(reinterpret_cast<const uint4 *>(xp + 20));
        sf(STJ(16),x4.x,dp0); sf(STJ(17),x4.y,dp1); sf(STJ(18),x4.z,dp0); sf(STJ(19),x4.w,dp1);
        sf(STJ(20),x5.x,dp0); sf(STJ(21),x5.y,dp1); sf(STJ(22),x5.z,dp0); sf(STJ(23),x5.w,dp1);
        uint4 x6 = __ldg(reinterpret_cast<const uint4 *>(xp + 24)), x7 = __ldg(reinterpret_cast<const uint4 *>(xp + 28));
        sf(STJ(24),x6.x,dp0); sf(STJ(25),x6.y,dp1); sf(STJ(26),x6.z,dp0); sf(STJ(27),x6.w,dp1);
        sf(STJ(28),x7.x,dp0); sf(STJ(29),x7.y,dp1); sf(STJ(30),x7.z,dp0); sf(STJ(31),x7.w,dp1);
        const int seg = (RING_K == 512) ? (blk >> 2) : (blk >> 3);
        const float rs = __half2float(__ldg(scp + seg));
        acc = fmaf(rs * (float) (dp0 + dp1), __ldg(xdp), acc);
        if (c == 0) {
            const float xss = (RING_K == 512) ? (__ldg(xsp) + __ldg(xsp + 1)) : __ldg(xsp);
            xs_sum = fmaf(rs, xss, xs_sum);
        }
        W_p0 += WORDS_BLK * BG; W_p1 += WORDS_BLK * BG; xp += X_PER_BLK * BG; xdp += H_PER_BLK * BG; xsp += H_PER_BLK * BG;
    }
    if (c == 0) acc = fmaf(xs_sum, -AIT25V_CENTRE, acc);
    __shared__ float red[C_PER_BLK * BG][16];
    red[sub][row] = acc;
    __syncthreads();
    if (sub == 0) {
        float s_tot = red[0][row];
        #pragma unroll
        for (int i = 1; i < C_PER_BLK * BG; ++i) s_tot += red[i][row];
        Y_out[slab * 16 + row] = s_tot;
    }
#endif
}
#undef STJ
#undef AIT25V_SHIFT_BASE

} // namespace ait25v_kern

void ggml_cuda_ait25v_mul_mat_id_f32_ex(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && n_tok > 0 && n_used > 0 && ne11 > 0);
    const bool r512 = (K % 512 == 0);
    const int n_seg = ggml_ait25v_n_seg(K);
    const int64_t n_h256 = K >> 8;
    const int64_t n_x    = ne11 * n_tok;
    const size_t base_xq_b = aitvl_pc::align256((size_t) n_x * (size_t) K * 2u);
    const size_t base_xd_b = aitvl_pc::align256((size_t) n_x * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_xq_b + 2u * base_xd_b);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_DUP_U32, n_x, K, X, stream);
    uint8_t  * base = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    uint32_t * Xq   = reinterpret_cast<uint32_t *>(base);
    float    * Xd   = reinterpret_cast<float    *>(base + xq_b);
    float    * Xs   = reinterpret_cast<float    *>(base + xq_b + xd_b);

    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            ait25v_kern::k_prep_q8<true><<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq + (size_t) y0 * (size_t) (K >> 1), Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K, ny, ny);
        }
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait25v_kern::k_ait25v_mmid<512><<<g, 256, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_seg, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait25v_kern::k_ait25v_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_seg, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait25v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait25v_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
