// =================================================================================================
// GGML_TYPE_AIT25V2 (type 141, 2.502 bpw): Tail-Biting V=2, k=5 IH4_ALT Trellis (R=512 & R=256)
//   - L = 20 bits (S = 32,768), K_MULT = 0x9E3779B9u, q0 = b0+b2, q1 = b1+b3 in [0..60], centre=30.
//   - SOA-16 layout per 16-row slab: [n_blk * ((R/256)*1280) B][D_row: 16*f32] (row_size = 5K/16+4 B).
//   - N = 1:      0-SMEM 1-warp alt-dup prep [x0,x1,x0,x1] + coalesced SOA-16 zero-PRMT dp4a + Split-K.
//   - N = 2..16:  BARREL64 (4 slabs/CTA, 1 warp/slab, 4x Xq reuse, 0 CTA barriers in K-loop,
//                 8 SMEM loads + exact 4-word barrel shift + cp.async.cg.L2::evict_first + Split-K).
//   - MoE MMID:   fused CUDA-graph-safe direct SOA-16 zero-PRMT dp4a kernel (0 D2H syncs).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ait25v2_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d; asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh)); return d;
}
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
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
static __device__ __forceinline__ uint64_t l2_ef() {
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
static __device__ __forceinline__ uint32_t ld_nc_ef(const uint32_t * p, uint64_t pol) {
    uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol)); return v;
}
static __device__ __forceinline__ void cp_cg16_ef(uint32_t sm, const void * src, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "l"(pol) : "memory");
#endif
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

static __device__ __forceinline__ uint32_t ih4_d4(uint32_t st) {
    const uint32_t p = (st & AIT25V2_MASK) * AIT25V2_K_MULT;
    return p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
}
static __device__ __forceinline__ uint32_t ih4_alt_q4(uint32_t st0, uint32_t st1) {
    const uint32_t d0 = ih4_d4(st0), d1 = ih4_d4(st1);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}
#endif

static inline void set_carve_pct(const void * fn, int smem_b, int ctas, std::atomic<uint32_t> & cache, cudaStream_t stream) {
    (void) stream;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << dev;
    if (cache.load(std::memory_order_acquire) & bit) return;
    int pct = (smem_b * ctas * 100 + 131071) / 131072;
    if (pct < 1) pct = 1;
    if (pct > 100) pct = 100;
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    cache.fetch_or(bit, std::memory_order_release);
}

// 0-SMEM 1-warp H256 FP32 -> alt-dup [x0,x1,x0,x1] (for N=1/MMID zero-PRMT dp4a)
static __global__ void __launch_bounds__(32) k_prep_q8_1w_alt(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_alt,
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
    int sum_q = 0; uint32_t dup[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int q0 = max(-127, min(127, __float2int_rn(v[2 * p] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[2 * p + 1] * inv)));
        sum_q += q0 + q1;
        const uint32_t x01 = (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8);
        dup[p] = x01 | (x01 << 16);
    }
    *reinterpret_cast<uint4 *>(Xq_alt + (int64_t) blockIdx.y * (K >> 1) + (hb << 7) + (lane << 2)) =
        make_uint4(dup[0], dup[1], dup[2], dup[3]);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = dx; Xs[job] = (float) sum_q * dx; }
}

template <bool WRITE_ALT>
static __global__ void __launch_bounds__(128) k_prep_q8_4w(
        const float * __restrict__ X, uint32_t * __restrict__ Xq_out,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    __shared__ __align__(16) float sx[4][288];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n_h256 = K >> 8;
    const int hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8), job = (int64_t) blockIdx.y * n_h256 + hb;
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
    int sum_q = 0;
    if constexpr (WRITE_ALT) {
        uint32_t dup[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int q0 = max(-127, min(127, __float2int_rn(v[2 * p] * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v[2 * p + 1] * inv)));
            sum_q += q0 + q1;
            const uint32_t x01 = (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8);
            dup[p] = x01 | (x01 << 16);
        }
        *reinterpret_cast<uint4 *>(Xq_out + (int64_t) blockIdx.y * (K >> 1) + (hb << 7) + (lane << 2)) =
            make_uint4(dup[0], dup[1], dup[2], dup[3]);
    } else {
        uint32_t qv[2] = { 0u, 0u };
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int qi = max(-127, min(127, __float2int_rn(v[k] * inv))); sum_q += qi;
            qv[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) qi) << ((k & 3) << 3);
        }
        *reinterpret_cast<uint2 *>(reinterpret_cast<int8_t *>(Xq_out) + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = dx; Xs[job] = (float) sum_q * dx; }
}

// =================================================================================================
// N=1: Coalesced SOA-16 Zero-PRMT dp4a(ih4_d4(st), [x0,x1,x0,x1], dp) + Split-K (R=512 & R=256!)
// =================================================================================================
template <int RING_K>
static __global__ void __launch_bounds__(RING_K == 512 ? 256 : 128, 4) k_ait25v2_t1_soa_sk(
        const uint8_t * __restrict__ W_raw, const uint32_t * __restrict__ Xq_alt,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int C_PER_BLK = (RING_K == 512) ? 8 : 4;
    constexpr int RW        = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = RW * 16;
    constexpr int BLKB      = WORDS_BLK * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_PER_BLK = (RING_K == 512) ? 256 : 128;
    constexpr int N_SUB     = C_PER_BLK * 2;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    if (slab * 16 >= M) return;
    const int tid = threadIdx.x, row = tid & 15, sub = tid >> 4;
    const int c = sub & (C_PER_BLK - 1), bg = sub / C_PER_BLK;
    const int n_blk = K / RING_K;
    const int b0 = (n_blk * k_id) / ksplit + bg, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * BLKB, slab_b = pay_b + 64u;
    const uint32_t * W = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const int h = (RING_K == 512) ? (c >> 2) : 0;
    const int wb = 5 * c, ww = (wb + 5 == RW) ? 0 : (wb + 5);
    const uint64_t pol = l2_ef();

    float acc = 0.0f;
    for (int blk = b0; blk < b1; blk += 2) {
        const uint32_t * bp = W + (size_t) blk * WORDS_BLK + row;
        const uint32_t w0 = ld_nc_ef(bp + (wb + 0) * 16, pol);
        const uint32_t w1 = ld_nc_ef(bp + (wb + 1) * 16, pol);
        const uint32_t w2 = ld_nc_ef(bp + (wb + 2) * 16, pol);
        const uint32_t w3 = ld_nc_ef(bp + (wb + 3) * 16, pol);
        const uint32_t w4 = ld_nc_ef(bp + (wb + 4) * 16, pol);
        const uint32_t w5 = ld_nc_ef(bp + ww * 16, pol);
        const uint4 * xp = reinterpret_cast<const uint4 *>(Xq_alt + blk * X_PER_BLK + c * 32);
        const uint4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        const uint4 x4 = __ldg(xp + 4), x5 = __ldg(xp + 5), x6 = __ldg(xp + 6), x7 = __ldg(xp + 7);
        int dp0 = 0, dp1 = 0;
        auto sf = [&](uint32_t lo, uint32_t hi, uint32_t sh, uint32_t x, int & dp) {
            dp = dp4a_u8s8(ih4_d4(sh == 0 ? lo : shfr(lo, hi, sh)), x, dp);
        };
        sf(w0,w1, 0,x0.x,dp0); sf(w0,w1, 5,x0.y,dp1); sf(w0,w1,10,x0.z,dp0); sf(w0,w1,15,x0.w,dp1);
        sf(w0,w1,20,x1.x,dp0); sf(w0,w1,25,x1.y,dp1); sf(w0,w1,30,x1.z,dp0); sf(w1,w2, 3,x1.w,dp1);
        sf(w1,w2, 8,x2.x,dp0); sf(w1,w2,13,x2.y,dp1); sf(w1,w2,18,x2.z,dp0); sf(w1,w2,23,x2.w,dp1);
        sf(w1,w2,28,x3.x,dp0); sf(w2,w3, 1,x3.y,dp1); sf(w2,w3, 6,x3.z,dp0); sf(w2,w3,11,x3.w,dp1);
        sf(w2,w3,16,x4.x,dp0); sf(w2,w3,21,x4.y,dp1); sf(w2,w3,26,x4.z,dp0); sf(w2,w3,31,x4.w,dp1);
        sf(w3,w4, 4,x5.x,dp0); sf(w3,w4, 9,x5.y,dp1); sf(w3,w4,14,x5.z,dp0); sf(w3,w4,19,x5.w,dp1);
        sf(w3,w4,24,x6.x,dp0); sf(w3,w4,29,x6.y,dp1); sf(w4,w5, 2,x6.z,dp0); sf(w4,w5, 7,x6.w,dp1);
        sf(w4,w5,12,x7.x,dp0); sf(w4,w5,17,x7.y,dp1); sf(w4,w5,22,x7.z,dp0); sf(w4,w5,27,x7.w,dp1);
        const int h_idx = blk * H_PER_BLK + h;
        const float cc = ((c & 3) == 0) ? (__ldg(Xs + h_idx) * -AIT25V2_CENTRE) : 0.0f;
        acc += fmaf((float) (dp0 + dp1), __ldg(Xd + h_idx), cc);
    }
    __shared__ float red[N_SUB][16];
    red[sub][row] = acc;
    __syncthreads();
    const float * d_row = reinterpret_cast<const float *>(W_raw + (size_t) slab * slab_b + pay_b);
    if (ksplit == 1) {
        if (sub == 0) {
            float tot = red[0][row];
            #pragma unroll
            for (int s = 1; s < N_SUB; ++s) tot += red[s][row];
            Y[slab * 16 + row] = tot * __ldg(d_row + row);
        }
        return;
    }
    if (sub == 0) {
        float tot = red[0][row];
        #pragma unroll
        for (int s = 1; s < N_SUB; ++s) tot += red[s][row];
        aitvl_sk::st_cg_f32(partials + ((size_t) slab * ksplit + k_id) * 16u + row, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit) && sub == 0) {
        const float * pb = partials + (size_t) slab * ksplit * 16u + row;
        float tot = 0.0f;
        for (int kk = 0; kk < ksplit; ++kk) tot += aitvl_sk::ld_cg_f32(pb + (size_t) kk * 16u);
        Y[slab * 16 + row] = tot * __ldg(d_row + row);
    }
#endif
}

// =================================================================================================
// N=2..16 WINNER: BARREL64 (4 slabs/CTA, 1 warp/slab, 4x Xq reuse, 0 CTA barriers in K-loop!)
//   Exact 4-word contiguous barrel shift (8 SMEM loads/block, ZERO modulo, ZERO dynamic shifts!)
// =================================================================================================
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, 4) k_ait25v2_barrel64(
        const uint8_t * __restrict__ W_raw, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW        = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = RW * 16;
    constexpr int BLK_B     = WORDS_BLK * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int N_PAD     = NTILES * 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int slab = blockIdx.x * 4 + warp, k_id = blockIdx.z, ksplit = gridDim.z;
    const int n_slabs = M >> 4, n_blk = K / RING_K, n_h256 = K >> 8;
    const bool valid = (slab < n_slabs);
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
    const uint8_t * my_slab = valid ? (W_raw + (size_t) slab * slab_b) : W_raw;
    const uint64_t pol = l2_ef();

    __shared__ __align__(16) uint32_t s_w[4][2][WORDS_BLK];
    auto stage = [&](int buf, int blk) {
        if (!valid || blk >= b1) return;
        const uint32_t sm = (uint32_t) __cvta_generic_to_shared(&s_w[warp][buf][0]);
        const uint8_t * gp = my_slab + (size_t) blk * BLK_B;
        if constexpr (RING_K == 512) {
            #pragma unroll
            for (int i = 0; i < 5; ++i) cp_cg16_ef(sm + (i * 32 + lane) * 16u, gp + (i * 32 + lane) * 16u, pol);
        } else {
            cp_cg16_ef(sm + lane * 16u,        gp + lane * 16u, pol);
            cp_cg16_ef(sm + (lane + 32) * 16u, gp + (lane + 32) * 16u, pol);
            if (lane < 16) cp_cg16_ef(sm + (lane + 64) * 16u, gp + (lane + 64) * 16u, pol);
        }
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage(0, b0); cp_commit(); }
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>(); __syncwarp();
        if (blk + 1 < b1) { stage(buf ^ 1, blk + 1); cp_commit(); }
        if (valid) {
            const uint32_t * sb = s_w[warp][buf];
            #pragma unroll
            for (int h = 0; h < H_PER_BLK; ++h) {
                int c_q[NTILES][4];
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) c_q[nt][0] = c_q[nt][1] = c_q[nt][2] = c_q[nt][3] = 0;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gq = h * 8 + sub * 4 + t;
                    const int wb = (gq * 5) >> 1, is_odd = gq & 1;
                    const int w1 = wb + 1, w2 = wb + 2, w3 = (wb + 3 >= RW) ? (wb + 3 - RW) : (wb + 3);
                    uint32_t a0 = sb[wb * 16 + g],     a1 = sb[w1 * 16 + g],     a2 = sb[w2 * 16 + g],     a3 = sb[w3 * 16 + g];
                    uint32_t b0w = sb[wb * 16 + g + 8], b1w = sb[w1 * 16 + g + 8], b2w = sb[w2 * 16 + g + 8], b3w = sb[w3 * 16 + g + 8];
                    if (is_odd) {
                        a0  = shfr(a0,  a1,  16u); a1  = shfr(a1,  a2,  16u); a2  = shfr(a2,  a3,  16u);
                        b0w = shfr(b0w, b1w, 16u); b1w = shfr(b1w, b2w, 16u); b2w = shfr(b2w, b3w, 16u);
                    }
                    uint4 xlo[NTILES], xhi[NTILES];
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tok = nt * 8 + g;
                        if (tok < N) {
                            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok * K + blk * RING_K + gq * 32);
                            xlo[nt] = __ldg(xp); xhi[nt] = __ldg(xp + 1);
                        } else {
                            xlo[nt] = make_uint4(0u, 0u, 0u, 0u); xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t ua0, ua1, ub0, ub1;
                        if (j == 0) { ua0 = a0;              ua1 = shfr(a0, a1, 10u); ub0 = b0w;              ub1 = shfr(b0w, b1w, 10u); }
                        if (j == 1) { ua0 = shfr(a0, a1, 20u); ua1 = shfr(a0, a1, 30u); ub0 = shfr(b0w, b1w, 20u); ub1 = shfr(b0w, b1w, 30u); }
                        if (j == 2) { ua0 = shfr(a1, a2,  8u); ua1 = shfr(a1, a2, 18u); ub0 = shfr(b1w, b2w,  8u); ub1 = shfr(b1w, b2w, 18u); }
                        if (j == 3) { ua0 = shfr(a1, a2, 28u); ua1 = a2 >> 6;           ub0 = shfr(b1w, b2w, 28u); ub1 = b2w >> 6; }
                        const uint32_t qq[4] = {
                            ih4_alt_q4(ua0, ua0 >> 5), ih4_alt_q4(ub0, ub0 >> 5),
                            ih4_alt_q4(ua1, ua1 >> 5), ih4_alt_q4(ub1, ub1 >> 5)
                        };
                        #pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                            mma_u8s8(c_q[nt], qq, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                        }
                    }
                }
                const int h_idx = blk * H_PER_BLK + h;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                    if (c0 < N) {
                        const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                        const float xs0 = __ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * -AIT25V2_CENTRE;
                        acc[nt][0] += fmaf((float) c_q[nt][0], xd0, xs0);
                        acc[nt][2] += fmaf((float) c_q[nt][2], xd0, xs0);
                    }
                    if (c1 < N) {
                        const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                        const float xs1 = __ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * -AIT25V2_CENTRE;
                        acc[nt][1] += fmaf((float) c_q[nt][1], xd1, xs1);
                        acc[nt][3] += fmaf((float) c_q[nt][3], xd1, xs1);
                    }
                }
            }
        }
        buf ^= 1;
    }
    if (ksplit == 1) {
        if (!valid) return;
        const float d0 = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + g);
        const float d1 = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + g + 8);
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            if (c0 < N) { Y[(int64_t) c0 * ldy + slab * 16 + g] = acc[nt][0] * d0; Y[(int64_t) c0 * ldy + slab * 16 + g + 8] = acc[nt][2] * d1; }
            if (c1 < N) { Y[(int64_t) c1 * ldy + slab * 16 + g] = acc[nt][1] * d0; Y[(int64_t) c1 * ldy + slab * 16 + g + 8] = acc[nt][3] * d1; }
        }
        return;
    }
    if (valid) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            if (c0 < N) {
                aitvl_sk::st_cg_f32(partials + (((size_t) slab * ksplit + k_id) * N_PAD + c0) * 16u + g,     acc[nt][0]);
                aitvl_sk::st_cg_f32(partials + (((size_t) slab * ksplit + k_id) * N_PAD + c0) * 16u + g + 8, acc[nt][2]);
            }
            if (c1 < N) {
                aitvl_sk::st_cg_f32(partials + (((size_t) slab * ksplit + k_id) * N_PAD + c1) * 16u + g,     acc[nt][1]);
                aitvl_sk::st_cg_f32(partials + (((size_t) slab * ksplit + k_id) * N_PAD + c1) * 16u + g + 8, acc[nt][3]);
            }
        }
    }
    if (aitvl_sk::arrive_is_last(locks + blockIdx.x, (uint32_t) ksplit) && valid) {
        const float d0 = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + g);
        const float d1 = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + g + 8);
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            if (c0 < N) {
                float s0 = 0.0f, s2 = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) {
                    s0 += aitvl_sk::ld_cg_f32(partials + (((size_t) slab * ksplit + kk) * N_PAD + c0) * 16u + g);
                    s2 += aitvl_sk::ld_cg_f32(partials + (((size_t) slab * ksplit + kk) * N_PAD + c0) * 16u + g + 8);
                }
                Y[(int64_t) c0 * ldy + slab * 16 + g]     = s0 * d0;
                Y[(int64_t) c0 * ldy + slab * 16 + g + 8] = s2 * d1;
            }
            if (c1 < N) {
                float s1 = 0.0f, s3 = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) {
                    s1 += aitvl_sk::ld_cg_f32(partials + (((size_t) slab * ksplit + kk) * N_PAD + c1) * 16u + g);
                    s3 += aitvl_sk::ld_cg_f32(partials + (((size_t) slab * ksplit + kk) * N_PAD + c1) * 16u + g + 8);
                }
                Y[(int64_t) c1 * ldy + slab * 16 + g]     = s1 * d0;
                Y[(int64_t) c1 * ldy + slab * 16 + g + 8] = s3 * d1;
            }
        }
    }
#endif
}

// =================================================================================================
// Fused, CUDA-graph-safe MoE MUL_MAT_ID (0 D2H syncs, SOA-16 zero-PRMT dp4a!)
// =================================================================================================
template <int RING_K>
static __global__ void __launch_bounds__(RING_K == 512 ? 256 : 128, 4) k_ait25v2_mmid(
        const uint8_t * __restrict__ W_base, const uint32_t * __restrict__ Xq_alt_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;
    const int64_t s = (int64_t) blockIdx.y, tok = tok0 + (int64_t) blockIdx.z;
    float * Y_out = Y_base + tok * y_nb2_f + s * y_nb1_f;
    const int32_t ex = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= n_expert) {
        if (threadIdx.x < 16) Y_out[slab * 16 + threadIdx.x] = 0.0f;
        return;
    }
    constexpr int C_PER_BLK = (RING_K == 512) ? 8 : 4;
    constexpr int RW        = (RING_K == 512) ? 40 : 20;
    constexpr int WORDS_BLK = RW * 16;
    constexpr int BLKB      = WORDS_BLK * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int X_PER_BLK = (RING_K == 512) ? 256 : 128;
    constexpr int N_SUB     = C_PER_BLK * 2;
    const int n_h256 = K >> 8;
    const int64_t x_row = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const uint8_t  * W_raw  = W_base      + (size_t) ex * exp_bytes;
    const uint32_t * Xq_alt = Xq_alt_base + (size_t) x_row * (size_t) (K >> 1);
    const float    * Xd     = Xd_base     + x_row * n_h256;
    const float    * Xs     = Xs_base     + x_row * n_h256;
    const int tid = threadIdx.x, row = tid & 15, sub = tid >> 4;
    const int c = sub & (C_PER_BLK - 1), bg = sub / C_PER_BLK;
    const int n_blk = K / RING_K;
    const size_t pay_b = (size_t) n_blk * BLKB, slab_b = pay_b + 64u;
    const uint32_t * W = reinterpret_cast<const uint32_t *>(W_raw + (size_t) slab * slab_b);
    const int h = (RING_K == 512) ? (c >> 2) : 0;
    const int wb = 5 * c, ww = (wb + 5 == RW) ? 0 : (wb + 5);
    const uint64_t pol = l2_ef();

    float acc = 0.0f;
    for (int blk = bg; blk < n_blk; blk += 2) {
        const uint32_t * bp = W + (size_t) blk * WORDS_BLK + row;
        const uint32_t w0 = ld_nc_ef(bp + (wb + 0) * 16, pol);
        const uint32_t w1 = ld_nc_ef(bp + (wb + 1) * 16, pol);
        const uint32_t w2 = ld_nc_ef(bp + (wb + 2) * 16, pol);
        const uint32_t w3 = ld_nc_ef(bp + (wb + 3) * 16, pol);
        const uint32_t w4 = ld_nc_ef(bp + (wb + 4) * 16, pol);
        const uint32_t w5 = ld_nc_ef(bp + ww * 16, pol);
        const uint4 * xp = reinterpret_cast<const uint4 *>(Xq_alt + blk * X_PER_BLK + c * 32);
        const uint4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
        const uint4 x4 = __ldg(xp + 4), x5 = __ldg(xp + 5), x6 = __ldg(xp + 6), x7 = __ldg(xp + 7);
        int dp0 = 0, dp1 = 0;
        auto sf = [&](uint32_t lo, uint32_t hi, uint32_t sh, uint32_t x, int & dp) {
            dp = dp4a_u8s8(ih4_d4(sh == 0 ? lo : shfr(lo, hi, sh)), x, dp);
        };
        sf(w0,w1, 0,x0.x,dp0); sf(w0,w1, 5,x0.y,dp1); sf(w0,w1,10,x0.z,dp0); sf(w0,w1,15,x0.w,dp1);
        sf(w0,w1,20,x1.x,dp0); sf(w0,w1,25,x1.y,dp1); sf(w0,w1,30,x1.z,dp0); sf(w1,w2, 3,x1.w,dp1);
        sf(w1,w2, 8,x2.x,dp0); sf(w1,w2,13,x2.y,dp1); sf(w1,w2,18,x2.z,dp0); sf(w1,w2,23,x2.w,dp1);
        sf(w1,w2,28,x3.x,dp0); sf(w2,w3, 1,x3.y,dp1); sf(w2,w3, 6,x3.z,dp0); sf(w2,w3,11,x3.w,dp1);
        sf(w2,w3,16,x4.x,dp0); sf(w2,w3,21,x4.y,dp1); sf(w2,w3,26,x4.z,dp0); sf(w2,w3,31,x4.w,dp1);
        sf(w3,w4, 4,x5.x,dp0); sf(w3,w4, 9,x5.y,dp1); sf(w3,w4,14,x5.z,dp0); sf(w3,w4,19,x5.w,dp1);
        sf(w3,w4,24,x6.x,dp0); sf(w3,w4,29,x6.y,dp1); sf(w4,w5, 2,x6.z,dp0); sf(w4,w5, 7,x6.w,dp1);
        sf(w4,w5,12,x7.x,dp0); sf(w4,w5,17,x7.y,dp1); sf(w4,w5,22,x7.z,dp0); sf(w4,w5,27,x7.w,dp1);
        const int h_idx = blk * H_PER_BLK + h;
        const float cc = ((c & 3) == 0) ? (__ldg(Xs + h_idx) * -AIT25V2_CENTRE) : 0.0f;
        acc += fmaf((float) (dp0 + dp1), __ldg(Xd + h_idx), cc);
    }
    __shared__ float red[N_SUB][16];
    red[sub][row] = acc;
    __syncthreads();
    if (sub == 0) {
        float tot = red[0][row];
        #pragma unroll
        for (int s_i = 1; s_i < N_SUB; ++s_i) tot += red[s_i][row];
        Y_out[slab * 16 + row] = tot * __ldg(reinterpret_cast<const float *>(W_raw + (size_t) slab * slab_b + pay_b) + row);
    }
#endif
}

} // namespace ait25v2_kern

void ggml_cuda_ait25v2_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const bool r512 = (K % 512 == 0);
    const int n_blk = (int) (K / (r512 ? 512 : 256));
    const int64_t n_h256 = K >> 8;
    const int n_slabs = (int) (M >> 4);
    const bool use_alt = (N == 1);
    const size_t xq_mult = use_alt ? 2u : 1u;
    const size_t base_xq_b = aitvl_pc::align256((size_t) N * (size_t) K * xq_mult);
    const size_t base_xd_b = aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const auto layout = use_alt ? aitvl_pc::LAYOUT_DUP_ALT : aitvl_pc::LAYOUT_NATURAL;
    const auto pv = aitvl_pc::acquire(cache_key, layout, N, K, X, stream);
    uint8_t * pb = pv.from_cache ? pv.base : scr_base;
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    uint32_t * Xq = reinterpret_cast<uint32_t *>(pb);
    float    * Xd = reinterpret_cast<float    *>(pb + xq_b);
    float    * Xs = reinterpret_cast<float    *>(pb + xq_b + xd_b);
    if (!pv.hit) {
        if (use_alt) {
            ait25v2_kern::k_prep_q8_1w_alt<<<dim3((unsigned) n_h256, 1), 32, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
        } else {
            for (int64_t y0 = 0; y0 < N; y0 += 65535) {
                const int ny = (int) std::min<int64_t>(65535, N - y0);
                ait25v2_kern::k_prep_q8_4w<false><<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                    X + y0 * K, reinterpret_cast<uint32_t *>(reinterpret_cast<int8_t *>(Xq) + y0 * K),
                    Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            }
        }
    }

    if (N == 1) {
        const int target_k = (n_slabs >= 384 && n_blk >= 32) ? 2 : 1;
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (r512) ait25v2_kern::k_ait25v2_t1_soa_sk<512><<<dim3(n_slabs, 1, ks), 256, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        else      ait25v2_kern::k_ait25v2_t1_soa_sk<256><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        return;
    }

    const int n_cta_m = (n_slabs + 3) / 4;
    if (N <= 16) {
        const int n_pad = (N <= 8) ? 8 : 16;
        const int target_k = (n_slabs >= 256 && n_blk >= 24) ? ((N >= 9) ? 6 : 3) : ((n_slabs >= 128 && n_blk >= 16) ? 3 : 1);
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        static std::atomic<uint32_t> c512_1{0}, c256_1{0}, c512_2{0}, c256_2{0};
        const int8_t * Xqb = reinterpret_cast<const int8_t *>(Xq);
        if (N <= 8) {
            if (r512) {
                ait25v2_kern::set_carve_pct((const void *) ait25v2_kern::k_ait25v2_barrel64<512, 1>, 20480, 4, c512_1, stream);
                ait25v2_kern::k_ait25v2_barrel64<512, 1><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xqb, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait25v2_kern::set_carve_pct((const void *) ait25v2_kern::k_ait25v2_barrel64<256, 1>, 10240, 4, c256_1, stream);
                ait25v2_kern::k_ait25v2_barrel64<256, 1><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xqb, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            if (r512) {
                ait25v2_kern::set_carve_pct((const void *) ait25v2_kern::k_ait25v2_barrel64<512, 2>, 20480, 4, c512_2, stream);
                ait25v2_kern::k_ait25v2_barrel64<512, 2><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xqb, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait25v2_kern::set_carve_pct((const void *) ait25v2_kern::k_ait25v2_barrel64<256, 2>, 10240, 4, c256_2, stream);
                ait25v2_kern::k_ait25v2_barrel64<256, 2><<<dim3(n_cta_m, 1, ks), 128, 0, stream>>>(W, Xqb, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        }
        return;
    }

    const int8_t * Xqb = reinterpret_cast<const int8_t *>(Xq);
    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xqb + n0 * K;
        const float  * Xd_c = Xd  + n0 * n_h256;
        const float  * Xs_c = Xs  + n0 * n_h256;
        float        * Y_c  = Y   + n0 * ldy;
        if (nc <= 8) {
            if (r512) ait25v2_kern::k_ait25v2_barrel64<512, 1><<<dim3(n_cta_m, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait25v2_kern::k_ait25v2_barrel64<256, 1><<<dim3(n_cta_m, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            if (r512) ait25v2_kern::k_ait25v2_barrel64<512, 2><<<dim3(n_cta_m, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait25v2_kern::k_ait25v2_barrel64<256, 2><<<dim3(n_cta_m, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait25v2_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait25v2_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait25v2_mul_mat_id_f32_ex(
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
    const size_t base_xq_b = aitvl_pc::align256((size_t) n_x * (size_t) K * 2u);
    const size_t base_xd_b = aitvl_pc::align256((size_t) n_x * (size_t) n_h256 * sizeof(float));
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_xq_b + 2u * base_xd_b);

    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_DUP_ALT, n_x, K, X, stream);
    uint8_t * base = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    uint32_t * Xq_alt = reinterpret_cast<uint32_t *>(base);
    float    * Xd     = reinterpret_cast<float    *>(base + xq_b);
    float    * Xs     = reinterpret_cast<float    *>(base + xq_b + xd_b);
    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            ait25v2_kern::k_prep_q8_4w<true><<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq_alt + y0 * (K >> 1), Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
        }
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait25v2_kern::k_ait25v2_mmid<512><<<g, 256, 0, stream>>>(
                W, Xq_alt, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait25v2_kern::k_ait25v2_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq_alt, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait25v2_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait25v2_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
