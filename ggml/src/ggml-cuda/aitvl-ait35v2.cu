// =================================================================================================
// GGML_TYPE_AIT35V2 (type 140, 3.502 bpw): Exact V=2, k=7 IH8 [0..120] trellis
//   - R = 512 (56 u32/row, 3,584 B/blk) or R = 256 (28 u32/row, 1,792 B/blk).
//   - L = 20 bits (S = 8,192), zero LUT, zero phase table, 5 ops/wt.
//   - Tail: 16 x f32 row scales (64 B).
//   - N = 1: zero-SMEM direct __ldg() dp4a + Split-K (0 __syncthreads in K loop).
//   - N = 4, 8, 16: double-buffered cp.async SMEM m16n8k32 u8xs8 IMMA + Split-K (0 spills).
//   - MoE MUL_MAT_ID: fused CUDA-graph-safe direct __ldg() kernel (0 D2H syncs).
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ait35v2_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d; asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh)); return d;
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
static __device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ void cp_cg16_ef(uint32_t sm, const void * src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "l"(pol) : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

static __device__ __forceinline__ uint32_t ih8_u32(uint32_t p) {
    const uint32_t sn = p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
    return (uint32_t) dp4a_u8s8(sn, 0x01010101u, 0);
}

static __device__ __forceinline__ uint32_t dq4_35v2(uint32_t f) {
    const uint32_t s0 = f & AIT35V2_MASK;
    const uint32_t s1 = (f >> 7) & AIT35V2_MASK;
    const uint32_t q0 = ih8_u32(s0 * AIT35V2_KA);
    const uint32_t q1 = ih8_u32(s0 * AIT35V2_KB);
    const uint32_t q2 = ih8_u32(s1 * AIT35V2_KA);
    const uint32_t q3 = ih8_u32(s1 * AIT35V2_KB);
    return prmt_u32(prmt_u32(q0, q1, 0x0040u), prmt_u32(q2, q3, 0x0040u), 0x5410u);
}

static __device__ __forceinline__ int dot_64_35v2(
        uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
        uint32_t u4, uint32_t u5, uint32_t u6, uint32_t u7,
        uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
    int dp = 0;
    dp = dp4a_u8s8(dq4_35v2(u0),                x0.x, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u0, u1, 14u)), x0.y, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u0, u1, 28u)), x0.z, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u1, u2, 10u)), x0.w, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u1, u2, 24u)), x1.x, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u2, u3,  6u)), x1.y, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u2, u3, 20u)), x1.z, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u3, u4,  2u)), x1.w, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u3, u4, 16u)), x2.x, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u3, u4, 30u)), x2.y, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u4, u5, 12u)), x2.z, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u4, u5, 26u)), x2.w, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u5, u6,  8u)), x3.x, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u5, u6, 22u)), x3.y, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u6, u7,  4u)), x3.z, dp);
    dp = dp4a_u8s8(dq4_35v2(shfr(u6, u7, 18u)), x3.w, dp);
    return dp;
}

template <int RING_K>
static __device__ __forceinline__ void stage_blk_35v2(uint32_t sm_base, const uint8_t * src, int tid, uint64_t pol) {
    if constexpr (RING_K == 512) {
        cp_cg16_ef(sm_base + tid * 16u, src + tid * 16, pol);
        if (tid < 96) cp_cg16_ef(sm_base + (tid + 128) * 16u, src + (tid + 128) * 16, pol);
    } else {
        if (tid < 112) cp_cg16_ef(sm_base + tid * 16u, src + tid * 16, pol);
    }
}
#endif

// Smallest SMEM carveout preserving max CTAs/SM so the remainder serves as L1 cache for __ldg.
template <typename KernelT>
static inline void set_l1_preserving_carveout(KernelT kern, int threads, std::atomic<uint32_t> & done_mask, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << (unsigned) dev;
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    const void * fn = reinterpret_cast<const void *>(kern);
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    cudaFuncAttributes attr{};
    int ctas_max = 0, smem_sm = 0, reserved = 0;
    if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, kern, threads, 0) == cudaSuccess &&
            cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess) {
        const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + (int64_t) reserved);
        if (smem_sm > 0 && need < smem_sm) {
            const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
            int ctas = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, threads, 0) == cudaSuccess && ctas < ctas_max) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
            }
        }
    }
    done_mask.fetch_or(bit, std::memory_order_release);
}

// 0-SMEM 1-warp-per-CTA H256 FP32 -> INT8 prep for N <= 2 (saturates 56-78 SMs on K=14336..19968).
static __global__ void __launch_bounds__(32) k_prep_q8_1w(
        const float * __restrict__ X, int8_t * __restrict__ Xq,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    const int lane = threadIdx.x, n_h256 = K >> 8, hb = blockIdx.x;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8);
    const int64_t job = (int64_t) blockIdx.y * n_h256 + hb;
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

// ZERO-SMEM Direct __ldg() N=1 GEMV + Split-K (0 __syncthreads in K loop!)
template <int RING_K>
static __global__ void __launch_bounds__(128, 6) k_ait35v2_t1_direct_sk(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW = (RING_K == 512) ? 56 : 28;
    constexpr int BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    if (slab * 16 >= M) return;
    const int n_blk = K / RING_K;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t pay_b = (size_t) n_blk * BLKB;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;

    if constexpr (RING_K == 512) {
        const int r_row = warp * 4 + (lane >> 3);
        const int sub = lane & 7;
        const int h256_s = sub >> 2;
        const bool charge_c = ((sub & 3) == 0);
        const int col_base = sub * 64;
        const int wb = sub * 7;
        const int ww = (wb + 7 == RW) ? 0 : (wb + 7);
        float acc = 0.0f;
        for (int blk = b0; blk < b1; ++blk) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (blk << 9) + col_base);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            const int h_idx = (blk << 1) + h256_s;
            const float xd = __ldg(Xd + h_idx);
            const float cc = charge_c ? (__ldg(Xs + h_idx) * NEG_C) : 0.0f;
            const uint32_t * rw = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLKB + (size_t) r_row * RW * 4);
            // Plain __ldg() preserves L1 coalescing across each lane's 8 contiguous scalar u32 reads (stride 28 B).
            const uint32_t u0 = __ldg(rw + wb + 0), u1 = __ldg(rw + wb + 1), u2 = __ldg(rw + wb + 2), u3 = __ldg(rw + wb + 3);
            const uint32_t u4 = __ldg(rw + wb + 4), u5 = __ldg(rw + wb + 5), u6 = __ldg(rw + wb + 6);
            const uint32_t u7 = __ldg(rw + ww);
            acc += fmaf((float) dot_64_35v2(u0, u1, u2, u3, u4, u5, u6, u7, x0, x1, x2, x3), xd, cc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        float d_val = 0.0f;
        if (sub == 0) d_val = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + r_row);
        if (ksplit == 1) {
            if (sub == 0) Y[slab * 16 + r_row] = acc * d_val;
            return;
        }
        if (sub == 0) aitvl_sk::st_cg_f32(partials + ((size_t) slab * ksplit + k_id) * 16u + r_row, acc);
        if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
            if (sub == 0) {
                const float * pb = partials + (size_t) slab * ksplit * 16u + r_row;
                float tot = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) tot += aitvl_sk::ld_cg_f32(pb + (size_t) kk * 16u);
                Y[slab * 16 + r_row] = tot * d_val;
            }
        }
    } else {
        const int r_row = (warp & 1) * 8 + (lane >> 2);
        const int sub = lane & 3;
        const bool charge_c = (sub == 0);
        const int col_base = sub * 64;
        const int wb = sub * 7;
        const int ww = (wb + 7 == RW) ? 0 : (wb + 7);
        float acc = 0.0f;
        for (int blk = b0 + (warp >> 1); blk < b1; blk += 2) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (blk << 8) + col_base);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            const float xd = __ldg(Xd + blk);
            const float cc = charge_c ? (__ldg(Xs + blk) * NEG_C) : 0.0f;
            const uint32_t * rw = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLKB + (size_t) r_row * RW * 4);
            const uint32_t u0 = __ldg(rw + wb + 0), u1 = __ldg(rw + wb + 1), u2 = __ldg(rw + wb + 2), u3 = __ldg(rw + wb + 3);
            const uint32_t u4 = __ldg(rw + wb + 4), u5 = __ldg(rw + wb + 5), u6 = __ldg(rw + wb + 6);
            const uint32_t u7 = __ldg(rw + ww);
            acc += fmaf((float) dot_64_35v2(u0, u1, u2, u3, u4, u5, u6, u7, x0, x1, x2, x3), xd, cc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        __shared__ float s_red[2][16];
        if (sub == 0) s_red[warp >> 1][r_row] = acc;
        __syncthreads();
        if (warp < 2 && sub == 0) {
            const float tot = s_red[0][r_row] + s_red[1][r_row];
            const float d_val = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + r_row);
            if (ksplit == 1) {
                Y[slab * 16 + r_row] = tot * d_val;
            } else {
                aitvl_sk::st_cg_f32(partials + ((size_t) slab * ksplit + k_id) * 16u + r_row, tot);
            }
        }
        if (ksplit > 1 && aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
            if (warp < 2 && sub == 0) {
                const float d_val = __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + r_row);
                const float * pb = partials + (size_t) slab * ksplit * 16u + r_row;
                float tot = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) tot += aitvl_sk::ld_cg_f32(pb + (size_t) kk * 16u);
                Y[slab * 16 + r_row] = tot * d_val;
            }
        }
    }
#endif
}

// Double-buffered cp.async SMEM IMMA + Split-K (NTILES in {1, 2}, R in {256, 512})
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, 4) k_ait35v2_imma_sk(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int RW = (RING_K == 512) ? 56 : 28;
    constexpr int BLKB = 16 * RW * 4;
    constexpr int H_PER_BLK = (RING_K == 512) ? 2 : 1;
    constexpr int N_PAD = NTILES * 8;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    if (slab * 16 >= M) return;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const size_t pay_b = (size_t) n_blk * BLKB;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;
    const float * d_row = reinterpret_cast<const float *>(my_slab + pay_b);

    __shared__ __align__(16) uint32_t s_blk[2][16][RW];
    constexpr int RED_B = 4 * N_PAD * 16 * (int) sizeof(float);
    constexpr int STAGE_B = 2 * 16 * RW * (int) sizeof(uint32_t);
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    const int w_loc = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const int wb = w_loc * 14 + ((t * 7) >> 1);
    const int w4 = (wb + 4 >= RW) ? (wb + 4 - RW) : (wb + 4);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w = (RING_K == 512) ? (w_loc & 1) : w_loc;

    const uint64_t l2_pol = l2_evict_first_pol();
    if (b0 < b1) { stage_blk_35v2<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[0][0][0]), my_slab + (size_t) b0 * BLKB, tid, l2_pol); cp_commit(); }
    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    for (int blk = b0; blk < b1; ++blk) {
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
        if (blk + 1 < b1) {
            stage_blk_35v2<RING_K>((uint32_t) __cvta_generic_to_shared(&s_blk[buf ^ 1][0][0]), my_slab + (size_t) (blk + 1) * BLKB, tid, l2_pol);
            cp_commit();
        }
        if (active) {
            const uint32_t * r0 = s_blk[buf][g], * r1 = s_blk[buf][g + 8];
            const uint32_t a0=r0[wb], b0w=r0[wb+1], c0=r0[wb+2], d0=r0[wb+3], e0=r0[w4];
            const uint32_t u0_0=shfr(a0,b0w,sh0), u1_0=shfr(b0w,c0,sh0), u2_0=shfr(c0,d0,sh0), u3_0=shfr(d0,e0,sh0);
            const uint32_t a1=r1[wb], b1w=r1[wb+1], c1=r1[wb+2], d1=r1[wb+3], e1=r1[w4];
            const uint32_t u0_1=shfr(a1,b1w,sh0), u1_1=shfr(b1w,c1,sh0), u2_1=shfr(c1,d1,sh0), u3_1=shfr(d1,e1,sh0);
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            uint32_t fa[4];
            fa[0]=dq4_35v2(u0_0);                fa[2]=dq4_35v2(shfr(u0_0,u1_0,14u));
            fa[1]=dq4_35v2(u0_1);                fa[3]=dq4_35v2(shfr(u0_1,u1_1,14u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_lo[nt].x, xb_lo[nt].y);
            fa[0]=dq4_35v2(shfr(u0_0,u1_0,28u)); fa[2]=dq4_35v2(shfr(u1_0,u2_0,10u));
            fa[1]=dq4_35v2(shfr(u0_1,u1_1,28u)); fa[3]=dq4_35v2(shfr(u1_1,u2_1,10u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_lo[nt].z, xb_lo[nt].w);
            fa[0]=dq4_35v2(shfr(u1_0,u2_0,24u)); fa[2]=dq4_35v2(shfr(u2_0,u3_0,6u));
            fa[1]=dq4_35v2(shfr(u1_1,u2_1,24u)); fa[3]=dq4_35v2(shfr(u2_1,u3_1,6u));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_hi[nt].x, xb_hi[nt].y);
            fa[0]=dq4_35v2(shfr(u2_0,u3_0,20u)); fa[2]=dq4_35v2(u3_0 >> 2u);
            fa[1]=dq4_35v2(shfr(u2_1,u3_1,20u)); fa[3]=dq4_35v2(u3_1 >> 2u);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) mma_u8s8(ci[nt], fa, xb_hi[nt].z, xb_hi[nt].w);

            const int h_idx = blk * H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
                if (col0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * NEG_C) : 0.0f;
                    acc[nt][0] += fmaf((float) ci[nt][0], xd0, xs0);
                    acc[nt][2] += fmaf((float) ci[nt][2], xd0, xs0);
                }
                if (col1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * NEG_C) : 0.0f;
                    acc[nt][1] += fmaf((float) ci[nt][1], xd1, xs1);
                    acc[nt][3] += fmaf((float) ci[nt][3], xd1, xs1);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_blk[0][0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_blk)) >= (size_t) RED_B, "AIT35V2 reduction buffer overrun");
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int col0 = nt * 8 + 2 * t, col1 = col0 + 1;
        s_out[(warp * N_PAD + col0) * 16 + g]     = acc[nt][0];
        s_out[(warp * N_PAD + col1) * 16 + g]     = acc[nt][1];
        s_out[(warp * N_PAD + col0) * 16 + g + 8] = acc[nt][2];
        s_out[(warp * N_PAD + col1) * 16 + g + 8] = acc[nt][3];
    }
    __syncthreads();
    if (ksplit == 1) {
        for (int idx = tid; idx < N * 16; idx += 128) {
            const int n_loc = idx >> 4, row = idx & 15;
            const float tot = s_out[(0 * N_PAD + n_loc) * 16 + row] + s_out[(1 * N_PAD + n_loc) * 16 + row]
                            + s_out[(2 * N_PAD + n_loc) * 16 + row] + s_out[(3 * N_PAD + n_loc) * 16 + row];
            Y[(int64_t) n_loc * ldy + slab * 16 + row] = tot * __ldg(d_row + row);
        }
        return;
    }
    for (int idx = tid; idx < N * 16; idx += 128) {
        const int n_loc = idx >> 4, row = idx & 15;
        const float tot = s_out[(0 * N_PAD + n_loc) * 16 + row] + s_out[(1 * N_PAD + n_loc) * 16 + row]
                        + s_out[(2 * N_PAD + n_loc) * 16 + row] + s_out[(3 * N_PAD + n_loc) * 16 + row];
        aitvl_sk::st_cg_f32(partials + (((size_t) slab * ksplit + k_id) * N_PAD + n_loc) * 16u + row, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + slab, (uint32_t) ksplit)) {
        for (int idx = tid; idx < N * 16; idx += 128) {
            const int n_loc = idx >> 4, row = idx & 15;
            float tot = 0.0f;
            for (int kk = 0; kk < ksplit; ++kk) {
                tot += aitvl_sk::ld_cg_f32(partials + (((size_t) slab * ksplit + kk) * N_PAD + n_loc) * 16u + row);
            }
            Y[(int64_t) n_loc * ldy + slab * 16 + row] = tot * __ldg(d_row + row);
        }
    }
#endif
}

// Fused CUDA-graph-safe MoE MUL_MAT_ID (zero-SMEM direct __ldg() path, 0 D2H syncs).
template <int RING_K>
static __global__ void __launch_bounds__(128, 6) k_ait35v2_mmid(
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

    constexpr int RW = (RING_K == 512) ? 56 : 28;
    constexpr int BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int n_blk = K / RING_K, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t pay_b = (size_t) n_blk * BLKB;
    const size_t slab_b = pay_b + 64u;
    const uint8_t * my_slab = W + (size_t) slab * slab_b;

    if constexpr (RING_K == 512) {
        const int r_row = warp * 4 + (lane >> 3);
        const int sub = lane & 7;
        const int h256_s = sub >> 2;
        const bool charge_c = ((sub & 3) == 0);
        const int col_base = sub * 64;
        const int wb = sub * 7;
        const int ww = (wb + 7 == RW) ? 0 : (wb + 7);
        float acc = 0.0f;
        for (int blk = 0; blk < n_blk; ++blk) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (blk << 9) + col_base);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            const int h_idx = (blk << 1) + h256_s;
            const float xd = __ldg(Xd + h_idx);
            const float cc = charge_c ? (__ldg(Xs + h_idx) * NEG_C) : 0.0f;
            const uint32_t * rw = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLKB + (size_t) r_row * RW * 4);
            const uint32_t u0 = __ldg(rw + wb + 0), u1 = __ldg(rw + wb + 1), u2 = __ldg(rw + wb + 2), u3 = __ldg(rw + wb + 3);
            const uint32_t u4 = __ldg(rw + wb + 4), u5 = __ldg(rw + wb + 5), u6 = __ldg(rw + wb + 6);
            const uint32_t u7 = __ldg(rw + ww);
            acc += fmaf((float) dot_64_35v2(u0, u1, u2, u3, u4, u5, u6, u7, x0, x1, x2, x3), xd, cc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sub == 0) {
            Y_out[slab * 16 + r_row] = acc * __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + r_row);
        }
    } else {
        const int r_row = (warp & 1) * 8 + (lane >> 2);
        const int sub = lane & 3;
        const bool charge_c = (sub == 0);
        const int col_base = sub * 64;
        const int wb = sub * 7;
        const int ww = (wb + 7 == RW) ? 0 : (wb + 7);
        float acc = 0.0f;
        for (int blk = (warp >> 1); blk < n_blk; blk += 2) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (blk << 8) + col_base);
            const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
            const float xd = __ldg(Xd + blk);
            const float cc = charge_c ? (__ldg(Xs + blk) * NEG_C) : 0.0f;
            const uint32_t * rw = reinterpret_cast<const uint32_t *>(my_slab + (size_t) blk * BLKB + (size_t) r_row * RW * 4);
            const uint32_t u0 = __ldg(rw + wb + 0), u1 = __ldg(rw + wb + 1), u2 = __ldg(rw + wb + 2), u3 = __ldg(rw + wb + 3);
            const uint32_t u4 = __ldg(rw + wb + 4), u5 = __ldg(rw + wb + 5), u6 = __ldg(rw + wb + 6);
            const uint32_t u7 = __ldg(rw + ww);
            acc += fmaf((float) dot_64_35v2(u0, u1, u2, u3, u4, u5, u6, u7, x0, x1, x2, x3), xd, cc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        __shared__ float s_red[2][16];
        if (sub == 0) s_red[warp >> 1][r_row] = acc;
        __syncthreads();
        if (warp < 2 && sub == 0) {
            Y_out[slab * 16 + r_row] = (s_red[0][r_row] + s_red[1][r_row]) * __ldg(reinterpret_cast<const float *>(my_slab + pay_b) + r_row);
        }
    }
#endif
}

} // namespace ait35v2_kern

void ggml_cuda_ait35v2_mul_mat_f32_ex(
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
    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
    uint8_t * pb = pv.from_cache ? pv.base : scr_base;
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t * Xq = reinterpret_cast<int8_t *>(pb);
    float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
    float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
    if (!pv.hit) {
        if (N <= 2) {
            ait35v2_kern::k_prep_q8_1w<<<dim3((unsigned) n_h256, (unsigned) N), 32, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
        } else {
            for (int64_t y0 = 0; y0 < N; y0 += 65535) {
                const int ny = (int) std::min<int64_t>(65535, N - y0);
                ait35v2_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                    X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
            }
        }
    }

    if (N == 1) {
        // Phase 1 verified 3090 optimal Split-K: ks=8 at 6656x19968, ks=2 at 4096x14336.
        const int target_k = (n_slabs >= 384 && n_blk >= 32) ? 8 : ((n_slabs >= 128 && n_blk >= 16) ? 2 : 1);
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, 1, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        static std::atomic<uint32_t> c_t1_512{0}, c_t1_256{0};
        if (r512) {
            ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_t1_direct_sk<512>, 128, c_t1_512, stream);
            ait35v2_kern::k_ait35v2_t1_direct_sk<512><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        } else {
            ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_t1_direct_sk<256>, 128, c_t1_256, stream);
            ait35v2_kern::k_ait35v2_t1_direct_sk<256><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        }
        return;
    }

    if (N <= 16) {
        const int n_pad = (N <= 8) ? 8 : 16;
        // Phase 1 verified 3090 SMEM Split-K: N=4..8 -> ks=4 (6656x19968) / ks=2 (4096x14336); N=9..16 -> ks=1 (6656x19968) / ks=4 (4096x14336).
        const int target_k = (N <= 8)
            ? ((n_slabs >= 384 && n_blk >= 32) ? 4 : ((n_slabs >= 128 && n_blk >= 16) ? 2 : 1))
            : ((n_slabs >= 384 && n_blk >= 32) ? 1 : ((n_slabs >= 128 && n_blk >= 16) ? 4 : 1));
        float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
        const int ks = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        static std::atomic<uint32_t> c512_1{0}, c256_1{0}, c512_2{0}, c256_2{0};
        if (N <= 8) {
            if (r512) {
                ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_imma_sk<512, 1>, 128, c512_1, stream);
                ait35v2_kern::k_ait35v2_imma_sk<512, 1><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_imma_sk<256, 1>, 128, c256_1, stream);
                ait35v2_kern::k_ait35v2_imma_sk<256, 1><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            if (r512) {
                ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_imma_sk<512, 2>, 128, c512_2, stream);
                ait35v2_kern::k_ait35v2_imma_sk<512, 2><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait35v2_kern::set_l1_preserving_carveout(ait35v2_kern::k_ait35v2_imma_sk<256, 2>, 128, c256_2, stream);
                ait35v2_kern::k_ait35v2_imma_sk<256, 2><<<dim3(n_slabs, 1, ks), 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        }
        return;
    }

    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xq + n0 * K;
        const float  * Xd_c = Xd + n0 * n_h256;
        const float  * Xs_c = Xs + n0 * n_h256;
        float        * Y_c  = Y  + n0 * ldy;
        if (nc <= 8) {
            if (r512) ait35v2_kern::k_ait35v2_imma_sk<512, 1><<<dim3(n_slabs, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait35v2_kern::k_ait35v2_imma_sk<256, 1><<<dim3(n_slabs, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            if (r512) ait35v2_kern::k_ait35v2_imma_sk<512, 2><<<dim3(n_slabs, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
            else      ait35v2_kern::k_ait35v2_imma_sk<256, 2><<<dim3(n_slabs, 1, 1), 128, 0, stream>>>(W, Xq_c, Xd_c, Xs_c, nullptr, nullptr, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait35v2_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait35v2_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

void ggml_cuda_ait35v2_mul_mat_id_f32_ex(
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
            ait35v2_kern::k_prep_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) ny), 128, 0, stream>>>(
                X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
        }
    }

    const int n_slabs = (int) (M >> 4);
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        const dim3 g((unsigned) n_slabs, (unsigned) n_used, (unsigned) nt);
        if (r512) {
            ait35v2_kern::k_ait35v2_mmid<512><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            ait35v2_kern::k_ait35v2_mmid<256><<<g, 128, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait35v2_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait35v2_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
