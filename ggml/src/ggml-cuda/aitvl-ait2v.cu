// =================================================================================================
// GGML_TYPE_AIT2V (type 134, 2.002 bpw): Linear Row-Stream IH4_ROT_0C Ampere Kernels
//   - Per 16-row slab: [W_pay: 16*(K/4) B][W_tail: 16*u32][D_row: 16*f16] (row_size = K/4 + 6 B)
//   - Native K % 256 == 0 (handles both K % 512 == 0 and K % 512 == 256, e.g. K=768, 10496).
//   - N = 1: dp4a.u32.s32 contiguous-slice SK=2 (0 spills)
//   - N = 4, 6, 8, 16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (lb4 at N=8 -> 0 spills CUDA 12.6!)
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

#if defined(GGML_USE_CUDA) && defined(__CUDA_ARCH__)
// Device code compiled for sm_80+; host stubs below handle pre-Ampere abort.
#endif

namespace ait2v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t decode_q4(uint32_t st) {
    const uint32_t a  = st * AIT2V_K0;
    const uint32_t r  = __funnelshift_r(a, a, 16);
    const uint32_t b  = r * AIT2V_K1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

static __device__ __forceinline__ int dp4a_u8s8(uint32_t a, uint32_t b, int c) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

static __device__ __forceinline__ void mma_m16n8k32_u8s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint4 ld_cs_u4(const void * ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
#endif

// H256 FP32 -> INT8 quantization per 256-col block (matches ggml-aitvl.c sign vector & 1/16 norm).
static __global__ void __launch_bounds__(128) k_prep_h256_f32_q8(
        const float * __restrict__ X, int8_t * __restrict__ Xq,
        float * __restrict__ Xd, float * __restrict__ Xs, int K) {
    __shared__ __align__(16) float sx[4][256 + 32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_h256 = K >> 8, hb = blockIdx.x * 4 + warp;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8);
    const int64_t job = (int64_t) blockIdx.y * n_h256 + hb;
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
    t0=v[0]+v[1]; t1=v[0]-v[1]; v[0]=t0; v[1]=t1; t0=v[2]+v[3]; t1=v[2]-v[3]; v[2]=t0; v[3]=t1;
    t0=v[4]+v[5]; t1=v[4]-v[5]; v[4]=t0; v[5]=t1; t0=v[6]+v[7]; t1=v[6]-v[7]; v[6]=t0; v[7]=t1;
    t0=v[0]+v[2]; t1=v[0]-v[2]; v[0]=t0; v[2]=t1; t0=v[1]+v[3]; t1=v[1]-v[3]; v[1]=t0; v[3]=t1;
    t0=v[4]+v[6]; t1=v[4]-v[6]; v[4]=t0; v[6]=t1; t0=v[5]+v[7]; t1=v[5]-v[7]; v[5]=t0; v[7]=t1;
    t0=v[0]+v[4]; t1=v[0]-v[4]; v[0]=t0; v[4]=t1; t0=v[1]+v[5]; t1=v[1]-v[5]; v[1]=t0; v[5]=t1;
    t0=v[2]+v[6]; t1=v[2]-v[6]; v[2]=t0; v[6]=t1; t0=v[3]+v[7]; t1=v[3]-v[7]; v[3]=t0; v[7]=t1;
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
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(qv[0], qv[1]);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    if (lane == 0) { Xd[job] = d_x; Xs[job] = (float) sum_q * d_x; }
}

// N=1 dp4a.u32.s32 over 256-col blocks (works for ANY K % 256 == 0, incl. K=768, 10496).
template <int WARPS, int SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32) k_ait2v_n1_256(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 2, t = lane & 3; // 8 rows per warp, 4 lanes per 256-col block
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    const int row = (blockIdx.x * (WARPS / SPLIT_K) + r_grp) * 8 + grp;
    if (row >= M) return;

    const int n_h256 = K >> 8;
    const int slab   = row >> 4;
    const int r_loc  = row & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const uint32_t * tails   = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
    const half     * d_row   = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);
    const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
    const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);

    const int per_k = (n_h256 + SPLIT_K - 1) / SPLIT_K;
    const int b0 = k_id * per_k, b1 = min(n_h256, b0 + per_k);
    const int lane0 = grp << 2, next_lane = lane0 | ((t + 1) & 3);
    constexpr float NEG_C = -AIT2V_CENTRE;
    float acc = 0.0f;

    if (b0 < b1) {
        uint32_t seam_word = 0u;
        if (t == 3) {
            seam_word = (b1 < n_h256)
                ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 4))
                : __ldg(tails + r_loc);
        }
        uint4 wv = ld_cs_u4(W_row + b0 * 4 + t);
        for (int b = b0; b < b1; ++b) {
            const bool has_next = (b + 1 < b1);
            uint4 wv_next;
            if (has_next) wv_next = ld_cs_u4(W_row + (b + 1) * 4 + t);
            const uint4 * Xb = X_all + b * 16 + t * 4;
            const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
            int dp = 0;
            dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
            const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
            const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
            const uint32_t w_after = (t < 3) ? w_shfl : (has_next ? w_nxt0 : seam_word);
            dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
            acc = fmaf((float) dp, __ldg(Xd + b), acc);
            if (t == 0) acc = fmaf(__ldg(Xs + b), NEG_C, acc);
            wv = wv_next;
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][8];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        Y[row] = tot * __half2float(__ldg(d_row + r_loc));
    }
#endif
}

// Fast K%512==0 N=1 dp4a.u32.s32 (exact winning kernel from unified_300w_sweep)
template <int WARPS, int SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32) k_ait2v_n1_512(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 3, t = lane & 7;
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    const int row = (blockIdx.x * (WARPS / SPLIT_K) + r_grp) * 4 + grp;
    if (row >= M) return;

    const int n_blk  = K >> 9;
    const int slab   = row >> 4;
    const int r_loc  = row & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const uint32_t * tails   = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
    const half     * d_row   = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);
    const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
    const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);

    const int per_k = (n_blk + SPLIT_K - 1) / SPLIT_K;
    const int b0 = k_id * per_k, b1 = min(n_blk, b0 + per_k);
    const int lane0 = grp << 3, next_lane = lane0 | ((t + 1) & 7);
    const int n_h256 = K >> 8;
    constexpr float NEG_C = -AIT2V_CENTRE;
    float acc = 0.0f;

    if (b0 < b1) {
        uint32_t seam_word = 0u;
        if (t == 7) {
            seam_word = (b1 < n_blk)
                ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 8))
                : __ldg(tails + r_loc);
        }
        uint4 wv = ld_cs_u4(W_row + b0 * 8 + t);
        for (int b = b0; b < b1; ++b) {
            const bool has_next = (b + 1 < b1);
            uint4 wv_next;
            if (has_next) wv_next = ld_cs_u4(W_row + (b + 1) * 8 + t);
            const uint4 * Xb = X_all + b * 32 + t * 4;
            const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
            int dp = 0;
            dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
            const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
            const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
            const uint32_t w_after = (t < 7) ? w_shfl : (has_next ? w_nxt0 : seam_word);
            dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
            const int hi = b * 2 + (t >> 2);
            acc = fmaf((float) dp, __ldg(Xd + hi), acc);
            if ((t & 3) == 0 && hi < n_h256) acc = fmaf(__ldg(Xs + hi), NEG_C, acc);
            wv = wv_next;
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][4];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        Y[row] = tot * __half2float(__ldg(d_row + r_loc));
    }
#endif
}

// Unified INT8 Tensor Core mma.m16n8k32.u8.s8 kernel over 256-col blocks (ANY K % 256 == 0, ANY N <= N_TILES*8).
// Uses MIN_B = 4 (lb4) at N_TILES=1 (0 spills under CUDA 12.6!) and INLINE_B=true at N_TILES=2 (0 spills!).
template <int N_TILES, int WARPS_K, int M_TILES, int MIN_B, bool INLINE_B>
static __global__ void __launch_bounds__(WARPS_K * 32, MIN_B) k_ait2v_mma_256(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    const int slab0 = blockIdx.x * M_TILES;
    const int warp  = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid   = lane >> 2, t = lane & 3;
    const int n_h256 = K >> 8, n_slabs = M >> 4;
    const int per_w  = (n_h256 + WARPS_K - 1) / WARPS_K;
    const int b0 = warp * per_w, b1 = min(n_h256, b0 + per_w);
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const int row_u4_stride = K >> 6, x_stride_u32 = K >> 2;
    const uint32_t * X_u32 = reinterpret_cast<const uint32_t *>(Xq);
    constexpr float NEG_C = -AIT2V_CENTRE;
    const int sh8 = t << 3, base_lane = gid << 2;

    float f_acc[N_TILES][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            f_acc[nt][mt][0] = f_acc[nt][mt][1] = f_acc[nt][mt][2] = f_acc[nt][mt][3] = 0.0f;

    auto load_b = [&](int nt, int xoff) -> uint32_t {
        const int tok = nt * 8 + gid;
        return (tok < N) ? __ldg(X_u32 + (size_t) tok * x_stride_u32 + xoff) : 0u;
    };

    if (b0 < b1) {
        uint32_t nxt0[M_TILES], nxt1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int sl = slab0 + mt;
            if (sl < n_slabs) {
                const uint8_t * sp = W + (size_t) sl * slab_b;
                const uint32_t * tails = reinterpret_cast<const uint32_t *>(sp + pay_b);
                if (b1 < n_h256) {
                    const uint32_t * Wn = reinterpret_cast<const uint32_t *>(sp) + (size_t) gid * (K >> 4) + b1 * 16;
                    nxt0[mt] = __ldg(Wn);
                    nxt1[mt] = __ldg(Wn + 8 * (K >> 4));
                } else {
                    nxt0[mt] = __ldg(tails + gid);
                    nxt1[mt] = __ldg(tails + gid + 8);
                }
            } else {
                nxt0[mt] = 0u; nxt1[mt] = 0u;
            }
        }

        for (int b = b1 - 1; b >= b0; --b) {
            const int b_u4 = b * 4, b_u32 = b * 64;
            int c[N_TILES][M_TILES][4];
            uint4 ha[M_TILES], hb[M_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    c[nt][mt][0] = c[nt][mt][1] = c[nt][mt][2] = c[nt][mt][3] = 0;

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int sl = slab0 + mt;
                if (sl < n_slabs) {
                    const uint8_t * sp = W + (size_t) sl * slab_b;
                    const uint4 * W0 = reinterpret_cast<const uint4 *>(sp) + (size_t) gid * row_u4_stride + b_u4 + t;
                    ha[mt] = ld_cs_u4(W0);
                    hb[mt] = ld_cs_u4(W0 + 8 * row_u4_stride);
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = base_lane + s, xoff = b_u32 + s * 16 + t;
                if constexpr (!INLINE_B) {
                    uint32_t b0_0[N_TILES], b1_0[N_TILES], b0_1[N_TILES], b1_1[N_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        b0_0[nt] = load_b(nt, xoff + 0);  b1_0[nt] = load_b(nt, xoff + 4);
                        b0_1[nt] = load_b(nt, xoff + 8);  b1_1[nt] = load_b(nt, xoff + 12);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, ha[mt].x, src);
                        const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, ha[mt].y, src);
                        const uint32_t z0 = __shfl_sync(0xFFFFFFFFu, ha[mt].z, src);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, ha[mt].w, src);
                        const uint32_t n0 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, ha[mt].x, src + 1) : nxt0[mt];
                        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, hb[mt].x, src);
                        const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, hb[mt].y, src);
                        const uint32_t z1 = __shfl_sync(0xFFFFFFFFu, hb[mt].z, src);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, hb[mt].w, src);
                        const uint32_t n1 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, hb[mt].x, src + 1) : nxt1[mt];
                        uint32_t a[4];
                        a[0] = decode_q4(__funnelshift_r(x0, y0, sh8));
                        a[1] = decode_q4(__funnelshift_r(x1, y1, sh8));
                        a[2] = decode_q4(__funnelshift_r(y0, z0, sh8));
                        a[3] = decode_q4(__funnelshift_r(y1, z1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, b0_0[nt], b1_0[nt]);
                        a[0] = decode_q4(__funnelshift_r(z0, w0, sh8));
                        a[1] = decode_q4(__funnelshift_r(z1, w1, sh8));
                        a[2] = decode_q4(__funnelshift_r(w0, n0, sh8));
                        a[3] = decode_q4(__funnelshift_r(w1, n1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, b0_1[nt], b1_1[nt]);
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, ha[mt].x, src);
                        const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, ha[mt].y, src);
                        const uint32_t z0 = __shfl_sync(0xFFFFFFFFu, ha[mt].z, src);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, ha[mt].w, src);
                        const uint32_t n0 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, ha[mt].x, src + 1) : nxt0[mt];
                        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, hb[mt].x, src);
                        const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, hb[mt].y, src);
                        const uint32_t z1 = __shfl_sync(0xFFFFFFFFu, hb[mt].z, src);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, hb[mt].w, src);
                        const uint32_t n1 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, hb[mt].x, src + 1) : nxt1[mt];
                        uint32_t a[4];
                        a[0] = decode_q4(__funnelshift_r(x0, y0, sh8));
                        a[1] = decode_q4(__funnelshift_r(x1, y1, sh8));
                        a[2] = decode_q4(__funnelshift_r(y0, z0, sh8));
                        a[3] = decode_q4(__funnelshift_r(y1, z1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, load_b(nt, xoff + 0), load_b(nt, xoff + 4));
                        a[0] = decode_q4(__funnelshift_r(z0, w0, sh8));
                        a[1] = decode_q4(__funnelshift_r(z1, w1, sh8));
                        a[2] = decode_q4(__funnelshift_r(w0, n0, sh8));
                        a[3] = decode_q4(__funnelshift_r(w1, n1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, load_b(nt, xoff + 8), load_b(nt, xoff + 12));
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                nxt0[mt] = __shfl_sync(0xFFFFFFFFu, ha[mt].x, base_lane);
                nxt1[mt] = __shfl_sync(0xFFFFFFFFu, hb[mt].x, base_lane);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tok0 = nt * 8 + 2 * t, tok1 = tok0 + 1;
                const float xd0 = (tok0 < N) ? __ldg(Xd + (size_t) tok0 * n_h256 + b) : 0.0f;
                const float xd1 = (tok1 < N) ? __ldg(Xd + (size_t) tok1 * n_h256 + b) : 0.0f;
                const float xs0 = (tok0 < N) ? __ldg(Xs + (size_t) tok0 * n_h256 + b) * NEG_C : 0.0f;
                const float xs1 = (tok1 < N) ? __ldg(Xs + (size_t) tok1 * n_h256 + b) * NEG_C : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    f_acc[nt][mt][0] += fmaf((float) c[nt][mt][0], xd0, xs0);
                    f_acc[nt][mt][1] += fmaf((float) c[nt][mt][1], xd1, xs1);
                    f_acc[nt][mt][2] += fmaf((float) c[nt][mt][2], xd0, xs0);
                    f_acc[nt][mt][3] += fmaf((float) c[nt][mt][3], xd1, xs1);
                }
            }
        }
    }

    __shared__ float smem[WARPS_K][N_TILES][M_TILES][4][32];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            smem[warp][nt][mt][0][lane] = f_acc[nt][mt][0];
            smem[warp][nt][mt][1][lane] = f_acc[nt][mt][1];
            smem[warp][nt][mt][2][lane] = f_acc[nt][mt][2];
            smem[warp][nt][mt][3][lane] = f_acc[nt][mt][3];
        }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int sl = slab0 + mt;
            if (sl < n_slabs) {
                const uint8_t * sp = W + (size_t) sl * slab_b;
                const half * d_row = reinterpret_cast<const half *>(sp + pay_b + 64u);
                const float d0 = __half2float(__ldg(d_row + gid));
                const float d1 = __half2float(__ldg(d_row + gid + 8));
                const int r0 = sl * 16 + gid, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tok0 = nt * 8 + 2 * t, tok1 = tok0 + 1;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    #pragma unroll
                    for (int w = 0; w < WARPS_K; ++w) {
                        s0 += smem[w][nt][mt][0][lane];
                        s1 += smem[w][nt][mt][1][lane];
                        s2 += smem[w][nt][mt][2][lane];
                        s3 += smem[w][nt][mt][3][lane];
                    }
                    if (tok0 < N) { Y[(size_t) tok0 * ldy + r0] = s0 * d0; Y[(size_t) tok0 * ldy + r1] = s2 * d1; }
                    if (tok1 < N) { Y[(size_t) tok1 * ldy + r0] = s1 * d0; Y[(size_t) tok1 * ldy + r1] = s3 * d1; }
                }
            }
        }
    }
#endif
}

// Split-K N=1 dp4a.u32.s32 over 256-col blocks (optional fused H256 prep, L2-coherent partials).
template <int WARPS, int SPLIT_K, bool FUSED_PREP>
static __global__ void __launch_bounds__(WARPS * 32) k_ait2v_n1_256_sk(
        const uint8_t * __restrict__ W, const float * __restrict__ X_raw,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 2, t = lane & 3;
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    constexpr int ROWS_CTA = (WARPS / SPLIT_K) * 8;
    const int tile_idx = blockIdx.x;
    const int row = tile_idx * ROWS_CTA + r_grp * 8 + grp;
    const int row_in_tile = r_grp * 8 + grp;
    const int kz = blockIdx.z, ksplit = gridDim.z;

    const int n_h256 = K >> 8;
    const int b_slice0 = (n_h256 * kz) / ksplit;
    const int b_slice1 = (n_h256 * (kz + 1)) / ksplit;
    const int slice_len = b_slice1 - b_slice0;
    const int per_k = (slice_len + SPLIT_K - 1) / SPLIT_K;
    const int b0 = b_slice0 + k_id * per_k, b1 = min(b_slice1, b0 + per_k);

    __shared__ __align__(16) uint32_t s_xq[FUSED_PREP ? WARPS : 1][64];
    const size_t pay_b = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    float acc = 0.0f;
    float d_val = 0.0f;
    if (row < M) {
        const int slab = row >> 4, r_loc = row & 15;
        const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
        const uint32_t * tails = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
        const half * d_row = reinterpret_cast<const half *>(slab_ptr + pay_b + 64u);
        d_val = __half2float(__ldg(d_row + r_loc));
        const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
        const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);
        const int lane0 = grp << 2, next_lane = lane0 | ((t + 1) & 3);
        constexpr float NEG_C = -AIT2V_CENTRE;

        if constexpr (FUSED_PREP) {
            const int n_iters = (slice_len + SPLIT_K - 1) / SPLIT_K;
            uint32_t seam_word = 0u;
            if (b0 < b1 && t == 3) {
                seam_word = (b1 < n_h256) ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 4)) : __ldg(tails + r_loc);
            }
            for (int it = 0; it < n_iters; ++it) {
                const int b = b0 + it;
                uint32_t q0 = 0u, q1 = 0u; float dx_v = 0.0f, sx_v = 0.0f;
                if (b < b1) {
                    aitvl_sk::h256_warp_f32_to_q8(X_raw + (size_t) (b << 8), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                    s_xq[warp][lane * 2 + 0] = q0;
                    s_xq[warp][lane * 2 + 1] = q1;
                }
                __syncwarp();
                if (b < b1) {
                    const uint4 wv = ld_cs_u4(W_row + b * 4 + t);
                    const bool has_next = (b + 1 < b1);
                    const uint32_t nxt0_w = (has_next && t == 0) ? __ldg(reinterpret_cast<const uint32_t *>(W_row + (b + 1) * 4)) : 0u;
                    const uint4 * Xb = reinterpret_cast<const uint4 *>(s_xq[warp]) + t * 4;
                    const uint4 x0 = Xb[0], x1 = Xb[1], x2 = Xb[2], x3 = Xb[3];
                    int dp = 0;
                    dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
                    dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
                    dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
                    const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
                    const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? nxt0_w : seam_word, lane0);
                    const uint32_t w_after = (t < 3) ? w_shfl : (has_next ? w_nxt0 : seam_word);
                    dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
                    dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
                    acc = fmaf((float) dp, dx_v, acc);
                    if (t == 0) acc = fmaf(sx_v, NEG_C, acc);
                }
                __syncwarp();
            }
        } else if (b0 < b1) {
            uint32_t seam_word = 0u;
            if (t == 3) {
                seam_word = (b1 < n_h256)
                    ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 4))
                    : __ldg(tails + r_loc);
            }
            uint4 wv = ld_cs_u4(W_row + b0 * 4 + t);
            for (int b = b0; b < b1; ++b) {
                const bool has_next = (b + 1 < b1);
                uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) wv_next = ld_cs_u4(W_row + (b + 1) * 4 + t);
                const uint4 * Xb = X_all + b * 16 + t * 4;
                const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
                int dp = 0;
                dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
                dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
                dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
                const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
                const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
                const uint32_t w_after = (t < 3) ? w_shfl : (has_next ? w_nxt0 : seam_word);
                dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
                dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
                acc = fmaf((float) dp, __ldg(Xd + b), acc);
                if (t == 0) acc = fmaf(__ldg(Xs + b), NEG_C, acc);
                if (has_next) wv = wv_next;
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][8];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (ksplit == 1) {
        if (k_id == 0 && t == 0 && row < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
            Y[row] = tot * d_val;
        }
        return;
    }
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        aitvl_sk::st_cg_f32(partials + ((size_t) tile_idx * (size_t) ksplit + (size_t) kz) * (size_t) ROWS_CTA + row_in_tile, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + tile_idx, (uint32_t) ksplit)) {
        if (k_id == 0 && t == 0 && row < M) {
            const float * pb = partials + (size_t) tile_idx * (size_t) ksplit * (size_t) ROWS_CTA + row_in_tile;
            float tot = 0.0f;
            for (int k = 0; k < ksplit; ++k) tot += aitvl_sk::ld_cg_f32(pb + (size_t) k * (size_t) ROWS_CTA);
            Y[row] = tot * d_val;
        }
    }
#endif
}

// Split-K unified INT8 Tensor Core mma.m16n8k32.u8.s8 over 256-col blocks (M_TILES in {1, 2}, optional fused H256).
template <int N_TILES, int WARPS_K, int M_TILES, int MIN_B, bool INLINE_B, bool FUSED_PREP>
static __global__ void __launch_bounds__(WARPS_K * 32, MIN_B) k_ait2v_mma_256_sk(
        const uint8_t * __restrict__ W, const float * __restrict__ X_raw,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_PAD  = N_TILES * 8;
    constexpr int TILE_M = M_TILES * 16;
    const int tile_idx = blockIdx.x;
    const int slab0 = tile_idx * M_TILES;
    const int k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t = lane & 3;
    const int n_h256 = K >> 8, n_slabs = M >> 4;
    const int b_slice0 = (n_h256 * k_id) / ksplit;
    const int b_slice1 = (n_h256 * (k_id + 1)) / ksplit;
    const int per_w = ((b_slice1 - b_slice0) + WARPS_K - 1) / WARPS_K;
    const int b0 = b_slice0 + warp * per_w, b1 = min(b_slice1, b0 + per_w);
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const int row_u4_stride = K >> 6, x_stride_u32 = K >> 2;
    const uint32_t * X_u32 = reinterpret_cast<const uint32_t *>(Xq);
    constexpr float NEG_C = -AIT2V_CENTRE;
    const int sh8 = t << 3, base_lane = gid << 2;

    constexpr int SMEM_RED_U32 = WARPS_K * N_TILES * M_TILES * 4 * 32;
    constexpr int SMEM_XQ_U32  = FUSED_PREP ? (WARPS_K * N_PAD * 64) : 1;
    constexpr int SMEM_TOT_U32 = (SMEM_RED_U32 > SMEM_XQ_U32) ? SMEM_RED_U32 : SMEM_XQ_U32;
    __shared__ __align__(16) uint32_t s_union[SMEM_TOT_U32];
    __shared__ float s_xd[FUSED_PREP ? WARPS_K : 1][FUSED_PREP ? N_PAD : 1];
    __shared__ float s_xs[FUSED_PREP ? WARPS_K : 1][FUSED_PREP ? N_PAD : 1];

    float f_acc[N_TILES][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            f_acc[nt][mt][0] = f_acc[nt][mt][1] = f_acc[nt][mt][2] = f_acc[nt][mt][3] = 0.0f;

    auto load_b_ext = [&](int nt, int xoff) -> uint32_t {
        const int tok = nt * 8 + gid;
        return (tok < N) ? __ldg(X_u32 + (size_t) tok * x_stride_u32 + xoff) : 0u;
    };
    auto load_b_smem = [&](int nt, int xoff_blk) -> uint32_t {
        const int tok = nt * 8 + gid;
        return (tok < N) ? s_union[(warp * N_PAD + tok) * 64 + xoff_blk] : 0u;
    };

    if (b0 < b1) {
        uint32_t nxt0[M_TILES], nxt1[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int sl = slab0 + mt;
            if (sl < n_slabs) {
                const uint8_t * sp = W + (size_t) sl * slab_b;
                const uint32_t * tails = reinterpret_cast<const uint32_t *>(sp + pay_b);
                if (b1 < n_h256) {
                    const uint32_t * Wn = reinterpret_cast<const uint32_t *>(sp) + (size_t) gid * (K >> 4) + b1 * 16;
                    nxt0[mt] = __ldg(Wn);
                    nxt1[mt] = __ldg(Wn + 8 * (K >> 4));
                } else {
                    nxt0[mt] = __ldg(tails + gid);
                    nxt1[mt] = __ldg(tails + gid + 8);
                }
            } else {
                nxt0[mt] = 0u; nxt1[mt] = 0u;
            }
        }

        for (int b = b1 - 1; b >= b0; --b) {
            if constexpr (FUSED_PREP) {
                uint32_t * xq_w = s_union + warp * N_PAD * 64;
                for (int tok = 0; tok < N; ++tok) {
                    uint32_t q0, q1; float dx_v, sx_v;
                    aitvl_sk::h256_warp_f32_to_q8(X_raw + (size_t) tok * (size_t) K + (size_t) (b << 8), c_sign_bits, lane, q0, q1, dx_v, sx_v);
                    xq_w[tok * 64 + lane * 2 + 0] = q0;
                    xq_w[tok * 64 + lane * 2 + 1] = q1;
                    if (lane == 0) { s_xd[warp][tok] = dx_v; s_xs[warp][tok] = sx_v; }
                }
                __syncwarp();
            }
            const int b_u4 = b * 4, b_u32 = b * 64;
            int c[N_TILES][M_TILES][4];
            uint4 ha[M_TILES], hb[M_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt)
                    c[nt][mt][0] = c[nt][mt][1] = c[nt][mt][2] = c[nt][mt][3] = 0;

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int sl = slab0 + mt;
                if (sl < n_slabs) {
                    const uint8_t * sp = W + (size_t) sl * slab_b;
                    const uint4 * W0 = reinterpret_cast<const uint4 *>(sp) + (size_t) gid * row_u4_stride + b_u4 + t;
                    ha[mt] = ld_cs_u4(W0);
                    hb[mt] = ld_cs_u4(W0 + 8 * row_u4_stride);
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = base_lane + s;
                const int xoff = FUSED_PREP ? (s * 16 + t) : (b_u32 + s * 16 + t);
                if constexpr (!INLINE_B) {
                    uint32_t b0_0[N_TILES], b1_0[N_TILES], b0_1[N_TILES], b1_1[N_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        b0_0[nt] = FUSED_PREP ? load_b_smem(nt, xoff + 0)  : load_b_ext(nt, xoff + 0);
                        b1_0[nt] = FUSED_PREP ? load_b_smem(nt, xoff + 4)  : load_b_ext(nt, xoff + 4);
                        b0_1[nt] = FUSED_PREP ? load_b_smem(nt, xoff + 8)  : load_b_ext(nt, xoff + 8);
                        b1_1[nt] = FUSED_PREP ? load_b_smem(nt, xoff + 12) : load_b_ext(nt, xoff + 12);
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, ha[mt].x, src);
                        const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, ha[mt].y, src);
                        const uint32_t z0 = __shfl_sync(0xFFFFFFFFu, ha[mt].z, src);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, ha[mt].w, src);
                        const uint32_t n0 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, ha[mt].x, src + 1) : nxt0[mt];
                        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, hb[mt].x, src);
                        const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, hb[mt].y, src);
                        const uint32_t z1 = __shfl_sync(0xFFFFFFFFu, hb[mt].z, src);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, hb[mt].w, src);
                        const uint32_t n1 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, hb[mt].x, src + 1) : nxt1[mt];
                        uint32_t a[4];
                        a[0] = decode_q4(__funnelshift_r(x0, y0, sh8));
                        a[1] = decode_q4(__funnelshift_r(x1, y1, sh8));
                        a[2] = decode_q4(__funnelshift_r(y0, z0, sh8));
                        a[3] = decode_q4(__funnelshift_r(y1, z1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, b0_0[nt], b1_0[nt]);
                        a[0] = decode_q4(__funnelshift_r(z0, w0, sh8));
                        a[1] = decode_q4(__funnelshift_r(z1, w1, sh8));
                        a[2] = decode_q4(__funnelshift_r(w0, n0, sh8));
                        a[3] = decode_q4(__funnelshift_r(w1, n1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) mma_m16n8k32_u8s8(c[nt][mt], a, b0_1[nt], b1_1[nt]);
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, ha[mt].x, src);
                        const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, ha[mt].y, src);
                        const uint32_t z0 = __shfl_sync(0xFFFFFFFFu, ha[mt].z, src);
                        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, ha[mt].w, src);
                        const uint32_t n0 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, ha[mt].x, src + 1) : nxt0[mt];
                        const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, hb[mt].x, src);
                        const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, hb[mt].y, src);
                        const uint32_t z1 = __shfl_sync(0xFFFFFFFFu, hb[mt].z, src);
                        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, hb[mt].w, src);
                        const uint32_t n1 = (s < 3) ? __shfl_sync(0xFFFFFFFFu, hb[mt].x, src + 1) : nxt1[mt];
                        uint32_t a[4];
                        a[0] = decode_q4(__funnelshift_r(x0, y0, sh8));
                        a[1] = decode_q4(__funnelshift_r(x1, y1, sh8));
                        a[2] = decode_q4(__funnelshift_r(y0, z0, sh8));
                        a[3] = decode_q4(__funnelshift_r(y1, z1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint32_t b0v = FUSED_PREP ? load_b_smem(nt, xoff + 0) : load_b_ext(nt, xoff + 0);
                            const uint32_t b1v = FUSED_PREP ? load_b_smem(nt, xoff + 4) : load_b_ext(nt, xoff + 4);
                            mma_m16n8k32_u8s8(c[nt][mt], a, b0v, b1v);
                        }
                        a[0] = decode_q4(__funnelshift_r(z0, w0, sh8));
                        a[1] = decode_q4(__funnelshift_r(z1, w1, sh8));
                        a[2] = decode_q4(__funnelshift_r(w0, n0, sh8));
                        a[3] = decode_q4(__funnelshift_r(w1, n1, sh8));
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const uint32_t b0v = FUSED_PREP ? load_b_smem(nt, xoff + 8)  : load_b_ext(nt, xoff + 8);
                            const uint32_t b1v = FUSED_PREP ? load_b_smem(nt, xoff + 12) : load_b_ext(nt, xoff + 12);
                            mma_m16n8k32_u8s8(c[nt][mt], a, b0v, b1v);
                        }
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                nxt0[mt] = __shfl_sync(0xFFFFFFFFu, ha[mt].x, base_lane);
                nxt1[mt] = __shfl_sync(0xFFFFFFFFu, hb[mt].x, base_lane);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int tok0 = nt * 8 + 2 * t, tok1 = tok0 + 1;
                const float xd0 = (tok0 < N) ? (FUSED_PREP ? s_xd[warp][tok0] : __ldg(Xd + (size_t) tok0 * n_h256 + b)) : 0.0f;
                const float xd1 = (tok1 < N) ? (FUSED_PREP ? s_xd[warp][tok1] : __ldg(Xd + (size_t) tok1 * n_h256 + b)) : 0.0f;
                const float xs0 = (tok0 < N) ? ((FUSED_PREP ? s_xs[warp][tok0] : __ldg(Xs + (size_t) tok0 * n_h256 + b)) * NEG_C) : 0.0f;
                const float xs1 = (tok1 < N) ? ((FUSED_PREP ? s_xs[warp][tok1] : __ldg(Xs + (size_t) tok1 * n_h256 + b)) * NEG_C) : 0.0f;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    f_acc[nt][mt][0] += fmaf((float) c[nt][mt][0], xd0, xs0);
                    f_acc[nt][mt][1] += fmaf((float) c[nt][mt][1], xd1, xs1);
                    f_acc[nt][mt][2] += fmaf((float) c[nt][mt][2], xd0, xs0);
                    f_acc[nt][mt][3] += fmaf((float) c[nt][mt][3], xd1, xs1);
                }
            }
            if constexpr (FUSED_PREP) __syncwarp();
        }
    }

    if constexpr (FUSED_PREP) __syncthreads();
    float * smem = reinterpret_cast<float *>(s_union);
    auto smem_idx = [&](int w, int nt, int mt, int q) -> int {
        return (((w * N_TILES + nt) * M_TILES + mt) * 4 + q) * 32 + lane;
    };
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            smem[smem_idx(warp, nt, mt, 0)] = f_acc[nt][mt][0];
            smem[smem_idx(warp, nt, mt, 1)] = f_acc[nt][mt][1];
            smem[smem_idx(warp, nt, mt, 2)] = f_acc[nt][mt][2];
            smem[smem_idx(warp, nt, mt, 3)] = f_acc[nt][mt][3];
        }
    __syncthreads();
    if (ksplit == 1) {
        if (warp == 0) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int sl = slab0 + mt;
                if (sl < n_slabs) {
                    const uint8_t * sp = W + (size_t) sl * slab_b;
                    const half * d_row = reinterpret_cast<const half *>(sp + pay_b + 64u);
                    const float d0 = __half2float(__ldg(d_row + gid));
                    const float d1 = __half2float(__ldg(d_row + gid + 8));
                    const int r0 = sl * 16 + gid, r1 = r0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int tok0 = nt * 8 + 2 * t, tok1 = tok0 + 1;
                        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                        #pragma unroll
                        for (int w = 0; w < WARPS_K; ++w) {
                            s0 += smem[smem_idx(w, nt, mt, 0)];
                            s1 += smem[smem_idx(w, nt, mt, 1)];
                            s2 += smem[smem_idx(w, nt, mt, 2)];
                            s3 += smem[smem_idx(w, nt, mt, 3)];
                        }
                        if (tok0 < N) { Y[(size_t) tok0 * ldy + r0] = s0 * d0; Y[(size_t) tok0 * ldy + r1] = s2 * d1; }
                        if (tok1 < N) { Y[(size_t) tok1 * ldy + r0] = s1 * d0; Y[(size_t) tok1 * ldy + r1] = s3 * d1; }
                    }
                }
            }
        }
        return;
    }

    constexpr size_t TILE_F = (size_t) TILE_M * (size_t) N_PAD;
    float * k_base = partials + ((size_t) tile_idx * (size_t) ksplit + (size_t) k_id) * TILE_F;
    if (warp == 0) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int sl = slab0 + mt;
            if (sl < n_slabs) {
                const int lr0 = mt * 16 + gid, lr1 = lr0 + 8;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int tok0 = nt * 8 + 2 * t, tok1 = tok0 + 1;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    #pragma unroll
                    for (int w = 0; w < WARPS_K; ++w) {
                        s0 += smem[smem_idx(w, nt, mt, 0)];
                        s1 += smem[smem_idx(w, nt, mt, 1)];
                        s2 += smem[smem_idx(w, nt, mt, 2)];
                        s3 += smem[smem_idx(w, nt, mt, 3)];
                    }
                    if (tok0 < N) {
                        aitvl_sk::st_cg_f32(k_base + tok0 * TILE_M + lr0, s0);
                        aitvl_sk::st_cg_f32(k_base + tok0 * TILE_M + lr1, s2);
                    }
                    if (tok1 < N) {
                        aitvl_sk::st_cg_f32(k_base + tok1 * TILE_M + lr0, s1);
                        aitvl_sk::st_cg_f32(k_base + tok1 * TILE_M + lr1, s3);
                    }
                }
            }
        }
    }
    if (aitvl_sk::arrive_is_last(locks + tile_idx, (uint32_t) ksplit)) {
        const float * t_base = partials + (size_t) tile_idx * (size_t) ksplit * TILE_F;
        constexpr int F4_PER_COL = TILE_M / 4;
        for (int f4 = tid; f4 < N * F4_PER_COL; f4 += WARPS_K * 32) {
            const int col = f4 / F4_PER_COL;
            const int lr0 = (f4 % F4_PER_COL) * 4;
            const int sl = slab0 + (lr0 >> 4);
            if (sl < n_slabs) {
                const int rloc = lr0 & 15;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < ksplit; ++k) {
                    const float4 pv = aitvl_sk::ld_cg_f4(t_base + (size_t) k * TILE_F + col * TILE_M + lr0);
                    sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
                }
                const half * d_row = reinterpret_cast<const half *>(W + (size_t) sl * slab_b + pay_b + 64u);
                float * yp = Y + (size_t) col * ldy + sl * 16 + rloc;
                yp[0] = sum.x * __half2float(__ldg(d_row + rloc + 0));
                yp[1] = sum.y * __half2float(__ldg(d_row + rloc + 1));
                yp[2] = sum.z * __half2float(__ldg(d_row + rloc + 2));
                yp[3] = sum.w * __half2float(__ldg(d_row + rloc + 3));
            }
        }
    }
#endif
}

// =================================================================================================
// v0.9.6.1 Fast Decode & Spec-Verify Kernels (0 B spills, L2::evict_first, 0 __shfl_sync on IMMA,
// Tensor-Core-factored c_ab/c_h accumulation cuts INT32 ALU by 20% per 4 weights).
// Kill switch: GGML_CUDA_AITVL_V0961_OPT=0
// =================================================================================================

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void cp_cg16_2v(uint32_t sm_addr, const void * src, uint64_t pol) {
    aitvl_sk::cp_cg16_ef(sm_addr, src, pol);
}
static __device__ __forceinline__ void cp_wait0_2v() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
static __device__ __forceinline__ void cp_commit_2v() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
static __device__ __forceinline__ void stage_blk_2v_512(uint32_t sm_base, const uint8_t * slab_ptr, int blk, int row_stride_b, int tid, uint64_t pol) {
    const int r = tid >> 3;        // 0..15
    const int c = tid & 7;         // 0..7 (16 B chunk inside 128 B = 512 cols)
    cp_cg16_2v(sm_base + (uint32_t) (r * 36 + c * 4) * 4u,
               slab_ptr + (size_t) r * (size_t) row_stride_b + (size_t) blk * 128u + (size_t) c * 16u, pol);
}
static __device__ __forceinline__ void stage_blk_2v_256(uint32_t sm_base, const uint8_t * slab_ptr, int blk, int row_stride_b, int tid, uint64_t pol) {
    if (tid < 64) {
        const int r = tid >> 2;    // 0..15
        const int c = tid & 3;     // 0..3 (16 B chunk inside 64 B = 256 cols)
        cp_cg16_2v(sm_base + (uint32_t) (r * 20 + c * 4) * 4u,
                   slab_ptr + (size_t) r * (size_t) row_stride_b + (size_t) blk * 64u + (size_t) c * 16u, pol);
    }
}
#endif

// v0.9.6.1 N=1 dp4a kernel for K % 512 == 0: L2::evict_first + 2-acc ILP + wave-safe Split-K (0 B spills).
template <int WARPS, int SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32, 10) k_ait2v_n1_512_v2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int K) {
#if __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 3, t = lane & 7;
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    constexpr int ROWS_CTA = (WARPS / SPLIT_K) * 4;
    const int tile_idx = blockIdx.x;
    const int row_in_tile = r_grp * 4 + grp;
    const int row = tile_idx * ROWS_CTA + row_in_tile;
    const int kz = blockIdx.z, ksplit = gridDim.z;

    const int n_blk  = K >> 9;
    const int b_slice0 = (n_blk * kz) / ksplit;
    const int b_slice1 = (n_blk * (kz + 1)) / ksplit;
    const int per_k = ((b_slice1 - b_slice0) + SPLIT_K - 1) / SPLIT_K;
    const int b0 = b_slice0 + k_id * per_k, b1 = min(b_slice1, b0 + per_k);

    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const uint64_t pol  = aitvl_sk::l2_evict_first_pol();
    constexpr float NEG_C = -AIT2V_CENTRE;
    float acc = 0.0f;
    float d_val = 0.0f;

    if (row < M) {
        const int slab = row >> 4, r_loc = row & 15;
        const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
        const uint32_t * tails   = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
        const half     * d_row   = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);
        d_val = __half2float(__ldg(d_row + r_loc));
        const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
        const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);
        const int lane0 = grp << 3, next_lane = lane0 | ((t + 1) & 7);

        if (b0 < b1) {
            uint32_t seam_word = 0u;
            if (t == 7) {
                seam_word = (b1 < n_blk)
                    ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 8))
                    : __ldg(tails + r_loc);
            }
            uint4 wv = aitvl_sk::ld_cs_u4_ef(W_row + b0 * 8 + t, pol);
            for (int b = b0; b < b1; ++b) {
                const bool has_next = (b + 1 < b1);
                uint4 wv_next = wv;
                if (has_next) wv_next = aitvl_sk::ld_cs_u4_ef(W_row + (b + 1) * 8 + t, pol);
                const uint4 * Xb = X_all + b * 32 + t * 4;
                const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
                int dp0 = 0, dp1 = 0;
                dp0 = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp1);
                dp0 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp1);
                dp0 = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp1);
                dp0 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp1);
                dp0 = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp1);
                dp0 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp1);
                const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
                const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
                const uint32_t w_after = (t < 7) ? w_shfl : (has_next ? w_nxt0 : seam_word);
                dp0 = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp1);
                dp0 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp0);
                dp1 = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp1);
                const int hi = b * 2 + (t >> 2);
                acc = fmaf((float) (dp0 + dp1), __ldg(Xd + hi), acc);
                if ((t & 3) == 0) acc = fmaf(__ldg(Xs + hi), NEG_C, acc);
                if (has_next) wv = wv_next;
            }
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][4];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (ksplit == 1) {
        if (k_id == 0 && t == 0 && row < M) {
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
            Y[row] = tot * d_val;
        }
        return;
    }
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        aitvl_sk::st_cg_f32(partials + ((size_t) tile_idx * (size_t) ksplit + (size_t) kz) * (size_t) ROWS_CTA + row_in_tile, tot);
    }
    if (aitvl_sk::arrive_is_last(locks + tile_idx, (uint32_t) ksplit)) {
        if (k_id == 0 && t == 0 && row < M) {
            const float * pb = partials + (size_t) tile_idx * (size_t) ksplit * (size_t) ROWS_CTA + row_in_tile;
            float tot = 0.0f;
            for (int k = 0; k < ksplit; ++k) tot += aitvl_sk::ld_cg_f32(pb + (size_t) k * (size_t) ROWS_CTA);
            Y[row] = tot * d_val;
        }
    }
#endif
}

// v0.9.6.1 N=2..16 IMMA kernel: cp.async.cg.L2::evict_first double-buffered slab ring, 0 __shfl_sync,
// hoisted uint4 Xq loads, and Tensor-Core-factored (c_ab, c_h) exact accumulation (-20% INT32 ALU).
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, NTILES == 1 ? 8 : 6) k_ait2v_imma_v2(
        const uint8_t * __restrict__ W,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int N_PAD      = NTILES * 8;
    constexpr int ROW_WORDS  = (RING_K == 512) ? 32 : 16;
    constexpr int SMEM_RW    = (RING_K == 512) ? 36 : 20;
    constexpr int H_PER_BLK  = (RING_K == 512) ? 2 : 1;
    constexpr int W_PER_BLK  = (RING_K == 512) ? 4 : 2;
    constexpr int RED_B      = 4 * NTILES * 8 * 16 * (int) sizeof(float);
    constexpr int STAGE_B    = 2 * 16 * SMEM_RW * (int) sizeof(uint32_t);
    const int slab = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_blk = K / RING_K, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit;
    const int b1 = (n_blk * (k_id + 1)) / ksplit;
    const int row_stride_b = K >> 2;
    const size_t pay_b  = (size_t) 16 * (size_t) row_stride_b;
    const size_t slab_b = pay_b + 96u;
    const uint8_t * slab_ptr = W + (size_t) slab * slab_b;
    const uint32_t * tails   = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
    const half     * d_row   = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);

    __shared__ __align__(16) uint32_t s_ring[2][16][SMEM_RW];
    __shared__ __align__(16) float s_out_pad[(RED_B > STAGE_B) ? (RED_B / 4) : 1];

    const int w_loc  = (RING_K == 512) ? warp : (warp & 1);
    const bool active = (RING_K == 512) || (warp < 2);
    const int gq     = w_loc * 4 + t; // 0..15 (R=512) or 0..7 (R=256)
    const int cw_off = gq * 2;        // u32 offset inside row of current 32-weight block
    const bool is_last_gq = (gq == W_PER_BLK * 4 - 1);
    const int h256_w = (RING_K == 512) ? (w_loc >> 1) : 0;
    const int sub_w  = (RING_K == 512) ? (w_loc & 1)  : w_loc;
    constexpr float neg_c = -AIT2V_CENTRE;
    const uint64_t pol = aitvl_sk::l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
        const uint32_t sm = (uint32_t) __cvta_generic_to_shared(&s_ring[buf][0][0]);
        if constexpr (RING_K == 512) stage_blk_2v_512(sm, slab_ptr, blk, row_stride_b, tid, pol);
        else                         stage_blk_2v_256(sm, slab_ptr, blk, row_stride_b, tid, pol);
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int buf = 0;
    if (b0 < b1) { stage(0, b0); cp_commit_2v(); }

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
        uint32_t ext_nw0 = 0u, ext_nw1 = 0u;
        if (active && is_last_gq) {
            if (blk + 1 < n_blk) {
                ext_nw0 = __ldg(reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) g * row_stride_b + (size_t) (blk + 1) * (ROW_WORDS * 4)));
                ext_nw1 = __ldg(reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) (g + 8) * row_stride_b + (size_t) (blk + 1) * (ROW_WORDS * 4)));
            } else {
                ext_nw0 = __ldg(tails + g);
                ext_nw1 = __ldg(tails + g + 8);
            }
        }
        cp_wait0_2v(); __syncthreads();
        if (blk + 1 < b1) {
            stage(buf ^ 1, blk + 1);
            cp_commit_2v();
        }
        if (active) {
            const uint32_t * r0 = s_ring[buf][g];
            const uint32_t * r1 = s_ring[buf][g + 8];
            const uint2 cw0 = *reinterpret_cast<const uint2 *>(r0 + cw_off);
            const uint2 cw1 = *reinterpret_cast<const uint2 *>(r1 + cw_off);
            const uint32_t nw0 = is_last_gq ? ext_nw0 : r0[cw_off + 2];
            const uint32_t nw1 = is_last_gq ? ext_nw1 : r1[cw_off + 2];

            int c_ab[NTILES][4], c_h[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                c_ab[nt][0] = c_ab[nt][1] = c_ab[nt][2] = c_ab[nt][3] = 0;
                c_h[nt][0]  = c_h[nt][1]  = c_h[nt][2]  = c_h[nt][3]  = 0;
            }

            auto step4 = [&](uint32_t s0_a, uint32_t s1_a, uint32_t s0_b, uint32_t s1_b, int j) {
                const uint32_t a0 = s0_a * AIT2V_K0, a1 = s1_a * AIT2V_K0;
                const uint32_t a2 = s0_b * AIT2V_K0, a3 = s1_b * AIT2V_K0;
                const uint32_t b0 = __funnelshift_r(a0, a0, 16) * AIT2V_K1;
                const uint32_t b1 = __funnelshift_r(a1, a1, 16) * AIT2V_K1;
                const uint32_t b2 = __funnelshift_r(a2, a2, 16) * AIT2V_K1;
                const uint32_t b3 = __funnelshift_r(a3, a3, 16) * AIT2V_K1;
                const uint32_t aa[4] = { a0, a1, a2, a3 };
                const uint32_t bb[4] = { b0, b1, b2, b3 };
                const uint32_t hh[4] = {
                    ((a0 >> 4) & 0x0F0F0F0Fu) + ((b0 >> 4) & 0x0F0F0F0Fu),
                    ((a1 >> 4) & 0x0F0F0F0Fu) + ((b1 >> 4) & 0x0F0F0F0Fu),
                    ((a2 >> 4) & 0x0F0F0F0Fu) + ((b2 >> 4) & 0x0F0F0F0Fu),
                    ((a3 >> 4) & 0x0F0F0F0Fu) + ((b3 >> 4) & 0x0F0F0F0Fu)
                };
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 & xv = (j < 2) ? xlo[nt] : xhi[nt];
                    const uint32_t bx = (j & 1) ? xv.z : xv.x;
                    const uint32_t by = (j & 1) ? xv.w : xv.y;
                    mma_m16n8k32_u8s8(c_ab[nt], aa, bx, by);
                    mma_m16n8k32_u8s8(c_ab[nt], bb, bx, by);
                    mma_m16n8k32_u8s8(c_h[nt],  hh, bx, by);
                }
            };

            step4(cw0.x, cw1.x, __funnelshift_r(cw0.x, cw0.y,  8), __funnelshift_r(cw1.x, cw1.y,  8), 0);
            step4(__funnelshift_r(cw0.x, cw0.y, 16), __funnelshift_r(cw1.x, cw1.y, 16),
                  __funnelshift_r(cw0.x, cw0.y, 24), __funnelshift_r(cw1.x, cw1.y, 24), 1);
            step4(cw0.y, cw1.y, __funnelshift_r(cw0.y, nw0,  8), __funnelshift_r(cw1.y, nw1,  8), 2);
            step4(__funnelshift_r(cw0.y, nw0, 16), __funnelshift_r(cw1.y, nw1, 16),
                  __funnelshift_r(cw0.y, nw0, 24), __funnelshift_r(cw1.y, nw1, 24), 3);

            const int h_idx = blk * H_PER_BLK + h256_w;
            const bool charge = (sub_w == 0);
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) c0 * n_h256 + h_idx);
                    const float xs0 = charge ? (__ldg(Xs + (int64_t) c0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][0] += fmaf((float) (c_ab[nt][0] - 15 * c_h[nt][0]), xd0, xs0);
                    acc[nt][2] += fmaf((float) (c_ab[nt][2] - 15 * c_h[nt][2]), xd0, xs0);
                }
                if (c1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) c1 * n_h256 + h_idx);
                    const float xs1 = charge ? (__ldg(Xs + (int64_t) c1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[nt][1] += fmaf((float) (c_ab[nt][1] - 15 * c_h[nt][1]), xd1, xs1);
                    acc[nt][3] += fmaf((float) (c_ab[nt][3] - 15 * c_h[nt][3]), xd1, xs1);
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_out = (RED_B > STAGE_B) ? s_out_pad : reinterpret_cast<float *>(&s_ring[0][0][0]);
    static_assert(((RED_B > STAGE_B) ? sizeof(s_out_pad) : sizeof(s_ring)) >= (size_t) RED_B, "AIT2V reduction buffer overrun");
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

} // namespace ait2v_kern

void ggml_cuda_ait2v_mul_mat_f32_ex(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const int64_t n_h256 = K >> 8;
    const size_t base_xq_b = aitvl_pc::align256((size_t) N * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    GGML_ASSERT(base_xq_b > 0 && base_xd_b > 0 && scratch != nullptr && scratch_bytes >= base_b);

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const int fused_env = aitvl_sk::env_fused_prep_mode();
    const int n_slabs = (int) (M >> 4);

    if (N == 1) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        if (use_fused) {
            constexpr int WARPS = 4, SPLIT_K = 2, ROWS_CTA = (WARPS / SPLIT_K) * 8;
            const int tiles_m = (int) ((M + ROWS_CTA - 1) / ROWS_CTA);
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int ks = aitvl_sk::prepare_launch(tiles_m, ROWS_CTA, 1, (int) n_h256, 4, 4, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (ks > 1) {
                ait2v_kern::k_ait2v_n1_256_sk<WARPS, SPLIT_K, true><<<dim3(tiles_m, 1, ks), WARPS * 32, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) K);
            } else {
                ait2v_kern::k_ait2v_n1_256_sk<WARPS, SPLIT_K, true><<<tiles_m, WARPS * 32, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, nullptr, nullptr, Y, (int) M, (int) K);
            }
            return;
        }
        if (!pv.hit) {
            pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, 1, K, X, stream);
        }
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
                ait2v_kern::k_prep_h256_f32_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), 1), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
            }
        }
        if ((K & 511) == 0 && aitvl_sk::v0961_fast_enabled()) {
            constexpr int WARPS = 4, SPLIT_K = 2, ROWS_CTA = (WARPS / SPLIT_K) * 4;
            const int tiles_m = (int) ((M + ROWS_CTA - 1) / ROWS_CTA);
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int target_k = (tiles_m <= 512) ? 2 : 1;
            const int ks = aitvl_sk::prepare_launch_exact(tiles_m, ROWS_CTA, 1, (int) (K >> 9), target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            ait2v_kern::k_ait2v_n1_512_v2<WARPS, SPLIT_K><<<dim3(tiles_m, 1, ks), WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
        } else if ((K & 511) == 0 && aitvl_sk::env_ksplit_override() <= 1) {
            constexpr int WARPS = 4, SPLIT_K = 2, ROWS_CTA = (WARPS / SPLIT_K) * 4;
            ait2v_kern::k_ait2v_n1_512<WARPS, SPLIT_K><<<(int) ((M + ROWS_CTA - 1) / ROWS_CTA), WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, Y, (int) M, (int) K);
        } else {
            constexpr int WARPS = 4, SPLIT_K = 2, ROWS_CTA = (WARPS / SPLIT_K) * 8;
            const int tiles_m = (int) ((M + ROWS_CTA - 1) / ROWS_CTA);
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int ks = aitvl_sk::prepare_launch(tiles_m, ROWS_CTA, 1, (int) n_h256, 4, 4, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
            if (ks > 1) {
                ait2v_kern::k_ait2v_n1_256_sk<WARPS, SPLIT_K, false><<<dim3(tiles_m, 1, ks), WARPS * 32, 0, stream>>>(
                    W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) K);
            } else {
                ait2v_kern::k_ait2v_n1_256<WARPS, SPLIT_K><<<tiles_m, WARPS * 32, 0, stream>>>(
                    W, Xq, Xd, Xs, Y, (int) M, (int) K);
            }
        }
        return;
    }

    if (N <= 16) {
        auto pv = aitvl_pc::lookup(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        const bool use_fused = (!pv.hit) && (fused_env == 1);
        const int n_pad = (N <= 8) ? 8 : 16;
        const int tiles_m = n_slabs;
            const int target_k = ((n_slabs > 256 && N >= 9) ? 2 : ((n_slabs >= 128 && n_slabs <= 256 && (N <= 6 || N >= 9)) ? 3 : 1));
            float * parts = nullptr; uint32_t * locks = nullptr; int dev = 0;
            const int ks = aitvl_sk::prepare_launch_exact(tiles_m, 16, n_pad, (int) n_h256, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
        if (use_fused) {
            static std::atomic<bool> carved_16[GGML_CUDA_MAX_DEVICES];
            if (N > 8 && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && !carved_16[dev].load(std::memory_order_relaxed)) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
                    if (cudaFuncSetAttribute(ait2v_kern::k_ait2v_mma_256_sk<2, 4, 1, 4, true, true>,
                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
                        carved_16[dev].store(true, std::memory_order_relaxed);
                    }
                }
            }
            if (N <= 8) {
                ait2v_kern::k_ait2v_mma_256_sk<1, 4, 1, 4, false, true><<<dim3(tiles_m, 1, ks), 128, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait2v_kern::k_ait2v_mma_256_sk<2, 4, 1, 4, true, true><<<dim3(tiles_m, 1, ks), 128, 0, stream>>>(
                    W, X, nullptr, nullptr, nullptr, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
            return;
        }
        if (!pv.hit) {
            pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
        }
        uint8_t * pb = pv.from_cache ? pv.base : scr_base;
        const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
        const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
        int8_t * Xq = reinterpret_cast<int8_t *>(pb);
        float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
        float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
        if (!pv.hit) {
            ait2v_kern::k_prep_h256_f32_q8<<<dim3((unsigned) ((n_h256 + 3) / 4), (unsigned) N), 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
        }
        if (aitvl_sk::v0961_fast_enabled()) {
            const bool r512 = (K & 511) == 0;
            const int n_blk_v2 = (int) (K / (r512 ? 512 : 256));
            const int target_k_v2 = (n_slabs <= 256) ? 2 : 1;
            float * parts_v2 = nullptr; uint32_t * locks_v2 = nullptr; int dev_v2 = 0;
            const int ks_v2 = aitvl_sk::prepare_launch_exact(n_slabs, 16, n_pad, n_blk_v2, target_k_v2, scr_base, scratch_bytes, base_b, stream, parts_v2, locks_v2, dev_v2);
            if (N <= 8) {
                if (r512) {
                    static std::atomic<uint32_t> c512_1{0};
                    aitvl_sk::set_l1_preserving_carveout(ait2v_kern::k_ait2v_imma_v2<512, 1>, 128, c512_1, stream);
                    ait2v_kern::k_ait2v_imma_v2<512, 1><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts_v2, locks_v2, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    static std::atomic<uint32_t> c256_1{0};
                    aitvl_sk::set_l1_preserving_carveout(ait2v_kern::k_ait2v_imma_v2<256, 1>, 128, c256_1, stream);
                    ait2v_kern::k_ait2v_imma_v2<256, 1><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts_v2, locks_v2, Y, (int) M, (int) N, (int) K, ldy);
                }
            } else {
                if (r512) {
                    static std::atomic<uint32_t> c512_2{0};
                    aitvl_sk::set_l1_preserving_carveout(ait2v_kern::k_ait2v_imma_v2<512, 2>, 128, c512_2, stream);
                    ait2v_kern::k_ait2v_imma_v2<512, 2><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts_v2, locks_v2, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    static std::atomic<uint32_t> c256_2{0};
                    aitvl_sk::set_l1_preserving_carveout(ait2v_kern::k_ait2v_imma_v2<256, 2>, 128, c256_2, stream);
                    ait2v_kern::k_ait2v_imma_v2<256, 2><<<dim3(n_slabs, 1, ks_v2), 128, 0, stream>>>(W, Xq, Xd, Xs, parts_v2, locks_v2, Y, (int) M, (int) N, (int) K, ldy);
                }
            }
            return;
        }
        if (ks > 1) {
            if (N <= 8) {
                ait2v_kern::k_ait2v_mma_256_sk<1, 4, 1, 4, false, false><<<dim3(tiles_m, 1, ks), 128, 0, stream>>>(
                    W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait2v_kern::k_ait2v_mma_256_sk<2, 4, 1, 4, true, false><<<dim3(tiles_m, 1, ks), 128, 0, stream>>>(
                    W, nullptr, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
        } else {
            if (N <= 8) {
                ait2v_kern::k_ait2v_mma_256<1, 4, 2, 4, false><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                    W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                ait2v_kern::k_ait2v_mma_256<2, 4, 2, 4, true><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                    W, Xq, Xd, Xs, Y, (int) M, (int) N, (int) K, ldy);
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
        const dim3 pg((unsigned) ((n_h256 + 3) / 4), (unsigned) N);
        ait2v_kern::k_prep_h256_f32_q8<<<pg, 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);
    }

    for (int64_t n0 = 0; n0 < N; n0 += 16) {
        const int nc = (int) std::min<int64_t>(16, N - n0);
        const int8_t * Xq_c = Xq + n0 * K;
        const float  * Xd_c = Xd + n0 * n_h256;
        const float  * Xs_c = Xs + n0 * n_h256;
        float        * Y_c  = Y  + n0 * ldy;
        if (nc <= 8) {
            ait2v_kern::k_ait2v_mma_256<1, 4, 2, 4, false><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            ait2v_kern::k_ait2v_mma_256<2, 4, 2, 4, true><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
}

void ggml_cuda_ait2v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait2v_mul_mat_f32_ex(W, X, Y, M, N, K, ldy, scratch, scratch_bytes, nullptr, stream);
}

namespace ait2v_kern {

// Fused, CUDA-graph-safe MoE MUL_MAT_ID kernel for K % 256 == 0 (handles K=768, K=4096, etc.).
template <int WARPS, int SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32) k_ait2v_mmid_256(
        const uint8_t * __restrict__ W_base, const int8_t * __restrict__ Xq_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    const int64_t s   = (int64_t) blockIdx.y;
    const int64_t tok = tok0 + (int64_t) blockIdx.z;
    const int rows_per_cta = (WARPS / SPLIT_K) * 8;
    const int row_base = blockIdx.x * rows_per_cta;
    float * Y_out = Y_base + tok * y_nb2_f + s * y_nb1_f;
    const int32_t ex = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= n_expert) {
        if ((int) threadIdx.x < rows_per_cta) {
            const int rr = row_base + (int) threadIdx.x;
            if (rr < M) Y_out[rr] = 0.0f;
        }
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 2, t = lane & 3;
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    const int row = row_base + r_grp * 8 + grp;
    if (row >= M) return;

    const int n_h256 = K >> 8;
    const int64_t x_row = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const uint8_t * W  = W_base  + (size_t) ex * exp_bytes;
    const int8_t  * Xq = Xq_base + x_row * K;
    const float   * Xd = Xd_base + x_row * n_h256;
    const float   * Xs = Xs_base + x_row * n_h256;

    const int slab  = row >> 4;
    const int r_loc = row & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const uint8_t  * slab_ptr = W + (size_t) slab * slab_b;
    const uint32_t * tails    = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
    const half     * d_row    = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);
    const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
    const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);

    const int per_k = (n_h256 + SPLIT_K - 1) / SPLIT_K;
    const int b0 = k_id * per_k, b1 = min(n_h256, b0 + per_k);
    const int lane0 = grp << 2, next_lane = lane0 | ((t + 1) & 3);
    constexpr float NEG_C = -AIT2V_CENTRE;
    float acc = 0.0f;

    if (b0 < b1) {
        uint32_t seam_word = 0u;
        if (t == 3) {
            seam_word = (b1 < n_h256)
                ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 4))
                : __ldg(tails + r_loc);
        }
        uint4 wv = ld_cs_u4(W_row + b0 * 4 + t);
        for (int b = b0; b < b1; ++b) {
            const bool has_next = (b + 1 < b1);
            uint4 wv_next;
            if (has_next) wv_next = ld_cs_u4(W_row + (b + 1) * 4 + t);
            const uint4 * Xb = X_all + b * 16 + t * 4;
            const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
            int dp = 0;
            dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
            const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
            const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
            const uint32_t w_after = (t < 3) ? w_shfl : (has_next ? w_nxt0 : seam_word);
            dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
            acc = fmaf((float) dp, __ldg(Xd + b), acc);
            if (t == 0) acc = fmaf(__ldg(Xs + b), NEG_C, acc);
            wv = wv_next;
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][8];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        Y_out[row] = tot * __half2float(__ldg(d_row + r_loc));
    }
#endif
}

template <int WARPS, int SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32) k_ait2v_mmid_512(
        const uint8_t * __restrict__ W_base, const int8_t * __restrict__ Xq_base,
        const float * __restrict__ Xd_base, const float * __restrict__ Xs_base,
        const uint8_t * __restrict__ ids_raw, float * __restrict__ Y_base,
        int M, int K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t tok0, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1_f, int64_t y_nb2_f) {
#if __CUDA_ARCH__ >= 800
    const int64_t s   = (int64_t) blockIdx.y;
    const int64_t tok = tok0 + (int64_t) blockIdx.z;
    const int rows_per_cta = (WARPS / SPLIT_K) * 4;
    const int row_base = blockIdx.x * rows_per_cta;
    float * Y_out = Y_base + tok * y_nb2_f + s * y_nb1_f;
    const int32_t ex = *reinterpret_cast<const int32_t *>(ids_raw + tok * ids_nb1 + s * ids_nb0);
    if (ex < 0 || ex >= n_expert) {
        if ((int) threadIdx.x < rows_per_cta) {
            const int rr = row_base + (int) threadIdx.x;
            if (rr < M) Y_out[rr] = 0.0f;
        }
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grp = lane >> 3, t = lane & 7;
    const int k_id = warp % SPLIT_K, r_grp = warp / SPLIT_K;
    const int row = row_base + r_grp * 4 + grp;
    if (row >= M) return;

    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const int64_t x_row = tok * ne11 + ((ne11 == 1) ? 0 : s);
    const uint8_t * W  = W_base  + (size_t) ex * exp_bytes;
    const int8_t  * Xq = Xq_base + x_row * K;
    const float   * Xd = Xd_base + x_row * n_h256;
    const float   * Xs = Xs_base + x_row * n_h256;

    const int slab  = row >> 4;
    const int r_loc = row & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) (K >> 2);
    const size_t slab_b = pay_b + 96u;
    const uint8_t  * slab_ptr = W + (size_t) slab * slab_b;
    const uint32_t * tails    = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b);
    const half     * d_row    = reinterpret_cast<const half     *>(slab_ptr + pay_b + 64u);
    const uint4 * W_row = reinterpret_cast<const uint4 *>(slab_ptr + (size_t) r_loc * (size_t) (K >> 2));
    const uint4 * X_all = reinterpret_cast<const uint4 *>(Xq);

    const int per_k = (n_blk + SPLIT_K - 1) / SPLIT_K;
    const int b0 = k_id * per_k, b1 = min(n_blk, b0 + per_k);
    const int lane0 = grp << 3, next_lane = lane0 | ((t + 1) & 7);
    constexpr float NEG_C = -AIT2V_CENTRE;
    float acc = 0.0f;

    if (b0 < b1) {
        uint32_t seam_word = 0u;
        if (t == 7) {
            seam_word = (b1 < n_blk)
                ? __ldg(reinterpret_cast<const uint32_t *>(W_row + b1 * 8))
                : __ldg(tails + r_loc);
        }
        uint4 wv = ld_cs_u4(W_row + b0 * 8 + t);
        for (int b = b0; b < b1; ++b) {
            const bool has_next = (b + 1 < b1);
            uint4 wv_next;
            if (has_next) wv_next = ld_cs_u4(W_row + (b + 1) * 8 + t);
            const uint4 * Xb = X_all + b * 32 + t * 4;
            const uint4 x0 = __ldg(Xb + 0), x1 = __ldg(Xb + 1), x2 = __ldg(Xb + 2), x3 = __ldg(Xb + 3);
            int dp = 0;
            dp = dp4a_u8s8(decode_q4(wv.x),                            x0.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y,  8)), x0.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 16)), x0.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.x, wv.y, 24)), x0.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.y),                            x1.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z,  8)), x1.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 16)), x1.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.y, wv.z, 24)), x1.w, dp);
            dp = dp4a_u8s8(decode_q4(wv.z),                            x2.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w,  8)), x2.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 16)), x2.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.z, wv.w, 24)), x2.w, dp);
            const uint32_t w_shfl  = __shfl_sync(0xFFFFFFFFu, wv.x, next_lane);
            const uint32_t w_nxt0  = __shfl_sync(0xFFFFFFFFu, has_next ? wv_next.x : seam_word, lane0);
            const uint32_t w_after = (t < 7) ? w_shfl : (has_next ? w_nxt0 : seam_word);
            dp = dp4a_u8s8(decode_q4(wv.w),                               x3.x, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after,  8)), x3.y, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 16)), x3.z, dp);
            dp = dp4a_u8s8(decode_q4(__funnelshift_r(wv.w, w_after, 24)), x3.w, dp);
            const int hi = b * 2 + (t >> 2);
            acc = fmaf((float) dp, __ldg(Xd + hi), acc);
            if ((t & 3) == 0 && hi < n_h256) acc = fmaf(__ldg(Xs + hi), NEG_C, acc);
            wv = wv_next;
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    __shared__ float s_p[WARPS / SPLIT_K][SPLIT_K][4];
    if (t == 0) s_p[r_grp][k_id][grp] = acc;
    __syncthreads();
    if (k_id == 0 && t == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) tot += s_p[r_grp][k][grp];
        Y_out[row] = tot * __half2float(__ldg(d_row + r_loc));
    }
#endif
}

} // namespace ait2v_kern

void ggml_cuda_ait2v_mul_mat_id_f32_ex(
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
    uint8_t * base = pv.from_cache ? pv.base : static_cast<uint8_t *>(scratch);
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t  * Xq   = reinterpret_cast<int8_t *>(base);
    float   * Xd   = reinterpret_cast<float  *>(base + xq_b);
    float   * Xs   = reinterpret_cast<float  *>(base + xq_b + xd_b);

    if (!pv.hit) {
        for (int64_t y0 = 0; y0 < n_x; y0 += 65535) {
            const int ny = (int) std::min<int64_t>(65535, n_x - y0);
            const dim3 pg((unsigned) ((n_h256 + 3) / 4), (unsigned) ny);
            ait2v_kern::k_prep_h256_f32_q8<<<pg, 128, 0, stream>>>(
                X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
        }
    }

    constexpr int WARPS = 4, SPLIT_K = 2;
    for (int64_t tok0 = 0; tok0 < n_tok; tok0 += 65535) {
        const int nt = (int) std::min<int64_t>(65535, n_tok - tok0);
        if ((K & 511) == 0) {
            const int rows_per_cta = (WARPS / SPLIT_K) * 4;
            const dim3 g((unsigned) ((M + rows_per_cta - 1) / rows_per_cta), (unsigned) n_used, (unsigned) nt);
            ait2v_kern::k_ait2v_mmid_512<WARPS, SPLIT_K><<<g, WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        } else {
            const int rows_per_cta = (WARPS / SPLIT_K) * 8;
            const dim3 g((unsigned) ((M + rows_per_cta - 1) / rows_per_cta), (unsigned) n_used, (unsigned) nt);
            ait2v_kern::k_ait2v_mmid_256<WARPS, SPLIT_K><<<g, WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, ids_raw, Y, (int) M, (int) K, n_expert, exp_bytes,
                ne11, tok0, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f);
        }
    }
}

void ggml_cuda_ait2v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    ggml_cuda_ait2v_mul_mat_id_f32_ex(
        W, X, ids_raw, Y, M, K, n_expert, exp_bytes, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, scratch, scratch_bytes, nullptr, stream);
}
