// =================================================================================================
// GGML_TYPE_AIT2V (type 134, 2.002 bpw): Linear Row-Stream IH4_ROT_0C Ampere Kernels
//   - Per 16-row slab: [W_pay: 16*(K/4) B][W_tail: 16*u32][D_row: 16*f16] (row_size = K/4 + 6 B)
//   - Native K % 256 == 0 (handles both K % 512 == 0 and K % 512 == 256, e.g. K=768, 10496).
//   - N = 1: dp4a.u32.s32 contiguous-slice SK=2 (0 spills)
//   - N = 4, 6, 8, 16: mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (lb4 at N=8 -> 0 spills CUDA 12.6!)
//   - Zero competitor names.
// =================================================================================================

#include "aitvl.cuh"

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

} // namespace ait2v_kern

void ggml_cuda_ait2v_mul_mat_f32(
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && N > 0);
    const int64_t n_h256 = K >> 8;
    const size_t xq_b = ((size_t) N * (size_t) K + 255u) & ~255u;
    const size_t xd_b = ((size_t) N * (size_t) n_h256 * sizeof(float) + 255u) & ~255u;
    GGML_ASSERT(scratch != nullptr && scratch_bytes >= xq_b + 2u * xd_b);

    uint8_t * base = static_cast<uint8_t *>(scratch);
    int8_t * Xq = reinterpret_cast<int8_t *>(base);
    float  * Xd = reinterpret_cast<float  *>(base + xq_b);
    float  * Xs = reinterpret_cast<float  *>(base + xq_b + xd_b);

    const dim3 pg((unsigned) ((n_h256 + 3) / 4), (unsigned) N);
    ait2v_kern::k_prep_h256_f32_q8<<<pg, 128, 0, stream>>>(X, Xq, Xd, Xs, (int) K);

    const int n_slabs = (int) (M >> 4);
    if (N == 1) {
        if ((K & 511) == 0) {
            constexpr int WARPS = 4, SPLIT_K = 2;
            const int rows_per_cta = (WARPS / SPLIT_K) * 4;
            ait2v_kern::k_ait2v_n1_512<WARPS, SPLIT_K><<<(int) ((M + rows_per_cta - 1) / rows_per_cta), WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, Y, (int) M, (int) K);
        } else {
            constexpr int WARPS = 4, SPLIT_K = 2;
            const int rows_per_cta = (WARPS / SPLIT_K) * 8;
            ait2v_kern::k_ait2v_n1_256<WARPS, SPLIT_K><<<(int) ((M + rows_per_cta - 1) / rows_per_cta), WARPS * 32, 0, stream>>>(
                W, Xq, Xd, Xs, Y, (int) M, (int) K);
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
            // MIN_B = 4 (lb4) eliminates the 32 B stack spill seen with lb3 under CUDA 12.6!
            ait2v_kern::k_ait2v_mma_256<1, 4, 2, 4, false><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        } else {
            // INLINE_B = true keeps N=16 spill-free under CUDA 12.6.
            ait2v_kern::k_ait2v_mma_256<2, 4, 2, 4, true><<<(n_slabs + 1) / 2, 128, 0, stream>>>(
                W, Xq_c, Xd_c, Xs_c, Y_c, (int) M, nc, (int) K, ldy);
        }
    }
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

void ggml_cuda_ait2v_mul_mat_id_f32(
        const uint8_t * W, const float * X, const uint8_t * ids_raw, float * Y,
        int64_t M, int64_t K, int64_t n_expert, size_t exp_bytes,
        int64_t ne11, int64_t n_tok, int64_t n_used,
        int64_t ids_nb0, int64_t ids_nb1, int64_t y_nb1_f, int64_t y_nb2_f,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    GGML_ASSERT((M % 16) == 0 && (K % 256) == 0 && n_tok > 0 && n_used > 0 && ne11 > 0);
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
        const dim3 pg((unsigned) ((n_h256 + 3) / 4), (unsigned) ny);
        ait2v_kern::k_prep_h256_f32_q8<<<pg, 128, 0, stream>>>(
            X + y0 * K, Xq + y0 * K, Xd + y0 * n_h256, Xs + y0 * n_h256, (int) K);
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
