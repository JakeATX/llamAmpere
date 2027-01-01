#include "ai-highprec-act.cuh"
#include "ai8h-common.cuh"
#include "ai65-dec.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<uint64_t> g_hp_act_fires[2] = { { 0 }, { 0 } }; // 0=AI8H, 1=AI65NL

static inline bool hp_env_flag(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_on;
    }
    return std::atoi(v) != 0;
}

static inline bool hp_name_is_head(const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    if (std::strcmp(name, "output.weight") == 0 ||
            std::strncmp(name, "output.weight.", 14) == 0 ||
            std::strcmp(name, "draft_vocab_prefix_head") == 0) {
        return true;
    }
    return std::strstr(name, "shared_head_head") != nullptr ||
           std::strstr(name, "shared_head.head") != nullptr;
}

static inline bool hp_is_head_tensor(const ggml_tensor * src0) {
    for (const ggml_tensor * t = src0; t != nullptr; t = t->view_src) {
        if (hp_name_is_head(t->name)) {
            return true;
        }
    }
    return false;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ int8_t hp_quant_s8(float v, float inv_d) {
    int q = __float2int_rn(v * inv_d);
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

static __device__ __forceinline__ uint32_t hp_pack4_i8(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(a3)) << 24);
}

static __device__ __forceinline__ void hp_ldmatrix_x4(uint32_t (&r)[4], const void * smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#else
    (void) smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

static __device__ __forceinline__ void hp_ldmatrix_x2(uint32_t (&r)[2], const void * smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(s));
#else
    (void) smem_ptr;
    r[0] = r[1] = 0u;
#endif
}

static __device__ __forceinline__ void hp_mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
#else
    __trap(); (void) d; (void) a; (void) b0; (void) b1; (void) magic;
#endif
}

static __device__ __forceinline__ void hp_mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap(); (void) d; (void) a; (void) b0; (void) b1;
#endif
}

// Fused orthogonal Hadamard rotation (D + FWHT_RB) + 2-pass residual INT8 quantization
// per 128-element group:
//   x_rot ~= s_hi * q_hi + s_lo * q_lo  (|err| <= amax / 64,516 ~= 2^-16 * amax)
// Stores interleaved columns [2*t + 0] = q_hi, [2*t + 1] = q_lo in linear K order, and
// transposed paired scales Xs[u * xs_stride + 2*t + {0,1}] = (s_hi_eff, s_lo_eff).
template <int RB, bool FOLD_DIV16>
__global__ void __launch_bounds__(128) k_hp_rot_quant_resid(
        const float * __restrict__ src,
        int8_t      * __restrict__ x_q,
        float       * __restrict__ x_s,
        int K,
        int ne11,
        int ne12,
        int t_base,
        int nt,
        int xs_stride,
        int64_t s11,
        int64_t s12,
        int64_t s13) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int b0      = warp_id * RB;
    const int t_local = blockIdx.y;
    if (b0 >= K || t_local >= nt) {
        return;
    }

    const int t_global = t_base + t_local;
    int64_t src_off;
    if (s11 == static_cast<int64_t>(K) &&
        s12 == static_cast<int64_t>(ne11) * K &&
        s13 == static_cast<int64_t>(ne11) * ne12 * K) {
        src_off = static_cast<int64_t>(t_global) * K;
    } else {
        const int i11 = t_global % ne11;
        const int rem = t_global / ne11;
        const int i12 = rem % ne12;
        const int i13 = rem / ne12;
        src_off = static_cast<int64_t>(i11) * s11 +
                  static_cast<int64_t>(i12) * s12 +
                  static_cast<int64_t>(i13) * s13;
    }

    const float * xp = src + src_off + b0;
    constexpr int   VPT         = RB / 32; // 4 or 8
    constexpr int   GROUP_LANES = 128 / VPT; // 32 for RB=128, 16 for RB=256
    constexpr float NORM        = (RB == 256) ? 0.0625f : 0.08838834764831844f;
    constexpr float SCALE_FOLD  = FOLD_DIV16 ? (1.0f / 16.0f) : 1.0f;

    float v[VPT];
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u);
    if constexpr (VPT == 4) {
        const float4 f4 = aligned16
            ? *reinterpret_cast<const float4 *>(xp + 4 * lane)
            : make_float4(xp[4 * lane + 0], xp[4 * lane + 1], xp[4 * lane + 2], xp[4 * lane + 3]);
        v[0] = f4.x * ai8h_sign_mult(4 * lane + 0);
        v[1] = f4.y * ai8h_sign_mult(4 * lane + 1);
        v[2] = f4.z * ai8h_sign_mult(4 * lane + 2);
        v[3] = f4.w * ai8h_sign_mult(4 * lane + 3);
    } else {
        const float4 f4a = aligned16
            ? *reinterpret_cast<const float4 *>(xp + 8 * lane + 0)
            : make_float4(xp[8 * lane + 0], xp[8 * lane + 1], xp[8 * lane + 2], xp[8 * lane + 3]);
        const float4 f4b = aligned16
            ? *reinterpret_cast<const float4 *>(xp + 8 * lane + 4)
            : make_float4(xp[8 * lane + 4], xp[8 * lane + 5], xp[8 * lane + 6], xp[8 * lane + 7]);
        v[0] = f4a.x * ai8h_sign_mult(8 * lane + 0);
        v[1] = f4a.y * ai8h_sign_mult(8 * lane + 1);
        v[2] = f4a.z * ai8h_sign_mult(8 * lane + 2);
        v[3] = f4a.w * ai8h_sign_mult(8 * lane + 3);
        v[4] = f4b.x * ai8h_sign_mult(8 * lane + 4);
        v[5] = f4b.y * ai8h_sign_mult(8 * lane + 5);
        v[6] = f4b.z * ai8h_sign_mult(8 * lane + 6);
        v[7] = f4b.w * ai8h_sign_mult(8 * lane + 7);
    }

    ai8h_warp_fwht<RB>(v, lane);

    // Pass 1: coarse symmetric INT8 over each 128-element group
    float amax_hi = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        v[i] *= NORM;
        amax_hi = fmaxf(amax_hi, fabsf(v[i]));
    }
#pragma unroll
    for (int m = 1; m < GROUP_LANES; m <<= 1) {
        amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xffffffffu, amax_hi, m));
    }

    const bool  ok_hi  = isfinite(amax_hi) && (amax_hi > 1e-35f);
    const float s_hi   = ok_hi ? (amax_hi * (1.0f / 127.0f)) : (isfinite(amax_hi) ? 0.0f : amax_hi);
    const float inv_hi = ok_hi ? (127.0f / amax_hi) : 0.0f;

    int8_t q_hi[VPT];
    float  res[VPT];
    float  amax_lo = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int8_t qi = ok_hi ? hp_quant_s8(v[i], inv_hi) : static_cast<int8_t>(0);
        q_hi[i] = qi;
        res[i]  = ok_hi ? fmaf(-static_cast<float>(qi), s_hi, v[i]) : 0.0f;
        amax_lo = fmaxf(amax_lo, fabsf(res[i]));
    }

    // Pass 2: fine residual symmetric INT8 over the exact same 128-element group
#pragma unroll
    for (int m = 1; m < GROUP_LANES; m <<= 1) {
        amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xffffffffu, amax_lo, m));
    }

    const bool  ok_lo  = ok_hi && isfinite(amax_lo) && (amax_lo > 1e-35f);
    const float s_lo   = ok_lo ? (amax_lo * (1.0f / 127.0f)) : 0.0f;
    const float inv_lo = ok_lo ? (127.0f / amax_lo) : 0.0f;

    int8_t q_lo[VPT];
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        q_lo[i] = ok_lo ? hp_quant_s8(res[i], inv_lo) : static_cast<int8_t>(0);
    }

    int8_t * qp_hi = x_q + static_cast<size_t>(2 * t_local + 0) * K + b0;
    int8_t * qp_lo = x_q + static_cast<size_t>(2 * t_local + 1) * K + b0;
    if constexpr (VPT == 4) {
        *reinterpret_cast<uint32_t *>(qp_hi + 4 * lane) = hp_pack4_i8(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
        *reinterpret_cast<uint32_t *>(qp_lo + 4 * lane) = hp_pack4_i8(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
    } else {
        const uint32_t hi0 = hp_pack4_i8(q_hi[0], q_hi[1], q_hi[2], q_hi[3]);
        const uint32_t hi1 = hp_pack4_i8(q_hi[4], q_hi[5], q_hi[6], q_hi[7]);
        const uint32_t lo0 = hp_pack4_i8(q_lo[0], q_lo[1], q_lo[2], q_lo[3]);
        const uint32_t lo1 = hp_pack4_i8(q_lo[4], q_lo[5], q_lo[6], q_lo[7]);
        *reinterpret_cast<uint2 *>(qp_hi + 8 * lane) = make_uint2(hi0, hi1);
        *reinterpret_cast<uint2 *>(qp_lo + 8 * lane) = make_uint2(lo0, lo1);
    }

    if ((lane & (GROUP_LANES - 1)) == 0) {
        const int g_idx = (b0 >> 7) + (lane / GROUP_LANES);
        float * xs_p = x_s + static_cast<size_t>(g_idx) * xs_stride + static_cast<size_t>(2 * t_local);
        *reinterpret_cast<float2 *>(xs_p) = make_float2(s_hi * SCALE_FOLD, s_lo * SCALE_FOLD);
    }
}

static inline void launch_hp_rot_quant_resid(
        const float * src,
        int8_t      * x_q,
        float       * x_s,
        int K,
        int ne11,
        int ne12,
        int t_base,
        int nt,
        int xs_stride,
        int64_t s11,
        int64_t s12,
        int64_t s13,
        bool fold_div16,
        cudaStream_t stream) {
    const int rb = ((K & 255) == 0) ? 256 : 128;
    const int n_blocks_k = K / rb;
    constexpr int WARPS = 4;
    const dim3 grid((n_blocks_k + WARPS - 1) / WARPS, nt);
    const dim3 block(32 * WARPS);
    if (rb == 256) {
        if (fold_div16) {
            k_hp_rot_quant_resid<256, true ><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, t_base, nt, xs_stride, s11, s12, s13);
        } else {
            k_hp_rot_quant_resid<256, false><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, t_base, nt, xs_stride, s11, s12, s13);
        }
    } else {
        if (fold_div16) {
            k_hp_rot_quant_resid<128, true ><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, t_base, nt, xs_stride, s11, s12, s13);
        } else {
            k_hp_rot_quant_resid<128, false><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, t_base, nt, xs_stride, s11, s12, s13);
        }
    }
}

__global__ void __launch_bounds__(256) k_hp_splitk_reduce(
        const float * __restrict__ y_part,
        float       * __restrict__ Y,
        int total_f4,
        int sk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_f4) {
        return;
    }
    const float4 * src4 = reinterpret_cast<const float4 *>(y_part);
    float4 acc = src4[idx];
    for (int k = 1; k < sk; ++k) {
        const float4 v = src4[static_cast<size_t>(k) * total_f4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    reinterpret_cast<float4 *>(Y)[idx] = acc;
}

// =================================================================================================
// AI8H Fused Dual-Pass Residual-INT8 IMMA Kernel (MT=1 per warp, 0 register spills)
// =================================================================================================
template <int BM, int BN_COL, int WARP_M, int WARP_N, int MIN_CTAS>
__global__ void __launch_bounds__(32 * WARP_M * WARP_N, MIN_CTAS)
k_hp_ai8h_imma(
        const void   * __restrict__ w_base,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        float        * __restrict__ Y,
        int M,
        int K,
        int N_tok,
        int xs_stride) {
    static_assert(BM == WARP_M * 16, "MT must be 1");
    static_assert((BN_COL % (WARP_N * 8)) == 0, "BN_COL must divide cleanly across WARP_N x 8");
    constexpr int W_SLABS = BM / 16;
    constexpr int NT      = (BN_COL / WARP_N) / 8;
    constexpr int THREADS = WARP_M * WARP_N * 32;

    struct SmemLayout {
        Ai8hSmemUnit w[2][W_SLABS];
        uint4        x[2][BN_COL][8];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    SmemLayout & smem = *reinterpret_cast<SmemLayout *>(smem_raw);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int wm    = warp / WARP_N;
    const int wn    = warp % WARP_N;
    const int nb0   = wn * (NT * 8);

    const int ng         = M >> 4;
    const int n_units    = K >> 7;
    const int g0         = static_cast<int>(blockIdx.x) * W_SLABS;
    const int N_col      = N_tok * 2;
    const int dense_col0 = static_cast<int>(blockIdx.y) * BN_COL;
    if (g0 >= ng || dense_col0 >= N_col) {
        return;
    }
    const int tile_col_valid = min(BN_COL, N_col - dense_col0);

    const int sk_id   = static_cast<int>(blockIdx.z);
    const int sk_num  = static_cast<int>(gridDim.z);
    const int u_begin = (n_units * sk_id) / sk_num;
    const int u_end   = (n_units * (sk_id + 1)) / sk_num;
    if (u_begin >= u_end) {
        return;
    }

    const size_t    slab_bytes = static_cast<size_t>(n_units) * AI8H_UNIT_BYTES;
    const uint8_t * w_ptr      = reinterpret_cast<const uint8_t *>(w_base);
    float         * Y_out      = Y + static_cast<size_t>(sk_id) * static_cast<size_t>(N_tok) * M;

    float c_acc[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c_acc[nt][0] = 0.0f;
        c_acc[nt][1] = 0.0f;
    }

    const bool w_ds_valid = (tid < W_SLABS * 4) && ((g0 + (tid >> 2)) < ng);
    const int  w_ds_slab  = tid >> 2;
    const int  w_ds_word4 = tid & 3;

    auto issue_stage = [&](int st, int u) {
        const size_t u_off = static_cast<size_t>(u) * AI8H_UNIT_BYTES;
        if (tid < W_SLABS * 4) {
            const uint8_t * src = w_ds_valid
                ? (w_ptr + static_cast<size_t>(g0 + w_ds_slab) * slab_bytes + u_off + static_cast<size_t>(w_ds_word4) * 16)
                : w_ptr;
            rq4::cp_async16(reinterpret_cast<uint4 *>(smem.w[st][w_ds_slab].ds) + w_ds_word4, src, w_ds_valid);
        }
        constexpr int W_TOTAL = W_SLABS * 128;
#pragma unroll
        for (int idx = 0; idx < W_TOTAL; idx += THREADS) {
            const int i = idx + tid;
            if (i < W_TOTAL) {
                const int  s     = i >> 7;
                const int  qidx  = i & 127;
                const bool valid = (g0 + s) < ng;
                const uint8_t * src = valid
                    ? (w_ptr + static_cast<size_t>(g0 + s) * slab_bytes + u_off + AI8H_SCALE_BYTES + static_cast<size_t>(qidx) * 16)
                    : w_ptr;
                rq4::cp_async16(&reinterpret_cast<uint4 *>(smem.w[st][s].q)[qidx], src, valid);
            }
        }
        constexpr int X_TOTAL = BN_COL * 8;
        const size_t  x_u_off = static_cast<size_t>(u) * 128;
#pragma unroll
        for (int idx = 0; idx < X_TOTAL; idx += THREADS) {
            const int i = idx + tid;
            if (i < X_TOTAL) {
                const int  col = i >> 3;
                const int  k16 = i & 7;
                const bool ok  = col < tile_col_valid;
                const uint4 * src = ok
                    ? reinterpret_cast<const uint4 *>(Xq + static_cast<size_t>(dense_col0 + col) * K + x_u_off + static_cast<size_t>(k16) * 16)
                    : reinterpret_cast<const uint4 *>(Xq);
                rq4::cp_async16(&smem.x[st][col][k16 ^ (col & 7)], src, ok);
            }
        }
    };

    issue_stage(0, u_begin);
    rq4::cp_async_commit();

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    int st = 0;
    for (int u = u_begin; u < u_end; ++u) {
        if (u + 1 < u_end) {
            issue_stage(st ^ 1, u + 1);
            rq4::cp_async_commit();
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t ds0 = smem.w[st][wm].ds[group + 0];
        const uint32_t ds1 = smem.w[st][wm].ds[group + 8];
        const float    dw0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0 & 0xFFFFu)));
        const float    dw1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1 & 0xFFFFu)));

        const float * xs_u = Xs + static_cast<size_t>(u) * xs_stride;
        float s_hi[NT], s_lo[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col_local = nb0 + nt * 8 + tid4 * 2;
            if (col_local < tile_col_valid) {
                const float2 s2 = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col_local));
                s_hi[nt] = s2.x;
                s_lo[nt] = s2.y;
            } else {
                s_hi[nt] = 0.0f;
                s_lo[nt] = 0.0f;
            }
        }

#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int   sh = 16 + (j << 2);
            const float s0 = dw0 * ai8h_u4_p1_to_f32(ds0 >> sh);
            const float s1 = dw1 * ai8h_u4_p1_to_f32(ds1 >> sh);

            uint32_t a_frag[4];
            hp_ldmatrix_x4(a_frag, &smem.w[st][wm].q[2 * j + (lane >> 4)][lane & 15]);

            if constexpr (NT == 1) {
                const int n_row = nb0 + (lane & 7);
                const int k16_b = 2 * j + ((lane >> 3) & 1);
                uint32_t b_frag[2];
                hp_ldmatrix_x2(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);

                int p0[4];
                hp_mma_s8_magic(p0, a_frag, b_frag[0], b_frag[1], MAGIC_I2F);

                const float fh0 = __int_as_float(p0[0]) - MAGIC_SUB;
                const float fl0 = __int_as_float(p0[1]) - MAGIC_SUB;
                const float fh1 = __int_as_float(p0[2]) - MAGIC_SUB;
                const float fl1 = __int_as_float(p0[3]) - MAGIC_SUB;
                c_acc[0][0] = fmaf(s0, fmaf(fh0, s_hi[0], fl0 * s_lo[0]), c_acc[0][0]);
                c_acc[0][1] = fmaf(s1, fmaf(fh1, s_hi[0], fl1 * s_lo[0]), c_acc[0][1]);
            } else {
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    if (nb0 + np * 16 >= tile_col_valid) {
                        break;
                    }
                    const int n_row = nb0 + np * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int k16_b = 2 * j + ((lane >> 3) & 1);
                    uint32_t b_frag[4];
                    hp_ldmatrix_x4(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);

                    int p0[4], p1[4];
                    hp_mma_s8_magic(p0, a_frag, b_frag[0], b_frag[1], MAGIC_I2F);
                    hp_mma_s8_magic(p1, a_frag, b_frag[2], b_frag[3], MAGIC_I2F);

                    const float fh00 = __int_as_float(p0[0]) - MAGIC_SUB;
                    const float fl00 = __int_as_float(p0[1]) - MAGIC_SUB;
                    const float fh01 = __int_as_float(p0[2]) - MAGIC_SUB;
                    const float fl01 = __int_as_float(p0[3]) - MAGIC_SUB;
                    c_acc[2 * np + 0][0] = fmaf(s0, fmaf(fh00, s_hi[2 * np + 0], fl00 * s_lo[2 * np + 0]), c_acc[2 * np + 0][0]);
                    c_acc[2 * np + 0][1] = fmaf(s1, fmaf(fh01, s_hi[2 * np + 0], fl01 * s_lo[2 * np + 0]), c_acc[2 * np + 0][1]);

                    const float fh10 = __int_as_float(p1[0]) - MAGIC_SUB;
                    const float fl10 = __int_as_float(p1[1]) - MAGIC_SUB;
                    const float fh11 = __int_as_float(p1[2]) - MAGIC_SUB;
                    const float fl11 = __int_as_float(p1[3]) - MAGIC_SUB;
                    c_acc[2 * np + 1][0] = fmaf(s0, fmaf(fh10, s_hi[2 * np + 1], fl10 * s_lo[2 * np + 1]), c_acc[2 * np + 1][0]);
                    c_acc[2 * np + 1][1] = fmaf(s1, fmaf(fh11, s_hi[2 * np + 1], fl11 * s_lo[2 * np + 1]), c_acc[2 * np + 1][1]);
                }
            }
        }

        __syncthreads();
        st ^= 1;
    }

    const int  m0    = (g0 + wm) * 16 + group;
    const int  m1    = m0 + 8;
    const bool ok_m0 = m0 < M;
    const bool ok_m1 = m1 < M;
    if (!ok_m0 && !ok_m1) {
        return;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col_local = nb0 + nt * 8 + tid4 * 2;
        if (col_local < tile_col_valid) {
            const int     tok   = (dense_col0 + col_local) >> 1;
            const int64_t y_off = static_cast<int64_t>(tok) * M;
            if (ok_m0) Y_out[y_off + m0] = c_acc[nt][0];
            if (ok_m1) Y_out[y_off + m1] = c_acc[nt][1];
        }
    }
}

// =================================================================================================
// AI65NL Fused Dual-Pass Residual-INT8 IMMA Kernel (MT=1 per warp, 0 register spills)
// =================================================================================================
struct __align__(16) Ai65HpSmemUnit {
    uint4 raw[AI65NL_UNIT_BYTES / 16]; // 106 x 16B = 1696 B
};
static_assert(sizeof(Ai65HpSmemUnit) == AI65NL_UNIT_BYTES, "Ai65HpSmemUnit must be 1696 bytes");

template <int BM, int BN_COL, int WARP_M, int WARP_N, int MIN_CTAS>
__global__ void __launch_bounds__(32 * WARP_M * WARP_N, MIN_CTAS)
k_hp_ai65nl_imma(
        const void   * __restrict__ w_base,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        float        * __restrict__ Y,
        int M,
        int K,
        int N_tok,
        int xs_stride) {
    static_assert(BM == WARP_M * 16, "MT must be 1");
    static_assert((BN_COL % (WARP_N * 8)) == 0, "BN_COL must divide cleanly across WARP_N x 8");
    constexpr int W_SLABS    = BM / 16;
    constexpr int NT         = (BN_COL / WARP_N) / 8;
    constexpr int THREADS    = WARP_M * WARP_N * 32;
    constexpr int UNIT_U4    = AI65NL_UNIT_BYTES / 16; // 106
    constexpr int W_TOTAL_U4 = W_SLABS * UNIT_U4;

    struct SmemLayout {
        Ai65HpSmemUnit w[2][W_SLABS];
        uint4          x[2][BN_COL][8];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    SmemLayout & smem = *reinterpret_cast<SmemLayout *>(smem_raw);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int wm    = warp / WARP_N;
    const int wn    = warp % WARP_N;
    const int nb0   = wn * (NT * 8);

    const int ng         = M >> 4;
    const int n_units    = K >> 7;
    const int g0         = static_cast<int>(blockIdx.x) * W_SLABS;
    const int N_col      = N_tok * 2;
    const int dense_col0 = static_cast<int>(blockIdx.y) * BN_COL;
    if (g0 >= ng || dense_col0 >= N_col) {
        return;
    }
    const int tile_col_valid = min(BN_COL, N_col - dense_col0);

    const int sk_id   = static_cast<int>(blockIdx.z);
    const int sk_num  = static_cast<int>(gridDim.z);
    const int u_begin = (n_units * sk_id) / sk_num;
    const int u_end   = (n_units * (sk_id + 1)) / sk_num;
    if (u_begin >= u_end) {
        return;
    }

    const size_t    slab_bytes = static_cast<size_t>(n_units) * AI65NL_UNIT_BYTES;
    const uint8_t * w_ptr      = reinterpret_cast<const uint8_t *>(w_base);
    float         * Y_out      = Y + static_cast<size_t>(sk_id) * static_cast<size_t>(N_tok) * M;

    float c_acc[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        c_acc[nt][0] = 0.0f;
        c_acc[nt][1] = 0.0f;
    }

    const ai65_j_offs jo0 = ai65_make_j_offs(0, group, tid4);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, group, tid4);

    auto issue_stage = [&](int st, int u) {
        const size_t u_off = static_cast<size_t>(u) * AI65NL_UNIT_BYTES;
#pragma unroll
        for (int idx = 0; idx < W_TOTAL_U4; idx += THREADS) {
            const int i = idx + tid;
            if (i < W_TOTAL_U4) {
                const int  s     = i / UNIT_U4;
                const int  chk   = i - s * UNIT_U4;
                const bool valid = (g0 + s) < ng;
                const uint8_t * src = valid
                    ? (w_ptr + static_cast<size_t>(g0 + s) * slab_bytes + u_off + static_cast<size_t>(chk) * 16)
                    : w_ptr;
                rq4::cp_async16(&smem.w[st][s].raw[chk], src, valid);
            }
        }
        constexpr int X_TOTAL = BN_COL * 8;
        const size_t  x_u_off = static_cast<size_t>(u) * 128;
#pragma unroll
        for (int idx = 0; idx < X_TOTAL; idx += THREADS) {
            const int i = idx + tid;
            if (i < X_TOTAL) {
                const int  col = i >> 3;
                const int  k16 = i & 7;
                const bool ok  = col < tile_col_valid;
                const uint4 * src = ok
                    ? reinterpret_cast<const uint4 *>(Xq + static_cast<size_t>(dense_col0 + col) * K + x_u_off + static_cast<size_t>(k16) * 16)
                    : reinterpret_cast<const uint4 *>(Xq);
                rq4::cp_async16(&smem.x[st][col][k16 ^ (col & 7)], src, ok);
            }
        }
    };

    issue_stage(0, u_begin);
    rq4::cp_async_commit();

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    int st = 0;
    for (int u = u_begin; u < u_end; ++u) {
        if (u + 1 < u_end) {
            issue_stage(st ^ 1, u + 1);
            rq4::cp_async_commit();
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t  * swb   = reinterpret_cast<const uint8_t *>(&smem.w[st][wm]);
        const half     * sd    = reinterpret_cast<const half *>(swb + ((u & 1) ? 0 : 1664));
        const uint32_t * sw_h0 = reinterpret_cast<const uint32_t *>(swb + ((u & 1) ? 32 : 0));
        const uint32_t * sw_h1 = sw_h0 + 13 * 16;

        const float   d0   = __half2float(sd[group + 0]);
        const float   d1   = __half2float(sd[group + 8]);
        const float * xs_u = Xs + static_cast<size_t>(u) * xs_stride;

        if constexpr (NT == 1) {
            int p0[4];
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                uint32_t a_frag[4];
                const uint32_t * sw_h = (j < 2) ? sw_h0 : sw_h1;
                const ai65_j_offs jo = ai65_make_j_offs(j & 1, group, tid4);
                ai65_decode_a_frag<1>(sw_h, nullptr, 0u, jo, a_frag);
                const int n_row = nb0 + (lane & 7);
                const int k16_b = 2 * j + ((lane >> 3) & 1);
                uint32_t b_frag[2];
                hp_ldmatrix_x2(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);
                if (j == 0) hp_mma_s8_magic(p0, a_frag, b_frag[0], b_frag[1], MAGIC_I2F);
                else        hp_mma_s8_acc  (p0, a_frag, b_frag[0], b_frag[1]);
            }
            const int col_local = nb0 + tid4 * 2;
            if (col_local < tile_col_valid) {
                const float2 s2  = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col_local));
                const float  fh0 = __int_as_float(p0[0]) - MAGIC_SUB;
                const float  fl0 = __int_as_float(p0[1]) - MAGIC_SUB;
                const float  fh1 = __int_as_float(p0[2]) - MAGIC_SUB;
                const float  fl1 = __int_as_float(p0[3]) - MAGIC_SUB;
                c_acc[0][0] = fmaf(d0, fmaf(fh0, s2.x, fl0 * s2.y), c_acc[0][0]);
                c_acc[0][1] = fmaf(d1, fmaf(fh1, s2.x, fl1 * s2.y), c_acc[0][1]);
            }
        } else if constexpr (NT == 2) {
            int p0[4], p1[4];
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                uint32_t a_frag[4];
                const uint32_t * sw_h = (j < 2) ? sw_h0 : sw_h1;
                const ai65_j_offs jo = ai65_make_j_offs(j & 1, group, tid4);
                ai65_decode_a_frag<1>(sw_h, nullptr, 0u, jo, a_frag);
                const int n_row = nb0 + ((lane >> 4) * 8) + (lane & 7);
                const int k16_b = 2 * j + ((lane >> 3) & 1);
                uint32_t b_frag[4];
                hp_ldmatrix_x4(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);
                if (j == 0) {
                    hp_mma_s8_magic(p0, a_frag, b_frag[0], b_frag[1], MAGIC_I2F);
                    hp_mma_s8_magic(p1, a_frag, b_frag[2], b_frag[3], MAGIC_I2F);
                } else {
                    hp_mma_s8_acc(p0, a_frag, b_frag[0], b_frag[1]);
                    hp_mma_s8_acc(p1, a_frag, b_frag[2], b_frag[3]);
                }
            }
            const int col0 = nb0 + tid4 * 2;
            const int col1 = nb0 + 8 + tid4 * 2;
            if (col0 < tile_col_valid) {
                const float2 s2  = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col0));
                const float  fh0 = __int_as_float(p0[0]) - MAGIC_SUB;
                const float  fl0 = __int_as_float(p0[1]) - MAGIC_SUB;
                const float  fh1 = __int_as_float(p0[2]) - MAGIC_SUB;
                const float  fl1 = __int_as_float(p0[3]) - MAGIC_SUB;
                c_acc[0][0] = fmaf(d0, fmaf(fh0, s2.x, fl0 * s2.y), c_acc[0][0]);
                c_acc[0][1] = fmaf(d1, fmaf(fh1, s2.x, fl1 * s2.y), c_acc[0][1]);
            }
            if (col1 < tile_col_valid) {
                const float2 s2  = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col1));
                const float  fh0 = __int_as_float(p1[0]) - MAGIC_SUB;
                const float  fl0 = __int_as_float(p1[1]) - MAGIC_SUB;
                const float  fh1 = __int_as_float(p1[2]) - MAGIC_SUB;
                const float  fl1 = __int_as_float(p1[3]) - MAGIC_SUB;
                c_acc[1][0] = fmaf(d0, fmaf(fh0, s2.x, fl0 * s2.y), c_acc[1][0]);
                c_acc[1][1] = fmaf(d1, fmaf(fh1, s2.x, fl1 * s2.y), c_acc[1][1]);
            }
        } else {
            // Decode all 4 K=32 weight fragments once per unit (reused across NT/2 = 2..4 pairs)
            uint32_t a[4][4];
            ai65_decode_a_frag<1>(sw_h0, nullptr, 0u, jo0, a[0]);
            ai65_decode_a_frag<1>(sw_h0, nullptr, 0u, jo1, a[1]);
            ai65_decode_a_frag<1>(sw_h1, nullptr, 0u, jo0, a[2]);
            ai65_decode_a_frag<1>(sw_h1, nullptr, 0u, jo1, a[3]);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                if (nb0 + np * 16 >= tile_col_valid) {
                    break;
                }
                int p0[4], p1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int n_row = nb0 + np * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int k16_b = 2 * j + ((lane >> 3) & 1);
                    uint32_t b_frag[4];
                    hp_ldmatrix_x4(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);
                    if (j == 0) {
                        hp_mma_s8_magic(p0, a[j], b_frag[0], b_frag[1], MAGIC_I2F);
                        hp_mma_s8_magic(p1, a[j], b_frag[2], b_frag[3], MAGIC_I2F);
                    } else {
                        hp_mma_s8_acc(p0, a[j], b_frag[0], b_frag[1]);
                        hp_mma_s8_acc(p1, a[j], b_frag[2], b_frag[3]);
                    }
                }
                const int col0 = nb0 + (2 * np + 0) * 8 + tid4 * 2;
                const int col1 = nb0 + (2 * np + 1) * 8 + tid4 * 2;
                if (col0 < tile_col_valid) {
                    const float2 s2  = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col0));
                    const float  fh0 = __int_as_float(p0[0]) - MAGIC_SUB;
                    const float  fl0 = __int_as_float(p0[1]) - MAGIC_SUB;
                    const float  fh1 = __int_as_float(p0[2]) - MAGIC_SUB;
                    const float  fl1 = __int_as_float(p0[3]) - MAGIC_SUB;
                    c_acc[2 * np + 0][0] = fmaf(d0, fmaf(fh0, s2.x, fl0 * s2.y), c_acc[2 * np + 0][0]);
                    c_acc[2 * np + 0][1] = fmaf(d1, fmaf(fh1, s2.x, fl1 * s2.y), c_acc[2 * np + 0][1]);
                }
                if (col1 < tile_col_valid) {
                    const float2 s2  = __ldg(reinterpret_cast<const float2 *>(xs_u + dense_col0 + col1));
                    const float  fh0 = __int_as_float(p1[0]) - MAGIC_SUB;
                    const float  fl0 = __int_as_float(p1[1]) - MAGIC_SUB;
                    const float  fh1 = __int_as_float(p1[2]) - MAGIC_SUB;
                    const float  fl1 = __int_as_float(p1[3]) - MAGIC_SUB;
                    c_acc[2 * np + 1][0] = fmaf(d0, fmaf(fh0, s2.x, fl0 * s2.y), c_acc[2 * np + 1][0]);
                    c_acc[2 * np + 1][1] = fmaf(d1, fmaf(fh1, s2.x, fl1 * s2.y), c_acc[2 * np + 1][1]);
                }
            }
        }

        __syncthreads();
        st ^= 1;
    }

    const int  m0    = (g0 + wm) * 16 + group;
    const int  m1    = m0 + 8;
    const bool ok_m0 = m0 < M;
    const bool ok_m1 = m1 < M;
    if (!ok_m0 && !ok_m1) {
        return;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col_local = nb0 + nt * 8 + tid4 * 2;
        if (col_local < tile_col_valid) {
            const int     tok   = (dense_col0 + col_local) >> 1;
            const int64_t y_off = static_cast<int64_t>(tok) * M;
            if (ok_m0) Y_out[y_off + m0] = c_acc[nt][0];
            if (ok_m1) Y_out[y_off + m1] = c_acc[nt][1];
        }
    }
}

enum HpTileKind {
    HP_TILE_32x8C = 0,
    HP_TILE_32x16C,
    HP_TILE_64x32C,
    HP_TILE_128x64C,
    HP_TILE_64x128C
};

static inline void hp_tile_dims(HpTileKind k, int & bm, int & bn_col, int & warps) {
    switch (k) {
        case HP_TILE_32x8C:   bm =  32; bn_col =   8; warps = 2; return;
        case HP_TILE_32x16C:  bm =  32; bn_col =  16; warps = 2; return;
        case HP_TILE_64x32C:  bm =  64; bn_col =  32; warps = 4; return;
        case HP_TILE_128x64C: bm = 128; bn_col =  64; warps = 8; return;
        case HP_TILE_64x128C: bm =  64; bn_col = 128; warps = 8; return;
    }
    bm = 128; bn_col = 64; warps = 8;
}

static inline HpTileKind hp_select_tile(int M, int K, int N_tok, int nsm) {
    const int n_col = 2 * N_tok;
    if (n_col <= 8)  return HP_TILE_32x8C;
    if (n_col <= 16) return HP_TILE_32x16C;
    if (n_col <= 32) return HP_TILE_64x32C;
    const bool large_w = (static_cast<int64_t>(M) * static_cast<int64_t>(K)) >= (8LL * 1024 * 1024);
    if (n_col <= 64) {
        return (M >= 4096 || large_w) ? HP_TILE_128x64C : HP_TILE_64x32C;
    }
    if (n_col <= 128 && (M >= 4096 || large_w)) {
        return HP_TILE_64x128C;
    }
    const int ctas_128x64 = ((M + 127) / 128) * ((n_col + 63) / 64);
    if (M >= 4096 && ctas_128x64 >= nsm && n_col >= 128) {
        return HP_TILE_64x128C;
    }
    if (M >= 256 && ctas_128x64 >= nsm) {
        return HP_TILE_128x64C;
    }
    return HP_TILE_64x128C;
}

static inline int hp_select_split_k(int M, int K, int N_tok, int bm, int bn_col, int warps, int nsm) {
    const int n_units    = K >> 7;
    const int base_ctas  = ((M + bm - 1) / bm) * ((2 * N_tok + bn_col - 1) / bn_col);
    const int base_warps = base_ctas * warps;
    int split_k = 1;
    if (N_tok <= 64 && n_units >= 8 && base_warps < nsm * 12) {
        const int target_warps = nsm * 12;
        split_k = (target_warps + base_warps - 1) / base_warps;
        const int max_by_units = std::max(1, n_units / 2);
        const size_t slice_bytes = static_cast<size_t>(N_tok) * static_cast<size_t>(M) * sizeof(float);
        const int max_by_mem = (slice_bytes > 0) ? static_cast<int>((32u << 20) / slice_bytes) : 1;
        split_k = std::min(split_k, std::min(8, std::min(max_by_units, std::max(1, max_by_mem))));
    }
    if (split_k < 1) split_k = 1;
    if (split_k > n_units) split_k = std::max(1, n_units);
    return split_k;
}

template <bool IS_AI8H, int BM, int BN_COL, int WARP_M, int WARP_N, int MIN_CTAS>
static void dispatch_hp_tile_impl(
        int device,
        const void   * w_base,
        const int8_t * Xq,
        const float  * Xs,
        float        * Y,
        int M,
        int K,
        int N_tok,
        int xs_stride,
        int split_k,
        cudaStream_t stream) {
    constexpr int W_SLABS    = BM / 16;
    constexpr size_t UNIT_B  = IS_AI8H ? sizeof(Ai8hSmemUnit) : sizeof(Ai65HpSmemUnit);
    constexpr size_t SMEM_B  = 2 * (static_cast<size_t>(W_SLABS) * UNIT_B + static_cast<size_t>(BN_COL) * 128);
    auto * fn = IS_AI8H
        ? k_hp_ai8h_imma  <BM, BN_COL, WARP_M, WARP_N, MIN_CTAS>
        : k_hp_ai65nl_imma<BM, BN_COL, WARP_M, WARP_N, MIN_CTAS>;

    static std::atomic<uint32_t> smem_cfg_mask{ 0 };
    const bool track_dev = (device >= 0 && device < 32);
    const uint32_t bit = track_dev ? (1u << device) : 0u;
    if (!track_dev || (smem_cfg_mask.load(std::memory_order_acquire) & bit) == 0u) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        if constexpr (SMEM_B > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_B)));
        }
        if (track_dev) {
            smem_cfg_mask.fetch_or(bit, std::memory_order_release);
        }
    }

    const dim3 grid((M + BM - 1) / BM, (2 * N_tok + BN_COL - 1) / BN_COL, split_k);
    fn<<<grid, 32 * WARP_M * WARP_N, SMEM_B, stream>>>(w_base, Xq, Xs, Y, M, K, N_tok, xs_stride);
}

template <bool IS_AI8H>
static void launch_hp_gemm_prequant(
        ggml_backend_cuda_context & ctx,
        const void   * w_base,
        const int8_t * Xq,
        const float  * Xs,
        float        * Y,
        int M,
        int K,
        int N_tok,
        int xs_stride,
        cudaStream_t stream) {
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const HpTileKind kind = hp_select_tile(M, K, N_tok, nsm);
    int bm = 0, bn_col = 0, warps = 0;
    hp_tile_dims(kind, bm, bn_col, warps);
    const int split_k = hp_select_split_k(M, K, N_tok, bm, bn_col, warps, nsm);

    ggml_cuda_pool_alloc<float> y_part;
    float * y_target = Y;
    if (split_k > 1) {
        y_part.alloc(ctx.pool(), static_cast<size_t>(split_k) * static_cast<size_t>(N_tok) * M);
        y_target = y_part.get();
    }

    switch (kind) {
        case HP_TILE_32x8C:
            dispatch_hp_tile_impl<IS_AI8H,  32,   8, 2, 1, 4>(ctx.device, w_base, Xq, Xs, y_target, M, K, N_tok, xs_stride, split_k, stream);
            break;
        case HP_TILE_32x16C:
            dispatch_hp_tile_impl<IS_AI8H,  32,  16, 2, 1, 4>(ctx.device, w_base, Xq, Xs, y_target, M, K, N_tok, xs_stride, split_k, stream);
            break;
        case HP_TILE_64x32C:
            dispatch_hp_tile_impl<IS_AI8H,  64,  32, 4, 1, 3>(ctx.device, w_base, Xq, Xs, y_target, M, K, N_tok, xs_stride, split_k, stream);
            break;
        case HP_TILE_128x64C:
            dispatch_hp_tile_impl<IS_AI8H, 128,  64, 8, 1, 2>(ctx.device, w_base, Xq, Xs, y_target, M, K, N_tok, xs_stride, split_k, stream);
            break;
        case HP_TILE_64x128C:
            dispatch_hp_tile_impl<IS_AI8H,  64, 128, 4, 2, 2>(ctx.device, w_base, Xq, Xs, y_target, M, K, N_tok, xs_stride, split_k, stream);
            break;
    }

    if (split_k > 1) {
        const int total_f4 = static_cast<int>((static_cast<size_t>(N_tok) * M) >> 2);
        k_hp_splitk_reduce<<<(total_f4 + 255) / 256, 256, 0, stream>>>(y_part.get(), Y, total_f4, split_k);
    }
}

#endif // !HIP && !MUSA

} // namespace

bool ggml_cuda_highprec_act_head_on() {
    static const bool on = hp_env_flag("GGML_CUDA_HIGHPREC_HEAD_ACT", !ggml_defaults_legacy());
    return on;
}

bool ggml_cuda_highprec_act_dense_on() {
    static const bool on = hp_env_flag("GGML_CUDA_HIGHPREC_DENSE_ACT", false);
    return on;
}

int64_t ggml_cuda_highprec_act_head_max_n() {
    static const int64_t cap = []() -> int64_t {
        const char * v = std::getenv("GGML_CUDA_HIGHPREC_HEAD_MAX_N");
        if (v == nullptr || v[0] == '\0') {
            return 16;
        }
        char * end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (end == v || parsed < 0) {
            return 16;
        }
        return static_cast<int64_t>(parsed);
    }();
    return cap;
}

bool ggml_cuda_highprec_act_handles(const ggml_tensor * src0, int64_t n_tok) {
    if (src0 == nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_AI8H && src0->type != GGML_TYPE_AI65NL) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (hp_is_head_tensor(src0)) {
        if (!ggml_cuda_highprec_act_head_on()) {
            return false;
        }
        const int64_t cap = ggml_cuda_highprec_act_head_max_n();
        if (n_tok > 0 && cap > 0 && n_tok > cap) {
            return false;
        }
        return true;
    }
    return ggml_cuda_highprec_act_dense_on();
}

bool ggml_cuda_highprec_act_mul_mat_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (src1 == nullptr || dst == nullptr ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t N64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (!ggml_cuda_highprec_act_handles(src0, N64)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) ||
            (src1->nb[1] % sizeof(float)) != 0 ||
            (src1->nb[2] % sizeof(float)) != 0 ||
            (src1->nb[3] % sizeof(float)) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(src0->data) & 15u) != 0u) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const int64_t K64 = src0->ne[0];
    const int64_t M64 = src0->ne[1];
    if (K64 <= 0 || (K64 % 128) != 0 || M64 <= 0 || (M64 % 16) != 0 || N64 <= 0 ||
            K64 > INT32_MAX || M64 > INT32_MAX || N64 > (INT32_MAX / 2)) {
        return false;
    }

    const bool is_ai8h = (src0->type == GGML_TYPE_AI8H);
    // AI8H at N==1 already uses exact FP32 inline-WHT activations in ai8a16.cu (0 act error).
    if (is_ai8h && N64 == 1) {
        return false;
    }

    const int K = static_cast<int>(K64);
    const int M = static_cast<int>(M64);
    const int ne11 = static_cast<int>(src1->ne[1]);
    const int ne12 = static_cast<int>(src1->ne[2]);
    const int64_t s11 = static_cast<int64_t>(src1->nb[1] / sizeof(float));
    const int64_t s12 = static_cast<int64_t>(src1->nb[2] / sizeof(float));
    const int64_t s13 = static_cast<int64_t>(src1->nb[3] / sizeof(float));
    const int n_units = K >> 7;
    cudaStream_t stream = ctx.stream();

    // Cap temporary Xq scratch to ~64 MiB per chunk (covers N <= 5041 at K=6656 in 1 chunk).
    const int max_nt = std::max(64, std::min(16384, static_cast<int>((64u << 20) / (2u * static_cast<size_t>(K)))));
    for (int64_t t0 = 0; t0 < N64; t0 += max_nt) {
        const int nt        = static_cast<int>(std::min<int64_t>(max_nt, N64 - t0));
        const int xs_stride = (2 * nt + 3) & ~3;

        ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), static_cast<size_t>(2 * nt) * K);
        ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), static_cast<size_t>(n_units) * xs_stride);

        launch_hp_rot_quant_resid(
            reinterpret_cast<const float *>(src1->data), xq_buf.get(), xs_buf.get(),
            K, ne11, ne12, static_cast<int>(t0), nt, xs_stride, s11, s12, s13,
            is_ai8h, stream);

        float * Y_chunk = reinterpret_cast<float *>(dst->data) + t0 * M;
        if (is_ai8h) {
            launch_hp_gemm_prequant<true>(ctx, src0->data, xq_buf.get(), xs_buf.get(), Y_chunk, M, K, nt, xs_stride, stream);
        } else {
            launch_hp_gemm_prequant<false>(ctx, src0->data, xq_buf.get(), xs_buf.get(), Y_chunk, M, K, nt, xs_stride, stream);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_hp_act_fires[is_ai8h ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

bool ggml_cuda_highprec_act_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const * dsts,
        int n) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (n < 2 || n > 8 || dsts == nullptr || dsts[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src0_0 = dsts[0]->src[0];
    const ggml_tensor * src1   = dsts[0]->src[1];
    if (src1 == nullptr || src1->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t N64  = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (!ggml_cuda_highprec_act_handles(src0_0, N64)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) ||
            (src1->nb[1] % sizeof(float)) != 0 ||
            (src1->nb[2] % sizeof(float)) != 0 ||
            (src1->nb[3] % sizeof(float)) != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const bool is_ai8h = (src0_0->type == GGML_TYPE_AI8H);
    const int64_t K64  = src0_0->ne[0];
    if (K64 <= 0 || (K64 % 128) != 0 || K64 > INT32_MAX || N64 <= 0 || N64 > (INT32_MAX / 2) ||
            (is_ai8h && N64 == 1)) {
        return false;
    }
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * d = dsts[j];
        const ggml_tensor * w = d ? d->src[0] : nullptr;
        if (!w || !ggml_cuda_highprec_act_handles(w, N64) || w->type != src0_0->type ||
                d->src[1] != src1 || d->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(d) ||
                (reinterpret_cast<uintptr_t>(w->data) & 15u) != 0u ||
                w->ne[0] != K64 || w->ne[1] <= 0 || (w->ne[1] % 16) != 0 || w->ne[1] > INT32_MAX ||
                w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    }

    const int K = static_cast<int>(K64);
    const int ne11 = static_cast<int>(src1->ne[1]);
    const int ne12 = static_cast<int>(src1->ne[2]);
    const int64_t s11 = static_cast<int64_t>(src1->nb[1] / sizeof(float));
    const int64_t s12 = static_cast<int64_t>(src1->nb[2] / sizeof(float));
    const int64_t s13 = static_cast<int64_t>(src1->nb[3] / sizeof(float));
    const int n_units = K >> 7;
    cudaStream_t stream = ctx.stream();

    const int max_nt = std::max(64, std::min(16384, static_cast<int>((64u << 20) / (2u * static_cast<size_t>(K)))));
    for (int64_t t0 = 0; t0 < N64; t0 += max_nt) {
        const int nt        = static_cast<int>(std::min<int64_t>(max_nt, N64 - t0));
        const int xs_stride = (2 * nt + 3) & ~3;

        ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), static_cast<size_t>(2 * nt) * K);
        ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), static_cast<size_t>(n_units) * xs_stride);

        // Quantize shared activations ONCE for all n projections in the group
        launch_hp_rot_quant_resid(
            reinterpret_cast<const float *>(src1->data), xq_buf.get(), xs_buf.get(),
            K, ne11, ne12, static_cast<int>(t0), nt, xs_stride, s11, s12, s13,
            is_ai8h, stream);

        for (int j = 0; j < n; ++j) {
            const ggml_tensor * w = dsts[j]->src[0];
            const int M = static_cast<int>(w->ne[1]);
            float * Y_chunk = reinterpret_cast<float *>(dsts[j]->data) + t0 * M;
            if (is_ai8h) {
                launch_hp_gemm_prequant<true>(ctx, w->data, xq_buf.get(), xs_buf.get(), Y_chunk, M, K, nt, xs_stride, stream);
            } else {
                launch_hp_gemm_prequant<false>(ctx, w->data, xq_buf.get(), xs_buf.get(), Y_chunk, M, K, nt, xs_stride, stream);
            }
        }
    }

    CUDA_CHECK(cudaGetLastError());
    g_hp_act_fires[is_ai8h ? 0 : 1].fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    return true;
#else
    GGML_UNUSED_VARS(ctx, dsts, n);
    return false;
#endif
}

uint64_t ggml_cuda_highprec_act_fire_count(int which) {
    if (which == 0) return g_hp_act_fires[0].load(std::memory_order_relaxed);
    if (which == 1) return g_hp_act_fires[1].load(std::memory_order_relaxed);
    return g_hp_act_fires[0].load(std::memory_order_relaxed) +
           g_hp_act_fires[1].load(std::memory_order_relaxed);
}

void ggml_cuda_highprec_act_fire_reset() {
    g_hp_act_fires[0].store(0, std::memory_order_relaxed);
    g_hp_act_fires[1].store(0, std::memory_order_relaxed);
}
