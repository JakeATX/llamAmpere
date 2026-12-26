// =================================================================================================
// GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw) — Standalone NVIDIA Ampere (SM >= 8.0) Kernels
//   - 16 x 512 blocks (4,128 B = 32 B FP16 scales + 2,048 B coarse + 2,048 B 2-bit planar fine)
//   - Shares ggml_cuda_ait5v_prep_q8 activations and ggml_cuda_aitv_igemm_try prefill
//   - Native mixed-sign Ampere mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 & dp4a.u32.s32
//   - Zero register spills (0 B stack, 0 B local) across all kernels
// =================================================================================================

#include "ait4v.cuh"
#include "ait5v.cuh"
#include "aitv-igemm.cuh"
#include "ggml-ait5v.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ait4v_mul_mat_raw(const uint8_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT4V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_ait4v(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIT4V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_id_ait4v(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIT4V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

#else // NVIDIA CUDA

namespace ait4v_kern {

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

__constant__ static const uint32_t c_k0[4] = {
    AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3
};

__constant__ static const uint32_t c_k1[4] = {
    AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3
};

static_assert(AIT4V_SCALE_BYTES == AIT5V_SCALE_BYTES && AIT4V_COARSE_BYTES == AIT5V_COARSE_BYTES,
        "AIT4V and AIT5V must share the scale header and coarse ring layout");
static_assert(AIT4V_BLOCK_BYTES % 16 == 0 && AIT5V_BLOCK_BYTES % 16 == 0, "blocks must be 16 B aligned");

static constexpr int SC_OFF   = 0;
static constexpr int CW_OFF   = AIT5V_SCALE_BYTES;      // 32
static constexpr int FW_OFF   = AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES; // 2080

// F_BITS = 3 -> AIT5V_U2_512 (5152 B, 3 fine words/group), F_BITS = 2 -> AIT4V_U2_512 (4128 B, 2 fine words/group)
template <int F_BITS>
static constexpr __host__ __device__ __forceinline__ int blk_bytes() {
    static_assert(F_BITS == 2 || F_BITS == 3, "F_BITS in {2,3}");
    return F_BITS == 2 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES;
}

template <int F_BITS>
static constexpr __host__ __device__ __forceinline__ int blk_chunks16() {
    return blk_bytes<F_BITS>() / 16; // 258 or 322
}

template <int F_BITS>
static constexpr __host__ __device__ __forceinline__ int fw_row_words() {
    return F_BITS == 2 ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS; // 32 or 48
}

template <int F_BITS>
static constexpr __host__ __device__ __forceinline__ int fw_grp_words() {
    return F_BITS == 2 ? 2 : 3;
}

static_assert(blk_chunks16<2>() == 258 && blk_chunks16<3>() == 322, "block chunk counts");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t ptx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, uint32_t b_s8, int acc) {
    int out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8), "r"(b_s8), "r"(acc));
    return out;
}

static __device__ __forceinline__ int dp4a_s8s8(uint32_t a_s8, uint32_t b_s8, int acc) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_s8), "r"(b_s8), "r"(acc));
    return out;
}

template <bool USE_U8_MMA>
static __device__ __forceinline__ void mma_m16n8k32(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (USE_U8_MMA) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// Compile-time coarse+fine V=4 step decoder, fine_term is already delta * f:
//   F_BITS == 3 (AIT5V_U2_512): sc=3, delta=8,  q in [0..236], centre=118.0
//   F_BITS == 2 (AIT4V_U2_512): sc=3, delta=16, q in [0..228], centre=114.0
// Both ranges exceed 127, so the s8 x s8 control path flips the sign bit.
template <int F_BITS, bool USE_U8_MMA>
static __device__ __forceinline__ uint32_t decode_q4(
        uint32_t w_prev, uint32_t w_cur, uint32_t lane_perm,
        uint32_t k0, uint32_t k1, uint32_t fine_term) {
    const uint32_t st = ptx_prmt(w_prev, w_cur, lane_perm);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    const uint32_t c  = qa + qb;
    static_assert(F_BITS == 2 || F_BITS == 3, "F_BITS in {2,3}");
    uint32_t q = c * 3u + fine_term;
    if constexpr (!USE_U8_MMA) {
        q ^= 0x80808080u;
    }
    return q;
}

template <int F_BITS, bool USE_U8_MMA>
static constexpr __host__ __device__ __forceinline__ float neg_centre_eff() {
    if constexpr (F_BITS == 3) {
        return USE_U8_MMA ? -AIT5V_CENTRE : (128.0f - AIT5V_CENTRE); // -118.0f vs +10.0f
    } else {
        return USE_U8_MMA ? -AIT4V_CENTRE : (128.0f - AIT4V_CENTRE); // -114.0f vs +14.0f
    }
}

// Uniform 2+1 planar fine extraction (zero lane divergence across t in 0..3):
// Returns f << 3 (bits 3..5) for step m = t (lo) and m = t + 4 (hi) of an 8-step group.
static __device__ __forceinline__ void unpack_fine_pair_sh3(
        uint32_t p0, uint32_t p1, uint32_t p2, int t, uint32_t & f_lo_sh3, uint32_t & f_hi_sh3) {
    const int sh2 = t << 1;
    const uint32_t lo0 = ((p0 >> sh2) & 0x03030303u) << 3;
    const uint32_t hi0 = ((p2 >> t)   & 0x01010101u) << 5;
    const uint32_t lo1 = ((p1 >> sh2) & 0x03030303u) << 3;
    const uint32_t hi1 = ((p2 >> (t + 4)) & 0x01010101u) << 5;
    f_lo_sh3 = lo0 | hi0;
    f_hi_sh3 = lo1 | hi1;
}

// AIT4V 2-bit planar fine extraction: returns f << 4 for step m = t (from p0) and m = t + 4 (from p1).
static __device__ __forceinline__ void unpack_fine_pair_sh4(
        uint32_t p0, uint32_t p1, int t, uint32_t & f_lo_sh4, uint32_t & f_hi_sh4) {
    const int sh2 = t << 1;
    f_lo_sh4 = ((p0 >> sh2) & 0x03030303u) << 4;
    f_hi_sh4 = ((p1 >> sh2) & 0x03030303u) << 4;
}

// p2 is ignored (and never loaded by callers) for F_BITS == 2.
template <int F_BITS>
static __device__ __forceinline__ void unpack_fine_pair(
        uint32_t p0, uint32_t p1, uint32_t p2, int t, uint32_t & f_lo, uint32_t & f_hi) {
    if constexpr (F_BITS == 3) {
        unpack_fine_pair_sh3(p0, p1, p2, t, f_lo, f_hi);
    } else {
        (void) p2;
        unpack_fine_pair_sh4(p0, p1, t, f_lo, f_hi);
    }
}

// Loads the planar fine words of one 8-step group from SMEM (p2 = 0 for F_BITS == 2).
template <int F_BITS>
static __device__ __forceinline__ void load_fine_grp(
        const uint32_t * fw_row, int grp, uint32_t & p0, uint32_t & p1, uint32_t & p2) {
    if constexpr (F_BITS == 3) {
        p0 = fw_row[grp * 3 + 0];
        p1 = fw_row[grp * 3 + 1];
        p2 = fw_row[grp * 3 + 2];
    } else {
        const uint2 pp = *reinterpret_cast<const uint2 *>(fw_row + grp * 2);
        p0 = pp.x;
        p1 = pp.y;
        p2 = 0u;
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. Exact FP32 Rotated Activation Prep Kernel (H256 WHT + INT8 + exact FP32 d_x and s_x = sum*d_x)
// =================================================================================================
static __global__ void __launch_bounds__(128) k_ait5v_prep_q8(
        const float * __restrict__ X,
        int8_t * __restrict__ Xq,
        float * __restrict__ Xd,
        float * __restrict__ Xs,
        int64_t N,
        int64_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_h256 = K >> 8;
    const int64_t job = (int64_t) blockIdx.x * 4 + warp;
    if (job >= N * n_h256) {
        return;
    }
    const int64_t tok = job / n_h256;
    const int64_t hb  = job % n_h256;

    const float * xp = X + tok * K + (hb << 8) + (lane << 3);
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));

    const uint32_t sw = c_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;

    float v[8];
    v[0] = f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm);

    // 256-point FWHT: 3 in-register stages + 5 warp-shuffle stages
    float t0, t1;
    // h = 1
    t0 = v[0] + v[1]; t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
    t0 = v[2] + v[3]; t1 = v[2] - v[3]; v[2] = t0; v[3] = t1;
    t0 = v[4] + v[5]; t1 = v[4] - v[5]; v[4] = t0; v[5] = t1;
    t0 = v[6] + v[7]; t1 = v[6] - v[7]; v[6] = t0; v[7] = t1;
    // h = 2
    t0 = v[0] + v[2]; t1 = v[0] - v[2]; v[0] = t0; v[2] = t1;
    t0 = v[1] + v[3]; t1 = v[1] - v[3]; v[1] = t0; v[3] = t1;
    t0 = v[4] + v[6]; t1 = v[4] - v[6]; v[4] = t0; v[6] = t1;
    t0 = v[5] + v[7]; t1 = v[5] - v[7]; v[5] = t0; v[7] = t1;
    // h = 4
    t0 = v[0] + v[4]; t1 = v[0] - v[4]; v[0] = t0; v[4] = t1;
    t0 = v[1] + v[5]; t1 = v[1] - v[5]; v[1] = t0; v[5] = t1;
    t0 = v[2] + v[6]; t1 = v[2] - v[6]; v[2] = t0; v[6] = t1;
    t0 = v[3] + v[7]; t1 = v[3] - v[7]; v[3] = t0; v[7] = t1;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }

    const float d_x   = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q[8];
    int sum_q = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        q[k] = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += q[k];
    }

    const uint32_t p0 =
          ((uint32_t)(uint8_t)(int8_t) q[0])
        | (((uint32_t)(uint8_t)(int8_t) q[1]) << 8)
        | (((uint32_t)(uint8_t)(int8_t) q[2]) << 16)
        | (((uint32_t)(uint8_t)(int8_t) q[3]) << 24);
    const uint32_t p1 =
          ((uint32_t)(uint8_t)(int8_t) q[4])
        | (((uint32_t)(uint8_t)(int8_t) q[5]) << 8)
        | (((uint32_t)(uint8_t)(int8_t) q[6]) << 16)
        | (((uint32_t)(uint8_t)(int8_t) q[7]) << 24);

    *reinterpret_cast<uint2 *>(Xq + tok * K + (hb << 8) + (lane << 3)) = make_uint2(p0, p1);

#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    }
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x; // exact FP32 weighted sum using the exact same FP32 d_x
    }
}

// =================================================================================================
// 2. T=1 Decode GEMV (Dense & Direct MoE MUL_MAT_ID) - dp4a.u32.s32 + cp.async.cg double-buffered
// =================================================================================================
template <int F_BITS, bool USE_U8_MMA, bool IS_ID>
static __global__ void __launch_bounds__(128, 2) k_aitv_decode_t1(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int K,
        int64_t nb02,
        const int32_t * __restrict__ ids,
        int n_used,
        int ne11,
        int64_t ids_nb0,
        int64_t ids_nb1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;

    int tok_in = 0;
    int64_t y_off = 0;
    const uint8_t * W_exp = W;
    if constexpr (IS_ID) {
        const int route = blockIdx.y;
        const int tok   = route / n_used;
        const int slot  = route % n_used;
        const int32_t eid = *reinterpret_cast<const int32_t *>(
            reinterpret_cast<const char *>(ids) + (int64_t) slot * ids_nb0 + (int64_t) tok * ids_nb1);
        y_off = ((int64_t) tok * n_used + slot) * ldy;
        if (eid < 0) {
            if (threadIdx.x < 16) {
                Y[y_off + slab * 16 + threadIdx.x] = 0.0f;
            }
            return;
        }
        W_exp  = W + (int64_t) eid * nb02;
        tok_in = (ne11 == 1) ? tok : (tok * ne11 + slot);
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = lane & 15;
    const int half = lane >> 4; // 0 = cols 0..255 (H256 #0), 1 = cols 256..511 (H256 #1)
    const int n_blk = K >> 9;   // K / 512
    constexpr int BLK_B  = blk_bytes<F_BITS>();
    constexpr int CHUNKS = blk_chunks16<F_BITS>();
    constexpr int FW_ROW = fw_row_words<F_BITS>();
    const int64_t slab_bytes = (int64_t) n_blk * BLK_B;
    const uint8_t * slab_ptr = W_exp + (int64_t) slab * slab_bytes;
    const int8_t  * xq_tok   = Xq + (int64_t) tok_in * K;
    const float   * xd_tok   = Xd + (int64_t) tok_in * (K >> 8);
    const float   * xs_tok   = Xs + (int64_t) tok_in * (K >> 8);

    // CTA-shared double-buffered block ring (10.3 KiB AIT5V, 8.1 KiB AIT4V)
    __shared__ __align__(16) uint8_t s_ring[2][BLK_B];

    const uint32_t k0_0 = c_k0[0], k0_1 = c_k0[1], k0_2 = c_k0[2], k0_3 = c_k0[3];
    const uint32_t k1_0 = c_k1[0], k1_1 = c_k1[1], k1_2 = c_k1[2], k1_3 = c_k1[3];
    constexpr float neg_c = neg_centre_eff<F_BITS, USE_U8_MMA>();

    auto stage_cta128 = [&](uint8_t * dst_sm, const uint8_t * src_gm) {
        const uint32_t sm_base = (uint32_t) __cvta_generic_to_shared(dst_sm);
#pragma unroll
        for (int i = tid; i < CHUNKS; i += 128) {
            cp_async_cg16(sm_base + (uint32_t) (i * 16), src_gm + (size_t) i * 16u);
        }
    };

    float acc = 0.0f;
    int stage = 0;
    if (n_blk > 0) {
        stage_cta128(s_ring[0], slab_ptr);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        // s_ring[stage] has landed and every warp is done with s_ring[stage ^ 1] (block blk - 1) before it is refilled
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage_cta128(s_ring[stage ^ 1], slab_ptr + (int64_t) (blk + 1) * BLK_B);
            cp_async_commit();
        }

        const uint8_t  * cur  = s_ring[stage];
        const __half   * sd   = reinterpret_cast<const __half *>(cur + SC_OFF);
        const uint32_t * cw   = reinterpret_cast<const uint32_t *>(cur + CW_OFF) + row * 32;
        const uint32_t * fw   = reinterpret_cast<const uint32_t *>(cur + FW_OFF) + row * FW_ROW;
        const uint32_t * xq_h = reinterpret_cast<const uint32_t *>(xq_tok + blk * 512 + half * 256);

        int dp0 = 0, dp1 = 0;
        const int g_base = half * 8 + warp * 2;
        uint32_t w_prev = cw[(g_base * 2 - 1) & 31];

#pragma unroll
        for (int j_loc = 0; j_loc < 2; ++j_loc) {
            const int j   = warp * 2 + j_loc;
            const int grp = g_base + j_loc;
            const uint32_t w0 = cw[grp * 2 + 0];
            const uint32_t w1 = cw[grp * 2 + 1];
            uint32_t p0, p1, p2;
            load_fine_grp<F_BITS>(fw, grp, p0, p1, p2);

            const uint4 xv0 = __ldg(reinterpret_cast<const uint4 *>(xq_h + j * 8 + 0));
            const uint4 xv1 = __ldg(reinterpret_cast<const uint4 *>(xq_h + j * 8 + 4));

            uint32_t fl, fh;
            // t = 0: steps 0 & 4
            unpack_fine_pair<F_BITS>(p0, p1, p2, 0, fl, fh);
            uint32_t q_lo = decode_q4<F_BITS, USE_U8_MMA>(w_prev, w0, 0x1234u, k0_0, k1_0, fl);
            uint32_t q_hi = decode_q4<F_BITS, USE_U8_MMA>(w0,     w1, 0x1234u, k0_0, k1_0, fh);
            dp0 = USE_U8_MMA ? dp4a_u8s8(q_lo, xv0.x, dp0) : dp4a_s8s8(q_lo, xv0.x, dp0);
            dp1 = USE_U8_MMA ? dp4a_u8s8(q_hi, xv1.x, dp1) : dp4a_s8s8(q_hi, xv1.x, dp1);

            // t = 1: steps 1 & 5
            unpack_fine_pair<F_BITS>(p0, p1, p2, 1, fl, fh);
            q_lo = decode_q4<F_BITS, USE_U8_MMA>(w_prev, w0, 0x2345u, k0_1, k1_1, fl);
            q_hi = decode_q4<F_BITS, USE_U8_MMA>(w0,     w1, 0x2345u, k0_1, k1_1, fh);
            dp0 = USE_U8_MMA ? dp4a_u8s8(q_lo, xv0.y, dp0) : dp4a_s8s8(q_lo, xv0.y, dp0);
            dp1 = USE_U8_MMA ? dp4a_u8s8(q_hi, xv1.y, dp1) : dp4a_s8s8(q_hi, xv1.y, dp1);

            // t = 2: steps 2 & 6
            unpack_fine_pair<F_BITS>(p0, p1, p2, 2, fl, fh);
            q_lo = decode_q4<F_BITS, USE_U8_MMA>(w_prev, w0, 0x3456u, k0_2, k1_2, fl);
            q_hi = decode_q4<F_BITS, USE_U8_MMA>(w0,     w1, 0x3456u, k0_2, k1_2, fh);
            dp0 = USE_U8_MMA ? dp4a_u8s8(q_lo, xv0.z, dp0) : dp4a_s8s8(q_lo, xv0.z, dp0);
            dp1 = USE_U8_MMA ? dp4a_u8s8(q_hi, xv1.z, dp1) : dp4a_s8s8(q_hi, xv1.z, dp1);

            // t = 3: steps 3 & 7
            unpack_fine_pair<F_BITS>(p0, p1, p2, 3, fl, fh);
            q_lo = decode_q4<F_BITS, USE_U8_MMA>(w_prev, w0, 0x4567u, k0_3, k1_3, fl);
            q_hi = decode_q4<F_BITS, USE_U8_MMA>(w0,     w1, 0x4567u, k0_3, k1_3, fh);
            dp0 = USE_U8_MMA ? dp4a_u8s8(q_lo, xv0.w, dp0) : dp4a_s8s8(q_lo, xv0.w, dp0);
            dp1 = USE_U8_MMA ? dp4a_u8s8(q_hi, xv1.w, dp1) : dp4a_s8s8(q_hi, xv1.w, dp1);

            w_prev = w1;
        }

        const int dp_tot = dp0 + dp1;
        const int h_idx  = blk * 2 + half;
        // Charge factored-centre correction ONCE (warp == 0) per H256 half!
        const float c_corr = (warp == 0) ? (__ldg(xs_tok + h_idx) * neg_c) : 0.0f;
        const float part   = fmaf((float) dp_tot, __ldg(xd_tok + h_idx), c_corr);
        const float other  = __shfl_xor_sync(0xFFFFFFFFu, part, 16);
        if (half == 0) {
            acc = fmaf(__half2float(sd[row]), part + other, acc);
        }

        stage ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (half == 0) {
        s_red[warp * 16 + row] = acc;
    }
    __syncthreads();
    if (warp == 0 && half == 0) {
        const float tot = s_red[row] + s_red[16 + row] + s_red[32 + row] + s_red[48 + row];
        Y[y_off + slab * 16 + row] = tot;
    }
#else
    (void)W; (void)Xq; (void)Xd; (void)Xs; (void)Y; (void)ldy; (void)M; (void)K;
    (void)nb02; (void)ids; (void)n_used; (void)ne11; (void)ids_nb0; (void)ids_nb1;
#endif
}

// =================================================================================================
// 3. Verify / Multi-User IMMA Kernel (N = 2..16) - mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32
// =================================================================================================
template <int F_BITS, int NTILES, bool USE_U8_MMA>
static __global__ void __launch_bounds__(128, 2) k_aitv_verify_imma(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTILES == 1 || NTILES == 2, "NTILES in {1,2}");
    const int slab = blockIdx.x;
    if (slab * 16 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int n_blk   = K >> 9;
    const int n_h256  = K >> 8;
    constexpr int BLK_B  = blk_bytes<F_BITS>();
    constexpr int CHUNKS = blk_chunks16<F_BITS>();
    constexpr int FW_ROW = fw_row_words<F_BITS>();
    const int64_t slab_bytes = (int64_t) n_blk * BLK_B;
    const uint8_t * slab_ptr = W + (int64_t) slab * slab_bytes;

    // CTA-shared double-buffered block ring (10.3 KiB AIT5V, 8.1 KiB AIT4V)
    __shared__ __align__(16) uint8_t s_ring[2][BLK_B];

    // Lane-invariant multipliers & byte-perm selector (loaded ONCE outside the K-loop!)
    const uint32_t k0_t   = c_k0[t];
    const uint32_t k1_t   = c_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    constexpr float neg_c = neg_centre_eff<F_BITS, USE_U8_MMA>();

    auto stage_cta128 = [&](uint8_t * dst_sm, const uint8_t * src_gm) {
        const uint32_t sm_base = (uint32_t) __cvta_generic_to_shared(dst_sm);
#pragma unroll
        for (int i = tid; i < CHUNKS; i += 128) {
            cp_async_cg16(sm_base + (uint32_t) (i * 16), src_gm + (size_t) i * 16u);
        }
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int h256   = warp >> 1; // warps 0,1 -> H256 #0; warps 2,3 -> H256 #1
    const int sub    = warp & 1;  // sub=0 -> groups 0..3; sub=1 -> groups 4..7
    const int g_base = h256 * 8 + sub * 4;

    int stage = 0;
    if (n_blk > 0) {
        stage_cta128(s_ring[0], slab_ptr);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        // s_ring[stage] has landed and every warp is done with s_ring[stage ^ 1] (block blk - 1) before it is refilled
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage_cta128(s_ring[stage ^ 1], slab_ptr + (int64_t) (blk + 1) * BLK_B);
            cp_async_commit();
        }

        const uint8_t  * cur = s_ring[stage];
        const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
        const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + CW_OFF) + g * 32;
        const uint32_t * cw1 = cw0 + 8 * 32;
        const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + FW_OFF) + g * FW_ROW;
        const uint32_t * fw1 = fw0 + 8 * FW_ROW;

        const float d_lo = __half2float(sd[g]);
        const float d_hi = __half2float(sd[g + 8]);

        uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
        uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];

        int c_int[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            c_int[nt][0] = 0; c_int[nt][1] = 0; c_int[nt][2] = 0; c_int[nt][3] = 0;
        }

#pragma unroll 2
        for (int j_loc = 0; j_loc < 4; ++j_loc) {
            const int grp = g_base + j_loc;
            const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
            const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
            uint32_t p00, p01, p02, p10, p11, p12;
            load_fine_grp<F_BITS>(fw0, grp, p00, p01, p02);
            load_fine_grp<F_BITS>(fw1, grp, p10, p11, p12);
            uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
            unpack_fine_pair<F_BITS>(p00, p01, p02, t, f0_lo, f0_hi);
            unpack_fine_pair<F_BITS>(p10, p11, p12, t, f1_lo, f1_hi);

            uint32_t a[4];
            a[0] = decode_q4<F_BITS, USE_U8_MMA>(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
            a[1] = decode_q4<F_BITS, USE_U8_MMA>(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
            a[2] = decode_q4<F_BITS, USE_U8_MMA>(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
            a[3] = decode_q4<F_BITS, USE_U8_MMA>(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
            wp0 = w0_b;
            wp1 = w1_b;

            const int k_off = blk * 512 + grp * 32;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tok = nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (tok < N) {
                    const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) tok * K + k_off);
                    b0 = __ldg(xp + t);
                    b1 = __ldg(xp + 4 + t);
                }
                mma_m16n8k32<USE_U8_MMA>(c_int[nt], a, b0, b1);
            }
        }

        const int h_idx = blk * 2 + h256;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col0 = nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][0] = fmaf(d_lo, fmaf((float) c_int[nt][0], xd0, c0), acc[nt][0]);
                acc[nt][2] = fmaf(d_hi, fmaf((float) c_int[nt][2], xd0, c0), acc[nt][2]);
            }
            if (col1 < N) {
                const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][1] = fmaf(d_lo, fmaf((float) c_int[nt][1], xd1, c1), acc[nt][1]);
                acc[nt][3] = fmaf(d_hi, fmaf((float) c_int[nt][3], xd1, c1), acc[nt][3]);
            }
        }
        stage ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    constexpr int W_STRIDE = NTILES * 128;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 0] = acc[nt][0];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 1] = acc[nt][1];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 2] = acc[nt][2];
        s_red[warp * W_STRIDE + nt * 128 + lane * 4 + 3] = acc[nt][3];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int base = nt * 128 + lane * 4;
            const float r0 = s_red[base + 0] + s_red[W_STRIDE + base + 0] + s_red[2 * W_STRIDE + base + 0] + s_red[3 * W_STRIDE + base + 0];
            const float r1 = s_red[base + 1] + s_red[W_STRIDE + base + 1] + s_red[2 * W_STRIDE + base + 1] + s_red[3 * W_STRIDE + base + 1];
            const float r2 = s_red[base + 2] + s_red[W_STRIDE + base + 2] + s_red[2 * W_STRIDE + base + 2] + s_red[3 * W_STRIDE + base + 2];
            const float r3 = s_red[base + 3] + s_red[W_STRIDE + base + 3] + s_red[2 * W_STRIDE + base + 3] + s_red[3 * W_STRIDE + base + 3];
            const int col0 = nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = r0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = r2;
            }
            if (col1 < N) {
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = r1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = r3;
            }
        }
    }
#else
    (void)W; (void)Xq; (void)Xd; (void)Xs; (void)Y; (void)ldy; (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 4. Prefill IMMA GEMM (N > 16): BM=64 (4 slabs) x BN=128 x BK=64, 256 threads (8 warps = 2x4 grid)
//    - Cooperative W decode into bank-conflict-free s_A[64][20] (5,120 B): 4x less weight decode ALU!
//    - Double-buffered cp.async.cg Xq staging into bank-conflict-free s_B[2][128][20] (20,480 B): 4x less Xq HBM!
//    - Total SMEM = 26,112 B (<= 48 KiB, 2 CTAs/SM = 16 warps/SM on sm_86, 0 B spills!)
// =================================================================================================
template <int F_BITS, bool USE_U8_MMA>
static __global__ void __launch_bounds__(256, 2) k_aitv_prefill_imma(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = 4; // 32 cols/warp x 4 N-warps = BN=128; 2 slabs/warp x 2 M-warps = BM=64
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2; // 0..1 (each covers 2 slabs = 32 rows)
    const int wn   = warp & 3;  // 0..3 (each covers 4 n=8 tiles = 32 cols)
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int n_slabs  = M >> 4;
    const int slab0    = blockIdx.x * 4;
    const int col0     = blockIdx.y * 128;
    const int col_base = col0 + wn * 32;
    const int m_base   = wm * 32;
    const int n_blk    = K >> 9;
    const int n_h256   = K >> 8;
    constexpr int BLK_B  = blk_bytes<F_BITS>();
    constexpr int FW_ROW = fw_row_words<F_BITS>();
    constexpr int FW_GRP = fw_grp_words<F_BITS>();
    const int64_t slab_bytes = (int64_t) n_blk * BLK_B;

    // 80-byte stride (20 u32 = 5 x 16B) guarantees 16B cp.async alignment AND 0-way bank conflicts across g=0..7!
    __shared__ __align__(16) uint32_t s_A[64][20];     //  5,120 B: decoded u8/s8 weights for BM=64 x BK=64
    __shared__ __align__(16) uint32_t s_B[2][128][20]; // 20,480 B: double-buffered s8 Xq for BN=128 x BK=64
    __shared__ float                  s_D[2][64];      //    512 B: FP32 row scales, double-buffered by 512-col block

    constexpr float neg_c = neg_centre_eff<F_BITS, USE_U8_MMA>();

    float acc[2][NTILES][4];
#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[ms][nt][0] = 0.0f; acc[ms][nt][1] = 0.0f; acc[ms][nt][2] = 0.0f; acc[ms][nt][3] = 0.0f;
        }
    }

    auto load_xq_bk64 = [&](int buf, int k_off) {
        // 128 tokens x 4 uint4 (64 B) = 512 chunks -> 2 chunks per thread across 256 threads
        const int tok_a = tid >> 2;       // 0..63
        const int u4_i  = tid & 3;        // 0..3 (16 B chunk inside BK=64)
        const int tok_b = tok_a + 64;     // 64..127
        const int gt_a  = col0 + tok_a;
        const int gt_b  = col0 + tok_b;
        const uint32_t sm_a = (uint32_t) __cvta_generic_to_shared(&s_B[buf][tok_a][u4_i * 4]);
        const uint32_t sm_b = (uint32_t) __cvta_generic_to_shared(&s_B[buf][tok_b][u4_i * 4]);
        if (gt_a < N) {
            cp_async_cg16(sm_a, Xq + (int64_t) gt_a * K + k_off + u4_i * 16);
        } else {
            *reinterpret_cast<uint4 *>(&s_B[buf][tok_a][u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gt_b < N) {
            cp_async_cg16(sm_b, Xq + (int64_t) gt_b * K + k_off + u4_i * 16);
        } else {
            *reinterpret_cast<uint4 *>(&s_B[buf][tok_b][u4_i * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto decode_w_bk64 = [&](int blk, int grp0) {
        // 64 rows x 16 4-wt steps = 1024 words -> 4 decodes per thread across 256 threads!
        const int step_loc = tid & 15;       // 0..15 (8 steps for grp0, 8 steps for grp0+1)
        const int j_sub    = step_loc >> 3;  // 0..1
        const int m8       = step_loc & 7;   // 0..7
        const int t4       = m8 & 3;         // 0..3
        const int hi_half  = m8 >> 2;        // 0..1
        const int grp      = grp0 + j_sub;
        const int w_idx    = grp * 2 + hi_half;
        const int wp_idx   = (w_idx - 1) & 31;
        const uint32_t k0  = c_k0[t4];
        const uint32_t k1  = c_k1[t4];
        const uint32_t prm = 0x1234u + 0x1111u * (uint32_t) t4;
        const int sr       = (tid >> 4) & 15; // 0..15 (row within slab!)

#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const int r = s_idx * 16 + sr;
            const int slab_clamped = (slab0 + s_idx < n_slabs) ? (slab0 + s_idx) : (n_slabs - 1);
            const uint8_t  * bp = W + (int64_t) slab_clamped * slab_bytes + (int64_t) blk * BLK_B;
            const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp + CW_OFF) + sr * 32;
            const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + FW_OFF) + sr * FW_ROW + grp * FW_GRP;
            const uint32_t w_cur = __ldg(cw + w_idx);
            const uint32_t w_prv = __ldg(cw + wp_idx);
            const uint32_t lo_w  = __ldg(fw + hi_half);
            uint32_t f_sh;
            if constexpr (F_BITS == 3) {
                const uint32_t p2 = __ldg(fw + 2);
                f_sh = (((lo_w >> (t4 << 1)) & 0x03030303u) << 3)
                     | (((p2 >> m8) & 0x01010101u) << 5);
            } else {
                f_sh = ((lo_w >> (t4 << 1)) & 0x03030303u) << 4;
            }
            s_A[r][step_loc] = decode_q4<F_BITS, USE_U8_MMA>(w_prv, w_cur, prm, k0, k1, f_sh);
        }
    };

    // Prefetch first BK=64 Xq tile into s_B[0]
    int b_stage = 0;
    if (n_blk > 0) {
        load_xq_bk64(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        // Load all 64 FP16 row scales for this 512-col block once; alternate buffers because the block blk - 1
        // epilogue reads of s_D are not fenced by a barrier before this write
        float * s_Dc = s_D[blk & 1];
        if (tid < 64) {
            const int s_idx = tid >> 4;
            const int sr    = tid & 15;
            const int sc_slab = (slab0 + s_idx < n_slabs) ? (slab0 + s_idx) : (n_slabs - 1);
            const __half * sd = reinterpret_cast<const __half *>(W + (int64_t) sc_slab * slab_bytes + (int64_t) blk * BLK_B + SC_OFF);
            s_Dc[tid] = __half2float(__ldg(sd + sr));
        }

#pragma unroll 1
        for (int h256 = 0; h256 < 2; ++h256) {
            int c_int[2][NTILES][4];
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    c_int[ms][nt][0] = 0; c_int[ms][nt][1] = 0; c_int[ms][nt][2] = 0; c_int[ms][nt][3] = 0;
                }
            }

#pragma unroll 1
            for (int ck = 0; ck < 4; ++ck) {
                const int grp0 = h256 * 8 + ck * 2;
                // Decode current BK=64 W into s_A while async Xq transfer completes!
                decode_w_bk64(blk, grp0);
                // Issue prefetch for NEXT BK=64 Xq tile (if any) into s_B[b_stage ^ 1]
                const int nxt_k = blk * 512 + grp0 * 32 + 64;
                if (nxt_k < K) {
                    load_xq_bk64(b_stage ^ 1, nxt_k);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                // Execute 2 k=32 MMA steps x 2 M-slabs x 4 N-tiles = 16 Tensor Core MMAs per warp!
#pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    const int ku = k32 * 8;
                    uint32_t a0[4], a1[4];
                    a0[0] = s_A[m_base + g][ku + t];
                    a0[1] = s_A[m_base + g + 8][ku + t];
                    a0[2] = s_A[m_base + g][ku + 4 + t];
                    a0[3] = s_A[m_base + g + 8][ku + 4 + t];
                    a1[0] = s_A[m_base + 16 + g][ku + t];
                    a1[1] = s_A[m_base + 16 + g + 8][ku + t];
                    a1[2] = s_A[m_base + 16 + g][ku + 4 + t];
                    a1[3] = s_A[m_base + 16 + g + 8][ku + 4 + t];

#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tok_loc = wn * 32 + nt * 8 + g;
                        const uint32_t b0 = s_B[b_stage][tok_loc][ku + t];
                        const uint32_t b1 = s_B[b_stage][tok_loc][ku + 4 + t];
                        mma_m16n8k32<USE_U8_MMA>(c_int[0][nt], a0, b0, b1);
                        mma_m16n8k32<USE_U8_MMA>(c_int[1][nt], a1, b0, b1);
                    }
                }
                __syncthreads();
                b_stage ^= 1;
            }

            const int h_idx = blk * 2 + h256;
            const float d0_lo = s_Dc[m_base + g];
            const float d0_hi = s_Dc[m_base + g + 8];
            const float d1_lo = s_Dc[m_base + 16 + g];
            const float d1_hi = s_Dc[m_base + 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col_a = col_base + nt * 8 + 2 * t;
                const int col_b = col_a + 1;
                if (col_a < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col_a * n_h256 + h_idx);
                    const float xs0 = __ldg(Xs + (int64_t) col_a * n_h256 + h_idx) * neg_c;
                    acc[0][nt][0] = fmaf(d0_lo, fmaf((float) c_int[0][nt][0], xd0, xs0), acc[0][nt][0]);
                    acc[0][nt][2] = fmaf(d0_hi, fmaf((float) c_int[0][nt][2], xd0, xs0), acc[0][nt][2]);
                    acc[1][nt][0] = fmaf(d1_lo, fmaf((float) c_int[1][nt][0], xd0, xs0), acc[1][nt][0]);
                    acc[1][nt][2] = fmaf(d1_hi, fmaf((float) c_int[1][nt][2], xd0, xs0), acc[1][nt][2]);
                }
                if (col_b < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col_b * n_h256 + h_idx);
                    const float xs1 = __ldg(Xs + (int64_t) col_b * n_h256 + h_idx) * neg_c;
                    acc[0][nt][1] = fmaf(d0_lo, fmaf((float) c_int[0][nt][1], xd1, xs1), acc[0][nt][1]);
                    acc[0][nt][3] = fmaf(d0_hi, fmaf((float) c_int[0][nt][3], xd1, xs1), acc[0][nt][3]);
                    acc[1][nt][1] = fmaf(d1_lo, fmaf((float) c_int[1][nt][1], xd1, xs1), acc[1][nt][1]);
                    acc[1][nt][3] = fmaf(d1_hi, fmaf((float) c_int[1][nt][3], xd1, xs1), acc[1][nt][3]);
                }
            }
        }
    }

#pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int row_lo = slab0 * 16 + m_base + ms * 16 + g;
        const int row_hi = row_lo + 8;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int col_a = col_base + nt * 8 + 2 * t;
            const int col_b = col_a + 1;
            if (col_a < N) {
                if (row_lo < M) Y[(int64_t) col_a * ldy + row_lo] = acc[ms][nt][0];
                if (row_hi < M) Y[(int64_t) col_a * ldy + row_hi] = acc[ms][nt][2];
            }
            if (col_b < N) {
                if (row_lo < M) Y[(int64_t) col_b * ldy + row_lo] = acc[ms][nt][1];
                if (row_hi < M) Y[(int64_t) col_b * ldy + row_hi] = acc[ms][nt][3];
            }
        }
    }
#else
    (void)W; (void)Xq; (void)Xd; (void)Xs; (void)Y; (void)ldy; (void)M; (void)N; (void)K;
#endif
}

} // namespace ait4v_kern

namespace ait4v_kern {

// Smallest shared memory carveout that keeps the kernel's maximum CTAs/SM, set once per kernel and device. The rest of
// the 128 KiB stays L1 for the __ldg activation / scale reads. The driver rounds the percentage up to the next supported
// capacity.
template <auto KERN>
static void aitv_set_carveout(int nt) {
    static std::atomic<uint32_t> done{0u};
    const int dev = ggml_cuda_get_device();
    const uint32_t bit = 1u << ((unsigned) dev & 31u);
    if ((done.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
    const void * fn = reinterpret_cast<const void *>(KERN);
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
    int ctas_max = 0;
    int smem_sm  = 0;
    int reserved = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, KERN, nt, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
    const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + reserved);
    if (smem_sm > 0 && need < smem_sm) {
        const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct));
        int ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, KERN, nt, 0));
        if (ctas < ctas_max) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                    (int) cudaSharedmemCarveoutMaxShared));
        }
    }
    done.fetch_or(bit, std::memory_order_release);
}

template <int F_BITS>
static void aitv_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream) {
    const int n_slabs = (int) (M / 16);
    if (N == 1) {
        if (mode == 0) {
            aitv_set_carveout<k_aitv_decode_t1<F_BITS, true, false>>(128);
            k_aitv_decode_t1<F_BITS, true, false><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) K, 0, nullptr, 1, 1, 0, 0);
        } else {
            aitv_set_carveout<k_aitv_decode_t1<F_BITS, false, false>>(128);
            k_aitv_decode_t1<F_BITS, false, false><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) K, 0, nullptr, 1, 1, 0, 0);
        }
    } else if (N <= 8) {
        if (mode == 0) {
            aitv_set_carveout<k_aitv_verify_imma<F_BITS, 1, true>>(128);
            k_aitv_verify_imma<F_BITS, 1, true><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        } else {
            aitv_set_carveout<k_aitv_verify_imma<F_BITS, 1, false>>(128);
            k_aitv_verify_imma<F_BITS, 1, false><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        }
    } else if (N <= 16) {
        if (mode == 0) {
            aitv_set_carveout<k_aitv_verify_imma<F_BITS, 2, true>>(128);
            k_aitv_verify_imma<F_BITS, 2, true><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        } else {
            aitv_set_carveout<k_aitv_verify_imma<F_BITS, 2, false>>(128);
            k_aitv_verify_imma<F_BITS, 2, false><<<n_slabs, 128, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        }
    } else {
        const dim3 grid((n_slabs + 3) / 4, (int) ((N + 127) / 128));
        if (mode == 0) {
            aitv_set_carveout<k_aitv_prefill_imma<F_BITS, true>>(256);
            k_aitv_prefill_imma<F_BITS, true><<<grid, 256, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        } else {
            aitv_set_carveout<k_aitv_prefill_imma<F_BITS, false>>(256);
            k_aitv_prefill_imma<F_BITS, false><<<grid, 256, 0, stream>>>(
                W, Xq, Xd, Xs, Y, ldy, (int) M, (int) N, (int) K);
        }
    }
}

} // namespace ait4v_kern

void ggml_cuda_ait4v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream) {
    ait4v_kern::aitv_mul_mat_raw<2>(W, Xq, Xd, Xs, Y, M, N, K, ldy, mode, stream);
}

void ggml_cuda_op_mul_mat_ait4v(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_AIT4V_U2_512);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    GGML_ASSERT((K % AIT5V_BLOCK_K) == 0 && (M % AIT5V_SLAB_ROWS) == 0);

    cudaStream_t stream = ctx.stream();
    const size_t xq_b = (size_t) N * (size_t) K;
    const size_t xd_b = (size_t) N * (size_t) (K >> 8) * sizeof(float);
    const size_t tot_b = ((xq_b + 255u) & ~255u) + 2u * ((xd_b + 255u) & ~255u);

    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), tot_b);
    int8_t * d_xq = reinterpret_cast<int8_t *>(tmp.get());
    float  * d_xd = reinterpret_cast<float  *>(tmp.get() + ((xq_b + 255u) & ~255u));
    float  * d_xs = reinterpret_cast<float  *>(reinterpret_cast<uint8_t *>(d_xd) + ((xd_b + 255u) & ~255u));

    ggml_cuda_ait5v_prep_q8(static_cast<const float *>(src1->data), N, K, d_xq, d_xd, d_xs, stream);
    const uint8_t * W = static_cast<const uint8_t *>(src0->data);
    float * Y = static_cast<float *>(dst->data);
    const int64_t ldy = dst->nb[1] / sizeof(float);
    if (ggml_cuda_aitv_igemm_try(ctx, src0->type, W, d_xq, d_xd, d_xs, Y, M, N, K, ldy, stream)) {
        return;
    }
    ggml_cuda_ait4v_mul_mat_raw(W, d_xq, d_xd, d_xs, Y, M, N, K, ldy, 0, stream);
}

void ggml_cuda_op_mul_mat_id_ait4v(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(src0->type == GGML_TYPE_AIT4V_U2_512);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int64_t K      = src0->ne[0];
    const int64_t M      = src0->ne[1];
    const int64_t ne11   = src1->ne[1];
    const int64_t n_tok  = src1->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_in   = ne11 * n_tok;
    GGML_ASSERT((K % AIT5V_BLOCK_K) == 0 && (M % AIT5V_SLAB_ROWS) == 0);

    cudaStream_t stream = ctx.stream();
    const size_t xq_b = (size_t) n_in * (size_t) K;
    const size_t xd_b = (size_t) n_in * (size_t) (K >> 8) * sizeof(float);
    const size_t tot_b = ((xq_b + 255u) & ~255u) + 2u * ((xd_b + 255u) & ~255u);

    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), tot_b);
    int8_t * d_xq = reinterpret_cast<int8_t *>(tmp.get());
    float  * d_xd = reinterpret_cast<float  *>(tmp.get() + ((xq_b + 255u) & ~255u));
    float  * d_xs = reinterpret_cast<float  *>(reinterpret_cast<uint8_t *>(d_xd) + ((xd_b + 255u) & ~255u));

    ggml_cuda_ait5v_prep_q8(static_cast<const float *>(src1->data), n_in, K, d_xq, d_xd, d_xs, stream);

    const dim3 grid((int) (M / 16), (int) (n_used * n_tok));
    const uint8_t * W   = static_cast<const uint8_t *>(src0->data);
    float         * Y   = static_cast<float *>(dst->data);
    const int64_t   ldy = dst->nb[1] / sizeof(float);
    const int32_t * eid = static_cast<const int32_t *>(ids->data);
    ait4v_kern::aitv_set_carveout<ait4v_kern::k_aitv_decode_t1<2, true, true>>(128);
    ait4v_kern::k_aitv_decode_t1<2, true, true><<<grid, 128, 0, stream>>>(
        W, d_xq, d_xd, d_xs, Y, ldy, (int) M, (int) K, src0->nb[2],
        eid, (int) n_used, (int) ne11, ids->nb[0], ids->nb[1]);
}

#endif // NVIDIA CUDA
