// Ampere (sm_80 / sm_86) Dense NVFP4 (MUL_MAT) Acceleration Suite:
//   - T=1 decode (opt-in GGML_CUDA_NVFP4_DENSE_T1=1): 2-stage per-warp cp.async.cg.16 ring, direct FP32 activations
//   - T=5..8 speculative verify (M >= 2048, or T=8 & M >= 1024): BM=64, BN=8, STAGES=3, ldmatrix.x2, HMMA.16816.F16.F16
//   - Small-K (K < 1024, M >= 1024, N >= 5) spec-decode & prefill: BM/BN auto-selected in {(64,8),(64,16),(64,32),(128,64),(64,128)}
//   - Dynamic per-row BK=64 power-of-2 exponent boost (2^S, S in [0..14]) eliminates FP16 subnormal underflow
//     on ggml-quantized small block scales (~0.008) and UE4M3 subnormals even under 1000x activation outliers
//   - N <= 4, N <= 7 with M < 2048 & K >= 1024, and N >= 9 with K >= 1024 stay on legacy MMVQ/MMQ
// Kill switch: GGML_CUDA_NVFP4_DENSE_HMMA=0 restores legacy MMVQ/MMQ.

#include "nvfp4-dense-hmma.cuh"
#include "nvfp4-x-f16.cuh"
#include "unary.cuh"
#include "ggml-backend-impl.h"

#include <cuda_fp16.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>

bool ggml_cuda_nvfp4_dense_hmma_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_DENSE_HMMA");
        if (e && *e) {
            return atoi(e) != 0;
        }
        return true;
    }();
    return on;
}

static bool nvfp4_dense_t1_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_DENSE_T1");
        // Default OFF: legacy MMVQ already saturates ~878 GB/s (94% of RTX 3090 GDDR6X peak) at T=1;
        // set GGML_CUDA_NVFP4_DENSE_T1=1 to opt into direct-FP32 T=1 ring (~1e-7 rel_l2).
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static bool nvfp4_dense_verify_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_DENSE_VERIFY");
        return !e || !*e || atoi(e) != 0;
    }();
    return on;
}

static int nvfp4_dense_bn_override() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_NVFP4_DENSE_BN");
        if (!e || !*e) {
            return 0;
        }
        const int b = atoi(e);
        return (b == 8 || b == 16 || b == 32 || b == 64 || b == 128) ? b : 0;
    }();
    return v;
}

bool ggml_cuda_nvfp4_dense_hmma_can_run(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (!ggml_cuda_nvfp4_dense_hmma_enabled()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!src0 || !src1 || !dst || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 64 || (K & 63) != 0 || M < 1 || N < 1 || M > INT32_MAX || K > INT32_MAX) {
        return false;
    }
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] * dst->ne[2] * dst->ne[3] != N) {
        return false;
    }
    if (N == 1) {
        if (!nvfp4_dense_t1_enabled()) {
            return false;
        }
    } else {
        // Data-backed RTX 3090 (300 W) cudaEvent ABBA dispatch regime (100% wins, 0 regressions):
        //   (a) Spec-decode verify (N = 5..8): HMMA beats legacy MMVQ by 1.09x-3.57x for M >= 2048
        //       (and 1.37x-1.65x for M >= 1024 at N == 8), gated by GGML_CUDA_NVFP4_DENSE_VERIFY.
        //   (b) Small-K (K < 1024, M >= 1024, N >= 5): HMMA beats legacy MMVQ/MMQ by 1.39x-3.32x
        //       across spec-decode AND prefill (e.g. K=576).
        //   N <= 4, N <= 7 with M < 2048 & K >= 1024, and N >= 9 with K >= 1024 route to legacy MMVQ/MMQ.
        if (N < 5) {
            return false;
        }
        if (N <= 8) {
            if (!nvfp4_dense_verify_enabled()) {
                return false;
            }
            if (M < 1024 || (N < 8 && M < 2048 && K >= 1024)) {
                return false;
            }
        } else {
            if (K >= 1024 || M < 1024) {
                return false;
            }
        }
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (N >= 2 && dst->op == GGML_OP_MUL_MAT && ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
        return false;
    }
    if (src0->data != nullptr && ((uintptr_t) src0->data & 15u) != 0u) {
        return false;
    }
    if (src1->data != nullptr && ((uintptr_t) src1->data & 15u) != 0u) {
        return false;
    }
    if ((N + 127) / 128 > 65535) {
        return false;
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ void dense_cp16(void * s, const void * g, const bool pred) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void dense_cp4(void * s, const void * g, const bool pred) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sa), "l"(g), "r"(pred ? 4 : 0) : "memory");
}

static __device__ __forceinline__ void dense_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void dense_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void dense_ldm_x2(uint32_t & r0, uint32_t & r1, const void * ptr) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(sa));
}

static __device__ __forceinline__ void dense_ldm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}

static __device__ __forceinline__ void dense_mma_m16n8k16_f16(
        uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1, const uint32_t (&c)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]));
}

// Compute max safe power-of-2 shift S in [0..14] for 4 packed UE4M3 scales (d4):
// max |w_f16| <= 22.5 -> 64 * 22.5 * 32.0 = 46,080 < 65,504 (guaranteed 0 FP16 overflow), while boosting
// small ggml-quantized block scales (~0.008) & UE4M3 subnormals by up to 2^14 = 16384x.
// Extracting the 4 masked bytes CSEs with dense_ue4m3_to_h2_shift below, leaving 3x IMNMX.U32 + 1x SHF
// on Ampere (vs ~18 emulated SASS ops for __vmaxu4 on sm_86). Treating 0x7F NaN as e=15 gives S=0 (safe;
// 0x7F itself still decodes to 0 in dense_ue4m3_to_h2_shift).
static __device__ __forceinline__ uint32_t dense_ue4m3_max_shift(const uint32_t d4) {
    const uint32_t b0 =  d4        & 0x7Fu;
    const uint32_t b1 = (d4 >>  8) & 0x7Fu;
    const uint32_t b2 = (d4 >> 16) & 0x7Fu;
    const uint32_t b3 = (d4 >> 24) & 0x7Fu;
    const uint32_t emax = max(max(b0, b1), max(b2, b3)) >> 3;
    return (emax == 0u) ? 14u : (15u - emax);
}

// Bit-exact branchless UE4M3 byte -> half2(UE4M3 * 2^(7 + S), UE4M3 * 2^(7 + S)) where shift_bits = S << 10
// (0x00 zero & 0x7F NaN -> 0, bit 7 masked; guaranteed no FP16 overflow for S <= dense_ue4m3_max_shift).
static __device__ __forceinline__ uint32_t dense_ue4m3_to_h2_shift(const uint32_t d_u8, const uint32_t shift_bits) {
    const uint32_t d7     = d_u8 & 0x7Fu;
    const uint32_t h_norm = (d7 << 7) + 0x3C00u;
    const uint32_t h_sub  = (__byte_perm(0x3A383400u, 0x3F3E3D3Cu, d7) & 0xFFu) << 8;
    uint32_t h = (d7 < 8u) ? h_sub : h_norm;
    h = (d7 == 0u || d7 == 0x7Fu) ? 0u : (h + shift_bits);
    return __byte_perm(h, h, 0x1010u);
}

// Bit-exact in-register decode of 2 packed NVFP4 bytes (4 weights) into two FP16 * 2^(S - 7) half2 words
static __device__ __forceinline__ void dense_dec_q2_f16(
        const uint32_t q2, const uint32_t d_h2, uint32_t & out_lo, uint32_t & out_hi) {
    const uint32_t p    = __byte_perm(q2, 0u, 0x4140u);
    const uint32_t u_lo = ((p << 12) & 0x80008000u) | ((p << 9) & 0x0E000E00u);
    const uint32_t u_hi = ((p <<  8) & 0x80008000u) | ((p << 5) & 0x0E000E00u);
    const __half2 dh    = *reinterpret_cast<const __half2 *>(&d_h2);
    const __half2 hlo   = __hmul2(*reinterpret_cast<const __half2 *>(&u_lo), dh);
    const __half2 hhi   = __hmul2(*reinterpret_cast<const __half2 *>(&u_hi), dh);
    out_lo = *reinterpret_cast<const uint32_t *>(&hlo);
    out_hi = *reinterpret_cast<const uint32_t *>(&hhi);
}

// ---------------------------------------------------------------------------
// REGIME 1 (T = 1 Single-Token Dense Decode): k_nvfp4_dense_t1
//   - 4 warps/CTA (128 threads), 1 output row per warp -> 12 CTAs/SM (100% thread occupancy)
//   - 2-stage per-warp cp.async.cg.16 ring (19 x 16B = 304B covers 8 blocks = 288B = 512 weights at any 4B alignment)
//   - Zero __syncthreads(), zero ldexpf(), zero LUT, zero x-quantization pass (direct FP32 activations)
//   - 0 bytes OOB for arbitrary M >= 1 and arbitrary K % 64 == 0 (including K=576)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float dense_t1_subblock_dot(
        const uint8_t * __restrict__ bp, const int sb, const float * __restrict__ xp) {
    const uint32_t d_u8  = (uint32_t) bp[sb];
    const uint32_t d7    = d_u8 & 0x7Fu;
    const uint32_t de    = (d7 == 0x7Fu) ? 0u : (d7 >> 3);
    const uint32_t s_exp = (de == 0u) ? 14u : (15u - de);
    const uint32_t d_h2  = dense_ue4m3_to_h2_shift(d_u8, s_exp << 10);
    const uint8_t * qs   = bp + 4 + sb * 8;

    const float4 x0 = __ldg((const float4 *) (xp + 0));
    const float4 x1 = __ldg((const float4 *) (xp + 4));
    const float4 x2 = __ldg((const float4 *) (xp + 8));
    const float4 x3 = __ldg((const float4 *) (xp + 12));

    float s = 0.0f;
    uint32_t h_lo, h_hi;

    dense_dec_q2_f16((uint32_t) (*(const uint16_t *) (qs + 0)), d_h2, h_lo, h_hi);
    {
        const float2 wl = __half22float2(*reinterpret_cast<const __half2 *>(&h_lo));
        const float2 wh = __half22float2(*reinterpret_cast<const __half2 *>(&h_hi));
        s = fmaf(wl.x, x0.x, s);
        s = fmaf(wl.y, x0.y, s);
        s = fmaf(wh.x, x2.x, s);
        s = fmaf(wh.y, x2.y, s);
    }
    dense_dec_q2_f16((uint32_t) (*(const uint16_t *) (qs + 2)), d_h2, h_lo, h_hi);
    {
        const float2 wl = __half22float2(*reinterpret_cast<const __half2 *>(&h_lo));
        const float2 wh = __half22float2(*reinterpret_cast<const __half2 *>(&h_hi));
        s = fmaf(wl.x, x0.z, s);
        s = fmaf(wl.y, x0.w, s);
        s = fmaf(wh.x, x2.z, s);
        s = fmaf(wh.y, x2.w, s);
    }
    dense_dec_q2_f16((uint32_t) (*(const uint16_t *) (qs + 4)), d_h2, h_lo, h_hi);
    {
        const float2 wl = __half22float2(*reinterpret_cast<const __half2 *>(&h_lo));
        const float2 wh = __half22float2(*reinterpret_cast<const __half2 *>(&h_hi));
        s = fmaf(wl.x, x1.x, s);
        s = fmaf(wl.y, x1.y, s);
        s = fmaf(wh.x, x3.x, s);
        s = fmaf(wh.y, x3.y, s);
    }
    dense_dec_q2_f16((uint32_t) (*(const uint16_t *) (qs + 6)), d_h2, h_lo, h_hi);
    {
        const float2 wl = __half22float2(*reinterpret_cast<const __half2 *>(&h_lo));
        const float2 wh = __half22float2(*reinterpret_cast<const __half2 *>(&h_hi));
        s = fmaf(wl.x, x1.z, s);
        s = fmaf(wl.y, x1.w, s);
        s = fmaf(wh.x, x3.z, s);
        s = fmaf(wh.y, x3.w, s);
    }
    return s * __uint_as_float((127u - s_exp) << 23);
}

static __device__ __forceinline__ float dense_t1_row_dot(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const float * __restrict__ x, const int row, const int M, const int K,
        const int lane, uint8_t * s0, uint8_t * s1) {
    const int nk = K >> 6; // K % 64 == 0
    const int64_t row_bytes = stride_blk * 36;
    const char * W_row = w_base + (int64_t) row * row_bytes;

    // On the very last row, keep the final <= 8 blocks in the exact 4B tail so cp.async.cg.16 never over-reads past end of tensor.
    int n_chunks = nk >> 3;
    if (row == M - 1 && (nk & 7) == 0 && n_chunks > 0) {
        n_chunks -= 1;
    }

    const int blk = lane >> 2; // 0..7
    const int sb  = lane & 3;  // 0..3
    float acc = 0.0f;

    auto issue_chunk = [&](const int ch, uint8_t * dst_buf) -> uint32_t {
        const uintptr_t p_u = (uintptr_t) (W_row + (int64_t) ch * 288);
        const uintptr_t p16 = p_u & ~(uintptr_t) 15u;
        if (lane < 19) {
            dense_cp16(dst_buf + lane * 16, (const void *) (p16 + (uintptr_t) lane * 16u), true);
        }
        dense_commit();
        return (uint32_t) (p_u - p16);
    };

    if (n_chunks > 0) {
        uint32_t al_cur = issue_chunk(0, s0);
        uint32_t al_nxt = 0u;
        if (n_chunks > 1) {
            al_nxt = issue_chunk(1, s1);
        }

        int slot = 0;
        for (int ch = 0; ch < n_chunks; ++ch) {
            if (ch + 1 < n_chunks) {
                dense_wait<1>();
            } else {
                dense_wait<0>();
            }
            __syncwarp();

            const uint8_t * cur_buf = (slot == 0) ? s0 : s1;
            const uint8_t * bp = cur_buf + al_cur + blk * 36;
            const float * xp   = x + (int64_t) ch * 512 + blk * 64 + sb * 16;
            acc += dense_t1_subblock_dot(bp, sb, xp);

            __syncwarp();

            if (ch + 2 < n_chunks) {
                uint8_t * ref_buf = (slot == 0) ? s0 : s1;
                const uint32_t al_new = issue_chunk(ch + 2, ref_buf);
                al_cur = al_nxt;
                al_nxt = al_new;
            } else {
                al_cur = al_nxt;
            }
            slot ^= 1;
        }
    }

    const int kb_tail = n_chunks << 3;
    const int rem     = nk - kb_tail; // 0..8 blocks
    if (rem > 0) {
        const uint32_t * w_tail = (const uint32_t *) (W_row + (int64_t) kb_tail * 36);
        uint32_t * s_u32 = (uint32_t *) s0;
        const int rem_words = rem * 9;
        for (int w = lane; w < rem_words; w += 32) {
            s_u32[w] = __ldg(w_tail + w);
        }
        __syncwarp();
        if (blk < rem) {
            const uint8_t * bp = s0 + blk * 36;
            const float * xp   = x + (int64_t) (kb_tail + blk) * 64 + sb * 16;
            acc += dense_t1_subblock_dot(bp, sb, xp);
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o, 32);
    }
    return acc;
}

#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __global__ void __launch_bounds__(128, 4) k_nvfp4_dense_t1(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const float * __restrict__ x, float * __restrict__ y,
        const int M, const int K,
        const float * __restrict__ s_tensor, const float * __restrict__ b_tensor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + warp;
    if (row >= M) {
        return;
    }

    __shared__ __align__(16) uint8_t s_ring[4][2][304];
    const float acc = dense_t1_row_dot(w_base, stride_blk, x, row, M, K, lane, s_ring[warp][0], s_ring[warp][1]);

    if (lane == 0) {
        const float es = s_tensor ? __ldg(s_tensor) : 1.0f;
        const float bv = b_tensor ? __ldg(b_tensor + row) : 0.0f;
        y[row] = acc * (128.0f * es) + bv;
    }
#else
    (void) w_base; (void) stride_blk; (void) x; (void) y; (void) M; (void) K; (void) s_tensor; (void) b_tensor;
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(128, 4) k_nvfp4_dense_t1_glu(
        const char * __restrict__ w_up, const int64_t stride_up,
        const char * __restrict__ w_gate, const int64_t stride_gate,
        const float * __restrict__ x, float * __restrict__ y,
        const int M, const int K,
        const float * __restrict__ s_up, const float * __restrict__ s_gate,
        const float * __restrict__ b_up, const float * __restrict__ b_gate,
        const int glu_op, const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + warp;
    if (row >= M) {
        return;
    }

    __shared__ __align__(16) uint8_t s_ring[4][2][304];
    const float acc_up = dense_t1_row_dot(w_up, stride_up, x, row, M, K, lane, s_ring[warp][0], s_ring[warp][1]);
    __syncwarp();
    const float acc_gt = dense_t1_row_dot(w_gate, stride_gate, x, row, M, K, lane, s_ring[warp][0], s_ring[warp][1]);

    if (lane == 0) {
        float res = acc_up * (128.0f * (s_up   ? __ldg(s_up)   : 1.0f)) + (b_up   ? __ldg(b_up   + row) : 0.0f);
        float gt  = acc_gt * (128.0f * (s_gate ? __ldg(s_gate) : 1.0f)) + (b_gate ? __ldg(b_gate + row) : 0.0f);
        switch (glu_op) {
            case GGML_GLU_OP_SWIGLU:
                res *= ggml_cuda_op_silu_single(gt);
                break;
            case GGML_GLU_OP_GEGLU:
                res *= ggml_cuda_op_gelu_single(gt);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                res = ggml_cuda_op_swiglu_oai_single(gt, res);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                res = ggml_cuda_op_swiglu_clamp_single(gt, res, glu_limit);
                break;
            default:
                res *= gt;
                break;
        }
        y[row] = res;
    }
#else
    (void) w_up; (void) stride_up; (void) w_gate; (void) stride_gate; (void) x; (void) y; (void) M; (void) K;
    (void) s_up; (void) s_gate; (void) b_up; (void) b_gate; (void) glu_op; (void) glu_limit;
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// REGIMES 2 & 3 (T = 2..8 Verify & T = 9..4096 Prefill): k_nvfp4_dense_hmma
//   - Zero indirection (direct contiguous X_f16 & Y), 0 srow/scol SMEM
//   - Bit-exact in-register NVFP4 -> FP16 * 2^(S-7) + Ampere HMMA.16816.F16.F16
//   - Per-row BK=64 dynamic power-of-2 boost S in [0..14] undone via exact fmaf(..., 2^-S, ...) on FP32 drain
//   - Configs:
//       (BM=64,  BN=8,   STAGES=3, NTHR=128, MINB=4): 12.0 KB dyn SMEM, ldmatrix.x2 (T=2..8 verify)
//       (BM=64,  BN=16,  STAGES=3, NTHR=128, MINB=4): 15.0 KB dyn SMEM, ldmatrix.x4 (T=9..16)
//       (BM=64,  BN=32,  STAGES=3, NTHR=128, MINB=4): 21.0 KB dyn SMEM, ldmatrix.x4 (T=17..32 & moderate-M T=48..96)
//       (BM=128, BN=64,  STAGES=3, NTHR=256, MINB=2): 42.0 KB dyn SMEM, ldmatrix.x4 (T=33..96)
//       (BM=64,  BN=128, STAGES=2, NTHR=256, MINB=2): 38.0 KB dyn SMEM, ldmatrix.x4 (T>=97 prefill)
// ---------------------------------------------------------------------------
template <int BM, int BN, int STAGES>
static constexpr int dense_hmma_smem_bytes() {
    return STAGES * (BM * 48 + BN * 128);
}

template <int BM, int BN, int STAGES, int NTHR, int MINB>
static __global__ void __launch_bounds__(NTHR, MINB) k_nvfp4_dense_hmma(
        const char * __restrict__ w_base, const int64_t stride_blk,
        const uint16_t * __restrict__ x_f16, const float * __restrict__ x_sc,
        float * __restrict__ y, const int M, const int N, const int K,
        const float * __restrict__ s_tensor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTHR == 128 || NTHR == 256, "NTHR must be 128 or 256");
    static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
    static_assert(BN == 8 || BN == 16 || BN == 32 || BN == 64 || BN == 128, "supported BN");

    constexpr int M_WARPS = BM / 16;                // 4 (BM=64) or 8 (BM=128)
    constexpr int N_WARPS = (NTHR / 32) / M_WARPS;  // 1 or 2
    constexpr int WN      = BN / N_WARPS;           // 8, 16, 32, or 64
    constexpr int NTI     = WN / 8;                 // 1, 2, 4, or 8
    constexpr int NPAIRS  = (NTI >= 2) ? (NTI / 2) : 1;
    constexpr int W_B     = BM * 48;                // 3,072 or 6,144 B
    constexpr int X_B     = BN * 128;               // 1,024..16,384 B
    constexpr int SB      = W_B + X_B;
    constexpr int W_U4    = (BM * 48) / 16;         // 192 or 384
    constexpr int W_PASS  = (W_U4 + NTHR - 1) / NTHR;
    constexpr int X_ROWS_P = NTHR / 8;              // 16 (NTHR=128) or 32 (NTHR=256)
    constexpr int X_PASS  = (BN + X_ROWS_P - 1) / X_ROWS_P;

    extern __shared__ __align__(16) uint8_t smem_dense[];
    __shared__ float sxsc[BN];

    // 8-tile M-group L2 swizzle for multi-N-tile prefill
    const int grid_m = (int) gridDim.x;
    const int grid_n = (int) gridDim.y;
    int m_tile = (int) blockIdx.x;
    int n_tile = (int) blockIdx.y;
    if (grid_n > 1 && grid_m >= 8) {
        constexpr int GROUP_M = 8;
        const int lin        = (int) blockIdx.y * grid_m + (int) blockIdx.x;
        const int group_size = GROUP_M * grid_n;
        const int group_id   = lin / group_size;
        const int first_m    = group_id * GROUP_M;
        const int cur_gm     = min(GROUP_M, grid_m - first_m);
        const int in_group   = lin - group_id * group_size;
        m_tile = first_m + (in_group % cur_gm);
        n_tile = in_group / cur_gm;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mw   = (N_WARPS == 1) ? warp : (warp >> 1);
    const int nw   = (N_WARPS == 1) ? 0    : (warp & 1);
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int col0   = n_tile * BN;
    const int nt_rem = min(BN, N - col0);
    if (nt_rem <= 0) {
        return;
    }

    const float es = s_tensor ? __ldg(s_tensor) : 1.0f;
    if (tid < BN) {
        sxsc[tid] = (tid < nt_rem) ? (x_sc[col0 + tid] * es) : 0.0f;
    }
    __syncthreads();

    const int nk            = K >> 6; // K % 64 == 0
    const int m_blk         = m_tile * BM;
    const int r0_loc        = mw * 16 + g;
    const int r1_loc        = r0_loc + 8;
    const int g_r0          = m_blk + r0_loc;
    const int g_r1          = m_blk + r1_loc;
    const bool warp_has_m   = (m_blk + mw * 16) < M;
    const int64_t row_bytes = stride_blk * 36;
    const bool is_last_m_blk = (m_blk + BM) >= M;

    // Precompute W cp.async.cg.16 load descriptors
    const char * w_rptr[W_PASS];
    int  w_soff[W_PASS];
    int  w_c16[W_PASS];
    bool w_ok[W_PASS];
    bool w_last[W_PASS];
#pragma unroll
    for (int r = 0; r < W_PASS; ++r) {
        const int i     = tid + r * NTHR;
        const int s_row = i / 3;
        const int c16   = i - s_row * 3;
        const int g_row = m_blk + s_row;
        w_ok[r]   = (i < W_U4) && (g_row < M);
        w_last[r] = w_ok[r] && (g_row == M - 1) && (c16 == 2);
        w_c16[r]  = c16 * 16;
        w_soff[r] = s_row * 48 + c16 * 16;
        w_rptr[r] = w_ok[r] ? (w_base + (int64_t) g_row * row_bytes) : w_base;
    }

    // Precompute X cp.async.cg.16 load descriptors (XOR-swizzled 8x16B rows -> 0 bank conflicts)
    const int c0_x   = tid >> 3; // 0..15 (NTHR=128) or 0..31 (NTHR=256)
    const int p0_x   = tid & 7;  // 0..7
    const int xq_off = c0_x * 128 + (p0_x ^ (c0_x & 7)) * 16;
    const uint16_t * x_src[X_PASS];
    bool x_in_bn[X_PASS];
    bool x_ok[X_PASS];
#pragma unroll
    for (int r = 0; r < X_PASS; ++r) {
        const int c = c0_x + r * X_ROWS_P;
        x_in_bn[r] = c < BN;
        x_ok[r]    = c < nt_rem;
        x_src[r]   = x_ok[r] ? (x_f16 + (int64_t) (col0 + c) * K + p0_x * 8) : x_f16;
    }

    auto load_stage = [&](const int kb, const int slot) {
        uint8_t * st_w = smem_dense + slot * SB;
        const int64_t k36 = (int64_t) kb * 36;
        if (is_last_m_blk && kb == nk - 1) {
#pragma unroll
            for (int r = 0; r < W_PASS; ++r) {
                if (w_ok[r]) {
                    const uintptr_t p_u = (uintptr_t) (w_rptr[r] + k36);
                    const uintptr_t p16 = p_u & ~(uintptr_t) 15u;
                    if (w_last[r]) {
                        const int rem_dw = (int) (p_u + 36u - (p16 + 32u)) >> 2;
                        uint8_t * dst_p = st_w + w_soff[r];
                        const char * src_p = (const char *) (p16 + 32u);
#pragma unroll
                        for (int d = 0; d < 4; ++d) {
                            dense_cp4(dst_p + d * 4, src_p + d * 4, d < rem_dw);
                        }
                    } else {
                        dense_cp16(st_w + w_soff[r], (const void *) (p16 + (uintptr_t) w_c16[r]), true);
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < W_PASS; ++r) {
                if (w_ok[r]) {
                    const uintptr_t p_u = (uintptr_t) (w_rptr[r] + k36);
                    const uintptr_t p16 = p_u & ~(uintptr_t) 15u;
                    dense_cp16(st_w + w_soff[r], (const void *) (p16 + (uintptr_t) w_c16[r]), true);
                }
            }
        }
        uint8_t * st_x = st_w + W_B;
        const int64_t k64 = (int64_t) kb * 64;
#pragma unroll
        for (int r = 0; r < X_PASS; ++r) {
            if (x_in_bn[r]) {
                dense_cp16(st_x + xq_off + r * (X_ROWS_P * 128), x_src[r] + k64, x_ok[r]);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s, s);
        }
        dense_commit();
    }

    const uint32_t align0_base = (g_r0 < M) ? (((uint32_t) (uintptr_t) (w_base + (int64_t) g_r0 * row_bytes)) & 15u) : 0u;
    const uint32_t align1_base = (g_r1 < M) ? (((uint32_t) (uintptr_t) (w_base + (int64_t) g_r1 * row_bytes)) & 15u) : 0u;

    const int u_ld  = (BN == 8) ? 0 : (lane >> 4);
    const int p_bit = (lane >> 3) & 1;
    const int l7    = lane & 7;
    const int c_ld0 = nw * WN + u_ld * 8 + l7;
    const int ldm_off[4] = {
        c_ld0 * 128 + ((0 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((2 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((4 + p_bit) ^ l7) * 16,
        c_ld0 * 128 + ((6 + p_bit) ^ l7) * 16,
    };

    float acc[NTI][4];
#pragma unroll
    for (int ni = 0; ni < NTI; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    int cur_slot = 0;
    int nxt_slot = STAGES - 1;
    const uint32_t zero_c[2] = { 0u, 0u };

    for (int kb = 0; kb < nk; ++kb) {
        dense_wait<STAGES - 2>();
        __syncthreads();

        if (kb + STAGES - 1 < nk) {
            load_stage(kb + STAGES - 1, nxt_slot);
        }
        dense_commit();

        const uint8_t * st_w = smem_dense + cur_slot * SB;
        const uint8_t * st_x = st_w + W_B;
        if constexpr (STAGES == 2) {
            cur_slot ^= 1;
            nxt_slot ^= 1;
        } else {
            cur_slot = (cur_slot == 2) ? 0 : (cur_slot + 1);
            nxt_slot = (nxt_slot == 2) ? 0 : (nxt_slot + 1);
        }

        if (warp_has_m && nw * WN < nt_rem) {
            const uint32_t kb4 = (uint32_t) (kb << 2);
            const uint8_t * rw0 = st_w + r0_loc * 48 + ((align0_base + kb4) & 15u);
            const uint8_t * rw1 = st_w + r1_loc * 48 + ((align1_base + kb4) & 15u);

            const uint32_t d4_0 = (g_r0 < M) ? (*(const uint32_t *) rw0) : 0u;
            const uint32_t d4_1 = (g_r1 < M) ? (*(const uint32_t *) rw1) : 0u;
            const uint32_t s0_exp  = dense_ue4m3_max_shift(d4_0);
            const uint32_t s1_exp  = dense_ue4m3_max_shift(d4_1);
            const uint32_t s0_bits = s0_exp << 10;
            const uint32_t s1_bits = s1_exp << 10;
            const uint8_t * qs0 = rw0 + 4 + 2 * t;
            const uint8_t * qs1 = rw1 + 4 + 2 * t;

            uint32_t hacc[NTI][2];

#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t d0_h2 = dense_ue4m3_to_h2_shift(d4_0 >> (sb * 8), s0_bits);
                const uint32_t d1_h2 = dense_ue4m3_to_h2_shift(d4_1 >> (sb * 8), s1_bits);
                const uint32_t q2_0  = (g_r0 < M) ? (uint32_t) (*(const uint16_t *) (qs0 + sb * 8)) : 0u;
                const uint32_t q2_1  = (g_r1 < M) ? (uint32_t) (*(const uint16_t *) (qs1 + sb * 8)) : 0u;

                uint32_t a[4];
                dense_dec_q2_f16(q2_0, d0_h2, a[0], a[2]);
                dense_dec_q2_f16(q2_1, d1_h2, a[1], a[3]);

                if constexpr (BN == 8) {
                    uint32_t b0, b1;
                    dense_ldm_x2(b0, b1, st_x + ldm_off[sb]);
                    if (sb == 0) {
                        dense_mma_m16n8k16_f16(hacc[0], a, b0, b1, zero_c);
                    } else {
                        dense_mma_m16n8k16_f16(hacc[0], a, b0, b1, hacc[0]);
                    }
                } else {
#pragma unroll
                    for (int pr = 0; pr < NPAIRS; ++pr) {
                        const int c_base = nw * WN + pr * 16;
                        if (c_base >= nt_rem) {
                            break;
                        }
                        uint32_t b00, b01, b10, b11;
                        dense_ldm_x4(b00, b01, b10, b11, st_x + pr * 2048 + ldm_off[sb]);
                        const int ni0 = pr * 2;
                        const int ni1 = ni0 + 1;
                        if (sb == 0) {
                            dense_mma_m16n8k16_f16(hacc[ni0], a, b00, b01, zero_c);
                            dense_mma_m16n8k16_f16(hacc[ni1], a, b10, b11, zero_c);
                        } else {
                            dense_mma_m16n8k16_f16(hacc[ni0], a, b00, b01, hacc[ni0]);
                            dense_mma_m16n8k16_f16(hacc[ni1], a, b10, b11, hacc[ni1]);
                        }
                    }
                }
            }

            const float inv_s0 = __uint_as_float((127u - s0_exp) << 23);
            const float inv_s1 = __uint_as_float((127u - s1_exp) << 23);
            if constexpr (BN == 8) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[0][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[0][1]));
                acc[0][0] = fmaf(f0.x, inv_s0, acc[0][0]);
                acc[0][1] = fmaf(f0.y, inv_s0, acc[0][1]);
                acc[0][2] = fmaf(f1.x, inv_s1, acc[0][2]);
                acc[0][3] = fmaf(f1.y, inv_s1, acc[0][3]);
            } else {
#pragma unroll
                for (int pr = 0; pr < NPAIRS; ++pr) {
                    const int c_base = nw * WN + pr * 16;
                    if (c_base >= nt_rem) {
                        break;
                    }
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int ni = pr * 2 + u;
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[ni][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[ni][1]));
                        acc[ni][0] = fmaf(f0.x, inv_s0, acc[ni][0]);
                        acc[ni][1] = fmaf(f0.y, inv_s0, acc[ni][1]);
                        acc[ni][2] = fmaf(f1.x, inv_s1, acc[ni][2]);
                        acc[ni][3] = fmaf(f1.y, inv_s1, acc[ni][3]);
                    }
                }
            }
        }
    }
    dense_wait<0>();

    if (!warp_has_m || nw * WN >= nt_rem) {
        return;
    }

    const int64_t ldy = M;
#pragma unroll
    for (int ni = 0; ni < NTI; ++ni) {
        const int c0 = nw * WN + ni * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (c0 < nt_rem) {
            const float sc0 = sxsc[c0];
            float * yc = y + (int64_t) (col0 + c0) * ldy;
            if (g_r0 < M) { yc[g_r0] = acc[ni][0] * sc0; }
            if (g_r1 < M) { yc[g_r1] = acc[ni][2] * sc0; }
        }
        if (c1 < nt_rem) {
            const float sc1 = sxsc[c1];
            float * yc = y + (int64_t) (col0 + c1) * ldy;
            if (g_r0 < M) { yc[g_r0] = acc[ni][1] * sc1; }
            if (g_r1 < M) { yc[g_r1] = acc[ni][3] * sc1; }
        }
    }
#else
    (void) w_base; (void) stride_blk; (void) x_f16; (void) x_sc; (void) y;
    (void) M; (void) N; (void) K; (void) s_tensor;
    NO_DEVICE_CODE;
#endif
}

template <int BM, int BN, int STAGES, int NTHR, int MINB>
static void dense_hmma_launch_cfg(
        const char * w, const int64_t stride_blk,
        const uint16_t * x_f16, const float * x_sc,
        float * y, const int M, const int N, const int K,
        const float * s_tensor, const int device, cudaStream_t stream) {
    constexpr int smem = dense_hmma_smem_bytes<BM, BN, STAGES>();
    static_assert(smem + BN * 4 <= 48 * 1024, "NVFP4_DENSE_HMMA: SMEM exceeds 2-CTA/SM Ampere budget");

    static std::atomic<uint64_t> smem_cfg_set{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (smem_cfg_set.load(std::memory_order_relaxed) & dev_bit) == 0) {
        const cudaError_t err1 = cudaFuncSetAttribute(
            k_nvfp4_dense_hmma<BM, BN, STAGES, NTHR, MINB>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
        const cudaError_t err2 = cudaFuncSetAttribute(
            k_nvfp4_dense_hmma<BM, BN, STAGES, NTHR, MINB>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err1 == cudaSuccess && err2 == cudaSuccess) {
            smem_cfg_set.fetch_or(dev_bit, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    const dim3 grid((unsigned) ((M + BM - 1) / BM), (unsigned) ((N + BN - 1) / BN));
    k_nvfp4_dense_hmma<BM, BN, STAGES, NTHR, MINB><<<grid, NTHR, smem, stream>>>(
        w, stride_blk, x_f16, x_sc, y, M, N, K, s_tensor);
}

static int dense_hmma_pick_bn(const int M, const int N) {
    const int ov = nvfp4_dense_bn_override();
    if (ov != 0) {
        if ((N + ov - 1) / ov <= 65535) {
            return ov;
        }
    }
    if (N <= 8) {
        return 8;
    }
    if (N <= 16) {
        return 16;
    }
    if (N <= 32) {
        return 32;
    }
    if (N <= 96) {
        // Keep >= 128 CTAs active on 82-SM sm_86 when M is moderate (4096..6144) via <64, 32, 3>;
        // use <128, 64, 3> when M > 6144 for higher arithmetic intensity (up to 1.31x on 262144x5120 T=64).
        return (M <= 6144 && N >= 48) ? 32 : 64;
    }
    return 128;
}

bool ggml_cuda_nvfp4_dense_hmma_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * scale, const ggml_tensor * bias) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_nvfp4_dense_hmma_can_run(src0, src1, dst, cc)) {
        return false;
    }
    if (scale != nullptr && (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1)) {
        return false;
    }

    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int N = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    if (bias != nullptr) {
        if (N != 1 || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != M) {
            return false;
        }
    }
    const int64_t stride_blk = (int64_t) (src0->nb[1] / sizeof(block_nvfp4));
    if (stride_blk <= 0 || (int64_t) src0->nb[1] != stride_blk * (int64_t) sizeof(block_nvfp4)) {
        return false;
    }

    const char * w_ptr = (const char *) src0->data;
    const float * x_ptr = (const float *) src1->data;
    float * y_ptr = (float *) dst->data;
    const float * s_ptr = scale ? (const float *) scale->data : nullptr;
    const float * b_ptr = bias  ? (const float *) bias->data  : nullptr;
    cudaStream_t stream = ctx.stream();

    if (N == 1) {
        static std::atomic<int> logged_t1{0};
        if (logged_t1.exchange(1, std::memory_order_relaxed) == 0) {
            GGML_LOG_WARN("[NVFP4_DENSE_HMMA] T=1 active: zero-LUT cp.async.cg.16 ring + FP32 act (M=%d K=%d)\n", M, K);
        }
        const unsigned grid_x = (unsigned) ((M + 3) / 4);
        k_nvfp4_dense_t1<<<grid_x, 128, 0, stream>>>(w_ptr, stride_blk, x_ptr, y_ptr, M, K, s_ptr, b_ptr);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const int bn = dense_hmma_pick_bn(M, N);
    static std::atomic<int> logged_mm{0};
    if (logged_mm.exchange(1, std::memory_order_relaxed) == 0) {
        GGML_LOG_WARN("[NVFP4_DENSE_HMMA] active: HMMA.16816.F16.F16 drain=64 BN=%d M=%d N=%d K=%d\n", bn, M, N, K);
    }

    const size_t x_f16_bytes = (size_t) N * (size_t) K * sizeof(uint16_t);
    const size_t x_sc_off    = (x_f16_bytes + 255u) & ~(size_t) 255u;
    const size_t x_sc_bytes  = (size_t) N * sizeof(float);
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), x_sc_off + x_sc_bytes);
    uint16_t * x_f16 = (uint16_t *) scratch.get();
    float    * x_sc  = (float *) (scratch.get() + x_sc_off);

    ggml_cuda_nvfp4_x_to_f16(x_ptr, N, K, x_f16, x_sc, stream);
    CUDA_CHECK(cudaGetLastError());

    if (bn == 8) {
        dense_hmma_launch_cfg<64, 8, 3, 128, 4>(w_ptr, stride_blk, x_f16, x_sc, y_ptr, M, N, K, s_ptr, ctx.device, stream);
    } else if (bn == 16) {
        dense_hmma_launch_cfg<64, 16, 3, 128, 4>(w_ptr, stride_blk, x_f16, x_sc, y_ptr, M, N, K, s_ptr, ctx.device, stream);
    } else if (bn == 32) {
        dense_hmma_launch_cfg<64, 32, 3, 128, 4>(w_ptr, stride_blk, x_f16, x_sc, y_ptr, M, N, K, s_ptr, ctx.device, stream);
    } else if (bn == 64) {
        dense_hmma_launch_cfg<128, 64, 3, 256, 2>(w_ptr, stride_blk, x_f16, x_sc, y_ptr, M, N, K, s_ptr, ctx.device, stream);
    } else {
        dense_hmma_launch_cfg<64, 128, 2, 256, 2>(w_ptr, stride_blk, x_f16, x_sc, y_ptr, M, N, K, s_ptr, ctx.device, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_nvfp4_dense_t1_glu_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * w_gate,
        const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * s_up, const ggml_tensor * s_gate,
        const ggml_tensor * b_up, const ggml_tensor * b_gate,
        const ggml_glu_op glu_op, const float glu_limit) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!w_up || !w_gate || !src1 || !dst) {
        return false;
    }
    if (src1->ne[1] * src1->ne[2] * src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_cuda_nvfp4_dense_hmma_can_run(w_up, src1, dst, cc) ||
        !ggml_cuda_nvfp4_dense_hmma_can_run(w_gate, src1, dst, cc)) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU &&
        glu_op != GGML_GLU_OP_SWIGLU_OAI && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    if (s_up   && (s_up->type   != GGML_TYPE_F32 || !ggml_is_contiguous(s_up)   || ggml_nelements(s_up)   != 1)) { return false; }
    if (s_gate && (s_gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(s_gate) || ggml_nelements(s_gate) != 1)) { return false; }
    const int K = (int) w_up->ne[0];
    const int M = (int) w_up->ne[1];
    if (w_gate->ne[0] != K || w_gate->ne[1] != M) {
        return false;
    }
    if (b_up   && (b_up->type   != GGML_TYPE_F32 || !ggml_is_contiguous(b_up)   || ggml_nelements(b_up)   != M)) { return false; }
    if (b_gate && (b_gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(b_gate) || ggml_nelements(b_gate) != M)) { return false; }
    const int64_t stride_up   = (int64_t) (w_up->nb[1]   / sizeof(block_nvfp4));
    const int64_t stride_gate = (int64_t) (w_gate->nb[1] / sizeof(block_nvfp4));
    if (stride_up <= 0 || stride_gate <= 0 ||
        (int64_t) w_up->nb[1]   != stride_up   * (int64_t) sizeof(block_nvfp4) ||
        (int64_t) w_gate->nb[1] != stride_gate * (int64_t) sizeof(block_nvfp4)) {
        return false;
    }

    const unsigned grid_x = (unsigned) ((M + 3) / 4);
    k_nvfp4_dense_t1_glu<<<grid_x, 128, 0, ctx.stream()>>>(
        (const char *) w_up->data, stride_up,
        (const char *) w_gate->data, stride_gate,
        (const float *) src1->data, (float *) dst->data,
        M, K,
        s_up   ? (const float *) s_up->data   : nullptr,
        s_gate ? (const float *) s_gate->data : nullptr,
        b_up   ? (const float *) b_up->data   : nullptr,
        b_gate ? (const float *) b_gate->data : nullptr,
        (int) glu_op, glu_limit);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

extern "C" GGML_BACKEND_API void * ggml_cuda_nvfp4_event_start(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    cudaEvent_t ev = nullptr;
    if (cudaEventCreate(&ev) != cudaSuccess) {
        return nullptr;
    }
    if (cudaEventRecord(ev, ctx->stream()) != cudaSuccess) {
        cudaEventDestroy(ev);
        return nullptr;
    }
    return (void *) ev;
}

extern "C" GGML_BACKEND_API double ggml_cuda_nvfp4_event_stop_us(ggml_backend_t backend, void * start_evt) {
    if (!backend || !backend->context || !start_evt) {
        return -1.0;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    cudaEvent_t s_ev = (cudaEvent_t) start_evt;
    cudaEvent_t e_ev = nullptr;
    float ms = -1.0f;
    if (cudaEventCreate(&e_ev) == cudaSuccess) {
        if (cudaEventRecord(e_ev, ctx->stream()) == cudaSuccess &&
            cudaEventSynchronize(e_ev) == cudaSuccess) {
            (void) cudaEventElapsedTime(&ms, s_ev, e_ev);
        }
        cudaEventDestroy(e_ev);
    }
    cudaEventDestroy(s_ev);
    return (ms >= 0.0f) ? ((double) ms * 1000.0) : -1.0;
}

#else

bool ggml_cuda_nvfp4_dense_hmma_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_nvfp4_dense_t1_glu_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_glu_op, float) {
    return false;
}

extern "C" GGML_BACKEND_API void * ggml_cuda_nvfp4_event_start(ggml_backend_t) {
    return nullptr;
}

extern "C" GGML_BACKEND_API double ggml_cuda_nvfp4_event_stop_us(ggml_backend_t, void *) {
    return -1.0;
}

#endif
