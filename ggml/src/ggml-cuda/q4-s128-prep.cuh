#pragma once

// Shared device epilogue helpers for fusing the D=256 QSA output sigmoid gate,
// optional H256 inverse Hadamard transform, and AI65 S128 activation prep.
// Keep this header out of common.cuh and fattn-common.cuh to avoid recompiling
// template-instances/fattn-*.cu.

#include "common.cuh"
#include "fattn-sjkvarn-rot.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ai4.cuh"

static __device__ __forceinline__ float q4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ uint32_t q4_s128_pack4(
        float v0, float v1, float v2, float v3, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    return (uint32_t) (uint8_t) (int8_t) q0
        | ((uint32_t) (uint8_t) (int8_t) q1 <<  8)
        | ((uint32_t) (uint8_t) (int8_t) q2 << 16)
        | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
}

// 1-warp (32 lanes x 8 floats = 256 elems) AI65 S128_256 quantizer matching
// k_act_s128_rot256 bit-for-bit.
static __device__ __forceinline__ void q4_s128_rot256_quant_warp(
        const float                 x[8],
        int8_t      * __restrict__  Xq,
        float       * __restrict__  Xs,
        const int                   K,
        const int                   tok,
        const int                   blk,
        const int                   lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase   = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = x[q] * (((sw >> (sbase + q)) & 1u) ? -nrm : nrm);
    }
    ai4_dev_fwht256(v);
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) {
        Xs[(int64_t) tok * (K >> 7) + u] = amax * (1.0f / 127.0f);
    }
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = q4_s128_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t w1 = q4_s128_pack4(v[4], v[5], v[6], v[7], inv_s);
    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#else
    GGML_UNUSED_VARS(x, Xq, Xs, K, tok, blk, lane);
#endif
}

// Block-wide helper when `sh[0..255]` holds one 256-elem head vector (caller synced).
// Warp 0 executes the exact 1-warp S128 quantizer so bits match k_act_s128_rot256.
static __device__ __forceinline__ void q4_s128_rot256_quant_block(
        const float                * sh,
        const int                    tid,
        int8_t      * __restrict__   Xq,
        float       * __restrict__   Xs,
        const int                    K,
        const int64_t                row_idx,
        const int                    n_head) {
    if (tid < 32) {
        const float4 f0 = *reinterpret_cast<const float4 *>(sh + tid * 8);
        const float4 f1 = *reinterpret_cast<const float4 *>(sh + tid * 8 + 4);
        const float x[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
        const int tok = (int) (row_idx / n_head);
        const int blk = (int) (row_idx - (int64_t) tok * n_head);
        q4_s128_rot256_quant_warp(x, Xq, Xs, K, tok, blk, tid);
    }
}

// Block-wide plain H256/16 matching k_turbo_wht_f32_plain256 under -use_fast_math
// (ftz add/sub/mul, ascending butterfly stages h = 1..128).
static __device__ __forceinline__ float q4_plain_wht256_block_ftz(float x, const int tid, float * sh) {
    const int lane = tid % WARP_SIZE;
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const float p = __shfl_xor_sync(0xffffffffu, x, m, WARP_SIZE);
        x = (lane & m) ? (p - x) : (x + p);
    }
#pragma unroll
    for (int h = 32; h <= 128; h <<= 1) {
        sh[tid] = x;
        __syncthreads();
        const float p = sh[tid ^ h];
        x = (tid & h) ? (p - x) : (x + p);
        __syncthreads();
    }
    asm("" : "+f"(x));
    return x * 0.0625f;
}

// Unified 256-thread FA epilogue:
//   ROT_MODE == 0: no rotation
//   ROT_MODE == 1: plain H256 matching GGML_OP_TURBO_WHT(plain256)
//   ROT_MODE == 2: sj_kvarn_rot256_block (__fadd_rn/__fsub_rn/__fmul_rn)
// Every thread tid in [0, 256) of a valid row block must enter unconditionally.
template <int ROT_MODE, bool GATE_FUSE, bool EMIT_S128>
static __device__ __forceinline__ void q4_fa_epilogue_write(
        float                       val,
        const int                   tid,
        const int64_t               row_idx,
        const int                   n_head,
        float       * __restrict__  dst_fa_elem,
        float       * __restrict__  gate_dst,
        const float * __restrict__  q_full,
        int8_t      * __restrict__  Xq,
        float       * __restrict__  Xs,
        float       *               s_buf) {
    // Keep normalization (dst_val / rowsum) separate from butterfly/gate ops under -use_fast_math.
    asm("" : "+f"(val));

    if constexpr (ROT_MODE == 1) {
        val = q4_plain_wht256_block_ftz(val, tid, s_buf);
    } else if constexpr (ROT_MODE == 2) {
        val = sj_kvarn_rot256_block(val, tid, s_buf);
    }

    if constexpr (GATE_FUSE) {
        const float g = q_full[row_idx * 512 + 256 + tid];
        float sig = q4_sigmoid_f32(g);
        asm("" : "+f"(sig));
        val = val * sig;
        gate_dst[row_idx * 256 + tid] = val;
    } else {
        *dst_fa_elem = val;
    }

    if constexpr (EMIT_S128) {
        s_buf[tid] = val;
        __syncthreads();
        q4_s128_rot256_quant_block(s_buf, tid, Xq, Xs, n_head * 256, row_idx, n_head);
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
