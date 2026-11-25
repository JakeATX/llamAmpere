#pragma once
// Option 2: Load-Time Planar 16B-Aligned NVFP4 Repack + Zero-LUT Subnormal-Scale FP16x2 Unpack
// First-class for BOTH single-token decode (M = 1) AND speculative decoding (M = 2..32, MTP/DFlash/DSpine) + prefill.
//
// =====================================================================================================================
// 1. PLANAR 16B-ALIGNED WEIGHT LAYOUT (ZERO EXTRA VRAM BYTES)
// =====================================================================================================================
// Standard block_nvfp4 stores 36 bytes per 64 weights (4 UE4M3 scales + 32 code bytes), so rows are 36-byte strided
// and cannot issue 128-bit aligned loads.
//
// Planar layout keeps the EXACT same byte size per expert (E * R * (K/64) * 36 bytes, 0 extra VRAM bytes):
//   For each expert e in [0, E) (exp_bytes = R * (K/64) * 36, requires exp_bytes % 16 == 0 when E > 1):
//     codes : [R][K/2]  bytes at base + e * exp_bytes               (16B-aligned EVERY row, K % 64 == 0 => K/2 % 32 == 0)
//     scales: [R][K/16] bytes at base + e * exp_bytes + R * (K/2)   (4B-aligned EVERY row, K/16 % 4 == 0)
//
// Within each 16-byte half-block (uint4 v = {v0, v1, v2, v3}, covering 32 weights = 2 sub-blocks sb0, sb1 of 16):
//   Word v[t] (t = 0..3) packs 8 E2M1 weights = 4 half2 pairs:
//     Pair 0 (h0): (w[sb0, 2t],   w[sb0, 2t+1])  -- bits {15, 11:9} & {31, 27:25}  -> 1 op:  w & 0x8E008E00
//     Pair 1 (h1): (w[sb0, 2t+8], w[sb0, 2t+9])  -- bits {12,  8:6} & {28, 24:22}  -> 2 ops: (w << 3) & 0x8E008E00
//     Pair 2 (h2): (w[sb1, 2t],   w[sb1, 2t+1])  -- s at {14, 30}, m at {5:3, 21:19} -> 4 ops (SHF+SHF+LOP3+LOP3)
//     Pair 3 (h3): (w[sb1, 2t+8], w[sb1, 2t+9])  -- s at {13, 29}, m at {2:0, 18:16} -> 4 ops (SHF+SHF+LOP3+LOP3)
//
// Total unpack cost: 11 SM 8.6 SASS ALU ops per 8 weights (1.375 ops/weight), 0 PRMT, 0 LUT, 0 HADD2, 0 SMEM tables!
// AND the EXACT same layout feeds BOTH:
//   - M = 1..4  HFMA2 decode kernels (16B LDG.E.128, natural contiguous half2 activations)
//   - M = 4..32+ HMMA.16816.F32.F16 Tensor Core kernels (16B cp.async / LDGSTS.E.128, zero-bank-conflict XOR SMEM,
//               native block-16 sub-block scale applied in FP32 right after HMMA!)
//
// =====================================================================================================================
// 2. BIT-EXACT SUBNORMAL-SCALE FP16 MATH & DYNAMIC RANGE SAFETY
// =====================================================================================================================
// For every 4-bit E2M1 code q = (s << 3) | mag (s in {0,1}, mag in {0..7}):
//   fp16_bits(q) = (s << 15) | (mag << 9) == EXACT E2M1(q) * 2^-14 in IEEE-754 FP16 (all 16/16 codes, incl. -0.0, +-0.5)
// Fold 2^+14 into the UE4M3 scale (0 extra ops, Zero-LUT bitwise UE4M3 -> FP32 * 2^14):
//   For all 128 UE4M3 codes s in [0x00..0x7F]:
//     v   = __uint_as_float(0x43000000u + ((s & 0x7Fu) << 20))   // exact UE4M3(s)*2^14 for all normals 0x08..0x7E
//     sub = fmaf(v, 2.0f, -256.0f)                               // exact UE4M3(s)*2^14 = 32*s for subnormals 0x00..0x07
//     d   = (s == 0x7Fu) ? 0.0f : ((s < 8u) ? sub : v)
//
// Activation scaling:
//   Each input token vector x[0..K-1] is scaled by sx = 32768.0f / amax(x) when converting F32 -> FP16:
//     - Guarantees max |x_h| = 32768.0 (< 65504, zero FP16 overflow for ANY finite x)
//     - Guarantees in HFMA2: max 8-term |sum| <= 8 * (6 * 2^-14) * 32768 = 96.0 (680x headroom, zero overflow!)
//       and typical terms stay 100% in normal FP16 (zero underflow!)
//     - inv_sx = amax(x) / 32768.0f is folded ONCE at the epilogue with the per-expert/per-tensor scale (0 inner-loop ops).
//   In HMMA.16816.F32.F16, accumulation is FP32 so even unscaled FP16 SITU outputs (|act| <= ~140) have zero underflow
//   and zero overflow (smallest product 2^-15 * 2^-24 = 2^-39 >> 2^-126 FP32 min normal).

#include "common.cuh"
#include "nvfp4moe.cuh"

#include <cstdint>

#define NVFP4P_MAX_TOK 32

// =====================================================================================================================
// Bit-Packing & Zero-LUT Unpack Primitives (Host + Device)
// =====================================================================================================================

static __host__ __device__ __forceinline__ uint16_t nvfp4p_pack_half16(
        const uint32_t a, const uint32_t b, const uint32_t c, const uint32_t d) {
    const uint32_t sa = (a >> 3) & 1u, ma = a & 7u;
    const uint32_t sb = (b >> 3) & 1u, mb = b & 7u;
    const uint32_t sc = (c >> 3) & 1u, mc = c & 7u;
    const uint32_t sd = (d >> 3) & 1u, md = d & 7u;
    return (uint16_t) (
        (sa << 15) | (sc << 14) | (sd << 13) | (sb << 12) |
        (ma <<  9) | (mb <<  6) | (mc <<  3) | (md <<  0)
    );
}

static __host__ __device__ __forceinline__ void nvfp4p_unpack_half16(
        const uint16_t h, uint32_t & a, uint32_t & b, uint32_t & c, uint32_t & d) {
    a = (((uint32_t) (h >> 15) & 1u) << 3) | (((uint32_t) h >> 9) & 7u);
    b = (((uint32_t) (h >> 12) & 1u) << 3) | (((uint32_t) h >> 6) & 7u);
    c = (((uint32_t) (h >> 14) & 1u) << 3) | (((uint32_t) h >> 3) & 7u);
    d = (((uint32_t) (h >> 13) & 1u) << 3) | (((uint32_t) h >> 0) & 7u);
}

// Pack 32 nibbles from one block_nvfp4 half-block (16 bytes: bytes 0..7 = sb0, bytes 8..15 = sb1;
// byte b holds element b in low nibble and element b+8 in high nibble) into planar uint4.
static __host__ __device__ __forceinline__ uint4 nvfp4p_pack_hb_bytes(const uint8_t * qs16) {
    uint32_t out[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint8_t s0_e0 = qs16[0 + 2*t];     // sb0: elem 2t (lo),   2t+8 (hi)
        const uint8_t s0_e1 = qs16[0 + 2*t + 1]; // sb0: elem 2t+1 (lo), 2t+9 (hi)
        const uint8_t s1_e0 = qs16[8 + 2*t];     // sb1: elem 2t (lo),   2t+8 (hi)
        const uint8_t s1_e1 = qs16[8 + 2*t + 1]; // sb1: elem 2t+1 (lo), 2t+9 (hi)
        const uint16_t lo16 = nvfp4p_pack_half16(s0_e0 & 0xFu, s0_e0 >> 4, s1_e0 & 0xFu, s1_e0 >> 4);
        const uint16_t hi16 = nvfp4p_pack_half16(s0_e1 & 0xFu, s0_e1 >> 4, s1_e1 & 0xFu, s1_e1 >> 4);
        out[t] = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Exact inverse of nvfp4p_pack_hb_bytes (for lossless get_tensor round-trip)
static __host__ __device__ __forceinline__ void nvfp4p_unpack_hb_bytes(const uint4 v, uint8_t * qs16) {
    const uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
        nvfp4p_unpack_half16((uint16_t) (words[t] & 0xFFFFu), a0, b0, c0, d0);
        nvfp4p_unpack_half16((uint16_t) (words[t] >> 16),     a1, b1, c1, d1);
        qs16[0 + 2*t]     = (uint8_t) (a0 | (b0 << 4));
        qs16[0 + 2*t + 1] = (uint8_t) (a1 | (b1 << 4));
        qs16[8 + 2*t]     = (uint8_t) (c0 | (d0 << 4));
        qs16[8 + 2*t + 1] = (uint8_t) (c1 | (d1 << 4));
    }
}

#ifdef __CUDACC__

// Zero-LUT subnormal-scale FP16x2 unpack (E2M1 * 2^-14):
// Sub-block 0 pair (h0, h1) from word w: 3 SASS ALU ops total (1 LOP3 + 1 SHF + 1 LOP3), 0 PRMT, 0 LUT!
static __device__ __forceinline__ void nvfp4p_unpack_sb0(const uint32_t w, uint32_t & h0, uint32_t & h1) {
    h0 = w & 0x8E008E00u;
    h1 = (w << 3) & 0x8E008E00u;
}

// Sub-block 1 pair (h2, h3) from word w: 8 SASS ALU ops total (4 SHF + 4 LOP3), 0 PRMT, 0 LUT!
static __device__ __forceinline__ void nvfp4p_unpack_sb1(const uint32_t w, uint32_t & h2, uint32_t & h3) {
    const uint32_t m2 = (w << 6) & 0x0E000E00u;
    const uint32_t s2 = (w << 1);
    const uint32_t m3 = (w << 9) & 0x0E000E00u;
    const uint32_t s3 = (w << 2);
#if __CUDA_ARCH__ >= 500
    // Explicit LOP3 guarantees fusion of (s & 0x80008000) | m into 1 instruction (imm8 = (0xF0 & 0xCC) | 0xAA = 0xEA)
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h2) : "r"(s2), "r"(0x80008000u), "r"(m2));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h3) : "r"(s3), "r"(0x80008000u), "r"(m3));
#else
    h2 = (s2 & 0x80008000u) | m2;
    h3 = (s3 & 0x80008000u) | m3;
#endif
}

// Zero-LUT exact UE4M3 -> FP32 * 2^+14 (bit-exact for all 128 codes 0x00..0x7F; NaN 0x7F -> 0.0f).
// Note: matches 2.0f * ggml_cuda_ue4m3_to_fp32(s) * 16384.0f (since E2M1 is true 0.5..6.0, not 2x kvalues_mxfp4).
static __device__ __forceinline__ float nvfp4p_ue4m3_to_fp32_p14(uint32_t s) {
    s &= 0x7Fu;
    const float v   = __uint_as_float(0x43000000u + (s << 20));
    const float sub = fmaf(v, 2.0f, -256.0f);
    const float res = (s < 8u) ? sub : v;
    return (s == 0x7Fu) ? 0.0f : res;
}

// SM 8.0+ cp.async and HMMA.16816.F32.F16 PTX wrappers
static __device__ __forceinline__ void nvfp4p_cp_async16(void * smem, const void * gmem) {
#if __CUDA_ARCH__ >= 800
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem));
#else
    *(uint4 *) smem = *(const uint4 *) gmem;
#endif
}

static __device__ __forceinline__ void nvfp4p_cp_async4(void * smem, const void * gmem) {
#if __CUDA_ARCH__ >= 800
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(gmem));
#else
    *(uint32_t *) smem = *(const uint32_t *) gmem;
#endif
}

static __device__ __forceinline__ void nvfp4p_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
static __device__ __forceinline__ void nvfp4p_cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

static __device__ __forceinline__ void nvfp4p_hmma_m16n8k16_f32_zero(
        float & d0, float & d1, float & d2, float & d3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    const float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z));
#else
    d0 = d1 = d2 = d3 = 0.0f;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// =====================================================================================================================
// 3. LOAD-TIME REPACK & ROUND-TRIP UNPACK KERNELS (ZERO EXTRA VRAM BYTES)
// =====================================================================================================================

// Repack standard block_nvfp4 [K, R, E] -> planar [E][codes: R*(K/2) | scales: R*(K/16)]
static __global__ void __launch_bounds__(256) k_nvfp4_repack_planar(
        const char * __restrict__ src, char * __restrict__ dst,
        const int64_t K, const int64_t R, const int64_t E) {
    const int64_t nb_hb = K / 32;
    const int64_t total_hb = E * R * nb_hb;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_hb) {
        return;
    }
    const int64_t hb   = idx % nb_hb;
    const int64_t rem  = idx / nb_hb;
    const int64_t r    = rem % R;
    const int64_t e    = rem / R;

    const int64_t row_bytes_src = (K / 64) * 36;
    const int64_t exp_bytes     = R * row_bytes_src;
    const uint8_t * blk = (const uint8_t *) (src + e * exp_bytes + r * row_bytes_src + (hb >> 1) * 36);
    const int half_sel = (int) (hb & 1);
    const uint8_t * qs16 = blk + 4 + 16 * half_sel;
    const uint16_t sc16 = (uint16_t) blk[2 * half_sel] | ((uint16_t) blk[2 * half_sel + 1] << 8);

    const uint4 packed = nvfp4p_pack_hb_bytes(qs16);
    char * exp_dst = dst + e * exp_bytes;
    uint4    * dst_codes  = (uint4 *)    (exp_dst + r * (K / 2));
    uint16_t * dst_scales = (uint16_t *) (exp_dst + R * (K / 2) + r * (K / 16));
    dst_codes[hb]  = packed;
    dst_scales[hb] = sc16;
}

// Inverse repack: planar -> standard block_nvfp4 (for lossless ggml_backend_tensor_get)
static __global__ void __launch_bounds__(256) k_nvfp4_unpack_planar(
        const char * __restrict__ src, char * __restrict__ dst,
        const int64_t K, const int64_t R, const int64_t E) {
    const int64_t nb_hb = K / 32;
    const int64_t total_hb = E * R * nb_hb;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_hb) {
        return;
    }
    const int64_t hb   = idx % nb_hb;
    const int64_t rem  = idx / nb_hb;
    const int64_t r    = rem % R;
    const int64_t e    = rem / R;

    const int64_t row_bytes_dst = (K / 64) * 36;
    const int64_t exp_bytes     = R * row_bytes_dst;
    const char * exp_src = src + e * exp_bytes;
    const uint4    * src_codes  = (const uint4 *)    (exp_src + r * (K / 2));
    const uint16_t * src_scales = (const uint16_t *) (exp_src + R * (K / 2) + r * (K / 16));

    uint8_t * blk = (uint8_t *) (dst + e * exp_bytes + r * row_bytes_dst + (hb >> 1) * 36);
    const int half_sel = (int) (hb & 1);
    nvfp4p_unpack_hb_bytes(src_codes[hb], blk + 4 + 16 * half_sel);
    const uint16_t sc16 = src_scales[hb];
    blk[2 * half_sel]     = (uint8_t) (sc16 & 0xFFu);
    blk[2 * half_sel + 1] = (uint8_t) (sc16 >> 8);
}

// =====================================================================================================================
// 4. ACTIVATION CONVERSION: F32 [K, T] -> DYNAMICALLY SCALED FP16 [K, T] + inv_sx[T]
// =====================================================================================================================
// Guarantees max |x_h| = 32768.0 (zero overflow for any finite F32, zero underflow for HFMA2 & HMMA).
static __global__ void __launch_bounds__(256) k_nvfp4p_f32_to_f16_scaled(
        const float * __restrict__ x, const int64_t x_s1,
        __half2 * __restrict__ xh, float * __restrict__ inv_sx,
        const int K, const int T) {
    const int t = blockIdx.x;
    if (t >= T) {
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * xt = x + (int64_t) t * x_s1;
    __half2 * dst = xh + (int64_t) t * (K / 2);

    float amax = 0.0f;
    for (int i = tid; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(xt[i]));
    }
    amax = warp_reduce_max<32>(amax);
    __shared__ float s_max[8];
    if (lane == 0) {
        s_max[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_max[lane] : 0.0f;
        m = warp_reduce_max<8>(m);
        if (lane == 0) {
            s_max[0] = m;
            inv_sx[t] = m * (1.0f / 32768.0f);
        }
    }
    __syncthreads();
    const float m = s_max[0];
    const float sx = (m > 0.0f) ? (32768.0f / m) : 0.0f;
    for (int i = tid; i < K / 2; i += 256) {
        dst[i] = __floats2half2_rn(xt[2*i] * sx, xt[2*i + 1] * sx);
    }
}

// =====================================================================================================================
// 5. SHARED DEVICE HELPERS: HFMA2 HALF-BLOCK DOT (16B-ALIGNED PLANAR, ZERO-LUT)
// =====================================================================================================================

// Decoded planar half-block (32 weights = 16 half2 registers + 2 UE4M3*2^14 scales) for reuse across M = 1..4 tokens.
struct nvfp4p_hbd_f16 {
    __half2 w0[8]; // sub-block 0: pairs (0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)
    __half2 w1[8]; // sub-block 1: pairs (0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)
    float d0, d1;
};

static __device__ __forceinline__ nvfp4p_hbd_f16 nvfp4p_decode_hb_f16(const uint4 c, const uint32_t sc) {
    nvfp4p_hbd_f16 r;
    const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t h0, h1, h2, h3;
        nvfp4p_unpack_sb0(cw[t], h0, h1);
        nvfp4p_unpack_sb1(cw[t], h2, h3);
        r.w0[t]     = *reinterpret_cast<const __half2 *>(&h0);
        r.w0[t + 4] = *reinterpret_cast<const __half2 *>(&h1);
        r.w1[t]     = *reinterpret_cast<const __half2 *>(&h2);
        r.w1[t + 4] = *reinterpret_cast<const __half2 *>(&h3);
    }
    r.d0 = nvfp4p_ue4m3_to_fp32_p14(sc);
    r.d1 = nvfp4p_ue4m3_to_fp32_p14(sc >> 8);
    return r;
}

// Dot decoded half-block against 16 contiguous activation half2s (xp[0..7] = sb0, xp[8..15] = sb1)
static __device__ __forceinline__ float nvfp4p_hbd_dot_f16(const nvfp4p_hbd_f16 & w, const __half2 * __restrict__ xp) {
    const uint4 * xq = (const uint4 *) xp;
    __half2 a0 = __float2half2_rn(0.0f);
    {
        const uint4 x0 = xq[0];
        const uint4 x1 = xq[1];
        a0 = __hfma2(w.w0[0], *reinterpret_cast<const __half2 *>(&x0.x), a0);
        a0 = __hfma2(w.w0[1], *reinterpret_cast<const __half2 *>(&x0.y), a0);
        a0 = __hfma2(w.w0[2], *reinterpret_cast<const __half2 *>(&x0.z), a0);
        a0 = __hfma2(w.w0[3], *reinterpret_cast<const __half2 *>(&x0.w), a0);
        a0 = __hfma2(w.w0[4], *reinterpret_cast<const __half2 *>(&x1.x), a0);
        a0 = __hfma2(w.w0[5], *reinterpret_cast<const __half2 *>(&x1.y), a0);
        a0 = __hfma2(w.w0[6], *reinterpret_cast<const __half2 *>(&x1.z), a0);
        a0 = __hfma2(w.w0[7], *reinterpret_cast<const __half2 *>(&x1.w), a0);
    }
    __half2 a1 = __float2half2_rn(0.0f);
    {
        const uint4 x2 = xq[2];
        const uint4 x3 = xq[3];
        a1 = __hfma2(w.w1[0], *reinterpret_cast<const __half2 *>(&x2.x), a1);
        a1 = __hfma2(w.w1[1], *reinterpret_cast<const __half2 *>(&x2.y), a1);
        a1 = __hfma2(w.w1[2], *reinterpret_cast<const __half2 *>(&x2.z), a1);
        a1 = __hfma2(w.w1[3], *reinterpret_cast<const __half2 *>(&x2.w), a1);
        a1 = __hfma2(w.w1[4], *reinterpret_cast<const __half2 *>(&x3.x), a1);
        a1 = __hfma2(w.w1[5], *reinterpret_cast<const __half2 *>(&x3.y), a1);
        a1 = __hfma2(w.w1[6], *reinterpret_cast<const __half2 *>(&x3.z), a1);
        a1 = __hfma2(w.w1[7], *reinterpret_cast<const __half2 *>(&x3.w), a1);
    }
    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    return fmaf(w.d1, f1.x + f1.y, w.d0 * (f0.x + f0.y));
}

// Single-token streaming HFMA2 dot (minimal register pressure: unpacks 1 uint32_t at a time, 0 extra weight regs!)
static __device__ __forceinline__ float nvfp4p_hb_dot_f16_m1(
        const uint4 c, const uint32_t sc, const __half2 * __restrict__ xp) {
    const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
    const uint4 * xq = (const uint4 *) xp;
    const uint4 x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
    const uint32_t x0a[4] = { x0.x, x0.y, x0.z, x0.w };
    const uint32_t x0b[4] = { x1.x, x1.y, x1.z, x1.w };
    const uint32_t x1a[4] = { x2.x, x2.y, x2.z, x2.w };
    const uint32_t x1b[4] = { x3.x, x3.y, x3.z, x3.w };
    __half2 a0 = __float2half2_rn(0.0f);
    __half2 a1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t h0, h1, h2, h3;
        nvfp4p_unpack_sb0(cw[t], h0, h1);
        a0 = __hfma2(*reinterpret_cast<const __half2 *>(&h0), *reinterpret_cast<const __half2 *>(&x0a[t]), a0);
        a0 = __hfma2(*reinterpret_cast<const __half2 *>(&h1), *reinterpret_cast<const __half2 *>(&x0b[t]), a0);
        nvfp4p_unpack_sb1(cw[t], h2, h3);
        a1 = __hfma2(*reinterpret_cast<const __half2 *>(&h2), *reinterpret_cast<const __half2 *>(&x1a[t]), a1);
        a1 = __hfma2(*reinterpret_cast<const __half2 *>(&h3), *reinterpret_cast<const __half2 *>(&x1b[t]), a1);
    }
    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    const float d0 = nvfp4p_ue4m3_to_fp32_p14(sc);
    const float d1 = nvfp4p_ue4m3_to_fp32_p14(sc >> 8);
    return fmaf(d1, f1.x + f1.y, d0 * (f0.x + f0.y));
}

// Local SITU helper (matches nvfp4moe-kern.cuh & k_ink_situ)
static __device__ __forceinline__ float nvfp4p_situ(const float gv, const float uv, const ink_situ_params & p) {
    const float a1 = p.ga_s * gv + p.ga_b;
    const float a2 = tanhf(a1);
    const float a3 = p.gb_s * a2 + p.gb_b;
    const float sg = 1.0f / (1.0f + expf(-gv));
    const float a4 = p.sig_first ? sg * a3 : a3 * sg;
    const float u1 = p.ua_s * uv + p.ua_b;
    const float u2 = tanhf(u1);
    const float u3 = p.ub_s * u2 + p.ub_b;
    return p.act_first ? a4 * u3 : u3 * a4;
}

// Expert gather for MoE (supports up to NVFP4P_MAX_TOK = 32 tokens, race-free with tid==0 + __syncthreads)
static __device__ __forceinline__ int nvfp4p_gather(
        const int32_t * __restrict__ ids, const int64_t ids_s1, const int T, const int n_used,
        int * s_ids, int * tok_t, int * tok_k, int & e_out, const int max_n) {
    const int n_slots = T * n_used;
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
        const int t = s / n_used;
        s_ids[s] = ids[(int64_t) t * ids_s1 + (s - t * n_used)];
    }
    __syncthreads();
    const int s0 = blockIdx.y;
    const int e  = s_ids[s0];
    e_out = e;
    for (int s = 0; s < s0; ++s) {
        if (s_ids[s] == e) {
            return 0;
        }
    }
    int n = 0;
    for (int s = s0; s < n_slots; ++s) {
        if (s_ids[s] == e) {
            if (n < max_n) {
                if (threadIdx.x == 0) {
                    tok_t[n] = s / n_used;
                    tok_k[n] = s % n_used;
                }
                n++;
            }
        }
    }
    __syncthreads();
    return n;
}

// =====================================================================================================================
// 6. DENSE PLANAR KERNELS: M = 1..4 (HFMA2) & M = 4..32+ (HMMA.16816.F32.F16)
// =====================================================================================================================

// Dense M = 1..4 HFMA2 decode: 8 warps = 8 rows per CTA, 32 lanes split K in 16B half-blocks (100% coalesced LDG.E.128).
// Weight half-block loaded and unpacked ONCE, multiplied against ALL M tokens in registers!
template <int MAXM>
static __global__ void __launch_bounds__(256) k_nvfp4p_dense_hfma2(
        const char * __restrict__ wp,
        const __half2 * __restrict__ xh,
        const float * __restrict__ inv_sx,
        const float * __restrict__ w_scale,
        float * __restrict__ y,
        const int64_t ldy, const int R, const int K, const int M) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x * 8 + warp;
    if (r >= R) {
        return;
    }
    const int nb_hb = K / 32;
    const uint4    * c_row = (const uint4 *)    (wp + (int64_t) r * (K / 2));
    const uint16_t * s_row = (const uint16_t *) (wp + (int64_t) R * (K / 2) + (int64_t) r * (K / 16));
    const int k_h2 = K / 2;

    float acc[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        acc[m] = 0.0f;
    }

    for (int hb = lane; hb < nb_hb; hb += 32) {
        const uint4    c  = __ldg(c_row + hb);
        const uint32_t sc = __ldg(s_row + hb);
        if constexpr (MAXM == 1) {
            acc[0] += nvfp4p_hb_dot_f16_m1(c, sc, xh + hb * 16);
        } else {
            const nvfp4p_hbd_f16 wd = nvfp4p_decode_hb_f16(c, sc);
#pragma unroll
            for (int m = 0; m < MAXM; ++m) {
                if (m < M) {
                    acc[m] += nvfp4p_hbd_dot_f16(wd, xh + (int64_t) m * k_h2 + hb * 16);
                }
            }
        }
    }

    const float ws = w_scale ? __ldg(w_scale) : 1.0f;
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffff, v, o, 32);
            }
            if (lane == 0) {
                y[(int64_t) m * ldy + r] = v * (ws * inv_sx[m]);
            }
        }
    }
}

// Dense M = 4..32+ SpecDecode & Prefill HMMA.16816.F32.F16:
//   - 16 rows x BN tokens per CTA (BN in {8, 16, 32}), WARPS = 4 (128 threads) split K in 64-K chunks.
//   - 2-stage per-warp cp.async.ca.shared.global 16 (LDGSTS.E.128) into XOR-swizzled zero-bank-conflict SMEM.
//   - Zero-LUT subnormal-scale A-fragment unpack: 6 ops for sb0, 16 ops for sb1 (avg 11 ops / 16x16 tile).
//   - Unlocked HMMA.16816.F32.F16 natively matches NVFP4 block-16 scale; 1 FFMA per output applies UE4M3*2^14!
template <int BN, int WARPS = 4>
static __global__ void __launch_bounds__(WARPS * 32) k_nvfp4p_dense_hmma(
        const char * __restrict__ wp,
        const __half2 * __restrict__ xh,
        const float * __restrict__ inv_sx,
        const float * __restrict__ w_scale,
        float * __restrict__ y,
        const int64_t ldy, const int R, const int K, const int N) {
    static_assert(BN == 8 || BN == 16 || BN == 32, "BN must be 8, 16, or 32");
    static_assert(WARPS == 4, "WARPS must be 4");
    constexpr int NTI = BN / 8;

    // Per-warp 2-stage SMEM ring: 16 rows x 32B codes (512B) + 16 rows x 4B scales (64B) = 576B/stage
    // Total static SMEM: 4 * 2 * 576 = 4608B + reduction (3 * NTI * 4 * 32 * 4 <= 6144B) <= 10.75 KB!
    __shared__ __align__(16) uint4    smem_c[WARPS][2][16][2]; // [warp][stage][row 0..15][swizzled hb 0..1]
    __shared__ __align__(16) uint32_t smem_s[WARPS][2][16];    // [warp][stage][row 0..15] (4 UE4M3 bytes)
    __shared__ float red[WARPS - 1][NTI][4][32];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int slab = blockIdx.x;
    const int row0 = slab * 16;
    if (row0 >= R) {
        return;
    }
    const int n0 = blockIdx.y * BN;
    if (n0 >= N) {
        return;
    }
    const int nk   = K / 64;
    const int k_h2 = K / 2;
    const int nmy  = (nk - warp + WARPS - 1) / WARPS;

    const char * codes_base  = wp + (int64_t) row0 * (K / 2);
    const char * scales_base = wp + (int64_t) R * (K / 2) + (int64_t) row0 * (K / 16);

    const int lr  = lane >> 1;            // 0..15 (row loaded by cp.async16)
    const int lhb = lane & 1;             // 0..1  (half-block loaded by cp.async16)
    const int lsw = lhb ^ ((lr >> 2) & 1);// zero-bank-conflict XOR swizzle

    auto load_stage = [&](const int i, const int slot) {
        const int kc = warp + i * WARPS;
        nvfp4p_cp_async16(&smem_c[warp][slot][lr][lsw],
                          codes_base + (int64_t) lr * (K / 2) + (int64_t) (kc * 2 + lhb) * 16);
        if (lane < 16) {
            nvfp4p_cp_async4(&smem_s[warp][slot][lane],
                             scales_base + (int64_t) lane * (K / 16) + (int64_t) kc * 4);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (nmy > 0) {
        load_stage(0, 0);
    }
    nvfp4p_cp_async_commit();

    const int gsw_mask = (g >> 2) & 1;

    for (int i = 0; i < nmy; ++i) {
        const int slot = i & 1;
        nvfp4p_cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            load_stage(i + 1, 1 - slot);
        }
        nvfp4p_cp_async_commit();

        const int kc = warp + i * WARPS;
        const uint32_t sc_g = smem_s[warp][slot][g];
        const uint32_t sc_h = smem_s[warp][slot][g + 8];
        const uint32_t * cg_base = (const uint32_t *) &smem_c[warp][slot][g    ][0];
        const uint32_t * ch_base = (const uint32_t *) &smem_c[warp][slot][g + 8][0];

#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int sw = hb ^ gsw_mask;
            const uint32_t vg = cg_base[sw * 4 + t];
            const uint32_t vh = ch_base[sw * 4 + t];

            // Sub-block 2*hb (6 ALU ops for full 16x16 A-fragment!)
            {
                uint32_t a0, a2, a1, a3;
                nvfp4p_unpack_sb0(vg, a0, a2);
                nvfp4p_unpack_sb0(vh, a1, a3);
                const float dg = nvfp4p_ue4m3_to_fp32_p14(sc_g >> (16 * hb));
                const float dh = nvfp4p_ue4m3_to_fp32_p14(sc_h >> (16 * hb));
                const int k_h2_off = kc * 32 + hb * 16;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (n0 + nt * 8 >= N) {
                        break;
                    }
                    const int c = n0 + nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (c < N) {
                        const uint32_t * xp = (const uint32_t *) (xh + (int64_t) c * k_h2 + k_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(p0, dg, acc[nt][0]);
                    acc[nt][1] = fmaf(p1, dg, acc[nt][1]);
                    acc[nt][2] = fmaf(p2, dh, acc[nt][2]);
                    acc[nt][3] = fmaf(p3, dh, acc[nt][3]);
                }
            }

            // Sub-block 2*hb + 1 (reuses vg, vh in registers — 0 extra LDS!)
            {
                uint32_t a0, a2, a1, a3;
                nvfp4p_unpack_sb1(vg, a0, a2);
                nvfp4p_unpack_sb1(vh, a1, a3);
                const float dg = nvfp4p_ue4m3_to_fp32_p14(sc_g >> (16 * hb + 8));
                const float dh = nvfp4p_ue4m3_to_fp32_p14(sc_h >> (16 * hb + 8));
                const int k_h2_off = kc * 32 + hb * 16 + 8;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (n0 + nt * 8 >= N) {
                        break;
                    }
                    const int c = n0 + nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (c < N) {
                        const uint32_t * xp = (const uint32_t *) (xh + (int64_t) c * k_h2 + k_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(p0, dg, acc[nt][0]);
                    acc[nt][1] = fmaf(p1, dg, acc[nt][1]);
                    acc[nt][2] = fmaf(p2, dh, acc[nt][2]);
                    acc[nt][3] = fmaf(p3, dh, acc[nt][3]);
                }
            }
        }
    }
    nvfp4p_cp_async_wait<0>();

    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            red[warp - 1][nt][0][lane] = acc[nt][0];
            red[warp - 1][nt][1][lane] = acc[nt][1];
            red[warp - 1][nt][2][lane] = acc[nt][2];
            red[warp - 1][nt][3][lane] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float ws = w_scale ? __ldg(w_scale) : 1.0f;
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            if (n0 + nt * 8 >= N) {
                break;
            }
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
                acc[nt][0] += red[w][nt][0][lane];
                acc[nt][1] += red[w][nt][1][lane];
                acc[nt][2] += red[w][nt][2][lane];
                acc[nt][3] += red[w][nt][3][lane];
            }
            const int r0 = row0 + g;
            const int c0 = n0 + nt * 8 + 2 * t;
            if (c0 < N) {
                const float s0 = ws * inv_sx[c0];
                y[(int64_t) c0 * ldy + r0]     = acc[nt][0] * s0;
                y[(int64_t) c0 * ldy + r0 + 8] = acc[nt][2] * s0;
            }
            if (c0 + 1 < N) {
                const float s1 = ws * inv_sx[c0 + 1];
                y[(int64_t) (c0 + 1) * ldy + r0]     = acc[nt][1] * s1;
                y[(int64_t) (c0 + 1) * ldy + r0 + 8] = acc[nt][3] * s1;
            }
        }
    }
}

// =====================================================================================================================
// 7. MoE FUSED PLANAR KERNELS: M = 1..4 (HFMA2) & M = 4..32 (HMMA.16816.F32.F16)
// =====================================================================================================================

// MoE gate_up + scale + SITU -> FP16 acth (natural order [T][n_used][F/2] half2) for M = 1..4 (HFMA2).
// Reads dynamically-scaled xh [T][K/2] half2 and inv_sx [T] float.
// Grid: (F / (8*NF), T * n_used), 256 threads (8 warps, warp w handles features f0 + w + 8*i).
template <int MAXM, int NF>
static __global__ void __launch_bounds__(256) k_nvfp4p_moe_gu_hfma2(
        const nvfp4moe_params P,
        const __half2 * __restrict__ xh,
        const float * __restrict__ inv_sx) {
    __shared__ int   s_ids[NVFP4P_MAX_TOK * 8];
    __shared__ int   tok_t[MAXM], tok_k[MAXM];
    __shared__ __align__(16) __half2 xp[MAXM][2304 / 2];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb_hb = P.K / 32;  // 72 for K = 2304
    const int k_h2  = P.K / 2;   // 1152

    int e, n_tok;
    if constexpr (MAXM == 1) {
        const int t = blockIdx.y / P.n_used;
        const int k = blockIdx.y % P.n_used;
        e = P.ids[(int64_t) t * P.ids_s1 + k];
        n_tok = 1;
        if (tid == 0) {
            tok_t[0] = t;
            tok_k[0] = k;
        }
        __syncthreads();
    } else {
        n_tok = nvfp4p_gather(P.ids, P.ids_s1, P.T, P.n_used, s_ids, tok_t, tok_k, e, MAXM);
        if (n_tok == 0) {
            return;
        }
    }

    // Load scaled FP16 activation rows of the routed tokens into SMEM (uint4 coalesced)
    for (int m = 0; m < n_tok; ++m) {
        const uint4 * src = (const uint4 *) (xh + (int64_t) tok_t[m] * k_h2);
        uint4       * dst = (uint4 *) xp[m];
        for (int i = tid; i < k_h2 / 4; i += 256) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    const char * exp_base   = P.w_gu + (int64_t) e * P.gu_nb2;
    const char * codes_base = exp_base;
    const char * sc_base    = exp_base + (int64_t) (2 * P.F) * (P.K / 2);
    const int64_t row_c_bytes = P.K / 2;
    const int64_t row_s_bytes = P.K / 16;
    const float exp_scale = P.s_gu ? P.s_gu[e] : 1.0f;

    float token_scale[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        token_scale[m] = (m < n_tok) ? (exp_scale * inv_sx[tok_t[m]]) : 0.0f;
    }

    // Stream features one-by-one (or 2-deep prefetch at MAXM=1) to keep registers low & occupancy high
    for (int i = 0; i < NF; ++i) {
        const int f = blockIdx.x * 8 * NF + warp + 8 * i;
        const uint4    * cg_p = (const uint4 *)    (codes_base + (int64_t) f * row_c_bytes);
        const uint4    * cu_p = (const uint4 *)    (codes_base + (int64_t) (P.F + f) * row_c_bytes);
        const uint16_t * sg_p = (const uint16_t *) (sc_base    + (int64_t) f * row_s_bytes);
        const uint16_t * su_p = (const uint16_t *) (sc_base    + (int64_t) (P.F + f) * row_s_bytes);

        float ag[MAXM], au[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            ag[m] = 0.0f; au[m] = 0.0f;
        }

        for (int hb = lane; hb < nb_hb; hb += 32) {
            const uint4    cg = __ldg(cg_p + hb);
            const uint32_t sg = __ldg(sg_p + hb);
            const uint4    cu = __ldg(cu_p + hb);
            const uint32_t su = __ldg(su_p + hb);
            if constexpr (MAXM == 1) {
                const __half2 * xb = xp[0] + hb * 16;
                ag[0] += nvfp4p_hb_dot_f16_m1(cg, sg, xb);
                au[0] += nvfp4p_hb_dot_f16_m1(cu, su, xb);
            } else {
                const nvfp4p_hbd_f16 wg = nvfp4p_decode_hb_f16(cg, sg);
                const nvfp4p_hbd_f16 wu = nvfp4p_decode_hb_f16(cu, su);
#pragma unroll
                for (int m = 0; m < MAXM; ++m) {
                    if (m < n_tok) {
                        const __half2 * xb = xp[m] + hb * 16;
                        ag[m] += nvfp4p_hbd_dot_f16(wg, xb);
                        au[m] += nvfp4p_hbd_dot_f16(wu, xb);
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m < n_tok) {
                float gv = ag[m], uv = au[m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    gv += __shfl_xor_sync(0xffffffff, gv, o, 32);
                    uv += __shfl_xor_sync(0xffffffff, uv, o, 32);
                }
                if (lane == 0) {
                    const float sv = nvfp4p_situ(gv * token_scale[m], uv * token_scale[m], P.situ);
                    // Store FP32 SITU output into actf (or converted half for down)
                    P.actf[((int64_t) tok_t[m] * P.n_used + tok_k[m]) * P.F + f] = sv;
                }
            }
        }
    }
}

// MoE T = 1 down + expert scale + routing weighted sum (HFMA2, planar 16B-aligned LDG.E.128, zero LUT, dynamic per-slot scale).
// Grid: K / 8, 256 threads (8 warps = 8 output rows; lane = 4*k + j, slot k in 0..7, lane j in 0..3 owns half-blocks j + 4*m).
static __global__ void __launch_bounds__(256) k_nvfp4p_moe_dn1_hfma2(const nvfp4moe_params P) {
    constexpr int AP_S = 1152 / 2 + 4; // padded stride in half2 (avoids bank conflicts across 8 slots)
    __shared__ __align__(16) __half2 ap[8 * AP_S];
    __shared__ float inv_sa[8];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k = lane >> 2, j = lane & 3;
    const int r = blockIdx.x * 8 + warp;
    const int e = P.ids[k];

    // Cooperative conversion of 8 SITU activation rows (F = 1152 floats each) -> dynamically scaled FP16 in SMEM
    // Warp w converts slot w (8 warps == 8 slots!).
    {
        const float * src = P.actf + (int64_t) warp * P.F;
        __half2 * dst = ap + warp * AP_S;
        float amax = 0.0f;
        for (int i = lane; i < P.F; i += 32) {
            amax = fmaxf(amax, fabsf(src[i]));
        }
        amax = warp_reduce_max<32>(amax);
        if (lane == 0) {
            inv_sa[warp] = amax * (1.0f / 32768.0f);
        }
        const float sx = (amax > 0.0f) ? (32768.0f / amax) : 0.0f;
        for (int i = lane; i < P.F / 2; i += 32) {
            dst[i] = __floats2half2_rn(src[2*i] * sx, src[2*i + 1] * sx);
        }
    }
    __syncthreads();

    const char * exp_base   = P.w_dn + (int64_t) e * P.dn_nb2;
    const uint4    * c_row  = (const uint4 *)    (exp_base + (int64_t) r * (P.F / 2));
    const uint16_t * s_row  = (const uint16_t *) (exp_base + (int64_t) P.K * (P.F / 2) + (int64_t) r * (P.F / 16));
    const __half2  * a_slot = ap + k * AP_S;

    // Stream 9 half-blocks (F/32 = 36 = 4 * 9) with 1-deep prefetch (keeps regs <= 48, 0 spills!)
    float v = 0.0f;
    uint4    c_cur = __ldg(c_row + j);
    uint32_t s_cur = __ldg(s_row + j);
#pragma unroll
    for (int m = 0; m < 9; ++m) {
        uint4    c_nxt;
        uint32_t s_nxt;
        if (m + 1 < 9) {
            const int hb_n = j + 4 * (m + 1);
            c_nxt = __ldg(c_row + hb_n);
            s_nxt = __ldg(s_row + hb_n);
        }
        v += nvfp4p_hb_dot_f16_m1(c_cur, s_cur, a_slot + 16 * (j + 4 * m));
        c_cur = c_nxt;
        s_cur = s_nxt;
    }

    v += __shfl_xor_sync(0xffffffff, v, 2, 32);
    v += __shfl_xor_sync(0xffffffff, v, 1, 32);
    const float scale = (P.s_dn ? P.s_dn[e] : 1.0f) * inv_sa[k];
    v *= scale;

    if (!P.write_sum) {
        if (j == 0) {
            P.e_out[(int64_t) k * P.K + r] = v;
        }
        return;
    }
    const float w = P.rw[k * P.rw_s1];
    float x = (j == 0) ? (v * w) : 0.0f;
    x += __shfl_xor_sync(0xffffffff, x, 16, 32);
    x += __shfl_xor_sync(0xffffffff, x,  8, 32);
    x += __shfl_xor_sync(0xffffffff, x,  4, 32);
    if (lane == 0) {
        P.out[r] = x;
    }
}

// MoE SpecDecode gate_up + scale + SITU -> FP16 acth using unlocked HMMA.16816.F32.F16 (T = 2..32, BN in {8, 16, 32})!
// Grid: (F / 16, T * n_used), WARPS = 4 (128 threads): computes 16 features (gate AND up) x n_tok tokens routed to expert e!
// Loads & unpacks BOTH gate and up 16x64 tiles ONCE via cp.async16 (LDGSTS.E.128), reuses across all n_tok tokens,
// applies SITU in registers at epilogue, writes contiguous FP16 acth[t][k][f] directly for dn_hmma!
template <int BN, int WARPS = 4>
static __global__ void __launch_bounds__(WARPS * 32) k_nvfp4p_moe_gu_hmma(
        const nvfp4moe_params P,
        const __half2 * __restrict__ xh,
        const float * __restrict__ inv_sx) {
    static_assert(BN == 8 || BN == 16 || BN == 32, "BN must be 8, 16, or 32");
    static_assert(WARPS == 4, "WARPS must be 4");
    constexpr int NTI = BN / 8;

    __shared__ int s_ids[NVFP4P_MAX_TOK * 8];
    __shared__ int tok_t[BN], tok_k[BN];
    // Per-warp 2-stage SMEM ring for 16 rows x 64K: gate (512B + 64B) + up (512B + 64B) = 1152B/stage
    // 4 warps * 2 stages * 1152B = 9216B; reduction buffer: 3 * 2 * NTI * 4 * 32 * 4 <= 12288B -> total <= 22.5 KB!
    __shared__ __align__(16) uint4    smem_cg[WARPS][2][16][2];
    __shared__ __align__(16) uint4    smem_cu[WARPS][2][16][2];
    __shared__ __align__(16) uint32_t smem_sg[WARPS][2][16];
    __shared__ __align__(16) uint32_t smem_su[WARPS][2][16];
    __shared__ float red_g[WARPS - 1][NTI][4][32];
    __shared__ float red_u[WARPS - 1][NTI][4][32];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    int e;
    const int n_tok = nvfp4p_gather(P.ids, P.ids_s1, P.T, P.n_used, s_ids, tok_t, tok_k, e, BN);
    if (n_tok == 0) {
        return;
    }

    const int f0   = blockIdx.x * 16;
    const int nk   = P.K / 64;
    const int k_h2 = P.K / 2;
    const int nmy  = (nk - warp + WARPS - 1) / WARPS;

    const char * exp_base   = P.w_gu + (int64_t) e * P.gu_nb2;
    const int64_t row_c     = P.K / 2;
    const int64_t row_s     = P.K / 16;
    const char * cg_base    = exp_base + (int64_t) f0 * row_c;
    const char * cu_base    = exp_base + (int64_t) (P.F + f0) * row_c;
    const char * sg_base    = exp_base + (int64_t) (2 * P.F) * row_c + (int64_t) f0 * row_s;
    const char * su_base    = exp_base + (int64_t) (2 * P.F) * row_c + (int64_t) (P.F + f0) * row_s;

    const int lr  = lane >> 1;
    const int lhb = lane & 1;
    const int lsw = lhb ^ ((lr >> 2) & 1);

    auto load_stage = [&](const int i, const int slot) {
        const int kc = warp + i * WARPS;
        const int64_t c_off = (int64_t) lr * row_c + (int64_t) (kc * 2 + lhb) * 16;
        nvfp4p_cp_async16(&smem_cg[warp][slot][lr][lsw], cg_base + c_off);
        nvfp4p_cp_async16(&smem_cu[warp][slot][lr][lsw], cu_base + c_off);
        if (lane < 16) {
            const int64_t s_off = (int64_t) lane * row_s + (int64_t) kc * 4;
            nvfp4p_cp_async4(&smem_sg[warp][slot][lane], sg_base + s_off);
            nvfp4p_cp_async4(&smem_su[warp][slot][lane], su_base + s_off);
        }
    };

    float acc_g[NTI][4], acc_u[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        acc_g[nt][0] = 0.0f; acc_g[nt][1] = 0.0f; acc_g[nt][2] = 0.0f; acc_g[nt][3] = 0.0f;
        acc_u[nt][0] = 0.0f; acc_u[nt][1] = 0.0f; acc_u[nt][2] = 0.0f; acc_u[nt][3] = 0.0f;
    }

    if (nmy > 0) {
        load_stage(0, 0);
    }
    nvfp4p_cp_async_commit();

    const int gsw_mask = (g >> 2) & 1;

    for (int i = 0; i < nmy; ++i) {
        const int slot = i & 1;
        nvfp4p_cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            load_stage(i + 1, 1 - slot);
        }
        nvfp4p_cp_async_commit();

        const int kc = warp + i * WARPS;
        const uint32_t scg0 = smem_sg[warp][slot][g],     scg1 = smem_sg[warp][slot][g + 8];
        const uint32_t scu0 = smem_su[warp][slot][g],     scu1 = smem_su[warp][slot][g + 8];
        const uint32_t * pg0 = (const uint32_t *) &smem_cg[warp][slot][g    ][0];
        const uint32_t * pg1 = (const uint32_t *) &smem_cg[warp][slot][g + 8][0];
        const uint32_t * pu0 = (const uint32_t *) &smem_cu[warp][slot][g    ][0];
        const uint32_t * pu1 = (const uint32_t *) &smem_cu[warp][slot][g + 8][0];

#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int sw = hb ^ gsw_mask;
            const uint32_t vg0 = pg0[sw * 4 + t], vg1 = pg1[sw * 4 + t];
            const uint32_t vu0 = pu0[sw * 4 + t], vu1 = pu1[sw * 4 + t];

            // Sub-block 2*hb
            {
                uint32_t ga0, ga2, ga1, ga3, ua0, ua2, ua1, ua3;
                nvfp4p_unpack_sb0(vg0, ga0, ga2); nvfp4p_unpack_sb0(vg1, ga1, ga3);
                nvfp4p_unpack_sb0(vu0, ua0, ua2); nvfp4p_unpack_sb0(vu1, ua1, ua3);
                const float dg0 = nvfp4p_ue4m3_to_fp32_p14(scg0 >> (16 * hb));
                const float dg1 = nvfp4p_ue4m3_to_fp32_p14(scg1 >> (16 * hb));
                const float du0 = nvfp4p_ue4m3_to_fp32_p14(scu0 >> (16 * hb));
                const float du1 = nvfp4p_ue4m3_to_fp32_p14(scu1 >> (16 * hb));
                const int k_h2_off = kc * 32 + hb * 16;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (nt * 8 >= n_tok) {
                        break;
                    }
                    const int m = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m < n_tok) {
                        const uint32_t * xp = (const uint32_t *) (xh + (int64_t) tok_t[m] * k_h2 + k_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, ga0, ga1, ga2, ga3, b0, b1);
                    acc_g[nt][0] = fmaf(p0, dg0, acc_g[nt][0]);
                    acc_g[nt][1] = fmaf(p1, dg0, acc_g[nt][1]);
                    acc_g[nt][2] = fmaf(p2, dg1, acc_g[nt][2]);
                    acc_g[nt][3] = fmaf(p3, dg1, acc_g[nt][3]);
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, ua0, ua1, ua2, ua3, b0, b1);
                    acc_u[nt][0] = fmaf(p0, du0, acc_u[nt][0]);
                    acc_u[nt][1] = fmaf(p1, du0, acc_u[nt][1]);
                    acc_u[nt][2] = fmaf(p2, du1, acc_u[nt][2]);
                    acc_u[nt][3] = fmaf(p3, du1, acc_u[nt][3]);
                }
            }

            // Sub-block 2*hb + 1
            {
                uint32_t ga0, ga2, ga1, ga3, ua0, ua2, ua1, ua3;
                nvfp4p_unpack_sb1(vg0, ga0, ga2); nvfp4p_unpack_sb1(vg1, ga1, ga3);
                nvfp4p_unpack_sb1(vu0, ua0, ua2); nvfp4p_unpack_sb1(vu1, ua1, ua3);
                const float dg0 = nvfp4p_ue4m3_to_fp32_p14(scg0 >> (16 * hb + 8));
                const float dg1 = nvfp4p_ue4m3_to_fp32_p14(scg1 >> (16 * hb + 8));
                const float du0 = nvfp4p_ue4m3_to_fp32_p14(scu0 >> (16 * hb + 8));
                const float du1 = nvfp4p_ue4m3_to_fp32_p14(scu1 >> (16 * hb + 8));
                const int k_h2_off = kc * 32 + hb * 16 + 8;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (nt * 8 >= n_tok) {
                        break;
                    }
                    const int m = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m < n_tok) {
                        const uint32_t * xp = (const uint32_t *) (xh + (int64_t) tok_t[m] * k_h2 + k_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, ga0, ga1, ga2, ga3, b0, b1);
                    acc_g[nt][0] = fmaf(p0, dg0, acc_g[nt][0]);
                    acc_g[nt][1] = fmaf(p1, dg0, acc_g[nt][1]);
                    acc_g[nt][2] = fmaf(p2, dg1, acc_g[nt][2]);
                    acc_g[nt][3] = fmaf(p3, dg1, acc_g[nt][3]);
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, ua0, ua1, ua2, ua3, b0, b1);
                    acc_u[nt][0] = fmaf(p0, du0, acc_u[nt][0]);
                    acc_u[nt][1] = fmaf(p1, du0, acc_u[nt][1]);
                    acc_u[nt][2] = fmaf(p2, du1, acc_u[nt][2]);
                    acc_u[nt][3] = fmaf(p3, du1, acc_u[nt][3]);
                }
            }
        }
    }
    nvfp4p_cp_async_wait<0>();

    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            red_g[warp - 1][nt][0][lane] = acc_g[nt][0]; red_u[warp - 1][nt][0][lane] = acc_u[nt][0];
            red_g[warp - 1][nt][1][lane] = acc_g[nt][1]; red_u[warp - 1][nt][1][lane] = acc_u[nt][1];
            red_g[warp - 1][nt][2][lane] = acc_g[nt][2]; red_u[warp - 1][nt][2][lane] = acc_u[nt][2];
            red_g[warp - 1][nt][3][lane] = acc_g[nt][3]; red_u[warp - 1][nt][3][lane] = acc_u[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float exp_scale = P.s_gu ? P.s_gu[e] : 1.0f;
        __half * act_h = reinterpret_cast<__half *>(P.acth);
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            if (nt * 8 >= n_tok) {
                break;
            }
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
                acc_g[nt][0] += red_g[w][nt][0][lane]; acc_u[nt][0] += red_u[w][nt][0][lane];
                acc_g[nt][1] += red_g[w][nt][1][lane]; acc_u[nt][1] += red_u[w][nt][1][lane];
                acc_g[nt][2] += red_g[w][nt][2][lane]; acc_u[nt][2] += red_u[w][nt][2][lane];
                acc_g[nt][3] += red_g[w][nt][3][lane]; acc_u[nt][3] += red_u[w][nt][3][lane];
            }
            const int m0 = nt * 8 + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < n_tok) {
                const float s0 = exp_scale * inv_sx[tok_t[m0]];
                const int64_t dst0 = ((int64_t) tok_t[m0] * P.n_used + tok_k[m0]) * P.F + f0 + g;
                act_h[dst0]     = __float2half_rn(nvfp4p_situ(acc_g[nt][0] * s0, acc_u[nt][0] * s0, P.situ));
                act_h[dst0 + 8] = __float2half_rn(nvfp4p_situ(acc_g[nt][2] * s0, acc_u[nt][2] * s0, P.situ));
            }
            if (m1 < n_tok) {
                const float s1 = exp_scale * inv_sx[tok_t[m1]];
                const int64_t dst1 = ((int64_t) tok_t[m1] * P.n_used + tok_k[m1]) * P.F + f0 + g;
                act_h[dst1]     = __float2half_rn(nvfp4p_situ(acc_g[nt][1] * s1, acc_u[nt][1] * s1, P.situ));
                act_h[dst1 + 8] = __float2half_rn(nvfp4p_situ(acc_g[nt][3] * s1, acc_u[nt][3] * s1, P.situ));
            }
        }
    }
}

// MoE SpecDecode down + expert scale using unlocked HMMA.16816.F32.F16 (T = 2..32, BN in {8, 16, 32})!
// Reads FP16 SITU outputs directly from P.acth [T][n_used][F/2] half2 (written by k_nvfp4p_moe_gu_hmma).
// Grid: (K / 16, T * n_used), WARPS = 4 (128 threads).
template <int BN, int WARPS = 4>
static __global__ void __launch_bounds__(WARPS * 32) k_nvfp4p_moe_dn_hmma(const nvfp4moe_params P) {
    static_assert(BN == 8 || BN == 16 || BN == 32, "BN must be 8, 16, or 32");
    static_assert(WARPS == 4, "WARPS must be 4");
    constexpr int NTI = BN / 8;

    __shared__ int s_ids[NVFP4P_MAX_TOK * 8];
    __shared__ int tok_t[BN], tok_k[BN];
    __shared__ __align__(16) uint4    smem_c[WARPS][2][16][2];
    __shared__ __align__(16) uint32_t smem_s[WARPS][2][16];
    __shared__ float red[WARPS - 1][NTI][4][32];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    int e;
    const int n_tok = nvfp4p_gather(P.ids, P.ids_s1, P.T, P.n_used, s_ids, tok_t, tok_k, e, BN);
    if (n_tok == 0) {
        return;
    }

    const int r0   = blockIdx.x * 16;
    const int nk   = P.F / 64;   // 18 for F = 1152
    const int f_h2 = P.F / 2;    // 576
    const int nmy  = (nk - warp + WARPS - 1) / WARPS;

    const char * exp_base    = P.w_dn + (int64_t) e * P.dn_nb2;
    const int64_t row_c      = P.F / 2;
    const int64_t row_s      = P.F / 16;
    const char * codes_base  = exp_base + (int64_t) r0 * row_c;
    const char * scales_base = exp_base + (int64_t) P.K * row_c + (int64_t) r0 * row_s;

    const int lr  = lane >> 1;
    const int lhb = lane & 1;
    const int lsw = lhb ^ ((lr >> 2) & 1);

    auto load_stage = [&](const int i, const int slot) {
        const int kc = warp + i * WARPS;
        nvfp4p_cp_async16(&smem_c[warp][slot][lr][lsw],
                          codes_base + (int64_t) lr * row_c + (int64_t) (kc * 2 + lhb) * 16);
        if (lane < 16) {
            nvfp4p_cp_async4(&smem_s[warp][slot][lane],
                             scales_base + (int64_t) lane * row_s + (int64_t) kc * 4);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (nmy > 0) {
        load_stage(0, 0);
    }
    nvfp4p_cp_async_commit();

    const int gsw_mask = (g >> 2) & 1;

    for (int i = 0; i < nmy; ++i) {
        const int slot = i & 1;
        nvfp4p_cp_async_wait<0>();
        __syncwarp();
        if (i + 1 < nmy) {
            load_stage(i + 1, 1 - slot);
        }
        nvfp4p_cp_async_commit();

        const int kc = warp + i * WARPS;
        const uint32_t sc_g = smem_s[warp][slot][g];
        const uint32_t sc_h = smem_s[warp][slot][g + 8];
        const uint32_t * cg_base = (const uint32_t *) &smem_c[warp][slot][g    ][0];
        const uint32_t * ch_base = (const uint32_t *) &smem_c[warp][slot][g + 8][0];

#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int sw = hb ^ gsw_mask;
            const uint32_t vg = cg_base[sw * 4 + t];
            const uint32_t vh = ch_base[sw * 4 + t];

            // Sub-block 2*hb
            {
                uint32_t a0, a2, a1, a3;
                nvfp4p_unpack_sb0(vg, a0, a2);
                nvfp4p_unpack_sb0(vh, a1, a3);
                const float dg = nvfp4p_ue4m3_to_fp32_p14(sc_g >> (16 * hb));
                const float dh = nvfp4p_ue4m3_to_fp32_p14(sc_h >> (16 * hb));
                const int f_h2_off = kc * 32 + hb * 16;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (nt * 8 >= n_tok) {
                        break;
                    }
                    const int m = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m < n_tok) {
                        const int64_t slot_m = (int64_t) tok_t[m] * P.n_used + tok_k[m];
                        const uint32_t * xp = (const uint32_t *) (P.acth + slot_m * f_h2 + f_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(p0, dg, acc[nt][0]);
                    acc[nt][1] = fmaf(p1, dg, acc[nt][1]);
                    acc[nt][2] = fmaf(p2, dh, acc[nt][2]);
                    acc[nt][3] = fmaf(p3, dh, acc[nt][3]);
                }
            }

            // Sub-block 2*hb + 1
            {
                uint32_t a0, a2, a1, a3;
                nvfp4p_unpack_sb1(vg, a0, a2);
                nvfp4p_unpack_sb1(vh, a1, a3);
                const float dg = nvfp4p_ue4m3_to_fp32_p14(sc_g >> (16 * hb + 8));
                const float dh = nvfp4p_ue4m3_to_fp32_p14(sc_h >> (16 * hb + 8));
                const int f_h2_off = kc * 32 + hb * 16 + 8;
#pragma unroll
                for (int nt = 0; nt < NTI; ++nt) {
                    if (nt * 8 >= n_tok) {
                        break;
                    }
                    const int m = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m < n_tok) {
                        const int64_t slot_m = (int64_t) tok_t[m] * P.n_used + tok_k[m];
                        const uint32_t * xp = (const uint32_t *) (P.acth + slot_m * f_h2 + f_h2_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + t + 4);
                    }
                    float p0, p1, p2, p3;
                    nvfp4p_hmma_m16n8k16_f32_zero(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                    acc[nt][0] = fmaf(p0, dg, acc[nt][0]);
                    acc[nt][1] = fmaf(p1, dg, acc[nt][1]);
                    acc[nt][2] = fmaf(p2, dh, acc[nt][2]);
                    acc[nt][3] = fmaf(p3, dh, acc[nt][3]);
                }
            }
        }
    }
    nvfp4p_cp_async_wait<0>();

    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            red[warp - 1][nt][0][lane] = acc[nt][0];
            red[warp - 1][nt][1][lane] = acc[nt][1];
            red[warp - 1][nt][2][lane] = acc[nt][2];
            red[warp - 1][nt][3][lane] = acc[nt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float exp_scale = P.s_dn ? P.s_dn[e] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            if (nt * 8 >= n_tok) {
                break;
            }
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
                acc[nt][0] += red[w][nt][0][lane];
                acc[nt][1] += red[w][nt][1][lane];
                acc[nt][2] += red[w][nt][2][lane];
                acc[nt][3] += red[w][nt][3][lane];
            }
            const int m0 = nt * 8 + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < n_tok) {
                const int64_t dst0 = ((int64_t) tok_t[m0] * P.n_used + tok_k[m0]) * P.K + r0 + g;
                P.e_out[dst0]     = acc[nt][0] * exp_scale;
                P.e_out[dst0 + 8] = acc[nt][2] * exp_scale;
            }
            if (m1 < n_tok) {
                const int64_t dst1 = ((int64_t) tok_t[m1] * P.n_used + tok_k[m1]) * P.K + r0 + g;
                P.e_out[dst1]     = acc[nt][1] * exp_scale;
                P.e_out[dst1 + 8] = acc[nt][3] * exp_scale;
            }
        }
    }
}

#endif // __CUDACC__

// =====================================================================================================================
// 8. HOST DISPATCH & INTEGRATION API (implemented in nvfp4-planar.cu)
// =====================================================================================================================

bool ggml_cuda_nvfp4_planar_enabled();
bool ggml_cuda_nvfp4_planar_can_repack(const ggml_tensor * tensor);
void ggml_cuda_nvfp4_repack_planar(const void * src, void * dst, int64_t K, int64_t R, int64_t E, cudaStream_t stream);
void ggml_cuda_nvfp4_unpack_planar(const void * src, void * dst, int64_t K, int64_t R, int64_t E, cudaStream_t stream);

void ggml_cuda_nvfp4_planar_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * scale,
        ggml_tensor * dst);

void ggml_cuda_nvfp4_planar_moe_launch(
        ggml_backend_cuda_context & ctx,
        const nvfp4moe_params & P);
