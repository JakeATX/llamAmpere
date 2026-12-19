// =================================================================================================
// NANO-CLIMB unit A: Batch-1 (N=1) Q8_0 x q8_1 Dense Mat-Vec for Ampere (sm_86+)
// Gate: LLAMA_NANO_Q8MV=1 (default OFF).
// =================================================================================================
//
// 1. NemoChonk Nano 95B-A7B Dense Q8_0 Shape & Byte/Time Math
//    (verified from nano-native-mxfp4.gguf + mk_q8dense.py -> nano-q8dense-mxfp4.gguf;
//     trunk = 40 layers: 32 linear-attn + 8 sparse-attn; 28 MoE + 4 dense FFN; + 1 output.weight;
//     plus 1 optional MTP layer of sparse-attn + MoE. Every K is a multiple of 256, so every
//     Q8_0 row is an exact multiple of 272 bytes = 17 x 16 bytes.)
//
//    Tensor(s)                   cnt/tok     M (rows)   K (cols)   nb    MB/mat   MB/tok   us@936  us@1008
//    -----------------------------------------------------------------------------------------------------
//    lin attn_k (32x)               32        9,216      3,072     96    30.081   962.59    32.14   29.84
//    lin attn_v (32x)               32        4,608      3,072     96    15.041   481.30    16.07   14.92
//    lin attn_q (32x)               32        3,072      3,072     96    10.027   320.86    10.71    9.95
//      -> fused lin Q+K+V+2concat  (32)     (16,896)    (3,072)   (96)  (55.149)(1764.75)  (58.92) (54.71)
//    lin attn_gate (32x)            32        1,536      3,072     96     5.014   160.43     5.36    4.97
//    lin attn_output (32x)          32        3,072      1,536     48     5.014   160.43     5.36    4.97
//    sp  attn_q (8x)                 8        4,096      3,072     96    13.369   106.95    14.28   13.26
//    sp  attn_k (8x)                 8          256      3,072     96     0.836     6.68     0.89    0.83
//    sp  attn_v (8x)                 8          256      3,072     96     0.836     6.68     0.89    0.83
//      -> grouped sp Q+V+K          (8)      (4,608)    (3,072)   (96)  (15.041) (120.32)  (16.07) (14.92)
//    sp  attn_output (8x)            8        3,072      4,096    128    13.369   106.95    14.28   13.26
//    ffn_up_shexp (28x)             28        4,096      3,072     96    13.369   374.34    14.28   13.26
//    ffn_down_shexp (28x)           28        3,072      4,096    128    13.369   374.34    14.28   13.26
//    ffn_latent_down (28x)          28          768      3,072     96     2.507    70.19     2.68    2.49
//    ffn_latent_up (28x)            28        3,072        768     24     2.507    70.19     2.68    2.49
//    dense ffn_up (4x)               4       12,288      3,072     96    40.108   160.43    42.85   39.79
//    dense ffn_down (4x)             4        3,072     12,288    384    40.108   160.43    42.85   39.79
//    -----------------------------------------------------------------------------------------------------
//    Subtotal attn + FFN           316                                          3,522.82   3.764ms 3.495ms
//    output.weight (1x)              1      262,144      3,072     96   855.638   855.64   0.914ms 0.849ms
//    -----------------------------------------------------------------------------------------------------
//    GRAND TOTAL Q8_0 / trunk tok  317                                          4,378.46   4.678ms 4.344ms
//
//    (Note: output.weight in the actual Nano GGUF is 262,144 x 3,072, not 248,320 x 3,072;
//     token_embd.weight is also 262,144 x 3,072 but used via GET_ROWS, not MUL_MAT.)
//
//    Baseline framing vs Q8A16 on the Q8-dense GGUF:
//      - The BF16 -> Q8_0 weight-byte reduction (8,241.81 MB -> 4,378.46 MB, -46.88%) is already banked
//        by the Q8-dense GGUF itself on the existing Q8A16 baseline; this kernel does not add that saving.
//      - Q8A16 also reads f32 activations directly with no separate quantize_row_q8_1_cuda launch (avoiding
//        separate activation quantization is only vs legacy mmvq, not vs Q8A16).
//      - Theoretical pure-DRAM lower bound on 4,378.46 MB/tok:
//          * RTX 3090 (936 GB/s, 82 SMs):    4.68 ms/tok roofline
//          * RTX 3090 Ti (1008 GB/s, 84 SMs): 4.34 ms/tok roofline
//      - Incremental opportunity over Q8A16 comes from 16B LDG.128.NA.EF + dp4a bandwidth efficiency,
//        small-M / persistent occupancy, and sibling projection launch reductions. Note that ink_normq
//        matches at the preceding RMS_NORM and can consume Q/K before concat3 runs, so actual route
//        distribution, achieved occupancy, shared-memory transactions, and barrier stalls must be
//        measured on the real Nano graph and in bench-nano-q8mv.
//
// 2. Why dp4a + 16-Byte Vector Loads (Not Tensor-Core mma.m16n8k32) at N=1
//    - Arithmetic intensity at N=1: 2*M*K ops / (M*K*34/32 bytes) = 1.882 ops/byte.
//    - RTX 3090 dp4a peak: 82 SMs * 64 INT32/clk * 8 ops/dp4a * 1.7 GHz = ~71.4 TOPS -> ridge = 76.3 ops/byte.
//    - 1.882 ops/byte is 40x below the dp4a ridge point. Using mma.m16n8k32.s8 at N=1 wastes 7/8
//      columns (87.5%) and requires SMEM weight staging + fragment packing + syncs.
//    - Instead, each warp reads 16 consecutive block_q8_0 (512 weights = 544 bytes = 34 uint4s) in
//      1 full 32-lane LDG.128.L1::no_allocate.L2::evict_first (512 B) + 1 2-lane LDG.128 tail (32 B),
//      unpacks all 16 blocks + 16 fp16 scales in registers using only 6 __shfl_sync + 4 __byte_perm
//      (0 SMEM for weights, 0 bank conflicts), and executes 4 __dp4a + 1 fmaf against SMEM-staged q8_1.
//    - This quantizes f32 activations to int8 per 32 elements with fp32 scales (NOT bit-identical to
//      Q8A16's f32 activations); model quality must be qualified by same-file forced-token KLD.
//
// 3. Activation Staging, Requantization Cost & Occupancy / Spill Budget
//    - Each non-persistent CTA requantizes its K-slice of f32 src1 into dynamic shared memory as
//      (uint4 s_xq, float s_xd), 36 bytes per 32 elements (K=3072 -> 3,456 B; K=4096 -> 4,608 B;
//      tiled at <=128 blocks = 4,608 B max), paying __syncthreads() per tile. Only the persistent head
//      (PERSISTENT=true) amortizes activation quantization across multiple row tiles per CTA.
//    - Weight loads use L1::no_allocate to keep f32 src1 resident in L1 across CTAs.
//    - __launch_bounds__(32*NW, min_blocks) targets >=32 warps/SM (64 regs/thread ceiling, 0 spills) for
//      non-persistent kernels and 10 CTAs/SM (<=48 regs/thread on sm_86, 0 spills, packed 1-reg lane cfg)
//      for the persistent output head (must be confirmed against production sm_86 ptxas/cuobjdump).
//    - Per-shape launch policy (all zero-atomic, zero device-global counters, CUDA-graph & multi-stream safe):
//        * Small M (< 24*nsm: 256, 768, 1536): single-launch intra-CTA multi-warp split-K (k_q8dense_cta_sk:
//          8 warps/row for M<=384 -> 25 w/SM; 4 warps/row for M<=1024 -> 37.5 w/SM; 2 warps/row -> 37.5 w/SM;
//          reduces deterministically in SMEM with zero global scratch and zero cross-CTA atomics).
//        * Medium M (<= 3584, e.g. 3072, incl. tiled 3072x12288): NW=4, RW=1 (4 rows/CTA -> 768 CTAs, 37.5 w/SM).
//        * Large M (> 3584: 4096, 4608, 9216, 12288, 16896 QKV):  NW=4, RW=2 (8 rows/CTA, 0 spills; avoids RW=4's
//          64-reg 4-byte spill and 1.17-wave 768-CTA tail on 12288 rows on 82 SMs).
//        * Tall M (> 65536: 262144 output):     NW=4, RW=2 persistent, grid sized by cached
//          cudaOccupancyMaxActiveBlocksPerMultiprocessor (real dynamic SMEM, queried outside graph capture).
//        * Optional 2-kernel stream-ordered cross-CTA split-K (LLAMA_NANO_Q8MV_SPLITK=1, default OFF; disabled
//          under borrowed scratch): partial generation kernel + deterministic reduction kernel (zero counters).
// =================================================================================================

#include "mmvq-q8dense.cuh"
#include "q8p.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

static_assert(sizeof(block_q8_0) == 34, "mmvq-q8dense: unexpected block_q8_0 size");
static_assert(QK8_0 == 32 && QK8_1 == 32, "mmvq-q8dense: unexpected QK8 size");

static constexpr int Q8DENSE_TILE_NB       = 128;   // 128 blocks = 4,096 cols -> 4,608 B SMEM max per CTA
static constexpr int Q8DENSE_SK_MAX_SPLITS = 16;

bool ggml_cuda_q8dense_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = []() {
        const bool req = ggml_nano_q8mv_parse_env(getenv("LLAMA_NANO_Q8MV"));
        const bool q8p = ggml_nano_q8mv_q8p_env_on(getenv("GGML_CUDA_Q8P"));
        if (req && q8p) {
            GGML_LOG_WARN("LLAMA_NANO_Q8MV=1 disabled because GGML_CUDA_Q8P is active (simultaneous Q8P + NANO_Q8MV unsupported)\n");
            return false;
        }
        return req;
    }();
    return on;
#endif
}

bool ggml_cuda_q8dense_splitk_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = ggml_nano_q8mv_parse_env(getenv("LLAMA_NANO_Q8MV_SPLITK"));
    return on;
#endif
}

bool ggml_cuda_q8dense_device_ok_id(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    // Require both runtime cc >= Ampere AND Ampere+ compiled device code.
    // Fail closed when __CUDA_ARCH_LIST__ is unavailable rather than falling back to runtime cc.
#if defined(__CUDA_ARCH_LIST__)
    const int compiled_cc = ggml_cuda_highest_compiled_arch(info.cc);
#else
    const int compiled_cc = -1;
#endif
    return info.cc >= GGML_CUDA_CC_AMPERE &&
           compiled_cc >= GGML_CUDA_CC_AMPERE &&
           ampere_mma_available(info.cc) &&
           ggml_nano_q8mv_arch_ok(info.cc, compiled_cc, info.warp_size);
#endif
}

bool ggml_cuda_q8dense_weight_ok(const ggml_tensor * w, const ggml_tensor * mm) {
    if (w == nullptr || w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (!ggml_nano_q8mv_op_allowed(w, mm)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(w)) {
        return false;
    }
    if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || M <= 0 || M > (int64_t) (INT_MAX - 64)) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const uint64_t expected_row_bytes = (uint64_t) (K / QK8_0) * (uint64_t) sizeof(block_q8_0);
    if (w->nb[0] != sizeof(block_q8_0) || (uint64_t) w->nb[1] != expected_row_bytes) {
        return false;
    }
    if (w->data != nullptr && ((uintptr_t) w->data % 16u) != 0u) {
        return false;
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct q8d_group_args {
    const char  * vx[Q8DENSE_MAX_GROUP];
    const float * x[Q8DENSE_MAX_GROUP];
    float       * dst[Q8DENSE_MAX_GROUP];
    uint32_t      blk_end[Q8DENSE_MAX_GROUP];
    int           nrows[Q8DENSE_MAX_GROUP];
    int           n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

// Precomputed per-lane shuffle/unpack constants for 16 consecutive block_q8_0 (544 B = 34 uint4s).
// Lane l in 0..31 handles block b = l >> 1, half h = l & 1 (16 int8 weights = 4 uint32 words).
// Packed into a single 32-bit word (saving 7 live registers vs 8 ints across the inner K loop):
//   bits  0.. 4: u0 (0..31)
//   bits  5.. 9: u1 (0..31)
//   bits 10..14: sx (0..31)
//   bits 15..19: sy (0..31)
//   bits 20..24: sz (0..31)
//   bits 25..29: d_src_lane (0..30)
//   bits 30..31: rot (0..3)
struct q8d_lane_cfg {
    uint32_t packed;

    __device__ __forceinline__ int u0()         const { return (int) (packed & 31u); }
    __device__ __forceinline__ int u1()         const { return (int) ((packed >> 5) & 31u); }
    __device__ __forceinline__ int sx()         const { return (int) ((packed >> 10) & 31u); }
    __device__ __forceinline__ int sy()         const { return (int) ((packed >> 15) & 31u); }
    __device__ __forceinline__ int sz()         const { return (int) ((packed >> 20) & 31u); }
    __device__ __forceinline__ int d_src_lane() const { return (int) ((packed >> 25) & 31u); }
    __device__ __forceinline__ int rot()        const { return (int) ((packed >> 30) & 3u); }
};

static __device__ __forceinline__ q8d_lane_cfg q8d_make_lane_cfg(const int lane) {
    const int chunk      = lane >> 4;
    const int l16        = lane & 15;
    const int b8         = l16 >> 1;
    const int half       = l16 & 1;
    const int is_odd     = b8 & 1;
    const int shift      = b8 >> 1;
    const int start_word = 17 * shift + (is_odd ? 9 : 0) + 4 * half;
    const int rot        = start_word & 3;
    const int u0         = (chunk * 17 + (start_word >> 2)) & 31;
    const int u1         = (u0 + 1) & 31;
    const int sx         = (rot > 0) ? u1 : u0;
    const int sy         = (rot > 1) ? u1 : u0;
    const int sz         = (rot > 2) ? u1 : u0;
    const int d_src_lane = is_odd ? ((lane & ~1) - 1) : (lane & ~1);

    q8d_lane_cfg c;
    c.packed = (uint32_t) u0
             | ((uint32_t) u1 << 5)
             | ((uint32_t) sx << 10)
             | ((uint32_t) sy << 15)
             | ((uint32_t) sz << 20)
             | ((uint32_t) d_src_lane << 25)
             | ((uint32_t) rot << 30);
    return c;
}

static __device__ __forceinline__ uint64_t q8d_l2_evict_first() {
    uint64_t pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint4 q8d_ld128_na_ef(const uint4 * ptr, const uint64_t l2_pol) {
    uint4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(l2_pol));
    return v;
}

// Pack 4 floats scaled into [-127, 127] to signed int8 via 1.5*2^23 magic bias (round-to-nearest-even).
static __device__ __forceinline__ uint32_t q8d_pack4_i8(const float4 v, const float inv_dx) {
    const uint32_t i0  = __float_as_uint(fmaf(v.x, inv_dx, 12582912.0f));
    const uint32_t i1  = __float_as_uint(fmaf(v.y, inv_dx, 12582912.0f));
    const uint32_t i2  = __float_as_uint(fmaf(v.z, inv_dx, 12582912.0f));
    const uint32_t i3  = __float_as_uint(fmaf(v.w, inv_dx, 12582912.0f));
    const uint32_t p01 = __byte_perm(i0, i1, 0x0040);
    const uint32_t p23 = __byte_perm(i2, i3, 0x0040);
    return __byte_perm(p01, p23, 0x5410);
}

// Cooperatively quantize `tile_nb` blocks (32 floats each) of f32 activation into shared memory.
// Layout: s_xq[tile_nb * 2] (uint4 = 16 int8s each), s_xd[tile_nb] (float scale per 32 elems).
template <int NW>
static __device__ __forceinline__ void q8d_stage_x_smem(
        const float * __restrict__ x,
        uint4       * __restrict__ s_xq,
        float       * __restrict__ s_xd,
        const int                  tile_nb,
        const int                  tid) {
    constexpr int n_grps = NW * 8; // 4 lanes per 32-element block -> 8 blocks per warp
    const int grp = tid >> 2;
    const int iq  = tid & 3;
    uint2 * s_xq2 = (uint2 *) s_xq;

    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ib_base = 0; ib_base < tile_nb; ib_base += n_grps) {
        const int  ib    = ib_base + grp;
        const bool valid = ib < tile_nb;
        float4 a0 = z;
        float4 a1 = z;
        if (valid) {
            const float * xp = x + (int64_t) ib * QK8_0 + iq * 8;
            a0 = __ldg((const float4 *) (xp + 0));
            a1 = __ldg((const float4 *) (xp + 4));
        }

        // All 32 lanes stay converged through the 4-lane amax butterfly.
        float m = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));

        const float dx     = __fmul_rn(m, 1.0f / 127.0f);
        const float inv_dx = (m > 1e-30f && m < 3.4e38f) ? __fdiv_rn(127.0f, m) : 0.0f;
        const uint32_t q0  = q8d_pack4_i8(a0, inv_dx);
        const uint32_t q1  = q8d_pack4_i8(a1, inv_dx);

        if (valid) {
            s_xq2[ib * 4 + iq] = make_uint2(q0, q1);
            if (iq == 0) {
                s_xd[ib] = dx;
            }
        }
    }
}

// Unpack 16 blocks (is_tail8 = false, 544 B in v0 + lane>=30 v1) or 8 blocks (is_tail8 = true,
// 272 B in lanes 0..16 v0) and accumulate 16-element int8 dp4a dot product per lane.
template <bool IS_TAIL8>
static __device__ __forceinline__ float q8d_unpack_dot(
        const uint4          v0,
        const uint4          v1,
        const uint4          xq,
        const float          xd,
        const q8d_lane_cfg & lc,
        const int            lane,
        const float          acc) {
    const uint32_t cx = __shfl_sync(0xffffffffu, v0.x, lc.sx());
    const uint32_t cy = __shfl_sync(0xffffffffu, v0.y, lc.sy());
    const uint32_t cz = __shfl_sync(0xffffffffu, v0.z, lc.sz());
    const uint32_t cw = __shfl_sync(0xffffffffu, v0.w, lc.u0());

    const int rot = lc.rot();
    const uint32_t t0 = (rot & 1) ? cy : cx;
    const uint32_t t1 = (rot & 1) ? cz : cy;
    const uint32_t t2 = (rot & 1) ? cw : cz;
    const uint32_t t3 = (rot & 1) ? cx : cw;

    uint32_t w0 = (rot & 2) ? t2 : t0;
    uint32_t w1 = (rot & 2) ? t3 : t1;
    uint32_t w2 = (rot & 2) ? t0 : t2;
    uint32_t w3 = (rot & 2) ? t1 : t3;

    if constexpr (!IS_TAIL8) {
        if (lane >= 30) {
            w0 = v1.x;
            w1 = v1.y;
            w2 = v1.z;
            w3 = v1.w;
        }
    }

    const int comp           = ((lane >= 17) ? (lane - 17) : lane) >> 2;
    const uint32_t ex01      = (comp & 1) ? v0.y : v0.x;
    const uint32_t ex23      = (comp & 1) ? v0.w : v0.z;
    const uint32_t extra_src = (comp & 2) ? ex23 : ex01;
    const uint32_t w4        = __shfl_sync(0xffffffffu, extra_src, lc.u1());

    const bool half          = (lane & 1) != 0;
    const bool is_odd        = (lane & 2) != 0;
    const uint32_t d_src_val = half ? w4 : w0;
    const uint32_t d_word    = __shfl_sync(0xffffffffu, d_src_val, lc.d_src_lane());

    if constexpr (IS_TAIL8) {
        if (lane >= 16) {
            return acc;
        }
    }

    const uint32_t q0 = is_odd ? w0 : __byte_perm(w0, w1, 0x5432);
    const uint32_t q1 = is_odd ? w1 : __byte_perm(w1, w2, 0x5432);
    const uint32_t q2 = is_odd ? w2 : __byte_perm(w2, w3, 0x5432);
    const uint32_t q3 = is_odd ? w3 : __byte_perm(w3, w4, 0x5432);

    const float dw = __half2float(__ushort_as_half(
        (uint16_t) (is_odd ? (d_word >> 16) : (d_word & 0xFFFFu))));

    int dot = __dp4a((int) q0, (int) xq.x, 0);
    dot     = __dp4a((int) q1, (int) xq.y, dot);
    dot     = __dp4a((int) q2, (int) xq.z, dot);
    dot     = __dp4a((int) q3, (int) xq.w, dot);

    return fmaf(__int2float_rn(dot), dw * xd, acc);
}

// Accumulate RW (1 or 2) rows of a warp across `tile_nb` blocks (multiple of 8) staged in SMEM.
// Passing row1_off directly (instead of an int64_t row_off[RW] array) avoids redundant address regs
// and keeps every kernel instantiation at 0 local-memory spills on sm_86.
template <int RW>
static __device__ __forceinline__ void q8d_warp_accum_tile(
        const char         * base_row,
        const int64_t        row1_off,
        const int64_t        byte_start,
        const uint4        * s_xq,
        const float        * s_xd,
        const int            tile_nb,
        const q8d_lane_cfg & lc,
        const int            lane,
        const uint64_t       l2_pol,
        float             (& acc)[RW]) {
    static_assert(RW == 1 || RW == 2, "mmvq-q8dense: supported RW is 1 or 2 (0 spills)");
    const int n_full16 = tile_nb >> 4;
    int64_t boff = byte_start;

#pragma unroll 1
    for (int c16 = 0; c16 < n_full16; ++c16) {
        const int   sm_blk = c16 << 4;
        const uint4 xq     = s_xq[sm_blk * 2 + lane];
        const float xd     = s_xd[sm_blk + (lane >> 1)];

        const uint4 * rp0 = (const uint4 *) (base_row + boff);
        const uint4 v0_0  = q8d_ld128_na_ef(rp0 + lane, l2_pol);
        const uint4 v1_0  = (lane >= 30) ? q8d_ld128_na_ef(rp0 + lane + 2, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (RW == 2) {
            const uint4 * rp1 = (const uint4 *) (base_row + row1_off + boff);
            const uint4 v0_1  = q8d_ld128_na_ef(rp1 + lane, l2_pol);
            const uint4 v1_1  = (lane >= 30) ? q8d_ld128_na_ef(rp1 + lane + 2, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            acc[0] = q8d_unpack_dot<false>(v0_0, v1_0, xq, xd, lc, lane, acc[0]);
            acc[1] = q8d_unpack_dot<false>(v0_1, v1_1, xq, xd, lc, lane, acc[1]);
        } else {
            GGML_UNUSED(row1_off);
            acc[0] = q8d_unpack_dot<false>(v0_0, v1_0, xq, xd, lc, lane, acc[0]);
        }
        boff += 544; // 16 * 34 bytes
    }

    if ((tile_nb & 8) != 0) {
        const int   sm_blk = n_full16 << 4;
        const uint4 xq     = (lane < 16) ? s_xq[sm_blk * 2 + lane] : make_uint4(0u, 0u, 0u, 0u);
        const float xd     = (lane < 16) ? s_xd[sm_blk + (lane >> 1)] : 0.0f;
        const uint4 z4     = make_uint4(0u, 0u, 0u, 0u);

        const uint4 * rp0 = (const uint4 *) (base_row + boff);
        const uint4 v0_0  = (lane < 17) ? q8d_ld128_na_ef(rp0 + lane, l2_pol) : z4;
        if constexpr (RW == 2) {
            const uint4 * rp1 = (const uint4 *) (base_row + row1_off + boff);
            const uint4 v0_1  = (lane < 17) ? q8d_ld128_na_ef(rp1 + lane, l2_pol) : z4;
            acc[0] = q8d_unpack_dot<true>(v0_0, z4, xq, xd, lc, lane, acc[0]);
            acc[1] = q8d_unpack_dot<true>(v0_1, z4, xq, xd, lc, lane, acc[1]);
        } else {
            acc[0] = q8d_unpack_dot<true>(v0_0, z4, xq, xd, lc, lane, acc[0]);
        }
    }
}

#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE

// Single-pass (split_k = 1) Q8_0 x q8_1 batch-1 kernel.
// - PERSISTENT = false: supports n = 1..8 grouped matrices and arbitrary K (tiled at 128 blocks in SMEM).
// - PERSISTENT = true:  single tall matrix (e.g. output.weight 262,144 x 3,072) with nb <= Q8DENSE_TILE_NB;
//                       stages q8_1 activation ONCE per CTA and loops over row tiles across gridDim.x.
//                       Targets 10 CTAs/SM (<= 48 regs/thread on sm_86, 0 spills).
template <int NW, int RW, bool PERSISTENT>
__launch_bounds__(32 * NW, (PERSISTENT ? 10 : (NW == 4 ? 8 : 16)))
static __global__ void k_q8dense_single(const q8d_group_args a, const int nb, const uint32_t total_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    extern __shared__ __align__(16) uint4 smem[];
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const q8d_lane_cfg lc     = q8d_make_lane_cfg(lane);
    const uint64_t     l2_pol = q8d_l2_evict_first();
    const int64_t      srow   = (int64_t) nb * (int64_t) sizeof(block_q8_0);

    if constexpr (PERSISTENT) {
        // Single tall matrix (a.n == 1), nb <= Q8DENSE_TILE_NB: quantize x ONCE into SMEM.
        uint4 * s_xq = smem;
        float * s_xd = (float *) (s_xq + nb * 2);

        q8d_stage_x_smem<NW>(a.x[0], s_xq, s_xd, nb, tid);
        __syncthreads();

        const char * vx    = a.vx[0];
        float      * dst   = a.dst[0];
        const int    nrows = a.nrows[0];

        for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const int row0 = ((int) tile * NW + warp) * RW;
            if (row0 >= nrows) {
                continue;
            }
            const char  * base_row = vx + (int64_t) row0 * srow;
            const int64_t row1_off = (RW == 2 && row0 + 1 < nrows) ? srow : 0;

            float acc[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc[r] = 0.0f;
            }

            q8d_warp_accum_tile<RW>(base_row, row1_off, 0, s_xq, s_xd, nb, lc, lane, l2_pol, acc);

            float out_val = 0.0f;
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float s = warp_reduce_sum<32>(acc[r]);
                if (lane == r) {
                    out_val = s;
                }
            }
            if (lane < RW && row0 + lane < nrows) {
                dst[row0 + lane] = out_val;
            }
        }
    } else {
        GGML_UNUSED(total_tiles);
        const uint32_t b = blockIdx.x;
        int      k  = 0;
        uint32_t b0 = 0;
        while (k < a.n - 1 && b >= a.blk_end[k]) {
            b0 = a.blk_end[k];
            ++k;
        }

        const int     nrows    = a.nrows[k];
        const int     row0     = ((int) (b - b0) * NW + warp) * RW;
        const bool    active   = row0 < nrows;
        const char  * base_row = a.vx[k] + (int64_t) (active ? row0 : 0) * srow;
        const int64_t row1_off = (RW == 2 && active && row0 + 1 < nrows) ? srow : 0;

        const int smem_nb = nb < Q8DENSE_TILE_NB ? nb : Q8DENSE_TILE_NB;
        uint4 * s_xq = smem;
        float * s_xd = (float *) (s_xq + smem_nb * 2);

        float acc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            acc[r] = 0.0f;
        }

        // Non-persistent path: each CTA requantizes its K-tile of f32 src1 into SMEM and synchronizes
        // per tile (only PERSISTENT=true amortizes activation quantization across row tiles).
        for (int kb0 = 0; kb0 < nb; kb0 += Q8DENSE_TILE_NB) {
            const int tile_nb = (nb - kb0) < Q8DENSE_TILE_NB ? (nb - kb0) : Q8DENSE_TILE_NB;
            q8d_stage_x_smem<NW>(a.x[k] + (int64_t) kb0 * QK8_0, s_xq, s_xd, tile_nb, tid);
            __syncthreads();

            if (active) {
                q8d_warp_accum_tile<RW>(
                    base_row, row1_off, (int64_t) kb0 * (int64_t) sizeof(block_q8_0),
                    s_xq, s_xd, tile_nb, lc, lane, l2_pol, acc);
            }

            if (kb0 + Q8DENSE_TILE_NB < nb) {
                __syncthreads();
            }
        }

        if (!active) {
            return;
        }

        float out_val = 0.0f;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float s = warp_reduce_sum<32>(acc[r]);
            if (lane == r) {
                out_val = s;
            }
        }
        if (lane < RW && row0 + lane < nrows) {
            a.dst[k][row0 + lane] = out_val;
        }
    }
#else
    GGML_UNUSED_VARS(a, nb, total_tiles);
    NO_DEVICE_CODE;
#endif
}

// Single-launch intra-CTA multi-warp split-K Q8_0 x q8_1 batch-1 kernel for small-M matrices.
// Splits each K-tile across WARPS_PER_ROW = NW / ROWS_PER_CTA warps in the same CTA and reduces
// deterministically in shared memory: zero global atomics, zero cross-CTA counters, zero scratch
// allocation (100% concurrent-context, multi-stream, borrowed-scratch, and CUDA-graph safe).
template <int NW, int ROWS_PER_CTA>
__launch_bounds__(32 * NW, (NW == 8 ? 4 : 8))
static __global__ void k_q8dense_cta_sk(
        const char  * __restrict__ vx,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        const int                  nb,
        const int                  nrows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(NW % ROWS_PER_CTA == 0 && ROWS_PER_CTA >= 1 && ROWS_PER_CTA <= 32, "cta_sk geometry");
    constexpr int WARPS_PER_ROW = NW / ROWS_PER_CTA;

    extern __shared__ __align__(16) uint4 smem[];
    __shared__ float s_red[NW];

    const int tid       = (int) threadIdx.x;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_local = warp / WARPS_PER_ROW;
    const int sub_w     = warp - row_local * WARPS_PER_ROW;
    const int cta_row0  = (int) blockIdx.x * ROWS_PER_CTA;
    const int row       = cta_row0 + row_local;
    const bool active   = row < nrows;

    const int64_t srow     = (int64_t) nb * (int64_t) sizeof(block_q8_0);
    const char  * base_row = vx + (int64_t) (active ? row : 0) * srow;

    const q8d_lane_cfg lc     = q8d_make_lane_cfg(lane);
    const uint64_t     l2_pol = q8d_l2_evict_first();

    const int smem_nb = nb < Q8DENSE_TILE_NB ? nb : Q8DENSE_TILE_NB;
    uint4 * s_xq = smem;
    float * s_xd = (float *) (s_xq + smem_nb * 2);

    float acc[1] = { 0.0f };

    for (int kb0 = 0; kb0 < nb; kb0 += Q8DENSE_TILE_NB) {
        const int tile_nb = (nb - kb0) < Q8DENSE_TILE_NB ? (nb - kb0) : Q8DENSE_TILE_NB;
        q8d_stage_x_smem<NW>(x + (int64_t) kb0 * QK8_0, s_xq, s_xd, tile_nb, tid);
        __syncthreads();

        if (active) {
            const int n_c8     = tile_nb >> 3;
            const int base_c8  = n_c8 / WARPS_PER_ROW;
            const int rem_c8   = n_c8 % WARPS_PER_ROW;
            const int c8_w     = base_c8 + (sub_w < rem_c8 ? 1 : 0);
            const int sm_start = (sub_w * base_c8 + (sub_w < rem_c8 ? sub_w : rem_c8)) << 3;
            const int w_nb     = c8_w << 3;
            if (w_nb > 0) {
                q8d_warp_accum_tile<1>(
                    base_row, 0, (int64_t) (kb0 + sm_start) * (int64_t) sizeof(block_q8_0),
                    s_xq + sm_start * 2, s_xd + sm_start, w_nb, lc, lane, l2_pol, acc);
            }
        }

        if (kb0 + Q8DENSE_TILE_NB < nb) {
            __syncthreads();
        }
    }

    const float ws = warp_reduce_sum<32>(acc[0]);
    if (lane == 0) {
        s_red[row_local * WARPS_PER_ROW + sub_w] = ws;
    }
    __syncthreads();

    if (warp == 0 && lane < ROWS_PER_CTA) {
        const int r_out = cta_row0 + lane;
        if (r_out < nrows) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS_PER_ROW; ++w) {
                sum += s_red[lane * WARPS_PER_ROW + w];
            }
            dst[r_out] = sum;
        }
    }
#else
    GGML_UNUSED_VARS(vx, x, dst, nb, nrows);
    NO_DEVICE_CODE;
#endif
}

// Opt-in 2-kernel stream-ordered cross-CTA split-K (LLAMA_NANO_Q8MV_SPLITK=1, default OFF).
// Phase 1: generate per-slice partials into caller's stream-private buffer (zero counters, zero atomics).
template <int NW, int RW>
__launch_bounds__(32 * NW, (NW == 4 ? 8 : 16))
static __global__ void k_q8dense_splitk_part(
        const char  * __restrict__ vx,
        const float * __restrict__ x,
        float       * __restrict__ partials,
        const int                  nb,
        const int                  nrows,
        const int                  split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    extern __shared__ __align__(16) uint4 smem[];
    const int tid       = (int) threadIdx.x;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_group = (int) blockIdx.x;
    const int split_idx = (int) blockIdx.y;

    const int n_c8     = nb >> 3;
    const int base_c8  = n_c8 / split_k;
    const int rem_c8   = n_c8 % split_k;
    const int c8_s     = base_c8 + (split_idx < rem_c8 ? 1 : 0);
    const int kb_start = (split_idx * base_c8 + (split_idx < rem_c8 ? split_idx : rem_c8)) << 3;
    const int slice_nb = c8_s << 3;

    const int     cta_row0 = row_group * (NW * RW);
    const int     row0     = cta_row0 + warp * RW;
    const bool    active   = row0 < nrows;
    const int64_t srow     = (int64_t) nb * (int64_t) sizeof(block_q8_0);
    const char  * base_row = vx + (int64_t) (active ? row0 : 0) * srow;
    const int64_t row1_off = (RW == 2 && active && row0 + 1 < nrows) ? srow : 0;

    const q8d_lane_cfg lc     = q8d_make_lane_cfg(lane);
    const uint64_t     l2_pol = q8d_l2_evict_first();

    const int smem_nb = slice_nb < Q8DENSE_TILE_NB ? slice_nb : Q8DENSE_TILE_NB;
    uint4 * s_xq = smem;
    float * s_xd = (float *) (s_xq + smem_nb * 2);

    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        acc[r] = 0.0f;
    }

    for (int off_b = 0; off_b < slice_nb; off_b += Q8DENSE_TILE_NB) {
        const int tile_nb = (slice_nb - off_b) < Q8DENSE_TILE_NB ? (slice_nb - off_b) : Q8DENSE_TILE_NB;
        const int kb_cur  = kb_start + off_b;
        q8d_stage_x_smem<NW>(x + (int64_t) kb_cur * QK8_0, s_xq, s_xd, tile_nb, tid);
        __syncthreads();

        if (active) {
            q8d_warp_accum_tile<RW>(
                base_row, row1_off, (int64_t) kb_cur * (int64_t) sizeof(block_q8_0),
                s_xq, s_xd, tile_nb, lc, lane, l2_pol, acc);
        }

        if (off_b + Q8DENSE_TILE_NB < slice_nb) {
            __syncthreads();
        }
    }

    if (active) {
        float out_val = 0.0f;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float s = warp_reduce_sum<32>(acc[r]);
            if (lane == r) {
                out_val = s;
            }
        }
        if (lane < RW && row0 + lane < nrows) {
            partials[(size_t) split_idx * (size_t) nrows + (size_t) (row0 + lane)] = out_val;
        }
    }
#else
    GGML_UNUSED_VARS(vx, x, partials, nb, nrows, split_k);
    NO_DEVICE_CODE;
#endif
}

// Phase 2: stream-ordered deterministic reduction over split_k partials (0..split_k-1).
static __global__ void __launch_bounds__(256) k_q8dense_splitk_reduce(
        const float * __restrict__ partials,
        float       * __restrict__ dst,
        const int                  nrows,
        const int                  split_k) {
    const int row = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (row >= nrows) {
        return;
    }
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += partials[(size_t) s * (size_t) nrows + (size_t) row];
    }
    dst[row] = sum;
}

static size_t q8d_smem_bytes(const int max_slice_nb) {
    const int n = std::min(max_slice_nb, Q8DENSE_TILE_NB);
    // s_xq: 2*n uint4 (32*n bytes), s_xd: n floats (4*n bytes), padded to 16 B.
    const size_t raw = (size_t) n * (2u * sizeof(uint4) + sizeof(float));
    return (raw + 15u) & ~size_t(15u);
}

static void q8d_log_engaged_once(const int device, const int nsm) {
    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("ENGAGED LLAMA_NANO_Q8MV: batch-1 Q8_0 x q8_1 dense mat-vec active (dev=%d, SMs=%d, 16B LDG.128 + SMEM q8_1 + dp4a)\n",
            device, nsm);
    }
}

struct q8d_sk_plan {
    int split_k;
    int nw;
    int max_slice_nb;
};

static q8d_sk_plan q8d_choose_splitk(const int nrows, const int nb, const int nsm, const bool allow_split_k) {
    q8d_sk_plan p{1, 4, nb};
    if (!allow_split_k || nb < 32 || nrows <= 0 || nsm <= 0) {
        return p;
    }
    const int max_sk = std::min(Q8DENSE_SK_MAX_SPLITS, nb / 16);
    if (max_sk < 2) {
        return p;
    }

    int sk = 1;
    int nw = 4;
    const int64_t target_rows = 24LL * (int64_t) nsm;
    if ((int64_t) nrows < target_rows) {
        const int64_t need = (target_rows + (int64_t) nrows - 1LL) / (int64_t) nrows;
        sk = (int) std::min<int64_t>((int64_t) max_sk, std::max<int64_t>(2LL, need));
        nw = (nrows <= 1024) ? 2 : 4;
    } else if (nb > Q8DENSE_TILE_NB && nrows <= 4096) {
        const int64_t need = ((int64_t) nb + 95LL) / 96LL;
        sk = (int) std::min<int64_t>((int64_t) max_sk, std::max<int64_t>(2LL, need));
        nw = 4;
    }

    if (sk <= 1) {
        return p;
    }

    const int64_t n_c8     = (int64_t) nb >> 3;
    const int64_t max_c8_s = (n_c8 + (int64_t) sk - 1LL) / (int64_t) sk;
    p.split_k      = sk;
    p.nw           = nw;
    p.max_slice_nb = (int) (max_c8_s << 3);
    return p;
}

static bool q8d_launch_cta_sk(
        const char * vx, const float * x, float * dst,
        const int nb, const int nrows, const int nsm, cudaStream_t stream) {
    if (nrows <= 0 || nsm <= 0 || (int64_t) nrows >= 24LL * (int64_t) nsm || nb < 16) {
        return false;
    }
    const size_t smem = q8d_smem_bytes(nb);
    if (nrows <= 384 && nb >= 64) {
        const uint32_t grid = (uint32_t) nrows;
        k_q8dense_cta_sk<8, 1><<<grid, 256, smem, stream>>>(vx, x, dst, nb, nrows);
    } else if (nrows <= 1024) {
        const uint32_t grid = (uint32_t) nrows;
        k_q8dense_cta_sk<4, 1><<<grid, 128, smem, stream>>>(vx, x, dst, nb, nrows);
    } else {
        const uint32_t grid = (uint32_t) (((uint64_t) nrows + 1ull) / 2ull);
        k_q8dense_cta_sk<4, 2><<<grid, 128, smem, stream>>>(vx, x, dst, nb, nrows);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void q8d_launch_splitk_2pass(
        const char * vx, const float * x, float * dst, float * partials,
        const int nb, const int nrows, const q8d_sk_plan & sk, cudaStream_t stream) {
    const uint32_t row_groups = (uint32_t) (((uint64_t) nrows + (uint64_t) sk.nw - 1ull) / (uint64_t) sk.nw);
    const dim3 grid(row_groups, (uint32_t) sk.split_k, 1u);
    const size_t smem = q8d_smem_bytes(sk.max_slice_nb);
    if (sk.nw == 2) {
        k_q8dense_splitk_part<2, 1><<<grid, 64, smem, stream>>>(vx, x, partials, nb, nrows, sk.split_k);
    } else {
        k_q8dense_splitk_part<4, 1><<<grid, 128, smem, stream>>>(vx, x, partials, nb, nrows, sk.split_k);
    }
    CUDA_CHECK(cudaGetLastError());
    const uint32_t red_grid = (uint32_t) (((uint64_t) nrows + 255ull) / 256ull);
    k_q8dense_splitk_reduce<<<red_grid, 256, 0, stream>>>(partials, dst, nrows, sk.split_k);
    CUDA_CHECK(cudaGetLastError());
}

template <int NW, int RW>
static bool q8d_launch_group_nonpers(q8d_group_args & a, const int nb, cudaStream_t stream) {
    constexpr uint64_t rpb = (uint64_t) (NW * RW);
    uint64_t blk64 = 0;
    for (int k = 0; k < a.n; ++k) {
        const uint64_t add = ((uint64_t) a.nrows[k] + rpb - 1ull) / rpb;
        if (blk64 > (uint64_t) UINT32_MAX - add) {
            return false;
        }
        blk64 += add;
        a.blk_end[k] = (uint32_t) blk64;
    }
    if (blk64 == 0) {
        return false;
    }
    const size_t smem = q8d_smem_bytes(nb);
    k_q8dense_single<NW, RW, false><<<(uint32_t) blk64, 32 * NW, smem, stream>>>(a, nb, (uint32_t) blk64);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static std::atomic<int> g_q8d_pers_blks[GGML_CUDA_MAX_DEVICES][Q8DENSE_TILE_NB / 8 + 1];

// Query and cache resident persistent-head CTAs/SM with the real dynamic SMEM requirement.
// Never queries CUDA occupancy while the stream is capturing a CUDA graph.
// Encodes cache entries via ggml_nano_q8mv_occ_encode: >0 = genuine occupancy measurement,
// <0 = cached fallback after query failure (decoded to abs() at runtime, rejected by qualification).
static int q8d_persistent_blocks_per_sm(
        const int device, const int nb, const size_t smem, cudaStream_t stream) {
    const int slot = nb >> 3;
    const bool cacheable = device >= 0 && device < GGML_CUDA_MAX_DEVICES &&
                           slot >= 1 && slot <= (Q8DENSE_TILE_NB >> 3);
    if (cacheable) {
        const int cached = g_q8d_pers_blks[device][slot].load(std::memory_order_acquire);
        if (cached != 0) {
            return ggml_nano_q8mv_occ_decode(cached);
        }
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return 8; // conservative single-wave floor until an eager call caches real occupancy
    }

    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device) {
        (void) cudaGetLastError();
        return 8;
    }

    int active_blks = 0;
    const bool measured = (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blks, k_q8dense_single<4, 2, true>, 128, smem) == cudaSuccess && active_blks > 0);
    if (!measured) {
        (void) cudaGetLastError();
        active_blks = 8;
    }

    if (cacheable) {
        g_q8d_pers_blks[device][slot].store(
            ggml_nano_q8mv_occ_encode(active_blks, measured), std::memory_order_release);
    }
    return active_blks;
}

static bool q8d_launch_single_or_group_non_sk(
        q8d_group_args & a, const int nb, const int64_t total_rows, const int device, const int nsm,
        cudaStream_t stream, ggml_backend_cuda_context * ctx_stats) {
    // Tall single matrix (e.g. output.weight 262,144 x 3,072): persistent grid quantizes x ONCE per CTA.
    if (a.n == 1 && total_rows > 65536 && nb <= Q8DENSE_TILE_NB) {
        constexpr int NW = 4;
        constexpr int RW = 2;
        const uint64_t tiles64 = ((uint64_t) a.nrows[0] + (uint64_t) (NW * RW) - 1ull) / (uint64_t) (NW * RW);
        if (tiles64 == 0 || tiles64 > (uint64_t) UINT32_MAX) {
            return false;
        }
        const size_t   smem        = q8d_smem_bytes(nb);
        const int      active_blks = q8d_persistent_blocks_per_sm(device, nb, smem, stream);
        const uint64_t resident64  = std::max<uint64_t>(1ull, (uint64_t) active_blks * (uint64_t) std::max(1, nsm));
        const uint32_t total_tiles = (uint32_t) tiles64;
        const uint32_t grid        = (uint32_t) std::min<uint64_t>(tiles64, std::min<uint64_t>(resident64, (uint64_t) UINT32_MAX));
        a.blk_end[0] = total_tiles;
        k_q8dense_single<NW, RW, true><<<grid, 32 * NW, smem, stream>>>(a, nb, total_tiles);
        CUDA_CHECK(cudaGetLastError());
        if (ctx_stats != nullptr) {
            ctx_stats->fusion_stats.nano_q8mv_persistent++;
        }
        return true;
    }

    // Choose rows-per-warp (RW=1 for <=3584, RW=2 for >3584; RW=4 dropped to guarantee 0 spills
    // and avoid a 1.17-wave 768-CTA tail on 12,288 rows on 82-SM sm_86).
    if (total_rows <= 3584) {
        return q8d_launch_group_nonpers<4, 1>(a, nb, stream);
    }
    return q8d_launch_group_nonpers<4, 2>(a, nb, stream);
}

static bool q8d_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool q8d_src1_dst_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (dst->ne[0] != src0->ne[1] || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src1->data != nullptr && ((uintptr_t) src1->data % 16u) != 0u) {
        return false;
    }
    if (dst->data != nullptr && ((uintptr_t) dst->data % alignof(float)) != 0u) {
        return false;
    }
    return true;
}

} // namespace

bool ggml_cuda_q8dense_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        bool                force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || !ggml_cuda_q8dense_device_ok_id(ctx.device)) {
        return false;
    }
    if (!ggml_cuda_q8dense_weight_ok(src0, dst) || !q8d_src1_dst_ok(src0, src1, dst)) {
        return false;
    }
    if (src0->data == nullptr || src1->data == nullptr || dst->data == nullptr ||
            q8d_ranges_overlap(dst, src1)) {
        return false;
    }

    const int nsm   = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb    = (int) (src0->ne[0] / QK8_0);
    const int nrows = (int) src0->ne[1];
    cudaStream_t stream = ctx.stream();

    q8d_log_engaged_once(ctx.device, nsm);

    // Opt-in 2-kernel stream-ordered cross-CTA split-K (LLAMA_NANO_Q8MV_SPLITK=1, default OFF).
    // Disabled under borrowed scratch (MTP scratch pool is not sized for split-K partials).
    const bool allow_sk = ggml_cuda_q8dense_splitk_enabled() && !ctx.scratch_borrowed;
    const q8d_sk_plan sk = q8d_choose_splitk(nrows, nb, nsm, allow_sk);

    if (sk.split_k > 1) {
        ggml_cuda_pool_alloc<float> partials(ctx.pool(), (size_t) sk.split_k * (size_t) nrows);
        q8d_launch_splitk_2pass(
            (const char *) src0->data, (const float *) src1->data, (float *) dst->data,
            partials.get(), nb, nrows, sk, stream);
        ctx.fusion_stats.nano_q8mv_splitk++;
        ctx.fusion_stats.nano_q8mv_single++;
        return true;
    }

    // Default small-M path: single-launch intra-CTA multi-warp split-K (zero atomics, zero global scratch).
    if (q8d_launch_cta_sk((const char *) src0->data, (const float *) src1->data, (float *) dst->data, nb, nrows, nsm, stream)) {
        ctx.fusion_stats.nano_q8mv_cta_sk++;
        ctx.fusion_stats.nano_q8mv_single++;
        return true;
    }

    q8d_group_args a{};
    a.n        = 1;
    a.vx[0]    = (const char *) src0->data;
    a.x[0]     = (const float *) src1->data;
    a.dst[0]   = (float *) dst->data;
    a.nrows[0] = nrows;

    if (!q8d_launch_single_or_group_non_sk(a, nb, nrows, ctx.device, nsm, stream, &ctx)) {
        return false;
    }
    ctx.fusion_stats.nano_q8mv_single++;
    return true;
}

bool ggml_cuda_q8dense_group(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const       * dsts,
        int                         n,
        bool                        check_only,
        bool                        force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || n < 1 || n > Q8DENSE_MAX_GROUP ||
            !ggml_cuda_q8dense_device_ok_id(ctx.device) || dsts == nullptr || dsts[0] == nullptr) {
        return false;
    }
    if (n == 1) {
        const ggml_tensor * w = dsts[0]->src[0];
        const ggml_tensor * x = dsts[0]->src[1];
        if (!ggml_cuda_q8dense_weight_ok(w, dsts[0]) || !q8d_src1_dst_ok(w, x, dsts[0])) {
            return false;
        }
        if (check_only) {
            return true;
        }
        return ggml_cuda_q8dense_mul_mat(ctx, w, x, dsts[0], force_enable);
    }

    const int64_t K = dsts[0]->src[0]->ne[0];
    int64_t total_rows = 0;
    for (int k = 0; k < n; ++k) {
        if (dsts[k] == nullptr) {
            return false;
        }
        const ggml_tensor * w = dsts[k]->src[0];
        const ggml_tensor * x = dsts[k]->src[1];
        if (!ggml_cuda_q8dense_weight_ok(w, dsts[k]) || w->ne[0] != K || !q8d_src1_dst_ok(w, x, dsts[k])) {
            return false;
        }
        if (!check_only && (w->data == nullptr || x->data == nullptr || dsts[k]->data == nullptr)) {
            return false;
        }
        total_rows += w->ne[1];
    }
    for (int k = 0; k < n; ++k) {
        for (int l = 0; l < n; ++l) {
            if (q8d_ranges_overlap(dsts[k], dsts[l]->src[1]) ||
                    (k != l && q8d_ranges_overlap(dsts[k], dsts[l]))) {
                return false;
            }
        }
    }
    if (check_only) {
        return true;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb  = (int) (K / QK8_0);
    q8d_log_engaged_once(ctx.device, nsm);

    q8d_group_args a{};
    a.n = n;
    for (int k = 0; k < n; ++k) {
        a.vx[k]    = (const char *) dsts[k]->src[0]->data;
        a.x[k]     = (const float *) dsts[k]->src[1]->data;
        a.dst[k]   = (float *) dsts[k]->data;
        a.nrows[k] = (int) dsts[k]->src[0]->ne[1];
    }
    if (!q8d_launch_single_or_group_non_sk(a, nb, total_rows, ctx.device, nsm, ctx.stream(), &ctx)) {
        return false;
    }
    ctx.fusion_stats.nano_q8mv_group++;
    return true;
}

bool ggml_cuda_q8dense_concat3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w0,
        const ggml_tensor * w1,
        const ggml_tensor * w2,
        const ggml_tensor * src1,
        ggml_tensor       * dst,
        bool                force_enable) {
    if ((!force_enable && !ggml_cuda_q8dense_enabled()) || !ggml_cuda_q8dense_device_ok_id(ctx.device)) {
        return false;
    }
    if (!ggml_cuda_q8dense_weight_ok(w0) ||
            !ggml_cuda_q8dense_weight_ok(w1) ||
            !ggml_cuda_q8dense_weight_ok(w2)) {
        return false;
    }
    if (src1 == nullptr || dst == nullptr ||
            ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    if (w0->ne[0] != K || w1->ne[0] != K || w2->ne[0] != K) {
        return false;
    }
    const int64_t total_rows = w0->ne[1] + w1->ne[1] + w2->ne[1];
    if (dst->ne[0] != total_rows) {
        return false;
    }
    if (w0->data == nullptr || w1->data == nullptr || w2->data == nullptr ||
            src1->data == nullptr || dst->data == nullptr ||
            ((uintptr_t) src1->data % 16u) != 0u ||
            ((uintptr_t) dst->data % alignof(float)) != 0u ||
            q8d_ranges_overlap(dst, src1)) {
        return false;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int nb  = (int) (K / QK8_0);
    q8d_log_engaged_once(ctx.device, nsm);

    float * dst_f = (float *) dst->data;
    q8d_group_args a{};
    a.n        = 3;
    a.vx[0]    = (const char *) w0->data;
    a.vx[1]    = (const char *) w1->data;
    a.vx[2]    = (const char *) w2->data;
    a.x[0]     = (const float *) src1->data;
    a.x[1]     = (const float *) src1->data;
    a.x[2]     = (const float *) src1->data;
    a.dst[0]   = dst_f;
    a.dst[1]   = dst_f + w0->ne[1];
    a.dst[2]   = dst_f + w0->ne[1] + w1->ne[1];
    a.nrows[0] = (int) w0->ne[1];
    a.nrows[1] = (int) w1->ne[1];
    a.nrows[2] = (int) w2->ne[1];

    if (!q8d_launch_single_or_group_non_sk(a, nb, total_rows, ctx.device, nsm, ctx.stream(), &ctx)) {
        return false;
    }
    ctx.fusion_stats.nano_q8mv_concat3++;
    return true;
}

bool ggml_cuda_q8dense_launch_raw(
        const void  * vx,
        const float * x,
        float       * dst,
        float       * partials,
        size_t        partials_floats,
        int64_t       K,
        int64_t       M,
        int           device,
        bool          allow_split_k,
        cudaStream_t  stream) {
    if (!ggml_cuda_q8dense_device_ok_id(device) || !vx || !x || !dst) {
        return false;
    }
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || M <= 0 || M > (int64_t) (INT_MAX - 64)) {
        return false;
    }
    if (((uintptr_t) vx % 16u) != 0u || ((uintptr_t) x % 16u) != 0u ||
            ((uintptr_t) dst % alignof(float)) != 0u ||
            (partials != nullptr && ((uintptr_t) partials % alignof(float)) != 0u)) {
        return false;
    }

    const int nsm   = ggml_cuda_info().devices[device].nsm;
    const int nb    = (int) (K / QK8_0);
    const int nrows = (int) M;

    const bool use_2pass = allow_split_k && ggml_cuda_q8dense_splitk_enabled() && partials != nullptr;
    const q8d_sk_plan sk = q8d_choose_splitk(nrows, nb, nsm, use_2pass);
    if (sk.split_k > 1 && (uint64_t) sk.split_k * (uint64_t) nrows <= (uint64_t) partials_floats) {
        q8d_launch_splitk_2pass((const char *) vx, x, dst, partials, nb, nrows, sk, stream);
        return true;
    }
    if (q8d_launch_cta_sk((const char *) vx, x, dst, nb, nrows, nsm, stream)) {
        return true;
    }

    q8d_group_args a{};
    a.n        = 1;
    a.vx[0]    = (const char *) vx;
    a.x[0]     = x;
    a.dst[0]   = dst;
    a.nrows[0] = nrows;
    return q8d_launch_single_or_group_non_sk(a, nb, nrows, device, nsm, stream, nullptr);
}

bool ggml_cuda_q8dense_launch_group_raw(
        const void * const * vx,
        const float        * x,
        float * const      * dst,
        const int64_t      * nrows,
        int                  n,
        int64_t              K,
        int                  device,
        cudaStream_t         stream) {
    if (!ggml_cuda_q8dense_device_ok_id(device) || n < 1 || n > Q8DENSE_MAX_GROUP || !vx || !x || !dst || !nrows) {
        return false;
    }
    if (K < 256 || (K % 256) != 0 || K > (int64_t) INT_MAX || ((uintptr_t) x % 16u) != 0u) {
        return false;
    }

    q8d_group_args a{};
    a.n = n;
    int64_t total_rows = 0;
    for (int k = 0; k < n; ++k) {
        if (!vx[k] || !dst[k] || nrows[k] <= 0 || nrows[k] > (int64_t) (INT_MAX - 64) ||
                ((uintptr_t) vx[k] % 16u) != 0u || ((uintptr_t) dst[k] % alignof(float)) != 0u) {
            return false;
        }
        a.vx[k]    = (const char *) vx[k];
        a.x[k]     = x;
        a.dst[k]   = dst[k];
        a.nrows[k] = (int) nrows[k];
        total_rows += nrows[k];
    }

    const int nsm = ggml_cuda_info().devices[device].nsm;
    const int nb  = (int) (K / QK8_0);
    return q8d_launch_single_or_group_non_sk(a, nb, total_rows, device, nsm, stream, nullptr);
}

bool ggml_cuda_q8dense_test_cold_vs_warm_and_align(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * x,
        ggml_tensor               * dst_cold,
        ggml_tensor               * dst_warm,
        bool                        run_launches,
        int                       * out_warm_blks,
        bool                      * out_occ_measured,
        float                     * out_odd_17) {
    if (out_warm_blks) {
        *out_warm_blks = 0;
    }
    if (out_occ_measured) {
        *out_occ_measured = false;
    }
    if (!ggml_cuda_q8dense_device_ok_id(ctx.device) || !w || !x || !dst_cold || !dst_warm ||
            !w->data || !x->data || !dst_cold->data || !dst_warm->data) {
        return false;
    }
    const int64_t K  = w->ne[0];
    const int64_t M  = w->ne[1];
    const int     nb = (int) (K / QK8_0);
    if (K < 256 || (K % 256) != 0 || M <= 65536 || nb > Q8DENSE_TILE_NB) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    // 1) Raw alignment contract: misaligned dst (+2 B), misaligned partials (+2 B), and misaligned group dst (+2 B)
    //    must all return false before launching any kernel.
    auto * dst_bad  = (float *) ((uintptr_t) dst_cold->data + 2u);
    auto * part_bad = (float *) ((uintptr_t) dst_warm->data + 2u);
    if (ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, dst_bad, nullptr, 0, K, 16, ctx.device, false, stream)) {
        return false;
    }
    if (ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_cold->data, part_bad, 1024, K, 16, ctx.device, false, stream)) {
        return false;
    }
    const void *  vxs[1]      = { w->data };
    float *       dsts_bad[1] = { dst_bad };
    const int64_t nrows1[1]   = { 16 };
    if (ggml_cuda_q8dense_launch_group_raw(vxs, (const float *) x->data, dsts_bad, nrows1, 1, K, ctx.device, stream)) {
        return false;
    }
    if (!run_launches) {
        return true;
    }

    // 2) Odd-row (+4 B = alignof(float)) offset remains legal for scalar FP32 stores:
    //    verify boundary sentinels, finiteness, and byte-exact parity vs an aligned M=17 launch BEFORE erasing.
    const float guard_lo = -12345.25f;
    const float guard_hi =  54321.75f;
    float h_guard[19];
    h_guard[0]  = guard_lo;
    h_guard[18] = guard_hi;
    for (int r = 1; r <= 17; ++r) {
        h_guard[r] = std::numeric_limits<float>::quiet_NaN();
    }
    if (cudaMemcpyAsync(dst_cold->data, h_guard, sizeof(h_guard), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemsetAsync(dst_warm->data, 0xFF, 17u * sizeof(float), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_cold->data + 1, nullptr, 0, K, 17, ctx.device, false, stream)) {
        return false;
    }
    if (!ggml_cuda_q8dense_launch_raw(w->data, (const float *) x->data, (float *) dst_warm->data, nullptr, 0, K, 17, ctx.device, false, stream)) {
        return false;
    }
    float h_odd[19] = {};
    float h_aln[17] = {};
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(h_odd, dst_cold->data, sizeof(h_odd), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_aln, dst_warm->data, sizeof(h_aln), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (memcmp(&h_odd[0], &guard_lo, sizeof(float)) != 0 ||
            memcmp(&h_odd[18], &guard_hi, sizeof(float)) != 0 ||
            memcmp(h_odd + 1, h_aln, 17u * sizeof(float)) != 0) {
        return false;
    }
    for (int r = 0; r < 17; ++r) {
        if (!std::isfinite(h_odd[1 + r])) {
            return false;
        }
    }
    if (out_odd_17 != nullptr) {
        memcpy(out_odd_17, h_odd + 1, 17u * sizeof(float));
    }

    if (cudaMemsetAsync(dst_cold->data, 0xFF, ggml_nbytes(dst_cold), stream) != cudaSuccess ||
            cudaMemsetAsync(dst_warm->data, 0xFF, ggml_nbytes(dst_warm), stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    // 3) Clear cached persistent occupancy, capture cold persistent launch inside a CUDA graph
    //    (taking the 8-CTA/SM capture fallback without querying occupancy or populating cache),
    //    then replay into dst_cold.
    const int slot = nb >> 3;
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES || slot < 1 || slot > (Q8DENSE_TILE_NB >> 3)) {
        return false;
    }
    g_q8d_pers_blks[ctx.device][slot].store(0, std::memory_order_release);

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool        cold_ok   = ggml_cuda_q8dense_mul_mat(ctx, w, x, dst_cold, /*force_enable=*/true);
    const cudaError_t end_err   = cudaStreamEndCapture(stream, &graph);
    const int         cold_blks = g_q8d_pers_blks[ctx.device][slot].load(std::memory_order_acquire);
    if (!cold_ok || end_err != cudaSuccess || graph == nullptr || cold_blks != 0) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t launch_err = cudaGraphLaunch(exec, stream);
    const cudaError_t sync_cold  = cudaStreamSynchronize(stream);
    cudaGraphExecDestroy(exec);
    if (launch_err != cudaSuccess || sync_cold != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    // 4) Eager launch outside graph capture warms cudaOccupancyMaxActiveBlocksPerMultiprocessor into dst_warm.
    //    Require a genuinely measured occupancy result (warm_raw > 0); cached fallback (< 0) fails qualification.
    const bool        warm_ok      = ggml_cuda_q8dense_mul_mat(ctx, w, x, dst_warm, /*force_enable=*/true);
    const cudaError_t sync_warm    = cudaStreamSynchronize(stream);
    const int         warm_raw     = g_q8d_pers_blks[ctx.device][slot].load(std::memory_order_acquire);
    const bool        occ_measured = ggml_nano_q8mv_occ_is_measured(warm_raw);
    if (out_warm_blks) {
        *out_warm_blks = ggml_nano_q8mv_occ_decode(warm_raw);
    }
    if (out_occ_measured) {
        *out_occ_measured = occ_measured;
    }
    if (!warm_ok || sync_warm != cudaSuccess || !occ_measured) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

#else

bool ggml_cuda_q8dense_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

bool ggml_cuda_q8dense_group(ggml_backend_cuda_context &, ggml_tensor * const *, int, bool, bool) {
    return false;
}

bool ggml_cuda_q8dense_concat3(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

bool ggml_cuda_q8dense_launch_raw(const void *, const float *, float *, float *, size_t, int64_t, int64_t, int, bool, cudaStream_t) {
    return false;
}

bool ggml_cuda_q8dense_launch_group_raw(const void * const *, const float *, float * const *, const int64_t *, int, int64_t, int, cudaStream_t) {
    return false;
}

bool ggml_cuda_q8dense_test_cold_vs_warm_and_align(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *, bool, int *, bool *, float *) {
    return false;
}

#endif
