// =================================================================================================
// GGML_TYPE_AIF25_V3 (SPAN=256, 2.5625 bpw) & GGML_TYPE_AIF25_V3_128 (SPAN=128, 2.6250 bpw)
// Zero-SMEM, Zero-Table Packed 4-Way SIMD Irwin-Hall (IH3-4b) — Standalone NVIDIA Ampere (SM >= 8.0)
// v2 Polish:
//   - Unified bank-conflict-free transposed X_q8 layout (2x LDG.128 decode, LDS.64 BN16/32/64, 0-bc LDS.128 coop128)
//   - 11-op IH3 quad decoder using single LOP3 0xA8 + single IADD3 (-16 INT32 ops/chunk!)
//   - Union SMEM + zero-memset/zero-atomic WARPS=8/16 dense T=1..8 for M <= 6144
//   - Single-read multi-window MoE ballot dedup (T=2..5) + tile_imma at T=6..64
//   - Cooperative 8-warp BM=64 x BN=128 prefill (0.5x decode/warp, 43.0 KiB SMEM, 2 CTAs/SM = 16w/SM!)
// =================================================================================================

#include "aif25v3.cuh"
#include "aif25-fast-dense.cuh"
#include "aif-v3-igemm.cuh"
#include "../ggml-nano-mmid2.h"
#include "nano-aif25-fast.cuh"
#include "q4fast-v10-moe.cuh"
#include "pf-wave1-cache.cuh"
#include "common.cuh"
#include "ampere-opt.cuh"
#include "amp-aif25.cuh"
#include "ggml-aif25v3.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

static constexpr int AIF25V3_NUM_FIRES = 13;

static std::atomic<uint64_t> g_aif25v3_fire[AIF25V3_NUM_FIRES] = {
    {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
};

static inline bool aif25v3_env_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return default_on;
    }
    return std::atoi(v) != 0;
}

static inline bool aif25v3_verify_fast_on() {
    static const bool on = aif25v3_env_on("GGML_CUDA_AIF25_VERIFY_FAST", true);
    return on;
}

static inline bool aif25v3_prep_cache_on() {
    static const bool on =
        aif25v3_env_on("LLAMA_KAIFUSE", true) &&
        aif25v3_env_on("GGML_CUDA_AI_PREP_CACHE", true);
    return on;
}

} // namespace

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_aif25_v3_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_op_mul_mat_aif25_v3(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIF25_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_id_aif25_v3(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIF25_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_aif25_v3_id_needs_sync(int, enum ggml_type) {
    return false;
}

bool ggml_cuda_aif25_v3_dense_glu_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

size_t ggml_cuda_moe_aif25_v3_act_bytes(int64_t, int64_t) {
    return 0;
}

void ggml_cuda_moe_aif25_v3_quantize(ggml_type, const float *, int64_t, int64_t, char *, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIF25_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_moe_aif25_v3_table_supported(ggml_type, int64_t, int64_t, int64_t, int) {
    return false;
}

bool ggml_cuda_moe_aif25_v3_table_mmv(
        const void * const *, ggml_type, const char *, const int32_t *,
        float *, int64_t, int64_t, int64_t, int64_t, int64_t,
        int64_t, int, const uint8_t *, int, cudaStream_t,
        const void * const *, float *, const uint8_t *) {
    return false;
}

bool ggml_cuda_moe_aif25_v3_slot_mmv(
        const void *, ggml_type, const char *, const int32_t *,
        const int32_t *, float *, int64_t, int64_t, int64_t,
        int, int, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

namespace aif25v3 {

static constexpr uint32_t AIF_MUL  = 0x87D8D12Du; // IH3-4b p[31:8], 46 unsigned levels [0..45], bias -22.5
static constexpr float    NEG_BIAS = -22.5f;
static constexpr int      CH_BYTES = 640;         // 16 rows x 40 B = 40 x 16 B
static constexpr int      SC_BYTES = 32;          // 16 x FP16

template <int SPAN> constexpr __host__ __device__ int chunks_per_span() { return SPAN / 128; }
template <int SPAN> constexpr __host__ __device__ int span_bytes()      { return SC_BYTES + chunks_per_span<SPAN>() * CH_BYTES; }

__constant__ static const uint32_t c_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

struct MoeTile {
    int32_t eid;   // < 0 means invalid/skipped route bucket (zero outputs)
    int32_t start; // index into sorted_xrow / sorted_yoff
    int32_t count; // number of routes in this tile
};

static constexpr int AIF25_GLU_SWIGLU       = 0;
static constexpr int AIF25_GLU_GEGLU        = 1;
static constexpr int AIF25_GLU_SWIGLU_OAI   = 2;
static constexpr int AIF25_GLU_SWIGLU_CLAMP = 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t turbo_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// a | (b & c) : LOP3 truth table 0xF8
static __device__ __forceinline__ uint32_t lop3_or_and_bc(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ void warpsync_all() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

static __device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ uint2 lds_u64(uint32_t addr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
    return v;
}

// Unpredicated cp.async: ZERO src_size=0 ZFILL bugs! Always guard with if (in_bounds).
static __device__ __forceinline__ void cp_async_ca16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void cp_async_cg16_ef(uint32_t sm_addr, const void * src_gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(sm_addr), "l"(src_gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(src_gmem), "l"(policy) : "memory");
#endif
}

template <bool EF>
static __device__ __forceinline__ void aif25v3_cp_chunk640(
        uint32_t sm_cp0, uint32_t sm_cp1, const uint8_t * pp, int lane, bool is_lane8,
        uint64_t l2_pol, bool ef256) {
    if constexpr (EF) {
        // Main pass: 32 lanes x 16 B = 512 B contiguous (>=256 B). Tail pass: 8 lanes x 16 B = 128 B (<256 B).
        if (ef256) {
            amp_cp_async_cg16_ef256_u32(sm_cp0, pp + lane * 16, l2_pol);
        } else {
            amp_cp_async_cg16_ef_u32(sm_cp0, pp + lane * 16, l2_pol);
        }
        if (is_lane8) {
            amp_cp_async_cg16_ef_u32(sm_cp1, pp + 512 + lane * 16, l2_pol);
        }
    } else {
        (void) l2_pol; (void) ef256;
        cp_async_ca16(sm_cp0, pp + lane * 16);
        if (is_lane8) cp_async_ca16(sm_cp1, pp + 512 + lane * 16);
    }
}

static __device__ __forceinline__ float eval_glu_rt(int glu_tag, float gate, float up, float alpha, float limit) {
    if (glu_tag == AIF25_GLU_SWIGLU) {
        return up * (gate / (1.0f + expf(-gate)));
    } else if (glu_tag == AIF25_GLU_GEGLU) {
        constexpr float GELU_COEF_A    = 0.044715f;
        constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        return up * (0.5f * gate * (1.0f + tanhf(SQRT_2_OVER_PI * gate * (1.0f + GELU_COEF_A * gate * gate))));
    } else if (glu_tag == AIF25_GLU_SWIGLU_OAI) {
        const float x = fminf(gate, limit);
        const float g = fmaxf(fminf(up, limit), -limit);
        return (x / (1.0f + expf(-x * alpha))) * (1.0f + g);
    } else {
        const float x = fminf(gate, limit);
        const float g = fmaxf(fminf(up, limit), -limit);
        return g * (x / (1.0f + expf(-x)));
    }
}

// Predicated zero-fill strictly for in-bounds smem[slot].xq[tok][k16] on partial prefill tiles
static __device__ __forceinline__ void cp_async_cg16_zfill(uint32_t sm_addr, const void * src_gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm_addr), "l"(src_gmem), "r"(valid ? 16 : 0) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
        : "memory");
}

// Core 11-Op Zero-SMEM Register-Only Quad Decoder (2 Pairs s0, s1 -> 4 unsigned bytes in [0..45])
// Exact 11 SASS ops: 2 IMAD + 2 PRMT + 2 SHF + 4 LOP3 (using 0xF8 a|(b&c)) + 1 IADD3 (f0 + f1 + g)!
static __device__ __forceinline__ uint32_t decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF_MUL;
    const uint32_t p1 = s1 * AIF_MUL;
    const uint32_t X  = turbo_prmt(p0, p1, 0x6723u);
    const uint32_t B1 = turbo_prmt(p0, p1, 0x5511u);
    const uint32_t g0 = B1 & 0x000F000Fu;
    const uint32_t g  = lop3_or_and_bc(g0, B1 >> 4, 0x0F000F00u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    return f0 + f1 + g;
}

static __device__ __forceinline__ void decode_window_2q(uint32_t f, uint32_t & q01, uint32_t & q23) {
    const uint32_t s0 =  f        & 0xFFFFu;
    const uint32_t s1 = (f >>  5) & 0xFFFFu;
    const uint32_t s2 = (f >> 10) & 0xFFFFu;
    const uint32_t s3 = (f >> 15) & 0xFFFFu;
    q01 = decode_quad_ih3(s0, s1);
    q23 = decode_quad_ih3(s2, s3);
}

// Zero-Branch Span Stepper (constant pointer stride whenever WARPS % SC_N == 0!)
template <int SPAN, int WARPS>
struct SpanStepper {
    static constexpr int SC_N       = chunks_per_span<SPAN>();
    static constexpr int BLK_B      = span_bytes<SPAN>();
    static constexpr bool CONST_SUB = (WARPS % SC_N == 0);
    const uint8_t * blk_ptr;
    const uint8_t * pay_cur;
    int sub;

    __device__ __forceinline__ void init(const uint8_t * slab_base, int ch_start) {
        if constexpr (CONST_SUB) {
            const int sp_i = ch_start / SC_N;
            const int sub0 = ch_start % SC_N;
            blk_ptr = slab_base + (int64_t) sp_i * BLK_B;
            pay_cur = blk_ptr + SC_BYTES + sub0 * CH_BYTES;
            sub = 0;
        } else {
            blk_ptr = slab_base + (int64_t) (ch_start / SC_N) * BLK_B;
            sub = ch_start % SC_N;
            pay_cur = blk_ptr + SC_BYTES + sub * CH_BYTES;
        }
    }

    __device__ __forceinline__ const uint8_t * pay_ptr() const {
        if constexpr (CONST_SUB) return pay_cur;
        else return blk_ptr + SC_BYTES + sub * CH_BYTES;
    }

    __device__ __forceinline__ const half * sc_ptr() const {
        return reinterpret_cast<const half *>(blk_ptr);
    }

    __device__ __forceinline__ void advance() {
        if constexpr (CONST_SUB) {
            constexpr int64_t STEP_B = (int64_t) (WARPS / SC_N) * BLK_B;
            blk_ptr += STEP_B;
            pay_cur += STEP_B;
        } else {
            sub += WARPS;
#pragma unroll
            for (int k = 0; k < (WARPS + SC_N - 1) / SC_N; ++k) {
                if (sub >= SC_N) {
                    sub -= SC_N;
                    blk_ptr += BLK_B;
                }
            }
        }
    }
};

static __device__ __forceinline__ int8_t quant_i8_clamp(float v) {
    int q = __float2int_rn(v);
    q = max(-127, min(127, q));
    return (int8_t) q;
}

static __device__ __forceinline__ int32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int32_t) (
        ((uint32_t) (uint8_t) a) |
        ((uint32_t) (uint8_t) b << 8) |
        ((uint32_t) (uint8_t) c << 16) |
        ((uint32_t) (uint8_t) d << 24));
}

template <int RB, bool QPTX = false>
static __device__ __forceinline__ void warp_fwht(float * v, int lane) {
    static_assert(RB == 128 || RB == 256, "RB must be 128 or 256");
    constexpr int VPT = RB / 32;
#pragma unroll
    for (int i = 0; i < VPT; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i]     = a + b;
        v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < VPT; i += 4) {
        const float a0 = v[i],     b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i]     = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
    if constexpr (VPT == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = v[i], b = v[i + 4];
            v[i]     = a + b;
            v[i + 4] = a - b;
        }
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float sign = hi ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < VPT; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], mask);
            if constexpr (QPTX) {
                v[i] = amp_fwht_butterfly_fma(v[i], other, sign);
            } else {
                v[i] = other + (hi ? -v[i] : v[i]);
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// KERNEL 0: Fused H128/H256 WHT + Per-128 Q8_1 Prep in Unified Transposed (t, kg, h) Layout
//   1 warp/CTA spreads small-T (T=1..8) across 20-68 SMs; 100% coalesced within each 128 B line!
//   Every 128-B chunk stores t=0..3 contiguously (32 B/t: [kg=0 h=0,1 | kg=1 h=0,1 | kg=2 | kg=3])
//   enabling 2x LDG.128 in decode/MoE, LDS.64 in BN16/32/64, and 0-bc LDS.128 in Coop128!
// =================================================================================================
template <int RB, bool QPTX = false>
__global__ void __launch_bounds__(32, 16)
k_aif25v3_prep_q8_1(
        const float * __restrict__ X_f32,
        int8_t      * __restrict__ X_q8,
        float2      * __restrict__ X_ds,
        int K, int ne11, int ne12, int N_rows,
        int64_t s11, int64_t s12, int64_t s13) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int blk  = (int) blockIdx.x;
    const int nblk = K / RB;
    if (blk >= nblk) {
        return;
    }
    const int nch = K >> 7;
    for (int row = (int) blockIdx.y; row < N_rows; row += (int) gridDim.y) {
    const int i11 = row % ne11;
    const int rem = row / ne11;
    const int i12 = rem % ne12;
    const int i13 = rem / ne12;
    const float * xp = X_f32 + (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13 + (int64_t) blk * RB;
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);

    if constexpr (RB == 128) {
        const uint32_t sw = c_sign_bits[lane >> 3] >> ((lane & 7) * 4);
        const float4 f4 = aligned16
            ? __ldg((const float4 *) (xp + 4 * lane))
            : make_float4(__ldg(xp + 4 * lane + 0), __ldg(xp + 4 * lane + 1),
                          __ldg(xp + 4 * lane + 2), __ldg(xp + 4 * lane + 3));
        // an all-zero span (e.g. ReLU^2 output) quantizes to q = 0, d = s = 0 without the rotation
        if (__all_sync(0xffffffffu, ((__float_as_uint(f4.x) | __float_as_uint(f4.y) |
                                       __float_as_uint(f4.z) | __float_as_uint(f4.w)) << 1) == 0u)) {
            ((int32_t *) (X_q8 + (int64_t) row * K + (int64_t) blk * 128))[lane] = 0;
            if (lane == 0) {
                X_ds[(int64_t) row * nch + blk] = make_float2(0.0f, 0.0f);
            }
            continue;
        }
        float v[4];
        v[0] = (sw & 1u) ? -f4.x : f4.x;
        v[1] = (sw & 2u) ? -f4.y : f4.y;
        v[2] = (sw & 4u) ? -f4.z : f4.z;
        v[3] = (sw & 8u) ? -f4.w : f4.w;
        warp_fwht<128, QPTX>(v, lane);
        constexpr float norm = 0.08838834764831845f;
        v[0] *= norm; v[1] *= norm; v[2] *= norm; v[3] *= norm;

        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        if constexpr (QPTX) {
            amax = amp_warp_reduce_max_nonneg_f32(amax);
        } else {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            }
        }
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int32_t * dst_q = (int32_t *) (X_q8 + (int64_t) row * K + (int64_t) blk * 128);
        const int tw = ((lane & 3) << 3) | (lane >> 2);
        int32_t sum_q;
        if constexpr (QPTX) {
            const uint32_t packed = amp_q8_pack4_rn_clamp127(v[0], v[1], v[2], v[3], id);
            dst_q[tw] = (int32_t) packed;
            sum_q = amp_dp4a_sum_s8x4(packed);
        } else {
            const int8_t q0 = quant_i8_clamp(v[0] * id);
            const int8_t q1 = quant_i8_clamp(v[1] * id);
            const int8_t q2 = quant_i8_clamp(v[2] * id);
            const int8_t q3 = quant_i8_clamp(v[3] * id);
            dst_q[tw] = pack4_i8(q0, q1, q2, q3);
            sum_q = (int32_t) q0 + (int32_t) q1 + (int32_t) q2 + (int32_t) q3;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        }
        if (lane == 0) {
            X_ds[(int64_t) row * nch + blk] = make_float2(dx, (float) sum_q * dx);
        }
    } else {
        const uint32_t sw = c_sign_bits[lane >> 2] >> ((lane & 3) * 8);
        const float4 f4a = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 0))
            : make_float4(__ldg(xp + 8 * lane + 0), __ldg(xp + 8 * lane + 1),
                          __ldg(xp + 8 * lane + 2), __ldg(xp + 8 * lane + 3));
        const float4 f4b = aligned16
            ? __ldg((const float4 *) (xp + 8 * lane + 4))
            : make_float4(__ldg(xp + 8 * lane + 4), __ldg(xp + 8 * lane + 5),
                          __ldg(xp + 8 * lane + 6), __ldg(xp + 8 * lane + 7));
        if (__all_sync(0xffffffffu, ((__float_as_uint(f4a.x) | __float_as_uint(f4a.y) | __float_as_uint(f4a.z) |
                                       __float_as_uint(f4a.w) | __float_as_uint(f4b.x) | __float_as_uint(f4b.y) |
                                       __float_as_uint(f4b.z) | __float_as_uint(f4b.w)) << 1) == 0u)) {
            int2 * dst_z = (int2 *) (X_q8 + (int64_t) row * K + (int64_t) blk * 256);
            dst_z[lane] = make_int2(0, 0);
            if (lane < 2) {
                X_ds[(int64_t) row * nch + blk * 2 + lane] = make_float2(0.0f, 0.0f);
            }
            continue;
        }
        float v[8];
        v[0] = (sw &   1u) ? -f4a.x : f4a.x;
        v[1] = (sw &   2u) ? -f4a.y : f4a.y;
        v[2] = (sw &   4u) ? -f4a.z : f4a.z;
        v[3] = (sw &   8u) ? -f4a.w : f4a.w;
        v[4] = (sw &  16u) ? -f4b.x : f4b.x;
        v[5] = (sw &  32u) ? -f4b.y : f4b.y;
        v[6] = (sw &  64u) ? -f4b.z : f4b.z;
        v[7] = (sw & 128u) ? -f4b.w : f4b.w;
        warp_fwht<256, QPTX>(v, lane);
        constexpr float norm = 0.0625f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] *= norm;
        }

        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(v[i]));
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
        }
        const float dx = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const int ch = blk * 2 + (lane >> 4);
        const int kh = (lane & 15) >> 1;
        const int t0 = (lane & 1) << 1;
        int32_t * dst_ch = (int32_t *) (X_q8 + (int64_t) row * K + (int64_t) ch * 128);
        int32_t sum_q = 0;
        if constexpr (QPTX) {
            const uint32_t p0 = amp_q8_pack4_rn_clamp127(v[0], v[1], v[2], v[3], id);
            const uint32_t p1 = amp_q8_pack4_rn_clamp127(v[4], v[5], v[6], v[7], id);
            dst_ch[(t0 << 3) | kh]       = (int32_t) p0;
            dst_ch[((t0 | 1) << 3) | kh] = (int32_t) p1;
            sum_q = amp_dp4a_sum_s8x4(p0) + amp_dp4a_sum_s8x4(p1);
        } else {
            int8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = quant_i8_clamp(v[i] * id);
                sum_q += (int32_t) q[i];
            }
            dst_ch[(t0 << 3) | kh]       = pack4_i8(q[0], q[1], q[2], q[3]);
            dst_ch[((t0 | 1) << 3) | kh] = pack4_i8(q[4], q[5], q[6], q[7]);
        }

#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o, 16);
        }
        if ((lane & 15) == 0) {
            X_ds[(int64_t) row * nch + ch] = make_float2(dx, (float) sum_q * dx);
        }
    }
    } // for row
#else
    (void) X_f32; (void) X_q8; (void) X_ds; (void) K; (void) ne11; (void) ne12; (void) N_rows;
    (void) s11; (void) s12; (void) s13;
#endif
}

// =================================================================================================
// MoE Fast Single-CTA Shared-Memory Bucketizer (n_exp <= 1024: 1 launch, 0 memset, ~2 us!)
// =================================================================================================
static constexpr int MOE_SMEM_MAX_EXP = 1024;

__global__ void __launch_bounds__(256, 2)
k_aif25v3_moe_bucket_smem(
        const char * __restrict__ ids, int64_t ids_nb0, int64_t ids_nb1,
        int n_ids, int n_tok, int n_exp, int ne11, int tile_max,
        int64_t y_nb1, int64_t y_nb2,
        MoeTile * __restrict__ d_tiles,
        int32_t * __restrict__ d_ntiles,
        int32_t * __restrict__ sorted_xrow,
        int64_t * __restrict__ sorted_yoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int32_t s_cnt[MOE_SMEM_MAX_EXP + 1];
    __shared__ int32_t s_off[MOE_SMEM_MAX_EXP + 1];
    __shared__ int32_t s_cur[MOE_SMEM_MAX_EXP + 1];
    __shared__ int32_t s_toff[MOE_SMEM_MAX_EXP + 1];

    const int tid       = threadIdx.x;
    const int n_buckets = n_exp + 1;
    const int n_routes  = n_ids * n_tok;

    for (int b = tid; b < n_buckets; b += 256) {
        s_cnt[b] = 0;
    }
    __syncthreads();

    for (int r = tid; r < n_routes; r += 256) {
        const int s = r % n_ids;
        const int t = r / n_ids;
        const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
        const int bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
        atomicAdd(&s_cnt[bucket], 1);
    }
    __syncthreads();

    if (tid < 32) {
        int32_t run_off = 0;
        int32_t run_t   = 0;
        for (int base = 0; base < n_buckets; base += 32) {
            const int idx = base + tid;
            const int32_t c  = (idx < n_buckets) ? s_cnt[idx] : 0;
            const int32_t tc = (c > 0) ? ((c + tile_max - 1) / tile_max) : 0;
            int32_t inc_c = c;
            int32_t inc_t = tc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int32_t pc = __shfl_up_sync(0xffffffffu, inc_c, o);
                const int32_t pt = __shfl_up_sync(0xffffffffu, inc_t, o);
                if (tid >= o) {
                    inc_c += pc;
                    inc_t += pt;
                }
            }
            if (idx < n_buckets) {
                const int32_t exc_c = run_off + inc_c - c;
                const int32_t exc_t = run_t   + inc_t - tc;
                s_off[idx]  = exc_c;
                s_cur[idx]  = exc_c;
                s_toff[idx] = exc_t;
            }
            run_off += __shfl_sync(0xffffffffu, inc_c, 31);
            run_t   += __shfl_sync(0xffffffffu, inc_t, 31);
        }
        if (tid == 0) {
            *d_ntiles = run_t;
        }
    }
    __syncthreads();

    for (int b = tid; b < n_buckets; b += 256) {
        const int32_t c = s_cnt[b];
        if (c > 0) {
            const int32_t eid      = (b < n_exp) ? b : -1;
            const int32_t base_off = s_off[b];
            int32_t tpos           = s_toff[b];
            for (int32_t off = 0; off < c; off += tile_max) {
                const int32_t rem  = c - off;
                const int32_t take = (rem > tile_max) ? tile_max : rem;
                d_tiles[tpos++] = { eid, base_off + off, take };
            }
        }
    }

    for (int r = tid; r < n_routes; r += 256) {
        const int s = r % n_ids;
        const int t = r / n_ids;
        const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
        const int bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
        const int32_t pos = atomicAdd(&s_cur[bucket], 1);
        sorted_xrow[pos] = (s % ne11) + t * ne11;
        sorted_yoff[pos] = (int64_t) s * y_nb1 + (int64_t) t * y_nb2;
    }
#else
    (void) ids; (void) ids_nb0; (void) ids_nb1; (void) n_ids; (void) n_tok; (void) n_exp;
    (void) ne11; (void) tile_max; (void) y_nb1; (void) y_nb2;
    (void) d_tiles; (void) d_ntiles; (void) sorted_xrow; (void) sorted_yoff;
#endif
}

// Multi-CTA fallback bucketizer for n_exp > 1024
__global__ void k_aif25v3_moe_count(
        const char * __restrict__ ids, int64_t ids_nb0, int64_t ids_nb1,
        int n_ids, int n_tok, int n_exp, int32_t * __restrict__ counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int r = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_routes = n_ids * n_tok;
    if (r >= n_routes) return;
    const int s = r % n_ids;
    const int t = r / n_ids;
    const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
    const int bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
    atomicAdd(&counts[bucket], 1);
#else
    (void) ids; (void) ids_nb0; (void) ids_nb1; (void) n_ids; (void) n_tok; (void) n_exp; (void) counts;
#endif
}

__global__ void k_aif25v3_moe_prefix_tiles(
        const int32_t * __restrict__ counts,
        int32_t       * __restrict__ cursors,
        MoeTile       * __restrict__ tiles,
        int32_t       * __restrict__ ntiles_out,
        int n_exp, int tile_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t acc = 0, nt = 0;
    for (int b = 0; b <= n_exp; ++b) {
        const int32_t cnt = counts[b];
        cursors[b] = acc;
        if (cnt > 0) {
            const int32_t eid = (b < n_exp) ? b : -1;
            for (int32_t off = 0; off < cnt; off += tile_max) {
                const int32_t rem  = cnt - off;
                const int32_t take = (rem > tile_max) ? tile_max : rem;
                tiles[nt++] = { eid, acc + off, take };
            }
        }
        acc += cnt;
    }
    *ntiles_out = nt;
#else
    (void) counts; (void) cursors; (void) tiles; (void) ntiles_out; (void) n_exp; (void) tile_max;
#endif
}

__global__ void k_aif25v3_moe_scatter(
        const char * __restrict__ ids, int64_t ids_nb0, int64_t ids_nb1,
        int n_ids, int n_tok, int n_exp, int ne11,
        int64_t y_nb1, int64_t y_nb2,
        int32_t * __restrict__ cursors,
        int32_t * __restrict__ sorted_xrow,
        int64_t * __restrict__ sorted_yoff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int r = (int) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_routes = n_ids * n_tok;
    if (r >= n_routes) return;
    const int s = r % n_ids;
    const int t = r / n_ids;
    const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
    const int bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
    const int32_t pos = atomicAdd(&cursors[bucket], 1);
    sorted_xrow[pos] = (s % ne11) + t * ne11;
    sorted_yoff[pos] = (int64_t) s * y_nb1 + (int64_t) t * y_nb2;
#else
    (void) ids; (void) ids_nb0; (void) ids_nb1; (void) n_ids; (void) n_tok; (void) n_exp; (void) ne11;
    (void) y_nb1; (void) y_nb2; (void) cursors; (void) sorted_xrow; (void) sorted_yoff;
#endif
}

// =================================================================================================
// KERNEL 1: T = 1 Dense & MoE Direct Decode (dp4a, 2x LDG.128 X, 0 STS, 8 LDS, 32w/SM!)
//   WARPS in {4, 8, 16} dense (0 memset/atomic on M=2560..6144!) and WARPS=3 MoE direct.
// =================================================================================================
template <int SPAN, bool IS_MOE, int WARPS, bool SPLIT_K = false, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 8 : (32 / WARPS))
k_aif25v3_decode_t1(
        const uint8_t  * __restrict__ W_slab,
        const int8_t   * __restrict__ X_q8,
        const float2   * __restrict__ X_ds,
        const char     * __restrict__ ids_ptr,
        int64_t ids_nb0, int n_exp, int ne11,
        float          * __restrict__ Y,
        int M, int K, int64_t expert_stride_bytes, int64_t y_nb1,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int mbase = (int) blockIdx.x * 16;
    if (mbase >= M) return;

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * slab_ptr = W_slab;
    const int8_t  * xq_ptr   = X_q8;
    const float2  * xds_ptr  = X_ds;
    float         * y_ptr    = Y;

    if constexpr (IS_MOE) {
        const int s = (int) blockIdx.y;
        const int32_t eid = *(const int32_t *) (ids_ptr + (int64_t) s * ids_nb0);
        y_ptr += (int64_t) s * y_nb1;
        if (eid < 0 || eid >= n_exp) {
            if (tid < 16 && (mbase + tid) < M) {
                y_ptr[mbase + tid] = 0.0f;
            }
            return;
        }
        const int slt = s % ne11;
        slab_ptr += (int64_t) eid * expert_stride_bytes;
        xq_ptr   += (int64_t) slt * K;
        xds_ptr  += (int64_t) slt * nch;
    }

    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = slab_ptr + (int64_t) blockIdx.x * slab_stride;

    // Union payload ring and reduction buffer: 5,120 B (4w) / 10,240 B (8w) / 20,480 B (16w)
    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10];
        float    red[WARPS][16][4];
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    int ch_beg = 0, ch_end = nch;
    if constexpr (!IS_MOE && SPLIT_K) {
        const int half_ch = nch >> 1;
        ch_beg = (blockIdx.y == 0) ? 0 : half_ch;
        ch_end = (blockIdx.y == 0) ? half_ch : nch;
    }
    const int ch_me = ch_beg + warp;
    const int nmy   = (ch_end > ch_me) ? ((ch_end - ch_me + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, ch_me);
    st_sc.init(my_slab, ch_me);

    // Transposed X_q8: thread (g, t) reads 32 contiguous bytes at t*32 via 2x LDG.128 (0 STS, 0 X LDS!)
    const int8_t * xq_cur  = xq_ptr  + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds_cur = xds_ptr + ch_me;
    const bool is_lane8 = (lane < 8);
    const float bias_t  = (t == 0) ? NEG_BIAS : 0.0f;

    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;
    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif25v3_cp_chunk640<EF>(sm_cp0, sm_cp1, pp, lane, is_lane8, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc0 = 0.0f, acc1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        uint32_t q01, q23;
        int dp = 0;

        decode_window_2q(u0, q01, q23);
        dp = __dp4a((int) q01, x_lo.x, dp);
        dp = __dp4a((int) q23, x_lo.y, dp);

        decode_window_2q(__funnelshift_r(u0, u1, 20u), q01, q23);
        dp = __dp4a((int) q01, x_lo.z, dp);
        dp = __dp4a((int) q23, x_lo.w, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 8u), q01, q23);
        dp = __dp4a((int) q01, x_hi.x, dp);
        dp = __dp4a((int) q23, x_hi.y, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 28u), q01, q23);
        dp = __dp4a((int) q01, x_hi.z, dp);
        dp = __dp4a((int) q23, x_hi.w, dp);

        return dp;
    };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const int4   x_lo = __ldg(reinterpret_cast<const int4 *>(xq_cur +  0));
        const int4   x_hi = __ldg(reinterpret_cast<const int4 *>(xq_cur + 16));
        const float2 ds   = __ldg(xds_cur);
        const half * sp   = st_sc.sc_ptr();
        const float  wsc0 = __half2float(__ldg(&sp[g]));
        const float  wsc1 = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            const uint8_t * pp = st_cp.pay_ptr();
            aif25v3_cp_chunk640<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane8, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        st_sc.advance();

        const int dp0 = eval_row(lds_u32(sm_wa + off), lds_u32(sm_wa + off + 4u),
                                 lds_u32(sm_wa + off + 8u), lds_u32(sm_wd + off), x_lo, x_hi);
        const int dp1 = eval_row(lds_u32(sm_wa + off + 320u), lds_u32(sm_wa + off + 324u),
                                 lds_u32(sm_wa + off + 328u), lds_u32(sm_wd + off + 320u), x_lo, x_hi);

        acc0 += wsc0 * __fmaf_rn(ds.y, bias_t, (float) dp0 * ds.x);
        acc1 += wsc1 * __fmaf_rn(ds.y, bias_t, (float) dp1 * ds.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads(); // all warps finished reading smem.pay before union reuse
    smem.red[warp][g][t]     = acc0;
    smem.red[warp][g + 8][t] = acc1;
    __syncthreads();

    if (tid < 16 && (mbase + tid) < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += smem.red[w][tid][0] + smem.red[w][tid][1] + smem.red[w][tid][2] + smem.red[w][tid][3];
        }
        if constexpr (!IS_MOE && SPLIT_K) {
            atomicAdd(&y_ptr[mbase + tid], sum);
        } else {
            y_ptr[mbase + tid] = sum;
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) ids_ptr; (void) ids_nb0; (void) n_exp; (void) ne11;
    (void) Y; (void) M; (void) K; (void) expert_stride_bytes; (void) y_nb1; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 2: T = 2..8 Dense Decode (and small-M T = 9..16) via IMMA.16832.S8
//   2x LDG.128 X (4x fewer LDGs!), 11-op IH3 decode, union SMEM, WARPS in {4, 8, 16} -> 32w/SM!
// =================================================================================================
template <int SPAN, int WARPS, bool SPLIT_K = false, bool EVICT_FIRST = false>
__global__ void __launch_bounds__(WARPS * 32, 32 / WARPS)
k_aif25v3_decode_t8_imma(
        const uint8_t  * __restrict__ W_slab,
        const int8_t   * __restrict__ X_q8,
        const float2   * __restrict__ X_ds,
        float          * __restrict__ Y,
        int M, int K, int N,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int mbase = (int) blockIdx.x * 16;
    if (mbase >= M) return;

    const int nbase = SPLIT_K ? 0 : ((int) blockIdx.y * 8);
    if (nbase >= N) return;
    const int n_tok = min(8, N - nbase);

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) blockIdx.x * slab_stride;

    // Union payload ring & partial reduction: 5,120 B (4w) / 10,240 B (8w) / 20,480 B (16w)
    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10];
        float    out[WARPS][8][16];
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    int ch_beg = 0, ch_end = nch;
    if constexpr (SPLIT_K) {
        const int half_ch = nch >> 1;
        ch_beg = (blockIdx.y == 0) ? 0 : half_ch;
        ch_end = (blockIdx.y == 0) ? half_ch : nch;
    }
    const int ch_me = ch_beg + warp;
    const int nmy   = (ch_end > ch_me) ? ((ch_end - ch_me + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, ch_me);
    st_sc.init(my_slab, ch_me);

    const bool has_row = (g < n_tok);
    const bool live_r0 = (t * 2 < n_tok);
    const bool live_r1 = (t * 2 + 1 < n_tok);
    const int tok_b    = has_row ? (nbase + g) : 0;
    const int tok_c0   = live_r0 ? (nbase + t * 2) : 0;
    const int tok_c1   = live_r1 ? (nbase + t * 2 + 1) : 0;
    // Transposed X_q8: thread (g, t) reads 32 contiguous bytes at t*32 via 2x LDG.128!
    const int8_t * xb_cur   = X_q8 + (int64_t) tok_b * K + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) tok_c0 * nch + ch_me;
    const float2 * xds1_cur = X_ds + (int64_t) tok_c1 * nch + ch_me;
    const bool is_lane8 = (lane < 8);

    const uint64_t l2_pol = EVICT_FIRST ? amp_l2_policy_evict_first() : 0ull;
    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif25v3_cp_chunk640<EVICT_FIRST>(sm_cp0, sm_cp1, pp, lane, is_lane8, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * sp    = st_sc.sc_ptr();
        const float  wsc0  = __half2float(__ldg(&sp[g]));
        const float  wsc1  = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            const uint8_t * pp = st_cp.pay_ptr();
            aif25v3_cp_chunk640<EVICT_FIRST>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane8, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        st_sc.advance();

        const uint32_t a0 = lds_u32(sm_wa + off), b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u), d0 = lds_u32(sm_wd + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + 320u), b1 = lds_u32(sm_wa + off + 324u);
        const uint32_t c1 = lds_u32(sm_wa + off + 328u), d1 = lds_u32(sm_wd + off + 320u);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        decode_window_2q(u0_0, fa[0], fa[2]);
        decode_window_2q(u0_1, fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[3] * ds1.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads(); // all warps finished reading smem.pay before union reuse
    smem.out[warp][t * 2 + 0][g]     = acc[0];
    smem.out[warp][t * 2 + 1][g]     = acc[1];
    smem.out[warp][t * 2 + 0][g + 8] = acc[2];
    smem.out[warp][t * 2 + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < n_tok * 16) {
        const int n_loc = tid >> 4;
        const int row   = tid & 15;
        if (mbase + row < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                sum += smem.out[w][n_loc][row];
            }
            float * yp = &Y[(int64_t) (nbase + n_loc) * M + mbase + row];
            if constexpr (SPLIT_K) atomicAdd(yp, sum);
            else                   *yp = sum;
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) Y; (void) M; (void) K; (void) N; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 2B: Fused Dense Gate + Up + GLU (N = 1 dp4a & N = 2..32 IMMA.16832.S8)
//   Reuses X_q8 & X_ds in registers across W_gate and W_up, ping-pongs 2-slot 5,120 B SMEM ring
//   with cp.async.cg + L2::evict_first, eliminates intermediate gate/up GDDR6X write+read & GLU launch!
// =================================================================================================
template <int SPAN, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 6)
k_aif25v3_dense_glu_t1(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y_glu,
        int M, int K, int glu_tag, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SC_N = chunks_per_span<SPAN>();
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of SC_N");
    constexpr int64_t BLK_B  = span_bytes<SPAN>();
    constexpr int64_t STEP_B = (int64_t) (WARPS / SC_N) * BLK_B;

    const int mbase = (int) blockIdx.x * 16;
    if (mbase >= M) return;

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int64_t slab_stride = (int64_t) (nch / SC_N) * BLK_B;
    const uint8_t * const my_g = W_gate + (int64_t) blockIdx.x * slab_stride;
    const uint8_t * const my_u = W_up   + (int64_t) blockIdx.x * slab_stride;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10]; // 5,120 B at WARPS=4
        float    red[WARPS][2][16][4];  // 2,048 B at WARPS=4
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;
    int64_t blk_off = (int64_t) (warp / SC_N) * BLK_B;
    int64_t pay_off = blk_off + SC_BYTES + (warp % SC_N) * CH_BYTES;

    const int8_t * xq_cur  = X_q8 + (int64_t) warp * 128 + t * 32;
    const float2 * xds_cur = X_ds + warp;
    const bool is_lane8 = (lane < 8);
    const float bias_t  = (t == 0) ? NEG_BIAS : 0.0f;

    auto issue_w = [&](const uint8_t * base, int64_t poff, uint32_t slot_off) {
        const uint64_t pol = l2_evict_first();
        const uint8_t * pp = base + poff;
        cp_async_cg16_ef(sm_cp0 + slot_off, pp + lane * 16, pol);
        if (is_lane8) cp_async_cg16_ef(sm_cp1 + slot_off, pp + 512 + lane * 16, pol);
        cp_async_commit();
    };

    if (nmy > 0) {
        issue_w(my_g, pay_off, 0u);
    }

    float acc_g0 = 0.0f, acc_g1 = 0.0f;
    float acc_u0 = 0.0f, acc_u1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        uint32_t q01, q23;
        int dp = 0;

        decode_window_2q(u0, q01, q23);
        dp = __dp4a((int) q01, x_lo.x, dp);
        dp = __dp4a((int) q23, x_lo.y, dp);

        decode_window_2q(__funnelshift_r(u0, u1, 20u), q01, q23);
        dp = __dp4a((int) q01, x_lo.z, dp);
        dp = __dp4a((int) q23, x_lo.w, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 8u), q01, q23);
        dp = __dp4a((int) q01, x_hi.x, dp);
        dp = __dp4a((int) q23, x_hi.y, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 28u), q01, q23);
        dp = __dp4a((int) q01, x_hi.z, dp);
        dp = __dp4a((int) q23, x_hi.w, dp);

        return dp;
    };

#pragma unroll 1
    for (int i = 0; i < nmy; ++i) {
        const int4   x_lo = __ldg(reinterpret_cast<const int4 *>(xq_cur +  0));
        const int4   x_hi = __ldg(reinterpret_cast<const int4 *>(xq_cur + 16));
        const float2 ds   = __ldg(xds_cur);
        const half * spg  = reinterpret_cast<const half *>(my_g + blk_off);
        const half * spu  = reinterpret_cast<const half *>(my_u + blk_off);
        const float wg0   = __half2float(__ldg(&spg[g]));
        const float wg1   = __half2float(__ldg(&spg[g + 8]));
        const float wu0   = __half2float(__ldg(&spu[g]));
        const float wu1   = __half2float(__ldg(&spu[g + 8]));

        // Slot 0: W_gate(i) ready -> issue W_up(i) into slot 1 immediately!
        cp_async_wait<0>();
        warpsync_all();
        issue_w(my_u, pay_off, SB);
        pay_off += STEP_B;

        const int dpg0 = eval_row(lds_u32(sm_wa), lds_u32(sm_wa + 4u),
                                  lds_u32(sm_wa + 8u), lds_u32(sm_wd), x_lo, x_hi);
        const int dpg1 = eval_row(lds_u32(sm_wa + 320u), lds_u32(sm_wa + 324u),
                                  lds_u32(sm_wa + 328u), lds_u32(sm_wd + 320u), x_lo, x_hi);
        acc_g0 += wg0 * __fmaf_rn(ds.y, bias_t, (float) dpg0 * ds.x);
        acc_g1 += wg1 * __fmaf_rn(ds.y, bias_t, (float) dpg1 * ds.x);

        // Slot 1: W_up(i) ready -> issue W_gate(i+1) into slot 0 immediately!
        cp_async_wait<0>();
        warpsync_all();
        if (i + 1 < nmy) {
            issue_w(my_g, pay_off, 0u);
        }

        const int dpu0 = eval_row(lds_u32(sm_wa + SB), lds_u32(sm_wa + SB + 4u),
                                  lds_u32(sm_wa + SB + 8u), lds_u32(sm_wd + SB), x_lo, x_hi);
        const int dpu1 = eval_row(lds_u32(sm_wa + SB + 320u), lds_u32(sm_wa + SB + 324u),
                                  lds_u32(sm_wa + SB + 328u), lds_u32(sm_wd + SB + 320u), x_lo, x_hi);
        acc_u0 += wu0 * __fmaf_rn(ds.y, bias_t, (float) dpu0 * ds.x);
        acc_u1 += wu1 * __fmaf_rn(ds.y, bias_t, (float) dpu1 * ds.x);

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        blk_off += STEP_B;
    }

    __syncthreads();
    smem.red[warp][0][g][t]     = acc_g0;
    smem.red[warp][0][g + 8][t] = acc_g1;
    smem.red[warp][1][g][t]     = acc_u0;
    smem.red[warp][1][g + 8][t] = acc_u1;
    __syncthreads();

    if (tid < 16 && (mbase + tid) < M) {
        float sg = 0.0f, su = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sg += smem.red[w][0][tid][0] + smem.red[w][0][tid][1] + smem.red[w][0][tid][2] + smem.red[w][0][tid][3];
            su += smem.red[w][1][tid][0] + smem.red[w][1][tid][1] + smem.red[w][1][tid][2] + smem.red[w][1][tid][3];
        }
        Y_glu[mbase + tid] = eval_glu_rt(glu_tag, sg, su, alpha, limit);
    }
#else
    (void) W_gate; (void) W_up; (void) X_q8; (void) X_ds; (void) Y_glu;
    (void) M; (void) K; (void) glu_tag; (void) alpha; (void) limit;
#endif
}

template <int SPAN, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 6)
k_aif25v3_dense_glu_t8_imma(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        float         * __restrict__ Y_glu,
        int M, int K, int N, int glu_tag, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int SC_N = chunks_per_span<SPAN>();
    static_assert(WARPS % SC_N == 0, "WARPS must be a multiple of SC_N");
    constexpr int64_t BLK_B  = span_bytes<SPAN>();
    constexpr int64_t STEP_B = (int64_t) (WARPS / SC_N) * BLK_B;

    const int mbase = (int) blockIdx.x * 16;
    const int nbase = (int) blockIdx.y * 8;
    if (mbase >= M || nbase >= N) return;
    const int n_tok = min(8, N - nbase);

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int64_t slab_stride = (int64_t) (nch / SC_N) * BLK_B;
    const uint8_t * const my_g = W_gate + (int64_t) blockIdx.x * slab_stride;
    const uint8_t * const my_u = W_up   + (int64_t) blockIdx.x * slab_stride;

    // 5,120 B union SMEM (WARPS=4): out[4][2][8][16] = 4,096 B <= 5,120 B!
    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10];
        float    out[WARPS][2][8][16];
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;
    int64_t blk_off = (int64_t) (warp / SC_N) * BLK_B;
    int64_t pay_off = blk_off + SC_BYTES + (warp % SC_N) * CH_BYTES;

    const bool has_row = (g < n_tok);
    const bool live_r0 = (t * 2 < n_tok);
    const bool live_r1 = (t * 2 + 1 < n_tok);
    const int tok_b    = has_row ? (nbase + g) : 0;
    const int tok_c0   = live_r0 ? (nbase + t * 2) : 0;
    const int tok_c1   = live_r1 ? (nbase + t * 2 + 1) : 0;

    const int8_t * xb_cur   = X_q8 + (int64_t) tok_b * K + (int64_t) warp * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) tok_c0 * nch + warp;
    const float2 * xds1_cur = X_ds + (int64_t) tok_c1 * nch + warp;
    const bool is_lane8 = (lane < 8);

    auto issue_w = [&](const uint8_t * base, int64_t poff, uint32_t slot_off) {
        const uint64_t pol = l2_evict_first();
        const uint8_t * pp = base + poff;
        cp_async_cg16_ef(sm_cp0 + slot_off, pp + lane * 16, pol);
        if (is_lane8) cp_async_cg16_ef(sm_cp1 + slot_off, pp + 512 + lane * 16, pol);
        cp_async_commit();
    };

    if (nmy > 0) {
        issue_w(my_g, pay_off, 0u);
    }

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto eval_imma = [&](uint32_t off, uint4 xb_lo, uint4 xb_hi, float2 ds0, float2 ds1,
                         float wsc0, float wsc1, float (&acc)[4]) {
        const uint32_t a0 = lds_u32(sm_wa + off), b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u), d0 = lds_u32(sm_wd + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + 320u), b1 = lds_u32(sm_wa + off + 324u);
        const uint32_t c1 = lds_u32(sm_wa + off + 328u), d1 = lds_u32(sm_wd + off + 320u);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        decode_window_2q(u0_0, fa[0], fa[2]);
        decode_window_2q(u0_1, fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[3] * ds1.x);
    };

#pragma unroll 1
    for (int i = 0; i < nmy; ++i) {
        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * spg   = reinterpret_cast<const half *>(my_g + blk_off);
        const half * spu   = reinterpret_cast<const half *>(my_u + blk_off);
        const float  wg0   = __half2float(__ldg(&spg[g]));
        const float  wg1   = __half2float(__ldg(&spg[g + 8]));
        const float  wu0   = __half2float(__ldg(&spu[g]));
        const float  wu1   = __half2float(__ldg(&spu[g + 8]));

        cp_async_wait<0>();
        warpsync_all();
        issue_w(my_u, pay_off, SB);
        pay_off += STEP_B;

        eval_imma(0u, xb_lo, xb_hi, ds0, ds1, wg0, wg1, acc_g);

        cp_async_wait<0>();
        warpsync_all();
        if (i + 1 < nmy) {
            issue_w(my_g, pay_off, 0u);
        }

        eval_imma(SB, xb_lo, xb_hi, ds0, ds1, wu0, wu1, acc_u);

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        blk_off  += STEP_B;
    }

    __syncthreads();
    smem.out[warp][0][t * 2 + 0][g]     = acc_g[0];
    smem.out[warp][0][t * 2 + 1][g]     = acc_g[1];
    smem.out[warp][0][t * 2 + 0][g + 8] = acc_g[2];
    smem.out[warp][0][t * 2 + 1][g + 8] = acc_g[3];
    smem.out[warp][1][t * 2 + 0][g]     = acc_u[0];
    smem.out[warp][1][t * 2 + 1][g]     = acc_u[1];
    smem.out[warp][1][t * 2 + 0][g + 8] = acc_u[2];
    smem.out[warp][1][t * 2 + 1][g + 8] = acc_u[3];
    __syncthreads();

    if (tid < n_tok * 16) {
        const int n_loc = tid >> 4;
        const int row   = tid & 15;
        if (mbase + row < M) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                sg += smem.out[w][0][n_loc][row];
                su += smem.out[w][1][n_loc][row];
            }
            Y_glu[(int64_t) (nbase + n_loc) * M + mbase + row] = eval_glu_rt(glu_tag, sg, su, alpha, limit);
        }
    }
#else
    (void) W_gate; (void) W_up; (void) X_q8; (void) X_ds; (void) Y_glu;
    (void) M; (void) K; (void) N; (void) glu_tag; (void) alpha; (void) limit;
#endif
}

// =================================================================================================
// SHARED MoE 8-Route IMMA.16832.S8 Slab Evaluator (2x LDG.128 X, 11-op IH3, union SMEM, WARPS = 3)
// =================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int WARPS>
union MoeEvalSmem {
    uint32_t pay[WARPS][2][16][10]; // 3,840 B at WARPS=3
    float    out[WARPS][8][16];     // 1,536 B
};

template <int SPAN, int WARPS, bool EF = false>
static __device__ __forceinline__ void aif25v3_moe_eval_imma8(
        const uint8_t  * my_slab,
        const int8_t   * X_q8,
        const float2   * X_ds,
        const int32_t  * s_act,
        const int64_t  * s_y,
        float          * Y,
        MoeEvalSmem<WARPS> & smem,
        int done, int cnt, int mbase, int M, int K, int nch,
        bool ef256 = false) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, warp);
    st_sc.init(my_slab, warp);

    const bool has_row   = (g < cnt);
    const bool live_r0   = (t * 2 < cnt);
    const bool live_r1   = (t * 2 + 1 < cnt);
    const int32_t act_b  = has_row ? s_act[done + g] : 0;
    const int32_t act_c0 = live_r0 ? s_act[done + t * 2] : 0;
    const int32_t act_c1 = live_r1 ? s_act[done + t * 2 + 1] : 0;

    const int8_t * xb_cur   = X_q8 + (int64_t) act_b * K + (int64_t) warp * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) act_c0 * nch + warp;
    const float2 * xds1_cur = X_ds + (int64_t) act_c1 * nch + warp;
    const bool is_lane8 = (lane < 8);

    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;
    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif25v3_cp_chunk640<EF>(sm_cp0, sm_cp1, pp, lane, is_lane8, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const uint4  xb_lo = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur +  0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4  xb_hi = has_row ? __ldg(reinterpret_cast<const uint4 *>(xb_cur + 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float2 ds0   = live_r0 ? __ldg(xds0_cur) : make_float2(0.0f, 0.0f);
        const float2 ds1   = live_r1 ? __ldg(xds1_cur) : make_float2(0.0f, 0.0f);
        const half * sp    = st_sc.sc_ptr();
        const float  wsc0  = __half2float(__ldg(&sp[g]));
        const float  wsc1  = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            const uint8_t * pp = st_cp.pay_ptr();
            aif25v3_cp_chunk640<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane8, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        st_sc.advance();

        const uint32_t a0 = lds_u32(sm_wa + off), b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u), d0 = lds_u32(sm_wd + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + 320u), b1 = lds_u32(sm_wa + off + 324u);
        const uint32_t c1 = lds_u32(sm_wa + off + 328u), d1 = lds_u32(sm_wd + off + 320u);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        decode_window_2q(u0_0, fa[0], fa[2]);
        decode_window_2q(u0_1, fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        decode_window_2q(__funnelshift_r(u0_0, u1_0, 20u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u0_1, u1_1, 20u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 8u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 8u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        decode_window_2q(__funnelshift_r(u1_0, u2_0, 28u), fa[0], fa[2]);
        decode_window_2q(__funnelshift_r(u1_1, u2_1, 28u), fa[1], fa[3]);
        mma_m16n8k32_s8(c, fa, xb_hi.z, xb_hi.w);

        acc[0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[0] * ds0.x);
        acc[1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[1] * ds1.x);
        acc[2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, (float) c[2] * ds0.x);
        acc[3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, (float) c[3] * ds1.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads(); // all warps finished reading smem.pay before union reuse
    smem.out[warp][t * 2 + 0][g]     = acc[0];
    smem.out[warp][t * 2 + 1][g]     = acc[1];
    smem.out[warp][t * 2 + 0][g + 8] = acc[2];
    smem.out[warp][t * 2 + 1][g + 8] = acc[3];
    __syncthreads();

    for (int idx = tid; idx < cnt * 16; idx += WARPS * 32) {
        const int n_loc = idx >> 4;
        const int row   = idx & 15;
        if (mbase + row < M) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                tot += smem.out[w][n_loc][row];
            }
            Y[s_y[done + n_loc] + mbase + row] = tot;
        }
    }
    __syncthreads();
}
#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// KERNEL 3: Single-Launch Inline Warp-Ballot Dedup MoE Kernel (T = 2..5, n_routes <= 64)
//   Collects ALL matching routes across [r0, n_routes) before evaluating so each expert slab is
//   read from HBM strictly ONCE even when routes span 32-route boundaries!
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif25v3_moe_ballot_dedup(
        const uint8_t  * __restrict__ W_slab,
        const int8_t   * __restrict__ X_q8,
        const float2   * __restrict__ X_ds,
        const char     * __restrict__ ids,
        float          * __restrict__ Y,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t expert_stride_bytes, int64_t ids_nb0, int64_t ids_nb1,
        int64_t y_nb1, int64_t y_nb2,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MAX_MATCH = 64;
    const int mbase    = (int) blockIdx.x * 16;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (mbase >= M || r0 >= n_routes) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool ids_contig   = (ids_nb0 == (int64_t) sizeof(int32_t)) && (ids_nb1 == (int64_t) n_ids * (int64_t) sizeof(int32_t));
    const int32_t * ids_i32 = (const int32_t *) ids;

    auto read_exp = [&](int route_idx) -> int32_t {
        if (ids_contig) {
            return __ldg(&ids_i32[route_idx]);
        }
        const int ss = route_idx % n_ids;
        const int tt = route_idx / n_ids;
        return *(const int32_t *) (ids + (int64_t) ss * ids_nb0 + (int64_t) tt * ids_nb1);
    };

    const int32_t exp = read_exp(r0);

    if (exp < 0 || exp >= n_exp) {
        if (tid < 16 && (mbase + tid) < M) {
            const int s0 = r0 % n_ids;
            const int t0 = r0 / n_ids;
            Y[(int64_t) s0 * y_nb1 + (int64_t) t0 * y_nb2 + mbase + tid] = 0.0f;
        }
        return;
    }

    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem; // 3,840 B at WARPS=3
    __shared__ int32_t s_act[MAX_MATCH];              //   256 B
    __shared__ int64_t s_y[MAX_MATCH];                //   512 B
    __shared__ int32_t s_cnt;                         // total 4,612 B!

    // Collect ALL matching routes in [r0, n_routes) into s_act/s_y in a single pass
    if (warp == 0) {
        int acc_m = 0;
        for (int scan_base = r0; scan_base < n_routes; scan_base += 32) {
            const int j = scan_base + lane;
            const bool hit = (j < n_routes) && (read_exp(j) == exp);
            const uint32_t mask = __ballot_sync(0xffffffffu, hit);
            if (hit) {
                const int pos = acc_m + __popc(mask & ((1u << lane) - 1u));
                const int ss = j % n_ids;
                const int tt = j / n_ids;
                s_act[pos] = tt * ne11 + (ss % ne11);
                s_y[pos]   = (int64_t) ss * y_nb1 + (int64_t) tt * y_nb2;
            }
            acc_m += __popc(mask);
        }
        if (lane == 0) {
            s_cnt = acc_m;
        }
    }
    __syncthreads();

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) exp * expert_stride_bytes + (int64_t) blockIdx.x * slab_stride;

    const int total_m = s_cnt;
    for (int done = 0; done < total_m; done += 8) {
        const int cnt = min(8, total_m - done);
        aif25v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, done, cnt, mbase, M, K, nch, ef256);
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) expert_stride_bytes; (void) ids_nb0; (void) ids_nb1; (void) y_nb1; (void) y_nb2; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 3B0: MoE Expert-Cache Slot-Table T=1 Fast Decode Kernel (dp4a, single or paired up+gate)
//   - Matches tuned k_aif25v3_decode_t1 inner loop (no 7/8 empty Tensor Core columns at T=1)
//   - Supports paired table2 in upper half of grid.x, hit/miss filter, null-table & invalid-id zeroing
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif25v3_moe_table_t1(
        const void * const * __restrict__ table,
        const int8_t       * __restrict__ X_q8,
        const float2       * __restrict__ X_ds,
        const int32_t      * __restrict__ ids,
        float              * __restrict__ Y,
        int M, int K, int n_used, int ne11, int n_exp,
        const uint8_t      * __restrict__ filter, int filter_val,
        const void * const * __restrict__ table2,
        float              * __restrict__ Y2,
        const uint8_t      * __restrict__ filter2,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng       = M >> 4;
    const bool second  = (table2 != nullptr) && ((int) blockIdx.x >= ng);
    const int slab_idx = second ? ((int) blockIdx.x - ng) : (int) blockIdx.x;
    const int mbase    = slab_idx * 16;
    const int s        = (int) blockIdx.y;
    if (slab_idx >= ng || s >= n_used) return;

    const void * const * cur_table  = second ? table2  : table;
    float              * cur_Y      = second ? Y2      : Y;
    const uint8_t      * cur_filter = second ? filter2 : filter;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int32_t exp = __ldg(&ids[s]);
    float * y_ptr     = cur_Y + (int64_t) s * M;
    if (exp < 0 || exp >= n_exp) {
        if (!cur_filter || filter_val == 0) {
            if (tid < 16 && (mbase + tid) < M) {
                y_ptr[mbase + tid] = 0.0f;
            }
        }
        return;
    }
    if (cur_filter && ((int) __ldg(&cur_filter[exp]) != filter_val)) {
        return;
    }

    const uint8_t * exp_base = (const uint8_t *) cur_table[exp];
    if (!exp_base) {
        if (tid < 16 && (mbase + tid) < M) {
            y_ptr[mbase + tid] = 0.0f;
        }
        return;
    }

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = exp_base + (int64_t) slab_idx * slab_stride;

    const int slt = s % ne11;
    const int8_t * xq_cur  = X_q8 + (int64_t) slt * K + (int64_t) warp * 128 + t * 32;
    const float2 * xds_cur = X_ds + (int64_t) slt * nch + warp;

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][10];
        float    red[WARPS][16][4];
    } smem;

    constexpr uint32_t SB = 640u;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 5) >> 1;
    const int w3_idx      = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_wd  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w3_idx]);

    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, warp);
    st_sc.init(my_slab, warp);

    const bool is_lane8 = (lane < 8);
    const float bias_t  = (t == 0) ? NEG_BIAS : 0.0f;

    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;
    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif25v3_cp_chunk640<EF>(sm_cp0, sm_cp1, pp, lane, is_lane8, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc0 = 0.0f, acc1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        uint32_t q01, q23;
        int dp = 0;

        decode_window_2q(u0, q01, q23);
        dp = __dp4a((int) q01, x_lo.x, dp);
        dp = __dp4a((int) q23, x_lo.y, dp);

        decode_window_2q(__funnelshift_r(u0, u1, 20u), q01, q23);
        dp = __dp4a((int) q01, x_lo.z, dp);
        dp = __dp4a((int) q23, x_lo.w, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 8u), q01, q23);
        dp = __dp4a((int) q01, x_hi.x, dp);
        dp = __dp4a((int) q23, x_hi.y, dp);

        decode_window_2q(__funnelshift_r(u1, u2, 28u), q01, q23);
        dp = __dp4a((int) q01, x_hi.z, dp);
        dp = __dp4a((int) q23, x_hi.w, dp);

        return dp;
    };

    auto step = [&](int slot, bool issue_next) {
        const uint32_t off = (uint32_t) slot * SB;
        const uint32_t nxt = (uint32_t) (slot ^ 1) * SB;

        const int4   x_lo = __ldg(reinterpret_cast<const int4 *>(xq_cur +  0));
        const int4   x_hi = __ldg(reinterpret_cast<const int4 *>(xq_cur + 16));
        const float2 ds   = __ldg(xds_cur);
        const half * sp   = st_sc.sc_ptr();
        const float  wsc0 = __half2float(__ldg(&sp[g]));
        const float  wsc1 = __half2float(__ldg(&sp[g + 8]));

        cp_async_wait<0>();
        warpsync_all();

        if (issue_next) {
            const uint8_t * pp = st_cp.pay_ptr();
            aif25v3_cp_chunk640<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane8, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        st_sc.advance();

        const int dp0 = eval_row(lds_u32(sm_wa + off), lds_u32(sm_wa + off + 4u),
                                 lds_u32(sm_wa + off + 8u), lds_u32(sm_wd + off), x_lo, x_hi);
        const int dp1 = eval_row(lds_u32(sm_wa + off + 320u), lds_u32(sm_wa + off + 324u),
                                 lds_u32(sm_wa + off + 328u), lds_u32(sm_wd + off + 320u), x_lo, x_hi);

        acc0 += wsc0 * __fmaf_rn(ds.y, bias_t, (float) dp0 * ds.x);
        acc1 += wsc1 * __fmaf_rn(ds.y, bias_t, (float) dp1 * ds.x);
    };

    int i = 0;
#pragma unroll 1
    for (; i + 1 < nmy; i += 2) {
        step(0, true);
        step(1, (i + 2) < nmy);
    }
    if (i < nmy) {
        step(0, false);
    }

    __syncthreads();
    smem.red[warp][g][t]     = acc0;
    smem.red[warp][g + 8][t] = acc1;
    __syncthreads();

    if (tid < 16 && (mbase + tid) < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += smem.red[w][tid][0] + smem.red[w][tid][1] + smem.red[w][tid][2] + smem.red[w][tid][3];
        }
        y_ptr[mbase + tid] = sum;
    }
#else
    (void) table; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_used; (void) ne11; (void) n_exp;
    (void) filter; (void) filter_val; (void) table2; (void) Y2; (void) filter2; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 3B: MoE Expert-Cache Slot-Table IMMA Kernel (T >= 2 device-table compute, single or paired)
//   - Reads per-expert device/mapped pointers from table[e] (and optional table2[e] in upper half of grid.x)
//   - Optional hit/miss/cpu-split expert filter: skips experts with filter[e] != filter_val without touching dst
//   - Null table[e] entries (bank placeholders) and invalid ids write 0.0f cleanly
//   - Parallel warp-ballot route collection (32 routes/step) in chunks of <= 32 (0 SMEM overflow for any n_routes)
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif25v3_moe_table_mmv(
        const void * const * __restrict__ table,
        const int8_t       * __restrict__ X_q8,
        const float2       * __restrict__ X_ds,
        const int32_t      * __restrict__ ids,
        float              * __restrict__ Y,
        int M, int K, int n_used, int n_tok, int ne11, int64_t ids_stride, int n_exp,
        const uint8_t      * __restrict__ filter, int filter_val,
        const void * const * __restrict__ table2,
        float              * __restrict__ Y2,
        const uint8_t      * __restrict__ filter2,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng       = M >> 4;
    const bool second  = (table2 != nullptr) && ((int) blockIdx.x >= ng);
    const int slab_idx = second ? ((int) blockIdx.x - ng) : (int) blockIdx.x;
    const int mbase    = slab_idx * 16;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_used * n_tok;
    if (slab_idx >= ng || r0 >= n_routes) return;

    const void * const * cur_table  = second ? table2  : table;
    float              * cur_Y      = second ? Y2      : Y;
    const uint8_t      * cur_filter = second ? filter2 : filter;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto read_exp = [&](int route_idx) -> int32_t {
        const int ss = route_idx % n_used;
        const int tt = route_idx / n_used;
        return __ldg(&ids[(int64_t) tt * ids_stride + ss]);
    };

    const int32_t exp = read_exp(r0);
    if (exp < 0 || exp >= n_exp) {
        if (!cur_filter || filter_val == 0) {
            if (tid < 16 && (mbase + tid) < M) {
                cur_Y[(int64_t) r0 * M + mbase + tid] = 0.0f;
            }
        }
        return;
    }

    if (cur_filter && ((int) __ldg(&cur_filter[exp]) != filter_val)) {
        return;
    }

    const uint8_t * exp_base = (const uint8_t *) cur_table[exp];
    if (!exp_base) {
        if (tid < 16 && (mbase + tid) < M) {
            cur_Y[(int64_t) r0 * M + mbase + tid] = 0.0f;
        }
        return;
    }

    // Deduplicate: only the first route referencing exp evaluates all matching routes for exp
    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem; // 3,840 B at WARPS=3
    __shared__ int32_t s_act[32];                     //   128 B
    __shared__ int64_t s_y[32];                       //   256 B
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_next;                        // total 4,232 B (8 blocks/SM)

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = exp_base + (int64_t) slab_idx * slab_stride;

    int scan = r0;
    while (scan < n_routes) {
        if (warp == 0) {
            int acc_m = 0;
            int cur   = scan;
            while (cur < n_routes) {
                const int j = cur + lane;
                const bool hit = (j < n_routes) && (read_exp(j) == exp);
                const uint32_t mask = __ballot_sync(0xffffffffu, hit);
                const int k = __popc(mask);
                if (acc_m > 0 && acc_m + k > 32) {
                    break;
                }
                if (hit) {
                    const int pos = acc_m + __popc(mask & ((1u << lane) - 1u));
                    const int ss  = j % n_used;
                    const int tt  = j / n_used;
                    s_act[pos] = tt * ne11 + (ss % ne11);
                    s_y[pos]   = (int64_t) j * M;
                }
                acc_m += k;
                cur += 32;
            }
            if (lane == 0) {
                s_cnt  = acc_m;
                s_next = cur;
            }
        }
        __syncthreads();
        const int cnt = s_cnt;
        scan = s_next;
        for (int done = 0; done < cnt; done += 8) {
            const int sub = min(8, cnt - done);
            aif25v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, cur_Y, smem, done, sub, mbase, M, K, nch, ef256);
        }
    }
#else
    (void) table; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_used; (void) n_tok; (void) ne11; (void) ids_stride; (void) n_exp;
    (void) filter; (void) filter_val; (void) table2; (void) Y2; (void) filter2; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 3C: MoE Expert-Cache Host-Dispatched Slot IMMA Kernel (pool.slab + slot_ids[n_hits])
//   - Parallel warp-ballot route collection (32 routes/step, 0 SMEM overflow for any n_hits)
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif25v3_moe_cache_slot_mmv(
        const uint8_t * __restrict__ pool_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const int32_t * __restrict__ slot_ids,
        const int32_t * __restrict__ act_map,
        float         * __restrict__ Y,
        int M, int K, int64_t expert_stride, int n_hits, int act_rows,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng   = M >> 4;
    const int mbase = (int) blockIdx.x * 16;
    const int r0    = (int) blockIdx.y;
    if ((int) blockIdx.x >= ng || r0 >= n_hits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t slot = __ldg(&slot_ids[r0]);
    if (slot < 0) {
        if (tid < 16 && (mbase + tid) < M) {
            Y[(int64_t) r0 * M + mbase + tid] = 0.0f;
        }
        return;
    }

    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (__ldg(&slot_ids[j]) == slot);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem;
    __shared__ int32_t s_act[32];
    __shared__ int64_t s_y[32];
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_next;

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = pool_slab + (int64_t) slot * expert_stride + (int64_t) blockIdx.x * slab_stride;

    int scan = r0;
    while (scan < n_hits) {
        if (warp == 0) {
            int acc_m = 0;
            int cur   = scan;
            while (cur < n_hits) {
                const int j = cur + lane;
                const bool hit = (j < n_hits) && (__ldg(&slot_ids[j]) == slot);
                const uint32_t mask = __ballot_sync(0xffffffffu, hit);
                const int k = __popc(mask);
                if (acc_m > 0 && acc_m + k > 32) {
                    break;
                }
                if (hit) {
                    const int pos = acc_m + __popc(mask & ((1u << lane) - 1u));
                    s_act[pos] = act_map ? __ldg(&act_map[j]) : (j % act_rows);
                    s_y[pos]   = (int64_t) j * M;
                }
                acc_m += k;
                cur += 32;
            }
            if (lane == 0) {
                s_cnt  = acc_m;
                s_next = cur;
            }
        }
        __syncthreads();
        const int cnt = s_cnt;
        scan = s_next;
        for (int done = 0; done < cnt; done += 8) {
            const int sub = min(8, cnt - done);
            aif25v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, done, sub, mbase, M, K, nch, ef256);
        }
    }
#else
    (void) pool_slab; (void) X_q8; (void) X_ds; (void) slot_ids; (void) act_map; (void) Y;
    (void) M; (void) K; (void) expert_stride; (void) n_hits; (void) act_rows; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 4: Unified Indirect MoE Tile IMMA Kernel (T=6..64 / avg_tok <= 6.0)
//   Single 8-route IMMA pass per tile, 2x LDG.128 X, union SMEM, handles skipped buckets (eid < 0)!
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif25v3_moe_tile_imma(
        const uint8_t  * __restrict__ W_slab,
        const int8_t   * __restrict__ X_q8,
        const float2   * __restrict__ X_ds,
        const MoeTile  * __restrict__ d_tiles,
        const int32_t  * __restrict__ d_ntiles,
        const int32_t  * __restrict__ sorted_xrow,
        const int64_t  * __restrict__ sorted_yoff,
        float          * __restrict__ Y,
        int M, int K, int64_t expert_stride_bytes,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int mbase    = (int) blockIdx.x * 16;
    const int tile_idx = (int) blockIdx.y;
    if (mbase >= M || tile_idx >= *d_ntiles) return;

    const int tid      = threadIdx.x;
    const MoeTile tile = d_tiles[tile_idx];
    const int total_m  = tile.count;

    if (tile.eid < 0) {
        for (int k = 0; k < total_m; ++k) {
            const int64_t yoff = sorted_yoff[tile.start + k];
            if (tid < 16 && (mbase + tid) < M) {
                Y[yoff + mbase + tid] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem; // 3,840 B at WARPS=3
    __shared__ int32_t s_act[8];                      //    32 B
    __shared__ int64_t s_y[8];                        //    64 B

    if (tid < total_m && tid < 8) {
        s_act[tid] = sorted_xrow[tile.start + tid];
        s_y[tid]   = sorted_yoff[tile.start + tid];
    }
    __syncthreads();

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) tile.eid * expert_stride_bytes + (int64_t) blockIdx.x * slab_stride;

    aif25v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, 0, total_m, mbase, M, K, nch, ef256);
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) d_tiles; (void) d_ntiles;
    (void) sorted_xrow; (void) sorted_yoff; (void) Y; (void) M; (void) K; (void) expert_stride_bytes; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 5: Unified Prefill & Medium-Batch IMMA.16832.S8 (BM=64, BN in {16, 32, 64, 128})
//   Uses LDS.64 (uint2) from transposed X_q8 + 11-op IH3 decode, < 48 KiB SMEM even at BN=128
//   (43.0 KiB -> 2 CTAs/SM!), ZFILL=0 on all weight LDGSTS!
// =================================================================================================
template <int SPAN, int BN, bool IS_MOE, bool SPLIT_K = false>
__global__ void __launch_bounds__(128, (BN <= 32) ? 4 : ((BN == 64) ? 3 : 2))
k_aif25v3_prefill_imma(
        const uint8_t  * __restrict__ W_slab,
        const int8_t   * __restrict__ X_q8,
        const float2   * __restrict__ X_ds,
        const MoeTile  * __restrict__ d_tiles,
        const int32_t  * __restrict__ d_ntiles,
        const int32_t  * __restrict__ sorted_xrow,
        const int64_t  * __restrict__ sorted_yoff,
        float          * __restrict__ Y,
        int M, int N, int K, int64_t expert_stride_bytes,
        int swizzle_gm = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(BN == 16 || BN == 32 || BN == 64 || BN == 128, "BN must be 16, 32, 64, or 128");
    static_assert(!(IS_MOE && SPLIT_K), "SPLIT_K is dense-only");
    constexpr int BM       = 64;
    constexpr int N_SLICES = BN / 8;
    constexpr int SC_N     = chunks_per_span<SPAN>();
    constexpr int BLK_B    = span_bytes<SPAN>();

    int mblk = (int) blockIdx.x;
    int nblk = (int) blockIdx.y;
    if constexpr (!IS_MOE && !SPLIT_K) {
        amp_l2_swizzle_2d((int) blockIdx.x, (int) blockIdx.y, (int) gridDim.x, (int) gridDim.y, swizzle_gm, mblk, nblk);
    } else {
        (void) swizzle_gm;
    }
    const int mbase = mblk * BM;
    if (mbase >= M) return;

    const int nch  = K >> 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * slab_root = W_slab;
    int nbase      = SPLIT_K ? 0 : (nblk * BN);
    int tile_cnt   = 0;
    int tile_start = 0;

    __shared__ int32_t s_xrow[IS_MOE ? BN : 1];
    __shared__ int64_t s_yoff[IS_MOE ? BN : 1];

    if constexpr (IS_MOE) {
        if (nblk >= *d_ntiles) return;
        const MoeTile tile = d_tiles[nblk];
        tile_start = tile.start;
        tile_cnt   = tile.count;
        if (tile.eid < 0) {
            for (int tok = 0; tok < tile_cnt; ++tok) {
                const int64_t yoff = sorted_yoff[tile_start + tok];
                if (tid < BM && (mbase + tid) < M) {
                    Y[yoff + mbase + tid] = 0.0f;
                }
            }
            return;
        }
        slab_root += (int64_t) tile.eid * expert_stride_bytes;
        if (tid < BN) {
            s_xrow[tid] = (tid < tile_cnt) ? sorted_xrow[tile_start + tid] : 0;
            s_yoff[tid] = (tid < tile_cnt) ? sorted_yoff[tile_start + tid] : 0;
        }
        __syncthreads();
    } else {
        if (nbase >= N) return;
        tile_cnt = min(BN, N - nbase);
    }

    const int64_t slab_stride = (int64_t) (nch / SC_N) * BLK_B;

    struct Stage {
        uint32_t pay[4][16][10]; // 2,560 B
        int8_t   xq[BN][144];    // 144 B/tok stride (8-byte aligned for LDS.64)
        float2   xds[BN];        // 128..512 B
    };
    __shared__ __align__(16) Stage smem[2];

    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const int w_base   = (t * 5) >> 1;
    const int w3_idx   = (w_base + 3 == 10) ? 0 : (w_base + 3);

    const uint32_t sm_wa = __cvta_generic_to_shared(&smem[0].pay[warp][g][w_base]);
    const uint32_t sm_wd = __cvta_generic_to_shared(&smem[0].pay[warp][g][w3_idx]);
    constexpr uint32_t ST_STRIDE = sizeof(Stage);

    const int  my_slab_id    = mblk * 4 + warp;
    const bool my_slab_valid = (my_slab_id * 16 < M);
    const uint8_t * my_slab  = slab_root + (int64_t) (my_slab_valid ? my_slab_id : 0) * slab_stride;

    const uint32_t sm_wcp0 = __cvta_generic_to_shared(&smem[0].pay[warp][0][0]) + lane * 16u;
    const uint32_t sm_wcp1 = __cvta_generic_to_shared(&smem[0].pay[warp][0][0]) + 512u + lane * 16u;

    auto issue_stage = [&](int slot, int ch) {
        const uint32_t soff = (uint32_t) slot * ST_STRIDE;
        if (my_slab_valid) {
            const uint8_t * pp = my_slab + (int64_t) (ch / SC_N) * BLK_B + SC_BYTES + (ch % SC_N) * CH_BYTES;
            cp_async_cg16(sm_wcp0 + soff, pp + lane * 16);
            if (lane < 8) cp_async_cg16(sm_wcp1 + soff, pp + 512 + lane * 16);
        }

#pragma unroll
        for (int it = 0; it < (BN / 16); ++it) {
            const int lin    = it * 128 + tid;
            const int tok    = lin >> 3;
            const int k16    = lin & 7;
            const bool valid = (tok < tile_cnt);
            const int xrow   = IS_MOE ? (valid ? s_xrow[tok] : 0) : (nbase + tok);
            const uint32_t sm_x = __cvta_generic_to_shared(&smem[slot].xq[tok][k16 * 16]);
            const void * gx  = valid ? (const void *) (X_q8 + (int64_t) xrow * K + (int64_t) ch * 128 + k16 * 16) : (const void *) X_q8;
            cp_async_cg16_zfill(sm_x, gx, valid);
        }
        if (tid < BN) {
            const bool valid = (tid < tile_cnt);
            const int xrow   = IS_MOE ? (valid ? s_xrow[tid] : 0) : (nbase + tid);
            smem[slot].xds[tid] = valid ? __ldg(&X_ds[(int64_t) xrow * nch + ch]) : make_float2(0.0f, 0.0f);
        }
        cp_async_commit();
    };

    float acc[N_SLICES][4];
#pragma unroll
    for (int s = 0; s < N_SLICES; ++s) {
        acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;
    }

    int ch_beg = 0, ch_end = nch;
    if constexpr (SPLIT_K) {
        const int half_ch = nch >> 1;
        ch_beg = (nblk == 0) ? 0 : half_ch;
        ch_end = (nblk == 0) ? half_ch : nch;
    }

    if (ch_beg < ch_end) {
        issue_stage(0, ch_beg);
    }

#pragma unroll 1
    for (int ch = ch_beg; ch < ch_end; ++ch) {
        const int slot      = (ch - ch_beg) & 1;
        const uint32_t soff = (uint32_t) slot * ST_STRIDE;

        if (ch + 1 < ch_end) issue_stage(slot ^ 1, ch + 1);
        if (ch + 1 < ch_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();

        const half * sp  = reinterpret_cast<const half *>(my_slab + (int64_t) (ch / SC_N) * BLK_B);
        const float wsc0 = __half2float(__ldg(&sp[g]));
        const float wsc1 = __half2float(__ldg(&sp[g + 8]));

        const uint32_t a0 = lds_u32(sm_wa + soff), b0 = lds_u32(sm_wa + soff + 4u);
        const uint32_t c0 = lds_u32(sm_wa + soff + 8u), d0 = lds_u32(sm_wd + soff);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + soff + 320u), b1 = lds_u32(sm_wa + soff + 324u);
        const uint32_t c1 = lds_u32(sm_wa + soff + 328u), d1 = lds_u32(sm_wd + soff + 320u);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);

        int cacc[N_SLICES][4];
#pragma unroll
        for (int s = 0; s < N_SLICES; ++s) {
            cacc[s][0] = cacc[s][1] = cacc[s][2] = cacc[s][3] = 0;
        }

        uint32_t fa[4];
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            uint32_t f0, f1;
            if (kg == 0)      { f0 = u0_0;                             f1 = u0_1; }
            else if (kg == 1) { f0 = __funnelshift_r(u0_0, u1_0, 20u); f1 = __funnelshift_r(u0_1, u1_1, 20u); }
            else if (kg == 2) { f0 = __funnelshift_r(u1_0, u2_0, 8u);  f1 = __funnelshift_r(u1_1, u2_1, 8u); }
            else              { f0 = __funnelshift_r(u1_0, u2_0, 28u); f1 = __funnelshift_r(u1_1, u2_1, 28u); }
            decode_window_2q(f0, fa[0], fa[2]);
            decode_window_2q(f1, fa[1], fa[3]);

            // Transposed X_q8: (b0, b1) for (t, kg) are contiguous -> single LDS.64!
            const uint32_t xbase = __cvta_generic_to_shared(&smem[slot].xq[g][t * 32 + kg * 8]);
#pragma unroll
            for (int s = 0; s < N_SLICES; ++s) {
                const uint2 xb = lds_u64(xbase + (uint32_t) s * (8u * 144u));
                mma_m16n8k32_s8(cacc[s], fa, xb.x, xb.y);
            }
        }

#pragma unroll
        for (int s = 0; s < N_SLICES; ++s) {
            const float2 ds0 = smem[slot].xds[s * 8 + t * 2 + 0];
            const float2 ds1 = smem[slot].xds[s * 8 + t * 2 + 1];
            acc[s][0] += wsc0 * __fmaf_rn(ds0.y, NEG_BIAS, (float) cacc[s][0] * ds0.x);
            acc[s][1] += wsc0 * __fmaf_rn(ds1.y, NEG_BIAS, (float) cacc[s][1] * ds1.x);
            acc[s][2] += wsc1 * __fmaf_rn(ds0.y, NEG_BIAS, (float) cacc[s][2] * ds0.x);
            acc[s][3] += wsc1 * __fmaf_rn(ds1.y, NEG_BIAS, (float) cacc[s][3] * ds1.x);
        }
        __syncthreads();
    }

    if (my_slab_valid) {
        const int r0 = my_slab_id * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int s = 0; s < N_SLICES; ++s) {
            const int col0 = s * 8 + t * 2 + 0;
            const int col1 = col0 + 1;
            if constexpr (IS_MOE) {
                if (col0 < tile_cnt) {
                    const int64_t yoff0 = s_yoff[col0];
                    if (r0 < M) Y[yoff0 + r0] = acc[s][0];
                    if (r1 < M) Y[yoff0 + r1] = acc[s][2];
                }
                if (col1 < tile_cnt) {
                    const int64_t yoff1 = s_yoff[col1];
                    if (r0 < M) Y[yoff1 + r0] = acc[s][1];
                    if (r1 < M) Y[yoff1 + r1] = acc[s][3];
                }
            } else {
                const int n0 = nbase + col0;
                const int n1 = nbase + col1;
                if constexpr (SPLIT_K) {
                    if (r0 < M && n0 < N) atomicAdd(&Y[(int64_t) n0 * M + r0], acc[s][0]);
                    if (r0 < M && n1 < N) atomicAdd(&Y[(int64_t) n1 * M + r0], acc[s][1]);
                    if (r1 < M && n0 < N) atomicAdd(&Y[(int64_t) n0 * M + r1], acc[s][2]);
                    if (r1 < M && n1 < N) atomicAdd(&Y[(int64_t) n1 * M + r1], acc[s][3]);
                } else {
                    if (r0 < M && n0 < N) Y[(int64_t) n0 * M + r0] = acc[s][0];
                    if (r0 < M && n1 < N) Y[(int64_t) n1 * M + r0] = acc[s][1];
                    if (r1 < M && n0 < N) Y[(int64_t) n0 * M + r1] = acc[s][2];
                    if (r1 < M && n1 < N) Y[(int64_t) n1 * M + r1] = acc[s][3];
                }
            }
        }
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) d_tiles; (void) d_ntiles;
    (void) sorted_xrow; (void) sorted_yoff; (void) Y; (void) M; (void) N; (void) K; (void) expert_stride_bytes; (void) swizzle_gm;
#endif
}

template <int SPAN>
static void launch_prep_q8_1(
        const float * X_f32, int8_t * X_q8, float2 * X_ds,
        int K, int ne11, int ne12, int N_rows,
        int64_t s11, int64_t s12, int64_t s13,
        cudaStream_t stream) {
    const int nblk = K / SPAN;
    if (nblk <= 0 || N_rows <= 0) {
        return;
    }
    const int grid_y = (N_rows < 65535) ? N_rows : 65535;
    const dim3 grid(nblk, grid_y);
    if (ggml_cuda_amp_qptx_on()) {
        k_aif25v3_prep_q8_1<SPAN, true><<<grid, 32, 0, stream>>>(X_f32, X_q8, X_ds, K, ne11, ne12, N_rows, s11, s12, s13);
    } else {
        k_aif25v3_prep_q8_1<SPAN, false><<<grid, 32, 0, stream>>>(X_f32, X_q8, X_ds, K, ne11, ne12, N_rows, s11, s12, s13);
    }
}

static void launch_moe_bucket(
        ggml_cuda_pool & pool,
        const char * ids_data, int64_t ids_nb0, int64_t ids_nb1,
        int n_ids, int n_tok, int n_exp, int ne11, int tile_max,
        int64_t y_nb1, int64_t y_nb2,
        MoeTile * d_tiles, int32_t * d_ntiles,
        int32_t * d_sorted_xrow, int64_t * d_sorted_yoff,
        cudaStream_t stream) {
    if (n_exp <= MOE_SMEM_MAX_EXP) {
        k_aif25v3_moe_bucket_smem<<<1, 256, 0, stream>>>(
            ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, ne11, tile_max,
            y_nb1, y_nb2, d_tiles, d_ntiles, d_sorted_xrow, d_sorted_yoff);
        return;
    }
    const int n_routes     = n_ids * n_tok;
    const int route_blocks = (n_routes + 255) / 256;
    ggml_cuda_pool_alloc<int32_t> d_counts(pool, (size_t) n_exp + 1);
    ggml_cuda_pool_alloc<int32_t> d_cursors(pool, (size_t) n_exp + 1);
    CUDA_CHECK(cudaMemsetAsync(d_counts.get(), 0, ((size_t) n_exp + 1) * sizeof(int32_t), stream));
    k_aif25v3_moe_count<<<route_blocks, 256, 0, stream>>>(
        ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, d_counts.get());
    k_aif25v3_moe_prefix_tiles<<<1, 1, 0, stream>>>(
        d_counts.get(), d_cursors.get(), d_tiles, d_ntiles, n_exp, tile_max);
    k_aif25v3_moe_scatter<<<route_blocks, 256, 0, stream>>>(
        ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, ne11, y_nb1, y_nb2,
        d_cursors.get(), d_sorted_xrow, d_sorted_yoff);
}

template <int SPAN>
static void dispatch_dense_slice(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, cudaStream_t stream) {
    const int nch = K >> 7;
    const bool allow_splitk = aif25v3_env_on("GGML_CUDA_AIF25_V3_SPLITK", true);
    const bool use_splitk   = allow_splitk && M <= 6144 && K >= 4096 && nch >= 8;
    const int  amp_ef_mode  = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef       = (amp_ef_mode != 0);
    const bool amp_ef256    = (amp_ef_mode == 1);

    if (allow_splitk && ggml_cuda_amp_aif25_try(W, X_q8, X_ds, Y, M, K, N, SPAN, stream)) {
        return;
    }

    if (allow_splitk && N >= 1 && N <= 8 &&
            ggml_cuda_aif25_fast_dense_try(ctx, SPAN, W, X_q8, X_ds, Y, M, K, N, stream)) {
        g_aif25v3_fire[(N == 1) ? 0 : 2].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (N == 1) {
        const int ng = M >> 4;
        if (use_splitk) {
            // Zero-memset, zero-atomic wide-warp K-splitting for M in (1024, 6144]!
            if (M > 2560 && nch >= 16) {
                if (amp_ef) k_aif25v3_decode_t1<SPAN, false, 8, false, true ><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif25v3_decode_t1<SPAN, false, 8, false, false><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            } else if (M > 1024 && nch >= 32) {
                if (amp_ef) k_aif25v3_decode_t1<SPAN, false, 16, false, true ><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif25v3_decode_t1<SPAN, false, 16, false, false><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            } else {
                CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) M * sizeof(float), stream));
                if (amp_ef) k_aif25v3_decode_t1<SPAN, false, 4, true, true ><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif25v3_decode_t1<SPAN, false, 4, true, false><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            }
            g_aif25v3_fire[1].fetch_add(1, std::memory_order_relaxed);
        } else {
            if (amp_ef) k_aif25v3_decode_t1<SPAN, false, 4, false, true ><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
            else        k_aif25v3_decode_t1<SPAN, false, 4, false, false><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            g_aif25v3_fire[0].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (N <= 8) {
        const int ng = M >> 4;
        const bool ef = aif25v3_verify_fast_on() || amp_ef;
        if (use_splitk) {
            if (M > 2560 && nch >= 16) {
                if (ef) k_aif25v3_decode_t8_imma<SPAN, 8, false, true ><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
                else    k_aif25v3_decode_t8_imma<SPAN, 8, false, false><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            } else if (M > 1024 && nch >= 32) {
                if (ef) k_aif25v3_decode_t8_imma<SPAN, 16, false, true ><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
                else    k_aif25v3_decode_t8_imma<SPAN, 16, false, false><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            } else {
                CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
                if (ef) k_aif25v3_decode_t8_imma<SPAN, 4, true, true ><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
                else    k_aif25v3_decode_t8_imma<SPAN, 4, true, false><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            }
            g_aif25v3_fire[3].fetch_add(1, std::memory_order_relaxed);
        } else {
            if (ef) k_aif25v3_decode_t8_imma<SPAN, 4, false, true ><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
            else    k_aif25v3_decode_t8_imma<SPAN, 4, false, false><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            g_aif25v3_fire[2].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (N <= 16) {
        if (M <= 4096) {
            const int ng = M >> 4;
            const int ny = (N + 7) >> 3;
            const bool ef = aif25v3_verify_fast_on();
            if (ef) k_aif25v3_decode_t8_imma<SPAN, 4, false, true ><<<dim3(ng, ny), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            else    k_aif25v3_decode_t8_imma<SPAN, 4, false, false><<<dim3(ng, ny), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            g_aif25v3_fire[2].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (use_splitk) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
            const dim3 grid((M + 63) / 64, 2);
            k_aif25v3_prefill_imma<SPAN, 16, false, true><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        } else {
            const dim3 grid((M + 63) / 64, 1);
            k_aif25v3_prefill_imma<SPAN, 16, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        }
        g_aif25v3_fire[4].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (N <= 32) {
        if (use_splitk) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
            const dim3 grid((M + 63) / 64, 2);
            k_aif25v3_prefill_imma<SPAN, 32, false, true><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        } else {
            const dim3 grid((M + 63) / 64, 1);
            k_aif25v3_prefill_imma<SPAN, 32, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        }
        g_aif25v3_fire[4].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int64_t w_tile_b = 4LL * (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const bool swiz_on = ggml_cuda_amp_l2_swizzle_on();

    if (N <= 64) {
        if (M <= 4096) {
            const int gm = (M + 63) / 64;
            const int gn = (N + 31) / 32;
            const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 32LL * K) : 0;
            const dim3 grid(gm, gn);
            k_aif25v3_prefill_imma<SPAN, 32, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
            g_aif25v3_fire[4].fetch_add(1, std::memory_order_relaxed);
        } else {
            const int gm = (M + 63) / 64;
            const int gn = (N + 63) / 64;
            const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 64LL * K) : 0;
            const dim3 grid(gm, gn);
            k_aif25v3_prefill_imma<SPAN, 64, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
            g_aif25v3_fire[5].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (ggml_cuda_aif_v3_igemm_try(ctx, /*is_35=*/false, SPAN, W, X_q8, X_ds, Y, M, N, K, stream)) {
        g_aif25v3_fire[6].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (aif25v3_env_on("GGML_CUDA_AIF25_V3_PREFILL_BN128", true) && (M > 4096 || N > 128)) {
        const int gm = (M + 63) / 64;
        const int gn = (N + 127) / 128;
        const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 128LL * K) : 0;
        const dim3 grid(gm, gn);
        k_aif25v3_prefill_imma<SPAN, 128, false, false><<<grid, 128, 0, stream>>>(
            W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
        g_aif25v3_fire[6].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int gm = (M + 63) / 64;
    const int gn = (N + 63) / 64;
    const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 64LL * K) : 0;
    const dim3 grid(gm, gn);
    k_aif25v3_prefill_imma<SPAN, 64, false, false><<<grid, 128, 0, stream>>>(
        W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
    g_aif25v3_fire[5].fetch_add(1, std::memory_order_relaxed);
}

// Shared ai_prep_cache helper for AIF25_V3 (layout 11) and AIF25_V3_128 (layout 10).
// Disjoint from ai4.cu (0..7) and ai65-verify-fast.cu (8..9); capture-safe retire-on-grow!
static constexpr size_t AIF25_PREP_CACHE_DEFAULT_BYTES = 256u << 10;
static constexpr size_t AIF25_PREP_CACHE_MAX_BYTES     = 1u << 20;
static constexpr int    AIF25_PREP_CACHE_MAX_ROWS      = 32;

template <int SPAN>
static void prep_q8_1_cached(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        int K, int ne11, int ne12, int N_rows,
        int64_t s11, int64_t s12, int64_t s13,
        ggml_cuda_pool_alloc<int8_t> & qa,
        ggml_cuda_pool_alloc<float2> & dsa,
        int8_t * & q_out,
        float2 * & ds_out) {
    const int nch      = K >> 7;
    const size_t ds_b  = GGML_PAD((size_t) N_rows * (size_t) nch * sizeof(float2), 256);
    const size_t bytes = ds_b + (size_t) N_rows * (size_t) K;
    const int layout   = (SPAN == 256 ? 1 : 0) | (5 << 1);
    const bool cacheable = aif25v3_verify_fast_on() && aif25v3_prep_cache_on() &&
                           src1 != nullptr && ggml_is_contiguous(src1) &&
                           !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
                           N_rows > 0 && N_rows <= AIF25_PREP_CACHE_MAX_ROWS &&
                           bytes <= AIF25_PREP_CACHE_MAX_BYTES;
    if (cacheable) {
        const bool alias = (src1->op == GGML_OP_RESHAPE || src1->op == GGML_OP_VIEW) &&
                           src1->src[0] != nullptr && src1->src[0]->data == src1->data &&
                           ggml_is_contiguous(src1->src[0]);
        auto & pc = ctx.ai_prep_cache;
        ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
        for (auto & c : pc.entries) {
            const bool key_match = (c.src1 == src1) || (alias && c.src1 == src1->src[0]);
            if (c.epoch == ctx.graph_epoch && key_match && c.data == src1->data &&
                    c.n_rows == N_rows && c.k == K && c.layout == layout &&
                    c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
                e = &c;
                break;
            }
        }
        if (e != nullptr) {
            e->last_use = ++pc.tick;
            ctx.fusion_stats.ai_prep_hits++;
            ds_out = reinterpret_cast<float2 *>(e->ptr);
            q_out  = reinterpret_cast<int8_t *>(e->ptr + ds_b);
            return;
        }
        e = &pc.entries[0];
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (c.last_use < e->last_use) {
                e = &c;
            }
        }
        if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
            if (e->ptr != nullptr) {
                pc.retired.push_back({ e->ptr, e->cap, e->dev });
            }
            const size_t alloc_sz = std::max(AIF25_PREP_CACHE_DEFAULT_BYTES, bytes);
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
            e->cap = alloc_sz;
            e->dev = ctx.device;
        }
        e->src1     = src1;
        e->data     = src1->data;
        e->epoch    = ctx.graph_epoch;
        e->n_rows   = N_rows;
        e->k        = K;
        e->layout   = layout;
        e->last_use = ++pc.tick;
        ds_out = reinterpret_cast<float2 *>(e->ptr);
        q_out  = reinterpret_cast<int8_t *>(e->ptr + ds_b);
        launch_prep_q8_1<SPAN>(
            (const float *) src1->data, q_out, ds_out,
            K, ne11, ne12, N_rows, s11, s12, s13, ctx.stream());
        ctx.fusion_stats.ai_prep_runs++;
        return;
    }

    if (ggml_cuda_q4_v10_b2_fuse_enabled() && src1 != nullptr && ggml_is_contiguous(src1) &&
            s11 == K && N_rows > AIF25_PREP_CACHE_MAX_ROWS &&
            ctx.curr_stream_no == 0 && !ctx.scratch_borrowed) {
        char * pf_ptr = nullptr;
        const int pf_rc = ggml_cuda_pf_act_acquire(
            ctx, GGML_CUDA_PF_ACT_AIF_V3, SPAN,
            src1->data, (size_t) N_rows * (size_t) K * sizeof(float),
            N_rows, K, K, bytes, ds_b, pf_ptr);
        if (pf_rc >= 0) {
            ds_out = reinterpret_cast<float2 *>(pf_ptr);
            q_out  = reinterpret_cast<int8_t *>(pf_ptr + ds_b);
            if (pf_rc == 0) {
                launch_prep_q8_1<SPAN>(
                    (const float *) src1->data, q_out, ds_out,
                    K, ne11, ne12, N_rows, s11, s12, s13, ctx.stream());
                ctx.fusion_stats.ai_prep_runs++;
            } else {
                ctx.fusion_stats.ai_prep_hits++;
            }
            return;
        }
    }

    qa.alloc((size_t) N_rows * (size_t) K);
    dsa.alloc((size_t) N_rows * (size_t) nch);
    q_out  = qa.get();
    ds_out = dsa.get();
    launch_prep_q8_1<SPAN>(
        (const float *) src1->data, q_out, ds_out,
        K, ne11, ne12, N_rows, s11, s12, s13, ctx.stream());
}

template <int SPAN>
static void dispatch_moe(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    const int K        = (int) src0->ne[0];
    const int M        = (int) src0->ne[1];
    const int n_exp    = (int) src0->ne[2];
    const int n_ids    = (int) ids->ne[0];
    const int n_tok    = (int) ids->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int act_cols = ne11 * n_tok;
    const int n_routes = n_ids * n_tok;
    if (M <= 0 || n_routes <= 0 || K < SPAN) return;

    cudaStream_t stream = ctx.stream();
    const int64_t s11        = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12        = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13        = src1->nb[3] / (int64_t) sizeof(float);
    const int64_t y_nb1      = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2      = (int64_t) (dst->nb[2] / sizeof(float));
    const int64_t exp_stride = (int64_t) src0->nb[2];

    ggml_cuda_pool_alloc<int8_t> x_q8_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> x_ds_alloc(ctx.pool());
    int8_t * x_q8_ptr = nullptr;
    float2 * x_ds_ptr = nullptr;
    prep_q8_1_cached<SPAN>(ctx, src1, K, ne11, n_tok, act_cols, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);

    const uint8_t * W = (const uint8_t *) src0->data;
    float * Y         = (float *) dst->data;
    const int  amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef      = (amp_ef_mode != 0);
    const bool amp_ef256   = (amp_ef_mode == 1);

    if constexpr (SPAN == 256) {
        if (ggml_cuda_q4_v10_aif_dgroup_try(ctx, src0, x_q8_ptr, x_ds_ptr, ids, dst, M, K, n_exp, n_ids, n_tok, ne11)) {
            g_aif25v3_fire[8].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (ctx.nano_mmid2_force == 0 && ggml_cuda_nano_aif25_down_try(ctx, src0, x_q8_ptr, x_ds_ptr, ids, dst, M, K, n_exp, n_ids, n_tok, ne11)) {
            g_aif25v3_fire[8].fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // Path 1: T = 1 direct MoE decode (zero bucketizer, direct ids read, 3-warp dp4a)
    if (n_tok == 1) {
        const int ng = M >> 4;
        if (amp_ef) {
            k_aif25v3_decode_t1<SPAN, true, 3, false, true><<<dim3(ng, n_ids), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data,
                ids->nb[0], n_exp, ne11, Y, M, K, exp_stride, y_nb1, amp_ef256);
        } else {
            k_aif25v3_decode_t1<SPAN, true, 3, false, false><<<dim3(ng, n_ids), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data,
                ids->nb[0], n_exp, ne11, Y, M, K, exp_stride, y_nb1, false);
        }
        g_aif25v3_fire[7].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Path 2: T = 2..5 (n_routes <= 64) single-launch inline warp-ballot dedup + 8-route IMMA
    // T >= 6 (including T=8!) routes through SMEM bucketizer + tile_imma (no dup CTA waste!)
    if (n_tok <= 5 && n_routes <= 64 && aif25v3_env_on("GGML_CUDA_AIF25_V3_MOE_BALLOT", true)) {
        const int ng = M >> 4;
        if (amp_ef) {
            k_aif25v3_moe_ballot_dedup<SPAN, 3, true><<<dim3(ng, n_routes), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data, Y,
                M, K, n_exp, n_ids, n_tok, ne11,
                exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, amp_ef256);
        } else {
            k_aif25v3_moe_ballot_dedup<SPAN, 3, false><<<dim3(ng, n_routes), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data, Y,
                M, K, n_exp, n_ids, n_tok, ne11,
                exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, false);
        }
        g_aif25v3_fire[8].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int   n_exp_heur = ggml_mmid_heur_n_exp(dst, n_exp);
    const float avg_tok    = (float) n_routes / (float) std::max(1, n_exp_heur);

    ggml_cuda_pool_alloc<int32_t> d_sorted_xrow(ctx.pool(), (size_t) n_routes);
    ggml_cuda_pool_alloc<int64_t> d_sorted_yoff(ctx.pool(), (size_t) n_routes);
    ggml_cuda_pool_alloc<int32_t> d_ntiles(ctx.pool(), 1);

    // Path 3: low avg tokens/expert (<= 6.0, incl. T=8..64 Inkling/FN) or MOE_BALLOT=0 fallback
    if (avg_tok <= 6.0f) {
        constexpr int TILE_MAX = 8;
        const int max_tiles = std::min(n_routes, n_exp + 1 + n_routes / TILE_MAX);
        ggml_cuda_pool_alloc<MoeTile> d_tiles(ctx.pool(), (size_t) max_tiles);

        launch_moe_bucket(
            ctx.pool(), (const char *) ids->data, ids->nb[0], ids->nb[1],
            n_ids, n_tok, n_exp, ne11, TILE_MAX, y_nb1, y_nb2,
            d_tiles.get(), d_ntiles.get(), d_sorted_xrow.get(), d_sorted_yoff.get(), stream);

        const int ng = M >> 4;
        if (amp_ef && n_tok <= 8) {
            k_aif25v3_moe_tile_imma<SPAN, 3, true><<<dim3(ng, max_tiles), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
                d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, K, exp_stride, amp_ef256);
        } else {
            k_aif25v3_moe_tile_imma<SPAN, 3, false><<<dim3(ng, max_tiles), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
                d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, K, exp_stride, false);
        }
        g_aif25v3_fire[9].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Path 4: medium/high avg tokens/expert — SMEM bucketizer + matched BN={16, 32, 64} IMMA prefill
    const int BN = (avg_tok <= 14.0f) ? 16 : ((avg_tok <= 40.0f) ? 32 : 64);
    const int max_tiles = std::min(n_routes, n_exp + 1 + n_routes / BN);
    ggml_cuda_pool_alloc<MoeTile> d_tiles(ctx.pool(), (size_t) max_tiles);

    launch_moe_bucket(
        ctx.pool(), (const char *) ids->data, ids->nb[0], ids->nb[1],
        n_ids, n_tok, n_exp, ne11, BN, y_nb1, y_nb2,
        d_tiles.get(), d_ntiles.get(), d_sorted_xrow.get(), d_sorted_yoff.get(), stream);

    const dim3 grid((M + 63) / 64, max_tiles);
    if (BN == 16) {
        k_aif25v3_prefill_imma<SPAN, 16, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif25v3_fire[10].fetch_add(1, std::memory_order_relaxed);
    } else if (BN == 32) {
        k_aif25v3_prefill_imma<SPAN, 32, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif25v3_fire[10].fetch_add(1, std::memory_order_relaxed);
    } else {
        k_aif25v3_prefill_imma<SPAN, 64, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif25v3_fire[11].fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace aif25v3

bool ggml_cuda_aif25_v3_supported(const ggml_tensor * op, int cc) {
    if (!aif25v3_env_on("GGML_CUDA_AIF25_V3", true)) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (!a || !b || !ggml_is_aif25_v3(a->type) || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int span = ggml_aif25_v3_span(a->type);
    if (a->nb[0] != ggml_element_size(a) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (a->ne[0] < span || (a->ne[0] % span) != 0 || a->ne[1] <= 0 || (a->ne[1] % AIF25_V3_SLAB_ROWS) != 0) {
        return false;
    }
    if (b->ne[0] != a->ne[0] || op->ne[0] != a->ne[1]) {
        return false;
    }
    const size_t expected_nb1 = ggml_row_size(a->type, a->ne[0]);
    if (a->nb[1] != expected_nb1) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] > 0 && a->ne[3] > 0 &&
               b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0 &&
               a->nb[2] >= a->nb[1] * (size_t) a->ne[1] && (a->nb[2] % 16) == 0 &&
               a->nb[3] >= a->nb[2] * (size_t) a->ne[2] && (a->nb[3] % 16) == 0;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        const bool a_rows_dense = a->ne[3] == 1 &&
            a->nb[2] >= a->nb[1] * (size_t) a->ne[1] && (a->nb[2] % 16) == 0 &&
            a->nb[3] == a->nb[2] * (size_t) a->ne[2];
        return op->src[3] == nullptr && a_rows_dense && ids != nullptr && ids->type == GGML_TYPE_I32 &&
               b->ne[3] == 1 && b->ne[2] == ids->ne[1] && (b->ne[1] == 1 || b->ne[1] == ids->ne[0]) &&
               op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1];
    }
    return false;
}

bool ggml_cuda_aif25_v3_id_needs_sync(int cc, enum ggml_type type) {
    (void) cc;
    (void) type;
    return false; // 100% device-side routing, capture-safe, zero host sync
}

void ggml_cuda_op_mul_mat_aif25_v3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int span  = ggml_aif25_v3_span(src0->type);
    const int K     = (int) src0->ne[0];
    const int M     = (int) src0->ne[1];
    const int ne02  = (int) src0->ne[2];
    const int ne03  = (int) src0->ne[3];
    const int ne11  = (int) src1->ne[1];
    const int ne12  = (int) src1->ne[2];
    const int ne13  = (int) src1->ne[3];
    const int N_tot = ne11 * ne12 * ne13;
    const int nch   = K >> 7;
    if (M <= 0 || N_tot <= 0 || K < span) return;

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    ggml_cuda_pool_alloc<int8_t> x_q8_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> x_ds_alloc(ctx.pool());
    int8_t * x_q8_ptr = nullptr;
    float2 * x_ds_ptr = nullptr;
    if (span == 256) {
        aif25v3::prep_q8_1_cached<256>(ctx, src1, K, ne11, ne12, N_tot, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    } else {
        aif25v3::prep_q8_1_cached<128>(ctx, src1, K, ne11, ne12, N_tot, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    }

    const uint8_t * W = (const uint8_t *) src0->data;
    float * Y         = (float *) dst->data;

    if (ne02 == 1 && ne03 == 1) {
        if (span == 256) aif25v3::dispatch_dense_slice<256>(ctx, W, x_q8_ptr, x_ds_ptr, Y, M, K, N_tot, stream);
        else             aif25v3::dispatch_dense_slice<128>(ctx, W, x_q8_ptr, x_ds_ptr, Y, M, K, N_tot, stream);
        return;
    }

    // General 3D/4D GQA broadcast path
    const int r2 = ne12 / ne02;
    const int r3 = ne13 / ne03;
    const int n_slice = ne11 * r2;
    for (int i13 = 0; i13 < ne13; ++i13) {
        const int i03 = i13 / r3;
        for (int i02 = 0; i02 < ne02; ++i02) {
            const uint8_t * w_sl = W + (size_t) i02 * src0->nb[2] + (size_t) i03 * src0->nb[3];
            const int64_t row0   = ((int64_t) i13 * ne12 + (int64_t) i02 * r2) * ne11;
            const int8_t * xq_sl = x_q8_ptr + row0 * K;
            const float2 * xd_sl = x_ds_ptr + row0 * nch;
            float * y_sl         = Y + row0 * M;
            if (span == 256) aif25v3::dispatch_dense_slice<256>(ctx, w_sl, xq_sl, xd_sl, y_sl, M, K, n_slice, stream);
            else             aif25v3::dispatch_dense_slice<128>(ctx, w_sl, xq_sl, xd_sl, y_sl, M, K, n_slice, stream);
        }
    }
}

bool ggml_cuda_aif25_v3_dense_glu_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate,
        const ggml_tensor * up,
        ggml_tensor * glu) {
    if (!aif25v3_env_on("GGML_CUDA_AIF25_V3", true) || !aif25v3_verify_fast_on()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (!gate || !up || !glu ||
            gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    int glu_tag = -1;
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:       glu_tag = aif25v3::AIF25_GLU_SWIGLU;       break;
        case GGML_GLU_OP_GEGLU:        glu_tag = aif25v3::AIF25_GLU_GEGLU;        break;
        case GGML_GLU_OP_SWIGLU_OAI:   glu_tag = aif25v3::AIF25_GLU_SWIGLU_OAI;   break;
        case GGML_GLU_OP_SWIGLU_CLAMP: glu_tag = aif25v3::AIF25_GLU_SWIGLU_CLAMP; break;
        default: return false;
    }
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    if (!wg || !wu || !src1 || up->src[1] != src1) {
        return false;
    }
    if (!ggml_is_aif25_v3(wg->type) || wu->type != wg->type) {
        return false;
    }
    if (!wg->buffer || wg->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
            !wu->buffer || wu->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
        return false;
    }
    const int span = ggml_aif25_v3_span(wg->type);
    const int64_t K = wg->ne[0];
    const int64_t M = wg->ne[1];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (N < 1 || N > aif25v3::AIF25_PREP_CACHE_MAX_ROWS || K < span || K > INT32_MAX || (K % span) != 0 ||
            M <= 0 || M > INT32_MAX || (M % AIF25_V3_SLAB_ROWS) != 0 ||
            wu->ne[0] != K || wu->ne[1] != M || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            wu->ne[2] != 1 || wu->ne[3] != 1 || src1->ne[0] != K ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            glu->ne[0] != M || ggml_nelements(glu) != M * N ||
            !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu)) {
        return false;
    }
    // Disallow output aliasing activation input
    const uintptr_t g0 = (uintptr_t) glu->data;
    const uintptr_t x0 = (uintptr_t) src1->data;
    if (g0 < x0 + ggml_nbytes(src1) && x0 < g0 + ggml_nbytes(glu)) {
        return false;
    }

    const int ne11 = (int) src1->ne[1];
    const int ne12 = (int) src1->ne[2];
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    ggml_cuda_pool_alloc<int8_t> x_q8_alloc(ctx.pool());
    ggml_cuda_pool_alloc<float2> x_ds_alloc(ctx.pool());
    int8_t * x_q8_ptr = nullptr;
    float2 * x_ds_ptr = nullptr;
    if (span == 256) {
        aif25v3::prep_q8_1_cached<256>(ctx, src1, (int) K, ne11, ne12, (int) N, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    } else {
        aif25v3::prep_q8_1_cached<128>(ctx, src1, (int) K, ne11, ne12, (int) N, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    }

    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);
    const uint8_t * Wg = (const uint8_t *) wg->data;
    const uint8_t * Wu = (const uint8_t *) wu->data;
    float * Yg         = (float *) glu->data;
    cudaStream_t stream = ctx.stream();
    const int ng = (int) (M >> 4);

    if (N == 1) {
        if (span == 256) {
            aif25v3::k_aif25v3_dense_glu_t1<256, 4><<<dim3(ng, 1), 128, 0, stream>>>(
                Wg, Wu, x_q8_ptr, x_ds_ptr, Yg, (int) M, (int) K, glu_tag, alpha, limit);
        } else {
            aif25v3::k_aif25v3_dense_glu_t1<128, 4><<<dim3(ng, 1), 128, 0, stream>>>(
                Wg, Wu, x_q8_ptr, x_ds_ptr, Yg, (int) M, (int) K, glu_tag, alpha, limit);
        }
    } else {
        const int ny = (int) ((N + 7) >> 3);
        if (span == 256) {
            aif25v3::k_aif25v3_dense_glu_t8_imma<256, 4><<<dim3(ng, ny), 128, 0, stream>>>(
                Wg, Wu, x_q8_ptr, x_ds_ptr, Yg, (int) M, (int) K, (int) N, glu_tag, alpha, limit);
        } else {
            aif25v3::k_aif25v3_dense_glu_t8_imma<128, 4><<<dim3(ng, ny), 128, 0, stream>>>(
                Wg, Wu, x_q8_ptr, x_ds_ptr, Yg, (int) M, (int) K, (int) N, glu_tag, alpha, limit);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    g_aif25v3_fire[12].fetch_add(1, std::memory_order_relaxed);
    ctx.fusion_stats.ai_fuse_dense_glu++;
    return true;
}

void ggml_cuda_op_mul_mat_id_aif25_v3(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int span = ggml_aif25_v3_span(src0->type);
    if (span == 256) {
        aif25v3::dispatch_moe<256>(ctx, src0, src1, ids, dst);
    } else if (span == 128) {
        aif25v3::dispatch_moe<128>(ctx, src0, src1, ids, dst);
    }
}

static size_t aif25v3_moe_ds_bytes(int64_t rows, int64_t K) {
    const int64_t nch = K >> 7;
    return GGML_PAD((size_t) rows * (size_t) nch * sizeof(float2), (size_t) 256);
}

size_t ggml_cuda_moe_aif25_v3_act_bytes(int64_t rows, int64_t K) {
    if (rows <= 0 || K < 128 || (K & 127) != 0) {
        return 0;
    }
    return aif25v3_moe_ds_bytes(rows, K) + (size_t) rows * (size_t) K * sizeof(int8_t);
}

void ggml_cuda_moe_aif25_v3_quantize(
        ggml_type type, const float * x, int64_t rows, int64_t K, char * out, cudaStream_t stream) {
    const int span = ggml_aif25_v3_span(type);
    GGML_ASSERT(span == 256 || span == 128);
    GGML_ASSERT(rows > 0 && K >= span && (K % span) == 0 && x != nullptr && out != nullptr);
    const size_t ds_b = aif25v3_moe_ds_bytes(rows, K);
    float2 * ds_out   = reinterpret_cast<float2 *>(out);
    int8_t * q_out    = reinterpret_cast<int8_t *>(out + ds_b);
    if (span == 256) {
        aif25v3::launch_prep_q8_1<256>(x, q_out, ds_out, (int) K, (int) rows, 1, (int) rows, K, rows * K, rows * K, stream);
    } else {
        aif25v3::launch_prep_q8_1<128>(x, q_out, ds_out, (int) K, (int) rows, 1, (int) rows, K, rows * K, rows * K, stream);
    }
}

static bool aif25v3_cuda_enabled() {
    static const bool enabled = aif25v3_env_on("GGML_CUDA_AIF25_V3", true);
    return enabled;
}

bool ggml_cuda_moe_aif25_v3_table_supported(ggml_type type, int64_t K, int64_t M, int64_t n_tok, int cc) {
    if (!aif25v3_cuda_enabled()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int span = ggml_aif25_v3_span(type);
    return span != 0 && K >= span && (K % span) == 0 &&
           M > 0 && (M % AIF25_V3_SLAB_ROWS) == 0 && (M / AIF25_V3_SLAB_ROWS) <= 32767 &&
           n_tok >= 1 && n_tok <= 64;
}

bool ggml_cuda_moe_aif25_v3_table_mmv(
        const void * const * table, ggml_type type, const char * act, const int32_t * ids,
        float * dst, int64_t K, int64_t M, int64_t n_used, int64_t n_tok, int64_t ne11,
        int64_t ids_stride, int n_expert, const uint8_t * filter, int filter_val, cudaStream_t stream,
        const void * const * table2, float * dst2, const uint8_t * filter2) {
    if (!table || !act || !ids || !dst || !aif25v3_cuda_enabled()) {
        return false;
    }
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || K < span || (K % span) != 0 || M <= 0 || (M % AIF25_V3_SLAB_ROWS) != 0) {
        return false;
    }
    if ((table2 != nullptr) != (dst2 != nullptr)) {
        return false;
    }
    if (n_used < 1 || n_used > 64 || n_tok < 1 || n_tok > 64 || ne11 < 1 || ne11 > n_used ||
        ids_stride < n_used || n_expert < 1) {
        return false;
    }
    const int64_t ng       = M >> 4;
    const int64_t gx       = table2 ? (2 * ng) : ng;
    const int64_t n_routes = n_used * n_tok;
    if (gx > 65535 || n_routes > 65535) {
        return false;
    }

    const int64_t act_rows = ne11 * n_tok;
    const size_t  ds_b     = aif25v3_moe_ds_bytes(act_rows, K);
    const float2 * x_ds    = reinterpret_cast<const float2 *>(act);
    const int8_t * x_q8    = reinterpret_cast<const int8_t *>(act + ds_b);

    const int  amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef      = (amp_ef_mode != 0) && (n_tok <= 8);
    const bool amp_ef256   = (amp_ef_mode == 1);

    if (n_tok == 1) {
        const dim3 grid((unsigned) gx, (unsigned) n_used);
        if (span == 256) {
            if (amp_ef) aif25v3::k_aif25v3_moe_table_t1<256, 4, true ><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif25v3::k_aif25v3_moe_table_t1<256, 4, false><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, false);
        } else {
            if (amp_ef) aif25v3::k_aif25v3_moe_table_t1<128, 4, true ><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif25v3::k_aif25v3_moe_table_t1<128, 4, false><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, false);
        }
    } else {
        const dim3 grid((unsigned) gx, (unsigned) n_routes);
        if (span == 256) {
            if (amp_ef) aif25v3::k_aif25v3_moe_table_mmv<256, 3, true ><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif25v3::k_aif25v3_moe_table_mmv<256, 3, false><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, false);
        } else {
            if (amp_ef) aif25v3::k_aif25v3_moe_table_mmv<128, 3, true ><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif25v3::k_aif25v3_moe_table_mmv<128, 3, false><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, false);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_moe_aif25_v3_slot_mmv(
        const void * pool_slab, ggml_type type, const char * act, const int32_t * slot_ids,
        const int32_t * act_map, float * dst, int64_t K, int64_t M, int64_t expert_stride,
        int n_hits, int act_rows, cudaStream_t stream) {
    if (!pool_slab || !act || !slot_ids || !dst || !aif25v3_cuda_enabled()) {
        return false;
    }
    const int span = ggml_aif25_v3_span(type);
    if (span == 0 || K < span || (K % span) != 0 || M <= 0 || (M % AIF25_V3_SLAB_ROWS) != 0 ||
        n_hits < 1 || n_hits > 65535 || act_rows < 1 || expert_stride < (int64_t) (ggml_row_size(type, K) * (size_t) M)) {
        return false;
    }
    const int64_t ng = M >> 4;
    if (ng > 65535) {
        return false;
    }

    const size_t  ds_b  = aif25v3_moe_ds_bytes(act_rows, K);
    const float2 * x_ds = reinterpret_cast<const float2 *>(act);
    const int8_t * x_q8 = reinterpret_cast<const int8_t *>(act + ds_b);

    const int  amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef      = (amp_ef_mode != 0) && (act_rows <= 64);
    const bool amp_ef256   = (amp_ef_mode == 1);
    const dim3 grid((unsigned) ng, (unsigned) n_hits);
    if (span == 256) {
        if (amp_ef) {
            aif25v3::k_aif25v3_moe_cache_slot_mmv<256, 3, true><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, amp_ef256);
        } else {
            aif25v3::k_aif25v3_moe_cache_slot_mmv<256, 3, false><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, false);
        }
    } else {
        if (amp_ef) {
            aif25v3::k_aif25v3_moe_cache_slot_mmv<128, 3, true><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, amp_ef256);
        } else {
            aif25v3::k_aif25v3_moe_cache_slot_mmv<128, 3, false><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, false);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

extern "C" {

uint64_t ggml_cuda_aif25_v3_fire_count(int which) {
    if (which < 0 || which >= AIF25V3_NUM_FIRES) {
        return 0;
    }
    return g_aif25v3_fire[which].load(std::memory_order_relaxed);
}

void ggml_cuda_aif25_v3_reset_fire_count(void) {
    for (int i = 0; i < AIF25V3_NUM_FIRES; ++i) {
        g_aif25v3_fire[i].store(0, std::memory_order_relaxed);
    }
}

void * ggml_cuda_aif25_v3_backend_stream(ggml_backend_t backend) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) backend;
    return nullptr;
#else
    if (!backend || !backend->context) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    return (void *) ctx->stream();
#endif
}

bool ggml_cuda_moe_aif25_v3_selftest(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) device;
    return false;
#else
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    CUDA_CHECK(cudaSetDevice(device));

    auto check_routes = [](const std::vector<float> & ref, const std::vector<float> & got,
                           const std::vector<bool> & expect_zero, int64_t M, int64_t n_routes,
                           const char * tag) -> bool {
        for (int64_t r = 0; r < n_routes; ++r) {
            double err2 = 0.0, ref2 = 0.0;
            for (int64_t m = 0; m < M; ++m) {
                const float g = got[(size_t) r * M + m];
                const float e = ref[(size_t) r * M + m];
                if (!std::isfinite(g)) {
                    fprintf(stderr, "[aif25v3-selftest] %s FAIL: non-finite output at route=%lld row=%lld\n",
                            tag, (long long) r, (long long) m);
                    return false;
                }
                if (expect_zero[(size_t) r] && g != 0.0f) {
                    fprintf(stderr, "[aif25v3-selftest] %s FAIL: expected exact 0.0f at route=%lld row=%lld got=%g\n",
                            tag, (long long) r, (long long) m, (double) g);
                    return false;
                }
                const double d = (double) g - (double) e;
                err2 += d * d;
                ref2 += (double) e * (double) e;
            }
            if (!expect_zero[(size_t) r]) {
                const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
                if (rel > 2e-2) {
                    fprintf(stderr, "[aif25v3-selftest] %s FAIL: route=%lld rel_l2=%.5f > 0.02\n",
                            tag, (long long) r, rel);
                    return false;
                }
            }
        }
        return true;
    };

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    for (ggml_type wtype : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        const int64_t K      = (wtype == GGML_TYPE_AIF25_V3) ? 512 : 384;
        const int64_t M      = 48; // 3 slabs
        const int     n_exp  = 8;
        const size_t  exp_b  = ggml_row_size(wtype, K) * (size_t) M;
        const size_t  n_slab = (size_t) (M / 16);

        // Generate 8 distinct valid AIF25_V3 experts directly (<1 ms, avoiding 65536-state Viterbi) + exact F32 dequant
        std::vector<uint8_t> h_w((size_t) n_exp * exp_b);
        std::vector<float>   h_w_deq((size_t) n_exp * (size_t) M * (size_t) K);
        const size_t bb = (wtype == GGML_TYPE_AIF25_V3) ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
        uint64_t st = (uint64_t) wtype * 0x9E3779B97F4A7C15ULL ^ 0xA1F253ULL;
        auto next_u64 = [&]() -> uint64_t {
            st += 0x9E3779B97F4A7C15ULL;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        const size_t nblk = h_w.size() / bb;
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t * blk = h_w.data() + b * bb;
            ggml_fp16_t * d = reinterpret_cast<ggml_fp16_t *>(blk);
            for (int i = 0; i < 16; ++i) {
                d[i] = ggml_fp32_to_fp16(0.004f + 0.016f * (float)(next_u64() & 0xFFFFu) / 65535.0f);
            }
            uint64_t * pay = reinterpret_cast<uint64_t *>(blk + AIF25_V3_SCALE_BYTES);
            const size_t n64 = (bb - AIF25_V3_SCALE_BYTES) / sizeof(uint64_t);
            for (size_t w = 0; w < n64; ++w) { pay[w] = next_u64(); }
        }
        if (!ggml_aif25_v3_validate_data(wtype, h_w.data(), h_w.size())) { return false; }
        for (int e = 0; e < n_exp; ++e) {
            for (size_t g = 0; g < n_slab; ++g) {
                if (!ggml_aif25_v3_dequantize_slab(wtype, h_w.data() + (size_t) e * exp_b, K, (int64_t) g,
                        h_w_deq.data() + ((size_t) e * M + g * 16) * K)) {
                    return false;
                }
            }
        }

        uint8_t * d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        // Build two tables with independent NULL entries: table1[3]=nullptr, table2[5]=nullptr
        std::vector<const void *> h_t1(n_exp), h_t2(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            h_t1[e] = (e == 3) ? nullptr : (const void *) (d_w + (size_t) e * exp_b);
            h_t2[e] = (e == 5) ? nullptr : (const void *) (d_w + (size_t) ((e + 1) % n_exp) * exp_b);
        }
        const void ** d_t1 = nullptr;
        const void ** d_t2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t1, (size_t) n_exp * sizeof(void *)));
        CUDA_CHECK(cudaMalloc(&d_t2, (size_t) n_exp * sizeof(void *)));
        CUDA_CHECK(cudaMemcpy(d_t1, h_t1.data(), (size_t) n_exp * sizeof(void *), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_t2, h_t2.data(), (size_t) n_exp * sizeof(void *), cudaMemcpyHostToDevice));

        auto ref_dot = [&](int e_idx, const float * x_row, float * out_row) {
            const float * wr = h_w_deq.data() + (size_t) e_idx * (size_t) M * (size_t) K;
            for (int64_t m = 0; m < M; ++m) {
                double acc = 0.0;
                const float * row = wr + (size_t) m * (size_t) K;
                for (int64_t k = 0; k < K; ++k) { acc += (double) row[k] * (double) x_row[k]; }
                out_row[m] = (float) acc;
            }
        };

        // --- Test A: T=1 fast dp4a table path (paired table1+table2, null entries, -1, and OOB >= n_exp) ---
        {
            const int n_used = 8;
            const std::vector<int32_t> h_ids = { 0, 3, 5, -1, n_exp, n_exp + 4, 2, 7 };
            std::vector<float> h_x((size_t) K);
            for (int64_t k = 0; k < K; ++k) { h_x[(size_t) k] = 0.21f * std::cos((float) k * 0.029f); }

            float * d_x = nullptr;
            char  * d_act = nullptr;
            int32_t * d_ids = nullptr;
            float * d_y1 = nullptr, * d_y2 = nullptr;
            const size_t act_b = ggml_cuda_moe_aif25_v3_act_bytes(1, K);
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_act, act_b));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_y1, (size_t) n_used * M * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_y2, (size_t) n_used * M * sizeof(float)));
            std::vector<float> h_nan((size_t) n_used * M, nan_v);
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y1, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y2, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice));

            ggml_cuda_moe_aif25_v3_quantize(wtype, d_x, 1, K, d_act, nullptr);
            const bool ok = ggml_cuda_moe_aif25_v3_table_mmv(
                d_t1, wtype, d_act, d_ids, d_y1, K, M, n_used, 1, 1, n_used, n_exp,
                nullptr, 0, nullptr, d_t2, d_y2, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got1(h_nan.size()), got2(h_nan.size());
            CUDA_CHECK(cudaMemcpy(got1.data(), d_y1, got1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got2.data(), d_y2, got2.size() * sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<float> ref1(h_nan.size(), 0.0f), ref2(h_nan.size(), 0.0f);
            std::vector<bool> z1(n_used, false), z2(n_used, false);
            for (int r = 0; r < n_used; ++r) {
                const int e = h_ids[r];
                if (e < 0 || e >= n_exp || h_t1[e] == nullptr) { z1[r] = true; }
                else { ref_dot(e, h_x.data(), ref1.data() + (size_t) r * M); }
                if (e < 0 || e >= n_exp || h_t2[e] == nullptr) { z2[r] = true; }
                else { ref_dot((e + 1) % n_exp, h_x.data(), ref2.data() + (size_t) r * M); }
            }
            CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_y1)); CUDA_CHECK(cudaFree(d_y2));
            if (!ok ||
                !check_routes(ref1, got1, z1, M, n_used, "table-T1-y1") ||
                !check_routes(ref2, got2, z2, M, n_used, "table-T1-y2")) {
                CUDA_CHECK(cudaFree(d_t1)); CUDA_CHECK(cudaFree(d_t2)); CUDA_CHECK(cudaFree(d_w));
                return false;
            }
        }

        // --- Test B: T=12, n_used=8 -> 96 > 64 routes with 40 > 32 hits on expert 0, null entry, -1, OOB ---
        {
            const int n_used = 8, n_tok = 12, n_routes = n_used * n_tok; // 96 > 64
            std::vector<int32_t> h_ids(n_routes);
            for (int t = 0; t < n_tok; ++t) {
                for (int u = 0; u < n_used; ++u) {
                    const int r = t * n_used + u;
                    if (u < 3 || (u == 3 && t < 4)) {
                        h_ids[r] = 0;          // 40 > 32 hits on expert 0 (multi-wave ballot + >8 IMMA chunks)
                    } else if (u == 4 && t == 5) {
                        h_ids[r] = 3;          // table1[3] == nullptr
                    } else if (u == 5 && t == 7) {
                        h_ids[r] = -1;         // negative id
                    } else if (u == 6 && t == 9) {
                        h_ids[r] = n_exp + 2;  // OOB id >= n_exp
                    } else {
                        h_ids[r] = (t + u) % n_exp;
                    }
                }
            }
            std::vector<float> h_x((size_t) n_tok * (size_t) K);
            for (size_t i = 0; i < h_x.size(); ++i) { h_x[i] = 0.18f * std::sin((float) i * 0.017f + 0.3f); }

            float * d_x = nullptr;
            char  * d_act = nullptr;
            int32_t * d_ids = nullptr;
            float * d_y = nullptr;
            const size_t act_b = ggml_cuda_moe_aif25_v3_act_bytes(n_tok, K);
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_act, act_b));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_routes * M * sizeof(float)));
            std::vector<float> h_nan((size_t) n_routes * M, nan_v);
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice));

            ggml_cuda_moe_aif25_v3_quantize(wtype, d_x, n_tok, K, d_act, nullptr);
            const bool ok = ggml_cuda_moe_aif25_v3_table_mmv(
                d_t1, wtype, d_act, d_ids, d_y, K, M, n_used, n_tok, 1, n_used, n_exp,
                nullptr, 0, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got(h_nan.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ref(h_nan.size(), 0.0f);
            std::vector<bool> z(n_routes, false);
            for (int r = 0; r < n_routes; ++r) {
                const int e = h_ids[r];
                const int tt = r / n_used;
                if (e < 0 || e >= n_exp || h_t1[e] == nullptr) { z[r] = true; }
                else { ref_dot(e, h_x.data() + (size_t) tt * K, ref.data() + (size_t) r * M); }
            }
            CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_y));
            if (!ok || !check_routes(ref, got, z, M, n_routes, "table-T12-96routes")) {
                CUDA_CHECK(cudaFree(d_t1)); CUDA_CHECK(cudaFree(d_t2)); CUDA_CHECK(cudaFree(d_w));
                return false;
            }
        }

        // --- Test C: Host-slot kernel with act_map == nullptr (j % act_rows), slot=-1, and 72 > 64 hits (40 > 32 on slot 0) ---
        {
            const int n_hits = 72, act_rows = 12;
            std::vector<int32_t> h_slots(n_hits);
            for (int j = 0; j < n_hits; ++j) {
                if (j < 40) { h_slots[j] = 0; }
                else if (j == 45 || j == 71) { h_slots[j] = -1; }
                else { h_slots[j] = j % n_exp; }
            }
            std::vector<float> h_x((size_t) act_rows * (size_t) K);
            for (size_t i = 0; i < h_x.size(); ++i) { h_x[i] = 0.23f * std::cos((float) i * 0.021f); }

            float * d_x = nullptr;
            char  * d_act = nullptr;
            int32_t * d_slots = nullptr;
            float * d_y = nullptr;
            const size_t act_b = ggml_cuda_moe_aif25_v3_act_bytes(act_rows, K);
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_act, act_b));
            CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t) n_hits * M * sizeof(float)));
            std::vector<float> h_nan((size_t) n_hits * M, nan_v);
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice));

            ggml_cuda_moe_aif25_v3_quantize(wtype, d_x, act_rows, K, d_act, nullptr);
            const bool ok = ggml_cuda_moe_aif25_v3_slot_mmv(
                d_w, wtype, d_act, d_slots, nullptr, d_y, K, M, (int64_t) exp_b, n_hits, act_rows, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got(h_nan.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ref(h_nan.size(), 0.0f);
            std::vector<bool> z(n_hits, false);
            for (int j = 0; j < n_hits; ++j) {
                const int s = h_slots[j];
                if (s < 0) { z[j] = true; }
                else { ref_dot(s, h_x.data() + (size_t) (j % act_rows) * K, ref.data() + (size_t) j * M); }
            }
            CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_act)); CUDA_CHECK(cudaFree(d_slots)); CUDA_CHECK(cudaFree(d_y));
            if (!ok || !check_routes(ref, got, z, M, n_hits, "slot-noactmap-72hits")) {
                CUDA_CHECK(cudaFree(d_t1)); CUDA_CHECK(cudaFree(d_t2)); CUDA_CHECK(cudaFree(d_w));
                return false;
            }
        }

        CUDA_CHECK(cudaFree(d_t1));
        CUDA_CHECK(cudaFree(d_t2));
        CUDA_CHECK(cudaFree(d_w));
    }
    return true;
#endif
}

} // extern "C"
