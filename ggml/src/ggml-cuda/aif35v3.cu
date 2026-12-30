// =================================================================================================
// GGML_TYPE_AIF35_V3 (SPAN=256, 3.5625 bpw) & GGML_TYPE_AIF35_V3_128 (SPAN=128, 3.6250 bpw)
// Zero-SMEM, Zero-Table Packed 4-Way SIMD Irwin-Hall (IH4-4b) — Standalone NVIDIA Ampere (SM >= 8.0)
//   - 7 bits/pair circular trellis (14 x u32 = 56 B/row/chunk, 896 B/slab-chunk = 56 x 16 B cp.async)
//   - Zero-SMEM register-only 17-op IH4-4b quad decoder -> 4 unsigned bytes in [0..60], bias -30.0
//   - Shares exact transposed Q8_1 (t, kg, h) activation layout & ai_prep_cache slot with AIF25_V3
//   - Native id < 0 route skipping across all 4 MoE paths (decode T=1, ballot T=2..5, tile IMMA, prefill)
//   - Zero-spill (STACK:0, LOCAL:0) across all decode, IMMA, MoE, and prefill kernels
// =================================================================================================

#include "aif35v3.cuh"
#include "aif35-fast-dense.cuh"
#include "aif-v3-igemm.cuh"
#include "../ggml-nano-mmid2.h"
#include "q4fast-v10-moe.cuh"
#include "pf-wave1-cache.cuh"
#include "common.cuh"
#include "ampere-opt.cuh"
#include "ggml-aif35v3.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static constexpr int AIF35V3_NUM_FIRES = 12;

static std::atomic<uint64_t> g_aif35v3_fire[AIF35V3_NUM_FIRES] = {
    {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
};

static inline bool aif35v3_env_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return default_on;
    }
    return std::atoi(v) != 0;
}

static inline bool aif35v3_prep_cache_on() {
    static const bool on =
        aif35v3_env_on("LLAMA_KAIFUSE", true) &&
        aif35v3_env_on("GGML_CUDA_AI_PREP_CACHE", true);
    return on;
}

} // namespace

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_aif35_v3_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_op_mul_mat_aif35_v3(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIF35_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_op_mul_mat_id_aif35_v3(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_TYPE_AIF35_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_aif35_v3_id_needs_sync(int, enum ggml_type) {
    return false;
}

size_t ggml_cuda_moe_aif35_v3_act_bytes(int64_t, int64_t) {
    return 0;
}

void ggml_cuda_moe_aif35_v3_quantize(ggml_type, const float *, int64_t, int64_t, char *, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIF35_V3 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_moe_aif35_v3_table_supported(ggml_type, int64_t, int64_t, int64_t, int) {
    return false;
}

bool ggml_cuda_moe_aif35_v3_table_mmv(
        const void * const *, ggml_type, const char *, const int32_t *,
        float *, int64_t, int64_t, int64_t, int64_t, int64_t,
        int64_t, int, const uint8_t *, int, cudaStream_t,
        const void * const *, float *, const uint8_t *) {
    return false;
}

bool ggml_cuda_moe_aif35_v3_slot_mmv(
        const void *, ggml_type, const char *, const int32_t *,
        const int32_t *, float *, int64_t, int64_t, int64_t,
        int, int, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

namespace aif35v3 {

static constexpr uint32_t AIF_MUL_A = AIF35_V3_IH4_MUL_A; // 0xAA73876Bu -> u0 in [0..60]
static constexpr uint32_t AIF_MUL_B = AIF35_V3_IH4_MUL_B; // 0xC3CCD12Du -> u1 in [0..60]
static constexpr float    NEG_BIAS  = -AIF35_V3_IH4_BIAS; // -30.0f
static constexpr int      CH_BYTES  = AIF35_V3_CHUNK_BYTES; // 896 B = 16 rows x 56 B = 56 x 16 B
static constexpr int      SC_BYTES  = AIF35_V3_SCALE_BYTES; // 32 B  = 16 x FP16
static constexpr uint32_t ROW8_OFF  = 8u * AIF35_V3_ROW_CHUNK_BYTES; // 448 B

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t turbo_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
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

static __device__ __forceinline__ void cp_async_ca16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

static __device__ __forceinline__ void cp_async_cg16(uint32_t sm_addr, const void * src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm_addr), "l"(src_gmem) : "memory");
}

template <bool EF>
static __device__ __forceinline__ void aif35v3_cp_chunk896(
        uint32_t sm_cp0, uint32_t sm_cp1, const uint8_t * pp, int lane, bool is_lane24,
        uint64_t l2_pol, bool ef256) {
    if constexpr (EF) {
        // Both passes are >=256 B contiguous (512 B + 384 B).
        if (ef256) {
            amp_cp_async_cg16_ef256_u32(sm_cp0, pp + lane * 16, l2_pol);
            if (is_lane24) amp_cp_async_cg16_ef256_u32(sm_cp1, pp + 512 + lane * 16, l2_pol);
        } else {
            amp_cp_async_cg16_ef_u32(sm_cp0, pp + lane * 16, l2_pol);
            if (is_lane24) amp_cp_async_cg16_ef_u32(sm_cp1, pp + 512 + lane * 16, l2_pol);
        }
    } else {
        (void) l2_pol; (void) ef256;
        cp_async_ca16(sm_cp0, pp + lane * 16);
        if (is_lane24) cp_async_ca16(sm_cp1, pp + 512 + lane * 16);
    }
}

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

// Zero-SMEM Register-Only IH4-4b Quad Decoder: 2 states (s0, s1) -> 4 unsigned bytes [0..60]
// Directly consumable by both __dp4a and mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (all <= 60 < 128).
static __device__ __forceinline__ uint32_t decode_quad_ih4(uint32_t s0, uint32_t s1) {
    const uint32_t a0  = s0 * AIF_MUL_A;
    const uint32_t b0  = s0 * AIF_MUL_B;
    const uint32_t a1  = s1 * AIF_MUL_A;
    const uint32_t b1  = s1 * AIF_MUL_B;
    const uint32_t ab0 = turbo_prmt(a0, b0, 0x7632u);
    const uint32_t ab1 = turbo_prmt(a1, b1, 0x7632u);
    const uint32_t n0  = (ab0 & 0x0F0F0F0Fu) + ((ab0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t n1  = (ab1 & 0x0F0F0F0Fu) + ((ab1 >> 4) & 0x0F0F0F0Fu);
    return turbo_prmt(n0, n1, 0x6420u) + turbo_prmt(n0, n1, 0x7531u);
}

static __device__ __forceinline__ uint32_t decode_window_1q(uint32_t f) {
    return decode_quad_ih4(f & 0xFFFFu, (f >> 7) & 0xFFFFu);
}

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
// =================================================================================================
template <int RB, bool QPTX = false>
__global__ void __launch_bounds__(32, 16)
k_aif35v3_prep_q8_1(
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
    }
#else
    (void) X_f32; (void) X_q8; (void) X_ds; (void) K; (void) ne11; (void) ne12; (void) N_rows;
    (void) s11; (void) s12; (void) s13;
#endif
}

// =================================================================================================
// MoE Fast Single-CTA Shared-Memory Bucketizer (n_exp <= 1024: 1 launch, 0 memset)
// =================================================================================================
static constexpr int MOE_SMEM_MAX_EXP = 1024;

__global__ void __launch_bounds__(256, 2)
k_aif35v3_moe_bucket_smem(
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

// Warp-coalesced skipped-route SMEM bucketizer for B2 prefill (cuts 32x atomic collisions on s_cnt[n_exp]/s_cur[n_exp]).
__global__ void __launch_bounds__(256, 2)
k_aif35v3_moe_bucket_smem_b2(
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
    const int lane      = tid & 31;
    const int n_buckets = n_exp + 1;
    const int n_routes  = n_ids * n_tok;

    for (int b = tid; b < n_buckets; b += 256) {
        s_cnt[b] = 0;
    }
    __syncthreads();

    for (int base = 0; base < n_routes; base += 256) {
        const int r = base + tid;
        int bucket = -1;
        if (r < n_routes) {
            const int s = r % n_ids;
            const int t = r / n_ids;
            const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
            bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
        }
        const bool is_skip = (bucket == n_exp);
        const uint32_t skip_mask = __ballot_sync(0xffffffffu, is_skip);
        if (is_skip) {
            if (lane == (__ffs(skip_mask) - 1)) {
                atomicAdd(&s_cnt[n_exp], __popc(skip_mask));
            }
        } else if (bucket >= 0) {
            atomicAdd(&s_cnt[bucket], 1);
        }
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

    for (int base = 0; base < n_routes; base += 256) {
        const int r = base + tid;
        int bucket = -1;
        int s = 0, t = 0;
        if (r < n_routes) {
            s = r % n_ids;
            t = r / n_ids;
            const int32_t eid = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
            bucket = (eid >= 0 && eid < n_exp) ? eid : n_exp;
        }
        const bool is_skip = (bucket == n_exp);
        const uint32_t skip_mask = __ballot_sync(0xffffffffu, is_skip);
        int32_t skip_base = 0;
        if (skip_mask != 0u) {
            const int leader = __ffs(skip_mask) - 1;
            if (lane == leader) {
                skip_base = atomicAdd(&s_cur[n_exp], __popc(skip_mask));
            }
            skip_base = __shfl_sync(0xffffffffu, skip_base, leader);
        }
        if (r < n_routes) {
            const int32_t pos = is_skip
                ? (skip_base + __popc(skip_mask & ((1u << lane) - 1u)))
                : atomicAdd(&s_cur[bucket], 1);
            sorted_xrow[pos] = (s % ne11) + t * ne11;
            sorted_yoff[pos] = (int64_t) s * y_nb1 + (int64_t) t * y_nb2;
        }
    }
#else
    (void) ids; (void) ids_nb0; (void) ids_nb1; (void) n_ids; (void) n_tok; (void) n_exp;
    (void) ne11; (void) tile_max; (void) y_nb1; (void) y_nb2;
    (void) d_tiles; (void) d_ntiles; (void) sorted_xrow; (void) sorted_yoff;
#endif
}

__global__ void k_aif35v3_moe_count(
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

__global__ void k_aif35v3_moe_prefix_tiles(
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

__global__ void k_aif35v3_moe_scatter(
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
// KERNEL 1: T = 1 Dense & MoE Direct Decode (dp4a, 2x LDG.128 X, 56x16B cp.async)
// =================================================================================================
template <int SPAN, bool IS_MOE, int WARPS, bool SPLIT_K = false, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 8 : ((WARPS <= 8) ? (24 / WARPS) : 2))
k_aif35v3_decode_t1(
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

    // Union payload ring & reduction buffer: 5,376 B (3w) / 7,168 B (4w) / 14,336 B (8w) / 28,672 B (16w)
    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][14];
        float    red[WARPS][16][4];
    } smem;

    constexpr uint32_t SB = (uint32_t) CH_BYTES; // 896 B
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1; // 0, 3, 7, 10
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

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

    const int8_t * xq_cur  = xq_ptr  + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds_cur = xds_ptr + ch_me;
    const bool is_lane24   = (lane < 24);
    const float bias_t     = (t == 0) ? NEG_BIAS : 0.0f;
    const uint64_t l2_pol  = EF ? amp_l2_policy_evict_first() : 0ull;

    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif35v3_cp_chunk896<EF>(sm_cp0, sm_cp1, pp, lane, is_lane24, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc0 = 0.0f, acc1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, uint32_t we, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        const uint32_t u3 = __funnelshift_r(wd, we, sh0);
        int dp = 0;

        dp = __dp4a((int) decode_window_1q(u0),                               x_lo.x, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u0, u1, 14u)),     x_lo.y, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u0, u1, 28u)),     x_lo.z, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u1, u2, 10u)),     x_lo.w, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u1, u2, 24u)),     x_hi.x, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u2, u3,  6u)),     x_hi.y, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u2, u3, 20u)),     x_hi.z, dp);
        dp = __dp4a((int) decode_window_1q(u3 >> 2u),                         x_hi.w, dp);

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
            aif35v3_cp_chunk896<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane24, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        st_sc.advance();

        const int dp0 = eval_row(lds_u32(sm_wa + off), lds_u32(sm_wa + off + 4u),
                                 lds_u32(sm_wa + off + 8u), lds_u32(sm_wa + off + 12u),
                                 lds_u32(sm_we + off), x_lo, x_hi);
        const int dp1 = eval_row(lds_u32(sm_wa + off + ROW8_OFF), lds_u32(sm_wa + off + ROW8_OFF + 4u),
                                 lds_u32(sm_wa + off + ROW8_OFF + 8u), lds_u32(sm_wa + off + ROW8_OFF + 12u),
                                 lds_u32(sm_we + off + ROW8_OFF), x_lo, x_hi);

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
// =================================================================================================
template <int SPAN, int WARPS, bool SPLIT_K = false, bool EVICT_FIRST = false>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 8) ? (24 / WARPS) : 2)
k_aif35v3_decode_t8_imma(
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

    __shared__ __align__(16) union {
        uint32_t pay[WARPS][2][16][14];
        float    out[WARPS][8][16];
    } smem;

    constexpr uint32_t SB = (uint32_t) CH_BYTES;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1;
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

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
    const int8_t * xb_cur   = X_q8 + (int64_t) tok_b * K + (int64_t) ch_me * 128 + t * 32;
    const float2 * xds0_cur = X_ds + (int64_t) tok_c0 * nch + ch_me;
    const float2 * xds1_cur = X_ds + (int64_t) tok_c1 * nch + ch_me;
    const bool is_lane24 = (lane < 24);
    const uint64_t l2_pol = EVICT_FIRST ? amp_l2_policy_evict_first() : 0ull;

    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif35v3_cp_chunk896<EVICT_FIRST>(sm_cp0, sm_cp1, pp, lane, is_lane24, l2_pol, ef256);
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
            aif35v3_cp_chunk896<EVICT_FIRST>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane24, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        st_sc.advance();

        const uint32_t a0 = lds_u32(sm_wa + off),       b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u),  d0 = lds_u32(sm_wa + off + 12u);
        const uint32_t e0 = lds_u32(sm_we + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);
        const uint32_t u3_0 = __funnelshift_r(d0, e0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + ROW8_OFF),       b1 = lds_u32(sm_wa + off + ROW8_OFF + 4u);
        const uint32_t c1 = lds_u32(sm_wa + off + ROW8_OFF + 8u),  d1 = lds_u32(sm_wa + off + ROW8_OFF + 12u);
        const uint32_t e1 = lds_u32(sm_we + off + ROW8_OFF);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);
        const uint32_t u3_1 = __funnelshift_r(d1, e1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        fa[0] = decode_window_1q(u0_0);
        fa[2] = decode_window_1q(__funnelshift_r(u0_0, u1_0, 14u));
        fa[1] = decode_window_1q(u0_1);
        fa[3] = decode_window_1q(__funnelshift_r(u0_1, u1_1, 14u));
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        fa[0] = decode_window_1q(__funnelshift_r(u0_0, u1_0, 28u));
        fa[2] = decode_window_1q(__funnelshift_r(u1_0, u2_0, 10u));
        fa[1] = decode_window_1q(__funnelshift_r(u0_1, u1_1, 28u));
        fa[3] = decode_window_1q(__funnelshift_r(u1_1, u2_1, 10u));
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        fa[0] = decode_window_1q(__funnelshift_r(u1_0, u2_0, 24u));
        fa[2] = decode_window_1q(__funnelshift_r(u2_0, u3_0,  6u));
        fa[1] = decode_window_1q(__funnelshift_r(u1_1, u2_1, 24u));
        fa[3] = decode_window_1q(__funnelshift_r(u2_1, u3_1,  6u));
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        fa[0] = decode_window_1q(__funnelshift_r(u2_0, u3_0, 20u));
        fa[2] = decode_window_1q(u3_0 >> 2u);
        fa[1] = decode_window_1q(__funnelshift_r(u2_1, u3_1, 20u));
        fa[3] = decode_window_1q(u3_1 >> 2u);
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

    __syncthreads();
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
// Shared 8-Route MoE IMMA Evaluator (used by ballot_dedup and tile_imma)
// =================================================================================================
template <int WARPS>
union MoeEvalSmem {
    uint32_t pay[WARPS][2][16][14];
    float    out[WARPS][8][16];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int SPAN, int WARPS, bool EF = false>
static __device__ __forceinline__ void aif35v3_moe_eval_imma8(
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

    constexpr uint32_t SB = (uint32_t) CH_BYTES;
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1;
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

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
    const bool is_lane24    = (lane < 24);
    const uint64_t l2_pol   = EF ? amp_l2_policy_evict_first() : 0ull;

    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif35v3_cp_chunk896<EF>(sm_cp0, sm_cp1, pp, lane, is_lane24, l2_pol, ef256);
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
            aif35v3_cp_chunk896<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane24, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xb_cur   += (int64_t) WARPS * 128;
        xds0_cur += WARPS;
        xds1_cur += WARPS;
        st_sc.advance();

        const uint32_t a0 = lds_u32(sm_wa + off),       b0 = lds_u32(sm_wa + off + 4u);
        const uint32_t c0 = lds_u32(sm_wa + off + 8u),  d0 = lds_u32(sm_wa + off + 12u);
        const uint32_t e0 = lds_u32(sm_we + off);
        const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
        const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
        const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);
        const uint32_t u3_0 = __funnelshift_r(d0, e0, sh0);

        const uint32_t a1 = lds_u32(sm_wa + off + ROW8_OFF),       b1 = lds_u32(sm_wa + off + ROW8_OFF + 4u);
        const uint32_t c1 = lds_u32(sm_wa + off + ROW8_OFF + 8u),  d1 = lds_u32(sm_wa + off + ROW8_OFF + 12u);
        const uint32_t e1 = lds_u32(sm_we + off + ROW8_OFF);
        const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
        const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
        const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);
        const uint32_t u3_1 = __funnelshift_r(d1, e1, sh0);

        int c[4] = { 0, 0, 0, 0 };
        uint32_t fa[4];

        fa[0] = decode_window_1q(u0_0);
        fa[2] = decode_window_1q(__funnelshift_r(u0_0, u1_0, 14u));
        fa[1] = decode_window_1q(u0_1);
        fa[3] = decode_window_1q(__funnelshift_r(u0_1, u1_1, 14u));
        mma_m16n8k32_s8(c, fa, xb_lo.x, xb_lo.y);

        fa[0] = decode_window_1q(__funnelshift_r(u0_0, u1_0, 28u));
        fa[2] = decode_window_1q(__funnelshift_r(u1_0, u2_0, 10u));
        fa[1] = decode_window_1q(__funnelshift_r(u0_1, u1_1, 28u));
        fa[3] = decode_window_1q(__funnelshift_r(u1_1, u2_1, 10u));
        mma_m16n8k32_s8(c, fa, xb_lo.z, xb_lo.w);

        fa[0] = decode_window_1q(__funnelshift_r(u1_0, u2_0, 24u));
        fa[2] = decode_window_1q(__funnelshift_r(u2_0, u3_0,  6u));
        fa[1] = decode_window_1q(__funnelshift_r(u1_1, u2_1, 24u));
        fa[3] = decode_window_1q(__funnelshift_r(u2_1, u3_1,  6u));
        mma_m16n8k32_s8(c, fa, xb_hi.x, xb_hi.y);

        fa[0] = decode_window_1q(__funnelshift_r(u2_0, u3_0, 20u));
        fa[2] = decode_window_1q(u3_0 >> 2u);
        fa[1] = decode_window_1q(__funnelshift_r(u2_1, u3_1, 20u));
        fa[3] = decode_window_1q(u3_1 >> 2u);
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

    __syncthreads();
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
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif35v3_moe_ballot_dedup(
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

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem;
    __shared__ int32_t s_act[MAX_MATCH];
    __shared__ int64_t s_y[MAX_MATCH];
    __shared__ int32_t s_cnt;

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
        aif35v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, done, cnt, mbase, M, K, nch, ef256);
    }
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) ids; (void) Y;
    (void) M; (void) K; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) expert_stride_bytes; (void) ids_nb0; (void) ids_nb1; (void) y_nb1; (void) y_nb2; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 3A: MoE Expert-Cache Slot-Table T=1 Direct Kernel (dp4a, single or paired table/dst)
//   - Reads per-expert device/mapped pointers from table[e] (and optional table2[e] in upper half of grid.x)
//   - Optional hit/miss/cpu-split expert filter: skips experts with filter[e] != filter_val without touching dst
//   - Null table[e] entries (bank placeholders) and invalid ids write 0.0f cleanly
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 8 : ((WARPS <= 8) ? (24 / WARPS) : 2))
k_aif35v3_moe_table_t1(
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
        uint32_t pay[WARPS][2][16][14];
        float    red[WARPS][16][4];
    } smem;

    constexpr uint32_t SB = (uint32_t) CH_BYTES; // 896 B
    const uint32_t sh0    = (uint32_t) (t & 1) << 4;
    const int w_base      = (t * 7) >> 1; // 0, 3, 7, 10
    const int w4_idx      = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_cp0 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + lane * 16u;
    const uint32_t sm_cp1 = __cvta_generic_to_shared(&smem.pay[warp][0][0][0]) + 512u + lane * 16u;
    const uint32_t sm_wa  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w_base]);
    const uint32_t sm_we  = __cvta_generic_to_shared(&smem.pay[warp][0][g][w4_idx]);

    const int nmy = (nch > warp) ? ((nch - warp + WARPS - 1) / WARPS) : 0;

    SpanStepper<SPAN, WARPS> st_cp, st_sc;
    st_cp.init(my_slab, warp);
    st_sc.init(my_slab, warp);

    const bool is_lane24  = (lane < 24);
    const float bias_t    = (t == 0) ? NEG_BIAS : 0.0f;
    const uint64_t l2_pol = EF ? amp_l2_policy_evict_first() : 0ull;

    if (nmy > 0) {
        const uint8_t * pp = st_cp.pay_ptr();
        aif35v3_cp_chunk896<EF>(sm_cp0, sm_cp1, pp, lane, is_lane24, l2_pol, ef256);
        cp_async_commit();
        st_cp.advance();
    }

    float acc0 = 0.0f, acc1 = 0.0f;

    auto eval_row = [&](uint32_t wa, uint32_t wb, uint32_t wc, uint32_t wd, uint32_t we, int4 x_lo, int4 x_hi) -> int {
        const uint32_t u0 = __funnelshift_r(wa, wb, sh0);
        const uint32_t u1 = __funnelshift_r(wb, wc, sh0);
        const uint32_t u2 = __funnelshift_r(wc, wd, sh0);
        const uint32_t u3 = __funnelshift_r(wd, we, sh0);
        int dp = 0;

        dp = __dp4a((int) decode_window_1q(u0),                           x_lo.x, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u0, u1, 14u)), x_lo.y, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u0, u1, 28u)), x_lo.z, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u1, u2, 10u)), x_lo.w, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u1, u2, 24u)), x_hi.x, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u2, u3,  6u)), x_hi.y, dp);
        dp = __dp4a((int) decode_window_1q(__funnelshift_r(u2, u3, 20u)), x_hi.z, dp);
        dp = __dp4a((int) decode_window_1q(u3 >> 2u),                     x_hi.w, dp);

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
            aif35v3_cp_chunk896<EF>(sm_cp0 + nxt, sm_cp1 + nxt, pp, lane, is_lane24, l2_pol, ef256);
            cp_async_commit();
            st_cp.advance();
        }

        xq_cur  += (int64_t) WARPS * 128;
        xds_cur += WARPS;
        st_sc.advance();

        const int dp0 = eval_row(lds_u32(sm_wa + off), lds_u32(sm_wa + off + 4u),
                                 lds_u32(sm_wa + off + 8u), lds_u32(sm_wa + off + 12u),
                                 lds_u32(sm_we + off), x_lo, x_hi);
        const int dp1 = eval_row(lds_u32(sm_wa + off + ROW8_OFF), lds_u32(sm_wa + off + ROW8_OFF + 4u),
                                 lds_u32(sm_wa + off + ROW8_OFF + 8u), lds_u32(sm_wa + off + ROW8_OFF + 12u),
                                 lds_u32(sm_we + off + ROW8_OFF), x_lo, x_hi);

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
//   - Parallel warp-ballot route collection in chunks of <= 32 (0 SMEM overflow for any n_routes)
//   - Total static SMEM at WARPS=3: 5,376 + 128 + 256 + 8 = 5,768 B (fits 8 blocks/SM in 48 KB)
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif35v3_moe_table_mmv(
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

    for (int base = 0; base < r0; base += 32) {
        const int j = base + lane;
        const bool dup = (j < r0) && (read_exp(j) == exp);
        if (__any_sync(0xffffffffu, dup)) {
            return;
        }
    }

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem; // 5,376 B at WARPS=3
    __shared__ int32_t s_act[32];                     //   128 B
    __shared__ int64_t s_y[32];                       //   256 B
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_next;                        // total 5,768 B (8 blocks/SM)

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
            aif35v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, cur_Y, smem, done, sub, mbase, M, K, nch, ef256);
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
//   - Parallel warp-ballot route collection in chunks of <= 32 (0 SMEM overflow for any n_hits)
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif35v3_moe_cache_slot_mmv(
        const uint8_t * __restrict__ pool_slab,
        const int8_t  * __restrict__ X_q8,
        const float2  * __restrict__ X_ds,
        const int32_t * __restrict__ slot_ids,
        const int32_t * __restrict__ act_map,
        float         * __restrict__ Y,
        int M, int K, int64_t expert_stride, int n_hits, int act_rows,
        bool ef256 = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng    = M >> 4;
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
            aif35v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, done, sub, mbase, M, K, nch, ef256);
        }
    }
#else
    (void) pool_slab; (void) X_q8; (void) X_ds; (void) slot_ids; (void) act_map; (void) Y;
    (void) M; (void) K; (void) expert_stride; (void) n_hits; (void) act_rows; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 4: Unified Indirect MoE Tile IMMA Kernel (T = 6..64 / avg_tok <= 6.0)
// =================================================================================================
template <int SPAN, int WARPS, bool EF = false>
__global__ void __launch_bounds__(WARPS * 32, 8)
k_aif35v3_moe_tile_imma(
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

    __shared__ __align__(16) MoeEvalSmem<WARPS> smem;
    __shared__ int32_t s_act[8];
    __shared__ int64_t s_y[8];

    if (tid < total_m && tid < 8) {
        s_act[tid] = sorted_xrow[tile.start + tid];
        s_y[tid]   = sorted_yoff[tile.start + tid];
    }
    __syncthreads();

    const int nch = K >> 7;
    const int64_t slab_stride = (int64_t) (nch / chunks_per_span<SPAN>()) * span_bytes<SPAN>();
    const uint8_t * my_slab   = W_slab + (int64_t) tile.eid * expert_stride_bytes + (int64_t) blockIdx.x * slab_stride;

    aif35v3_moe_eval_imma8<SPAN, WARPS, EF>(my_slab, X_q8, X_ds, s_act, s_y, Y, smem, 0, total_m, mbase, M, K, nch, ef256);
#else
    (void) W_slab; (void) X_q8; (void) X_ds; (void) d_tiles; (void) d_ntiles;
    (void) sorted_xrow; (void) sorted_yoff; (void) Y; (void) M; (void) K; (void) expert_stride_bytes; (void) ef256;
#endif
}

// =================================================================================================
// KERNEL 5: Unified Prefill & Medium-Batch IMMA.16832.S8 (BM=64, BN in {16, 32, 64, 128})
// =================================================================================================
template <int SPAN, int BN, bool IS_MOE, bool SPLIT_K = false>
__global__ void __launch_bounds__(128, (BN <= 32) ? 4 : ((BN == 64) ? 3 : 2))
k_aif35v3_prefill_imma(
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
        uint32_t pay[4][16][14]; // 3,584 B
        int8_t   xq[BN][144];    // 144 B/tok stride (8-byte aligned for LDS.64)
        float2   xds[BN];        // 128..1024 B
    };
    __shared__ __align__(16) Stage smem[2];

    const uint32_t sh0 = (uint32_t) (t & 1) << 4;
    const int w_base   = (t * 7) >> 1;
    const int w4_idx   = (w_base + 4 >= 14) ? (w_base + 4 - 14) : (w_base + 4);

    const uint32_t sm_wa = __cvta_generic_to_shared(&smem[0].pay[warp][g][w_base]);
    const uint32_t sm_we = __cvta_generic_to_shared(&smem[0].pay[warp][g][w4_idx]);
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
            if (lane < 24) cp_async_cg16(sm_wcp1 + soff, pp + 512 + lane * 16);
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

        if (my_slab_valid) {
            const half * sp  = reinterpret_cast<const half *>(my_slab + (int64_t) (ch / SC_N) * BLK_B);
            const float wsc0 = __half2float(__ldg(&sp[g]));
            const float wsc1 = __half2float(__ldg(&sp[g + 8]));

            const uint32_t a0 = lds_u32(sm_wa + soff),       b0 = lds_u32(sm_wa + soff + 4u);
            const uint32_t c0 = lds_u32(sm_wa + soff + 8u),  d0 = lds_u32(sm_wa + soff + 12u);
            const uint32_t e0 = lds_u32(sm_we + soff);
            const uint32_t u0_0 = __funnelshift_r(a0, b0, sh0);
            const uint32_t u1_0 = __funnelshift_r(b0, c0, sh0);
            const uint32_t u2_0 = __funnelshift_r(c0, d0, sh0);
            const uint32_t u3_0 = __funnelshift_r(d0, e0, sh0);

            const uint32_t a1 = lds_u32(sm_wa + soff + ROW8_OFF),       b1 = lds_u32(sm_wa + soff + ROW8_OFF + 4u);
            const uint32_t c1 = lds_u32(sm_wa + soff + ROW8_OFF + 8u),  d1 = lds_u32(sm_wa + soff + ROW8_OFF + 12u);
            const uint32_t e1 = lds_u32(sm_we + soff + ROW8_OFF);
            const uint32_t u0_1 = __funnelshift_r(a1, b1, sh0);
            const uint32_t u1_1 = __funnelshift_r(b1, c1, sh0);
            const uint32_t u2_1 = __funnelshift_r(c1, d1, sh0);
            const uint32_t u3_1 = __funnelshift_r(d1, e1, sh0);

            int cacc[N_SLICES][4];
#pragma unroll
            for (int s = 0; s < N_SLICES; ++s) {
                cacc[s][0] = cacc[s][1] = cacc[s][2] = cacc[s][3] = 0;
            }

            uint32_t fa[4];
#pragma unroll
            for (int kg = 0; kg < 4; ++kg) {
                uint32_t f0a, f0b, f1a, f1b;
                if (kg == 0) {
                    f0a = u0_0;                             f0b = __funnelshift_r(u0_0, u1_0, 14u);
                    f1a = u0_1;                             f1b = __funnelshift_r(u0_1, u1_1, 14u);
                } else if (kg == 1) {
                    f0a = __funnelshift_r(u0_0, u1_0, 28u); f0b = __funnelshift_r(u1_0, u2_0, 10u);
                    f1a = __funnelshift_r(u0_1, u1_1, 28u); f1b = __funnelshift_r(u1_1, u2_1, 10u);
                } else if (kg == 2) {
                    f0a = __funnelshift_r(u1_0, u2_0, 24u); f0b = __funnelshift_r(u2_0, u3_0,  6u);
                    f1a = __funnelshift_r(u1_1, u2_1, 24u); f1b = __funnelshift_r(u2_1, u3_1,  6u);
                } else {
                    f0a = __funnelshift_r(u2_0, u3_0, 20u); f0b = u3_0 >> 2u;
                    f1a = __funnelshift_r(u2_1, u3_1, 20u); f1b = u3_1 >> 2u;
                }
                fa[0] = decode_window_1q(f0a);
                fa[2] = decode_window_1q(f0b);
                fa[1] = decode_window_1q(f1a);
                fa[3] = decode_window_1q(f1b);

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
        k_aif35v3_prep_q8_1<SPAN, true><<<grid, 32, 0, stream>>>(X_f32, X_q8, X_ds, K, ne11, ne12, N_rows, s11, s12, s13);
    } else {
        k_aif35v3_prep_q8_1<SPAN, false><<<grid, 32, 0, stream>>>(X_f32, X_q8, X_ds, K, ne11, ne12, N_rows, s11, s12, s13);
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
        if (ggml_cuda_q4_v10_b2_fuse_enabled()) {
            k_aif35v3_moe_bucket_smem_b2<<<1, 256, 0, stream>>>(
                ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, ne11, tile_max,
                y_nb1, y_nb2, d_tiles, d_ntiles, d_sorted_xrow, d_sorted_yoff);
        } else {
            k_aif35v3_moe_bucket_smem<<<1, 256, 0, stream>>>(
                ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, ne11, tile_max,
                y_nb1, y_nb2, d_tiles, d_ntiles, d_sorted_xrow, d_sorted_yoff);
        }
        return;
    }
    const int n_routes     = n_ids * n_tok;
    const int route_blocks = (n_routes + 255) / 256;
    ggml_cuda_pool_alloc<int32_t> d_counts(pool, (size_t) n_exp + 1);
    ggml_cuda_pool_alloc<int32_t> d_cursors(pool, (size_t) n_exp + 1);
    CUDA_CHECK(cudaMemsetAsync(d_counts.get(), 0, ((size_t) n_exp + 1) * sizeof(int32_t), stream));
    k_aif35v3_moe_count<<<route_blocks, 256, 0, stream>>>(
        ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, d_counts.get());
    k_aif35v3_moe_prefix_tiles<<<1, 1, 0, stream>>>(
        d_counts.get(), d_cursors.get(), d_tiles, d_ntiles, n_exp, tile_max);
    k_aif35v3_moe_scatter<<<route_blocks, 256, 0, stream>>>(
        ids_data, ids_nb0, ids_nb1, n_ids, n_tok, n_exp, ne11, y_nb1, y_nb2,
        d_cursors.get(), d_sorted_xrow, d_sorted_yoff);
}

// Shares ai_prep_cache slot (layout 11 / 10) with AIF25_V3 because sign bits, WHT, and Q8_1 layout are identical!
static constexpr size_t AIF35_PREP_CACHE_DEFAULT_BYTES = 256u << 10;
static constexpr size_t AIF35_PREP_CACHE_MAX_BYTES     = 1u << 20;
static constexpr int    AIF35_PREP_CACHE_MAX_ROWS      = 32;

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
    const bool cacheable = aif35v3_prep_cache_on() &&
                           src1 != nullptr && ggml_is_contiguous(src1) &&
                           !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
                           N_rows > 0 && N_rows <= AIF35_PREP_CACHE_MAX_ROWS &&
                           bytes <= AIF35_PREP_CACHE_MAX_BYTES;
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
            const size_t alloc_sz = std::max(AIF35_PREP_CACHE_DEFAULT_BYTES, bytes);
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
            s11 == K && N_rows > AIF35_PREP_CACHE_MAX_ROWS &&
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
static void dispatch_dense_slice(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, const int8_t * X_q8, const float2 * X_ds, float * Y,
        int M, int K, int N, cudaStream_t stream) {
    const int nch = K >> 7;
    const bool allow_splitk = aif35v3_env_on("GGML_CUDA_AIF35_V3_SPLITK", true);
    const bool use_splitk   = allow_splitk && M <= 6144 && K >= 4096 && nch >= 8;
    const int  amp_ef_mode  = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef       = (amp_ef_mode != 0);
    const bool amp_ef256    = (amp_ef_mode == 1);

    if (N == 1) {
        if (ggml_cuda_aif35_fast_dense_t1_try(SPAN, W, X_q8, X_ds, Y, M, K, allow_splitk, use_splitk, stream)) {
            g_aif35v3_fire[use_splitk ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const int ng = M >> 4;
        if (use_splitk) {
            if (M > 2560 && nch >= 16) {
                if (amp_ef) k_aif35v3_decode_t1<SPAN, false, 8, false, true ><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif35v3_decode_t1<SPAN, false, 8, false, false><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            } else if (M > 1024 && nch >= 32) {
                if (amp_ef) k_aif35v3_decode_t1<SPAN, false, 16, false, true ><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif35v3_decode_t1<SPAN, false, 16, false, false><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            } else {
                CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) M * sizeof(float), stream));
                if (amp_ef) k_aif35v3_decode_t1<SPAN, false, 4, true, true ><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
                else        k_aif35v3_decode_t1<SPAN, false, 4, true, false><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            }
            g_aif35v3_fire[1].fetch_add(1, std::memory_order_relaxed);
        } else {
            if (amp_ef) k_aif35v3_decode_t1<SPAN, false, 4, false, true ><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, amp_ef256);
            else        k_aif35v3_decode_t1<SPAN, false, 4, false, false><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, nullptr, 0, 0, 1, Y, M, K, 0, M, false);
            g_aif35v3_fire[0].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (N <= 8) {
        if (ggml_cuda_aif35_fast_dense_t8_try(SPAN, W, X_q8, X_ds, Y, M, K, N, use_splitk, stream)) {
            g_aif35v3_fire[use_splitk ? 3 : 2].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const int ng = M >> 4;
        if (use_splitk) {
            if (M > 2560 && nch >= 16) {
                k_aif35v3_decode_t8_imma<SPAN, 8, false, true><<<dim3(ng, 1), 256, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
            } else if (M > 1024 && nch >= 32) {
                k_aif35v3_decode_t8_imma<SPAN, 16, false, true><<<dim3(ng, 1), 512, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
            } else {
                CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
                k_aif35v3_decode_t8_imma<SPAN, 4, true, true><<<dim3(ng, 2), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
            }
            g_aif35v3_fire[3].fetch_add(1, std::memory_order_relaxed);
        } else {
            k_aif35v3_decode_t8_imma<SPAN, 4, false, true><<<dim3(ng, 1), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, amp_ef256);
            g_aif35v3_fire[2].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (N <= 16) {
        if (M <= 4096) {
            if (ggml_cuda_aif35_fast_dense_t8_try(SPAN, W, X_q8, X_ds, Y, M, K, N, false, stream)) {
                g_aif35v3_fire[2].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            const int ng = M >> 4;
            const int ny = (N + 7) >> 3;
            k_aif35v3_decode_t8_imma<SPAN, 4, false, true><<<dim3(ng, ny), 128, 0, stream>>>(W, X_q8, X_ds, Y, M, K, N, false);
            g_aif35v3_fire[2].fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (use_splitk) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
            const dim3 grid((M + 63) / 64, 2);
            k_aif35v3_prefill_imma<SPAN, 16, false, true><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        } else {
            const dim3 grid((M + 63) / 64, 1);
            k_aif35v3_prefill_imma<SPAN, 16, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        }
        g_aif35v3_fire[4].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (N <= 32) {
        if (use_splitk) {
            CUDA_CHECK(cudaMemsetAsync(Y, 0, (size_t) N * (size_t) M * sizeof(float), stream));
            const dim3 grid((M + 63) / 64, 2);
            k_aif35v3_prefill_imma<SPAN, 32, false, true><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        } else {
            const dim3 grid((M + 63) / 64, 1);
            k_aif35v3_prefill_imma<SPAN, 32, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, 0);
        }
        g_aif35v3_fire[4].fetch_add(1, std::memory_order_relaxed);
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
            k_aif35v3_prefill_imma<SPAN, 32, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
            g_aif35v3_fire[4].fetch_add(1, std::memory_order_relaxed);
        } else {
            const int gm = (M + 63) / 64;
            const int gn = (N + 63) / 64;
            const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 64LL * K) : 0;
            const dim3 grid(gm, gn);
            k_aif35v3_prefill_imma<SPAN, 64, false, false><<<grid, 128, 0, stream>>>(
                W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
            g_aif35v3_fire[5].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }

    if (ggml_cuda_aif_v3_igemm_try(ctx, /*is_35=*/true, SPAN, W, X_q8, X_ds, Y, M, N, K, stream)) {
        g_aif35v3_fire[6].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (aif35v3_env_on("GGML_CUDA_AIF35_V3_PREFILL_BN128", true) && (M > 4096 || N > 128)) {
        const int gm = (M + 63) / 64;
        const int gn = (N + 127) / 128;
        const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 128LL * K) : 0;
        const dim3 grid(gm, gn);
        k_aif35v3_prefill_imma<SPAN, 128, false, false><<<grid, 128, 0, stream>>>(
            W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
        g_aif35v3_fire[6].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int gm = (M + 63) / 64;
    const int gn = (N + 63) / 64;
    const int swiz = swiz_on ? amp_l2_swizzle_group_m(gm, gn, w_tile_b, 64LL * K) : 0;
    const dim3 grid(gm, gn);
    k_aif35v3_prefill_imma<SPAN, 64, false, false><<<grid, 128, 0, stream>>>(
        W, X_q8, X_ds, nullptr, nullptr, nullptr, nullptr, Y, M, N, K, 0, swiz);
    g_aif35v3_fire[5].fetch_add(1, std::memory_order_relaxed);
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
    const int64_t act_cols_64 = (int64_t) ne11 * (int64_t) n_tok;
    const int64_t n_routes_64 = (int64_t) n_ids * (int64_t) n_tok;
    GGML_ASSERT(act_cols_64 <= INT32_MAX && n_routes_64 <= INT32_MAX);
    const int act_cols = (int) act_cols_64;
    const int n_routes = (int) n_routes_64;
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
            g_aif35v3_fire[8].fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    if (n_tok == 1) {
        const int ng = M >> 4;
        if (amp_ef) {
            k_aif35v3_decode_t1<SPAN, true, 3, false, true><<<dim3(ng, n_ids), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data,
                ids->nb[0], n_exp, ne11, Y, M, K, exp_stride, y_nb1, amp_ef256);
        } else {
            k_aif35v3_decode_t1<SPAN, true, 3, false, false><<<dim3(ng, n_ids), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data,
                ids->nb[0], n_exp, ne11, Y, M, K, exp_stride, y_nb1, false);
        }
        g_aif35v3_fire[7].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    if (n_tok <= 5 && n_routes <= 64 && aif35v3_env_on("GGML_CUDA_AIF35_V3_MOE_BALLOT", true)) {
        const int ng = M >> 4;
        if (amp_ef) {
            k_aif35v3_moe_ballot_dedup<SPAN, 3, true><<<dim3(ng, n_routes), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data, Y,
                M, K, n_exp, n_ids, n_tok, ne11,
                exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, amp_ef256);
        } else {
            k_aif35v3_moe_ballot_dedup<SPAN, 3, false><<<dim3(ng, n_routes), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, (const char *) ids->data, Y,
                M, K, n_exp, n_ids, n_tok, ne11,
                exp_stride, ids->nb[0], ids->nb[1], y_nb1, y_nb2, false);
        }
        g_aif35v3_fire[8].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int   n_exp_heur = ggml_mmid_heur_n_exp(dst, n_exp);
    const float avg_tok    = (float) n_routes / (float) std::max(1, n_exp_heur);

    ggml_cuda_pool_alloc<int32_t> d_sorted_xrow(ctx.pool(), (size_t) n_routes);
    ggml_cuda_pool_alloc<int64_t> d_sorted_yoff(ctx.pool(), (size_t) n_routes);
    ggml_cuda_pool_alloc<int32_t> d_ntiles(ctx.pool(), 1);

    if (avg_tok <= 6.0f) {
        constexpr int TILE_MAX = 8;
        const int64_t max_tiles_64 = std::min<int64_t>(n_routes_64, (int64_t) n_exp + 1 + n_routes_64 / TILE_MAX);
        GGML_ASSERT(max_tiles_64 <= 65535);
        const int max_tiles = (int) max_tiles_64;
        ggml_cuda_pool_alloc<MoeTile> d_tiles(ctx.pool(), (size_t) max_tiles);

        launch_moe_bucket(
            ctx.pool(), (const char *) ids->data, ids->nb[0], ids->nb[1],
            n_ids, n_tok, n_exp, ne11, TILE_MAX, y_nb1, y_nb2,
            d_tiles.get(), d_ntiles.get(), d_sorted_xrow.get(), d_sorted_yoff.get(), stream);

        const int ng = M >> 4;
        if (amp_ef && n_tok <= 8) {
            k_aif35v3_moe_tile_imma<SPAN, 3, true><<<dim3(ng, max_tiles), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
                d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, K, exp_stride, amp_ef256);
        } else {
            k_aif35v3_moe_tile_imma<SPAN, 3, false><<<dim3(ng, max_tiles), 96, 0, stream>>>(
                W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
                d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, K, exp_stride, false);
        }
        g_aif35v3_fire[9].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int BN = (avg_tok <= 14.0f) ? 16 : ((avg_tok <= 40.0f) ? 32 : 64);
    const int64_t max_tiles_64 = std::min<int64_t>(n_routes_64, (int64_t) n_exp + 1 + n_routes_64 / BN);
    GGML_ASSERT(max_tiles_64 <= 65535);
    const int max_tiles = (int) max_tiles_64;
    ggml_cuda_pool_alloc<MoeTile> d_tiles(ctx.pool(), (size_t) max_tiles);

    launch_moe_bucket(
        ctx.pool(), (const char *) ids->data, ids->nb[0], ids->nb[1],
        n_ids, n_tok, n_exp, ne11, BN, y_nb1, y_nb2,
        d_tiles.get(), d_ntiles.get(), d_sorted_xrow.get(), d_sorted_yoff.get(), stream);

    const dim3 grid((M + 63) / 64, max_tiles);
    if (BN == 16) {
        k_aif35v3_prefill_imma<SPAN, 16, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif35v3_fire[10].fetch_add(1, std::memory_order_relaxed);
    } else if (BN == 32) {
        k_aif35v3_prefill_imma<SPAN, 32, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif35v3_fire[10].fetch_add(1, std::memory_order_relaxed);
    } else {
        k_aif35v3_prefill_imma<SPAN, 64, true, false><<<grid, 128, 0, stream>>>(
            W, x_q8_ptr, x_ds_ptr, d_tiles.get(), d_ntiles.get(),
            d_sorted_xrow.get(), d_sorted_yoff.get(), Y, M, 0, K, exp_stride);
        g_aif35v3_fire[11].fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace aif35v3

bool ggml_cuda_aif35_v3_supported(const ggml_tensor * op, int cc) {
    if (!aif35v3_env_on("GGML_CUDA_AIF35_V3", true)) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (!a || !b || !ggml_is_aif35_v3(a->type) || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int span = ggml_aif35_v3_span(a->type);
    if (a->nb[0] != ggml_element_size(a) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (a->ne[0] < span || (a->ne[0] % span) != 0 || a->ne[1] <= 0 || (a->ne[1] % AIF35_V3_SLAB_ROWS) != 0) {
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
        if (!ids || ids->ne[0] < 0 || ids->ne[1] < 0) return false;
        const int64_t n_routes_64 = ids->ne[0] * ids->ne[1];
        const int64_t n_exp_64    = a->ne[2];
        if (n_routes_64 > INT32_MAX || (ids->ne[1] == 1 && ids->ne[0] > 65535)) return false;
        const float avg_tok = (float) n_routes_64 / (float) std::max<int64_t>(1, n_exp_64);
        const int64_t tile_cap = (avg_tok <= 6.0f) ? 8 : ((avg_tok <= 14.0f) ? 16 : ((avg_tok <= 40.0f) ? 32 : 64));
        const int64_t est_tiles = std::min<int64_t>(n_routes_64, n_exp_64 + 1 + n_routes_64 / tile_cap);
        if (est_tiles > 65535) return false;
        return op->src[3] == nullptr && a_rows_dense && ids->type == GGML_TYPE_I32 &&
               b->ne[3] == 1 && b->ne[2] == ids->ne[1] && (b->ne[1] == 1 || b->ne[1] == ids->ne[0]) &&
               op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1];
    }
    return false;
}

bool ggml_cuda_aif35_v3_id_needs_sync(int cc, enum ggml_type type) {
    (void) cc;
    (void) type;
    return false;
}

void ggml_cuda_op_mul_mat_aif35_v3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int span  = ggml_aif35_v3_span(src0->type);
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
        aif35v3::prep_q8_1_cached<256>(ctx, src1, K, ne11, ne12, N_tot, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    } else {
        aif35v3::prep_q8_1_cached<128>(ctx, src1, K, ne11, ne12, N_tot, s11, s12, s13, x_q8_alloc, x_ds_alloc, x_q8_ptr, x_ds_ptr);
    }

    const uint8_t * W = (const uint8_t *) src0->data;
    float * Y         = (float *) dst->data;

    if (ne02 == 1 && ne03 == 1) {
        if (span == 256) aif35v3::dispatch_dense_slice<256>(ctx, W, x_q8_ptr, x_ds_ptr, Y, M, K, N_tot, stream);
        else             aif35v3::dispatch_dense_slice<128>(ctx, W, x_q8_ptr, x_ds_ptr, Y, M, K, N_tot, stream);
        return;
    }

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
            if (span == 256) aif35v3::dispatch_dense_slice<256>(ctx, w_sl, xq_sl, xd_sl, y_sl, M, K, n_slice, stream);
            else             aif35v3::dispatch_dense_slice<128>(ctx, w_sl, xq_sl, xd_sl, y_sl, M, K, n_slice, stream);
        }
    }
}

void ggml_cuda_op_mul_mat_id_aif35_v3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int span = ggml_aif35_v3_span(src0->type);
    if (span == 256) {
        aif35v3::dispatch_moe<256>(ctx, src0, src1, ids, dst);
    } else {
        aif35v3::dispatch_moe<128>(ctx, src0, src1, ids, dst);
    }
}

static size_t aif35v3_moe_ds_bytes(int64_t rows, int64_t K) {
    const int64_t nch = K >> 7;
    return GGML_PAD((size_t) rows * (size_t) nch * sizeof(float2), (size_t) 256);
}

static bool aif35v3_cuda_enabled() {
    static const bool enabled = aif35v3_env_on("GGML_CUDA_AIF35_V3", true);
    return enabled;
}

size_t ggml_cuda_moe_aif35_v3_act_bytes(int64_t rows, int64_t K) {
    if (rows <= 0 || K < 128 || (K & 127) != 0) {
        return 0;
    }
    return aif35v3_moe_ds_bytes(rows, K) + (size_t) rows * (size_t) K * sizeof(int8_t);
}

void ggml_cuda_moe_aif35_v3_quantize(
        ggml_type type, const float * x, int64_t rows, int64_t K, char * out, cudaStream_t stream) {
    const int span = ggml_aif35_v3_span(type);
    GGML_ASSERT(span == 256 || span == 128);
    GGML_ASSERT(rows > 0 && K >= span && (K % span) == 0 && x != nullptr && out != nullptr);
    const size_t ds_b = aif35v3_moe_ds_bytes(rows, K);
    float2 * ds_out   = reinterpret_cast<float2 *>(out);
    int8_t * q_out    = reinterpret_cast<int8_t *>(out + ds_b);
    if (span == 256) {
        aif35v3::launch_prep_q8_1<256>(x, q_out, ds_out, (int) K, (int) rows, 1, (int) rows, K, rows * K, rows * K, stream);
    } else {
        aif35v3::launch_prep_q8_1<128>(x, q_out, ds_out, (int) K, (int) rows, 1, (int) rows, K, rows * K, rows * K, stream);
    }
}

bool ggml_cuda_moe_aif35_v3_table_supported(ggml_type type, int64_t K, int64_t M, int64_t n_tok, int cc) {
    if (!aif35v3_cuda_enabled()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int span = ggml_aif35_v3_span(type);
    return span != 0 && K >= span && (K % span) == 0 &&
           M > 0 && (M % AIF35_V3_SLAB_ROWS) == 0 && (M / AIF35_V3_SLAB_ROWS) <= 32767 &&
           n_tok >= 1 && n_tok <= 64;
}

bool ggml_cuda_moe_aif35_v3_table_mmv(
        const void * const * table, ggml_type type, const char * act, const int32_t * ids,
        float * dst, int64_t K, int64_t M, int64_t n_used, int64_t n_tok, int64_t ne11,
        int64_t ids_stride, int n_expert, const uint8_t * filter, int filter_val, cudaStream_t stream,
        const void * const * table2, float * dst2, const uint8_t * filter2) {
    if (!table || !act || !ids || !dst || !aif35v3_cuda_enabled()) {
        return false;
    }
    const int span = ggml_aif35_v3_span(type);
    if (span == 0 || K < span || (K % span) != 0 || M <= 0 || (M % AIF35_V3_SLAB_ROWS) != 0) {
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
    const size_t  ds_b     = aif35v3_moe_ds_bytes(act_rows, K);
    const float2 * x_ds    = reinterpret_cast<const float2 *>(act);
    const int8_t * x_q8    = reinterpret_cast<const int8_t *>(act + ds_b);

    const int  amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef      = (amp_ef_mode != 0) && (n_tok <= 8);
    const bool amp_ef256   = (amp_ef_mode == 1);

    if (n_tok == 1) {
        const dim3 grid((unsigned) gx, (unsigned) n_used);
        if (span == 256) {
            if (amp_ef) aif35v3::k_aif35v3_moe_table_t1<256, 4, true ><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif35v3::k_aif35v3_moe_table_t1<256, 4, false><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, false);
        } else {
            if (amp_ef) aif35v3::k_aif35v3_moe_table_t1<128, 4, true ><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif35v3::k_aif35v3_moe_table_t1<128, 4, false><<<grid, 128, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) ne11, n_expert, filter, filter_val, table2, dst2, filter2, false);
        }
    } else {
        const dim3 grid((unsigned) gx, (unsigned) n_routes);
        if (span == 256) {
            if (amp_ef) aif35v3::k_aif35v3_moe_table_mmv<256, 3, true ><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif35v3::k_aif35v3_moe_table_mmv<256, 3, false><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, false);
        } else {
            if (amp_ef) aif35v3::k_aif35v3_moe_table_mmv<128, 3, true ><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, amp_ef256);
            else        aif35v3::k_aif35v3_moe_table_mmv<128, 3, false><<<grid, 96, 0, stream>>>(table, x_q8, x_ds, ids, dst, (int) M, (int) K, (int) n_used, (int) n_tok, (int) ne11, ids_stride, n_expert, filter, filter_val, table2, dst2, filter2, false);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_moe_aif35_v3_slot_mmv(
        const void * pool_slab, ggml_type type, const char * act, const int32_t * slot_ids,
        const int32_t * act_map, float * dst, int64_t K, int64_t M, int64_t expert_stride,
        int n_hits, int act_rows, cudaStream_t stream) {
    if (!pool_slab || !act || !slot_ids || !dst || !aif35v3_cuda_enabled()) {
        return false;
    }
    const int span = ggml_aif35_v3_span(type);
    if (span == 0 || K < span || (K % span) != 0 || M <= 0 || (M % AIF35_V3_SLAB_ROWS) != 0 ||
        n_hits < 1 || n_hits > 65535 || act_rows < 1 ||
        (((uintptr_t) pool_slab) & 15u) != 0u || (expert_stride & 15) != 0 ||
        expert_stride < (int64_t) (ggml_row_size(type, K) * (size_t) M)) {
        return false;
    }
    const int64_t ng = M >> 4;
    if (ng > 65535) {
        return false;
    }

    const size_t  ds_b  = aif35v3_moe_ds_bytes(act_rows, K);
    const float2 * x_ds = reinterpret_cast<const float2 *>(act);
    const int8_t * x_q8 = reinterpret_cast<const int8_t *>(act + ds_b);

    const int  amp_ef_mode = ggml_cuda_amp_evict_first_mode();
    const bool amp_ef      = (amp_ef_mode != 0) && (act_rows <= 64);
    const bool amp_ef256   = (amp_ef_mode == 1);
    const dim3 grid((unsigned) ng, (unsigned) n_hits);
    if (span == 256) {
        if (amp_ef) {
            aif35v3::k_aif35v3_moe_cache_slot_mmv<256, 3, true><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, amp_ef256);
        } else {
            aif35v3::k_aif35v3_moe_cache_slot_mmv<256, 3, false><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, false);
        }
    } else {
        if (amp_ef) {
            aif35v3::k_aif35v3_moe_cache_slot_mmv<128, 3, true><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, amp_ef256);
        } else {
            aif35v3::k_aif35v3_moe_cache_slot_mmv<128, 3, false><<<grid, 96, 0, stream>>>(
                (const uint8_t *) pool_slab, x_q8, x_ds, slot_ids, act_map, dst,
                (int) M, (int) K, expert_stride, n_hits, act_rows, false);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // NVIDIA CUDA

extern "C" {

uint64_t ggml_cuda_aif35_v3_fire_count(int which) {
    if (which < 0 || which >= AIF35V3_NUM_FIRES) {
        return 0;
    }
    return g_aif35v3_fire[which].load(std::memory_order_relaxed);
}

void ggml_cuda_aif35_v3_reset_fire_count(void) {
    for (int i = 0; i < AIF35V3_NUM_FIRES; ++i) {
        g_aif35v3_fire[i].store(0, std::memory_order_relaxed);
    }
}

} // extern "C"
