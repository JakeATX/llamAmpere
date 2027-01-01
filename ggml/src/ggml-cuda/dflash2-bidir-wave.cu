// [DFLASH2-BIDIR-WAVE] Standalone sm_86 multi-user DFlash-2 bidirectional attention
// (occupancy-aware 1-wave split-K fill), bit-identical split-half combine+gate+quantize,
// and TOK=40/48 persistent s8 Tensor-Core tile kernels.

#include "dflash2-bidir-wave.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static bool dfw_env_flag(const char * name, bool default_val) {
    if (ggml_defaults_legacy()) {
        return false;
    }
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_val;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

bool ggml_cuda_dflash_onewave_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return dfw_env_flag("LLAMA_DFLASH_ONEWAVE", true);
#else
    return false;
#endif
}

bool ggml_cuda_combine_split2_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Default OFF: RTX 3090 measurement showed 0.85x-1.00x at n_splits=8 due to 2x part_o reads.
    // Available opt-in via GGML_COMBINE_SPLIT2=1 or split2_mode=1.
    return dfw_env_flag("GGML_COMBINE_SPLIT2", false);
#else
    return false;
#endif
}

static std::atomic<uint64_t> g_dfw_onewave_fires{0};
static std::atomic<uint64_t> g_dfw_split2_fires{0};

uint64_t ggml_cuda_dflash_onewave_fire_count() {
    return g_dfw_onewave_fires.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_combine_split2_fire_count() {
    return g_dfw_split2_fires.load(std::memory_order_relaxed);
}

int ggml_cuda_dflash_onewave_n_parts(
        int sms,
        int n_kv_heads,
        int batch_size,
        int max_parts,
        int blocks_per_sm) {
    const int cap = (max_parts < 1) ? 1 : max_parts;
    const int hkv = (n_kv_heads < 1) ? 1 : n_kv_heads;
    const int b   = (batch_size < 1) ? 1 : batch_size;
    const int s   = (sms < 1) ? 82 : sms;
    const int occ = (blocks_per_sm < 1) ? 1 : blocks_per_sm;
    const int target_pairs = ((s * occ) / hkv > 0) ? ((s * occ) / hkv) : 1;
    int n_parts = target_pairs / b;
    if (n_parts < 1) {
        n_parts = 1;
    }
    if (n_parts > cap) {
        n_parts = cap;
    }
    return n_parts;
}

int ggml_cuda_dflash_legacy_n_parts(int batch_size, int max_parts) {
    (void) batch_size;
    const int cap = (max_parts < 1) ? 1 : max_parts;
    return (cap < 4) ? cap : 4;
}

int ggml_cuda_dflash_pick_tile_shape(int M, bool wide_ffn, bool allow_tok40) {
    if (M <= 16) {
        return DFW_TILE_256x16;
    }
    if (M <= 32) {
        return DFW_TILE_256x32;
    }
    if (M <= 40 && allow_tok40 && !ggml_defaults_legacy()) {
        return wide_ffn ? DFW_TILE_256x40 : DFW_TILE_128x40;
    }
    if (M <= 48) {
        return wide_ffn ? DFW_TILE_256x48 : DFW_TILE_128x48;
    }
    return wide_ffn ? DFW_TILE_256x64 : DFW_TILE_128x64;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

static constexpr int DFW_MAX_DEVICES = 16;

// SMEM budget static checks matching sm_86 99 KiB (101,376 B) limit.
static_assert(8 * (256 * 32) + 2 * (40 * 64) + (8 + 2) * 8 <= 101376, "256x40 NS=8 s8tc SMEM exceeds 99 KiB");
static_assert(8 * (128 * 32) + 2 * (40 * 64) + (8 + 2) * 8 <= 101376, "128x40 NS=8 s8tc SMEM exceeds 99 KiB");
static_assert(5 * (256 * 32) + 2 * (48 * 64) + (5 + 2) * 8 <= 101376, "256x48 NS=5 s8tc SMEM exceeds 99 KiB");
static_assert(8 * (128 * 32) + 2 * (48 * 64) + (8 + 2) * 8 <= 101376, "128x48 NS=8 s8tc SMEM exceeds 99 KiB");

static bool dfw_is_aligned(const void * p, uintptr_t align) {
    return ((uintptr_t) p & (align - 1u)) == 0u;
}

int ggml_cuda_dflash_device_sm_count() {
    static std::atomic<int> cached_sms[DFW_MAX_DEVICES] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return 82;
    }
    if (dev < DFW_MAX_DEVICES) {
        int val = cached_sms[dev].load(std::memory_order_relaxed);
        if (val > 0) {
            return val;
        }
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached_sms[dev].store(sms, std::memory_order_relaxed);
            return sms;
        }
        return 82;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        return sms;
    }
    return 82;
}

namespace {

static __device__ __forceinline__ float dfw_warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ int dfw_warp_reduce_sum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ void dfw_load_half4(const half * p, float & v0, float & v1, float & v2, float & v3) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    const half2 h0 = *reinterpret_cast<const half2 *>(&u.x);
    const half2 h1 = *reinterpret_cast<const half2 *>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    v0 = f0.x;
    v1 = f0.y;
    v2 = f1.x;
    v3 = f1.y;
}

static __device__ __forceinline__ void dfw_store_half4(half * p, float v0, float v1, float v2, float v3) {
    const half2 h0 = __floats2half2_rn(v0, v1);
    const half2 h1 = __floats2half2_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&h0);
    u.y = *reinterpret_cast<const uint32_t *>(&h1);
    *reinterpret_cast<uint2 *>(p) = u;
}

// ----------------------------------------------------------------------------
// 1. Bidirectional Tensor-Core Split-K Attention (4 Q heads x 16 tokens share 16-key SMEM tile)
//    - Q pre-scaled in registers (0 Q SMEM, 16B-aligned padded s_K[16][136] / s_V[16][136])
//    - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for both QK^T and PV (sm_80+)
//    - write_partials_always == true always writes part_o/part_l so combine_gate_quant composes cleanly
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
dfw_bidir_attn_tc_kernel(
        const half *    __restrict__ qkv,
        const half *    __restrict__ ring_k,
        const half *    __restrict__ ring_v,
        const int32_t * __restrict__ slot_a,
        const int32_t * __restrict__ ctx_len_a,
        const int32_t * __restrict__ ctx_beg_a,
        float *         __restrict__ part_o,
        float *         __restrict__ part_l,
        half *          __restrict__ out_direct,
        int   batch_size,
        int   block_len,
        int   n_parts,
        int   n_layer,
        int   il,
        int   ring_cap,
        int   swa_window,
        int   write_partials_always,
        float kq_scale) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int blk_idx = blockIdx.x / n_parts;
    const int part    = blockIdx.x % n_parts;
    const int hkv     = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r       = lane >> 2;
    const int c       = lane & 3;
    if (blk_idx >= batch_size) {
        return;
    }

    const int h       = hkv * 4 + warp;
    const int blk_beg = blk_idx * block_len;
    const int slot    = slot_a[blk_idx];
    const int raw_len = ctx_len_a[blk_idx];
    const int ctx_len = (raw_len > 0) ? raw_len : 0;
    const int ctx_beg = ctx_beg_a ? ctx_beg_a[blk_idx] : 0;

    int ctx_lo = ctx_len - (swa_window - block_len);
    if (ctx_lo < ctx_beg) {
        ctx_lo = ctx_beg;
    }
    if (ctx_lo < 0) {
        ctx_lo = 0;
    }
    const int n_ctx      = (ctx_len > ctx_lo) ? (ctx_len - ctx_lo) : 0;
    const int total_k    = n_ctx + block_len;
    const int k_per_part = (total_k + n_parts - 1) / n_parts;
    const int s_beg      = part * k_per_part;
    const int s_end      = (s_beg + k_per_part < total_k) ? (s_beg + k_per_part) : total_k;

    const half2 h_scale = __float2half2_rn(kq_scale);
    uint32_t q_reg[8][4];
    const bool r0_ok = (r < block_len);
    const bool r1_ok = (r + 8 < block_len);
    const half * q_row0 = r0_ok ? (qkv + (size_t) (blk_beg + r)     * DFW_QKV_DIM + h * DFW_HEAD_DIM) : nullptr;
    const half * q_row1 = r1_ok ? (qkv + (size_t) (blk_beg + r + 8) * DFW_QKV_DIM + h * DFW_HEAD_DIM) : nullptr;
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int d0 = kd * 16 + 2 * c;
        if (r0_ok) {
            const half2 a = __hmul2(*reinterpret_cast<const half2 *>(q_row0 + d0),     h_scale);
            const half2 b = __hmul2(*reinterpret_cast<const half2 *>(q_row0 + d0 + 8), h_scale);
            q_reg[kd][0] = *reinterpret_cast<const uint32_t *>(&a);
            q_reg[kd][2] = *reinterpret_cast<const uint32_t *>(&b);
        } else {
            q_reg[kd][0] = 0u;
            q_reg[kd][2] = 0u;
        }
        if (r1_ok) {
            const half2 a = __hmul2(*reinterpret_cast<const half2 *>(q_row1 + d0),     h_scale);
            const half2 b = __hmul2(*reinterpret_cast<const half2 *>(q_row1 + d0 + 8), h_scale);
            q_reg[kd][1] = *reinterpret_cast<const uint32_t *>(&a);
            q_reg[kd][3] = *reinterpret_cast<const uint32_t *>(&b);
        } else {
            q_reg[kd][1] = 0u;
            q_reg[kd][3] = 0u;
        }
    }

    __shared__ __align__(16) half s_K[16][136];
    __shared__ __align__(16) half s_V[16][136];
    const size_t ring_layer_base = ((size_t) slot * (size_t) n_layer + (size_t) il) * (size_t) ring_cap;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = s_beg; kb < s_end; kb += 16) {
#pragma unroll
        for (int kl = 0; kl < 4; ++kl) {
            const int ki = warp * 4 + kl;
            const int k_idx = kb + ki;
            if (k_idx < s_end) {
                if (k_idx < n_ctx) {
                    const int rpos = (ctx_lo + k_idx) % ring_cap;
                    const size_t off = (ring_layer_base + (size_t) rpos) * DFW_KV_DIM + hkv * DFW_HEAD_DIM + lane * 4;
                    reinterpret_cast<uint2 *>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2 *>(ring_k + off);
                    reinterpret_cast<uint2 *>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2 *>(ring_v + off);
                } else {
                    const int j = k_idx - n_ctx;
                    const half * row = qkv + (size_t) (blk_beg + j) * DFW_QKV_DIM;
                    reinterpret_cast<uint2 *>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2 *>(row + DFW_Q_DIM + hkv * DFW_HEAD_DIM + lane * 4);
                    reinterpret_cast<uint2 *>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2 *>(row + DFW_Q_DIM + DFW_KV_DIM + hkv * DFW_HEAD_DIM + lane * 4);
                }
            } else {
                reinterpret_cast<uint2 *>(&s_K[ki][0])[lane] = make_uint2(0u, 0u);
                reinterpret_cast<uint2 *>(&s_V[ki][0])[lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f;
        float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            const uint32_t bl0 = *reinterpret_cast<const uint32_t *>(&s_K[r][d0 + 2 * c]);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t *>(&s_K[r][d0 + 2 * c + 8]);
            const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(&s_K[r + 8][d0 + 2 * c]);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(&s_K[r + 8][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sl0), "+f"(sl1), "+f"(sl2), "+f"(sl3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bl0), "r"(bl1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sh0), "+f"(sh1), "+f"(sh2), "+f"(sh3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bh0), "r"(bh1));
        }

        const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
        const int kh0 = kl0 + 8,    kh1 = kh0 + 1;
        const bool vl0 = (kl0 < s_end);
        const bool vl1 = (kl1 < s_end);
        const bool vh0 = (kh0 < s_end);
        const bool vh1 = (kh1 < s_end);
        if (!vl0) { sl0 = -1e30f; sl2 = -1e30f; }
        if (!vl1) { sl1 = -1e30f; sl3 = -1e30f; }
        if (!vh0) { sh0 = -1e30f; sh2 = -1e30f; }
        if (!vh1) { sh1 = -1e30f; sh3 = -1e30f; }

        float rm0 = fmaxf(fmaxf(sl0, sl1), fmaxf(sh0, sh1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        float rm1 = fmaxf(fmaxf(sl2, sl3), fmaxf(sh2, sh3));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float sc0 = (m0 > -1e20f) ? __expf(m0 - nm0) : 0.0f;
        const float sc1 = (m1 > -1e20f) ? __expf(m1 - nm1) : 0.0f;

        const float pl0 = (vl0 && nm0 > -1e20f) ? __expf(sl0 - nm0) : 0.0f;
        const float pl1 = (vl1 && nm0 > -1e20f) ? __expf(sl1 - nm0) : 0.0f;
        const float ph0 = (vh0 && nm0 > -1e20f) ? __expf(sh0 - nm0) : 0.0f;
        const float ph1 = (vh1 && nm0 > -1e20f) ? __expf(sh1 - nm0) : 0.0f;
        const float pl2 = (vl0 && nm1 > -1e20f) ? __expf(sl2 - nm1) : 0.0f;
        const float pl3 = (vl1 && nm1 > -1e20f) ? __expf(sl3 - nm1) : 0.0f;
        const float ph2 = (vh0 && nm1 > -1e20f) ? __expf(sh2 - nm1) : 0.0f;
        const float ph3 = (vh1 && nm1 > -1e20f) ? __expf(sh3 - nm1) : 0.0f;

        float sp0 = pl0 + pl1 + ph0 + ph1;
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        float sp1 = pl2 + pl3 + ph2 + ph3;
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);

        l0 = l0 * sc0 + sp0;
        l1 = l1 * sc1 + sp1;
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            accO[dt][0] *= sc0;
            accO[dt][1] *= sc0;
            accO[dt][2] *= sc1;
            accO[dt][3] *= sc1;
        }

        const half2 pa0 = __floats2half2_rn(pl0, pl1);
        const half2 pa1 = __floats2half2_rn(pl2, pl3);
        const half2 pa2 = __floats2half2_rn(ph0, ph1);
        const half2 pa3 = __floats2half2_rn(ph2, ph3);
        const uint32_t a0 = *reinterpret_cast<const uint32_t *>(&pa0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t *>(&pa1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t *>(&pa2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t *>(&pa3);

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + r;
            const half2 bv0 = __halves2half2(s_V[2 * c][d],     s_V[2 * c + 1][d]);
            const half2 bv1 = __halves2half2(s_V[2 * c + 8][d], s_V[2 * c + 9][d]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&bv0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&bv1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accO[dt][0]), "+f"(accO[dt][1]), "+f"(accO[dt][2]), "+f"(accO[dt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (n_parts == 1 && !write_partials_always) {
        if (r0_ok) {
            half * dst0 = out_direct + (size_t) (blk_beg + r) * DFW_Q_DIM + h * DFW_HEAD_DIM;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2 *>(dst0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv0, accO[dt][1] * inv0);
            }
        }
        if (r1_ok) {
            half * dst1 = out_direct + (size_t) (blk_beg + r + 8) * DFW_Q_DIM + h * DFW_HEAD_DIM;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2 *>(dst1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv1, accO[dt][3] * inv1);
            }
        }
    } else {
        if (r0_ok) {
            const size_t p0 = ((size_t) (blk_beg + r) * (size_t) n_parts + (size_t) part) * DFW_N_HEAD + (size_t) h;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p0 * DFW_HEAD_DIM + dt * 8 + 2 * c]     = accO[dt][0] * inv0;
                part_o[p0 * DFW_HEAD_DIM + dt * 8 + 2 * c + 1] = accO[dt][1] * inv0;
            }
            if (c == 0) {
                part_l[p0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -1e30f;
            }
        }
        if (r1_ok) {
            const size_t p1 = ((size_t) (blk_beg + r + 8) * (size_t) n_parts + (size_t) part) * DFW_N_HEAD + (size_t) h;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p1 * DFW_HEAD_DIM + dt * 8 + 2 * c]     = accO[dt][2] * inv1;
                part_o[p1 * DFW_HEAD_DIM + dt * 8 + 2 * c + 1] = accO[dt][3] * inv1;
            }
            if (c == 0) {
                part_l[p1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -1e30f;
            }
        }
    }
#else
    (void) qkv; (void) ring_k; (void) ring_v; (void) slot_a; (void) ctx_len_a;
    (void) ctx_beg_a; (void) part_o; (void) part_l; (void) out_direct;
    (void) batch_size; (void) block_len; (void) n_parts; (void) n_layer;
    (void) il; (void) ring_cap; (void) swa_window; (void) write_partials_always; (void) kq_scale;
#endif
}

__global__ void dfw_bidir_attn_combine_kernel(
        const float * __restrict__ part_o,
        const float * __restrict__ part_l,
        half *        __restrict__ out,
        int M,
        int n_parts) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= M) {
        return;
    }

    float max_lse = -1e30f;
    for (int p = 0; p < n_parts; ++p) {
        const float lse = part_l[((size_t) t * (size_t) n_parts + (size_t) p) * DFW_N_HEAD + (size_t) h];
        max_lse = fmaxf(max_lse, lse);
    }
    float sum_w = 0.0f;
    float acc   = 0.0f;
    for (int p = 0; p < n_parts; ++p) {
        const size_t idx = ((size_t) t * (size_t) n_parts + (size_t) p) * DFW_N_HEAD + (size_t) h;
        const float lse = part_l[idx];
        if (lse > -1e20f) {
            const float w = __expf(lse - max_lse);
            sum_w += w;
            acc = fmaf(w, part_o[idx * DFW_HEAD_DIM + d], acc);
        }
    }
    out[(size_t) t * DFW_Q_DIM + h * DFW_HEAD_DIM + d] = __float2half((sum_w > 0.0f) ? (acc / sum_w) : 0.0f);
}

// ----------------------------------------------------------------------------
// 2. Bit-Identical Split-Half Combine + Sigmoid Gate + s8 TC Pack
// ----------------------------------------------------------------------------
static __device__ __forceinline__ float dfw_combine_gate_group(
        const float * __restrict__ part_o,
        const float * __restrict__ part_l,
        const half *  __restrict__ gt,
        int t,
        int g,
        int kc,
        int c,
        int n_splits,
        float v[8]) {
    const int h  = (g << 1) + (kc >> 2);
    const int d0 = ((kc & 3) << 5) + (c << 2);
    const int d1 = d0 + 16;

    float max_lse = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float lse = part_l[((size_t) t * (size_t) n_splits + (size_t) s) * DFW_N_HEAD + (size_t) h];
        max_lse = fmaxf(max_lse, lse);
    }

    float sum_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t pidx = ((size_t) t * (size_t) n_splits + (size_t) s) * DFW_N_HEAD + (size_t) h;
        const float lse = part_l[pidx];
        if (lse > -1e20f) {
            const float w = __expf(lse - max_lse);
            sum_w += w;
            const float * po = part_o + pidx * DFW_HEAD_DIM;
            const float4 p0 = *reinterpret_cast<const float4 *>(po + d0);
            const float4 p1 = *reinterpret_cast<const float4 *>(po + d1);
            acc0 = fmaf(w, p0.x, acc0);
            acc1 = fmaf(w, p0.y, acc1);
            acc2 = fmaf(w, p0.z, acc2);
            acc3 = fmaf(w, p0.w, acc3);
            acc4 = fmaf(w, p1.x, acc4);
            acc5 = fmaf(w, p1.y, acc5);
            acc6 = fmaf(w, p1.z, acc6);
            acc7 = fmaf(w, p1.w, acc7);
        }
    }
    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

    const int k0 = g * 256 + kc * 32 + c * 4;
    const int k1 = k0 + 16;
    float g0, g1, g2, g3, g4, g5, g6, g7;
    dfw_load_half4(gt + k0, g0, g1, g2, g3);
    dfw_load_half4(gt + k1, g4, g5, g6, g7);

    v[0] = (acc0 * inv_w) / (1.0f + __expf(-g0));
    v[1] = (acc1 * inv_w) / (1.0f + __expf(-g1));
    v[2] = (acc2 * inv_w) / (1.0f + __expf(-g2));
    v[3] = (acc3 * inv_w) / (1.0f + __expf(-g3));
    v[4] = (acc4 * inv_w) / (1.0f + __expf(-g4));
    v[5] = (acc5 * inv_w) / (1.0f + __expf(-g5));
    v[6] = (acc6 * inv_w) / (1.0f + __expf(-g6));
    v[7] = (acc7 * inv_w) / (1.0f + __expf(-g7));

    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float av = fabsf(v[i]);
        if (isfinite(av)) {
            am = fmaxf(am, av);
        }
    }
    return am;
}

static __device__ __forceinline__ uint32_t dfw_pack_s8x4(int q0, int q1, int q2, int q3) {
    return (uint32_t) (q0 & 0xFF)
         | ((uint32_t) (q1 & 0xFF) << 8)
         | ((uint32_t) (q2 & 0xFF) << 16)
         | ((uint32_t) (q3 & 0xFF) << 24);
}

static __device__ __forceinline__ void dfw_warp_quant_store_group(
        const float v[8],
        float       inv,
        int         g,
        int         t,
        int         total_nt,
        int         m_pad,
        int         lane,
        uint4 *     __restrict__ xq4,
        float *     __restrict__ xs) {
    int q[8];
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scaled = v[i] * inv;
        const int qi = isfinite(scaled) ? __float2int_rn(fmaxf(-127.0f, fminf(127.0f, scaled))) : 0;
        q[i] = qi;
        sum_q += qi;
    }
    sum_q = dfw_warp_reduce_sum_i32(sum_q);
    if (lane == 0) {
        xs[(size_t) g * (size_t) m_pad + (size_t) t] = (float) sum_q;
    }

    const uint32_t b0 = dfw_pack_s8x4(q[0], q[1], q[2], q[3]);
    const uint32_t b1 = dfw_pack_s8x4(q[4], q[5], q[6], q[7]);
    const uint32_t b0_peer = __shfl_xor_sync(0xffffffffu, b0, 4);
    const uint32_t b1_peer = __shfl_xor_sync(0xffffffffu, b1, 4);

    const int kc = lane >> 2;
    if ((kc & 1) == 0) {
        const int c  = lane & 3;
        const int k4 = kc >> 1;
        const int nt = t >> 3;
        const int r  = t & 7;
        const int ml = (r << 2) | c;
        const size_t idx = (((size_t) g * (size_t) total_nt + (size_t) nt) * 4u + (size_t) k4) * 32u + (size_t) ml;
        xq4[idx] = make_uint4(b0, b1, b0_peer, b1_peer);
    }
}

static __device__ __forceinline__ void dfw_zero_tail_group(
        int g,
        int t,
        int total_nt,
        int m_pad,
        int lane,
        uint4 * __restrict__ xq4,
        float * __restrict__ xs) {
    if (lane == 0) {
        xs[(size_t) g * (size_t) m_pad + (size_t) t] = 0.0f;
    }
    if (lane < 16) {
        const int nt = t >> 3;
        const int r  = t & 7;
        const int k4 = lane >> 2;
        const int c2 = lane & 3;
        const int ml = (r << 2) | c2;
        const size_t idx = (((size_t) g * (size_t) total_nt + (size_t) nt) * 4u + (size_t) k4) * 32u + (size_t) ml;
        xq4[idx] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool WRITE_LORA_X>
__global__ void __launch_bounds__(256)
dfw_combine_gate_quant_kernel(
        const float * __restrict__ part_o,
        const float * __restrict__ part_l,
        const half *  __restrict__ gate_src,
        int gate_stride,
        int gate_offset,
        uint4 * __restrict__ xq4,
        float * __restrict__ xs,
        float * __restrict__ sx,
        int M,
        int m_pad,
        int n_splits,
        half *  __restrict__ lora_x_out) {
    const int t        = blockIdx.x;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kc       = lane >> 2;
    const int c        = lane & 3;
    const int total_nt = m_pad >> 3;

    if (t >= M) {
        if (tid == 0) {
            sx[t] = 0.0f;
        }
        dfw_zero_tail_group(warp,     t, total_nt, m_pad, lane, xq4, xs);
        dfw_zero_tail_group(warp + 8, t, total_nt, m_pad, lane, xq4, xs);
        return;
    }

    const half * gt = gate_src + (size_t) t * (size_t) gate_stride + gate_offset;
    half * xo = WRITE_LORA_X ? (lora_x_out + (size_t) t * DFW_Q_DIM) : nullptr;
    __shared__ float s_max[8];
    __shared__ float s_inv;

    float v0[8], v1[8];
    const float am0 = dfw_warp_reduce_max(
        dfw_combine_gate_group(part_o, part_l, gt, t, warp,     kc, c, n_splits, v0));
    const float am1 = dfw_warp_reduce_max(
        dfw_combine_gate_group(part_o, part_l, gt, t, warp + 8, kc, c, n_splits, v1));
    if (lane == 0) {
        s_max[warp] = fmaxf(am0, am1);
    }
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
        m = dfw_warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if constexpr (WRITE_LORA_X) {
        const int k0a = warp * 256 + kc * 32 + c * 4;
        const int k0b = (warp + 8) * 256 + kc * 32 + c * 4;
        dfw_store_half4(xo + k0a,      v0[0], v0[1], v0[2], v0[3]);
        dfw_store_half4(xo + k0a + 16, v0[4], v0[5], v0[6], v0[7]);
        dfw_store_half4(xo + k0b,      v1[0], v1[1], v1[2], v1[3]);
        dfw_store_half4(xo + k0b + 16, v1[4], v1[5], v1[6], v1[7]);
    }
    dfw_warp_quant_store_group(v0, inv, warp,     t, total_nt, m_pad, lane, xq4, xs);
    dfw_warp_quant_store_group(v1, inv, warp + 8, t, total_nt, m_pad, lane, xq4, xs);
}

template <bool WRITE_LORA_X>
__global__ void __launch_bounds__(256)
dfw_combine_gate_quant_split2_kernel(
        const float * __restrict__ part_o,
        const float * __restrict__ part_l,
        const half *  __restrict__ gate_src,
        int gate_stride,
        int gate_offset,
        uint4 * __restrict__ xq4,
        float * __restrict__ xs,
        float * __restrict__ sx,
        int M,
        int m_pad,
        int n_splits,
        half *  __restrict__ lora_x_out) {
    const int t        = blockIdx.x;
    const int half_idx = blockIdx.y;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kc       = lane >> 2;
    const int c        = lane & 3;
    const int total_nt = m_pad >> 3;
    const int g_own    = half_idx * 8 + warp;
    const int g_peer   = (half_idx ? 0 : 8) + warp;

    if (t >= M) {
        if (half_idx == 0 && tid == 0) {
            sx[t] = 0.0f;
        }
        dfw_zero_tail_group(g_own, t, total_nt, m_pad, lane, xq4, xs);
        return;
    }

    const half * gt = gate_src + (size_t) t * (size_t) gate_stride + gate_offset;
    half * xo = WRITE_LORA_X ? (lora_x_out + (size_t) t * DFW_Q_DIM) : nullptr;
    __shared__ float s_max[8];
    __shared__ float s_inv;

    float v_own[8];
    float v_peer[8];
    const float am_own = dfw_warp_reduce_max(
        dfw_combine_gate_group(part_o, part_l, gt, t, g_own,  kc, c, n_splits, v_own));
    const float am_peer = dfw_warp_reduce_max(
        dfw_combine_gate_group(part_o, part_l, gt, t, g_peer, kc, c, n_splits, v_peer));
    if (lane == 0) {
        s_max[warp] = half_idx ? fmaxf(am_peer, am_own) : fmaxf(am_own, am_peer);
    }
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
        m = dfw_warp_reduce_max(m);
        if (tid == 0) {
            if (half_idx == 0) {
                sx[t] = m * (1.0f / 127.0f);
            }
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    if constexpr (WRITE_LORA_X) {
        const int k0 = g_own * 256 + kc * 32 + c * 4;
        dfw_store_half4(xo + k0,      v_own[0], v_own[1], v_own[2], v_own[3]);
        dfw_store_half4(xo + k0 + 16, v_own[4], v_own[5], v_own[6], v_own[7]);
    }
    dfw_warp_quant_store_group(v_own, inv, g_own, t, total_nt, m_pad, lane, xq4, xs);
}

// ----------------------------------------------------------------------------
// 3. Persistent s8 x s8 -> s32 mma.sync.aligned.m16n8k32 Tile Kernel (sm_80+)
// ----------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t dfw_cvta_shared_u32(const void * ptr) {
    return (uint32_t) __cvta_generic_to_shared(ptr);
}

static __device__ __forceinline__ void dfw_cp_async_16(void * smem_ptr, const void * gmem_ptr) {
    const uint32_t saddr = dfw_cvta_shared_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void dfw_mbar_init(uint64_t * mbar, uint32_t count) {
    const uint32_t addr = dfw_cvta_shared_u32(mbar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

static __device__ __forceinline__ void dfw_mbar_inval(uint64_t * mbar) {
    const uint32_t addr = dfw_cvta_shared_u32(mbar);
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}

static __device__ __forceinline__ void dfw_mbar_arrive_cp_async(uint64_t * mbar) {
    const uint32_t addr = dfw_cvta_shared_u32(mbar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}

static __device__ __forceinline__ void dfw_mbar_wait(uint64_t * mbar, uint32_t phase) {
    const uint32_t addr = dfw_cvta_shared_u32(mbar);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "DFW_WAIT_LOOP_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra DFW_WAIT_LOOP_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
#else
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "DFW_WAIT_LOOP_%=:\n"
        "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra DFW_WAIT_LOOP_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
#endif
}
#endif

template <int RW, int TW, int MR, int NT, int NS>
__global__ void __launch_bounds__(256, 1)
dfw_gemm_s8tc_tile_kernel(
        const int8_t * __restrict__ w_s8,
        const float *  __restrict__ sw,
        const uint4 *  __restrict__ xq4,
        const float *  __restrict__ sx,
        float *        __restrict__ y_out,
        int M,
        int m_pad,
        int rows,
        int cols) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    static_assert(RW * TW == 8, "Must use exactly 8 warps (256 threads)");
    static_assert(MR * NT <= 16, "Accumulator tile cap MR*NT <= 16");
    static_assert(NS >= 2 && NS <= 11, "Pipeline stage count out of range");

    constexpr int ROWS          = RW * MR * 16;
    constexpr int NT_TOTAL      = TW * NT;
    constexpr int TOK           = NT_TOTAL * 8;
    constexpr int W_VEC_K32     = ROWS * 2;
    constexpr int X_VEC_K64     = NT_TOTAL * 32;
    constexpr int W_STAGE_BYTES = ROWS * 32;
    constexpr int X_STAGE_BYTES = NT_TOTAL * 32 * 16;
    constexpr int TOTAL_SMEM    = NS * W_STAGE_BYTES + 2 * X_STAGE_BYTES + ((NS + 2) * 8);
    static_assert(TOTAL_SMEM <= 101376, "sm_86 dynamic SMEM limit exceeded");

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t *   s_W    = reinterpret_cast<int8_t *>(smem_raw);
    uint4 *    s_X    = reinterpret_cast<uint4 *>(smem_raw + NS * W_STAGE_BYTES);
    uint64_t * mbar   = reinterpret_cast<uint64_t *>(smem_raw + NS * W_STAGE_BYTES + 2 * X_STAGE_BYTES);
    uint64_t * x_mbar = mbar + NS;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_id = lane >> 2;
    const int c_id = lane & 3;
    const int rw   = warp / TW;
    const int tw   = warp % TW;

    const int row_base = blockIdx.x * ROWS;
    if (row_base >= rows) {
        return;
    }

    const int n_k32    = cols >> 5;
    const int n_k4     = n_k32 >> 1;
    const int total_nt = m_pad >> 3;

    if (tid == 0) {
        for (int s = 0; s < NS; ++s) {
            dfw_mbar_init(&mbar[s], 256u);
        }
        dfw_mbar_init(&x_mbar[0], 256u);
        dfw_mbar_init(&x_mbar[1], 256u);
    }
    __syncthreads();

    auto issue_w_stage = [&](int s, int k32_idx) {
        uint4 * dst = reinterpret_cast<uint4 *>(s_W + s * W_STAGE_BYTES);
        const int g_col = k32_idx * 32;
#pragma unroll
        for (int idx = tid; idx < W_VEC_K32; idx += 256) {
            const int r_loc = idx >> 1;
            const int half  = idx & 1;
            const int8_t * src = w_s8 + (size_t) (row_base + r_loc) * (size_t) cols + g_col + half * 16;
            dfw_cp_async_16(&dst[idx], src);
        }
    };

    auto issue_x_pair = [&](int buf_idx, int k4_global) {
        const int g  = k4_global >> 2;
        const int k4 = k4_global & 3;
        uint4 * dst = s_X + buf_idx * (NT_TOTAL * 32);
#pragma unroll
        for (int idx = tid; idx < X_VEC_K64; idx += 256) {
            const int nt_loc = idx >> 5;
            const int ml     = idx & 31;
            const size_t xoff = (((size_t) g * (size_t) total_nt + (size_t) nt_loc) * 4u + (size_t) k4) * 32u + (size_t) ml;
            dfw_cp_async_16(&dst[idx], &xq4[xoff]);
        }
    };

    int32_t acc[MR][NT][4];
#pragma unroll
    for (int mr = 0; mr < MR; ++mr) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mr][nt][0] = acc[mr][nt][1] = acc[mr][nt][2] = acc[mr][nt][3] = 0;
        }
    }

    const int prime_w = (NS - 1 < n_k32) ? (NS - 1) : n_k32;
    for (int s = 0; s < prime_w; ++s) {
        issue_w_stage(s, s);
        __syncwarp();
        dfw_mbar_arrive_cp_async(&mbar[s]);
    }
    if (n_k4 > 0) {
        issue_x_pair(0, 0);
        __syncwarp();
        dfw_mbar_arrive_cp_async(&x_mbar[0]);
    }

    for (int k = 0; k < n_k32; ++k) {
        const int s_cur  = k % NS;
        const int phase  = (k / NS) & 1;
        const int k4_cur = k >> 1;
        const int x_buf  = k4_cur & 1;
        const int is_odd = k & 1;

        const int k_next = k + prime_w;
        if (k_next < n_k32) {
            const int s_load = k_next % NS;
            issue_w_stage(s_load, k_next);
            __syncwarp();
            dfw_mbar_arrive_cp_async(&mbar[s_load]);
        }
        if (!is_odd && k4_cur + 1 < n_k4) {
            const int x_next = (k4_cur + 1) & 1;
            issue_x_pair(x_next, k4_cur + 1);
            __syncwarp();
            dfw_mbar_arrive_cp_async(&x_mbar[x_next]);
        }

        dfw_mbar_wait(&mbar[s_cur], (uint32_t) phase);
        if (!is_odd) {
            dfw_mbar_wait(&x_mbar[x_buf], (uint32_t) ((k4_cur >> 1) & 1));
        }

        const int8_t * sw_ptr = s_W + s_cur * W_STAGE_BYTES;
        const uint4 *  sx_ptr = s_X + x_buf * (NT_TOTAL * 32);

        uint32_t a[MR][4];
#pragma unroll
        for (int mr = 0; mr < MR; ++mr) {
            const int r0 = (rw * MR + mr) * 16 + r_id;
            const int r1 = r0 + 8;
            a[mr][0] = *reinterpret_cast<const uint32_t *>(sw_ptr + r0 * 32 + c_id * 4);
            a[mr][1] = *reinterpret_cast<const uint32_t *>(sw_ptr + r1 * 32 + c_id * 4);
            a[mr][2] = *reinterpret_cast<const uint32_t *>(sw_ptr + r0 * 32 + 16 + c_id * 4);
            a[mr][3] = *reinterpret_cast<const uint32_t *>(sw_ptr + r1 * 32 + 16 + c_id * 4);
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int nt_loc = tw * NT + nt;
            const uint4 xv = sx_ptr[nt_loc * 32 + lane];
            const uint32_t b0 = is_odd ? xv.z : xv.x;
            const uint32_t b1 = is_odd ? xv.w : xv.y;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+r"(acc[mr][nt][0]), "+r"(acc[mr][nt][1]), "+r"(acc[mr][nt][2]), "+r"(acc[mr][nt][3])
                    : "r"(a[mr][0]), "r"(a[mr][1]), "r"(a[mr][2]), "r"(a[mr][3]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int s = 0; s < NS; ++s) {
            dfw_mbar_inval(&mbar[s]);
        }
        dfw_mbar_inval(&x_mbar[0]);
        dfw_mbar_inval(&x_mbar[1]);
    }

#pragma unroll
    for (int mr = 0; mr < MR; ++mr) {
        const int r0 = row_base + (rw * MR + mr) * 16 + r_id;
        const int r1 = r0 + 8;
        const float sw0 = sw[r0];
        const float sw1 = sw[r1];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = (tw * NT + nt) * 8 + c_id * 2;
            const int t1 = t0 + 1;
            if (t0 < M) {
                const float s0 = sx[t0];
                y_out[(size_t) t0 * (size_t) rows + (size_t) r0] = (float) acc[mr][nt][0] * (sw0 * s0);
                y_out[(size_t) t0 * (size_t) rows + (size_t) r1] = (float) acc[mr][nt][2] * (sw1 * s0);
            }
            if (t1 < M) {
                const float s1 = sx[t1];
                y_out[(size_t) t1 * (size_t) rows + (size_t) r0] = (float) acc[mr][nt][1] * (sw0 * s1);
                y_out[(size_t) t1 * (size_t) rows + (size_t) r1] = (float) acc[mr][nt][3] * (sw1 * s1);
            }
        }
    }
    (void) TOK;
#else
    (void) w_s8; (void) sw; (void) xq4; (void) sx; (void) y_out;
    (void) M; (void) m_pad; (void) rows; (void) cols;
#endif
}

template <int RW, int TW, int MR, int NT, int NS>
static int launch_s8tc_cfg(
        const int8_t * w_s8,
        const float *  sw,
        const void *   xq,
        const float *  sx,
        float *        y_out,
        int            M,
        int            m_pad,
        int            rows,
        int            cols,
        cudaStream_t   stream) {
    constexpr int ROWS          = RW * MR * 16;
    constexpr int NT_TOTAL      = TW * NT;
    constexpr int TOK           = NT_TOTAL * 8;
    constexpr int W_STAGE_BYTES = ROWS * 32;
    constexpr int X_STAGE_BYTES = NT_TOTAL * 32 * 16;
    constexpr int TOTAL_SMEM    = NS * W_STAGE_BYTES + 2 * X_STAGE_BYTES + (NS + 2) * 8;

    if (m_pad != TOK || M < 1 || M > TOK || (rows % ROWS) != 0 || (cols % 256) != 0 || cols <= 0) {
        return -1;
    }
    if (!dfw_is_aligned(w_s8, 16) || !dfw_is_aligned(xq, 16)) {
        return -1;
    }

    int dev = 0;
    const cudaError_t de = cudaGetDevice(&dev);
    if (de != cudaSuccess || dev < 0) {
        return (int) (de != cudaSuccess ? de : cudaErrorInvalidDevice);
    }
    int cc_major = 0;
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || cc_major < 8) {
        return -1;
    }
    static std::atomic<bool> attr_set[DFW_MAX_DEVICES] = {};
    if (dev >= DFW_MAX_DEVICES || !attr_set[dev].load(std::memory_order_relaxed)) {
        const cudaError_t ae = cudaFuncSetAttribute(
            dfw_gemm_s8tc_tile_kernel<RW, TW, MR, NT, NS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            TOTAL_SMEM);
        if (ae != cudaSuccess) {
            return (int) ae;
        }
        if (dev < DFW_MAX_DEVICES) {
            attr_set[dev].store(true, std::memory_order_relaxed);
        }
    }

    const int n_row_tiles = rows / ROWS;
    dfw_gemm_s8tc_tile_kernel<RW, TW, MR, NT, NS><<<n_row_tiles, 256, TOTAL_SMEM, stream>>>(
        w_s8, sw, reinterpret_cast<const uint4 *>(xq), sx, y_out, M, m_pad, rows, cols);
    return (int) cudaGetLastError();
}

} // namespace

int ggml_cuda_dflash_device_active_blocks() {
    static std::atomic<int> cached_occ[DFW_MAX_DEVICES] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return 1;
    }
    if (dev < DFW_MAX_DEVICES) {
        int val = cached_occ[dev].load(std::memory_order_relaxed);
        if (val > 0) {
            return val;
        }
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dfw_bidir_attn_tc_kernel, 128, 0) == cudaSuccess && occ > 0) {
            cached_occ[dev].store(occ, std::memory_order_relaxed);
            return occ;
        }
        return 1;
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dfw_bidir_attn_tc_kernel, 128, 0) == cudaSuccess && occ > 0) {
        return occ;
    }
    return 1;
}

int ggml_cuda_dflash_bidir_attn_ex(
        const void *    qkv,
        const void *    ring_k,
        const void *    ring_v,
        const int32_t * slot_a,
        const int32_t * ctx_len_a,
        const int32_t * ctx_beg_a,
        float *         part_o,
        float *         part_l,
        void *          out,
        int             M,
        int             block_len,
        int             n_layer,
        int             il,
        int             ring_cap,
        int             swa_window,
        float           kq_scale,
        int             n_parts_override,
        int             output_mode,
        dfw_stream_t    stream) {
    if (qkv == nullptr || ring_k == nullptr || ring_v == nullptr ||
        slot_a == nullptr || ctx_len_a == nullptr) {
        return -1;
    }
    if (output_mode != DFW_OUT_FINAL_FP16 && output_mode != DFW_OUT_PARTIALS) {
        return -1;
    }
    if (output_mode == DFW_OUT_FINAL_FP16 && out == nullptr) {
        return -1;
    }
    if (block_len < 1 || block_len > 16 || M <= 0 || (M % block_len) != 0 ||
        n_layer <= 0 || il < 0 || il >= n_layer || ring_cap <= 0 || swa_window < block_len) {
        return -1;
    }
    if (ring_cap < swa_window - block_len) {
        return -1; // prevents silent ring wraparound aliasing
    }
    if (!dfw_is_aligned(qkv, 8) || !dfw_is_aligned(ring_k, 8) || !dfw_is_aligned(ring_v, 8)) {
        return -1;
    }
    if (output_mode == DFW_OUT_FINAL_FP16 && !dfw_is_aligned(out, 4)) {
        return -1;
    }
    {
        int dev = 0, cc_major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cc_major < 8) {
            return -1;
        }
    }

    const int batch_size = M / block_len;
    const bool use_onewave = (n_parts_override <= 0) && ggml_cuda_dflash_onewave_enabled();
    int n_parts = n_parts_override;
    if (n_parts <= 0) {
        if (use_onewave) {
            n_parts = ggml_cuda_dflash_onewave_n_parts(
                ggml_cuda_dflash_device_sm_count(),
                DFW_N_HEAD_KV,
                batch_size,
                DFW_MAX_PARTS,
                ggml_cuda_dflash_device_active_blocks());
        } else {
            n_parts = ggml_cuda_dflash_legacy_n_parts(batch_size, DFW_MAX_PARTS);
        }
    }
    if (n_parts < 1) {
        n_parts = 1;
    }
    if (n_parts > DFW_MAX_PARTS) {
        n_parts = DFW_MAX_PARTS;
    }
    const bool write_partials_always = (output_mode == DFW_OUT_PARTIALS);
    if ((n_parts > 1 || write_partials_always) && (part_o == nullptr || part_l == nullptr)) {
        return -1;
    }

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(batch_size * n_parts, DFW_N_HEAD_KV);
    dfw_bidir_attn_tc_kernel<<<grid, 128, 0, s>>>(
        reinterpret_cast<const half *>(qkv),
        reinterpret_cast<const half *>(ring_k),
        reinterpret_cast<const half *>(ring_v),
        slot_a, ctx_len_a, ctx_beg_a,
        part_o, part_l, reinterpret_cast<half *>(out),
        batch_size, block_len, n_parts, n_layer, il, ring_cap, swa_window,
        write_partials_always ? 1 : 0, kq_scale);
    if (n_parts > 1 && output_mode == DFW_OUT_FINAL_FP16) {
        dim3 cgrid(M, DFW_N_HEAD);
        dfw_bidir_attn_combine_kernel<<<cgrid, 128, 0, s>>>(
            part_o, part_l, reinterpret_cast<half *>(out), M, n_parts);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -(int) err;
    }
    if (use_onewave) {
        g_dfw_onewave_fires.fetch_add(1, std::memory_order_relaxed);
    }
    return n_parts;
}

int ggml_cuda_dflash_bidir_attn(
        const void *    qkv,
        const void *    ring_k,
        const void *    ring_v,
        const int32_t * slot_a,
        const int32_t * ctx_len_a,
        const int32_t * ctx_beg_a,
        float *         part_o,
        float *         part_l,
        void *          out,
        int             M,
        int             block_len,
        int             n_layer,
        int             il,
        int             ring_cap,
        int             swa_window,
        float           kq_scale,
        int             n_parts_override,
        dfw_stream_t    stream) {
    return ggml_cuda_dflash_bidir_attn_ex(
        qkv, ring_k, ring_v, slot_a, ctx_len_a, ctx_beg_a,
        part_o, part_l, out, M, block_len, n_layer, il, ring_cap, swa_window,
        kq_scale, n_parts_override, DFW_OUT_FINAL_FP16, stream);
}

int ggml_cuda_dflash_combine_gate_quant(
        const float * part_o,
        const float * part_l,
        const void *  gate_src,
        int           gate_stride,
        int           gate_offset,
        void *        xq,
        float *       xs,
        float *       sx,
        void *        lora_x_out,
        int           M,
        int           m_pad,
        int           n_splits,
        int           split2_mode,
        dfw_stream_t  stream) {
    if (part_o == nullptr || part_l == nullptr || gate_src == nullptr ||
        xq == nullptr || xs == nullptr || sx == nullptr) {
        return -1;
    }
    if (M < 1 || m_pad < M || (m_pad % 8) != 0 || n_splits < 1 ||
        gate_offset < 0 || gate_stride < gate_offset + DFW_Q_DIM ||
        (gate_offset & 3) != 0 || (gate_stride & 3) != 0) {
        return -1;
    }
    if (!dfw_is_aligned(part_o, 16) || !dfw_is_aligned(xq, 16) || !dfw_is_aligned(gate_src, 8)) {
        return -1;
    }
    if (lora_x_out != nullptr && !dfw_is_aligned(lora_x_out, 8)) {
        return -1;
    }

    const bool use_split2 =
        (split2_mode == 1 && M > 1) ||
        (split2_mode < 0 && ggml_cuda_combine_split2_enabled() && M > 1 && m_pad >= 32 && m_pad <= 64);

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (use_split2) {
        dim3 grid(m_pad, 2);
        if (lora_x_out != nullptr) {
            dfw_combine_gate_quant_split2_kernel<true><<<grid, 256, 0, s>>>(
                part_o, part_l, reinterpret_cast<const half *>(gate_src),
                gate_stride, gate_offset,
                reinterpret_cast<uint4 *>(xq), xs, sx,
                M, m_pad, n_splits, reinterpret_cast<half *>(lora_x_out));
        } else {
            dfw_combine_gate_quant_split2_kernel<false><<<grid, 256, 0, s>>>(
                part_o, part_l, reinterpret_cast<const half *>(gate_src),
                gate_stride, gate_offset,
                reinterpret_cast<uint4 *>(xq), xs, sx,
                M, m_pad, n_splits, nullptr);
        }
    } else {
        if (lora_x_out != nullptr) {
            dfw_combine_gate_quant_kernel<true><<<m_pad, 256, 0, s>>>(
                part_o, part_l, reinterpret_cast<const half *>(gate_src),
                gate_stride, gate_offset,
                reinterpret_cast<uint4 *>(xq), xs, sx,
                M, m_pad, n_splits, reinterpret_cast<half *>(lora_x_out));
        } else {
            dfw_combine_gate_quant_kernel<false><<<m_pad, 256, 0, s>>>(
                part_o, part_l, reinterpret_cast<const half *>(gate_src),
                gate_stride, gate_offset,
                reinterpret_cast<uint4 *>(xq), xs, sx,
                M, m_pad, n_splits, nullptr);
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess && use_split2) {
        g_dfw_split2_fires.fetch_add(1, std::memory_order_relaxed);
    }
    return (int) err;
}

int ggml_cuda_dflash_gemm_s8tc_tile(
        const int8_t * w_s8,
        const float *  sw,
        const void *   xq,
        const float *  sx,
        float *        y_out,
        int            M,
        int            m_pad,
        int            rows,
        int            cols,
        int            shape_tok,
        dfw_stream_t   stream) {
    if (w_s8 == nullptr || sw == nullptr || xq == nullptr || sx == nullptr || y_out == nullptr) {
        return -1;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (shape_tok == DFW_TILE_256x40) {
        return launch_s8tc_cfg<8, 1, 2, 5, 8>(w_s8, sw, xq, sx, y_out, M, m_pad, rows, cols, s);
    }
    if (shape_tok == DFW_TILE_128x40) {
        return launch_s8tc_cfg<8, 1, 1, 5, 8>(w_s8, sw, xq, sx, y_out, M, m_pad, rows, cols, s);
    }
    if (shape_tok == DFW_TILE_256x48) {
        return launch_s8tc_cfg<4, 2, 4, 3, 5>(w_s8, sw, xq, sx, y_out, M, m_pad, rows, cols, s);
    }
    if (shape_tok == DFW_TILE_128x48) {
        return launch_s8tc_cfg<4, 2, 2, 3, 8>(w_s8, sw, xq, sx, y_out, M, m_pad, rows, cols, s);
    }
    return -1;
}

#else // GGML_USE_HIP || GGML_USE_MUSA

int ggml_cuda_dflash_device_sm_count() { return 82; }
int ggml_cuda_dflash_device_active_blocks() { return 1; }
int ggml_cuda_dflash_bidir_attn_ex(const void *, const void *, const void *, const int32_t *, const int32_t *, const int32_t *, float *, float *, void *, int, int, int, int, int, int, float, int, int, dfw_stream_t) { return -1; }
int ggml_cuda_dflash_bidir_attn(const void *, const void *, const void *, const int32_t *, const int32_t *, const int32_t *, float *, float *, void *, int, int, int, int, int, int, float, int, dfw_stream_t) { return -1; }
int ggml_cuda_dflash_combine_gate_quant(const float *, const float *, const void *, int, int, void *, float *, float *, void *, int, int, int, int, dfw_stream_t) { return -1; }
int ggml_cuda_dflash_gemm_s8tc_tile(const int8_t *, const float *, const void *, const float *, float *, int, int, int, int, int, dfw_stream_t) { return -1; }

#endif
