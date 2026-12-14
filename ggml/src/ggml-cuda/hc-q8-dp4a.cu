// [Q4-HC-Q8-TC] Ampere Tensor Core Q8_0 hyper-connection kernels for T = 2..8 (and T = 9..32 via wide IMMA2) tokens
// (16-byte aligned Q8_0 cp.async.cg.L2::evict_first).
//
// Default path (mode = 1): 15-bit 2-slice per-32-element IMMA.16832.S8 (q15 = 128*qhi + qlo)
//   - Isolates each 32-element Q8_0 block with its own FP32 scale dx = amax / 16256.0f, providing
//     15-bit mantissa precision (16x finer than 10-bit TF32) while staying immune to 100x-10,000x
//     hyper-connection residual outliers across 80 layers.
//   - Cooperative 2-warp-per-tile split_k=8 down matmul (8 warps, REG:53, STACK:0) with fused
//     32-row pair epilogue that pre-quantizes SiLU(act) into an L2-resident scratch ring for hc_up.
//   - Cooperative 2-warp-per-stream up matmul (8 warps, REG:48-50, STACK:0) reading L2-resident
//     pre-quantized act with zero redundant quantization.
// Fallback path (mode = 2, or non-R256 shapes): Ampere TF32 Tensor Core (mma.sync.m16n8k8).
//
// Kill switch:
//   GGML_CUDA_Q4_HC_Q8_DP4A=0|1|2|3|4 (default 1 = IMMA2-15b; 2 = TF32 fallback; 3 = down only; 4 = up only; 0 = off)

#include "hc-q8-dp4a.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "q8p.cuh"
#include "rq4.cuh"

static_assert(sizeof(block_q8_0) == 34, "hc-q8-tc: unexpected block_q8_0 size");
static_assert(QK8_0 == 32 && QK8_1 == 32, "hc-q8-tc: unexpected quant block size");

namespace {

static int hc_tc_mode() {
    static const int m = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_HC_Q8_DP4A");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 1;
    }();
    return m;
}

static bool hc_tc_device_ok_id(int device) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    return GGML_CUDA_CC_IS_NVIDIA(info.cc) && ampere_mma_available(info.cc) && info.warp_size == 32;
}

static bool hc_tc_device_ok(const ggml_backend_cuda_context & ctx) {
    return hc_tc_device_ok_id(ctx.device);
}

} // namespace

bool ggml_cuda_q4_hc_q8_dp4a_enabled() {
    const int m = hc_tc_mode();
    return m == 1 || m == 2 || m == 3 || m == 4;
}

bool ggml_cuda_q4_hc_q8_wide_enabled() {
    static const bool on = [] {
        if (const char * e = std::getenv("GGML_CUDA_Q4_HC_WIDE"); e && *e) {
            return std::atoi(e) != 0;
        }
        if (const char * e = std::getenv("GGML_CUDA_Q4_MU_WIDE"); e && *e) {
            return std::atoi(e) != 0;
        }
        return true;
    }();
    return on && hc_tc_mode() == 1;
}

namespace hctc {

static constexpr int BLK_PER_TILE   = 8;     // 8 block_q8_0 = 256 cols = 272 B = 17 * 16 B (exact 16B aligned!)
static constexpr int TILE_ROW_BYTES = 272;   // 8 * 34 B
static constexpr int WARP_TILE_B    = 16 * TILE_ROW_BYTES; // 4,352 B per warp (16 rows x 8 blocks)
static constexpr int DOWN_WARPS     = 4;     // 128 threads/CTA -> 4 * 4,352 B = 17,408 B SMEM
static constexpr int UP_WARPS       = 4;     // 128 threads/CTA -> 1 warp per stream s = 0..3, 16 cols/CTA
static constexpr int HCD_CNT_SLOTS  = 16;
static constexpr int HCD_CNT_SLABS  = 128;   // supports n_rows <= 128 * 16 = 2048
static constexpr int HCU_CNT_SLOTS  = 16;
static constexpr int HCU_CNT        = 256;   // supports n_embd <= 8192

static constexpr int HCD_ACT_RING   = 4;
static constexpr int HCD_ACT_SLOTS  = HCD_CNT_SLOTS * HCD_ACT_RING;

static __device__ unsigned int g_down_arrive[HCD_CNT_SLOTS * HCD_CNT_SLABS];
static __device__ unsigned int g_up_arrive[HCU_CNT_SLOTS * HCU_CNT];
static __device__ uint2        g_act_xq[HCD_ACT_SLOTS * 8 * 8 * 8]; // 256 KB static L2-friendly scratch
static __device__ float        g_act_xs[HCD_ACT_SLOTS * 8 * 8];     // 16 KB
static constexpr int           HCD_WIDE_MAX_T = 32;
static __device__ uint2        g_act_xq_w[HCD_ACT_SLOTS * 8 * HCD_WIDE_MAX_T * 8]; // 1 MB static L2-friendly wide scratch
static __device__ float        g_act_xs_w[HCD_ACT_SLOTS * 8 * HCD_WIDE_MAX_T];     // 64 KB

static int down_cnt_slot(const ggml_backend_cuda_context & ctx) {
    if (ctx.curr_stream_no != 0) {
        return -1;
    }
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < HCD_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

static int up_cnt_slot(const ggml_backend_cuda_context & ctx) {
    if (ctx.curr_stream_no != 0) {
        return -1;
    }
    static std::mutex mtx;
    static std::unordered_map<const void *, int> slots;
    static int next = 0;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = slots.find(&ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next < HCU_CNT_SLOTS ? next++ : -1;
    slots[&ctx] = slot;
    return slot;
}

struct ActSlotEntry {
    const void        * ctx         = nullptr;
    uint64_t            graph_epoch = 0;
    int                 device      = -1;
    cudaStream_t        stream      = nullptr;
    const ggml_tensor * down_tensor = nullptr;
    const void        * down_ptr    = nullptr;
    int                 T           = 0;
    bool                valid       = false;
};

static std::mutex    g_act_ring_mu;
static ActSlotEntry  g_act_ring[HCD_CNT_SLOTS][HCD_ACT_RING];
static int           g_act_ring_next[HCD_CNT_SLOTS];

static int act_slot_alloc(
        ggml_backend_cuda_context & ctx,
        int d_slot,
        const ggml_tensor * down,
        int T) {
    if (ctx.curr_stream_no != 0 || d_slot < 0 || d_slot >= HCD_CNT_SLOTS || down == nullptr || down->data == nullptr) {
        return -1;
    }
    const cudaStream_t st = ctx.stream();
    std::lock_guard<std::mutex> lock(g_act_ring_mu);
    for (int i = 0; i < HCD_ACT_RING; ++i) {
        ActSlotEntry & prev = g_act_ring[d_slot][i];
        if (prev.valid && prev.ctx == &ctx && (prev.down_tensor == down || prev.down_ptr == down->data)) {
            prev.valid = false;
        }
    }
    const int r = g_act_ring_next[d_slot] & (HCD_ACT_RING - 1);
    g_act_ring_next[d_slot] = (r + 1) & (HCD_ACT_RING - 1);
    ActSlotEntry & e = g_act_ring[d_slot][r];
    e.ctx         = &ctx;
    e.graph_epoch = ctx.graph_epoch;
    e.device      = ctx.device;
    e.stream      = st;
    e.down_tensor = down;
    e.down_ptr    = down->data;
    e.T           = T;
    e.valid       = true;
    return d_slot * HCD_ACT_RING + r;
}

static void act_slot_invalidate(const ggml_backend_cuda_context & ctx, int d_slot, const ggml_tensor * down) {
    if (d_slot < 0 || d_slot >= HCD_CNT_SLOTS || down == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_act_ring_mu);
    for (int r = 0; r < HCD_ACT_RING; ++r) {
        ActSlotEntry & e = g_act_ring[d_slot][r];
        if (e.valid && e.ctx == &ctx && (e.down_tensor == down || e.down_ptr == down->data)) {
            e.valid = false;
        }
    }
}

static int act_slot_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * down, int T) {
    if (ctx.curr_stream_no != 0 || down == nullptr || down->data == nullptr) {
        return -1;
    }
    const int d_slot = down_cnt_slot(ctx);
    if (d_slot < 0 || d_slot >= HCD_CNT_SLOTS) {
        return -1;
    }
    const cudaStream_t st = ctx.stream();
    std::lock_guard<std::mutex> lock(g_act_ring_mu);
    for (int r = 0; r < HCD_ACT_RING; ++r) {
        const ActSlotEntry & e = g_act_ring[d_slot][r];
        if (e.valid && e.ctx == &ctx && e.graph_epoch == ctx.graph_epoch &&
                e.device == ctx.device && e.stream == st &&
                e.down_tensor == down && e.down_ptr == down->data && e.T == T) {
            return d_slot * HCD_ACT_RING + r;
        }
    }
    return -1;
}

static void set_carveout_once(std::atomic<uint32_t> & mask, int device, const void * fn, int carveout) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (mask.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    if (bit != 0u) {
        mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

struct PostFold {
    const float * blk;
    const float * post;
    const float * res;
    float       * h;
    int64_t       sb1;
    int64_t       sp0;
    int64_t       sp1;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

static __device__ __forceinline__ void cp_async16_ef(void * smem, const void * gmem, uint64_t policy) {
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem), "l"(policy) : "memory");
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ uint32_t f32_to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

static __device__ __forceinline__ void mma_m16n8k8_tf32(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Compute 16 rows x N tokens over 8 block_q8_0 (256 cols) already staged in `tile_s` [16 x 272 B].
// `X_tf32` is row-major [N, K] pre-rounded TF32 bit patterns (uint32_t) or F32 (if CVT_X=true).
template <bool CVT_X>
static __device__ __forceinline__ void eval_tile8_tf32(
        const uint8_t * __restrict__ tile_s,
        const void    * __restrict__ X_ptr,
        int K,
        int k_tile_base,
        int N,
        int g,
        int t,
        float (&acc)[4]) {
    const uint8_t * const r0_s = tile_s + g * TILE_ROW_BYTES;
    const uint8_t * const r1_s = tile_s + (g + 8) * TILE_ROW_BYTES;
    const bool has_n = (g < N);
    const int64_t x_row_off = has_n ? ((int64_t) g * K + k_tile_base) : 0;

#pragma unroll 2
    for (int b = 0; b < BLK_PER_TILE; ++b) {
        const uint8_t * const b0_s = r0_s + b * 34;
        const uint8_t * const b1_s = r1_s + b * 34;
        const float d0 = __half2float(*reinterpret_cast<const half *>(b0_s));
        const float d1 = __half2float(*reinterpret_cast<const half *>(b1_s));
        const int8_t * const qs0 = reinterpret_cast<const int8_t *>(b0_s + 2);
        const int8_t * const qs1 = reinterpret_cast<const int8_t *>(b1_s + 2);

        float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const int ko0 = k8 * 8 + t;
            const int ko1 = ko0 + 4;
            // Every int8 value has <= 7 mantissa bits -> __float_as_uint((float) q) is exact TF32!
            const uint32_t a0 = __float_as_uint((float) qs0[ko0]);
            const uint32_t a1 = __float_as_uint((float) qs1[ko0]);
            const uint32_t a2 = __float_as_uint((float) qs0[ko1]);
            const uint32_t a3 = __float_as_uint((float) qs1[ko1]);

            uint32_t b0 = 0u, b1 = 0u;
            if (has_n) {
                const int64_t xk0 = x_row_off + b * 32 + ko0;
                const int64_t xk1 = xk0 + 4;
                if constexpr (CVT_X) {
                    const float * xf = reinterpret_cast<const float *>(X_ptr);
                    b0 = f32_to_tf32(__ldg(xf + xk0));
                    b1 = f32_to_tf32(__ldg(xf + xk1));
                } else {
                    const uint32_t * xu = reinterpret_cast<const uint32_t *>(X_ptr);
                    b0 = __ldg(xu + xk0);
                    b1 = __ldg(xu + xk1);
                }
            }
            mma_m16n8k8_tf32(p, a0, a1, a2, a3, b0, b1);
        }
        acc[0] = __fmaf_rn(p[0], d0, acc[0]);
        acc[1] = __fmaf_rn(p[1], d0, acc[1]);
        acc[2] = __fmaf_rn(p[2], d1, acc[2]);
        acc[3] = __fmaf_rn(p[3], d1, acc[3]);
    }
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int32_t (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Quantize 32 values across a warp into exact 15-bit 2-slice (qhi * 128 + qlo) + per-32 scale dx.
static __device__ __forceinline__ void quant32_imma2_warp(
        float val, int lane, uint2 * __restrict__ xq_blk_tok, float * __restrict__ xs_blk_tok) {
    float amax = fabsf(val);
    amax = warp_reduce_max(amax);
    const float dx  = (amax > 1e-30f) ? (amax * (1.0f / 16256.0f)) : 0.0f;
    const float inv = (amax > 1e-30f) ? (16256.0f / amax) : 0.0f;
    int32_t q15 = __float2int_rn(val * inv);
    q15 = max(-16256, min(16256, q15));
    const int32_t qhi = (q15 + 64) >> 7;
    const int32_t qlo = q15 - qhi * 128;

    const uint32_t b_hi = (uint32_t) (uint8_t) (int8_t) qhi;
    const uint32_t b_lo = (uint32_t) (uint8_t) (int8_t) qlo;
    const uint32_t h01  = b_hi | (__shfl_xor_sync(0xffffffffu, b_hi, 1) << 8);
    const uint32_t l01  = b_lo | (__shfl_xor_sync(0xffffffffu, b_lo, 1) << 8);
    const uint32_t h23  = __shfl_xor_sync(0xffffffffu, h01, 2);
    const uint32_t l23  = __shfl_xor_sync(0xffffffffu, l01, 2);
    if ((lane & 3) == 0) {
        xq_blk_tok[lane >> 2] = make_uint2(h01 | (h23 << 16), l01 | (l23 << 16));
    }
    if (lane == 0) {
        *xs_blk_tok = dx;
    }
}

// Pack 4 floats (holding 1/8 of a 32-elem block across 8 adjacent lanes l8=0..7) into 15-bit 2-slice (qhi, qlo).
static __device__ __forceinline__ void quant32_imma2_f4(
        float4 a, int l8, uint2 * __restrict__ xq_blk_tok, float * __restrict__ xs_blk_tok) {
    float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float dx  = (amax > 1e-30f) ? (amax * (1.0f / 16256.0f)) : 0.0f;
    const float inv = (amax > 1e-30f) ? (16256.0f / amax) : 0.0f;

    auto q15_split = [&](float v, uint32_t & bhi, uint32_t & blo) {
        int32_t q15 = __float2int_rn(v * inv);
        q15 = max(-16256, min(16256, q15));
        const int32_t qhi = (q15 + 64) >> 7;
        const int32_t qlo = q15 - qhi * 128;
        bhi = (uint32_t) (uint8_t) (int8_t) qhi;
        blo = (uint32_t) (uint8_t) (int8_t) qlo;
    };
    uint32_t h0, l0, h1, l1, h2, l2, h3, l3;
    q15_split(a.x, h0, l0);
    q15_split(a.y, h1, l1);
    q15_split(a.z, h2, l2);
    q15_split(a.w, h3, l3);
    xq_blk_tok[l8] = make_uint2(
        h0 | (h1 << 8) | (h2 << 16) | (h3 << 24),
        l0 | (l1 << 8) | (l2 << 16) | (l3 << 24));
    if (l8 == 0) {
        *xs_blk_tok = dx;
    }
}

// Compute 16 rows x N tokens over HALF a tile (4 block_q8_0 = 128 cols, bp = bp_start..bp_start+1) in `tile_s`.
static __device__ __forceinline__ void eval_half4_imma2(
        const uint8_t * __restrict__ tile_s,
        const uint2   * __restrict__ Xq,
        const float   * __restrict__ Xs,
        int b_base,
        int bp_start,
        int N,
        int g,
        int t,
        float (&acc)[4]) {
    const uint8_t * const r0_s = tile_s + g * TILE_ROW_BYTES;
    const uint8_t * const r1_s = tile_s + (g + 8) * TILE_ROW_BYTES;
    const bool has_n = (g < N);
    const int c0 = 2 * t;
    const int c1 = c0 + 1;

    auto eval_blk = [&](int b_rel, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float d0, float d1) {
        const int bi = b_base + b_rel;
        uint2 v0 = make_uint2(0u, 0u);
        uint2 v1 = make_uint2(0u, 0u);
        if (has_n) {
            const int64_t qoff = (int64_t) (bi * 8 + g) * 8;
            v0 = __ldg(Xq + qoff + t);
            v1 = __ldg(Xq + qoff + 4 + t);
        }
        int32_t phi[4] = { 0, 0, 0, 0 };
        int32_t plo[4] = { 0, 0, 0, 0 };
        mma_m16n8k32_s8(phi, a0, a1, a2, a3, v0.x, v1.x);
        mma_m16n8k32_s8(plo, a0, a1, a2, a3, v0.y, v1.y);

        const float dx0 = (c0 < N) ? __ldg(Xs + (int64_t) bi * 8 + c0) : 0.0f;
        const float dx1 = (c1 < N) ? __ldg(Xs + (int64_t) bi * 8 + c1) : 0.0f;
        acc[0] = __fmaf_rn(d0 * dx0, __fmaf_rn(128.0f, (float) phi[0], (float) plo[0]), acc[0]);
        acc[1] = __fmaf_rn(d0 * dx1, __fmaf_rn(128.0f, (float) phi[1], (float) plo[1]), acc[1]);
        acc[2] = __fmaf_rn(d1 * dx0, __fmaf_rn(128.0f, (float) phi[2], (float) plo[2]), acc[2]);
        acc[3] = __fmaf_rn(d1 * dx1, __fmaf_rn(128.0f, (float) phi[3], (float) plo[3]), acc[3]);
    };

#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        const int bp = bp_start + i;
        const uint8_t * const p0 = r0_s + bp * 68;
        const uint8_t * const p1 = r1_s + bp * 68;
        {
            const uint32_t * w0 = reinterpret_cast<const uint32_t *>(p0);
            const uint32_t * w1 = reinterpret_cast<const uint32_t *>(p1);
            const float d0 = __half2float(*reinterpret_cast<const half *>(p0));
            const float d1 = __half2float(*reinterpret_cast<const half *>(p1));
            const uint32_t a0 = __funnelshift_r(w0[t],     w0[t + 1], 16);
            const uint32_t a1 = __funnelshift_r(w1[t],     w1[t + 1], 16);
            const uint32_t a2 = __funnelshift_r(w0[4 + t], w0[5 + t], 16);
            const uint32_t a3 = __funnelshift_r(w1[4 + t], w1[5 + t], 16);
            eval_blk(i * 2, a0, a1, a2, a3, d0, d1);
        }
        {
            const float d0 = __half2float(*reinterpret_cast<const half *>(p0 + 34));
            const float d1 = __half2float(*reinterpret_cast<const half *>(p1 + 34));
            const uint32_t * q0 = reinterpret_cast<const uint32_t *>(p0 + 36);
            const uint32_t * q1 = reinterpret_cast<const uint32_t *>(p1 + 36);
            eval_blk(i * 2 + 1, q0[t], q1[t], q0[4 + t], q1[4 + t], d0, d1);
        }
    }
}

// Wide multi-tile IMMA2 evaluator: unpacks each 16x32 Q8_0 weight tile ONCE and multiplies NT x 8 token columns.
// Exact 0-ULP arithmetic per column vs eval_half4_imma2.
template <int NT>
static __device__ __forceinline__ void eval_half4_imma2_wide(
        const uint8_t * __restrict__ tile_s,
        const uint2   * __restrict__ Xq,
        const float   * __restrict__ Xs,
        int b_base,
        int bp_start,
        int N,
        int g,
        int t,
        float (&acc)[NT][4]) {
    constexpr int T_STRIDE = 8 * NT;
    const uint8_t * const r0_s = tile_s + g * TILE_ROW_BYTES;
    const uint8_t * const r1_s = tile_s + (g + 8) * TILE_ROW_BYTES;

    auto eval_blk = [&](int b_rel, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float d0, float d1) {
        const int bi = b_base + b_rel;
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const int t_base = tt * 8;
            const int tok_g  = t_base + g;
            const int c0     = t_base + 2 * t;
            const int c1     = c0 + 1;
            uint2 v0 = make_uint2(0u, 0u);
            uint2 v1 = make_uint2(0u, 0u);
            if (tok_g < N) {
                const int64_t qoff = (int64_t) (bi * T_STRIDE + tok_g) * 8;
                v0 = __ldg(Xq + qoff + t);
                v1 = __ldg(Xq + qoff + 4 + t);
            }
            int32_t phi[4] = { 0, 0, 0, 0 };
            int32_t plo[4] = { 0, 0, 0, 0 };
            mma_m16n8k32_s8(phi, a0, a1, a2, a3, v0.x, v1.x);
            mma_m16n8k32_s8(plo, a0, a1, a2, a3, v0.y, v1.y);

            const float dx0 = (c0 < N) ? __ldg(Xs + (int64_t) bi * T_STRIDE + c0) : 0.0f;
            const float dx1 = (c1 < N) ? __ldg(Xs + (int64_t) bi * T_STRIDE + c1) : 0.0f;
            acc[tt][0] = __fmaf_rn(d0 * dx0, __fmaf_rn(128.0f, (float) phi[0], (float) plo[0]), acc[tt][0]);
            acc[tt][1] = __fmaf_rn(d0 * dx1, __fmaf_rn(128.0f, (float) phi[1], (float) plo[1]), acc[tt][1]);
            acc[tt][2] = __fmaf_rn(d1 * dx0, __fmaf_rn(128.0f, (float) phi[2], (float) plo[2]), acc[tt][2]);
            acc[tt][3] = __fmaf_rn(d1 * dx1, __fmaf_rn(128.0f, (float) phi[3], (float) plo[3]), acc[tt][3]);
        }
    };

#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
        const int bp = bp_start + i;
        const uint8_t * const p0 = r0_s + bp * 68;
        const uint8_t * const p1 = r1_s + bp * 68;
        {
            const uint32_t * w0 = reinterpret_cast<const uint32_t *>(p0);
            const uint32_t * w1 = reinterpret_cast<const uint32_t *>(p1);
            const float d0 = __half2float(*reinterpret_cast<const half *>(p0));
            const float d1 = __half2float(*reinterpret_cast<const half *>(p1));
            const uint32_t a0 = __funnelshift_r(w0[t],     w0[t + 1], 16);
            const uint32_t a1 = __funnelshift_r(w1[t],     w1[t + 1], 16);
            const uint32_t a2 = __funnelshift_r(w0[4 + t], w0[5 + t], 16);
            const uint32_t a3 = __funnelshift_r(w1[4 + t], w1[5 + t], 16);
            eval_blk(i * 2, a0, a1, a2, a3, d0, d1);
        }
        {
            const float d0 = __half2float(*reinterpret_cast<const half *>(p0 + 34));
            const float d1 = __half2float(*reinterpret_cast<const half *>(p1 + 34));
            const uint32_t * q0 = reinterpret_cast<const uint32_t *>(p0 + 36);
            const uint32_t * q1 = reinterpret_cast<const uint32_t *>(p1 + 36);
            eval_blk(i * 2 + 1, q0[t], q1[t], q0[4 + t], q1[4 + t], d0, d1);
        }
    }
}

template <bool SWIZZLE_IQ4>
static __device__ __forceinline__ void up_q8_block(const float xi, block_q8_1 * y, const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if constexpr (SWIZZLE_IQ4) {
        y->qs[2 * (iqs % 16) + iqs / 16] = q;
    } else {
        y->qs[iqs] = q;
    }
    const float sum = warp_reduce_sum<QK8_1>((float) q);
    if (iqs == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// HC_DOWN Stage 0: Single-Pass RMSNorm (+ optional folded hc_post) -> L2-resident TF32 xn + r_out
//   Grid: (4 streams, T tokens), Block: 256 threads. Reads x & wn EXACTLY ONCE!
// =================================================================================================
template <bool FOLD>
static __global__ void __launch_bounds__(256)
k_hc_down_stage_tf32(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const int                  n_embd,
        const int                  n_rows,
        const int                  T,
        const float                eps,
        uint32_t    * __restrict__ xn_tf32,
        float       * __restrict__ dst,
        const PostFold             pf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int s      = (int) blockIdx.x; // 0..3
    const int t      = (int) blockIdx.y; // 0..T-1
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hc_dim = 4 * n_embd;
    const int j_base = s * n_embd;

    __shared__ float s_wsum[8];

    // Pass 1: compute h (if FOLD) + stream sum-of-squares.
    // For n_embd == 2048, 256 threads x 2 float4s = 8 floats/thread (registers only, zero extra DRAM read!).
    float sq = 0.0f;
    if (n_embd <= 4096) {
        float4 v0[4]; // up to 4 * 1024 = 4096 floats
        float4 v_half = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int  n_it     = n_embd >> 10;       // full 1024-col chunks (0..4)
        const bool has_half = (n_embd & 512) != 0; // trailing 512-col chunk (512, 1536, 2560, 3584)
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it < n_it) {
                const int col = (it * 256 + tid) * 4;
                float4 xv;
                if constexpr (FOLD) {
                    const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                    const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                    xv = make_float4(
                        __fmaf_rn(bv.x, pv, rv.x),
                        __fmaf_rn(bv.y, pv, rv.y),
                        __fmaf_rn(bv.z, pv, rv.z),
                        __fmaf_rn(bv.w, pv, rv.w));
                    *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
                } else {
                    xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
                }
                v0[it] = xv;
                sq = __fmaf_rn(xv.x, xv.x, sq);
                sq = __fmaf_rn(xv.y, xv.y, sq);
                sq = __fmaf_rn(xv.z, xv.z, sq);
                sq = __fmaf_rn(xv.w, xv.w, sq);
            }
        }
        if (has_half && tid < 128) {
            const int col = (n_it * 256 + tid) * 4;
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            v_half = xv;
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }

        sq = warp_reduce_sum(sq);
        if (lane == 0) {
            s_wsum[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / n_embd + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it < n_it) {
                const int col = (it * 256 + tid) * 4;
                const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
                const float4 xv = v0[it];
                const uint4 tv = make_uint4(
                    f32_to_tf32((xv.x * rv) * gv.x),
                    f32_to_tf32((xv.y * rv) * gv.y),
                    f32_to_tf32((xv.z * rv) * gv.z),
                    f32_to_tf32((xv.w * rv) * gv.w));
                *reinterpret_cast<uint4 *>(xn_tf32 + (int64_t) t * hc_dim + j_base + col) = tv;
            }
        }
        if (has_half && tid < 128) {
            const int col = (n_it * 256 + tid) * 4;
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const uint4 tv = make_uint4(
                f32_to_tf32((v_half.x * rv) * gv.x),
                f32_to_tf32((v_half.y * rv) * gv.y),
                f32_to_tf32((v_half.z * rv) * gv.z),
                f32_to_tf32((v_half.w * rv) * gv.w));
            *reinterpret_cast<uint4 *>(xn_tf32 + (int64_t) t * hc_dim + j_base + col) = tv;
        }
    } else {
        // Fallback for n_embd > 4096 (two-pass over x / pf.h)
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) {
            s_wsum[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / n_embd + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];
        const float * const xsrc = FOLD ? pf.h : x;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            const float4 xv = *reinterpret_cast<const float4 *>(xsrc + (int64_t) t * hc_dim + j_base + col);
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const uint4 tv = make_uint4(
                f32_to_tf32((xv.x * rv) * gv.x),
                f32_to_tf32((xv.y * rv) * gv.y),
                f32_to_tf32((xv.z * rv) * gv.z),
                f32_to_tf32((xv.w * rv) * gv.w));
            *reinterpret_cast<uint4 *>(xn_tf32 + (int64_t) t * hc_dim + j_base + col) = tv;
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, n_embd, n_rows, T, eps, xn_tf32, dst, pf);
#endif
}

// =================================================================================================
// HC_DOWN Stage 1: Split-K TF32 Tensor Core Q8_0 Matmul (W_down + W_inject)
//   Grid: (ceil(n_rows/16), split_k), Block: 128 (4 warps).
//   For hc_dim=8192, split_k=8: each warp loads 1 single 8-block tile (16x272 B = 4,352 B)!
// =================================================================================================
template <int WARPS>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 2) ? 6 : 3)
k_hc_down_tf32_s1(
        const char     * __restrict__ wd, const int64_t sd,
        const char     * __restrict__ wi, const int64_t si,
        const uint32_t * __restrict__ xn_tf32,
        float          * __restrict__ part,
        const int R, const int n_rows, const int hc_dim,
        const int T, const int split_k,
        const int cnt_off, const float lo_scale, const float inj_scale,
        float          * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last_s;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int slab  = (int) blockIdx.x;
    const int sp    = (int) blockIdx.y;

    const int n_tiles_tot   = hc_dim >> 8;
    const int tiles_per_sp  = n_tiles_tot / split_k;
    const int tile_beg      = sp * tiles_per_sp;
    const int tile_end      = tile_beg + tiles_per_sp;

    uint8_t * const warp_s  = smem + warp * WARP_TILE_B;
    const uint64_t  pol     = l2_evict_first();
    const int       row0    = slab * 16;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int tile = tile_beg + warp; tile < tile_end; tile += WARPS) {
        const int64_t byte_off = (int64_t) tile * TILE_ROW_BYTES;
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int idx = it * 32 + lane;
            if (idx < 272) {
                const int r   = idx / 17;
                const int c16 = idx - r * 17;
                const int k   = row0 + r;
                uint8_t * dst_p = warp_s + r * TILE_ROW_BYTES + c16 * 16;
                if (k < n_rows) {
                    const char * row_p = (k < R) ? (wd + (int64_t) k * sd) : (wi + (int64_t) (k - R) * si);
                    cp_async16_ef(dst_p, row_p + byte_off + c16 * 16, pol);
                } else {
                    *reinterpret_cast<uint4 *>(dst_p) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();

        eval_tile8_tf32<false>(warp_s, xn_tf32, hc_dim, tile * 256, T, g, t, acc);
        __syncwarp();
    }

    __syncthreads();
    float * const red = reinterpret_cast<float *>(smem);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[k] += red[(w * 4 + k) * 32 + lane];
            }
        }
        const int r0 = row0 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        if (c0 < T) {
            if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c0] = acc[0];
            if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c0] = acc[2];
        }
        if (c1 < T) {
            if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c1] = acc[1];
            if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c1] = acc[3];
        }
    }

    if (cnt_off < 0) {
        return;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_down_arrive[cnt_off + slab], 1u);
        const bool is_last = (prev == (unsigned int) (split_k - 1));
        last_s = is_last ? 1 : 0;
        if (is_last) {
            g_down_arrive[cnt_off + slab] = 0u;
        }
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    for (int o = tid; o < 16 * 8; o += WARPS * 32) {
        const int k  = row0 + (o >> 3);
        const int tk = o & 7;
        if (k < n_rows && tk < T) {
            float v = 0.0f;
            for (int s_idx = 0; s_idx < split_k; ++s_idx) {
                v += __ldcg(part + ((int64_t) s_idx * n_rows + k) * T + tk);
            }
            if (k < R) {
                const float a = lo_scale * v;
                dst[tk * R + k] = a / (1.0f + expf(-a));
            } else {
                dst[R * T + tk * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
            }
        }
    }
#else
    GGML_UNUSED_VARS(wd, sd, wi, si, xn_tf32, part, R, n_rows, hc_dim, T, split_k, cnt_off, lo_scale, inj_scale, dst);
#endif
}

// =================================================================================================
// HC_DOWN Stage 2: Deterministic Split-K Reduction + SiLU / 2*Sigmoid Epilogue
// =================================================================================================
static __global__ void __launch_bounds__(256)
k_hc_down_tf32_s2(
        const float * __restrict__ part,
        const int T, const int R, const int n_rows, const int split_k,
        const float lo_scale, const float inj_scale,
        float * __restrict__ dst) {
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (idx >= n_rows * T) {
        return;
    }
    const int k = idx / T;
    const int t = idx - k * T;
    float v = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        v += part[((int64_t) sp * n_rows + k) * T + t];
    }
    if (k < R) {
        const float a = lo_scale * v;
        dst[t * R + k] = a / (1.0f + expf(-a));
    } else {
        dst[R * T + t * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
    }
}

// =================================================================================================
// HC_UP: TF32 Tensor Core Q8_0 Up-Gate + Exact FP32 Residual Mix + Optional Q8_1 / AI4 Epilogue
//   Grid: (n_embd / 16), Block: 128 (4 warps = 1 warp per stream s = 0..3, 16 cols/CTA).
// =================================================================================================
template <int Q>
static __global__ void __launch_bounds__(UP_WARPS * 32, 3)
k_hc_up_tf32(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ act, const float * __restrict__ r,
        const char  * __restrict__ wu, const int64_t su,
        const int n_embd, const int R, const int T, const float out_scale,
        float * __restrict__ dst, void * __restrict__ q_out,
        float * __restrict__ ai_s, const int cnt_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float r_s[8 * 4];

    const int tid  = (int) threadIdx.x;
    const int s    = tid >> 5; // warp 0..3 == stream 0..3!
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int i0   = (int) blockIdx.x * 16;

    if (tid < T * 4) {
        r_s[tid] = r[tid];
    }

    uint8_t * const warp_s  = smem + s * WARP_TILE_B;
    const uint64_t  pol     = l2_evict_first();
    const int       n_tiles = R >> 8; // R / 256 (1 for R=256!)
    const int       j_base  = s * n_embd + i0;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int64_t byte_off = (int64_t) tile * TILE_ROW_BYTES;
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int idx = it * 32 + lane;
            if (idx < 272) {
                const int row = idx / 17;
                const int c16 = idx - row * 17;
                const char * row_p = wu + (int64_t) (j_base + row) * su + byte_off;
                cp_async16_ef(warp_s + row * TILE_ROW_BYTES + c16 * 16, row_p + c16 * 16, pol);
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();

        eval_tile8_tf32<true>(warp_s, act, R, tile * 256, T, g, t, acc);
        __syncwarp();
    }

    // Exact FP32 residual gating: xnv * sigmoid(gt), then reduce across 4 streams in smem.
    __syncthreads();
    float * const s_out = reinterpret_cast<float *>(smem); // [4][8][16] = 2,048 B << 17,408 B
    const int hc_dim = 4 * n_embd;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    const float wn0 = __ldg(wn + j_base + g);
    const float wn1 = __ldg(wn + j_base + g + 8);

    if (c0 < T) {
        const float rc0 = r_s[c0 * 4 + s];
        const float x0  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g)     * rc0) * wn0;
        const float x2  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g + 8) * rc0) * wn1;
        s_out[(s * 8 + c0) * 16 + g]     = x0 * (1.0f / (1.0f + expf(-acc[0])));
        s_out[(s * 8 + c0) * 16 + g + 8] = x2 * (1.0f / (1.0f + expf(-acc[2])));
    }
    if (c1 < T) {
        const float rc1 = r_s[c1 * 4 + s];
        const float x1  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g)     * rc1) * wn0;
        const float x3  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g + 8) * rc1) * wn1;
        s_out[(s * 8 + c1) * 16 + g]     = x1 * (1.0f / (1.0f + expf(-acc[1])));
        s_out[(s * 8 + c1) * 16 + g + 8] = x3 * (1.0f / (1.0f + expf(-acc[3])));
    }
    __syncthreads();

    // 128 threads = 8 tokens x 16 cols -> 100% coalesced write!
    const int tok = tid >> 4;
    const int col = tid & 15;
    if (tok < T) {
        const float sum = s_out[(0 * 8 + tok) * 16 + col]
                        + s_out[(1 * 8 + tok) * 16 + col]
                        + s_out[(2 * 8 + tok) * 16 + col]
                        + s_out[(3 * 8 + tok) * 16 + col];
        dst[(int64_t) tok * n_embd + i0 + col] = out_scale * sum;
    }

    if constexpr (Q == 1 || Q == 2) {
        constexpr unsigned int n_cta = 32 / 16; // 2 CTAs per 32-col block
        __shared__ unsigned int last_s;
        const int blk = i0 / 32;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) {
                cnt[blk] = 0u;
            }
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            block_q8_1 * q8 = reinterpret_cast<block_q8_1 *>(q_out);
            for (int tk = s; tk < T; tk += UP_WARPS) {
                const float xi = __ldcg(dst + (int64_t) tk * n_embd + blk * 32 + lane);
                up_q8_block<Q == 2>(xi, q8 + (int64_t) tk * (n_embd / QK8_1) + blk, lane);
            }
        }
    } else if constexpr (Q == 3 || Q == 4) {
        constexpr unsigned int n_cta = RQ4_HB / 16; // 16 CTAs per H256 block
        __shared__ unsigned int last_s;
        const int hb = i0 / RQ4_HB;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[hb], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) {
                cnt[hb] = 0u;
            }
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            int8_t * ai_q = reinterpret_cast<int8_t *>(q_out);
            for (int tk = s; tk < T; tk += UP_WARPS) {
                const float * row = dst + (int64_t) tk * n_embd + hb * RQ4_HB;
                const float4 a0 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 0));
                const float4 a1 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 4));
                float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                rq4::quantize_act_regs<false, false, Q == 4>(v, hb, ai_q, ai_s, n_embd, tk);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, act, r, wu, su, n_embd, R, T, out_scale, dst, q_out, ai_s, cnt_off);
#endif
}

// =================================================================================================
// IMMA2 Stage 0: 128-bit float4 loads + 8-lane-parallel 15-bit quant (ZERO packing shuffles!)
// =================================================================================================
// [P35-HCDPF] PF = true (GGML_CUDA_P35_HCD_PF=<min T>, used at T >= that, default off): before its own work every thread issues prefetch.global.L2 for
// a grid-strided share of the next stage-1 weight bytes (pf_w0[0, pf_n0) and pf_w1[0, pf_n1), 128-byte lines), so the
// ~2.3 MB of hc down weights are on their way into L2 while stage 0 runs (stage 1 cannot start its cp.async loads until
// stage 0 ends). Hint only: no value or order changes, same bits. PF = false compiles the base kernel unchanged.
template <bool FOLD, bool PF = false>
static __global__ void __launch_bounds__(256)
k_hc_down_stage_imma2(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const int                  n_embd,
        const int                  n_rows,
        const int                  T,
        const float                eps,
        uint2       * __restrict__ Xq,
        float       * __restrict__ Xs,
        float       * __restrict__ dst,
        const PostFold             pf,
        const char  *              pf_w0 = nullptr,
        const int64_t              pf_n0 = 0,
        const char  *              pf_w1 = nullptr,
        const int64_t              pf_n1 = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (PF) {
        const int64_t nthr = (int64_t) gridDim.x * gridDim.y * blockDim.x;
        const int64_t i0   = ((int64_t) blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        for (int64_t off = i0 * 128; off < pf_n0; off += nthr * 128) {
            ggml_cuda_prefetch_l2(pf_w0 + off);
        }
        for (int64_t off = i0 * 128; off < pf_n1; off += nthr * 128) {
            ggml_cuda_prefetch_l2(pf_w1 + off);
        }
    }
    const int s        = (int) blockIdx.x;
    const int t        = (int) blockIdx.y;
    const int tid      = (int) threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int l8       = lane & 7;
    const int hc_dim   = 4 * n_embd;
    const int j_base   = s * n_embd;
    const int blk_base = s * (n_embd >> 5);

    __shared__ float s_wsum[8];

    float sq = 0.0f;
    if (n_embd == 2048) {
        float4 v0[2];
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 256 + tid) * 4;
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            v0[it] = xv;
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / 2048.0f + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 256 + tid) * 4;
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const float4 xv = v0[it];
            const float4 nv = make_float4(
                (xv.x * rv) * gv.x, (xv.y * rv) * gv.y, (xv.z * rv) * gv.z, (xv.w * rv) * gv.w);
            const int b_glob = blk_base + (col >> 5);
            quant32_imma2_f4(nv, l8, Xq + (int64_t) (b_glob * 8 + t) * 8, Xs + (int64_t) b_glob * 8 + t);
        }
    } else {
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / n_embd + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];
        const float * const xsrc = FOLD ? pf.h : x;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            const float4 xv = *reinterpret_cast<const float4 *>(xsrc + (int64_t) t * hc_dim + j_base + col);
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const float4 nv = make_float4(
                (xv.x * rv) * gv.x, (xv.y * rv) * gv.y, (xv.z * rv) * gv.z, (xv.w * rv) * gv.w);
            const int b_glob = blk_base + (col >> 5);
            quant32_imma2_f4(nv, l8, Xq + (int64_t) (b_glob * 8 + t) * 8, Xs + (int64_t) b_glob * 8 + t);
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, n_embd, n_rows, T, eps, Xq, Xs, dst, pf, pf_w0, pf_n0, pf_w1, pf_n1);
#endif
}

// =================================================================================================
// IMMA2 Down Stage 1: Coop 2-warp/tile, split_k=8, 8 warps/CTA (256 thr, 17.4 KB SMEM, REG:53)
//   + Fused 32-row pair epilogue writing BOTH `act` (dst) AND pre-quantized `(g_act_xq, g_act_xs)`!
// =================================================================================================
static __global__ void __launch_bounds__(256, 3)
k_hc_down_imma2_s1(
        const char  * __restrict__ wd, const int64_t sd,
        const char  * __restrict__ wi, const int64_t si,
        const uint2 * __restrict__ Xq,
        const float * __restrict__ Xs,
        float       * __restrict__ part,
        const int R, const int n_rows, const int hc_dim,
        const int T, const int split_k,
        const int cnt_off, const int act_slot,
        const float lo_scale, const float inj_scale,
        float       * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last_s;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int pair  = warp >> 1;
    const int half  = warp & 1;
    const int p_tid = (half << 5) | lane;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int slab  = (int) blockIdx.x;
    const int sp    = (int) blockIdx.y;

    const int n_tiles_tot  = hc_dim >> 8;
    const int tiles_per_sp = n_tiles_tot / split_k;
    const int tile_beg     = sp * tiles_per_sp;
    const int tile_end     = tile_beg + tiles_per_sp;

    uint8_t * const pair_s = smem + pair * WARP_TILE_B;
    const uint64_t  pol    = l2_evict_first();
    const int       row0   = slab * 16;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int tile_base = tile_beg; tile_base < tile_end; tile_base += 4) {
        const int tile = tile_base + pair;
        if (tile < tile_end) {
            const int64_t byte_off = (int64_t) tile * TILE_ROW_BYTES;
#pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int idx = it * 64 + p_tid;
                if (idx < 272) {
                    const int r   = idx / 17;
                    const int c16 = idx - r * 17;
                    const int k   = row0 + r;
                    uint8_t * dst_p = pair_s + r * TILE_ROW_BYTES + c16 * 16;
                    if (k < n_rows) {
                        const char * row_p = (k < R) ? (wd + (int64_t) k * sd) : (wi + (int64_t) (k - R) * si);
                        cp_async16_ef(dst_p, row_p + byte_off + c16 * 16, pol);
                    } else {
                        *reinterpret_cast<uint4 *>(dst_p) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (tile < tile_end) {
            eval_half4_imma2(pair_s, Xq, Xs, tile * 8 + half * 4, half * 2, T, g, t, acc);
        }
        __syncthreads();
    }

    float * const red = reinterpret_cast<float *>(smem);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 7; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[k] += red[(w * 4 + k) * 32 + lane];
            }
        }
        const int r0 = row0 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        if (c0 < T) {
            if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c0] = acc[0];
            if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c0] = acc[2];
        }
        if (c1 < T) {
            if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c1] = acc[1];
            if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c1] = acc[3];
        }
    }

    if (cnt_off < 0) {
        return;
    }

    __threadfence();
    __syncthreads();
    const bool fuse_act = (act_slot >= 0 && R == 256 && slab < 16);
    if (tid == 0) {
        const int slot_idx = fuse_act ? (slab >> 1) : (act_slot >= 0 && R == 256 ? (8 + (slab - 16)) : slab);
        const unsigned int target = fuse_act ? (unsigned int) (2 * split_k - 1) : (unsigned int) (split_k - 1);
        const unsigned int prev = atomicAdd(&g_down_arrive[cnt_off + slot_idx], 1u);
        const bool is_last = (prev == target);
        last_s = is_last ? 1 : 0;
        if (is_last) {
            g_down_arrive[cnt_off + slot_idx] = 0u;
        }
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    if (fuse_act) {
        const int p32 = slab >> 1;
        const int k   = p32 * 32 + lane;
        uint2 * const axq = g_act_xq + (int64_t) act_slot * (8 * 8 * 8);
        float * const axs = g_act_xs + (int64_t) act_slot * (8 * 8);
        if (warp < T) {
            const int tk = warp;
            float v = 0.0f;
            for (int s_idx = 0; s_idx < split_k; ++s_idx) {
                v += __ldcg(part + ((int64_t) s_idx * n_rows + k) * T + tk);
            }
            const float a    = lo_scale * v;
            const float silu = a / (1.0f + expf(-a));
            dst[tk * R + k]  = silu;
            quant32_imma2_warp(silu, lane, axq + (p32 * 8 + tk) * 8, axs + p32 * 8 + tk);
        }
    } else {
        if (tid < 16 * 8) {
            const int k  = row0 + (tid >> 3);
            const int tk = tid & 7;
            if (k < n_rows && tk < T) {
                float v = 0.0f;
                for (int s_idx = 0; s_idx < split_k; ++s_idx) {
                    v += __ldcg(part + ((int64_t) s_idx * n_rows + k) * T + tk);
                }
                if (k < R) {
                    const float a = lo_scale * v;
                    dst[tk * R + k] = a / (1.0f + expf(-a));
                } else {
                    dst[R * T + tk * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wd, sd, wi, si, Xq, Xs, part, R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, dst);
#endif
}

// =================================================================================================
// IMMA2 Up: Coop 2-warp/stream (8 warps = 256 threads/CTA, 17.4 KB SMEM, REG:48-50) reading
//   pre-quantized L2-resident `(g_act_xq, g_act_xs)` with zero redundant quantization!
// =================================================================================================
template <int Q>
static __global__ void __launch_bounds__(256, 3)
k_hc_up_imma2(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ r,
        const char  * __restrict__ wu, const int64_t su,
        const int n_embd, const int T, const float out_scale,
        const int act_slot,
        float * __restrict__ dst, void * __restrict__ q_out,
        float * __restrict__ ai_s, const int cnt_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float r_s[8 * 4];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s     = warp >> 1;
    const int half  = warp & 1;
    const int p_tid = (half << 5) | lane;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int i0    = (int) blockIdx.x * 16;

    if (tid < T * 4) {
        r_s[tid] = r[tid];
    }

    uint8_t * const stream_s = smem + s * WARP_TILE_B;
    const uint2 * const axq  = g_act_xq + (int64_t) act_slot * (8 * 8 * 8);
    const float * const axs  = g_act_xs + (int64_t) act_slot * (8 * 8);
    const uint64_t pol       = l2_evict_first();
    const int j_base         = s * n_embd + i0;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int idx = it * 64 + p_tid;
        if (idx < 272) {
            const int row = idx / 17;
            const int c16 = idx - row * 17;
            const char * row_p = wu + (int64_t) (j_base + row) * su;
            cp_async16_ef(stream_s + row * TILE_ROW_BYTES + c16 * 16, row_p + c16 * 16, pol);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    eval_half4_imma2(stream_s, axq, axs, half * 4, half * 2, T, g, t, acc);
    __syncthreads();

    float * const s_half = reinterpret_cast<float *>(smem);
    float * const s_out  = reinterpret_cast<float *>(smem) + 512;
    if (half == 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s_half[(s * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    if (half == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[k] += s_half[(s * 4 + k) * 32 + lane];
        }
        const int hc_dim = 4 * n_embd;
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        const float wn0 = __ldg(wn + j_base + g);
        const float wn1 = __ldg(wn + j_base + g + 8);
        if (c0 < T) {
            const float rc0 = r_s[c0 * 4 + s];
            const float x0  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g)     * rc0) * wn0;
            const float x2  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g + 8) * rc0) * wn1;
            s_out[(s * 8 + c0) * 16 + g]     = x0 * (1.0f / (1.0f + expf(-acc[0])));
            s_out[(s * 8 + c0) * 16 + g + 8] = x2 * (1.0f / (1.0f + expf(-acc[2])));
        }
        if (c1 < T) {
            const float rc1 = r_s[c1 * 4 + s];
            const float x1  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g)     * rc1) * wn0;
            const float x3  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g + 8) * rc1) * wn1;
            s_out[(s * 8 + c1) * 16 + g]     = x1 * (1.0f / (1.0f + expf(-acc[1])));
            s_out[(s * 8 + c1) * 16 + g + 8] = x3 * (1.0f / (1.0f + expf(-acc[3])));
        }
    }
    __syncthreads();

    const int tok = tid >> 4;
    const int col = tid & 15;
    if (tok < T) {
        const float sum = s_out[(0 * 8 + tok) * 16 + col]
                        + s_out[(1 * 8 + tok) * 16 + col]
                        + s_out[(2 * 8 + tok) * 16 + col]
                        + s_out[(3 * 8 + tok) * 16 + col];
        dst[(int64_t) tok * n_embd + i0 + col] = out_scale * sum;
    }

    if constexpr (Q == 1 || Q == 2) {
        constexpr unsigned int n_cta = 32 / 16;
        __shared__ unsigned int last_s;
        const int blk = i0 / 32;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) cnt[blk] = 0u;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            block_q8_1 * q8 = reinterpret_cast<block_q8_1 *>(q_out);
            for (int tk = warp; tk < T; tk += 8) {
                const float xi = __ldcg(dst + (int64_t) tk * n_embd + blk * 32 + lane);
                up_q8_block<Q == 2>(xi, q8 + (int64_t) tk * (n_embd / QK8_1) + blk, lane);
            }
        }
    } else if constexpr (Q == 3 || Q == 4) {
        constexpr unsigned int n_cta = RQ4_HB / 16;
        __shared__ unsigned int last_s;
        const int hb = i0 / RQ4_HB;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[hb], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) cnt[hb] = 0u;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            int8_t * ai_q = reinterpret_cast<int8_t *>(q_out);
            for (int tk = warp; tk < T; tk += 8) {
                const float * row = dst + (int64_t) tk * n_embd + hb * RQ4_HB;
                const float4 a0 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 0));
                const float4 a1 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 4));
                float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                rq4::quantize_act_regs<false, false, Q == 4>(v, hb, ai_q, ai_s, n_embd, tk);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, r, wu, su, n_embd, T, out_scale, act_slot, dst, q_out, ai_s, cnt_off);
#endif
}

// =================================================================================================
// Wide IMMA2 kernels (T = 9..32, NT = ceil(T/8) in {2, 3, 4}): single-launch weight read ONCE!
// =================================================================================================
template <bool FOLD>
static __global__ void __launch_bounds__(256)
k_hc_down_stage_imma2_wide(
        const float * __restrict__ x,
        const float * __restrict__ wn,
        const int                  n_embd,
        const int                  n_rows,
        const int                  T,
        const int                  t_stride,
        const float                eps,
        uint2       * __restrict__ Xq,
        float       * __restrict__ Xs,
        float       * __restrict__ dst,
        const PostFold             pf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int s        = (int) blockIdx.x;
    const int t        = (int) blockIdx.y;
    const int tid      = (int) threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int l8       = lane & 7;
    const int hc_dim   = 4 * n_embd;
    const int j_base   = s * n_embd;
    const int blk_base = s * (n_embd >> 5);

    __shared__ float s_wsum[8];

    float sq = 0.0f;
    if (n_embd == 2048) {
        float4 v0[2];
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 256 + tid) * 4;
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            v0[it] = xv;
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / 2048.0f + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int col = (it * 256 + tid) * 4;
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const float4 xv = v0[it];
            const float4 nv = make_float4(
                (xv.x * rv) * gv.x, (xv.y * rv) * gv.y, (xv.z * rv) * gv.z, (xv.w * rv) * gv.w);
            const int b_glob = blk_base + (col >> 5);
            quant32_imma2_f4(nv, l8, Xq + (int64_t) (b_glob * t_stride + t) * 8, Xs + (int64_t) b_glob * t_stride + t);
        }
    } else {
        const float pv = FOLD ? pf.post[s * pf.sp0 + t * pf.sp1] : 0.0f;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            float4 xv;
            if constexpr (FOLD) {
                const float4 bv = *reinterpret_cast<const float4 *>(pf.blk + (int64_t) t * pf.sb1 + col);
                const float4 rv = *reinterpret_cast<const float4 *>(pf.res + (int64_t) t * hc_dim + j_base + col);
                xv = make_float4(
                    __fmaf_rn(bv.x, pv, rv.x),
                    __fmaf_rn(bv.y, pv, rv.y),
                    __fmaf_rn(bv.z, pv, rv.z),
                    __fmaf_rn(bv.w, pv, rv.w));
                *reinterpret_cast<float4 *>(pf.h + (int64_t) t * hc_dim + j_base + col) = xv;
            } else {
                xv = *reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + j_base + col);
            }
            sq = __fmaf_rn(xv.x, xv.x, sq);
            sq = __fmaf_rn(xv.y, xv.y, sq);
            sq = __fmaf_rn(xv.z, xv.z, sq);
            sq = __fmaf_rn(xv.w, xv.w, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) {
                const float rv = rsqrtf(tot / n_embd + eps);
                s_wsum[0] = rv;
                dst[n_rows * T + t * 4 + s] = rv;
            }
        }
        __syncthreads();
        const float rv = s_wsum[0];
        const float * const xsrc = FOLD ? pf.h : x;
        for (int col = tid * 4; col < n_embd; col += 256 * 4) {
            const float4 xv = *reinterpret_cast<const float4 *>(xsrc + (int64_t) t * hc_dim + j_base + col);
            const float4 gv = *reinterpret_cast<const float4 *>(wn + j_base + col);
            const float4 nv = make_float4(
                (xv.x * rv) * gv.x, (xv.y * rv) * gv.y, (xv.z * rv) * gv.z, (xv.w * rv) * gv.w);
            const int b_glob = blk_base + (col >> 5);
            quant32_imma2_f4(nv, l8, Xq + (int64_t) (b_glob * t_stride + t) * 8, Xs + (int64_t) b_glob * t_stride + t);
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, n_embd, n_rows, T, t_stride, eps, Xq, Xs, dst, pf);
#endif
}

template <int NT>
static __global__ void __launch_bounds__(256, 2)
k_hc_down_imma2_s1_wide(
        const char  * __restrict__ wd, const int64_t sd,
        const char  * __restrict__ wi, const int64_t si,
        const uint2 * __restrict__ Xq,
        const float * __restrict__ Xs,
        float       * __restrict__ part,
        const int R, const int n_rows, const int hc_dim,
        const int T, const int split_k,
        const int cnt_off, const int act_slot,
        const float lo_scale, const float inj_scale,
        float       * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int T_STRIDE = 8 * NT;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last_s;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int pair  = warp >> 1;
    const int half  = warp & 1;
    const int p_tid = (half << 5) | lane;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int slab  = (int) blockIdx.x;
    const int sp    = (int) blockIdx.y;

    const int n_tiles_tot  = hc_dim >> 8;
    const int tiles_per_sp = n_tiles_tot / split_k;
    const int tile_beg     = sp * tiles_per_sp;
    const int tile_end     = tile_beg + tiles_per_sp;

    uint8_t * const pair_s = smem + pair * WARP_TILE_B;
    const uint64_t  pol    = l2_evict_first();
    const int       row0   = slab * 16;

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    }

    for (int tile_base = tile_beg; tile_base < tile_end; tile_base += 4) {
        const int tile = tile_base + pair;
        if (tile < tile_end) {
            const int64_t byte_off = (int64_t) tile * TILE_ROW_BYTES;
#pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int idx = it * 64 + p_tid;
                if (idx < 272) {
                    const int r   = idx / 17;
                    const int c16 = idx - r * 17;
                    const int k   = row0 + r;
                    uint8_t * dst_p = pair_s + r * TILE_ROW_BYTES + c16 * 16;
                    if (k < n_rows) {
                        const char * row_p = (k < R) ? (wd + (int64_t) k * sd) : (wi + (int64_t) (k - R) * si);
                        cp_async16_ef(dst_p, row_p + byte_off + c16 * 16, pol);
                    } else {
                        *reinterpret_cast<uint4 *>(dst_p) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (tile < tile_end) {
            eval_half4_imma2_wide<NT>(pair_s, Xq, Xs, tile * 8 + half * 4, half * 2, T, g, t, acc);
        }
        __syncthreads();
    }

    float * const red = reinterpret_cast<float *>(smem);
    if (warp > 0) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[(((warp - 1) * NT + tt) * 4 + k) * 32 + lane] = acc[tt][k];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 7; ++w) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[tt][k] += red[((w * NT + tt) * 4 + k) * 32 + lane];
                }
            }
        }
        const int r0 = row0 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
            const int c0 = tt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < T) {
                if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c0] = acc[tt][0];
                if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c0] = acc[tt][2];
            }
            if (c1 < T) {
                if (r0 < n_rows) part[((int64_t) sp * n_rows + r0) * T + c1] = acc[tt][1];
                if (r1 < n_rows) part[((int64_t) sp * n_rows + r1) * T + c1] = acc[tt][3];
            }
        }
    }

    if (cnt_off < 0) {
        return;
    }

    __threadfence();
    __syncthreads();
    const bool fuse_act = (act_slot >= 0 && R == 256 && slab < 16);
    if (tid == 0) {
        const int slot_idx = fuse_act ? (slab >> 1) : (act_slot >= 0 && R == 256 ? (8 + (slab - 16)) : slab);
        const unsigned int target = fuse_act ? (unsigned int) (2 * split_k - 1) : (unsigned int) (split_k - 1);
        const unsigned int prev = atomicAdd(&g_down_arrive[cnt_off + slot_idx], 1u);
        const bool is_last = (prev == target);
        last_s = is_last ? 1 : 0;
        if (is_last) {
            g_down_arrive[cnt_off + slot_idx] = 0u;
        }
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    if (fuse_act) {
        const int p32 = slab >> 1;
        const int k   = p32 * 32 + lane;
        uint2 * const axq = g_act_xq_w + (int64_t) act_slot * (8 * HCD_WIDE_MAX_T * 8);
        float * const axs = g_act_xs_w + (int64_t) act_slot * (8 * HCD_WIDE_MAX_T);
        for (int tk = warp; tk < T; tk += 8) {
            float v = 0.0f;
            for (int s_idx = 0; s_idx < split_k; ++s_idx) {
                v += __ldcg(part + ((int64_t) s_idx * n_rows + k) * T + tk);
            }
            const float a    = lo_scale * v;
            const float silu = a / (1.0f + expf(-a));
            dst[tk * R + k]  = silu;
            quant32_imma2_warp(silu, lane, axq + (p32 * T_STRIDE + tk) * 8, axs + p32 * T_STRIDE + tk);
        }
    } else {
        const int tot = 16 * T;
        for (int idx = tid; idx < tot; idx += 256) {
            const int dr = idx / T;
            const int tk = idx - dr * T;
            const int k  = row0 + dr;
            if (k < n_rows) {
                float v = 0.0f;
                for (int s_idx = 0; s_idx < split_k; ++s_idx) {
                    v += __ldcg(part + ((int64_t) s_idx * n_rows + k) * T + tk);
                }
                if (k < R) {
                    const float a = lo_scale * v;
                    dst[tk * R + k] = a / (1.0f + expf(-a));
                } else {
                    dst[R * T + tk * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wd, sd, wi, si, Xq, Xs, part, R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, dst);
#endif
}

// Fallback activation quantizer for wide hc_up when act_slot < 0 (e.g. non-stream-0 or uncached down).
static __global__ void __launch_bounds__(256)
k_hc_up_quant_act_wide(
        const float * __restrict__ act,
        const int R, const int T, const int t_stride,
        uint2 * __restrict__ axq,
        float * __restrict__ axs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int p32  = (int) blockIdx.x;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int k    = p32 * 32 + lane;
    if (k >= R) return;
    for (int tk = warp; tk < T; tk += 8) {
        quant32_imma2_warp(act[tk * R + k], lane, axq + (p32 * t_stride + tk) * 8, axs + p32 * t_stride + tk);
    }
#else
    GGML_UNUSED_VARS(act, R, T, t_stride, axq, axs);
#endif
}

template <int NT, int Q>
static __global__ void __launch_bounds__(256, 2)
k_hc_up_imma2_wide(
        const float * __restrict__ x, const float * __restrict__ wn,
        const float * __restrict__ r,
        const char  * __restrict__ wu, const int64_t su,
        const int n_embd, const int T, const float out_scale,
        const int act_slot,
        const uint2 * __restrict__ fb_axq,
        const float * __restrict__ fb_axs,
        float * __restrict__ dst, void * __restrict__ q_out,
        float * __restrict__ ai_s, const int cnt_off) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int T_STRIDE = 8 * NT;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float r_s[HCD_WIDE_MAX_T * 4];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s     = warp >> 1;
    const int half  = warp & 1;
    const int p_tid = (half << 5) | lane;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int i0    = (int) blockIdx.x * 16;

    if (tid < T * 4) {
        r_s[tid] = r[tid];
    }

    uint8_t * const stream_s = smem + s * WARP_TILE_B;
    const uint2 * const axq  = (act_slot >= 0) ? (g_act_xq_w + (int64_t) act_slot * (8 * HCD_WIDE_MAX_T * 8)) : fb_axq;
    const float * const axs  = (act_slot >= 0) ? (g_act_xs_w + (int64_t) act_slot * (8 * HCD_WIDE_MAX_T))     : fb_axs;
    const uint64_t pol       = l2_evict_first();
    const int j_base         = s * n_embd + i0;

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    }

#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int idx = it * 64 + p_tid;
        if (idx < 272) {
            const int row = idx / 17;
            const int c16 = idx - row * 17;
            const char * row_p = wu + (int64_t) (j_base + row) * su;
            cp_async16_ef(stream_s + row * TILE_ROW_BYTES + c16 * 16, row_p + c16 * 16, pol);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    eval_half4_imma2_wide<NT>(stream_s, axq, axs, half * 4, half * 2, T, g, t, acc);
    __syncthreads();

    // s_half: 4 streams * NT * 4 * 32 floats = 512 * NT floats (max 8192 B for NT=4)
    // s_out:  4 streams * T_STRIDE * 16 floats = 512 * NT floats (max 8192 B for NT=4)
    // Total <= 16384 B <= 17408 B (4 * WARP_TILE_B).
    float * const s_half = reinterpret_cast<float *>(smem);
    float * const s_out  = reinterpret_cast<float *>(smem) + 512 * NT;
    if (half == 1) {
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_half[((s * NT + tt) * 4 + k) * 32 + lane] = acc[tt][k];
            }
        }
    }
    __syncthreads();

    if (half == 0) {
        const int hc_dim = 4 * n_embd;
        const float wn0 = __ldg(wn + j_base + g);
        const float wn1 = __ldg(wn + j_base + g + 8);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[tt][k] += s_half[((s * NT + tt) * 4 + k) * 32 + lane];
            }
            const int c0 = tt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < T) {
                const float rc0 = r_s[c0 * 4 + s];
                const float x0  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g)     * rc0) * wn0;
                const float x2  = (__ldg(x + (int64_t) c0 * hc_dim + j_base + g + 8) * rc0) * wn1;
                s_out[(s * T_STRIDE + c0) * 16 + g]     = x0 * (1.0f / (1.0f + expf(-acc[tt][0])));
                s_out[(s * T_STRIDE + c0) * 16 + g + 8] = x2 * (1.0f / (1.0f + expf(-acc[tt][2])));
            }
            if (c1 < T) {
                const float rc1 = r_s[c1 * 4 + s];
                const float x1  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g)     * rc1) * wn0;
                const float x3  = (__ldg(x + (int64_t) c1 * hc_dim + j_base + g + 8) * rc1) * wn1;
                s_out[(s * T_STRIDE + c1) * 16 + g]     = x1 * (1.0f / (1.0f + expf(-acc[tt][1])));
                s_out[(s * T_STRIDE + c1) * 16 + g + 8] = x3 * (1.0f / (1.0f + expf(-acc[tt][3])));
            }
        }
    }
    __syncthreads();

    const int col = tid & 15;
    for (int tok = tid >> 4; tok < T; tok += 16) {
        const float sum = s_out[(0 * T_STRIDE + tok) * 16 + col]
                        + s_out[(1 * T_STRIDE + tok) * 16 + col]
                        + s_out[(2 * T_STRIDE + tok) * 16 + col]
                        + s_out[(3 * T_STRIDE + tok) * 16 + col];
        dst[(int64_t) tok * n_embd + i0 + col] = out_scale * sum;
    }

    if constexpr (Q == 1 || Q == 2) {
        constexpr unsigned int n_cta = 32 / 16;
        __shared__ unsigned int last_s;
        const int blk = i0 / 32;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[blk], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) cnt[blk] = 0u;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            block_q8_1 * q8 = reinterpret_cast<block_q8_1 *>(q_out);
            for (int tk = warp; tk < T; tk += 8) {
                const float xi = __ldcg(dst + (int64_t) tk * n_embd + blk * 32 + lane);
                up_q8_block<Q == 2>(xi, q8 + (int64_t) tk * (n_embd / QK8_1) + blk, lane);
            }
        }
    } else if constexpr (Q == 3 || Q == 4) {
        constexpr unsigned int n_cta = RQ4_HB / 16;
        __shared__ unsigned int last_s;
        const int hb = i0 / RQ4_HB;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned int * cnt = g_up_arrive + cnt_off;
            const unsigned int old = atomicAdd(&cnt[hb], 1u);
            last_s = (old == n_cta - 1);
            if (old == n_cta - 1) cnt[hb] = 0u;
        }
        __syncthreads();
        if (last_s) {
            __threadfence();
            int8_t * ai_q = reinterpret_cast<int8_t *>(q_out);
            for (int tk = warp; tk < T; tk += 8) {
                const float * row = dst + (int64_t) tk * n_embd + hb * RQ4_HB;
                const float4 a0 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 0));
                const float4 a1 = __ldcg(reinterpret_cast<const float4 *>(row + lane * 8 + 4));
                float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                rq4::quantize_act_regs<false, false, Q == 4>(v, hb, ai_q, ai_s, n_embd, tk);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, wn, r, wu, su, n_embd, T, out_scale, act_slot, fb_axq, fb_axs, dst, q_out, ai_s, cnt_off);
#endif
}

} // namespace hctc

#include "hcd-v1.cuh"
#include "hcd-f1.cuh"

bool ggml_cuda_q4_hc_q8_dp4a_down_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int mode = hc_tc_mode();
    if ((mode != 1 && mode != 2 && mode != 3) || !hc_tc_device_ok(ctx) || dst == nullptr) {
        return false;
    }
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wi = dst->src[3];
    if (!x || !wn || !wd || wd->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (wi != nullptr && wi->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(wn) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(wd) || (wi != nullptr && ggml_cuda_q8p_touches(wi))) {
        return false;
    }
    const int32_t hc_inj = ggml_get_op_params_i32(dst, 1);
    if (hc_inj < 0 || (hc_inj > 0 && wi == nullptr)) {
        return false;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t max_t  = (ggml_cuda_q4_hc_q8_wide_enabled() && ((n_embd * 4) >> 8) >= 8 && (((n_embd * 4) >> 8) % 8) == 0) ? hctc::HCD_WIDE_MAX_T : 8;
    if (hc != 4 || T < 2 || T > max_t || x->ne[3] != 1 || n_embd < 512 || (n_embd % 512) != 0) {
        return false;
    }
    // Require 16-byte aligned Q8_0 rows for cp.async.cg (always true for hc_dim % 256 == 0 GGUF tensors).
    if (wd->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wd->data | (uintptr_t) wd->nb[1]) & 15u) != 0u) {
        return false;
    }
    if (wi != nullptr && (wi->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wi->data | (uintptr_t) wi->nb[1]) & 15u) != 0u)) {
        return false;
    }
    if ((((uintptr_t) x->data | (uintptr_t) wn->data) & 15u) != 0u) {
        return false;
    }
    return true;
}

void ggml_cuda_q4_hc_q8_dp4a_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * hpost) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * wn = dst->src[1];
    const ggml_tensor * wd = dst->src[2];
    const ggml_tensor * wi = dst->src[3];

    const float   eps       = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);
    const float   lo_scale  = ggml_get_op_params_f32(dst, 2);
    const float   inj_scale = ggml_get_op_params_f32(dst, 3);

    const int n_embd = (int) x->ne[0];
    const int hc_dim = 4 * n_embd;
    const int T      = (int) x->ne[2];
    const int R      = (int) wd->ne[1];
    const int n_rows = R + hc_inj;

    hctc::PostFold pf = {};
    if (hpost != nullptr) {
        pf.blk  = (const float *) hpost->src[0]->data;
        pf.res  = (const float *) hpost->src[1]->data;
        pf.post = (const float *) hpost->src[2]->data;
        pf.h    = (float *) hpost->data;
        pf.sb1  = hpost->src[0]->nb[1] / sizeof(float);
        pf.sp0  = hpost->src[2]->nb[0] / sizeof(float);
        pf.sp1  = hpost->src[2]->nb[1] / sizeof(float);
        GGML_ASSERT(pf.h == x->data);
    }

    const int n_tiles_tot = hc_dim >> 8; // hc_dim / 256 (32 for 8192)
    int split_k = 1;
    bool use_2w = false;
    if (n_tiles_tot >= 32 && (n_tiles_tot % 8) == 0) {
        split_k = 8; // 4 tiles/CTA -> 4 warps (17 KB SMEM, 136 CTAs, lowest atomic finish overhead)
    } else if (n_tiles_tot >= 16 && (n_tiles_tot % 4) == 0) {
        split_k = 4;
    } else if (n_tiles_tot >= 8 && (n_tiles_tot % 2) == 0) {
        split_k = 2;
    } else if (n_tiles_tot == 4) {
        split_k = 2;
        use_2w  = true;
    }

    const int mode = hc_tc_mode();
    const bool use_imma2 = (mode == 1) && (n_tiles_tot >= 8) && ((n_tiles_tot % 8) == 0);
    if (use_imma2) {
        split_k = (n_tiles_tot >= 32) ? 8 : (n_tiles_tot >= 16 ? 4 : 2);
        use_2w  = false;
        // [P35-HCDSK] GGML_CUDA_P35_HCD_SPLITK=16|32 (default unset = 8, the base split): more K splits for the verify-width
        // IMMA2 hc down stage 1 (grid n_slabs x split_k), so 272 / 544 CTAs instead of 136 on 82 SMs at 3 CTAs/SM. Each CTA
        // then holds 2 / 1 tiles (pairs 2..3 / 1..3 idle). Only the order the finisher adds the partials changes (rounding).
        static const int p35_hcd_sk = [] {
            const char * e = getenv("GGML_CUDA_P35_HCD_SPLITK");
            const int v = e ? atoi(e) : 0;
            return (v == 16 || v == 32) ? v : 0;
        }();
        if (p35_hcd_sk > split_k && n_tiles_tot % p35_hcd_sk == 0) {
            split_k = p35_hcd_sk;
        }
    }

    // [P35-HCDV1] GGML_CUDA_P35_HCD_V1=1 (default off): stage 1 as 4-warp CTAs (hcd-v1.cuh), same bits as the base
    static const bool p35_hcd_v1 = [] {
        const char * e = getenv("GGML_CUDA_P35_HCD_V1");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool use_v1 = use_imma2 && T <= 8 && p35_hcd_v1;
    // [P35-HCDF1] GGML_CUDA_P35_HCD_F1=1 (default off): base geometry, acq_rel finish handshake, same bits; =2: 4-warp CTAs +
    // 2-plane finish, rounding-only (hcd-f1.cuh). Takes precedence over P35-HCDV1.
    static const int p35_hcd_f1 = [] {
        const char * e = getenv("GGML_CUDA_P35_HCD_F1");
        const int v = e ? atoi(e) : 0;
        return (v == 1 || v == 2) ? v : 0;
    }();
    const int use_f1 = (use_imma2 && T <= 8) ? p35_hcd_f1 : 0;

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) (use_f1 == 2 ? 2 : (use_f1 == 0 && use_v1 ? hctc::HCDV1_PARTS : 1)) * (size_t) split_k * (size_t) n_rows * (size_t) T);
    const dim3 grid0(4u, (unsigned) T);
    const int n_slabs = (n_rows + 15) >> 4;
    const int d_slot  = (n_slabs <= hctc::HCD_CNT_SLABS) ? hctc::down_cnt_slot(ctx) : -1;
    const int cnt_off = (d_slot >= 0) ? (d_slot * hctc::HCD_CNT_SLABS) : -1;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_down %s (T=%d, n_embd=%d, R=%d, inj=%d, fold=%d, split_k=%d)\n",
                (use_f1 && cnt_off >= 0) ? (use_f1 == 1 ? "IMMA2-15b acq_rel finish (P35-HCDF1=1)" : "IMMA2-15b 4-warp 2-plane finish (P35-HCDF1=2)") : ((use_v1 && cnt_off >= 0) ? "IMMA2-15b 4-warp (P35-HCDV1)" : (use_imma2 ? "IMMA2-15b" : "TF32 TC")), T, n_embd, R, hc_inj, hpost != nullptr ? 1 : 0, split_k);
    }
    const dim3 grid1((unsigned) n_slabs, (unsigned) split_k);

    if (use_imma2 && T > 8) {
        const int NT = (T + 7) / 8;
        const int t_stride = 8 * NT;
        const int n_blks_tot = hc_dim >> 5;
        ggml_cuda_pool_alloc<uint2> Xq(ctx.pool(), (size_t) n_blks_tot * (size_t) t_stride * 8u);
        ggml_cuda_pool_alloc<float> Xs(ctx.pool(), (size_t) n_blks_tot * (size_t) t_stride);
        const int act_slot = (cnt_off >= 0 && R == 256 && hc_inj <= 16)
            ? hctc::act_slot_alloc(ctx, d_slot, dst, T) : -1;
        if (act_slot < 0) {
            hctc::act_slot_invalidate(ctx, d_slot, dst);
        }
        if (hpost != nullptr) {
            hctc::k_hc_down_stage_imma2_wide<true><<<grid0, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, t_stride, eps, Xq.get(), Xs.get(), (float *) dst->data, pf);
        } else {
            hctc::k_hc_down_stage_imma2_wide<false><<<grid0, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, t_stride, eps, Xq.get(), Xs.get(), (float *) dst->data, pf);
        }
        constexpr int smem_i = 4 * hctc::WARP_TILE_B;
        auto launch_s1w = [&](auto nt_tag) {
            constexpr int NTV = decltype(nt_tag)::value;
            static std::atomic<uint32_t> co_w{0};
            hctc::set_carveout_once(co_w, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_imma2_s1_wide<NTV>), (int) cudaSharedmemCarveoutMaxShared);
            hctc::k_hc_down_imma2_s1_wide<NTV><<<grid1, 256, smem_i, stream>>>(
                (const char *) wd->data, wd->nb[1],
                wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                Xq.get(), Xs.get(), part.get(), R, n_rows, hc_dim, T, split_k,
                cnt_off, act_slot, lo_scale, inj_scale, (float *) dst->data);
        };
        switch (NT) {
            case 2: launch_s1w(std::integral_constant<int, 2>{}); break;
            case 3: launch_s1w(std::integral_constant<int, 3>{}); break;
            case 4: launch_s1w(std::integral_constant<int, 4>{}); break;
            default: GGML_ABORT("hc_down wide: unexpected NT=%d", NT);
        }
        if (cnt_off < 0) {
            const int n_out = n_rows * T;
            hctc::k_hc_down_tf32_s2<<<(unsigned) ((n_out + 255) / 256), 256, 0, stream>>>(
                part.get(), T, R, n_rows, split_k, lo_scale, inj_scale, (float *) dst->data);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (use_imma2) {
        const int n_blks_tot = hc_dim >> 5;
        ggml_cuda_pool_alloc<uint2> Xq(ctx.pool(), (size_t) n_blks_tot * 8u * 8u);
        ggml_cuda_pool_alloc<float> Xs(ctx.pool(), (size_t) n_blks_tot * 8u);
        const int act_slot = (cnt_off >= 0 && R == 256 && hc_inj <= 16)
            ? hctc::act_slot_alloc(ctx, d_slot, dst, T) : -1;
        if (act_slot < 0) {
            hctc::act_slot_invalidate(ctx, d_slot, dst);
        }
        // [P35-HCDPF] GGML_CUDA_P35_HCD_PF=<min T> (default unset/0 = off): stage 0 prefetches the stage-1 weights into L2 when
        // T >= min T (same bits). B14 (RTX 3090 bench): -0.31/-0.51/-0.64 us per call at T=3/4/5..8, but +0.05 at T=2 and +1.03 at
        // T=1 (only 4*T stage-0 CTAs issue all ~18K line prefetches; this op path itself only runs at T >= 2), so 3 is the useful setting.
        static const int p35_hcd_pf_min_t = [] {
            const char * e = getenv("GGML_CUDA_P35_HCD_PF");
            const int v = e ? atoi(e) : 0;
            return (v >= 1 && v <= 8) ? v : 0;
        }();
        const bool p35_hcd_pf = p35_hcd_pf_min_t > 0 && T >= p35_hcd_pf_min_t;
        static std::atomic<bool> logged_pf{false};
        if (p35_hcd_pf && !logged_pf.exchange(true)) {
            GGML_LOG_INFO("[Q4-HC-Q8-TC] P35-HCDPF=%d hc down stage 0 prefetches stage-1 weights into L2 for T >= %d (first T=%d)\n",
                    p35_hcd_pf_min_t, p35_hcd_pf_min_t, T);
        }
        const char *  pf_w0 = (const char *) wd->data;
        const int64_t pf_n0 = (int64_t) R * wd->nb[1];
        const char *  pf_w1 = wi ? (const char *) wi->data : nullptr;
        const int64_t pf_n1 = wi ? (int64_t) (n_rows - R) * wi->nb[1] : 0;
        if (hpost != nullptr) {
            if (p35_hcd_pf) {
                hctc::k_hc_down_stage_imma2<true, true><<<grid0, 256, 0, stream>>>(
                    (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, Xq.get(), Xs.get(), (float *) dst->data, pf,
                    pf_w0, pf_n0, pf_w1, pf_n1);
            } else {
                hctc::k_hc_down_stage_imma2<true ><<<grid0, 256, 0, stream>>>(
                    (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, Xq.get(), Xs.get(), (float *) dst->data, pf);
            }
        } else {
            if (p35_hcd_pf) {
                hctc::k_hc_down_stage_imma2<false, true><<<grid0, 256, 0, stream>>>(
                    (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, Xq.get(), Xs.get(), (float *) dst->data, pf,
                    pf_w0, pf_n0, pf_w1, pf_n1);
            } else {
                hctc::k_hc_down_stage_imma2<false><<<grid0, 256, 0, stream>>>(
                    (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, Xq.get(), Xs.get(), (float *) dst->data, pf);
            }
        }
        if (use_f1 && cnt_off >= 0) {   // same cnt_off < 0 rule as P35-HCDV1
            if (use_f1 == 1) {
                constexpr int smem_8 = 4 * hctc::WARP_TILE_B;
                static std::atomic<uint32_t> co_f8{0};
                hctc::set_carveout_once(co_f8, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_imma2_f1<8>), (int) cudaSharedmemCarveoutMaxShared);
                hctc::k_hc_down_imma2_f1<8><<<grid1, 256, smem_8, stream>>>(
                    (const char *) wd->data, wd->nb[1], wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                    Xq.get(), Xs.get(), part.get(), R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, (float *) dst->data);
            } else {
                constexpr int smem_4 = 2 * hctc::WARP_TILE_B;
                static std::atomic<uint32_t> co_f4{0};
                hctc::set_carveout_once(co_f4, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_imma2_f1<4>), (int) cudaSharedmemCarveoutMaxShared);
                hctc::k_hc_down_imma2_f1<4><<<dim3((unsigned) n_slabs, (unsigned) split_k, 2u), 128, smem_4, stream>>>(
                    (const char *) wd->data, wd->nb[1], wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                    Xq.get(), Xs.get(), part.get(), R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, (float *) dst->data);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (use_v1 && cnt_off >= 0) {   // the cnt_off < 0 path finishes in k_hc_down_tf32_s2 with the base part layout
            constexpr int smem_v = 2 * hctc::WARP_TILE_B;
            static std::atomic<uint32_t> co_v{0};
            hctc::set_carveout_once(co_v, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_imma2_s1w4), (int) cudaSharedmemCarveoutMaxShared);
            hctc::k_hc_down_imma2_s1w4<<<dim3((unsigned) n_slabs, (unsigned) split_k, 2u), 128, smem_v, stream>>>(
                (const char *) wd->data, wd->nb[1],
                wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                Xq.get(), Xs.get(), part.get(), R, n_rows, hc_dim, T, split_k,
                cnt_off, act_slot, lo_scale, inj_scale, (float *) dst->data);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        constexpr int smem_i = 4 * hctc::WARP_TILE_B;
        static std::atomic<uint32_t> co_i{0};
        hctc::set_carveout_once(co_i, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_imma2_s1), (int) cudaSharedmemCarveoutMaxShared);
        hctc::k_hc_down_imma2_s1<<<grid1, 256, smem_i, stream>>>(
            (const char *) wd->data, wd->nb[1],
            wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
            Xq.get(), Xs.get(), part.get(), R, n_rows, hc_dim, T, split_k,
            cnt_off, act_slot, lo_scale, inj_scale, (float *) dst->data);
    } else {
        hctc::act_slot_invalidate(ctx, d_slot, dst);
        ggml_cuda_pool_alloc<uint32_t> xn_tf32(ctx.pool(), (size_t) T * (size_t) hc_dim);
        if (hpost != nullptr) {
            hctc::k_hc_down_stage_tf32<true ><<<grid0, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, xn_tf32.get(), (float *) dst->data, pf);
        } else {
            hctc::k_hc_down_stage_tf32<false><<<grid0, 256, 0, stream>>>(
                (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, xn_tf32.get(), (float *) dst->data, pf);
        }
        if (use_2w) {
            constexpr int smem2 = 2 * hctc::WARP_TILE_B;
            static std::atomic<uint32_t> co_d2{0};
            hctc::set_carveout_once(co_d2, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_tf32_s1<2>), 50);
            hctc::k_hc_down_tf32_s1<2><<<grid1, 64, smem2, stream>>>(
                (const char *) wd->data, wd->nb[1],
                wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                xn_tf32.get(), part.get(), R, n_rows, hc_dim, T, split_k,
                cnt_off, lo_scale, inj_scale, (float *) dst->data);
        } else {
            constexpr int smem4 = hctc::DOWN_WARPS * hctc::WARP_TILE_B;
            static std::atomic<uint32_t> co_d4{0};
            hctc::set_carveout_once(co_d4, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_down_tf32_s1<4>), 50);
            hctc::k_hc_down_tf32_s1<4><<<grid1, hctc::DOWN_WARPS * 32, smem4, stream>>>(
                (const char *) wd->data, wd->nb[1],
                wi ? (const char *) wi->data : nullptr, wi ? wi->nb[1] : 0,
                xn_tf32.get(), part.get(), R, n_rows, hc_dim, T, split_k,
                cnt_off, lo_scale, inj_scale, (float *) dst->data);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (cnt_off < 0) {
        const int n_out = n_rows * T;
        hctc::k_hc_down_tf32_s2<<<(unsigned) ((n_out + 255) / 256), 256, 0, stream>>>(
            part.get(), T, R, n_rows, split_k, lo_scale, inj_scale, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool ggml_cuda_q4_hc_q8_dp4a_up_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int mode = hc_tc_mode();
    if ((mode != 1 && mode != 2 && mode != 4) || !hc_tc_device_ok(ctx) || dst == nullptr) {
        return false;
    }
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * wn   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * wu   = dst->src[3];
    if (!x || !wn || !down || !wu || wu->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(wn) ||
            !ggml_is_contiguous(down) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(wu)) {
        return false;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t R      = wu->ne[0];
    const int64_t max_t  = (ggml_cuda_q4_hc_q8_wide_enabled() && R == 256) ? hctc::HCD_WIDE_MAX_T : 8;
    if (hc != 4 || T < 2 || T > max_t || x->ne[3] != 1 || n_embd < 16 || (n_embd % 16) != 0) {
        return false;
    }
    if (R < 256 || (R % 256) != 0 || R > 1024) {
        return false;
    }
    if (wu->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wu->data | (uintptr_t) wu->nb[1]) & 15u) != 0u) {
        return false;
    }
    if (((uintptr_t) down->data & 15u) != 0u) {
        return false;
    }
    return true;
}

bool ggml_cuda_q4_hc_q8_dp4a_up_q8_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!ggml_cuda_q4_hc_q8_dp4a_up_supported(ctx, dst)) {
        return false;
    }
    const int64_t n_embd = dst->src[0]->ne[0];
    return (n_embd % QK8_1) == 0 && (n_embd / QK8_1) <= hctc::HCU_CNT &&
           hctc::up_cnt_slot(ctx) >= 0 && ggml_nelements(dst) == n_embd * dst->src[0]->ne[2];
}

bool ggml_cuda_q4_hc_q8_dp4a_up_aiprep_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!ggml_cuda_q4_hc_q8_dp4a_up_supported(ctx, dst)) {
        return false;
    }
    const int64_t n_embd = dst->src[0]->ne[0];
    const int64_t T      = dst->src[0]->ne[2];
    return (n_embd % RQ4_HB) == 0 && (n_embd / RQ4_HB) <= hctc::HCU_CNT &&
           hctc::up_cnt_slot(ctx) >= 0 &&
           dst->ne[0] == n_embd && dst->ne[1] == T && dst->ne[2] == 1 && dst->ne[3] == 1 &&
           (((uintptr_t) dst->data & 15u) == 0u);
}

template <int Q>
static void launch_up_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void * q_out, float * ai_s, int cnt_off) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * wn   = dst->src[1];
    const ggml_tensor * down = dst->src[2];
    const ggml_tensor * wu   = dst->src[3];

    const float   out_scale = ggml_get_op_params_f32(dst, 0);
    const int32_t hc_inj    = ggml_get_op_params_i32(dst, 1);
    const int     n_embd    = (int) x->ne[0];
    const int     T         = (int) x->ne[2];
    const int     R         = (int) wu->ne[0];
    const float * act       = (const float *) down->data;
    const float * r         = act + (int64_t) (R + hc_inj) * T;

    const dim3 grid((unsigned) (n_embd >> 4));
    const int act_slot = (hc_tc_mode() == 1 && R == 256) ? hctc::act_slot_lookup(ctx, down, T) : -1;
    if (T > 8) {
        const int NT = (T + 7) / 8;
        const int t_stride = 8 * NT;
        ggml_cuda_pool_alloc<uint2> fb_q(ctx.pool());
        ggml_cuda_pool_alloc<float> fb_s(ctx.pool());
        const uint2 * fb_axq = nullptr;
        const float * fb_axs = nullptr;
        if (act_slot < 0) {
            fb_q.alloc((size_t) 8 * (size_t) t_stride * 8u);
            fb_s.alloc((size_t) 8 * (size_t) t_stride);
            hctc::k_hc_up_quant_act_wide<<<8u, 256, 0, ctx.stream()>>>(act, R, T, t_stride, fb_q.get(), fb_s.get());
            fb_axq = fb_q.get();
            fb_axs = fb_s.get();
        }
        constexpr int smem_i = hctc::UP_WARPS * hctc::WARP_TILE_B;
        auto launch_upw = [&](auto nt_tag) {
            constexpr int NTV = decltype(nt_tag)::value;
            static std::atomic<uint32_t> co_uw{0};
            hctc::set_carveout_once(co_uw, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_up_imma2_wide<NTV, Q>), (int) cudaSharedmemCarveoutMaxShared);
            hctc::k_hc_up_imma2_wide<NTV, Q><<<grid, 256, smem_i, ctx.stream()>>>(
                (const float *) x->data, (const float *) wn->data, r,
                (const char *) wu->data, wu->nb[1], n_embd, T, out_scale,
                act_slot, fb_axq, fb_axs, (float *) dst->data, q_out, ai_s, cnt_off);
        };
        switch (NT) {
            case 2: launch_upw(std::integral_constant<int, 2>{}); break;
            case 3: launch_upw(std::integral_constant<int, 3>{}); break;
            case 4: launch_upw(std::integral_constant<int, 4>{}); break;
            default: GGML_ABORT("hc_up wide: unexpected NT=%d", NT);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (act_slot >= 0) {
        constexpr int smem_i = hctc::UP_WARPS * hctc::WARP_TILE_B;
        static std::atomic<uint32_t> co_ui{0};
        hctc::set_carveout_once(co_ui, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_up_imma2<Q>), (int) cudaSharedmemCarveoutMaxShared);
        hctc::k_hc_up_imma2<Q><<<grid, 256, smem_i, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, r,
            (const char *) wu->data, wu->nb[1], n_embd, T, out_scale,
            act_slot, (float *) dst->data, q_out, ai_s, cnt_off);
    } else {
        constexpr int smem_b = hctc::UP_WARPS * hctc::WARP_TILE_B;
        static std::atomic<uint32_t> co_u{0};
        hctc::set_carveout_once(co_u, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_up_tf32<Q>), 50);
        hctc::k_hc_up_tf32<Q><<<grid, hctc::UP_WARPS * 32, smem_b, ctx.stream()>>>(
            (const float *) x->data, (const float *) wn->data, act, r,
            (const char *) wu->data, wu->nb[1], n_embd, R, T, out_scale,
            (float *) dst->data, q_out, ai_s, cnt_off);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_q4_hc_q8_dp4a_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_up %s (T=%d, n_embd=%d, R=%d, q8=%d)\n",
                hc_tc_mode() == 1 ? "IMMA2-15b" : "TF32 TC",
                (int) dst->src[0]->ne[2], (int) dst->src[0]->ne[0], (int) dst->src[3]->ne[0], q8 != nullptr ? 1 : 0);
    }
    if (q8 != nullptr) {
        const int slot = hctc::up_cnt_slot(ctx);
        GGML_ASSERT(slot >= 0);
        if (swizzle) launch_up_q<2>(ctx, dst, q8, nullptr, slot * hctc::HCU_CNT);
        else         launch_up_q<1>(ctx, dst, q8, nullptr, slot * hctc::HCU_CNT);
    } else {
        launch_up_q<0>(ctx, dst, nullptr, nullptr, 0);
    }
}

void ggml_cuda_q4_hc_q8_dp4a_up_aiprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        int8_t * ai_q, float * ai_s, bool linear) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_up_aiprep %s (T=%d, n_embd=%d, R=%d, linear=%d)\n",
                hc_tc_mode() == 1 ? "IMMA2-15b" : "TF32 TC",
                (int) dst->src[0]->ne[2], (int) dst->src[0]->ne[0], (int) dst->src[3]->ne[0], (int) linear);
    }
    const int slot = hctc::up_cnt_slot(ctx);
    GGML_ASSERT(slot >= 0);
    if (linear) launch_up_q<4>(ctx, dst, ai_q, ai_s, slot * hctc::HCU_CNT);
    else        launch_up_q<3>(ctx, dst, ai_q, ai_s, slot * hctc::HCU_CNT);
}

bool ggml_cuda_q4_hc_q8_wide_down_op_ok(const ggml_tensor * op, int device) {
    if (!ggml_cuda_q4_hc_q8_wide_enabled() || op == nullptr) {
        return false;
    }
    if (device >= 0 && !hc_tc_device_ok_id(device)) {
        return false;
    }
    const ggml_tensor * x  = op->src[0];
    const ggml_tensor * wn = op->src[1];
    const ggml_tensor * wd = op->src[2];
    const ggml_tensor * wi = op->src[3];
    if (!x || !wn || !wd || wd->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (wi != nullptr && wi->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(wn) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(wd) || (wi != nullptr && ggml_cuda_q8p_touches(wi))) {
        return false;
    }
    const int32_t hc_inj = ggml_get_op_params_i32(op, 1);
    if (hc_inj < 0 || (hc_inj > 0 && wi == nullptr)) {
        return false;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t n_tiles = (n_embd * 4) >> 8;
    if (hc != 4 || T < 9 || T > hctc::HCD_WIDE_MAX_T || x->ne[3] != 1 || n_embd < 512 || (n_embd % 512) != 0 ||
            n_tiles < 8 || (n_tiles % 8) != 0) {
        return false;
    }
    if (wd->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wd->data | (uintptr_t) wd->nb[1]) & 15u) != 0u) {
        return false;
    }
    if (wi != nullptr && (wi->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wi->data | (uintptr_t) wi->nb[1]) & 15u) != 0u)) {
        return false;
    }
    if ((((uintptr_t) x->data | (uintptr_t) wn->data) & 15u) != 0u) {
        return false;
    }
    return true;
}

bool ggml_cuda_q4_hc_q8_wide_up_op_ok(const ggml_tensor * op, int device) {
    if (!ggml_cuda_q4_hc_q8_wide_enabled() || op == nullptr) {
        return false;
    }
    if (device >= 0 && !hc_tc_device_ok_id(device)) {
        return false;
    }
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * wn   = op->src[1];
    const ggml_tensor * down = op->src[2];
    const ggml_tensor * wu   = op->src[3];
    if (!x || !wn || !down || !wu || wu->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || wn->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
            op->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(wn) ||
            !ggml_is_contiguous(down) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (ggml_cuda_q8p_touches(wu)) {
        return false;
    }
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t R      = wu->ne[0];
    if (hc != 4 || T < 9 || T > hctc::HCD_WIDE_MAX_T || x->ne[3] != 1 || n_embd < 16 || (n_embd % 16) != 0 || R != 256) {
        return false;
    }
    if (wu->nb[0] != sizeof(block_q8_0) || (((uintptr_t) wu->data | (uintptr_t) wu->nb[1]) & 15u) != 0u) {
        return false;
    }
    if (((uintptr_t) down->data & 15u) != 0u) {
        return false;
    }
    return true;
}

#else

bool ggml_cuda_q4_hc_q8_dp4a_enabled() { return false; }
bool ggml_cuda_q4_hc_q8_wide_enabled() { return false; }
bool ggml_cuda_q4_hc_q8_wide_down_op_ok(const ggml_tensor *, int) { return false; }
bool ggml_cuda_q4_hc_q8_wide_up_op_ok(const ggml_tensor *, int) { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_down_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4_hc_q8_dp4a_down(ggml_backend_cuda_context &, ggml_tensor *, const ggml_tensor *) {}
bool ggml_cuda_q4_hc_q8_dp4a_up_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_up_q8_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_up_aiprep_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4_hc_q8_dp4a_up(ggml_backend_cuda_context &, ggml_tensor *, void *, bool) {}
void ggml_cuda_q4_hc_q8_dp4a_up_aiprep(ggml_backend_cuda_context &, ggml_tensor *, int8_t *, float *, bool) {}

#endif
