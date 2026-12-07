// [Q4-HC-Q8-TC] Ampere TF32 Tensor Core (mma.sync.m16n8k8.f32.tf32.tf32.f32) Q8_0 hyper-connection
// kernels for T = 2..8 tokens (16-byte aligned Q8_0 cp.async.cg.L2::evict_first).
//
// Why TF32 Tensor Cores instead of int8 block quantization:
//   - TF32 preserves the FULL 8-bit FP32 exponent (10^-38..10^+38) per element independently,
//     making it 100% immune to 100x-10,000x HC residual outliers across 80 layers.
//   - Every Q8_0 int8 weight (7-bit mantissa) is represented with ZERO loss in 10-bit TF32
//     (__float_as_uint((float) q) requires 0 conversion cycles).
//   - m16n8k8 computes all T = 2..8 tokens in parallel in a single Tensor Core instruction
//     (zero T-scaling compute bottleneck), eliminating scalar FP32 unpack and redundant x*wn staging.
//
// Kill switch:
//   GGML_CUDA_Q4_HC_Q8_DP4A=0|1|3|4 (default 1 = both down+up; 3 = down only; 4 = up only; 0 = off)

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

static bool hc_tc_device_ok(const ggml_backend_cuda_context & ctx) {
    if (ctx.device < 0 || ctx.device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[ctx.device];
    return GGML_CUDA_CC_IS_NVIDIA(info.cc) && info.cc >= GGML_CUDA_CC_AMPERE && info.warp_size == 32;
}

} // namespace

bool ggml_cuda_q4_hc_q8_dp4a_enabled() {
    const int m = hc_tc_mode();
    return m == 1 || m == 3 || m == 4;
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

static __device__ unsigned int g_down_arrive[HCD_CNT_SLOTS * HCD_CNT_SLABS];
static __device__ unsigned int g_up_arrive[HCU_CNT_SLOTS * HCU_CNT];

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

} // namespace hctc

bool ggml_cuda_q4_hc_q8_dp4a_down_supported(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const int mode = hc_tc_mode();
    if ((mode != 1 && mode != 3) || !hc_tc_device_ok(ctx) || dst == nullptr) {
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
    if (hc != 4 || T < 2 || T > 8 || x->ne[3] != 1 || n_embd < 512 || (n_embd % 512) != 0) {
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

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_down TF32 TC (T=%d, n_embd=%d, R=%d, inj=%d, fold=%d, split_k=%d)\n",
                T, n_embd, R, hc_inj, hpost != nullptr ? 1 : 0, split_k);
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<uint32_t> xn_tf32(ctx.pool(), (size_t) T * (size_t) hc_dim);
    ggml_cuda_pool_alloc<float>    part(ctx.pool(),    (size_t) split_k * (size_t) n_rows * (size_t) T);

    // Stage 0: single-pass RMSNorm + optional hc_post -> L2-resident xn_tf32 + dst[r]
    const dim3 grid0(4u, (unsigned) T);
    if (hpost != nullptr) {
        hctc::k_hc_down_stage_tf32<true ><<<grid0, 256, 0, stream>>>(
            (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, xn_tf32.get(), (float *) dst->data, pf);
    } else {
        hctc::k_hc_down_stage_tf32<false><<<grid0, 256, 0, stream>>>(
            (const float *) x->data, (const float *) wn->data, n_embd, n_rows, T, eps, xn_tf32.get(), (float *) dst->data, pf);
    }

    // Stage 1: Split-K TF32 Tensor Core Q8_0 matmul (+ fused deterministic finish on stream 0)
    const int n_slabs = (n_rows + 15) >> 4;
    const int d_slot  = (n_slabs <= hctc::HCD_CNT_SLABS) ? hctc::down_cnt_slot(ctx) : -1;
    const int cnt_off = (d_slot >= 0) ? (d_slot * hctc::HCD_CNT_SLABS) : -1;
    const dim3 grid1((unsigned) n_slabs, (unsigned) split_k);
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
    if ((mode != 1 && mode != 4) || !hc_tc_device_ok(ctx) || dst == nullptr) {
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
    if (hc != 4 || T < 2 || T > 8 || x->ne[3] != 1 || n_embd < 16 || (n_embd % 16) != 0) {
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

    constexpr int smem_b = hctc::UP_WARPS * hctc::WARP_TILE_B;
    static std::atomic<uint32_t> co_u{0};
    hctc::set_carveout_once(co_u, ctx.device, reinterpret_cast<const void *>(hctc::k_hc_up_tf32<Q>), 50);

    const dim3 grid((unsigned) (n_embd >> 4));
    hctc::k_hc_up_tf32<Q><<<grid, hctc::UP_WARPS * 32, smem_b, ctx.stream()>>>(
        (const float *) x->data, (const float *) wn->data, act, r,
        (const char *) wu->data, wu->nb[1], n_embd, R, T, out_scale,
        (float *) dst->data, q_out, ai_s, cnt_off);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_q4_hc_q8_dp4a_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q8, bool swizzle) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_up TF32 TC (T=%d, n_embd=%d, R=%d, q8=%d)\n",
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
        GGML_LOG_INFO("[Q4-HC-Q8-TC] engaged hc_up_aiprep TF32 TC (T=%d, n_embd=%d, R=%d, linear=%d)\n",
                (int) dst->src[0]->ne[2], (int) dst->src[0]->ne[0], (int) dst->src[3]->ne[0], (int) linear);
    }
    const int slot = hctc::up_cnt_slot(ctx);
    GGML_ASSERT(slot >= 0);
    if (linear) launch_up_q<4>(ctx, dst, ai_q, ai_s, slot * hctc::HCU_CNT);
    else        launch_up_q<3>(ctx, dst, ai_q, ai_s, slot * hctc::HCU_CNT);
}

#else

bool ggml_cuda_q4_hc_q8_dp4a_enabled() { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_down_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4_hc_q8_dp4a_down(ggml_backend_cuda_context &, ggml_tensor *, const ggml_tensor *) {}
bool ggml_cuda_q4_hc_q8_dp4a_up_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_up_q8_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
bool ggml_cuda_q4_hc_q8_dp4a_up_aiprep_supported(const ggml_backend_cuda_context &, const ggml_tensor *) { return false; }
void ggml_cuda_q4_hc_q8_dp4a_up(ggml_backend_cuda_context &, ggml_tensor *, void *, bool) {}
void ggml_cuda_q4_hc_q8_dp4a_up_aiprep(ggml_backend_cuda_context &, ggml_tensor *, int8_t *, float *, bool) {}

#endif
