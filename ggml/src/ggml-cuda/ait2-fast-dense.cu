// [AIT2_FAST_DENSE] Native sm_86+ register-streaming dense N=1 kernel for GGML_TYPE_AIT2_U2_512.
//
// Each 16-row x 512-K block is 2080 B: [fp16 scales d[16] (32 B)][4 chunks x 16 tiles x 8 u32 (2048 B)].
// Mapping one warp of 32 lanes across one 128-K chunk gives lane = 2*tile + half:
//   - each lane reads 16 B (4 u32 words = 8 consecutive rows of one tile) via ld.global.cs.v4.u32,
//     giving a fully coalesced 512 B load per warp with zero shared-memory weight staging;
//   - a single __shfl_sync fetches the tail-biting boundary word from the partner half-lane;
//   - exact 2-bit trellis levels are decoded identically to levels8_k2 and accumulated with
//     dp4a.s32.s32 against AI4_PREP_PLAIN int8 activations (zero IMMA overhead at N=1);
//   - all 4 chunks of each 512-K block stay in the same warp so fp16 scales load once per block.
//
// GGML_CUDA_AIT2_FAST_DENSE=1 turns it on (off by default).

#include "ait2-fast-dense.cuh"
#include "ai4-kern.cuh"

#include <atomic>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_ait2_fast_dense_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_AIT2_FAST_DENSE");
        if (e == nullptr || e[0] == '\0') {
            return false; // off until measured in 1.0
        }
        return std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 &&
               std::strcmp(e, "false") != 0 &&
               std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ait2_fast_dense_try(
        ggml_backend_cuda_context &, ggml_type, const uint8_t *, const int8_t *,
        const float *, float *, int, int, int, int) {
    return false;
}

#else // NVIDIA CUDA

namespace ait2_fast_dense {

static constexpr uint32_t AIT2_MULT = ai4k::lay_mul<ai4k::LAY_AIT2_U2_512>();
static constexpr int BLOCK_B = ai4k::v2_block_bytes<ai4k::LAY_AIT2_U2_512>(); // 2080 B
static constexpr int CH_B    = ai4k::ch_bytes<ai4k::LAY_AIT2_U2_512>();       // 512 B
static constexpr int U_SC    = ai4k::U_SC;                                    // 32 B

static_assert(AIT2_MULT == 0xC3CCD12Du && BLOCK_B == 2080 && CH_B == 512 && U_SC == 32,
              "AIT2_U2_512 layout mismatch");

static __device__ __forceinline__ int dp4a_ss(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ uint4 ld_cs_u4(const void * p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 ld_nc_u4(const void * p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Byte offset of tile t (0..15) inside a 128-B AI4_PREP_PLAIN activation chunk.
// Low 4 bytes are at +0, high 4 bytes are at +32 (matches rq4::quantize_act_regs).
static __device__ __forceinline__ int xq_tile_off(int tile) {
    const int j  = tile >> 2;
    const int ti = tile & 3;
    return 64 * (ti & 1) + 4 * (ti >> 1) + 8 * j;
}

static __global__ void __launch_bounds__(128, 6) k_ait2_u2_512_n1_regstream(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    __shared__ float s_red[WARPS * 16];

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int tile    = lane >> 1;   // 0..15
    const int half    = lane & 1;    // 0: rows 0..7, 1: rows 8..15
    const int partner = lane ^ 1;
    const int xoff    = xq_tile_off(tile);
    const int n_blk   = K >> 9;
    const int slab    = (int) blockIdx.x;
    const uint8_t * ws = W + (int64_t) slab * n_blk * BLOCK_B;

    float acc_f[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (int blk = warp; blk < n_blk; blk += WARPS) {
        const uint8_t * bp = ws + (int64_t) blk * BLOCK_B;
        int ip[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int iq[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const uint4 v = ld_cs_u4(bp + U_SC + kc * CH_B + lane * 16);
            const uint32_t prev = __shfl_sync(0xffffffffu, v.w, partner);

            const int8_t * xqp = Xq + (int64_t) (blk * 4 + kc) * 128 + xoff;
            const uint32_t xlo = __ldg((const uint32_t *) (xqp));
            const uint32_t xhi = __ldg((const uint32_t *) (xqp + 32));

            int * dst = (kc < 2) ? ip : iq;
            const uint32_t f[8] = {
                (prev << 16) | (v.x >> 16), v.x,
                (v.x  << 16) | (v.y >> 16), v.y,
                (v.y  << 16) | (v.z >> 16), v.z,
                (v.z  << 16) | (v.w >> 16), v.w,
            };

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint32_t lo, hi;
                ai4k::levels8_k2<AIT2_MULT>(f[r], lo, hi);
                const int s = dp4a_ss(lo, xlo, dst[r]);
                dst[r] = dp4a_ss(hi, xhi, s);
            }
        }

        const float dx0 = __ldg(Xs + blk * 2);
        const float dx1 = __ldg(Xs + blk * 2 + 1);
        const uint4 dv  = ld_nc_u4(bp + half * 16);
        const half2 h01 = *reinterpret_cast<const half2 *>(&dv.x);
        const half2 h23 = *reinterpret_cast<const half2 *>(&dv.y);
        const half2 h45 = *reinterpret_cast<const half2 *>(&dv.z);
        const half2 h67 = *reinterpret_cast<const half2 *>(&dv.w);
        const float d[8] = {
            __low2float(h01), __high2float(h01),
            __low2float(h23), __high2float(h23),
            __low2float(h45), __high2float(h45),
            __low2float(h67), __high2float(h67),
        };
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc_f[r] += (float) ip[r] * (d[r] * dx0) + (float) iq[r] * (d[r] * dx1);
        }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc_f[r];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        if (tile == 0) {
            s_red[warp * 16 + half * 8 + r] = v;
        }
    }
    __syncthreads();
    if (tid < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            sum += s_red[w * 16 + tid];
        }
        Y[slab * 16 + tid] = sum;
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) K;
#endif
}

} // namespace ait2_fast_dense

bool ggml_cuda_ait2_fast_dense_try(
        ggml_backend_cuda_context & ctx,
        ggml_type t,
        const uint8_t * W,
        const int8_t  * xq,
        const float   * xs,
        float         * y_out,
        int M, int N, int K,
        int xsh) {
    if (!ggml_cuda_ait2_fast_dense_enabled()) {
        return false;
    }
    if (t != GGML_TYPE_AIT2_U2_512 || N != 1 || xsh != 1 ||
            M <= 0 || (M % 16) != 0 || K <= 0 || (K % 512) != 0 ||
            (((uintptr_t) W) & 15u) != 0u || (((uintptr_t) xq) & 15u) != 0u) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_NVIDIA(dev.cc) || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AIT2_FAST_DENSE] engaged (M=%d, N=%d, K=%d)\n", M, N, K);
    }

    const dim3 grid((unsigned) (M / 16), 1, 1);
    ait2_fast_dense::k_ait2_u2_512_n1_regstream<<<grid, 128, 0, ctx.stream()>>>(W, xq, xs, y_out, K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
