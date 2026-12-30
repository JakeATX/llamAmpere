#include "ai8-verify-fuse.cuh"
#include "ai8h-common.cuh"

#include <atomic>
#include <cstdlib>

static std::atomic<uint64_t> g_ai8h_swiglu_v_fires{0};

static bool ai8v_env_on(const char * name, bool def) {
    const char * v = std::getenv(name);
    return (v && *v) ? (std::atoi(v) != 0) : def;
}

bool ggml_cuda_ai8h_swiglu_v_enabled(void) {
    static const bool on = ai8v_env_on("GGML_CUDA_AI8H_SWIGLU_V", false);
    return on;
}

uint64_t ggml_cuda_ai8h_swiglu_v_count(void) {
    return g_ai8h_swiglu_v_fires.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace ai8_vfuse {

constexpr int VF_D = 3; // 3-stage private per-warp cp.async ring (101,376 B exact SM fit!)
static_assert(VF_D * AI8H_UNIT_BYTES * 2 * 8 == 101376, "NW=2 D=3 AI8H fits 8 CTAs/SM exactly");
static_assert(VF_D * AI8H_UNIT_BYTES * 1 * 16 == 101376, "NW=1 D=3 AI8H fits 16 CTAs/SM exactly");

static __device__ __forceinline__ uint64_t vf_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void vf_cp16(uint32_t dst_s, const void * src, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(dst_s), "l"(src) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst_s), "l"(src), "l"(policy) : "memory");
#endif
#else
    GGML_UNUSED_VARS(dst_s, src, policy);
    __trap();
#endif
}

static __device__ __forceinline__ void vf_issue_unit_warp(
        uint32_t dst_s, const uint8_t * src, int lane, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 2,112 B = 132 x 16 B -> 4 full warp iterations (128) + 4 lanes.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 32 + lane;
        vf_cp16(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    if (lane < 4) {
        const int idx = 128 + lane;
        vf_cp16(dst_s + (uint32_t) (idx * 16), src + idx * 16, policy);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    GGML_UNUSED_VARS(dst_s, src, lane, policy);
    __trap();
#endif
}

template <int N>
static __device__ __forceinline__ void vf_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
    __syncwarp();
#endif
}

static __device__ __forceinline__ void vf_mma_s8(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(a, b0, b1);
    d[0] = d[1] = d[2] = d[3] = 0;
    __trap();
#endif
}

static __device__ __forceinline__ uint32_t vf_pack4_s8(const float * v, float inv_s) {
    uint32_t w = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int qi = __float2int_rn(v[b] * inv_s);
        qi = max(-127, min(127, qi));
        w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
    }
    return w;
}

// Quantize T <= 8 activation vectors via WHT-{128,256} + per-128 INT8 directly into B-fragment layout:
//   Xq: uint32_t [K/32][2 (h)][8 (tok)][4 (t)]
//   Xs: float    [K/128][8 (tok)]   (folds FWHT norm and 1/16 sub-scale divisor)
template <int RB>
static __global__ void __launch_bounds__(32) k_ai8v_rot_quant_act(
        const float * __restrict__ src,
        uint32_t    * __restrict__ Xq,
        float       * __restrict__ Xs,
        int K,
        int T,
        int64_t s11) {
    const int blk = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    if (tok >= T || blk >= (RB == 256 ? (K >> 8) : (K >> 7))) {
        return;
    }
    const int lane = (int) threadIdx.x;
    const uint32_t sw = ai8h_lane_sign_word<RB>(lane);
    constexpr float NORM = (RB == 256) ? 0.0625f : 0.08838834764831844f;
    constexpr int VPT = RB / 32;

    float v[VPT];
    ai8h_load_sign_fwht<RB>(src + (int64_t) tok * s11 + (int64_t) blk * RB, sw, v, lane);

    if constexpr (RB == 256) {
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
            Xs[(size_t) u * 8 + tok] = amax * (NORM * (1.0f / (127.0f * 16.0f)));
        }
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t w0 = vf_pack4_s8(v + 0, inv_s);
        const uint32_t w1 = vf_pack4_s8(v + 4, inv_s);
        const int j  = hl >> 2;
        const int h  = (hl >> 1) & 1;
        const int t0 = (hl & 1) * 2;
        const int t1 = t0 + 1;
        Xq[((size_t) (u * 4 + j) * 2 + h) * 32 + tok * 4 + t0] = w0;
        Xq[((size_t) (u * 4 + j) * 2 + h) * 32 + tok * 4 + t1] = w1;
    } else {
        float amax = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            amax = fmaxf(amax, fabsf(v[q]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

        const int u = blk;
        if (lane == 0) {
            Xs[(size_t) u * 8 + tok] = amax * (NORM * (1.0f / (127.0f * 16.0f)));
        }
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t w = vf_pack4_s8(v, inv_s);
        const int j = lane >> 3;
        const int h = (lane >> 2) & 1;
        const int t = lane & 3;
        Xq[((size_t) (u * 4 + j) * 2 + h) * 32 + tok * 4 + t] = w;
    }
}

// Compute 128-K unit MMA for 1 slab using exact integer-domain m_j * p accumulation across all 4 k32 chunks:
//   |sum_{j=0..3} m_j * p_j| <= 4 * 16 * (32 * 127 * 127) = 33,032,192 << INT32_MAX (65x headroom).
static __device__ __forceinline__ void vf_unit_mma(
        const uint8_t * __restrict__ unit_s,
        int g,
        int t,
        const uint32_t (&b0)[4],
        const uint32_t (&b1)[4],
        float dx0,
        float dx1,
        float (&acc)[4]) {
    const uint32_t * ds = reinterpret_cast<const uint32_t *>(unit_s);
    const uint32_t * q  = reinterpret_cast<const uint32_t *>(unit_s + AI8H_SCALE_BYTES);

    const uint32_t ds0 = ds[g];
    const uint32_t ds1 = ds[g + 8];
    const float d_top0 = __half2float(__ushort_as_half((uint16_t) (ds0 & 0xFFFFu)));
    const float d_top1 = __half2float(__ushort_as_half((uint16_t) (ds1 & 0xFFFFu)));

    int si0 = 0, si1 = 0, si2 = 0, si3 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t * q0 = q + (2 * j) * 64;
        const uint32_t * q1 = q0 + 64;
        uint32_t a[4];
        a[0] = q0[g * 4 + t];
        a[1] = q0[(g + 8) * 4 + t];
        a[2] = q1[g * 4 + t];
        a[3] = q1[(g + 8) * 4 + t];
        int p[4];
        vf_mma_s8(p, a, b0[j], b1[j]);
        const int mj0 = (int) (((ds0 >> (16 + 4 * j)) & 0xFu) + 1u);
        const int mj1 = (int) (((ds1 >> (16 + 4 * j)) & 0xFu) + 1u);
        si0 += p[0] * mj0;
        si1 += p[1] * mj0;
        si2 += p[2] * mj1;
        si3 += p[3] * mj1;
    }

    acc[0] = fmaf((float) si0, d_top0 * dx0, acc[0]);
    acc[1] = fmaf((float) si1, d_top0 * dx1, acc[1]);
    acc[2] = fmaf((float) si2, d_top1 * dx0, acc[2]);
    acc[3] = fmaf((float) si3, d_top1 * dx1, acc[3]);
}

static __device__ __forceinline__ float vf_silu(float x) {
    return x / (1.0f + expf(-x));
}

template <int NW>
static __global__ void __launch_bounds__(NW * 32, (NW == 1) ? 16 : 8)
k_ai8v_swiglu_imma(
        const uint8_t  * __restrict__ w_gate,
        const uint8_t  * __restrict__ w_up,
        const uint32_t * __restrict__ Xq,
        const float    * __restrict__ Xs,
        float          * __restrict__ Y,
        int M,
        int K,
        int T) {
    const int slab = (int) blockIdx.x * NW + ((int) threadIdx.x >> 5);
    const int n_slabs = M >> 4;
    if (slab >= n_slabs) {
        return;
    }
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nk = K >> 7;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t * const warp_ring = smem + warp * (VF_D * AI8H_UNIT_BYTES);
    const uint32_t warp_ring_s = (uint32_t) __cvta_generic_to_shared(warp_ring);
    const uint64_t policy = vf_l2_evict_first();

    const uint8_t * const wg = w_gate + (int64_t) slab * nk * AI8H_UNIT_BYTES;
    const uint8_t * const wu = w_up   + (int64_t) slab * nk * AI8H_UNIT_BYTES;

    vf_issue_unit_warp(warp_ring_s + 0 * AI8H_UNIT_BYTES, wg, lane, policy);
    vf_issue_unit_warp(warp_ring_s + 1 * AI8H_UNIT_BYTES, wu, lane, policy);

    float g_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    int buf_g = 0;
    int buf_u = 1;
    int buf_n = 2;

#pragma unroll 1
    for (int u = 0; u < nk; ++u) {
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t base = (size_t) (u * 4 + j) * 64 + lane;
            b0[j] = (g < T) ? __ldg(Xq + base)      : 0u;
            b1[j] = (g < T) ? __ldg(Xq + base + 32) : 0u;
        }
        const float dx0 = (2 * t < T)     ? __ldg(Xs + (size_t) u * 8 + 2 * t)     : 0.0f;
        const float dx1 = (2 * t + 1 < T) ? __ldg(Xs + (size_t) u * 8 + 2 * t + 1) : 0.0f;

        if (u + 1 < nk) {
            vf_issue_unit_warp(warp_ring_s + (uint32_t) (buf_n * AI8H_UNIT_BYTES),
                               wg + (int64_t) (u + 1) * AI8H_UNIT_BYTES, lane, policy);
            vf_wait<2>();
        } else {
            vf_wait<1>();
        }
        vf_unit_mma(warp_ring + buf_g * AI8H_UNIT_BYTES, g, t, b0, b1, dx0, dx1, g_acc);

        if (u + 1 < nk) {
            vf_issue_unit_warp(warp_ring_s + (uint32_t) (buf_g * AI8H_UNIT_BYTES),
                               wu + (int64_t) (u + 1) * AI8H_UNIT_BYTES, lane, policy);
            vf_wait<2>();
        } else {
            vf_wait<0>();
        }
        vf_unit_mma(warp_ring + buf_u * AI8H_UNIT_BYTES, g, t, b0, b1, dx0, dx1, u_acc);

        const int prev_u = buf_u;
        buf_u = buf_g;
        buf_g = buf_n;
        buf_n = prev_u;
    }

    const int r0 = slab * 16 + g;
    const int r1 = r0 + 8;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;
    if (c0 < T) {
        Y[(int64_t) c0 * M + r0] = vf_silu(g_acc[0]) * u_acc[0];
        Y[(int64_t) c0 * M + r1] = vf_silu(g_acc[2]) * u_acc[2];
    }
    if (c1 < T) {
        Y[(int64_t) c1 * M + r0] = vf_silu(g_acc[1]) * u_acc[1];
        Y[(int64_t) c1 * M + r1] = vf_silu(g_acc[3]) * u_acc[3];
    }
}

static void vf_set_smem_once(
        std::atomic<uint32_t> & dev_mask, int dev, const void * fn) {
    const uint32_t bit = 1u << (static_cast<unsigned>(dev) & 31u);
    if ((dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

} // namespace ai8_vfuse

bool ggml_cuda_ai8h_swiglu_v(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_cuda_ai8h_swiglu_v_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_HOPPER) {
        return false;
    }
    if (!gate_w || !up_w || !src1 || !dst) {
        return false;
    }
    if (gate_w->type != GGML_TYPE_AI8H || up_w->type != GGML_TYPE_AI8H ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int T = (int) src1->ne[1];
    const int K = (int) gate_w->ne[0];
    const int M = (int) gate_w->ne[1];
    if (T < 2 || T > 8 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != M || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            !ggml_is_contiguous(dst) ||
            src1->ne[0] != K || src1->nb[0] != sizeof(float) ||
            (src1->nb[1] % sizeof(float)) != 0 || src1->nb[1] < (size_t) K * sizeof(float) ||
            K <= 0 || (K % 128) != 0 || M <= 0 || (M % 16) != 0 ||
            up_w->ne[0] != K || up_w->ne[1] != M ||
            gate_w->ne[2] != 1 || gate_w->ne[3] != 1 || up_w->ne[2] != 1 || up_w->ne[3] != 1) {
        return false;
    }
    const size_t expected_nb1 = ggml_row_size(GGML_TYPE_AI8H, K);
    if (gate_w->nb[0] != ggml_element_size(gate_w) || up_w->nb[0] != ggml_element_size(up_w) ||
            gate_w->nb[1] != expected_nb1 || up_w->nb[1] != expected_nb1 ||
            ((uintptr_t) gate_w->data % 16) != 0 || ((uintptr_t) up_w->data % 16) != 0) {
        return false;
    }

    const int n_units = K >> 7;
    const int n_k32   = K >> 5;
    ggml_cuda_pool_alloc<uint32_t> xq_buf(ctx.pool(), (size_t) n_k32 * 64u);
    ggml_cuda_pool_alloc<float>    xs_buf(ctx.pool(), (size_t) n_units * 8u);
    cudaStream_t stream = ctx.stream();
    const int64_t s11 = (int64_t) (src1->nb[1] / sizeof(float));

    if ((K % 256) == 0) {
        ai8_vfuse::k_ai8v_rot_quant_act<256><<<dim3((unsigned) (K >> 8), (unsigned) T), 32, 0, stream>>>(
            (const float *) src1->data, xq_buf.get(), xs_buf.get(), K, T, s11);
    } else {
        ai8_vfuse::k_ai8v_rot_quant_act<128><<<dim3((unsigned) n_units, (unsigned) T), 32, 0, stream>>>(
            (const float *) src1->data, xq_buf.get(), xs_buf.get(), K, T, s11);
    }
    CUDA_CHECK(cudaGetLastError());

    const int n_slabs = M >> 4;
    if (n_slabs <= 64) {
        static std::atomic<uint32_t> init1{0};
        constexpr int smem = ai8_vfuse::VF_D * AI8H_UNIT_BYTES;
        ai8_vfuse::vf_set_smem_once(init1, ctx.device, reinterpret_cast<const void *>(ai8_vfuse::k_ai8v_swiglu_imma<1>));
        ai8_vfuse::k_ai8v_swiglu_imma<1><<<(unsigned) n_slabs, 32, smem, stream>>>(
            (const uint8_t *) gate_w->data, (const uint8_t *) up_w->data,
            xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, T);
    } else {
        static std::atomic<uint32_t> init2{0};
        constexpr int smem = 2 * ai8_vfuse::VF_D * AI8H_UNIT_BYTES;
        ai8_vfuse::vf_set_smem_once(init2, ctx.device, reinterpret_cast<const void *>(ai8_vfuse::k_ai8v_swiglu_imma<2>));
        ai8_vfuse::k_ai8v_swiglu_imma<2><<<(unsigned) ((n_slabs + 1) / 2), 64, smem, stream>>>(
            (const uint8_t *) gate_w->data, (const uint8_t *) up_w->data,
            xq_buf.get(), xs_buf.get(), (float *) dst->data, M, K, T);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai8h_swiglu_v_fires.fetch_add(1, std::memory_order_relaxed);
    return true;
}

#else

bool ggml_cuda_ai8h_swiglu_v(
        ggml_backend_cuda_context &,
        const ggml_tensor *,
        const ggml_tensor *,
        const ggml_tensor *,
        ggml_tensor *) {
    return false;
}

#endif
