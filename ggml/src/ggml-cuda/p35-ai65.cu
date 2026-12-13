#include "p35-ai65.cuh"
#include "ai4.cuh"
#include "../ggml-ai65nl.h"

#include <atomic>
#include <cstdlib>
#include <utility>

// [P35-AI65PF] see p35-ai65.cuh. The device helpers below are copies of the ai65a16.cu ones (static there).

static int p35_ai65pf_mode() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_P35_AI65PF");
        const int x = e != nullptr ? atoi(e) : 0;
        return x == 1 || x == 2 ? x : 0;
    }();
    return v;
}

bool ggml_cuda_p35_ai65pf_enabled() {
    return p35_ai65pf_mode() != 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __align__(16) const uint16_t d_p35_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

static __device__ __forceinline__ void p35_cp_async16_ca(void * smem, const void * gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem));
#else
    *reinterpret_cast<uint4 *>(smem) = *reinterpret_cast<const uint4 *>(gmem);
#endif
}

template <int KW>
static __device__ __forceinline__ void p35_load_slut(void * __restrict__ s_lut, int tid) {
    constexpr int N_VEC   = 256; // 4096 B / 16 B
    constexpr int N_ITERS = (N_VEC + KW * 32 - 1) / (KW * 32);
#pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int idx = it * (KW * 32) + tid;
        if ((N_VEC % (KW * 32) == 0) || idx < N_VEC) {
            p35_cp_async16_ca(reinterpret_cast<uint4 *>(s_lut) + idx, reinterpret_cast<const uint4 *>(d_p35_pair_lut_u16) + idx);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
}

static __device__ __forceinline__ uint32_t p35_ld_nc_na_u32(const uint32_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint16_t p35_ld_nc_na_u16(const uint16_t * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.b16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

static __device__ __forceinline__ uint32_t p35_q8_pack4(float a, float b, float c, float d, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(a * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(b * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(c * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(d * inv_s)));
    return  (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)))) << 8) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)))) << 16) |
           ((static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)))) << 24);
}

static __device__ __forceinline__ float2 p35_inline_wht256_q8(const float * __restrict__ X_blk, uint8_t * __restrict__ s_xq_warp, int lane) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X_blk + lane * 8 + 4));

    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;

    float v[8];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sbase + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sbase + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sbase + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sbase + 7)) & 1u) ? -nrm : nrm);

    ai4_dev_fwht256(v);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    const float dx    = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uint32_t q0 = p35_q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t q1 = p35_q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    *reinterpret_cast<uint2 *>(s_xq_warp + lane * 8) = make_uint2(q0, q1);
    __syncwarp();

    const float dx0 = __shfl_sync(0xffffffffu, dx, 0);
    const float dx1 = __shfl_sync(0xffffffffu, dx, 16);
    return make_float2(dx0, dx1);
}

static __device__ __forceinline__ void p35_load_xq64(const uint8_t * __restrict__ s_xq_unit, int h, uint32_t (&xq)[16]) {
    const uint4 * const p = reinterpret_cast<const uint4 *>(s_xq_unit + h * 64);
    const uint4 v0 = p[0];
    const uint4 v1 = p[1];
    const uint4 v2 = p[2];
    const uint4 v3 = p[3];
    xq[ 0] = v0.x; xq[ 1] = v0.y; xq[ 2] = v0.z; xq[ 3] = v0.w;
    xq[ 4] = v1.x; xq[ 5] = v1.y; xq[ 6] = v1.z; xq[ 7] = v1.w;
    xq[ 8] = v2.x; xq[ 9] = v2.y; xq[10] = v2.z; xq[11] = v2.w;
    xq[12] = v3.x; xq[13] = v3.y; xq[14] = v3.z; xq[15] = v3.w;
}

template <int Q>
static __device__ __forceinline__ uint32_t p35_extract_reg26(const uint32_t (&w)[13]) {
    constexpr int bit = Q * 26;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (bo == 0) {
        return w[wi];
    } else if constexpr (bo <= 6) {
        return w[wi] >> bo;
    } else {
        return __funnelshift_r(w[wi], w[wi + 1], bo);
    }
}

template <int Q>
static __device__ __forceinline__ void p35_dp4a_quad_step(
        const uint32_t (&w)[13], const uint16_t * __restrict__ s_lut_u16, const uint32_t (&xq)[16], int & acc_i) {
    const uint32_t bits26 = p35_extract_reg26<Q>(w);
    const uint32_t p01    = static_cast<uint32_t>(s_lut_u16[bits26 & 0x7FFu]);
    const uint32_t p23    = static_cast<uint32_t>(s_lut_u16[(bits26 >> 13) & 0x7FFu]);
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t s4     = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4   = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t w0123  = (p0123 ^ (add4 * 255u)) + add4;
    acc_i = ggml_cuda_dp4a(static_cast<int>(w0123), static_cast<int>(xq[Q]), acc_i);
}

template <size_t... Qs>
static __device__ __forceinline__ void p35_dp4a_quads(
        const uint32_t (&w)[13], const uint16_t * __restrict__ s_lut_u16, const uint32_t (&xq)[16], int & acc_i,
        std::index_sequence<Qs...>) {
    (p35_dp4a_quad_step<static_cast<int>(Qs)>(w, s_lut_u16, xq, acc_i), ...);
}

// unit layout (1,696 B): even unit = [208 words | 16 d], odd unit = [16 d | 208 words]
template <int PARITY>
static __device__ __forceinline__ void p35_unit_load(const uint8_t * __restrict__ unit_ptr, int h, int m, uint32_t (&w)[13], uint16_t & d_bits) {
    constexpr size_t d_off = PARITY == 0 ? 1664u : 0u;
    constexpr size_t w_off = PARITY == 0 ? 0u : 32u;
    d_bits = p35_ld_nc_na_u16(reinterpret_cast<const uint16_t *>(unit_ptr + d_off) + m);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + w_off) + h * (13 * 16) + m;
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = p35_ld_nc_na_u32(words_hm + i * 16);
    }
}

static __device__ __forceinline__ float p35_unit_dot(
        const uint32_t (&w)[13], const uint16_t d_bits, const uint16_t * __restrict__ s_lut_u16, const uint32_t (&xq)[16], float dx) {
    int acc_i = 0;
    p35_dp4a_quads(w, s_lut_u16, xq, acc_i, std::make_index_sequence<16>{});
    return __int2float_rn(acc_i) * (__half2float(__ushort_as_half(d_bits)) * dx);
}

template <int KW>
static __host__ __device__ constexpr int p35_minb() {
    if constexpr (KW == 3)  return 10;
    if constexpr (KW == 4)  return 8;
    if constexpr (KW == 5)  return 6;
    if constexpr (KW == 8)  return 4;
    if constexpr (KW == 9)  return 3;
    if constexpr (KW == 10) return 3;
    if constexpr (KW == 12) return 2;
    return 2;
}

// Base: k_ai65nl_t1_dp4a_full<KW, 256, 1>. Grid nslabs, block KW*32, smem 4096 + KW*256.
// PF = 1: the first unit (even half) of the warp's first rotation is prefetched; PF = 2: both units.
template <int KW, int PF>
static __global__ void __launch_bounds__(KW * 32, p35_minb<KW>()) k_p35_ai65pf_full(
        const uint8_t * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y, int K) {
    constexpr int UNIT_BYTES = 1696;
    constexpr int LUT_BYTES  = 4096;
    constexpr int RB         = 256;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const s_xq_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    const int slab  = static_cast<int>(blockIdx.x);
    const int n_rot = K >> 8;
    const uint8_t * const W_slab = W + static_cast<int64_t>(slab) * static_cast<int64_t>(K >> 7) * UNIT_BYTES;
    uint8_t * const s_xq_warp = s_xq_base + warp * RB;

    // first rotation of this warp: weights in flight before the LUT copy and the WHT
    uint32_t wa[13], wb[13];
    uint16_t da = 0, db = 0;
    const bool has0 = warp < n_rot;
    const uint8_t * const W_u0 = W_slab + static_cast<int64_t>(warp) * (2 * UNIT_BYTES);
    if (has0) {
        p35_unit_load<0>(W_u0, h, m, wa, da);
        if constexpr (PF == 2) {
            p35_unit_load<1>(W_u0 + UNIT_BYTES, h, m, wb, db);
        }
    }

    p35_load_slut<KW>(s_lut_u16, tid);

    float total = 0.0f;
    if (has0) {
        const float2 dxs = p35_inline_wht256_q8(X + static_cast<int64_t>(warp) * 256, s_xq_warp, lane);
        uint32_t xq[16];
        p35_load_xq64(s_xq_warp, h, xq);
        if constexpr (PF == 1) {
            p35_unit_load<1>(W_u0 + UNIT_BYTES, h, m, wb, db);
        }
        total += p35_unit_dot(wa, da, s_lut_u16, xq, dxs.x);
        p35_load_xq64(s_xq_warp + 128, h, xq);
        total += p35_unit_dot(wb, db, s_lut_u16, xq, dxs.y);
    }
    for (int b = warp + KW; b < n_rot; b += KW) {
        const float2 dxs = p35_inline_wht256_q8(X + static_cast<int64_t>(b) * 256, s_xq_warp, lane);
        uint32_t xq[16];
        uint32_t w[13];
        uint16_t d;
        const uint8_t * const W_u = W_slab + static_cast<int64_t>(b) * (2 * UNIT_BYTES);
        p35_load_xq64(s_xq_warp, h, xq);
        p35_unit_load<0>(W_u, h, m, w, d);
        total += p35_unit_dot(w, d, s_lut_u16, xq, dxs.x);
        p35_load_xq64(s_xq_warp + 128, h, xq);
        p35_unit_load<1>(W_u + UNIT_BYTES, h, m, w, d);
        total += p35_unit_dot(w, d, s_lut_u16, xq, dxs.y);
    }

    total += __shfl_xor_sync(0xffffffffu, total, 16);
    __syncthreads();

    float * const s_red = reinterpret_cast<float *>(smem);
    if (h == 0) {
        s_red[warp * 16 + m] = total;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_red[lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            sum += s_red[w * 16 + lane];
        }
        Y[slab * 16 + lane] = sum;
    }
}

template <int KW, int PF>
static void p35_launch_pf(const uint8_t * W, const float * X, float * Y, int nslabs, int K, cudaStream_t stream) {
    constexpr int smem_bytes = 4096 + KW * 256;
    static std::atomic<uint32_t> carve{0};   // per device bit, like ai65nl_t1_set_carveout_once
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t bit = 1u << (static_cast<unsigned>(dev) & 31u);
    if ((carve.load(std::memory_order_acquire) & bit) == 0u) {
        cudaFuncSetAttribute(reinterpret_cast<const void *>(k_p35_ai65pf_full<KW, PF>), cudaFuncAttributePreferredSharedMemoryCarveout,
                static_cast<int>(cudaSharedmemCarveoutMaxShared));
        cudaGetLastError();
        carve.fetch_or(bit, std::memory_order_release);
    }
    k_p35_ai65pf_full<KW, PF><<<nslabs, KW * 32, smem_bytes, stream>>>(W, X, Y, K);
}

template <int KW>
static void p35_launch(const uint8_t * W, const float * X, float * Y, int nslabs, int K, cudaStream_t stream) {
    if (p35_ai65pf_mode() == 2) {
        p35_launch_pf<KW, 2>(W, X, Y, nslabs, K, stream);
    } else {
        p35_launch_pf<KW, 1>(W, X, Y, nslabs, K, stream);
    }
}

bool ggml_cuda_p35_ai65pf_full(const uint8_t * W, const float * X, float * Y, int nslabs, int K, int kw, cudaStream_t stream) {
    if ((K & 255) != 0 || nslabs <= 0 || nslabs >= 2048) {
        return false;
    }
    switch (kw) {
        case 3:  p35_launch<3>(W, X, Y, nslabs, K, stream);  break;
        case 4:  p35_launch<4>(W, X, Y, nslabs, K, stream);  break;
        case 5:  p35_launch<5>(W, X, Y, nslabs, K, stream);  break;
        case 8:  p35_launch<8>(W, X, Y, nslabs, K, stream);  break;
        case 9:  p35_launch<9>(W, X, Y, nslabs, K, stream);  break;
        case 10: p35_launch<10>(W, X, Y, nslabs, K, stream); break;
        case 12: p35_launch<12>(W, X, Y, nslabs, K, stream); break;
        case 16: p35_launch<16>(W, X, Y, nslabs, K, stream); break;
        default: return false;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[P35-AI65PF] engaged: T=1 AI65NL dp4a full-slab with first-rotation weight prefetch (mode=%d, kw=%d, K=%d)\n", p35_ai65pf_mode(), kw, K);
    }
    return true;
}

#else

bool ggml_cuda_p35_ai65pf_full(const uint8_t *, const float *, float *, int, int, int, cudaStream_t) {
    return false;
}

#endif
