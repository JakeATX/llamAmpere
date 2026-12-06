// Opt-in runtime prefill fusion extensions (GGML_CUDA_AI_PREFILL_FUSE=1, default 0):
//   - Dead FP32 store skip diagnostics
//   - Fused GLU/SITU -> AI65NL S128 quantized activation (optional FP32 store)
//   - Fused RMSNorm(+ADD)*gamma -> AI65NL S128 quantized activation (optional mul_dst FP32 store)

#include "ai-prefill-fuse.cuh"
#include "ai-prefill-fuse-graph.h"
#include "ai4.cuh"
#include "unary.cuh"
#include "reduce_rows.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint64_t> g_ai_prefill_f32_skips{ 0 };
static std::atomic<uint64_t> g_ai_prefill_f32_pin_fb{ 0 };
static std::atomic<uint64_t> g_ai_prefill_f32_rejects[AI_F32_SKIP_REJ_COUNT] = {};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ float aipf_eval_glu_dev(
        int glu_kind, float gate, float up, const ink_situ_params & situ,
        float glu_limit, float oai_alpha, float oai_limit) {
    switch (glu_kind) {
        case PF_GLU_SITU:
            return ink_situ_elem(gate, up, situ);
        case PF_GLU_REGLU:
            return fmaxf(gate, 0.0f) * up;
        case PF_GLU_GEGLU:
            return ggml_cuda_op_gelu_single(gate) * up;
        case PF_GLU_SWIGLU:
            return ggml_cuda_op_silu_single(gate) * up;
        case PF_GLU_SWIGLU_OAI:
            return ggml_cuda_op_swiglu_oai_single(gate, up, oai_alpha, oai_limit);
        case PF_GLU_SWIGLU_CLAMP:
            return ggml_cuda_op_swiglu_clamp_single(gate, up, glu_limit);
        case PF_GLU_GEGLU_ERF: {
            const float SQRT_2_INV = 0.70710678118654752440084436210484f;
            return (0.5f * gate * (1.0f + erff(gate * SQRT_2_INV))) * up;
        }
        case PF_GLU_GEGLU_QUICK: {
            const float GELU_QUICK_COEF = -1.702f;
            return (gate * (1.0f / (1.0f + expf(GELU_QUICK_COEF * gate)))) * up;
        }
        default:
            return up;
    }
}

static __device__ __forceinline__ void aipf_load8(const float * p, float (&dst)[8]) {
    const float4 a = *(const float4 *) p;
    const float4 b = *(const float4 *) (p + 4);
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
}

static __device__ __forceinline__ void aipf_store8(float * yr, const float (&v)[8]) {
    *(float4 *) yr       = make_float4(v[0], v[1], v[2], v[3]);
    *(float4 *) (yr + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

static __device__ __forceinline__ uint32_t aipf_pack4_s8(const float (&v)[8], int q0, float inv_s) {
    uint32_t w = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int qi = __float2int_rn(v[q0 + b] * inv_s);
        qi = max(-127, min(127, qi));
        w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
    }
    return w;
}

// Bit-identical to k_ai65nl_act_s128_rot256 in ai65-coop128.cu:
// Warp holds 256 elements (8 per lane), applies sign_bits + 1/16 + H256 FWHT,
// then quantizes each 128-element half-warp independently into IMMA S128 layout.
static __device__ __forceinline__ void aipf_quantize_ai65_s128_rot256_regs(
        float (&v)[8], int blk, int8_t * __restrict__ Xq, float * __restrict__ Xs, int K, int tok) {
    const int lane  = threadIdx.x & 31;
    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (((sw >> (sbase + q)) & 1u) ? -nrm : nrm);
    }
    ai4_dev_fwht256(v);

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
        Xs[static_cast<int64_t>(tok) * (K >> 7) + u] = amax * (1.0f / 127.0f);
    }
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = aipf_pack4_s8(v, 0, inv_s);
    const uint32_t w1 = aipf_pack4_s8(v, 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + static_cast<int64_t>(tok) * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
}

// Bit-identical to k_ai65nl_act_s128_rot128 in ai65-coop128.cu:
// Half-warp (16 lanes) holds 128 elements (8 per lane), applies sign_bits + 1/sqrt(128) + H128 FWHT.
static __device__ __forceinline__ void aipf_quantize_ai65_s128_rot128_regs(
        float (&v)[8], bool live, int hl, int blk, int8_t * __restrict__ Xq, float * __restrict__ Xs, int K, int tok) {
    const uint32_t sw = ai4_dev_sign_bits[hl >> 2];
    const int sbase = (hl & 3) << 3;
    constexpr float nrm = 0.08838834764831845f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] *= (((sw >> (sbase + q)) & 1u) ? -nrm : nrm);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q]     = a + b;
                v[q + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
            v[q] = (hl & m) ? (o - v[q]) : (v[q] + o);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    if (!live) {
        return;
    }
    if (hl == 0) {
        Xs[static_cast<int64_t>(tok) * (K >> 7) + blk] = amax * (1.0f / 127.0f);
    }
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = aipf_pack4_s8(v, 0, inv_s);
    const uint32_t w1 = aipf_pack4_s8(v, 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + static_cast<int64_t>(tok) * K + blk * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
}

template <int XSH, bool WRITE_F32>
static __global__ void __launch_bounds__(128) k_ai_prefill_glu_ai65_s128(
        int glu_kind, const char * __restrict__ g, const char * __restrict__ u, float * __restrict__ out,
        int8_t * __restrict__ q, float * __restrict__ s,
        int K, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2,
        ink_situ_params situ, float glu_limit, float oai_alpha, float oai_limit) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if constexpr (XSH == 1) {
        const int blk = blockIdx.x * 4 + warp;
        if (blk * 256 >= K) {
            return;
        }
        for (int64_t tok = blockIdx.y; tok < rows; tok += gridDim.y) {
            const int64_t i1 = tok % ne1;
            const int64_t i2 = tok / ne1;
            const int64_t elem_off = static_cast<int64_t>(blk) * 256 + lane * 8;
            const float * gr = reinterpret_cast<const float *>(g + i2 * g_nb2 + i1 * g_nb1) + elem_off;
            const float * ur = reinterpret_cast<const float *>(u + i2 * u_nb2 + i1 * u_nb1) + elem_off;
            float gv[8], uv[8], v[8];
            aipf_load8(gr, gv);
            aipf_load8(ur, uv);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = aipf_eval_glu_dev(glu_kind, gv[e], uv[e], situ, glu_limit, oai_alpha, oai_limit);
            }
            if constexpr (WRITE_F32) {
                aipf_store8(out + tok * K + elem_off, v);
            }
            aipf_quantize_ai65_s128_rot256_regs(v, blk, q, s, K, static_cast<int>(tok));
        }
    } else {
        const int hl  = lane & 15;
        const int blk = (blockIdx.x * 4 + warp) * 2 + (lane >> 4);
        const bool live_blk = blk * 128 < K;
        for (int64_t tok = blockIdx.y; tok < rows; tok += gridDim.y) {
            float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (live_blk) {
                const int64_t i1 = tok % ne1;
                const int64_t i2 = tok / ne1;
                const int64_t elem_off = static_cast<int64_t>(blk) * 128 + hl * 8;
                const float * gr = reinterpret_cast<const float *>(g + i2 * g_nb2 + i1 * g_nb1) + elem_off;
                const float * ur = reinterpret_cast<const float *>(u + i2 * u_nb2 + i1 * u_nb1) + elem_off;
                float gv[8], uv[8];
                aipf_load8(gr, gv);
                aipf_load8(ur, uv);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    v[e] = aipf_eval_glu_dev(glu_kind, gv[e], uv[e], situ, glu_limit, oai_alpha, oai_limit);
                }
                if constexpr (WRITE_F32) {
                    aipf_store8(out + tok * K + elem_off, v);
                }
            }
            aipf_quantize_ai65_s128_rot128_regs(v, live_blk, hl, blk, q, s, K, static_cast<int>(tok));
        }
    }
}

template <int BS, int XSH, bool HAS_ADD, bool WRITE_F32>
static __global__ void __launch_bounds__(BS) k_ai_prefill_norm_ai65_s128(
        const float * __restrict__ x, const float * __restrict__ r, float * __restrict__ add_dst,
        const float * __restrict__ w, float * __restrict__ mul_dst,
        int8_t * __restrict__ q, float * __restrict__ s,
        int64_t n_rows, int K, float eps) {
    extern __shared__ __align__(16) float s_norm[];
    __shared__ float s_red[32];
    const int nwarps = BS / 32;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const float * x_row = x + row * K;
        const float * r_row = HAS_ADD ? (r + row * K) : nullptr;
        float * add_row     = HAS_ADD ? (add_dst + row * K) : nullptr;
        float * mul_row     = WRITE_F32 ? (mul_dst + row * K) : nullptr;

        float tmp = 0.0f;
        for (int col = threadIdx.x; col < K; col += BS) {
            const float xi = HAS_ADD ? (x_row[col] + r_row[col]) : x_row[col];
            if constexpr (HAS_ADD) {
                add_row[col] = xi;
            }
            s_norm[col] = xi;
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_red);
        const float sc = rsqrtf(tmp / static_cast<float>(K) + eps);
        __syncthreads();
        for (int col = threadIdx.x; col < K; col += BS) {
            const float val = __fmul_rn(__fmul_rn(sc, s_norm[col]), w[col]);
            s_norm[col] = val;
            if constexpr (WRITE_F32) {
                mul_row[col] = val;
            }
        }
        __syncthreads();

        if constexpr (XSH == 1) {
            const int nb = K >> 8;
            for (int blk = warp; blk < nb; blk += nwarps) {
                float v[8];
                aipf_load8(s_norm + blk * 256 + lane * 8, v);
                aipf_quantize_ai65_s128_rot256_regs(v, blk, q, s, K, static_cast<int>(row));
            }
        } else {
            const int nb = K >> 7;
            const int hl = lane & 15;
            const int hw = lane >> 4;
            for (int blk0 = warp * 2; blk0 < nb; blk0 += nwarps * 2) {
                const int blk = blk0 + hw;
                const bool live = blk < nb;
                float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (live) {
                    aipf_load8(s_norm + blk * 128 + hl * 8, v);
                }
                aipf_quantize_ai65_s128_rot128_regs(v, live, hl, blk, q, s, K, static_cast<int>(row));
            }
        }
        __syncthreads();
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_ai_prefill_fuse_on() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_AI_PREFILL_FUSE");
        const bool enabled = (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
        if (enabled) {
            std::atexit(ggml_cuda_ai_prefill_log_stats);
        }
        return enabled;
    }();
    return on;
}

uint64_t ggml_cuda_ai_prefill_f32_skip_count() {
    return g_ai_prefill_f32_skips.load(std::memory_order_relaxed);
}

void ggml_cuda_ai_prefill_f32_skip_reset() {
    g_ai_prefill_f32_skips.store(0, std::memory_order_relaxed);
    g_ai_prefill_f32_pin_fb.store(0, std::memory_order_relaxed);
    for (int i = 0; i < AI_F32_SKIP_REJ_COUNT; ++i) {
        g_ai_prefill_f32_rejects[i].store(0, std::memory_order_relaxed);
    }
}

void ggml_cuda_ai_prefill_f32_skip_note() {
    g_ai_prefill_f32_skips.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_ai_prefill_f32_reject_note(int reject_code) {
    if (reject_code > AI_F32_SKIP_OK && reject_code < AI_F32_SKIP_REJ_COUNT) {
        g_ai_prefill_f32_rejects[reject_code].fetch_add(1, std::memory_order_relaxed);
    }
}

void ggml_cuda_ai_prefill_f32_pin_fb_note() {
    g_ai_prefill_f32_pin_fb.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_ai_prefill_log_stats() {
    if (!ggml_cuda_ai_prefill_fuse_on()) {
        return;
    }
    static std::atomic<bool> logged{ false };
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t skips  = g_ai_prefill_f32_skips.load(std::memory_order_relaxed);
    const uint64_t pin_fb = g_ai_prefill_f32_pin_fb.load(std::memory_order_relaxed);
    uint64_t r[AI_F32_SKIP_REJ_COUNT] = {};
    uint64_t rej_tot = 0;
    for (int i = 1; i < AI_F32_SKIP_REJ_COUNT; ++i) {
        r[i] = g_ai_prefill_f32_rejects[i].load(std::memory_order_relaxed);
        rej_tot += r[i];
    }
    std::fprintf(stderr,
        "[ai-prefill-fuse] GGML_CUDA_AI_PREFILL_FUSE=1 skips=%llu candidates=%llu pin_fb=%llu "
        "rejects(eval_cb=%llu inv=%llu uc=%llu props=%llu reader=%llu nonguar=%llu ovw=%llu extslice=%llu sliceend=%llu midop=%llu look=%llu)\n",
        static_cast<unsigned long long>(skips),
        static_cast<unsigned long long>(skips + pin_fb + rej_tot),
        static_cast<unsigned long long>(pin_fb),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_EVAL_CB]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_INVALID]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_USE_COUNTS]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_PROD_PROPS]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_NON_MATCH_READER]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_CONSUMER_NOT_GUARANTEED]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_BUF_OVERWRITE]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_EXT_SLICE]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_SLICE_END]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_INTERVENING_OP]),
        static_cast<unsigned long long>(r[AI_F32_SKIP_REJ_LOOKAHEAD]));
}

void ggml_cuda_ai_prefill_launch_glu_ai65_s128(
        int glu_kind, const void * g, const void * u, float * out,
        int8_t * q, float * s, int K, int64_t rows, int64_t ne1,
        int64_t g_nb1, int64_t g_nb2, int64_t u_nb1, int64_t u_nb2,
        bool write_f32, const ink_situ_params & situ,
        float glu_limit, float oai_alpha, float oai_limit, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int xsh = ((K & 255) == 0) ? 1 : 0;
    const unsigned gx = xsh ? static_cast<unsigned>(((K / 256) + 3) / 4)
                            : static_cast<unsigned>(((K / 128) + 7) / 8);
    const unsigned gy = static_cast<unsigned>(std::min<int64_t>(rows, 65535));
    const dim3 grid(gx, gy, 1);
    const char * gc = static_cast<const char *>(g);
    const char * uc = static_cast<const char *>(u);
    if (xsh) {
        if (write_f32) {
            k_ai_prefill_glu_ai65_s128<1, true ><<<grid, 128, 0, stream>>>(
                glu_kind, gc, uc, out, q, s, K, rows, ne1, g_nb1, g_nb2, u_nb1, u_nb2, situ, glu_limit, oai_alpha, oai_limit);
        } else {
            k_ai_prefill_glu_ai65_s128<1, false><<<grid, 128, 0, stream>>>(
                glu_kind, gc, uc, out, q, s, K, rows, ne1, g_nb1, g_nb2, u_nb1, u_nb2, situ, glu_limit, oai_alpha, oai_limit);
        }
    } else {
        if (write_f32) {
            k_ai_prefill_glu_ai65_s128<0, true ><<<grid, 128, 0, stream>>>(
                glu_kind, gc, uc, out, q, s, K, rows, ne1, g_nb1, g_nb2, u_nb1, u_nb2, situ, glu_limit, oai_alpha, oai_limit);
        } else {
            k_ai_prefill_glu_ai65_s128<0, false><<<grid, 128, 0, stream>>>(
                glu_kind, gc, uc, out, q, s, K, rows, ne1, g_nb1, g_nb2, u_nb1, u_nb2, situ, glu_limit, oai_alpha, oai_limit);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(glu_kind, g, u, out, q, s, K, rows, ne1, g_nb1, g_nb2, u_nb1, u_nb2,
        write_f32, situ, glu_limit, oai_alpha, oai_limit, stream);
    GGML_ABORT("ai-prefill-fuse AI65NL S128 kernel is NVIDIA CUDA only");
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int BS, int XSH, bool HAS_ADD, bool WRITE_F32>
static void aipf_launch_norm_ai65_one(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps,
        unsigned grid, size_t smem, cudaStream_t stream) {
    if (smem > 48u * 1024u) {
        CUDA_CHECK(cudaFuncSetAttribute(k_ai_prefill_norm_ai65_s128<BS, XSH, HAS_ADD, WRITE_F32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    }
    k_ai_prefill_norm_ai65_s128<BS, XSH, HAS_ADD, WRITE_F32><<<grid, BS, smem, stream>>>(
        x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps);
}

template <int BS, int XSH, bool HAS_ADD>
static void aipf_launch_norm_ai65_wf(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps,
        bool write_f32, unsigned grid, size_t smem, cudaStream_t stream) {
    if (write_f32) {
        aipf_launch_norm_ai65_one<BS, XSH, HAS_ADD, true >(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, grid, smem, stream);
    } else {
        aipf_launch_norm_ai65_one<BS, XSH, HAS_ADD, false>(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, grid, smem, stream);
    }
}

template <int BS>
static void aipf_launch_norm_ai65_bs(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps,
        int xsh, bool has_add, bool write_f32, unsigned grid, size_t smem, cudaStream_t stream) {
    if (xsh) {
        if (has_add) aipf_launch_norm_ai65_wf<BS, 1, true >(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, write_f32, grid, smem, stream);
        else         aipf_launch_norm_ai65_wf<BS, 1, false>(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, write_f32, grid, smem, stream);
    } else {
        if (has_add) aipf_launch_norm_ai65_wf<BS, 0, true >(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, write_f32, grid, smem, stream);
        else         aipf_launch_norm_ai65_wf<BS, 0, false>(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, write_f32, grid, smem, stream);
    }
}
#endif

void ggml_cuda_ai_prefill_launch_norm_ai65_s128(
        const float * x, const float * r, float * add_dst, const float * w, float * mul_dst,
        int8_t * q, float * s, int64_t n_rows, int K, float eps,
        bool write_f32, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int xsh = ((K & 255) == 0) ? 1 : 0;
    const size_t smem = static_cast<size_t>(K) * sizeof(float);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(n_rows, 65535));
    const bool has_add = (r != nullptr);
    if (K < 1024) {
        aipf_launch_norm_ai65_bs< 256>(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, xsh, has_add, write_f32, grid, smem, stream);
    } else {
        aipf_launch_norm_ai65_bs<1024>(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, xsh, has_add, write_f32, grid, smem, stream);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(x, r, add_dst, w, mul_dst, q, s, n_rows, K, eps, write_f32, stream);
    GGML_ABORT("ai-prefill-fuse AI65NL S128 kernel is NVIDIA CUDA only");
#endif
}
