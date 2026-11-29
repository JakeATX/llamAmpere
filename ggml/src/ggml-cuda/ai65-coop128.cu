#include "common.cuh"
#include "ai65-coop128.cuh"
#include "ai65a16.cuh"
#include "ai4.cuh"
#include "ai4-kern.cuh"
#include "../ggml-ai65nl.h"
#include "../ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

// AI6.5NL (GGML_TYPE_AI65NL) Ampere SM 8.0+ Tensor-Core kernels:
//   1. A8_H_s128 activation prep (WHT rotate + per-128 INT8 in BK=128 IMMA order)
//   2. k_ai65nl_mmv (T=2..8 dense & MoE ID, plus T=9..32 dense mmv_cg via CG=2..4)
//   3. gemm_s8_ai65nl_v2 (BM=128, BN=64/128, BK=128, M_SLABS=8, N_WARPS=1, 64 IMMAs/chunk)
//   4. Zero-SMEM-bank-conflict decoders: LUT_MODE=0 (SHFL.IDX) / 1 (__ldg 4 KB L1) / 2 (SMEM)
//   5. Clean CUDA reconstruct + cuBLAS reference fallback (GGML_CUDA_AI65NL=0 / pre-Ampere)

// [0]=dense gemm, [1]=id gemm, [2]=ref, [3]=dense mmv/mmv_cg, [4]=id mmv
static std::atomic<uint64_t> g_ai65_coop_fires[5] = { {0}, {0}, {0}, {0}, {0} };

uint64_t ggml_cuda_ai65_coop128_fire_count(int which) {
    if (which >= 0 && which < 5) {
        return g_ai65_coop_fires[which].load(std::memory_order_relaxed);
    }
    return g_ai65_coop_fires[0].load(std::memory_order_relaxed) +
           g_ai65_coop_fires[1].load(std::memory_order_relaxed) +
           g_ai65_coop_fires[3].load(std::memory_order_relaxed) +
           g_ai65_coop_fires[4].load(std::memory_order_relaxed);
}

void ggml_cuda_ai65_coop128_fire_reset(void) {
    for (int i = 0; i < 5; ++i) {
        g_ai65_coop_fires[i].store(0, std::memory_order_relaxed);
    }
}

void * ggml_cuda_ai65nl_backend_stream(ggml_backend_t backend) {
    if (backend == nullptr || backend->context == nullptr) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    return static_cast<void *>(ctx->stream());
}

static int ai65nl_coop_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

static bool ai65nl_coop_master_on() {
    static const bool on = ai65nl_coop_env_int("GGML_CUDA_AI65NL", 1) != 0;
    return on;
}

static bool ai65nl_coop_prefill_on() {
    static const bool on = ai65nl_coop_env_int("GGML_CUDA_AI65NL_PREFILL", 1) != 0;
    return on;
}

static bool ai65nl_mmv_few_on() {
    static const bool on = ai65nl_coop_env_int("GGML_CUDA_AI65NL_MMV_FEW", 1) != 0;
    return on;
}

static int ai65nl_mmv_dense_max_t() {
    static const int v = std::max(0, std::min(128, ai65nl_coop_env_int("GGML_CUDA_AI65NL_MMV_MAXT", 32)));
    return v;
}

static int ai65nl_coop_bn_override() {
    static const int v = ai65nl_coop_env_int("GGML_CUDA_AI65NL_BN", 0);
    return v;
}

static int ai65nl_coop_stages_override() {
    static const int v = ai65nl_coop_env_int("GGML_CUDA_AI65NL_STAGES", 0);
    return v;
}

static bool ai65nl_coop_bm32_on() {
    static const bool on = ai65nl_coop_env_int("GGML_CUDA_AI65NL_BM32", 1) != 0;
    return on;
}

static bool ai65nl_coop_bm64_on() {
    static const bool on = ai65nl_coop_env_int("GGML_CUDA_AI65NL_BM64", 1) != 0;
    return on;
}

// 0 = in-register div45 + SHFL.IDX (0 SMEM, 0 L1, 0 bank conflicts)
// 1 = read-only L1/TEX __ldg (0 SMEM, 4 KB L1, lowest insn count — default)
// 2 = legacy 4 KB SMEM LUT (A/B comparison only)
static int ai65nl_coop_lut_mode() {
    static const int v = std::max(0, std::min(2, ai65nl_coop_env_int("GGML_CUDA_AI65NL_LUT_MODE", 1)));
    return v;
}

bool ggml_cuda_ai65nl_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a->type != GGML_TYPE_AI65NL) {
        return false;
    }
    const bool a_rows_dense = a->nb[0] == ggml_type_size(a->type) &&
                              a->nb[1] == ggml_row_size(a->type, a->ne[0]) &&
                              a->nb[2] >= a->nb[1] * a->ne[1] &&
                              (a->nb[2] % 16) == 0 &&
                              a->nb[3] == a->nb[2] * a->ne[2];
    const bool a_ok = (op->op == GGML_OP_MUL_MAT_ID) ? a_rows_dense : ggml_is_contiguous(a);
    if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            (a->ne[0] % 128) != 0 || (a->ne[1] % 16) != 0 || a->ne[3] != 1 ||
            !a_ok || !ggml_is_contiguous(b) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] == 1;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids->type == GGML_TYPE_I32 &&
               ids->nb[0] == sizeof(int32_t) &&
               a->ne[2] <= ai4k::IDS_MAX_EXPERT &&
               ids->ne[0] > 0 &&
               b->ne[2] == ids->ne[1] &&
               (b->ne[1] == 1 || b->ne[1] == ids->ne[0]) &&
               b->ne[3] == 1;
    }
    return false;
}

bool ggml_cuda_ai65nl_id_needs_sync(int cc, const ggml_tensor * dst) {
    (void) dst;
    if (!ai65nl_coop_master_on() || !ai65nl_coop_prefill_on()) {
        return true;
    }
    return !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE;
}

// -----------------------------------------------------------------------------
// Static device LUTs (4 KB pair LUT + 64-byte warp-shuffle magnitude table)
// -----------------------------------------------------------------------------

static __device__ __align__(16) const uint16_t d_ai65_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

// Lane l holds byte 0 = MAG45[l], byte 1 = [MAG45[32..44], BONUS11[0..10], 127 x 8].
static __device__ __align__(16) const uint16_t d_ai65_rmag_s8[32] = {
    (uint16_t)(  1u | ( 70u << 8)), (uint16_t)(  3u | ( 73u << 8)),
    (uint16_t)(  5u | ( 76u << 8)), (uint16_t)(  7u | ( 79u << 8)),
    (uint16_t)(  8u | ( 82u << 8)), (uint16_t)( 10u | ( 86u << 8)),
    (uint16_t)( 12u | ( 90u << 8)), (uint16_t)( 14u | ( 94u << 8)),
    (uint16_t)( 16u | ( 98u << 8)), (uint16_t)( 18u | (103u << 8)),
    (uint16_t)( 20u | (108u << 8)), (uint16_t)( 22u | (114u << 8)),
    (uint16_t)( 24u | (121u << 8)), (uint16_t)( 26u | (  4u << 8)),
    (uint16_t)( 28u | ( 11u << 8)), (uint16_t)( 30u | ( 19u << 8)),
    (uint16_t)( 32u | ( 27u << 8)), (uint16_t)( 34u | ( 35u << 8)),
    (uint16_t)( 36u | ( 43u << 8)), (uint16_t)( 38u | ( 55u << 8)),
    (uint16_t)( 40u | ( 62u << 8)), (uint16_t)( 42u | ( 75u << 8)),
    (uint16_t)( 44u | ( 88u << 8)), (uint16_t)( 47u | (105u << 8)),
    (uint16_t)( 49u | (127u << 8)), (uint16_t)( 51u | (127u << 8)),
    (uint16_t)( 54u | (127u << 8)), (uint16_t)( 56u | (127u << 8)),
    (uint16_t)( 59u | (127u << 8)), (uint16_t)( 61u | (127u << 8)),
    (uint16_t)( 64u | (127u << 8)), (uint16_t)( 67u | (127u << 8)),
};

// -----------------------------------------------------------------------------
// Reference GPU dequantize/reconstruct kernel (for GGML_CUDA_AI65NL=0 / pre-Ampere)
// -----------------------------------------------------------------------------

// Exact branchless FP32 conversion of 4-bit unsigned v4 in {0..15} -> float(v4 + 1) in {1.0f..16.0f} (0 I2F!).
static __device__ __forceinline__ float ai65_u4_p1_to_f(uint32_t v4) {
    return __uint_as_float(0x4B000001u + v4) - 8388608.0f;
}

template <int RB, bool UNROT>
static __global__ void __launch_bounds__(512) k_ai65nl_reconstruct(
        const uint8_t * __restrict__ src,
        float         * __restrict__ W,
        const int64_t K) {
    constexpr int UNIT_BYTES = 1728;
    const int r = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int64_t nu = K / 128;
    const int64_t u  = static_cast<int64_t>(blockIdx.x) * 2 + (l >> 4);
    const bool live  = u < nu;

    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        const uint8_t * unit = src + (static_cast<int64_t>(blockIdx.y) * nu + u) * UNIT_BYTES;
        const int col_grp = (l & 15);
        const int sub_j   = col_grp >> 2; // 0..3 (32-weight sub-block)
        const uint32_t ds = reinterpret_cast<const uint32_t *>(unit)[r];
        const float d_top = __half2float(__ushort_as_half(static_cast<uint16_t>(ds)));
        const float d     = d_top * (ai65_u4_p1_to_f((ds >> (16 + sub_j * 4)) & 0xFu) * 0.0625f);
        const int h       = col_grp >> 3;
        const int p_base  = (col_grp & 7) * 4;
        const uint32_t * words_hr = reinterpret_cast<const uint32_t *>(unit + 64) + h * (13 * 16) + r;

#pragma unroll
        for (int pair_off = 0; pair_off < 4; ++pair_off) {
            const int p   = p_base + pair_off;
            const int bit = p * 13;
            const int wi  = bit >> 5;
            const int bo  = bit & 31;
            const uint32_t w0 = words_hr[wi * 16];
            uint32_t code;
            if (bo <= 19) {
                code = (w0 >> bo) & 0x1FFFu;
            } else {
                const uint32_t w1 = words_hr[(wi + 1) * 16];
                code = ((w0 >> bo) | (w1 << (32 - bo))) & 0x1FFFu;
            }
            const uint16_t lut = __ldg(d_ai65_pair_lut_u16 + (code & 0x7FFu));
            const int m0 = static_cast<int>(lut & 0xFFu);
            const int m1 = static_cast<int>(lut >> 8);
            const int s0 = (code & (1u << 11)) ? -1 : 1;
            const int s1 = (code & (1u << 12)) ? -1 : 1;
            v[pair_off * 2 + 0] = d * static_cast<float>(s0 * m0);
            v[pair_off * 2 + 1] = d * static_cast<float>(s1 * m1);
        }
    }

    if constexpr (UNROT) {
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if ((q & h) == 0) {
                    const float a = v[q], b = v[q + h];
                    v[q] = a + b;
                    v[q + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int m = 1; m < RB / 8; m <<= 1) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float o = __shfl_xor_sync(0xffffffffu, v[q], m);
                v[q] = (l & m) ? (o - v[q]) : (v[q] + o);
            }
        }
    }

    if (!live) {
        return;
    }

    constexpr float nrm = (RB == 256) ? (1.0f / 16.0f) : 0.08838834764831845f;
    float * out = W + (static_cast<int64_t>(blockIdx.y) * 16 + r) * K + u * 128 + (l & 15) * 8;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float s = UNROT ? (ai4_dev_sign_neg((l * 8 + q) % RB) ? -nrm : nrm) : 1.0f;
        out[q] = v[q] * s;
    }
}

void ggml_cuda_ai65nl_reconstruct(
        const void * src, float * W, int64_t K, int64_t M, bool unrot, cudaStream_t stream) {
    if (M <= 0 || K <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((K / 128 + 1) / 2), static_cast<unsigned>(M / 16));
    if ((K % 256) == 0) {
        if (unrot) k_ai65nl_reconstruct<256, true ><<<grid, 512, 0, stream>>>(reinterpret_cast<const uint8_t *>(src), W, K);
        else       k_ai65nl_reconstruct<256, false><<<grid, 512, 0, stream>>>(reinterpret_cast<const uint8_t *>(src), W, K);
    } else {
        if (unrot) k_ai65nl_reconstruct<128, true ><<<grid, 512, 0, stream>>>(reinterpret_cast<const uint8_t *>(src), W, K);
        else       k_ai65nl_reconstruct<128, false><<<grid, 512, 0, stream>>>(reinterpret_cast<const uint8_t *>(src), W, K);
    }
}

static int64_t ai65nl_ref_slab_rows(int64_t M, int64_t K) {
    constexpr int64_t cap = 256LL << 20;
    const int64_t grid_max = 65535LL * 16;
    if (K <= 0) {
        return std::min(M, grid_max);
    }
    int64_t rows = (cap / (K * static_cast<int64_t>(sizeof(float)))) / 16 * 16;
    rows = std::max<int64_t>(16, rows);
    return std::min(rows, std::min(M, grid_max));
}

static void ai65nl_ref_gemm(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
        const float * X, float * Y, int64_t M, int64_t T, int64_t K) {
    if (M == 0 || T == 0) {
        return;
    }
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    const int64_t rows = ai65nl_ref_slab_rows(M, K);
    ggml_cuda_pool_alloc<float> w(ctx.pool(id), static_cast<size_t>(rows) * K);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    const int64_t row_bytes = static_cast<int64_t>(ggml_row_size(src0->type, K));
    const uint8_t * base = reinterpret_cast<const uint8_t *>(src0->data);

    for (int64_t m0 = 0; m0 < M;) {
        const int64_t mm = std::min(rows, M - m0);
        ggml_cuda_ai65nl_reconstruct(base + static_cast<size_t>(m0 * row_bytes), w.get(), K, mm, true, stream);
        CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                 static_cast<int>(mm), static_cast<int>(T), static_cast<int>(K),
                                 &alpha, w.get(), static_cast<int>(K),
                                         X,       static_cast<int>(K),
                                 &beta,  Y + m0,  static_cast<int>(M)));
        m0 += mm;
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65_coop_fires[2].fetch_add(1, std::memory_order_relaxed);
}

static __global__ void __launch_bounds__(256) k_ai65nl_zero_skipped(
        const char * __restrict__ ids, int64_t nb0, int64_t nb1,
        int n_used, int n_expert, int M, float * __restrict__ Y) {
    const int t = blockIdx.x;
    for (int u = 0; u < n_used; ++u) {
        const int e = *reinterpret_cast<const int32_t *>(ids + u * nb0 + t * nb1);
        if (e >= 0 && e < n_expert) {
            continue;
        }
        float * y = Y + (static_cast<int64_t>(t) * n_used + u) * M;
        for (int i = threadIdx.x; i < M; i += blockDim.x) {
            y[i] = 0.0f;
        }
    }
}

static void ai65nl_zero_skipped(
        const ggml_tensor * ids, int n_used, int n_tok, int n_expert, int M, float * Y, cudaStream_t stream) {
    for (int t0 = 0; t0 < n_tok; t0 += 65535) {
        const int nt = std::min(65535, n_tok - t0);
        k_ai65nl_zero_skipped<<<nt, 256, 0, stream>>>(
            reinterpret_cast<const char *>(ids->data) + static_cast<int64_t>(t0) * ids->nb[1],
            ids->nb[0], ids->nb[1], n_used, n_expert, M,
            Y + static_cast<int64_t>(t0) * n_used * M);
    }
}

static void ai65nl_ref_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * y_into) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int K        = static_cast<int>(src0->ne[0]);
    const int M        = static_cast<int>(src0->ne[1]);
    const int n_expert = static_cast<int>(src0->ne[2]);
    const int ne11     = static_cast<int>(src1->ne[1]);
    const int n_used   = static_cast<int>(ids->ne[0]);
    const int n_tok    = static_cast<int>(ids->ne[1]);
    const int64_t n_pairs = static_cast<int64_t>(n_used) * n_tok;
    cudaStream_t stream = ctx.stream();
    float * const y_out = y_into ? y_into : reinterpret_cast<float *>(dst->data);

    if (!y_into) {
        ai65nl_zero_skipped(ids, n_used, n_tok, n_expert, M, y_out, stream);
    }

    std::vector<int32_t> h(static_cast<size_t>(n_pairs));
    CUDA_CHECK(cudaMemcpy2DAsync(h.data(), n_used * sizeof(int32_t), ids->data, ids->nb[1],
                                 n_used * sizeof(int32_t), n_tok, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    ggml_cuda_pool_alloc<float> w(ctx.pool(), static_cast<size_t>(M) * K);
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int e = 0; e < n_expert; ++e) {
        bool used = false;
        for (int64_t p = 0; p < n_pairs && !used; ++p) {
            used = (h[static_cast<size_t>(p)] == e);
        }
        if (!used) {
            continue;
        }
        ggml_cuda_ai65nl_reconstruct(
            reinterpret_cast<const uint8_t *>(src0->data) + static_cast<int64_t>(e) * src0->nb[2],
            w.get(), K, M, true, stream);
        for (int64_t p = 0; p < n_pairs; ++p) {
            if (h[static_cast<size_t>(p)] != e) {
                continue;
            }
            const int u = static_cast<int>(p % n_used);
            const int t = static_cast<int>(p / n_used);
            const float * x = reinterpret_cast<const float *>(src1->data) +
                              (static_cast<int64_t>(t) * ne11 + (u % ne11)) * K;
            float * y = y_out + (static_cast<int64_t>(t) * n_used + u) * M;
            CUBLAS_CHECK(cublasSgemv(ctx.cublas_handle(), CUBLAS_OP_T, K, M, &alpha, w.get(), K, x, 1, &beta, y, 1));
        }
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai65_coop_fires[2].fetch_add(1, std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// -----------------------------------------------------------------------------
// A8_H_s128 Activation Prep Kernel (WHT rotate + per-128 INT8 in BK=128 IMMA order)
// Layout per (tok, unit u) = 128 B = 4 x (uint4 v0, uint4 v1) indexed by t = 0..3:
//   v0 = { b0(j=0), b1(j=0), b0(j=1), b1(j=1) }
//   v1 = { b0(j=2), b1(j=2), b0(j=3), b1(j=3) }
// Xs[tok * (K/128) + u] = amax_128 / 127.0f (50.4-50.6 dB actSQNR after WHT!)
// -----------------------------------------------------------------------------

static __device__ __forceinline__ float4 ai65c_load_f4(const float * p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai65nl_act_s128_rot256(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xs,
        int K,
        int T) {
    const int nblocks = K >> 8;
    const int tid = threadIdx.x;
    const int warp_in_cta = tid >> 5;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * (blockDim.x >> 5) + warp_in_cta;
    if (g_warp >= T * nblocks) {
        return;
    }
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t x_base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 256 + lane * 8;

    const float4 f0 = ai65c_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = ai65c_load_f4(X + x_base + 4, ALIGNED16);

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

    // Half-warp (16 lanes = 128 elements) amax reduction: lanes 0..15 and 16..31 independently.
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    const int hl  = lane & 15;
    const int u   = blk * 2 + (lane >> 4);
    if (hl == 0) {
        // Fold 1/16 sub-scale divisor into Xs at 0 extra instructions: 1/(127*16) = 1/2032.
        Xs[static_cast<int64_t>(tok) * (K >> 7) + u] = amax * (1.0f / 2032.0f);
    }

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto pack4 = [&](int q0) -> uint32_t {
        uint32_t w = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int qi = __float2int_rn(v[q0 + b] * inv_s);
            qi = max(-127, min(127, qi));
            w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
        }
        return w;
    };
    const uint32_t w0 = pack4(0);
    const uint32_t w1 = pack4(4);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + static_cast<int64_t>(tok) * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai65nl_act_s128_rot128(
        const float * __restrict__ X,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xs,
        int K,
        int T) {
    const int nblocks = K >> 7;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int g_hw = blockIdx.x * (blockDim.x >> 4) + hw;
    if (g_hw >= T * nblocks) {
        return;
    }
    const int tok = g_hw / nblocks;
    const int blk = g_hw - tok * nblocks;
    const int64_t x_base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 128 + hl * 8;

    const float4 f0 = ai65c_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = ai65c_load_f4(X + x_base + 4, ALIGNED16);

    const uint32_t sw = ai4_dev_sign_bits[hl >> 2];
    const int sbase = (hl & 3) << 3;
    constexpr float nrm = 0.08838834764831845f;

    float v[8];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sbase + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sbase + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sbase + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sbase + 7)) & 1u) ? -nrm : nrm);

#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if ((q & h) == 0) {
                const float a = v[q], b = v[q + h];
                v[q] = a + b;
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

    if (hl == 0) {
        // Fold 1/16 sub-scale divisor into Xs at 0 extra instructions: 1/(127*16) = 1/2032.
        Xs[static_cast<int64_t>(tok) * nblocks + blk] = amax * (1.0f / 2032.0f);
    }

    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto pack4 = [&](int q0) -> uint32_t {
        uint32_t w = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int qi = __float2int_rn(v[q0 + b] * inv_s);
            qi = max(-127, min(127, qi));
            w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
        }
        return w;
    };
    const uint32_t w0 = pack4(0);
    const uint32_t w1 = pack4(4);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    const int t1 = t0 + 1;

    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + static_cast<int64_t>(tok) * K + blk * 128);
    out_u32[t0 * 8 + j * 2 + h] = w0;
    out_u32[t1 * 8 + j * 2 + h] = w1;
}

static void launch_ai65nl_act_s128(
        const float * X, int8_t * Xq, float * Xs, int K, int T, cudaStream_t stream) {
    if (T <= 0 || K <= 0) {
        return;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    if ((K & 255) == 0) {
        const int tot_warps = T * (K >> 8);
        const int nthr   = (tot_warps <= 82) ? 32 : 256;
        const int w_cta  = nthr >> 5;
        const int blocks = (tot_warps + w_cta - 1) / w_cta;
        if (aligned16) k_ai65nl_act_s128_rot256<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        else           k_ai65nl_act_s128_rot256<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
    } else {
        const int tot_hw = T * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int hw_cta = nthr >> 4;
        const int blocks = (tot_hw + hw_cta - 1) / hw_cta;
        if (aligned16) k_ai65nl_act_s128_rot128<true ><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
        else           k_ai65nl_act_s128_rot128<false><<<blocks, nthr, 0, stream>>>(X, Xq, Xs, K, T);
    }
}

// -----------------------------------------------------------------------------
// Shared AI6.5NL INT8 fragment decoder + IMMA.16832.S8.S8 helpers
// -----------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t ai65_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask4 = add4 * 255u;
    return (p0123 ^ mask4) + add4;
}

template <int LUT_MODE>
static __device__ __forceinline__ uint32_t ai65_decode_2pairs(
        const uint32_t * __restrict__ sw,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        int idx0,
        int idx1,
        int bo) {
    const uint32_t w0 = sw[idx0];
    const uint32_t w1 = sw[idx1];
    const uint32_t bits26 = __funnelshift_r(w0, w1, bo);
    const uint32_t u0 = bits26 & 0x7FFu;
    const uint32_t u1 = (bits26 >> 13) & 0x7FFu;

    uint32_t p0123;
    if constexpr (LUT_MODE == 0) {
        // Zero-SMEM, zero-L1 in-register div45 + SHFL.IDX (0 bank conflicts ever)
        const uint32_t q0 = (u0 * 1457u) >> 16;
        const uint32_t r0 = u0 - q0 * 45u;
        const uint32_t q1 = (u1 * 1457u) >> 16;
        const uint32_t r1 = u1 - q1 * 45u;
        uint32_t i0 = r0, i1 = q0, i2 = r1, i3 = q1;
        if (__any_sync(0xffffffffu, (q0 == 45u) | (q1 == 45u))) {
            if (q0 == 45u) {
                i0 = ((r0 < 11u) | (r0 == 22u)) ? 56u : (34u + r0);
                i1 = (r0 < 11u) ? (45u + r0) : 56u;
            }
            if (q1 == 45u) {
                i2 = ((r1 < 11u) | (r1 == 22u)) ? 56u : (34u + r1);
                i3 = (r1 < 11u) ? (45u + r1) : 56u;
            }
        }
        const uint32_t m0 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i0)) >> ((i0 >> 2) & 8u);
        const uint32_t m1 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i1)) >> ((i1 >> 2) & 8u);
        const uint32_t m2 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i2)) >> ((i2 >> 2) & 8u);
        const uint32_t m3 = __shfl_sync(0xffffffffu, r_mag, static_cast<int>(i3)) >> ((i3 >> 2) & 8u);
        const uint32_t p01 = __byte_perm(m0, m1, 0x0040u);
        const uint32_t p23 = __byte_perm(m2, m3, 0x0040u);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else if constexpr (LUT_MODE == 1) {
        // Zero-SMEM 4 KB read-only L1/TEX __ldg (0 SMEM bank conflicts, 2 insns/4w)
        const uint32_t p01 = static_cast<uint32_t>(__ldg(d_ai65_pair_lut_u16 + u0));
        const uint32_t p23 = static_cast<uint32_t>(__ldg(d_ai65_pair_lut_u16 + u1));
        p0123 = __byte_perm(p01, p23, 0x5410u);
    } else {
        // Legacy SMEM LUT (A/B comparison only)
        const uint32_t p01 = static_cast<uint32_t>(s_lut[u0]);
        const uint32_t p23 = static_cast<uint32_t>(s_lut[u1]);
        p0123 = __byte_perm(p01, p23, 0x5410u);
    }
    return ai65_apply_sign_4x_s8(p0123, bits26);
}

struct ai65_j_offs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ ai65_j_offs ai65_make_j_offs(int jh, int g, int t) {
    const int p0   = jh * 16 + 2 * t;
    const int p2   = p0 + 8;
    const int bit0 = p0 * 13;
    const int wi0  = bit0 >> 5;
    const int bo0  = bit0 & 31;
    const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
    const int bit2 = p2 * 13;
    const int wi2  = bit2 >> 5;
    const int bo2  = bit2 & 31;
    const int wi3  = (wi2 < 12) ? (wi2 + 1) : 12;
    return { wi0 * 16 + g, wi1 * 16 + g, bo0, wi2 * 16 + g, wi3 * 16 + g, bo2 };
}

template <int LUT_MODE>
static __device__ __forceinline__ void ai65_decode_a_frag(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        uint32_t r_mag,
        const ai65_j_offs & jo,
        uint32_t (&a)[4]) {
    a[0] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = ai65_decode_2pairs<LUT_MODE>(sw_half, s_lut, r_mag, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

// First IMMA (j=0) initializes C to MAGIC_I2F (0x4B400000); j=1,2,3 accumulate directly in INT32.
// Max |K=128 dot| = 128 * 127 * 127 = 2,064,512 < 2^22 = 4,194,304 -> 100% bit-exact float conversion!
static __device__ __forceinline__ void ai65_mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
#ifdef RQ4_PRE_AMPERE
    __trap(); (void) d; (void) a; (void) b0; (void) b1; (void) magic;
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
#endif
}

// -----------------------------------------------------------------------------
// Few-token Tensor-Core MMV / MMV_CG kernel (T=2..8 dense & MoE ID, T=9..32 dense)
// Block = 1 slab (16 rows), WARPS=3 or 4 split K units (128 K each), 2-stage per-warp
// cp.async.cg weight ring, XREG=true (__ldg uint4 B-fragments + __ldg Xs), 0 SMEM LUT.
// -----------------------------------------------------------------------------

template <int WARPS, int CG, bool ID, int LUT_MODE>
static __global__ void __launch_bounds__(WARPS * 32) k_ai65nl_mmv(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int N,
        int K,
        const ai4k::idmap idm) {
    static_assert(!ID || CG == 1, "mmv ID uses CG=1 (bn=8)");
    constexpr int UNIT_BYTES = 1728;
    constexpr int LUT_BYTES  = (LUT_MODE == 2) ? 4096 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int * prow = nullptr;
    const int * pcol = nullptr;
    if constexpr (ID) {
        if (static_cast<int>(blockIdx.y) >= idm.hdr[1]) {
            return;
        }
        const int a  = idm.tiles[2 * blockIdx.y];
        const int o  = idm.off[a] + idm.tiles[2 * blockIdx.y + 1];
        N    = min(8, idm.off[a + 1] - o);
        W   += static_cast<int64_t>(idm.exps[a]) * idm.nb02;
        prow = idm.rows + o;
        pcol = idm.cols + o;
    }

    const uint32_t r_mag = (LUT_MODE == 0) ? static_cast<uint32_t>(__ldg(d_ai65_rmag_s8 + lane)) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 256; i += WARPS * 32) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_u16)[i];
        }
        __syncthreads();
    }

    const int slab = blockIdx.x;
    const int nk   = K >> 7;
    const uint8_t * const W_slab = W + static_cast<int64_t>(slab) * nk * UNIT_BYTES;
    const int col_base = (ID || CG <= 4) ? 0 : (static_cast<int>(blockIdx.y) * (CG * 8));

    auto xrow = [&](int c) -> int64_t {
        if constexpr (ID) {
            return static_cast<int64_t>(prow[c]);
        } else {
            return static_cast<int64_t>(c);
        }
    };

    constexpr bool CACHE_PTRS = (CG <= 4);
    const int8_t * xr[CACHE_PTRS ? CG : 1];
    const float  * xs_p0[CACHE_PTRS ? CG : 1];
    const float  * xs_p1[CACHE_PTRS ? CG : 1];
    bool has_n[CACHE_PTRS ? CG : 1];
    if constexpr (CACHE_PTRS) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int col = col_base + cg * 8 + g;
            has_n[cg] = (col < N);
            xr[cg]    = Xq + (has_n[cg] ? xrow(col) : 0) * K + t * 32;
            const int c0 = col_base + cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            xs_p0[cg] = (c0 < N) ? (Xs + xrow(c0) * nk) : nullptr;
            xs_p1[cg] = (c1 < N) ? (Xs + xrow(c1) * nk) : nullptr;
        }
    }

    const ai65_j_offs jo0 = ai65_make_j_offs(0, g, t);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, g, t);

    uint8_t * const warp_ring = ring_base + warp * (2 * UNIT_BYTES);
    auto load_unit = [&](int u, int stage) {
        uint8_t       * dst = warp_ring + stage * UNIT_BYTES;
        const uint8_t * src = W_slab + static_cast<int64_t>(u) * UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            if (idx < 108) {
                ai4k::cp_async16(dst + idx * 16, src + idx * 16, true);
            }
        }
        ai4k::cp_async_commit();
    };

    float acc[CG][4];
#pragma unroll
    for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[cg][k] = 0.0f;
        }
    }

    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    const int u0 = warp;
    if (u0 < nk) {
        load_unit(u0, 0);
    }

    // For CG <= 2, prefetch B-fragments one unit ahead to hide L2 latency; for CG >= 3, load on demand to keep regs low.
    constexpr bool PREFETCH_X = (CG <= 2);
    uint4 nx0[PREFETCH_X ? CG : 1];
    uint4 nx1[PREFETCH_X ? CG : 1];
    auto ldx_u = [&](int u, uint4 (&v0)[PREFETCH_X ? CG : 1], uint4 (&v1)[PREFETCH_X ? CG : 1]) {
        if constexpr (PREFETCH_X) {
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                if (has_n[cg] && u < nk) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(xr[cg] + static_cast<int64_t>(u) * 128);
                    v0[cg] = __ldg(src);
                    v1[cg] = __ldg(src + 1);
                } else {
                    v0[cg] = make_uint4(0u, 0u, 0u, 0u);
                    v1[cg] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    if constexpr (PREFETCH_X) {
        ldx_u(u0, nx0, nx1);
    }

    int stage = 0;
    for (int u = u0; u < nk; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < nk) {
            load_unit(u_next, stage ^ 1);
            ai4k::cp_async_wait<1>();
        } else {
            ai4k::cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t  * unit_s = warp_ring + stage * UNIT_BYTES;
        const uint32_t * sds    = reinterpret_cast<const uint32_t *>(unit_s);
        const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + 64);
        const uint32_t * sw_h1  = sw_h0 + 13 * 16;

        const uint32_t ds0 = sds[g];
        const uint32_t ds1 = sds[g + 8];

        if constexpr (CACHE_PTRS) {
            uint4 x0[CG], x1[CG];
            if constexpr (PREFETCH_X) {
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    x0[cg] = nx0[cg];
                    x1[cg] = nx1[cg];
                }
                ldx_u(u_next, nx0, nx1);
            } else {
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    if (has_n[cg]) {
                        const uint4 * src = reinterpret_cast<const uint4 *>(xr[cg] + static_cast<int64_t>(u) * 128);
                        x0[cg] = __ldg(src);
                        x1[cg] = __ldg(src + 1);
                    } else {
                        x0[cg] = make_uint4(0u, 0u, 0u, 0u);
                        x1[cg] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }

            float s[CG][4];
            uint32_t a[4];

            {
                ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a);
                const float m0 = ai65_u4_p1_to_f((ds0 >> 16) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 16) & 0xFu);
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    int p[4];
                    ai65_mma_s8_magic(p, a, x0[cg].x, x0[cg].y, MAGIC_I2F);
                    s[cg][0] = (__int_as_float(p[0]) - MAGIC_SUB) * m0;
                    s[cg][1] = (__int_as_float(p[1]) - MAGIC_SUB) * m0;
                    s[cg][2] = (__int_as_float(p[2]) - MAGIC_SUB) * m1;
                    s[cg][3] = (__int_as_float(p[3]) - MAGIC_SUB) * m1;
                }
            }
            {
                ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a);
                const float m0 = ai65_u4_p1_to_f((ds0 >> 20) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 20) & 0xFu);
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    int p[4];
                    ai65_mma_s8_magic(p, a, x0[cg].z, x0[cg].w, MAGIC_I2F);
                    s[cg][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, s[cg][0]);
                    s[cg][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, s[cg][1]);
                    s[cg][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, s[cg][2]);
                    s[cg][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, s[cg][3]);
                }
            }
            {
                ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a);
                const float m0 = ai65_u4_p1_to_f((ds0 >> 24) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 24) & 0xFu);
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    int p[4];
                    ai65_mma_s8_magic(p, a, x1[cg].x, x1[cg].y, MAGIC_I2F);
                    s[cg][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, s[cg][0]);
                    s[cg][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, s[cg][1]);
                    s[cg][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, s[cg][2]);
                    s[cg][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, s[cg][3]);
                }
            }
            {
                ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a);
                const float m0 = ai65_u4_p1_to_f((ds0 >> 28) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 28) & 0xFu);
#pragma unroll
                for (int cg = 0; cg < CG; ++cg) {
                    int p[4];
                    ai65_mma_s8_magic(p, a, x1[cg].z, x1[cg].w, MAGIC_I2F);
                    s[cg][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, s[cg][0]);
                    s[cg][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, s[cg][1]);
                    s[cg][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, s[cg][2]);
                    s[cg][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, s[cg][3]);
                }
            }

            const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0)));
            const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1)));
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const float dx0 = xs_p0[cg] ? __ldg(xs_p0[cg] + u) : 0.0f;
                const float dx1 = xs_p1[cg] ? __ldg(xs_p1[cg] + u) : 0.0f;
                acc[cg][0] = __fmaf_rn(s[cg][0], d0 * dx0, acc[cg][0]);
                acc[cg][1] = __fmaf_rn(s[cg][1], d0 * dx1, acc[cg][1]);
                acc[cg][2] = __fmaf_rn(s[cg][2], d1 * dx0, acc[cg][2]);
                acc[cg][3] = __fmaf_rn(s[cg][3], d1 * dx1, acc[cg][3]);
            }
        } else {
            // Wide MMV (CG=6, 8 -> N=33..64 or 2-tile N=65..128): decode W ONCE, stream X per cg to keep regs low (0 spills!).
            uint32_t a[4][4];
            ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a[0]);
            ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a[1]);
            ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a[2]);
            ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a[3]);

            const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0)));
            const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1)));

            const float m0_0 = ai65_u4_p1_to_f((ds0 >> 16) & 0xFu);
            const float m0_1 = ai65_u4_p1_to_f((ds0 >> 20) & 0xFu);
            const float m0_2 = ai65_u4_p1_to_f((ds0 >> 24) & 0xFu);
            const float m0_3 = ai65_u4_p1_to_f((ds0 >> 28) & 0xFu);
            const float m1_0 = ai65_u4_p1_to_f((ds1 >> 16) & 0xFu);
            const float m1_1 = ai65_u4_p1_to_f((ds1 >> 20) & 0xFu);
            const float m1_2 = ai65_u4_p1_to_f((ds1 >> 24) & 0xFu);
            const float m1_3 = ai65_u4_p1_to_f((ds1 >> 28) & 0xFu);

#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
                const int cg_col0 = col_base + cg * 8;
                if (cg_col0 >= N) {
                    continue;
                }
                const int col = cg_col0 + g;
                uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
                if (col < N) {
                    const uint4 * src = reinterpret_cast<const uint4 *>(
                        Xq + static_cast<int64_t>(col) * K + static_cast<int64_t>(u) * 128 + t * 32);
                    xv0 = __ldg(src);
                    xv1 = __ldg(src + 1);
                }
                int p[4];
                ai65_mma_s8_magic(p, a[0], xv0.x, xv0.y, MAGIC_I2F);
                float s0 = (__int_as_float(p[0]) - MAGIC_SUB) * m0_0;
                float s1 = (__int_as_float(p[1]) - MAGIC_SUB) * m0_0;
                float s2 = (__int_as_float(p[2]) - MAGIC_SUB) * m1_0;
                float s3 = (__int_as_float(p[3]) - MAGIC_SUB) * m1_0;

                ai65_mma_s8_magic(p, a[1], xv0.z, xv0.w, MAGIC_I2F);
                s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_1, s0);
                s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_1, s1);
                s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_1, s2);
                s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_1, s3);

                ai65_mma_s8_magic(p, a[2], xv1.x, xv1.y, MAGIC_I2F);
                s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_2, s0);
                s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_2, s1);
                s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_2, s2);
                s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_2, s3);

                ai65_mma_s8_magic(p, a[3], xv1.z, xv1.w, MAGIC_I2F);
                s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_3, s0);
                s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_3, s1);
                s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_3, s2);
                s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_3, s3);

                const int c0 = cg_col0 + 2 * t;
                const int c1 = c0 + 1;
                const float dx0 = (c0 < N) ? __ldg(Xs + static_cast<int64_t>(c0) * nk + u) : 0.0f;
                const float dx1 = (c1 < N) ? __ldg(Xs + static_cast<int64_t>(c1) * nk + u) : 0.0f;
                acc[cg][0] = __fmaf_rn(s0, d0 * dx0, acc[cg][0]);
                acc[cg][1] = __fmaf_rn(s1, d0 * dx1, acc[cg][1]);
                acc[cg][2] = __fmaf_rn(s2, d1 * dx0, acc[cg][2]);
                acc[cg][3] = __fmaf_rn(s3, d1 * dx1, acc[cg][3]);
            }
        }

        stage ^= 1;
    }

    ai4k::cp_async_wait<0>();
    __syncthreads();

    // Reuse ring_base (WARPS=3: 10,176 B >= 2*8*512=8,192 B; WARPS=4: 13,568 B >= 3*8*512=12,288 B)
    float * const red = reinterpret_cast<float *>(ring_base);
    if (warp > 0) {
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[(((warp - 1) * CG + cg) * 4 + k) * 32 + lane] = acc[cg][k];
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
            for (int cg = 0; cg < CG; ++cg) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[cg][k] += red[((w * CG + cg) * 4 + k) * 32 + lane];
                }
            }
        }
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
        auto ycol = [&](int c) -> int64_t {
            if constexpr (ID) {
                return static_cast<int64_t>(pcol[c]);
            } else {
                return static_cast<int64_t>(c);
            }
        };
#pragma unroll
        for (int cg = 0; cg < CG; ++cg) {
            const int c0 = col_base + cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                const int64_t yc0 = ycol(c0);
                Y[yc0 * ldy + r0] = acc[cg][0];
                Y[yc0 * ldy + r1] = acc[cg][2];
            }
            if (c1 < N) {
                const int64_t yc1 = ycol(c1);
                Y[yc1 * ldy + r0] = acc[cg][1];
                Y[yc1 * ldy + r1] = acc[cg][3];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// High-Throughput Prefill IMMA.16832.S8.S8 GEMM v2:
//   BM=128 (8 slabs, 1 slab/warp -> 0 acoop, 0 bar.sync 64), BN=64/128, BK=128
//   64 IMMAs/warp/chunk (BN=128), per-128 INT32 accumulation (3.0 FP32 ops/IMMA),
//   XOR-swizzled Xq (0 LDS.128 bank conflicts), zero-bank-conflict LUT (SHFL or __ldg).
// -----------------------------------------------------------------------------

template <int BN, bool ID, int STAGES, int LUT_MODE, int MINB>
static __global__ void __launch_bounds__(256, MINB) gemm_s8_ai65nl_v2(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K,
        const ai4k::idmap idm) {
    constexpr int M_SLABS       = 8;
    constexpr int THREADS       = 256;
    constexpr int NTI           = BN / 8;             // 16 for BN=128, 8 for BN=64
    constexpr int NTB           = (BN == 64) ? 1 : 4; // BN=64 steps by 8 cols (tight MoE tail_skip + <=120 regs, 2 CTAs/SM)
    constexpr int UNIT_BYTES    = 1728;
    constexpr int W_CHUNKS      = M_SLABS * 108;      // 864 x 16B
    constexpr int W_ITERS       = 4;                  // ceil(864 / 256)
    constexpr int W_STAGE_BYTES = M_SLABS * UNIT_BYTES; // 13,568 B
    constexpr int X_STAGE_BYTES = BN * 128;           // 16,384 B (BN=128) or 8,192 B (BN=64)
    constexpr int XS_STAGE_BYTES = BN * 4;            // 512 B or 256 B
    constexpr int STAGE_BYTES   = W_STAGE_BYTES + X_STAGE_BYTES + XS_STAGE_BYTES;
    constexpr int X_ITERS       = (BN * 8) / THREADS; // 4 for BN=128, 2 for BN=64
    constexpr int LUT_BYTES     = (LUT_MODE == 2) ? 4096 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const stage_mem = smem + LUT_BYTES;

    __shared__ int srow[ID ? BN : 1];
    __shared__ int scol[ID ? BN : 1];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> slab inside CTA
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int slab0 = blockIdx.x * M_SLABS;
    const int nslab = M / 16;
    const int nk    = K >> 7;   // K / 128 units
    const int64_t unit_stride = static_cast<int64_t>(nk) * UNIT_BYTES;

    int n0 = blockIdx.y * BN;
    if constexpr (ID) {
        if (static_cast<int>(blockIdx.y) >= idm.hdr[1]) {
            return;
        }
        const int a  = idm.tiles[2 * blockIdx.y];
        const int o  = idm.off[a];
        const int nt = idm.tiles[2 * blockIdx.y + 1];
        W += static_cast<int64_t>(idm.exps[a]) * idm.nb02;
        N  = min(BN, idm.off[a + 1] - o - nt);
        n0 = 0;
        for (int i = tid; i < BN; i += THREADS) {
            srow[i] = (i < N) ? idm.rows[o + nt + i] : 0;
            scol[i] = (i < N) ? idm.cols[o + nt + i] : 0;
        }
        __syncthreads();
    } else {
        N = min(BN, N - n0);
    }

    const uint32_t r_mag = (LUT_MODE == 0) ? static_cast<uint32_t>(__ldg(d_ai65_rmag_s8 + lane)) : 0u;
    if constexpr (LUT_MODE == 2) {
        reinterpret_cast<uint4 *>(s_lut)[tid] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_u16)[tid];
        __syncthreads();
    }

    // Hoist loop-invariant cp.async geometry for BN=128 (MINB=1); for BN=64 (MINB=2), compute
    // weight offsets in issue_stage to save 12 registers and keep 0 stack spills at 2 CTAs/SM.
    const uint8_t * w_base_ptrs[(BN == 128) ? W_ITERS : 1];
    int  w_smem_offs[(BN == 128) ? W_ITERS : 1];
    bool w_ok[(BN == 128) ? W_ITERS : 1];
    if constexpr (BN == 128) {
#pragma unroll
        for (int r = 0; r < W_ITERS; ++r) {
            const int i = r * THREADS + tid;
            if (i < W_CHUNKS) {
                const int ms  = i / 108;
                const int chk = i - ms * 108;
                w_ok[r]        = (slab0 + ms) < nslab;
                w_base_ptrs[r] = w_ok[r] ? (W + static_cast<int64_t>(slab0 + ms) * unit_stride + chk * 16) : W;
                w_smem_offs[r] = ms * UNIT_BYTES + chk * 16;
            } else {
                w_ok[r]        = false;
                w_base_ptrs[r] = W;
                w_smem_offs[r] = 0;
            }
        }
    }

    const int8_t * x_base_ptrs[(BN == 128) ? X_ITERS : 1];
    int  x_smem_offs[(BN == 128) ? X_ITERS : 1];
    bool x_ok[(BN == 128) ? X_ITERS : 1];
    if constexpr (BN == 128) {
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            const int i   = it * THREADS + tid;
            const int col = i >> 3;
            const int p   = i & 7;
            const int xp  = p ^ (col & 7); // XOR swizzle -> 0 LDS.128 bank conflicts!
            x_ok[it]        = (col < N);
            const int xrow  = x_ok[it] ? (ID ? srow[col] : (n0 + col)) : 0;
            x_base_ptrs[it] = Xq + static_cast<int64_t>(xrow) * K + p * 16;
            x_smem_offs[it] = col * 128 + xp * 16;
        }
    }

    const bool xs_active = (tid < BN);
    const bool xs_ok     = (tid < N);
    const int  xs_row    = (xs_active && xs_ok) ? (ID ? srow[tid] : (n0 + tid)) : 0;
    const float * const xs_base_ptr = (BN == 128) ? (Xs + static_cast<int64_t>(xs_row) * nk) : nullptr;

    auto issue_stage = [&](int kc, int st_off) {
        if (kc >= nk) {
            return;
        }
        uint8_t * const st = stage_mem + st_off;
        if constexpr (BN == 128) {
#pragma unroll
            for (int r = 0; r < W_ITERS; ++r) {
                if (r < 3 || tid < (W_CHUNKS - 3 * THREADS)) {
                    ai4k::cp_async16(st + w_smem_offs[r], w_base_ptrs[r] + static_cast<int64_t>(kc) * UNIT_BYTES, w_ok[r]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < W_ITERS; ++r) {
                const int i = r * THREADS + tid;
                if (r < 3 || tid < (W_CHUNKS - 3 * THREADS)) {
                    const int ms  = i / 108;
                    const int chk = i - ms * 108;
                    const bool ok = (slab0 + ms) < nslab;
                    const uint8_t * const src_w = ok
                        ? (W + static_cast<int64_t>(slab0 + ms) * unit_stride + static_cast<int64_t>(kc) * UNIT_BYTES + chk * 16)
                        : W;
                    ai4k::cp_async16(st + ms * UNIT_BYTES + chk * 16, src_w, ok);
                }
            }
        }
        uint8_t * const sx = st + W_STAGE_BYTES;
        if constexpr (BN == 128) {
#pragma unroll
            for (int it = 0; it < X_ITERS; ++it) {
                ai4k::cp_async16(sx + x_smem_offs[it], x_base_ptrs[it] + static_cast<int64_t>(kc) * 128, x_ok[it]);
            }
            if (xs_active) {
                ai4k::cp_async4(sx + X_STAGE_BYTES + tid * 4, xs_base_ptr + kc, xs_ok);
            }
        } else {
#pragma unroll
            for (int it = 0; it < X_ITERS; ++it) {
                const int i   = it * THREADS + tid;
                const int col = i >> 3;
                const int p   = i & 7;
                const int xp  = p ^ (col & 7);
                const bool ok = (col < N);
                const int xrow = ok ? (ID ? srow[col] : (n0 + col)) : 0;
                const int8_t * const src_x = Xq + static_cast<int64_t>(xrow) * K + static_cast<int64_t>(kc) * 128 + p * 16;
                ai4k::cp_async16(sx + col * 128 + xp * 16, src_x, ok);
            }
            if (xs_active) {
                ai4k::cp_async4(sx + X_STAGE_BYTES + tid * 4, Xs + static_cast<int64_t>(xs_row) * nk + kc, xs_ok);
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s * STAGE_BYTES);
        ai4k::cp_async_commit();
    }

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[nt][k] = 0.0f;
        }
    }

    const ai65_j_offs jo0 = ai65_make_j_offs(0, g, t);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, g, t);
    const int xp0 = (2 * t) ^ g;
    const int xp1 = (2 * t + 1) ^ g;

    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    int st_cur_off = 0;
    int st_nxt_off = (STAGES - 1) * STAGE_BYTES;

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();

        if (kc + STAGES - 1 < nk) {
            issue_stage(kc + STAGES - 1, st_nxt_off);
        }
        ai4k::cp_async_commit();

        const uint8_t  * const st    = stage_mem + st_cur_off;
        const uint8_t  * const swb   = st + warp * UNIT_BYTES;
        const uint32_t * const sds   = reinterpret_cast<const uint32_t *>(swb);
        const uint32_t * const sw_h0 = reinterpret_cast<const uint32_t *>(swb + 64);
        const uint32_t * const sw_h1 = sw_h0 + 13 * 16;
        const uint8_t  * const sx    = st + W_STAGE_BYTES;
        const float    * const sxs   = reinterpret_cast<const float *>(sx + X_STAGE_BYTES);

        // Decode all 4 K=32 weight fragments once per warp, reused across all NTI=8..16 N-tiles!
        uint32_t a[4][4];
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a[0]);
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a[1]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a[2]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a[3]);

        const uint32_t ds0 = sds[g];
        const uint32_t ds1 = sds[g + 8];
        const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0)));
        const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1)));

#pragma unroll
        for (int nb = 0; nb < NTI; nb += NTB) {
            if constexpr (ID || BN == 64) {
                if (nb * 8 >= N) {
                    continue; // tail_skip for narrow MoE & BN=64 dense tiles (also keeps MINB=2 <=128 regs, 0 spills!)
                }
            }
            uint4 xf[NTB][2];
#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                const int c = (nb + u) * 8 + g;
                xf[u][0] = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp0 * 16);
                xf[u][1] = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp1 * 16);
            }

            // Streaming per-j mma_s8_magic -> FP32 sub-scale accumulation (s32_facc: 0 I2FP, 0 IMAD, 0 spills!)
            float fs[NTB][4];
            {
                const float m0 = ai65_u4_p1_to_f((ds0 >> 16) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 16) & 0xFu);
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    int p[4];
                    ai65_mma_s8_magic(p, a[0], xf[u][0].x, xf[u][0].y, MAGIC_I2F);
                    fs[u][0] = (__int_as_float(p[0]) - MAGIC_SUB) * m0;
                    fs[u][1] = (__int_as_float(p[1]) - MAGIC_SUB) * m0;
                    fs[u][2] = (__int_as_float(p[2]) - MAGIC_SUB) * m1;
                    fs[u][3] = (__int_as_float(p[3]) - MAGIC_SUB) * m1;
                }
            }
            {
                const float m0 = ai65_u4_p1_to_f((ds0 >> 20) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 20) & 0xFu);
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    int p[4];
                    ai65_mma_s8_magic(p, a[1], xf[u][0].z, xf[u][0].w, MAGIC_I2F);
                    fs[u][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, fs[u][0]);
                    fs[u][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, fs[u][1]);
                    fs[u][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, fs[u][2]);
                    fs[u][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, fs[u][3]);
                }
            }
            {
                const float m0 = ai65_u4_p1_to_f((ds0 >> 24) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 24) & 0xFu);
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    int p[4];
                    ai65_mma_s8_magic(p, a[2], xf[u][1].x, xf[u][1].y, MAGIC_I2F);
                    fs[u][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, fs[u][0]);
                    fs[u][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, fs[u][1]);
                    fs[u][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, fs[u][2]);
                    fs[u][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, fs[u][3]);
                }
            }
            {
                const float m0 = ai65_u4_p1_to_f((ds0 >> 28) & 0xFu);
                const float m1 = ai65_u4_p1_to_f((ds1 >> 28) & 0xFu);
#pragma unroll
                for (int u = 0; u < NTB; ++u) {
                    int p[4];
                    ai65_mma_s8_magic(p, a[3], xf[u][1].z, xf[u][1].w, MAGIC_I2F);
                    fs[u][0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0, fs[u][0]);
                    fs[u][1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0, fs[u][1]);
                    fs[u][2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1, fs[u][2]);
                    fs[u][3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1, fs[u][3]);
                }
            }

#pragma unroll
            for (int u = 0; u < NTB; ++u) {
                const float dx0 = sxs[(nb + u) * 8 + 2 * t];
                const float dx1 = sxs[(nb + u) * 8 + 2 * t + 1];
                const float s00 = d0 * dx0;
                const float s01 = d0 * dx1;
                const float s10 = d1 * dx0;
                const float s11 = d1 * dx1;
                acc[nb + u][0] = __fmaf_rn(fs[u][0], s00, acc[nb + u][0]);
                acc[nb + u][1] = __fmaf_rn(fs[u][1], s01, acc[nb + u][1]);
                acc[nb + u][2] = __fmaf_rn(fs[u][2], s10, acc[nb + u][2]);
                acc[nb + u][3] = __fmaf_rn(fs[u][3], s11, acc[nb + u][3]);
            }
        }

        st_cur_off += STAGE_BYTES;
        if (st_cur_off == STAGES * STAGE_BYTES) {
            st_cur_off = 0;
        }
        st_nxt_off += STAGE_BYTES;
        if (st_nxt_off == STAGES * STAGE_BYTES) {
            st_nxt_off = 0;
        }
    }

    ai4k::cp_async_wait<0>();

    if (slab0 + warp < nslab) {
        const int r0 = (slab0 + warp) * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                const int64_t yc0 = ID ? static_cast<int64_t>(scol[c0]) : static_cast<int64_t>(n0 + c0);
                Y[yc0 * ldy + r0] = acc[nt][0];
                Y[yc0 * ldy + r1] = acc[nt][2];
            }
            if (c1 < N) {
                const int64_t yc1 = ID ? static_cast<int64_t>(scol[c1]) : static_cast<int64_t>(n0 + c1);
                Y[yc1 * ldy + r0] = acc[nt][1];
                Y[yc1 * ldy + r1] = acc[nt][3];
            }
        }
    }
}

// Mid-batch / Multi-user DFlash & DSpine Dense GEMM v2:
//   BM=32 (2 slabs), BN=64, BK=128, 4 warps = 2 M-slabs x 2 N-halves (32 cols/warp).
//   Eliminates the N=33..256 SM-underfill cliff on 82-SM RTX 3090 (4x more CTAs than BM=128
//   while still reading W ONLY ONCE for N<=64!), 23.7 KB SMEM -> 4 CTAs/SM (16 warps/SM).
template <int STAGES, int LUT_MODE>
static __global__ void __launch_bounds__(128, (STAGES == 2) ? 4 : 2) gemm_s8_ai65nl_v2_bm32(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
    constexpr int M_SLABS        = 2;
    constexpr int BN             = 64;
    constexpr int THREADS        = 128;
    constexpr int NTI_W          = 4; // 32 cols per warp (2 N-halves)
    constexpr int UNIT_BYTES     = 1728;
    constexpr int W_CHUNKS       = M_SLABS * 108; // 216 x 16B
    constexpr int W_ITERS        = 2;             // ceil(216 / 128)
    constexpr int W_STAGE_BYTES  = M_SLABS * UNIT_BYTES; // 3,392 B
    constexpr int X_STAGE_BYTES  = BN * 128;             // 8,192 B
    constexpr int XS_STAGE_BYTES = BN * 4;               //   256 B
    constexpr int STAGE_BYTES    = W_STAGE_BYTES + X_STAGE_BYTES + XS_STAGE_BYTES; // 11,840 B
    constexpr int X_ITERS        = (BN * 8) / THREADS;   // 4
    constexpr int LUT_BYTES      = (LUT_MODE == 2) ? 4096 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const stage_mem = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int ms   = warp >> 1; // 0..1 (slab in CTA)
    const int nw   = warp & 1;  // 0..1 (N-half: 0=cols 0..31, 1=cols 32..63)
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int slab0 = static_cast<int>(blockIdx.x) * M_SLABS;
    const int nslab = M / 16;
    const int nk    = K >> 7;
    const int64_t unit_stride = static_cast<int64_t>(nk) * UNIT_BYTES;

    const int n0 = static_cast<int>(blockIdx.y) * BN;
    N = min(BN, N - n0);

    const uint32_t r_mag = (LUT_MODE == 0) ? static_cast<uint32_t>(__ldg(d_ai65_rmag_s8 + lane)) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 256; i += THREADS) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_u16)[i];
        }
        __syncthreads();
    }

    const uint8_t * w_base_ptrs[W_ITERS];
    int  w_smem_offs[W_ITERS];
    bool w_ok[W_ITERS];
#pragma unroll
    for (int r = 0; r < W_ITERS; ++r) {
        const int i = r * THREADS + tid;
        if (i < W_CHUNKS) {
            const int sm_s = i / 108;
            const int chk  = i - sm_s * 108;
            w_ok[r]        = (slab0 + sm_s) < nslab;
            w_base_ptrs[r] = w_ok[r] ? (W + static_cast<int64_t>(slab0 + sm_s) * unit_stride + chk * 16) : W;
            w_smem_offs[r] = sm_s * UNIT_BYTES + chk * 16;
        } else {
            w_ok[r]        = false;
            w_base_ptrs[r] = W;
            w_smem_offs[r] = 0;
        }
    }

    const int8_t * x_base_ptrs[X_ITERS];
    int  x_smem_offs[X_ITERS];
    bool x_ok[X_ITERS];
#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
        const int i   = it * THREADS + tid;
        const int col = i >> 3;
        const int p   = i & 7;
        const int xp  = p ^ (col & 7);
        x_ok[it]        = (col < N);
        const int xrow  = x_ok[it] ? (n0 + col) : 0;
        x_base_ptrs[it] = Xq + static_cast<int64_t>(xrow) * K + p * 16;
        x_smem_offs[it] = col * 128 + xp * 16;
    }

    const bool xs_active = (tid < BN);
    const bool xs_ok     = (tid < N);
    const int  xs_row    = (xs_active && xs_ok) ? (n0 + tid) : 0;
    const float * const xs_base_ptr = Xs + static_cast<int64_t>(xs_row) * nk;

    auto issue_stage = [&](int kc, int st_off) {
        if (kc >= nk) {
            return;
        }
        uint8_t * const st = stage_mem + st_off;
#pragma unroll
        for (int r = 0; r < W_ITERS; ++r) {
            if (r == 0 || tid < (W_CHUNKS - THREADS)) {
                ai4k::cp_async16(st + w_smem_offs[r], w_base_ptrs[r] + static_cast<int64_t>(kc) * UNIT_BYTES, w_ok[r]);
            }
        }
        uint8_t * const sx = st + W_STAGE_BYTES;
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            ai4k::cp_async16(sx + x_smem_offs[it], x_base_ptrs[it] + static_cast<int64_t>(kc) * 128, x_ok[it]);
        }
        if (xs_active) {
            ai4k::cp_async4(sx + X_STAGE_BYTES + tid * 4, xs_base_ptr + kc, xs_ok);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s * STAGE_BYTES);
        ai4k::cp_async_commit();
    }

    float acc[NTI_W][4];
#pragma unroll
    for (int u = 0; u < NTI_W; ++u) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[u][k] = 0.0f;
        }
    }

    const ai65_j_offs jo0 = ai65_make_j_offs(0, g, t);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, g, t);
    const int xp0 = (2 * t) ^ g;
    const int xp1 = (2 * t + 1) ^ g;

    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    int st_cur_off = 0;
    int st_nxt_off = (STAGES - 1) * STAGE_BYTES;

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();

        if (kc + STAGES - 1 < nk) {
            issue_stage(kc + STAGES - 1, st_nxt_off);
        }
        ai4k::cp_async_commit();

        const uint8_t  * const st    = stage_mem + st_cur_off;
        const uint8_t  * const swb   = st + ms * UNIT_BYTES;
        const uint32_t * const sds   = reinterpret_cast<const uint32_t *>(swb);
        const uint32_t * const sw_h0 = reinterpret_cast<const uint32_t *>(swb + 64);
        const uint32_t * const sw_h1 = sw_h0 + 13 * 16;
        const uint8_t  * const sx    = st + W_STAGE_BYTES;
        const float    * const sxs   = reinterpret_cast<const float *>(sx + X_STAGE_BYTES);

        uint32_t a[4][4];
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a[0]);
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a[1]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a[2]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a[3]);

        const uint32_t ds0 = sds[g];
        const uint32_t ds1 = sds[g + 8];
        const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0)));
        const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1)));
        const float m0_0 = ai65_u4_p1_to_f((ds0 >> 16) & 0xFu);
        const float m0_1 = ai65_u4_p1_to_f((ds0 >> 20) & 0xFu);
        const float m0_2 = ai65_u4_p1_to_f((ds0 >> 24) & 0xFu);
        const float m0_3 = ai65_u4_p1_to_f((ds0 >> 28) & 0xFu);
        const float m1_0 = ai65_u4_p1_to_f((ds1 >> 16) & 0xFu);
        const float m1_1 = ai65_u4_p1_to_f((ds1 >> 20) & 0xFu);
        const float m1_2 = ai65_u4_p1_to_f((ds1 >> 24) & 0xFu);
        const float m1_3 = ai65_u4_p1_to_f((ds1 >> 28) & 0xFu);

#pragma unroll
        for (int u = 0; u < NTI_W; ++u) {
            const int nt = nw * NTI_W + u;
            if (nt * 8 >= N) {
                continue;
            }
            const int c = nt * 8 + g;
            const uint4 xf0 = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp0 * 16);
            const uint4 xf1 = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp1 * 16);
            const float dx0 = sxs[nt * 8 + 2 * t];
            const float dx1 = sxs[nt * 8 + 2 * t + 1];

            int p[4];
            ai65_mma_s8_magic(p, a[0], xf0.x, xf0.y, MAGIC_I2F);
            float s0 = (__int_as_float(p[0]) - MAGIC_SUB) * m0_0;
            float s1 = (__int_as_float(p[1]) - MAGIC_SUB) * m0_0;
            float s2 = (__int_as_float(p[2]) - MAGIC_SUB) * m1_0;
            float s3 = (__int_as_float(p[3]) - MAGIC_SUB) * m1_0;

            ai65_mma_s8_magic(p, a[1], xf0.z, xf0.w, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_1, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_1, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_1, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_1, s3);

            ai65_mma_s8_magic(p, a[2], xf1.x, xf1.y, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_2, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_2, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_2, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_2, s3);

            ai65_mma_s8_magic(p, a[3], xf1.z, xf1.w, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_3, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_3, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_3, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_3, s3);

            acc[u][0] = __fmaf_rn(s0, d0 * dx0, acc[u][0]);
            acc[u][1] = __fmaf_rn(s1, d0 * dx1, acc[u][1]);
            acc[u][2] = __fmaf_rn(s2, d1 * dx0, acc[u][2]);
            acc[u][3] = __fmaf_rn(s3, d1 * dx1, acc[u][3]);
        }

        st_cur_off += STAGE_BYTES;
        if (st_cur_off == STAGES * STAGE_BYTES) {
            st_cur_off = 0;
        }
        st_nxt_off += STAGE_BYTES;
        if (st_nxt_off == STAGES * STAGE_BYTES) {
            st_nxt_off = 0;
        }
    }

    ai4k::cp_async_wait<0>();

    if (slab0 + ms < nslab) {
        const int r0 = (slab0 + ms) * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int u = 0; u < NTI_W; ++u) {
            const int nt = nw * NTI_W + u;
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                const int64_t yc0 = static_cast<int64_t>(n0 + c0);
                Y[yc0 * ldy + r0] = acc[u][0];
                Y[yc0 * ldy + r1] = acc[u][2];
            }
            if (c1 < N) {
                const int64_t yc1 = static_cast<int64_t>(n0 + c1);
                Y[yc1 * ldy + r0] = acc[u][1];
                Y[yc1 * ldy + r1] = acc[u][3];
            }
        }
    }
}

// Collision-free, multi-GPU-safe per-instantiation SMEM attribute initializer.
// Callers pass their own function-local `static std::atomic<uint32_t> smem_done{0}` inside each
// concrete template instantiation so two kernels can NEVER share or collide on a cache slot.
static void ai65nl_coop_set_smem_once(
        std::atomic<uint32_t> & dev_mask, int device, const void * fn, int smem_bytes, int carveout) {
    const uint32_t bit = 1u << (static_cast<unsigned>(device) & 31u);
    if ((dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        }
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
        cudaGetLastError();
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

template <int STAGES, int LUT_MODE>
static void launch_ai65nl_gemm_v2_bm32_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, int y_blocks, int device, cudaStream_t stream) {
    constexpr int STAGE_BYTES = 2 * 1728 + 64 * 128 + 64 * 4;
    constexpr int smem_bytes  = ((LUT_MODE == 2) ? 4096 : 0) + STAGES * STAGE_BYTES;
    const int x_blocks = (M + 31) / 32;
    const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(y_blocks));
    static std::atomic<uint32_t> smem_done{0};
    ai65nl_coop_set_smem_once(
        smem_done, device, reinterpret_cast<const void *>(gemm_s8_ai65nl_v2_bm32<STAGES, LUT_MODE>),
        smem_bytes, static_cast<int>(cudaSharedmemCarveoutMaxShared));
    gemm_s8_ai65nl_v2_bm32<STAGES, LUT_MODE><<<grid, 128, smem_bytes, stream>>>(
        W, Xq, Xs, Y, ldy, M, N, K);
}

template <int STAGES>
static void launch_ai65nl_gemm_v2_bm32(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, int y_blocks, int lut_mode, int device, cudaStream_t stream) {
    if (lut_mode == 0) {
        launch_ai65nl_gemm_v2_bm32_impl<STAGES, 0>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    } else if (lut_mode == 2) {
        launch_ai65nl_gemm_v2_bm32_impl<STAGES, 2>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    } else {
        launch_ai65nl_gemm_v2_bm32_impl<STAGES, 1>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    }
}

// Wide Multi-User Dense GEMM v2 (N = 33..128 on medium/large M = 4096..32767, e.g. 8192x8192, 9216x2560):
//   BM=64 (4 slabs, 1 slab/warp -> 0 redundant weight decode), BN=64 (N=33..64, 30.5 KB -> 3 CTAs/SM) or
//   BN=128 (N=65..128, 47.4 KB -> 2 CTAs/SM), reading W ONLY ONCE across the entire N=33..128 range!
template <int BN, int STAGES, int LUT_MODE>
static __global__ void __launch_bounds__(128, (BN == 64 && STAGES == 2) ? 3 : ((STAGES == 2) ? 2 : 1)) gemm_s8_ai65nl_v2_bm64(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
    constexpr int M_SLABS        = 4;
    constexpr int THREADS        = 128;
    constexpr int NTI            = BN / 8;               // 8 (BN=64) or 16 (BN=128) N-tiles of 8 cols
    constexpr int UNIT_BYTES     = 1728;
    constexpr int W_CHUNKS       = M_SLABS * 108;        // 432 x 16B
    constexpr int W_ITERS        = 4;                    // ceil(432 / 128)
    constexpr int W_STAGE_BYTES  = M_SLABS * UNIT_BYTES; //  6,784 B
    constexpr int X_STAGE_BYTES  = BN * 128;             //  8,192 B (BN=64) or 16,384 B (BN=128)
    constexpr int XS_STAGE_BYTES = BN * 4;               //    256 B (BN=64) or    512 B (BN=128)
    constexpr int STAGE_BYTES    = W_STAGE_BYTES + X_STAGE_BYTES + XS_STAGE_BYTES;
    constexpr int X_ITERS        = (BN * 8) / THREADS;   // 4 (BN=64) or 8 (BN=128)
    constexpr int LUT_BYTES      = (LUT_MODE == 2) ? 4096 : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const stage_mem = smem + LUT_BYTES;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3 -> 1 unique slab per warp!
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int slab0 = static_cast<int>(blockIdx.x) * M_SLABS;
    const int nslab = M / 16;
    const int nk    = K >> 7;
    const int64_t unit_stride = static_cast<int64_t>(nk) * UNIT_BYTES;

    const int n0 = static_cast<int>(blockIdx.y) * BN;
    N = min(BN, N - n0);

    const uint32_t r_mag = (LUT_MODE == 0) ? static_cast<uint32_t>(__ldg(d_ai65_rmag_s8 + lane)) : 0u;
    if constexpr (LUT_MODE == 2) {
        for (int i = tid; i < 256; i += THREADS) {
            reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_ai65_pair_lut_u16)[i];
        }
        __syncthreads();
    }

    auto issue_stage = [&](int kc, int st_off) {
        if (kc >= nk) {
            return;
        }
        uint8_t * const st = stage_mem + st_off;
#pragma unroll
        for (int r = 0; r < W_ITERS; ++r) {
            const int i = r * THREADS + tid;
            if (r < 3 || tid < (W_CHUNKS - 3 * THREADS)) {
                const int ms  = i / 108;
                const int chk = i - ms * 108;
                const bool ok = (slab0 + ms) < nslab;
                const uint8_t * const src_w = ok
                    ? (W + static_cast<int64_t>(slab0 + ms) * unit_stride + static_cast<int64_t>(kc) * UNIT_BYTES + chk * 16)
                    : W;
                ai4k::cp_async16(st + ms * UNIT_BYTES + chk * 16, src_w, ok);
            }
        }
        uint8_t * const sx = st + W_STAGE_BYTES;
#pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            const int i   = it * THREADS + tid;
            const int col = i >> 3;
            const int p   = i & 7;
            const int xp  = p ^ (col & 7);
            const bool ok = (col < N);
            const int8_t * const src_x = Xq + static_cast<int64_t>(ok ? (n0 + col) : 0) * K + static_cast<int64_t>(kc) * 128 + p * 16;
            ai4k::cp_async16(sx + col * 128 + xp * 16, src_x, ok);
        }
        if (tid < BN) {
            const bool xs_ok = (tid < N);
            ai4k::cp_async4(sx + X_STAGE_BYTES + tid * 4,
                            Xs + static_cast<int64_t>(xs_ok ? (n0 + tid) : 0) * nk + kc,
                            xs_ok);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s * STAGE_BYTES);
        ai4k::cp_async_commit();
    }

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[nt][k] = 0.0f;
        }
    }

    const ai65_j_offs jo0 = ai65_make_j_offs(0, g, t);
    const ai65_j_offs jo1 = ai65_make_j_offs(1, g, t);
    const int xp0 = (2 * t) ^ g;
    const int xp1 = (2 * t + 1) ^ g;

    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    int st_cur_off = 0;
    int st_nxt_off = (STAGES - 1) * STAGE_BYTES;

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();

        if (kc + STAGES - 1 < nk) {
            issue_stage(kc + STAGES - 1, st_nxt_off);
        }
        ai4k::cp_async_commit();

        const uint8_t  * const st    = stage_mem + st_cur_off;
        const uint8_t  * const swb   = st + warp * UNIT_BYTES;
        const uint32_t * const sds   = reinterpret_cast<const uint32_t *>(swb);
        const uint32_t * const sw_h0 = reinterpret_cast<const uint32_t *>(swb + 64);
        const uint32_t * const sw_h1 = sw_h0 + 13 * 16;
        const uint8_t  * const sx    = st + W_STAGE_BYTES;
        const float    * const sxs   = reinterpret_cast<const float *>(sx + X_STAGE_BYTES);

        uint32_t a[4][4];
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo0, a[0]);
        ai65_decode_a_frag<LUT_MODE>(sw_h0, s_lut, r_mag, jo1, a[1]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo0, a[2]);
        ai65_decode_a_frag<LUT_MODE>(sw_h1, s_lut, r_mag, jo1, a[3]);

        const uint32_t ds0 = sds[g];
        const uint32_t ds1 = sds[g + 8];
        const float d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds0)));
        const float d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(ds1)));
        const float m0_0 = ai65_u4_p1_to_f((ds0 >> 16) & 0xFu);
        const float m0_1 = ai65_u4_p1_to_f((ds0 >> 20) & 0xFu);
        const float m0_2 = ai65_u4_p1_to_f((ds0 >> 24) & 0xFu);
        const float m0_3 = ai65_u4_p1_to_f((ds0 >> 28) & 0xFu);
        const float m1_0 = ai65_u4_p1_to_f((ds1 >> 16) & 0xFu);
        const float m1_1 = ai65_u4_p1_to_f((ds1 >> 20) & 0xFu);
        const float m1_2 = ai65_u4_p1_to_f((ds1 >> 24) & 0xFu);
        const float m1_3 = ai65_u4_p1_to_f((ds1 >> 28) & 0xFu);

#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            if (nt * 8 >= N) {
                continue;
            }
            const int c = nt * 8 + g;
            const uint4 xf0 = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp0 * 16);
            const uint4 xf1 = *reinterpret_cast<const uint4 *>(sx + c * 128 + xp1 * 16);
            const float dx0 = sxs[nt * 8 + 2 * t];
            const float dx1 = sxs[nt * 8 + 2 * t + 1];

            int p[4];
            ai65_mma_s8_magic(p, a[0], xf0.x, xf0.y, MAGIC_I2F);
            float s0 = (__int_as_float(p[0]) - MAGIC_SUB) * m0_0;
            float s1 = (__int_as_float(p[1]) - MAGIC_SUB) * m0_0;
            float s2 = (__int_as_float(p[2]) - MAGIC_SUB) * m1_0;
            float s3 = (__int_as_float(p[3]) - MAGIC_SUB) * m1_0;

            ai65_mma_s8_magic(p, a[1], xf0.z, xf0.w, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_1, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_1, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_1, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_1, s3);

            ai65_mma_s8_magic(p, a[2], xf1.x, xf1.y, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_2, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_2, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_2, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_2, s3);

            ai65_mma_s8_magic(p, a[3], xf1.z, xf1.w, MAGIC_I2F);
            s0 = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, m0_3, s0);
            s1 = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, m0_3, s1);
            s2 = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, m1_3, s2);
            s3 = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, m1_3, s3);

            acc[nt][0] = __fmaf_rn(s0, d0 * dx0, acc[nt][0]);
            acc[nt][1] = __fmaf_rn(s1, d0 * dx1, acc[nt][1]);
            acc[nt][2] = __fmaf_rn(s2, d1 * dx0, acc[nt][2]);
            acc[nt][3] = __fmaf_rn(s3, d1 * dx1, acc[nt][3]);
        }

        st_cur_off += STAGE_BYTES;
        if (st_cur_off == STAGES * STAGE_BYTES) {
            st_cur_off = 0;
        }
        st_nxt_off += STAGE_BYTES;
        if (st_nxt_off == STAGES * STAGE_BYTES) {
            st_nxt_off = 0;
        }
    }

    ai4k::cp_async_wait<0>();

    if (slab0 + warp < nslab) {
        const int r0 = (slab0 + warp) * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NTI; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < N) {
                const int64_t yc0 = static_cast<int64_t>(n0 + c0);
                Y[yc0 * ldy + r0] = acc[nt][0];
                Y[yc0 * ldy + r1] = acc[nt][2];
            }
            if (c1 < N) {
                const int64_t yc1 = static_cast<int64_t>(n0 + c1);
                Y[yc1 * ldy + r0] = acc[nt][1];
                Y[yc1 * ldy + r1] = acc[nt][3];
            }
        }
    }
}

template <int BN, int STAGES, int LUT_MODE>
static void launch_ai65nl_gemm_v2_bm64_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, int y_blocks, int device, cudaStream_t stream) {
    constexpr int STAGE_BYTES = 4 * 1728 + BN * 128 + BN * 4;
    constexpr int smem_bytes  = ((LUT_MODE == 2) ? 4096 : 0) + STAGES * STAGE_BYTES;
    const int x_blocks = (M + 63) / 64;
    const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(y_blocks));
    static std::atomic<uint32_t> smem_done{0};
    ai65nl_coop_set_smem_once(
        smem_done, device, reinterpret_cast<const void *>(gemm_s8_ai65nl_v2_bm64<BN, STAGES, LUT_MODE>),
        smem_bytes, static_cast<int>(cudaSharedmemCarveoutMaxShared));
    gemm_s8_ai65nl_v2_bm64<BN, STAGES, LUT_MODE><<<grid, 128, smem_bytes, stream>>>(
        W, Xq, Xs, Y, ldy, M, N, K);
}

template <int BN, int STAGES>
static void launch_ai65nl_gemm_v2_bm64(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, int y_blocks, int lut_mode, int device, cudaStream_t stream) {
    if (lut_mode == 0) {
        launch_ai65nl_gemm_v2_bm64_impl<BN, STAGES, 0>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    } else if (lut_mode == 2) {
        launch_ai65nl_gemm_v2_bm64_impl<BN, STAGES, 2>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    } else {
        launch_ai65nl_gemm_v2_bm64_impl<BN, STAGES, 1>(W, Xq, Xs, Y, ldy, M, N, K, y_blocks, device, stream);
    }
}

template <int WARPS, int CG, bool ID, int LUT_MODE>
static void launch_ai65nl_mmv_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, const ai4k::idmap & idm, int y_blocks, int device, cudaStream_t stream) {
    constexpr int smem_bytes = ((LUT_MODE == 2) ? 4096 : 0) + WARPS * 2 * 1728;
    const dim3 grid(static_cast<unsigned>(M / 16), static_cast<unsigned>(y_blocks));
    // 50% carveout = 64 KB SMEM + 64 KB L1 -> 4-6 CTAs/SM occupancy + 64 KB L1 for Xq/LUT!
    static std::atomic<uint32_t> smem_done{0};
    ai65nl_coop_set_smem_once(
        smem_done, device, reinterpret_cast<const void *>(k_ai65nl_mmv<WARPS, CG, ID, LUT_MODE>),
        smem_bytes, 50);
    k_ai65nl_mmv<WARPS, CG, ID, LUT_MODE><<<grid, WARPS * 32, smem_bytes, stream>>>(
        W, Xq, Xs, Y, ldy, N, K, idm);
}

template <int WARPS, int CG, bool ID>
static void launch_ai65nl_mmv_lut(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, const ai4k::idmap & idm, int y_blocks, int lut_mode, int device, cudaStream_t stream) {
    if (lut_mode == 0) {
        launch_ai65nl_mmv_impl<WARPS, CG, ID, 0>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    } else if (lut_mode == 2) {
        launch_ai65nl_mmv_impl<WARPS, CG, ID, 2>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    } else {
        launch_ai65nl_mmv_impl<WARPS, CG, ID, 1>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    }
}

template <int BN, bool ID, int STAGES, int LUT_MODE>
static void launch_ai65nl_gemm_v2_impl(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, const ai4k::idmap & idm, int y_blocks, int device, cudaStream_t stream) {
    constexpr int STAGE_BYTES = 8 * 1728 + BN * 128 + BN * 4;
    constexpr int smem_bytes  = ((LUT_MODE == 2) ? 4096 : 0) + STAGES * STAGE_BYTES;
    constexpr int MINB = (BN == 64 && STAGES == 2) ? 2 : 1;
    const int x_blocks = (M + 127) / 128;
    const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(y_blocks));
    static std::atomic<uint32_t> smem_done{0};
    ai65nl_coop_set_smem_once(
        smem_done, device, reinterpret_cast<const void *>(gemm_s8_ai65nl_v2<BN, ID, STAGES, LUT_MODE, MINB>),
        smem_bytes, static_cast<int>(cudaSharedmemCarveoutMaxShared));
    gemm_s8_ai65nl_v2<BN, ID, STAGES, LUT_MODE, MINB><<<grid, 256, smem_bytes, stream>>>(
        W, Xq, Xs, Y, ldy, M, N, K, idm);
}

template <int BN, bool ID, int STAGES>
static void launch_ai65nl_gemm_v2(
        const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y,
        int64_t ldy, int M, int N, int K, const ai4k::idmap & idm, int y_blocks, int lut_mode, int device, cudaStream_t stream) {
    if (lut_mode == 0) {
        launch_ai65nl_gemm_v2_impl<BN, ID, STAGES, 0>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    } else if (lut_mode == 2) {
        launch_ai65nl_gemm_v2_impl<BN, ID, STAGES, 2>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    } else {
        launch_ai65nl_gemm_v2_impl<BN, ID, STAGES, 1>(W, Xq, Xs, Y, ldy, M, N, K, idm, y_blocks, device, stream);
    }
}

#endif // !HIP && !MUSA

void ggml_cuda_mul_mat_ai65nl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_AI65NL);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    GGML_ASSERT((K % 128) == 0 && (M % 16) == 0);

    if (!ai65nl_coop_master_on()) {
        ai65nl_ref_gemm(ctx, src0, reinterpret_cast<const float *>(src1->data),
                        reinterpret_cast<float *>(dst->data), M, T, K);
        return;
    }

    if (ggml_cuda_ai65nl_a16_try(ctx, src0, src1, dst)) {
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (ai65nl_coop_prefill_on() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && M > 0 && T > 0) {
        cudaStream_t stream = ctx.stream();
        const int device = ctx.device;
        const int lut_mode = ai65nl_coop_lut_mode();
        const ai4k::idmap dummy{};

        // Few/mid-token Tensor-Core MMV path:
        //   - Large/huge M >= 4096: T <= MMV_MAXT (default 32, CG=1..4, y_blocks=1).
        //     For 4096 <= M < 32768 at N=33..128, BM64 (BN=64 for 33..64, BN=128 for 65..128) wins cleanly!
        //     For huge M >= 32768 (lm_head), N > 32 goes to BM=128 (1.07-1.44x vs Q6_K).
        //   - Small M < 4096 (2304, 2560): T <= 128 via MMV (CG=6/8, y_blocks=1..2 -> 144-320 CTAs!).
        const int mmv_env = ai65nl_mmv_dense_max_t();
        const int mmv_cap = (M >= 32768) ? std::min(32, mmv_env)
                          : ((M < 4096 && mmv_env >= 32) ? 128 : mmv_env);
        if (ai65nl_mmv_few_on() && T <= mmv_cap) {
            const int nt = static_cast<int>(T);
            ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool(), static_cast<size_t>(nt) * K);
            ggml_cuda_pool_alloc<float>  s_buf(ctx.pool(), static_cast<size_t>(nt) * (K >> 7));
            launch_ai65nl_act_s128(
                reinterpret_cast<const float *>(src1->data), q_buf.get(), s_buf.get(),
                static_cast<int>(K), nt, stream);

            const int nk = static_cast<int>(K >> 7);
            const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
            int cg = 1;
            int y_blocks = 1;
            if (nt <= 32) {
                cg = (nt + 7) >> 3; // 1..4
            } else if (nt <= 48) {
                cg = 6;
            } else if (nt <= 64) {
                cg = 8;
            } else if (nt <= 96) {
                cg = 6;
                y_blocks = 2; // 48 cols/CTA x 2
            } else {
                cg = 8;
                y_blocks = 2; // 64 cols/CTA x 2
            }
            const uint8_t * Wp = reinterpret_cast<const uint8_t *>(src0->data);
            float * Yp = reinterpret_cast<float *>(dst->data);

            if (use3) {
                switch (cg) {
                    case 1: launch_ai65nl_mmv_lut<3, 1, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 2: launch_ai65nl_mmv_lut<3, 2, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 3: launch_ai65nl_mmv_lut<3, 3, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 4: launch_ai65nl_mmv_lut<3, 4, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 6: launch_ai65nl_mmv_lut<3, 6, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    default: launch_ai65nl_mmv_lut<3, 8, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                }
            } else {
                switch (cg) {
                    case 1: launch_ai65nl_mmv_lut<4, 1, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 2: launch_ai65nl_mmv_lut<4, 2, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 3: launch_ai65nl_mmv_lut<4, 3, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 4: launch_ai65nl_mmv_lut<4, 4, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    case 6: launch_ai65nl_mmv_lut<4, 6, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                    default: launch_ai65nl_mmv_lut<4, 8, false>(Wp, q_buf.get(), s_buf.get(), Yp, M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream); break;
                }
            }
            CUDA_CHECK(cudaGetLastError());
            g_ai65_coop_fires[3].fetch_add(1, std::memory_order_relaxed);
            return;
        }

        // Large-batch / prefill GEMM v2 (BM=64/128, BN=64/128, BK=128)
        const int env_bn = ai65nl_coop_bn_override();
        const int env_st = ai65nl_coop_stages_override();

        for (int64_t t0 = 0; t0 < T; t0 += 65535) {
            const int nt = static_cast<int>(std::min<int64_t>(65535, T - t0));
            ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool(), static_cast<size_t>(nt) * K);
            ggml_cuda_pool_alloc<float>  s_buf(ctx.pool(), static_cast<size_t>(nt) * (K >> 7));
            const float * X_chunk = reinterpret_cast<const float *>(src1->data) + t0 * K;
            float       * Y_chunk = reinterpret_cast<float *>(dst->data) + t0 * M;

            launch_ai65nl_act_s128(X_chunk, q_buf.get(), s_buf.get(), static_cast<int>(K), nt, stream);

            const int x_blocks_128 = (static_cast<int>(M) + 127) / 128;
            const int y_blocks_128 = (nt + 127) / 128;
            const int y_blocks_64  = (nt + 63) / 64;
            const bool use_bm64 = ai65nl_coop_bm64_on() && env_bn == 0 &&
                                  M >= 4096 && M < 32768 && nt <= 128;
            const bool use_bm32 = !use_bm64 && ai65nl_coop_bm32_on() && env_bn == 0 &&
                                  M < 4096 && nt <= 256 && (x_blocks_128 * y_blocks_64 < 164);

            if (use_bm64) {
                const int stages = (env_st == 2 || env_st == 3) ? env_st : 2;
                if (nt <= 64) {
                    if (stages == 2) {
                        launch_ai65nl_gemm_v2_bm64<64, 2>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_64, lut_mode, device, stream);
                    } else {
                        launch_ai65nl_gemm_v2_bm64<64, 3>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_64, lut_mode, device, stream);
                    }
                } else {
                    if (stages == 2) {
                        launch_ai65nl_gemm_v2_bm64<128, 2>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_128, lut_mode, device, stream);
                    } else {
                        launch_ai65nl_gemm_v2_bm64<128, 3>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_128, lut_mode, device, stream);
                    }
                }
            } else if (use_bm32) {
                const int stages = (env_st == 2 || env_st == 3) ? env_st : 2;
                if (stages == 2) {
                    launch_ai65nl_gemm_v2_bm32<2>(
                        reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                        M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_64, lut_mode, device, stream);
                } else {
                    launch_ai65nl_gemm_v2_bm32<3>(
                        reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                        M, static_cast<int>(M), nt, static_cast<int>(K), y_blocks_64, lut_mode, device, stream);
                }
            } else {
                const int bn = (env_bn == 64 || env_bn == 128)
                    ? env_bn
                    : ((nt <= 64 || (x_blocks_128 * y_blocks_128 < 82)) ? 64 : 128);
                const int stages = (env_st == 2 || env_st == 3) ? env_st : ((bn == 64) ? 2 : 3);
                const int y_blocks = (nt + bn - 1) / bn;

                if (bn == 64) {
                    if (stages == 2) {
                        launch_ai65nl_gemm_v2<64, false, 2>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream);
                    } else {
                        launch_ai65nl_gemm_v2<64, false, 3>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream);
                    }
                } else {
                    if (stages == 2) {
                        launch_ai65nl_gemm_v2<128, false, 2>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream);
                    } else {
                        launch_ai65nl_gemm_v2<128, false, 3>(
                            reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), Y_chunk,
                            M, static_cast<int>(M), nt, static_cast<int>(K), dummy, y_blocks, lut_mode, device, stream);
                    }
                }
            }
            CUDA_CHECK(cudaGetLastError());
            g_ai65_coop_fires[0].fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
#endif

    ai65nl_ref_gemm(ctx, src0, reinterpret_cast<const float *>(src1->data),
                    reinterpret_cast<float *>(dst->data), M, T, K);
}

void ggml_cuda_mul_mat_id_ai65nl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        float * y_into) {
    GGML_ASSERT(ggml_cuda_ai65nl_supported(dst));
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    if (!ai65nl_coop_master_on()) {
        ai65nl_ref_id(ctx, dst, y_into);
        return;
    }

    if (ggml_cuda_ai65nl_a16_id_try(ctx, dst, y_into)) {
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (ai65nl_coop_prefill_on() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
        const int K        = static_cast<int>(src0->ne[0]);
        const int M        = static_cast<int>(src0->ne[1]);
        const int n_expert = static_cast<int>(src0->ne[2]);
        const int ne11     = static_cast<int>(src1->ne[1]);
        const int n_used   = static_cast<int>(ids->ne[0]);
        const int n_tok    = static_cast<int>(ids->ne[1]);
        const int64_t n_pairs = static_cast<int64_t>(n_used) * n_tok;
        const int64_t n_rows  = static_cast<int64_t>(ne11) * n_tok;
        cudaStream_t stream = ctx.stream();
        const int device    = ctx.device;
        float * const y_out = y_into ? y_into : reinterpret_cast<float *>(dst->data);
        const int lut_mode  = ai65nl_coop_lut_mode();

        // Few-token MoE Tensor-Core MMV (n_tok <= 8, bn = 8): 0 inactive expert CTAs!
        if (ai65nl_mmv_few_on() && n_tok <= 8) {
            const int max_tiles = ai4k::ids_max_tiles(n_expert, n_pairs, 8);
            if (max_tiles <= 65535) {
                ggml_cuda_pool_alloc<int> routing(ctx.pool(), static_cast<size_t>(ai4k::ids_helper_ints(n_expert, n_pairs, max_tiles)));
                const ai4k::idmap idm = ai4k::launch_ids_helper(
                    ids->data, ids->nb[0], ids->nb[1], n_used, n_tok, ne11, n_expert, 8,
                    max_tiles, src0->nb[2], routing.get(), stream,
                    y_into ? nullptr : y_out, M, false, false);

                ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool(), static_cast<size_t>(n_rows) * K);
                ggml_cuda_pool_alloc<float>  s_buf(ctx.pool(), static_cast<size_t>(n_rows) * (K >> 7));
                launch_ai65nl_act_s128(
                    reinterpret_cast<const float *>(src1->data), q_buf.get(), s_buf.get(),
                    K, static_cast<int>(n_rows), stream);

                const int nk = K >> 7;
                const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
                if (use3) {
                    launch_ai65nl_mmv_lut<3, 1, true>(
                        reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                        M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
                } else {
                    launch_ai65nl_mmv_lut<4, 1, true>(
                        reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                        M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
                }
                CUDA_CHECK(cudaGetLastError());
                g_ai65_coop_fires[4].fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        // Prefill MoE GEMM v2 (BM=128, BN=64/128, BK=128, tail_skip)
        const int env_bn = ai65nl_coop_bn_override();
        const int env_st = ai65nl_coop_stages_override();
        const int bn = (env_bn == 64 || env_bn == 128)
            ? env_bn
            : ((n_tok <= 64 || n_pairs < static_cast<int64_t>(64) * n_expert) ? 64 : 128);
        const int stages = (env_st == 2 || env_st == 3) ? env_st : ((bn == 64) ? 2 : 3);
        const int max_tiles = ai4k::ids_max_tiles(n_expert, n_pairs, bn);
        GGML_ASSERT(max_tiles <= 65535);

        ggml_cuda_pool_alloc<int> routing(ctx.pool(), static_cast<size_t>(ai4k::ids_helper_ints(n_expert, n_pairs, max_tiles)));
        const ai4k::idmap idm = ai4k::launch_ids_helper(
            ids->data, ids->nb[0], ids->nb[1], n_used, n_tok, ne11, n_expert, bn,
            max_tiles, src0->nb[2], routing.get(), stream,
            y_into ? nullptr : y_out, M, false, false);

        ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool(), static_cast<size_t>(n_rows) * K);
        ggml_cuda_pool_alloc<float>  s_buf(ctx.pool(), static_cast<size_t>(n_rows) * (K >> 7));
        launch_ai65nl_act_s128(
            reinterpret_cast<const float *>(src1->data), q_buf.get(), s_buf.get(),
            K, static_cast<int>(n_rows), stream);

        if (bn == 64) {
            if (stages == 2) {
                launch_ai65nl_gemm_v2<64, true, 2>(
                    reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                    M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
            } else {
                launch_ai65nl_gemm_v2<64, true, 3>(
                    reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                    M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
            }
        } else {
            if (stages == 2) {
                launch_ai65nl_gemm_v2<128, true, 2>(
                    reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                    M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
            } else {
                launch_ai65nl_gemm_v2<128, true, 3>(
                    reinterpret_cast<const uint8_t *>(src0->data), q_buf.get(), s_buf.get(), y_out,
                    M, M, 0, K, idm, max_tiles, lut_mode, device, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        g_ai65_coop_fires[1].fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif

    ai65nl_ref_id(ctx, dst, y_into);
}
