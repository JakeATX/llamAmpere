// Clean-room online 6-sigma INT8 activation outlier splitting + sparse FP32 sidecar epilogue
// for rotated S128 activations (AI65NL).
//
// Zero spills on SM 8.6, zero host syncs (CUDA-graph safe), zero atomicAdd (100% bit-deterministic
// ascending k_col ordering), zero-cost __any_sync fast skip when a 128-element rotated group has
// no elements exceeding sigma * rms.

#include "ai-act-outlier.cuh"
#include "ai4.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint64_t> g_ai_act_outlier_fires{ 0 };

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

__constant__ uint8_t d_ai_out_mag45[45] = {
     1,  3,  5,  7,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 47, 49, 51, 54, 56, 59, 61,
    64, 67, 70, 73, 76, 79, 82, 86, 90, 94, 98, 103, 108, 114, 121
};

__constant__ uint8_t d_ai_out_bonus11[11] = {
    4, 11, 19, 27, 35, 43, 55, 62, 75, 88, 105
};

static __device__ __forceinline__ float4 ai_out_load_f4(const float * p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

static __device__ __forceinline__ uint32_t ai_out_pack4_s8(const float (&v)[8], int q0, float inv_s) {
    uint32_t w = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int qi = __float2int_rn(v[q0 + b] * inv_s);
        qi = max(-127, min(127, qi));
        w |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (b * 8);
    }
    return w;
}

// Per-128 half-warp (16 lanes x 8 floats = 128 elements) online sigma-RMS outlier extraction
// and AI65NL S128 quantization. Uses explicit 16-lane hw_mask for full ITS warp convergence
// and deterministic fixed per-group slots (ZERO atomicAdd).
static __device__ __forceinline__ void ai_out_split_and_quantize_128(
        float (&v)[8],
        int hl,
        uint32_t hw_mask,
        int tok,
        int u,
        int K,
        float sigma,
        int8_t * __restrict__ Xq,
        float  * __restrict__ Xs,
        ai_act_outlier_entry * __restrict__ out_entries,
        uint8_t  * __restrict__ grp_cnt,
        uint32_t * __restrict__ tok_any) {
    const int64_t nk = static_cast<int64_t>(K >> 7);
    uint8_t written_cnt = 0u;

    // 1. Half-warp sum-of-squares -> RMS
    float sum_sq = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        sum_sq = fmaf(v[q], v[q], sum_sq);
    }
    sum_sq += __shfl_xor_sync(hw_mask, sum_sq, 1, 16);
    sum_sq += __shfl_xor_sync(hw_mask, sum_sq, 2, 16);
    sum_sq += __shfl_xor_sync(hw_mask, sum_sq, 4, 16);
    sum_sq += __shfl_xor_sync(hw_mask, sum_sq, 8, 16);

    const float rms = sqrtf(sum_sq * (1.0f / 128.0f));
    if (rms > AI_ACT_OUTLIER_MIN_RMS) {
        float thr = sigma * rms;
        uint32_t mark_mask = 0u;
        int local_cnt = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (fabsf(v[q]) > thr) {
                mark_mask |= (1u << q);
                local_cnt++;
            }
        }

        // Fast zero-cost skip when no element in the 128-group exceeds sigma * rms.
        if (__any_sync(hw_mask, local_cnt > 0)) {
            int total_cnt = local_cnt;
            total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 1, 16);
            total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 2, 16);
            total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 4, 16);
            total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 8, 16);

            // Chebyshev-safe tightening: for sigma >= 6.0, total_cnt <= 3 < 4 always.
            // Only runs if a caller lowered sigma and raw count exceeded 4 (3.5 * 1.05^16 = 7.64 > 6.0).
            for (int iter = 0; iter < 16 && total_cnt > AI_ACT_OUTLIER_MAX_PER_128; ++iter) {
                thr *= 1.05f;
                mark_mask = 0u;
                local_cnt = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (fabsf(v[q]) > thr) {
                        mark_mask |= (1u << q);
                        local_cnt++;
                    }
                }
                total_cnt = local_cnt;
                total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 1, 16);
                total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 2, 16);
                total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 4, 16);
                total_cnt += __shfl_xor_sync(hw_mask, total_cnt, 8, 16);
            }

            if (total_cnt > 0 && total_cnt <= AI_ACT_OUTLIER_MAX_PER_128) {
                // Exclusive prefix sum across 16 lanes in the half-warp -> strict ascending k_col order
                int excl = local_cnt;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const int up = __shfl_up_sync(hw_mask, excl, d, 16);
                    if (hl >= d) {
                        excl += up;
                    }
                }
                const int lane_off = excl - local_cnt;

                ai_act_outlier_entry * const grp_out =
                    out_entries + (static_cast<int64_t>(tok) * nk + u) * AI_ACT_OUTLIER_MAX_PER_128;
                int wr = lane_off;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if ((mark_mask >> q) & 1u) {
                        grp_out[wr] = {
                            static_cast<uint32_t>(u * 128 + hl * 8 + q),
                            v[q]
                        };
                        v[q] = 0.0f;
                        wr++;
                    }
                }
                written_cnt = static_cast<uint8_t>(total_cnt);
                if (hl == 0) {
                    tok_any[tok] = 1u; // race-free constant store
                }
            }
        }
    }

    if (hl == 0) {
        grp_cnt[static_cast<int64_t>(tok) * nk + u] = written_cnt;
    }

    // 2. Quantize clean 128-element group with tight absmax/127 scale into AI65NL S128 layout.
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 16));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2, 16));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4, 16));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8, 16));

    if (hl == 0) {
        Xs[static_cast<int64_t>(tok) * nk + u] = amax * (1.0f / 127.0f);
    }
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = ai_out_pack4_s8(v, 0, inv_s);
    const uint32_t w1 = ai_out_pack4_s8(v, 4, inv_s);

    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + static_cast<int64_t>(tok) * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai_act_s128_outlier_split_rot256(
        const float          * __restrict__ X,
        int8_t               * __restrict__ Xq,
        float                * __restrict__ Xs,
        ai_act_outlier_entry * __restrict__ out_entries,
        uint8_t              * __restrict__ grp_cnt,
        uint32_t             * __restrict__ tok_any,
        int K,
        int T,
        float sigma) {
    const int nblocks = K >> 8;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int g_warp  = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * nblocks) {
        return;
    }
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t x_base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 256 + lane * 8;

    const float4 f0 = ai_out_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = ai_out_load_f4(X + x_base + 4, ALIGNED16);

    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase   = (lane & 3) << 3;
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

    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    const uint32_t hw_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;

    ai_out_split_and_quantize_128(v, hl, hw_mask, tok, u, K, sigma, Xq, Xs, out_entries, grp_cnt, tok_any);
}

template <bool ALIGNED16>
static __global__ void __launch_bounds__(256) k_ai_act_s128_outlier_split_rot128(
        const float          * __restrict__ X,
        int8_t               * __restrict__ Xq,
        float                * __restrict__ Xs,
        ai_act_outlier_entry * __restrict__ out_entries,
        uint8_t              * __restrict__ grp_cnt,
        uint32_t             * __restrict__ tok_any,
        int K,
        int T,
        float sigma) {
    const int nblocks = K >> 7;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int hl      = tid & 15;
    const int g_hw    = blockIdx.x * (blockDim.x >> 4) + (tid >> 4);
    if (g_hw >= T * nblocks) {
        return;
    }
    const int tok = g_hw / nblocks;
    const int blk = g_hw - tok * nblocks;
    const int64_t x_base = static_cast<int64_t>(tok) * K + static_cast<int64_t>(blk) * 128 + hl * 8;

    const float4 f0 = ai_out_load_f4(X + x_base,     ALIGNED16);
    const float4 f1 = ai_out_load_f4(X + x_base + 4, ALIGNED16);

    const uint32_t sw = ai4_dev_sign_bits[hl >> 2];
    const int sbase   = (hl & 3) << 3;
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

    const uint32_t hw_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;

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
            const float o = __shfl_xor_sync(hw_mask, v[q], m, 16);
            v[q] = (hl & m) ? (o - v[q]) : (v[q] + o);
        }
    }

    ai_out_split_and_quantize_128(v, hl, hw_mask, tok, blk, K, sigma, Xq, Xs, out_entries, grp_cnt, tok_any);
}

// Sparse FP32 outlier correction epilogue for AI65NL dense weights W[M, K].
// 128 threads = 8 slabs (128 output rows) per CTA; immediate early exit when tok_any[tok] == 0.
// Scans 32 groups per iteration (32 * 4 = 128 max entries) in strictly ascending k_col order
// for 100% bit-deterministic accumulation across runs.
static __global__ void __launch_bounds__(128) k_ai65nl_outlier_epilogue(
        const uint8_t              * __restrict__ W,
        const ai_act_outlier_entry * __restrict__ out_entries,
        const uint8_t              * __restrict__ grp_cnt,
        const uint32_t             * __restrict__ tok_any,
        float                      * __restrict__ Y,
        int M,
        int K) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok_any[tok] == 0u) {
        return;
    }

    const int tid = threadIdx.x;
    const int m   = static_cast<int>(blockIdx.x) * 128 + tid;
    const bool live_row = (m < M);
    const int     nk    = K >> 7;
    const int64_t nk64  = static_cast<int64_t>(nk);
    const int64_t slab  = m >> 4;
    const int     r     = m & 15;
    const uint8_t * const W_slab = live_row ? (W + slab * nk64 * AI65NL_UNIT_BYTES) : nullptr;

    __shared__ uint32_t s_kcol[128];
    __shared__ float    s_val[128];
    __shared__ uint32_t s_chunk_n;

    const uint8_t * const tok_gcnt = grp_cnt + static_cast<int64_t>(tok) * nk64;
    const ai_act_outlier_entry * const tok_out =
        out_entries + static_cast<int64_t>(tok) * nk64 * AI_ACT_OUTLIER_MAX_PER_128;

    float acc = 0.0f;
    for (int u_base = 0; u_base < nk; u_base += 32) {
        if (tid < 32) {
            const int u = u_base + tid;
            uint32_t c = (u < nk) ? static_cast<uint32_t>(tok_gcnt[u]) : 0u;
            if (c > static_cast<uint32_t>(AI_ACT_OUTLIER_MAX_PER_128)) {
                c = static_cast<uint32_t>(AI_ACT_OUTLIER_MAX_PER_128);
            }
            uint32_t excl = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, excl, d);
                if (tid >= d) {
                    excl += up;
                }
            }
            const uint32_t lane_off = excl - c;
            if (tid == 31) {
                s_chunk_n = excl;
            }
            if (c > 0u) {
                const ai_act_outlier_entry * const g_out =
                    tok_out + static_cast<int64_t>(u) * AI_ACT_OUTLIER_MAX_PER_128;
                for (uint32_t s = 0u; s < c; ++s) {
                    const ai_act_outlier_entry e = g_out[s];
                    s_kcol[lane_off + s] = e.k_col;
                    s_val[lane_off + s]  = e.val;
                }
            }
        }
        __syncthreads();

        const uint32_t chunk_n = s_chunk_n;
        if (chunk_n > 0u && live_row) {
            for (uint32_t idx = 0u; idx < chunk_n; ++idx) {
                const uint32_t k_col = s_kcol[idx];
                const float    val   = s_val[idx];
                const int64_t  u     = static_cast<int64_t>(k_col >> 7);
                const int      lk    = static_cast<int>(k_col & 127u);
                const int      h     = lk >> 6;
                const int      p     = (lk & 63) >> 1;
                const int      sec   = lk & 1;

                const uint8_t * const unit = W_slab + u * AI65NL_UNIT_BYTES;
                const int d_off     = (u & 1) ? 0 : 1664;
                const int words_off = (u & 1) ? 32 : 0;

                const float dr = __half2float(__ldg(reinterpret_cast<const half *>(unit + d_off) + r));
                const uint32_t * const hw = reinterpret_cast<const uint32_t *>(unit + words_off)
                                            + h * AI65NL_WORDS_PER_HALF * AI65NL_SLAB_ROWS + r;

                const int bpos = p * 13;
                const int wi   = bpos >> 5;
                const int sh   = bpos & 31;
                uint32_t code  = __ldg(hw + wi * AI65NL_SLAB_ROWS) >> sh;
                if (sh + 13 > 32) {
                    code |= __ldg(hw + (wi + 1) * AI65NL_SLAB_ROWS) << (32 - sh);
                }
                code &= 0x1FFFu;

                const uint32_t u11 = code & 0x7FFu;
                const uint32_t s0  = (code >> 11) & 1u;
                const uint32_t s1  = (code >> 12) & 1u;

                uint32_t m0, m1;
                if (u11 < 2025u) {
                    const uint32_t q_div = (u11 * 1457u) >> 16;
                    m0 = d_ai_out_mag45[u11 - q_div * 45u];
                    m1 = d_ai_out_mag45[q_div];
                } else if (u11 < 2036u) {
                    m0 = AI65NL_BONUS_HI;
                    m1 = d_ai_out_bonus11[u11 - 2025u];
                } else if (u11 < 2047u) {
                    m0 = d_ai_out_bonus11[u11 - 2036u];
                    m1 = AI65NL_BONUS_HI;
                } else {
                    m0 = AI65NL_BONUS_HI;
                    m1 = AI65NL_BONUS_HI;
                }

                const uint32_t mag = sec ? m1 : m0;
                const uint32_t neg = sec ? s1 : s0;
                const float w_val  = dr * (neg ? -static_cast<float>(mag) : static_cast<float>(mag));
                acc = fmaf(w_val, val, acc);
            }
        }
        __syncthreads();
    }

    if (live_row) {
        Y[static_cast<int64_t>(tok) * M + m] += acc;
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_ai_act_outlier_split_on() {
    static const bool on = []() {
        const char * e = std::getenv("GGML_CUDA_AI_ACT_OUTLIER_SPLIT");
        const bool enabled = (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
        if (enabled) {
            std::atexit(ggml_cuda_ai_act_outlier_log_stats);
        }
        return enabled;
    }();
    return on;
}

float ggml_cuda_ai_act_outlier_sigma() {
    static const float s = []() {
        const char * e = std::getenv("GGML_CUDA_AI_ACT_OUTLIER_SIGMA");
        float v = 6.0f;
        if (e != nullptr && e[0] != '\0') {
            char * end = nullptr;
            const float parsed = std::strtof(e, &end);
            if (end != e && *end == '\0' && std::isfinite(parsed) && parsed > 0.0f) {
                v = parsed;
            } else {
                std::fprintf(stderr, "[ai-act-outlier] invalid GGML_CUDA_AI_ACT_OUTLIER_SIGMA='%s'; falling back to 6.0\n", e);
            }
        }
        if (v < 3.5f) {
            std::fprintf(stderr, "[ai-act-outlier] clamping GGML_CUDA_AI_ACT_OUTLIER_SIGMA=%.4g to 3.5\n", static_cast<double>(v));
            v = 3.5f;
        }
        if (v > 20.0f) {
            std::fprintf(stderr, "[ai-act-outlier] clamping GGML_CUDA_AI_ACT_OUTLIER_SIGMA=%.4g to 20.0\n", static_cast<double>(v));
            v = 20.0f;
        }
        return v;
    }();
    return s;
}

uint64_t ggml_cuda_ai_act_outlier_fire_count() {
    return g_ai_act_outlier_fires.load(std::memory_order_relaxed);
}

void ggml_cuda_ai_act_outlier_fire_reset() {
    g_ai_act_outlier_fires.store(0, std::memory_order_relaxed);
}

void ggml_cuda_ai_act_outlier_log_stats() {
    if (!ggml_cuda_ai_act_outlier_split_on()) {
        return;
    }
    static std::atomic<bool> logged{ false };
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t fires = g_ai_act_outlier_fires.load(std::memory_order_relaxed);
    std::fprintf(stderr, "[ai-act-outlier] GGML_CUDA_AI_ACT_OUTLIER_SPLIT=1 sigma=%.2f fires=%llu\n",
        static_cast<double>(ggml_cuda_ai_act_outlier_sigma()),
        static_cast<unsigned long long>(fires));
}

void ggml_cuda_ai65nl_launch_act_s128_outlier_split(
        const float          * X,
        int8_t               * Xq,
        float                * Xs,
        ai_act_outlier_entry * out_entries,
        uint8_t              * grp_cnt,
        uint32_t             * tok_any,
        int K,
        int T,
        float sigma,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (T <= 0 || K <= 0) {
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(tok_any, 0, static_cast<size_t>(T) * sizeof(uint32_t), stream));

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    if ((K & 255) == 0) {
        const int tot_warps = T * (K >> 8);
        const int nthr      = (tot_warps <= 82) ? 32 : 256;
        const int w_cta     = nthr >> 5;
        const int blocks    = (tot_warps + w_cta - 1) / w_cta;
        if (aligned16) {
            k_ai_act_s128_outlier_split_rot256<true ><<<blocks, nthr, 0, stream>>>(
                X, Xq, Xs, out_entries, grp_cnt, tok_any, K, T, sigma);
        } else {
            k_ai_act_s128_outlier_split_rot256<false><<<blocks, nthr, 0, stream>>>(
                X, Xq, Xs, out_entries, grp_cnt, tok_any, K, T, sigma);
        }
    } else {
        const int tot_hw = T * (K >> 7);
        const int nthr   = (tot_hw <= 164) ? 32 : 256;
        const int hw_cta = nthr >> 4;
        const int blocks = (tot_hw + hw_cta - 1) / hw_cta;
        if (aligned16) {
            k_ai_act_s128_outlier_split_rot128<true ><<<blocks, nthr, 0, stream>>>(
                X, Xq, Xs, out_entries, grp_cnt, tok_any, K, T, sigma);
        } else {
            k_ai_act_s128_outlier_split_rot128<false><<<blocks, nthr, 0, stream>>>(
                X, Xq, Xs, out_entries, grp_cnt, tok_any, K, T, sigma);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai_act_outlier_fires.fetch_add(1, std::memory_order_relaxed);
#else
    GGML_UNUSED_VARS(X, Xq, Xs, out_entries, grp_cnt, tok_any, K, T, sigma, stream);
    GGML_ABORT("ai-act-outlier AI65NL kernel is NVIDIA CUDA only");
#endif
}

void ggml_cuda_ai65nl_launch_outlier_epilogue(
        const uint8_t              * W,
        const ai_act_outlier_entry * out_entries,
        const uint8_t              * grp_cnt,
        const uint32_t             * tok_any,
        float                      * Y,
        int M,
        int T,
        int K,
        cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (M <= 0 || T <= 0 || K <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((M + 127) / 128), static_cast<unsigned>(T), 1u);
    k_ai65nl_outlier_epilogue<<<grid, 128, 0, stream>>>(
        W, out_entries, grp_cnt, tok_any, Y, M, K);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(W, out_entries, grp_cnt, tok_any, Y, M, T, K, stream);
    GGML_ABORT("ai-act-outlier AI65NL epilogue is NVIDIA CUDA only");
#endif
}
