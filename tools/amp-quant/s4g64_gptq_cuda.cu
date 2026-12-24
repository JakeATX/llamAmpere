#include "s4g64_gptq_cuda.h"

#include "../../ggml/src/ggml-s4g64-impl.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#define S4Q_CU_CHECK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "[s4g64-gptq] CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

#define S4Q_CUBLAS_CHECK(x) do { \
    cublasStatus_t s_ = (x); \
    if (s_ != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[s4g64-gptq] cuBLAS error %d at %s:%d\n", (int) s_, __FILE__, __LINE__); \
        return false; \
    } \
} while (0)

namespace {

static constexpr int8_t H_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

__constant__ static int8_t C_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct BlockNvfp4Raw {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4Raw) == 36, "BlockNvfp4Raw size must be 36 bytes");

static __host__ __device__ __forceinline__ float ue4m3_to_fp32_hd(uint8_t x) {
    const uint32_t ux = (uint32_t) x;
    const uint32_t u = (ux == 0x7Fu) ? 0u : (ux & 0x7Fu);
    const uint32_t is_sub = (u < 8u);
    const uint32_t bits = (u << 20) + (is_sub ? 0x3C000000u : 0x3B800000u);
    float val = 0.0f;
    memcpy(&val, &bits, sizeof(val));
    return val - (is_sub ? 0.0078125f : 0.0f);
}

static __host__ __device__ __forceinline__ uint8_t fp32_to_ue4m3_hd(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x > 448.0f) {
        x = 448.0f;
    }
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    const int fp32_exp = ((int) ((bits >> 23) & 0xFFu)) - 127;
    const int fp32_man = (int) ((bits >> 20) & 0x7u);
    int ue4m3_exp = fp32_exp + 7;
    if (ue4m3_exp <= 0) {
        int man = (int) (x * 512.0f + 0.5f);
        if (man > 7) man = 7;
        if (man < 1) return 0u;
        return (uint8_t) man;
    }
    if (ue4m3_exp >= 15) {
        return 0x7Eu;
    }
    const int round_bit = (int) ((bits >> 19) & 1u);
    int ue4m3_man = fp32_man + round_bit;
    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ++ue4m3_exp;
        if (ue4m3_exp >= 15) {
            return 0x7Eu;
        }
    }
    return (uint8_t) ((ue4m3_exp << 3) | ue4m3_man);
}

static __host__ __device__ __forceinline__ uint8_t best_index_mxfp4_hd(float x, float e, const int8_t * kv) {
    uint8_t best_i = 0u;
    float best_err = fabsf((float) kv[0] * e - x);
    for (uint8_t i = 1u; i < 16u; ++i) {
        const float err = fabsf((float) kv[i] * e - x);
        if (err < best_err) {
            best_err = err;
            best_i = i;
        }
    }
    return best_i;
}

static __host__ __device__ __forceinline__ int8_t round_clamp_s4_hd(float v, bool allow_neg8) {
    const float q_min_f = allow_neg8 ? -8.0f : -7.0f;
    const float vc = v < q_min_f ? q_min_f : (v > 7.0f ? 7.0f : v);
    const int q_min = allow_neg8 ? -8 : -7;
    int q = (int) rintf(vc);
    if (q > 7) q = 7;
    if (q < q_min) q = q_min;
    return (int8_t) q;
}

static __host__ __device__ __forceinline__ float hd_fp16_to_fp32(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    return s4g64_fp16_to_fp32(h);
#endif
}

static __host__ __device__ __forceinline__ uint16_t hd_fp32_to_fp16_pos(float x) {
    if (!(x > 0.0f) || !isfinite(x)) return 0u;
#ifdef __CUDA_ARCH__
    const __half h = __float2half_rn(x);
    uint16_t bits = __half_as_ushort(h);
#else
    uint16_t bits = s4g64_fp32_to_fp16(x);
#endif
    if ((bits & 0x7FFFu) >= 0x7C00u) bits = 0x7BFFu;
    return bits;
}

static __host__ __device__ __forceinline__ void push_s4_cand(
        uint16_t * cand_dh,
        float    * cand_score,
        int      & n_cand,
        uint16_t   dh,
        float      sc_val) {
    if (dh == 0u || n_cand >= 14) return;
    for (int p = 0; p < n_cand; ++p) {
        if (cand_dh[p] == dh) return;
    }
    cand_dh[n_cand] = dh;
    cand_score[n_cand] = sc_val;
    ++n_cand;
}

static __host__ __device__ double run_s4_for_dh(
        const float * __restrict__ y0,
        const float * __restrict__ U_sub,
        const float * __restrict__ D_sub,
        bool                       allow_neg8,
        bool                       intra_gptq,
        uint16_t                   dh,
        bool                       write_out,
        int8_t *      __restrict__ q_dst,
        float *       __restrict__ wh_dst) {
    const float ds = hd_fp16_to_fp32(dh);
    const float inv = 1.0f / ds;
    float y_cur[64];
    for (int i = 0; i < 64; ++i) y_cur[i] = y0[i];
    double err = 0.0;
    for (int c = 0; c < 64; ++c) {
        const float wt = (D_sub != nullptr) ? fmaxf(D_sub[c], 0.0f) : 1.0f;
        const int8_t q = round_clamp_s4_hd(y_cur[c] * inv, allow_neg8);
        const float wh = (float) q * ds;
        if (write_out) {
            q_dst[c] = q;
            wh_dst[c] = wh;
        }
        const double diff = (double) y_cur[c] - (double) wh;
        err += (double) wt * diff * diff;
        if (intra_gptq && U_sub != nullptr && c + 1 < 64) {
            const float e_orig = y0[c] - wh;
            const float * urow = U_sub + c * 64;
            for (int c2 = c + 1; c2 < 64; ++c2) {
                y_cur[c2] += e_orig * urow[c2];
            }
        }
    }
    return err;
}

static __host__ __device__ __forceinline__ void push_ue_cand(uint8_t * cands, int & n_cand, uint8_t ue) {
    if (ue == 0u || n_cand >= 8) return;
    for (int p = 0; p < n_cand; ++p) {
        if (cands[p] == ue) return;
    }
    cands[n_cand++] = ue;
}

// Intra-64 forward-quantization core (identical math on GPU & CPU).
// Given y0[64], optional U_sub[64*64] (upper unit-triangular) and D_sub[64] (positive curvature weights):
// picks optimal IEEE FP16 scale dh, runs exact 64-step intra-block GPTQ/LDLQ, outputs dh, q[64], wh[64].
static __host__ __device__ void encode_s4g64_blk64_core(
        const float * __restrict__ y0,
        const float * __restrict__ U_sub,
        const float * __restrict__ D_sub,
        bool allow_neg8,
        bool intra_gptq,
        uint16_t & out_dh,
        int8_t   * __restrict__ out_q,
        float    * __restrict__ out_wh) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (!isfinite(y0[i])) {
            out_dh = 0u;
            for (int j = 0; j < 64; ++j) { out_q[j] = 0; out_wh[j] = 0.0f; }
            return;
        }
        const float a = fabsf(y0[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        out_dh = 0u;
        for (int j = 0; j < 64; ++j) { out_q[j] = 0; out_wh[j] = 0.0f; }
        return;
    }

    static constexpr float CLIPS[7] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f };
    uint16_t cand_dh[14];
    float    cand_score[14];
    int n_cand = 0;

    for (int c = 0; c < 7; ++c) {
        const float d0 = (amax * CLIPS[c]) / 7.0f;
        const uint16_t dh0 = hd_fp32_to_fp16_pos(d0);
        if (dh0 == 0u) continue;
        const float ds0 = hd_fp16_to_fp32(dh0);
        const float inv0 = 1.0f / ds0;
        double sum_wq = 0.0, sum_qq = 0.0, sse0 = 0.0;
        for (int i = 0; i < 64; ++i) {
            const float wt = (D_sub != nullptr) ? fmaxf(D_sub[i], 0.0f) : 1.0f;
            const int8_t q = round_clamp_s4_hd(y0[i] * inv0, allow_neg8);
            const double diff = (double) y0[i] - (double) ds0 * (double) q;
            sse0   += (double) wt * diff * diff;
            sum_wq += (double) wt * (double) y0[i] * (double) q;
            sum_qq += (double) wt * (double) q * (double) q;
        }
        push_s4_cand(cand_dh, cand_score, n_cand, dh0, (float) sse0);
        if (sum_qq > 0.0 && sum_wq > 0.0) {
            const uint16_t dh_ls = hd_fp32_to_fp16_pos((float) (sum_wq / sum_qq));
            if (dh_ls != 0u && dh_ls != dh0) {
                const float dsl = hd_fp16_to_fp32(dh_ls);
                const float invl = 1.0f / dsl;
                double ssel = 0.0;
                for (int i = 0; i < 64; ++i) {
                    const float wt = (D_sub != nullptr) ? fmaxf(D_sub[i], 0.0f) : 1.0f;
                    const int8_t q = round_clamp_s4_hd(y0[i] * invl, allow_neg8);
                    const double diff = (double) y0[i] - (double) dsl * (double) q;
                    ssel += (double) wt * diff * diff;
                }
                push_s4_cand(cand_dh, cand_score, n_cand, dh_ls, (float) ssel);
            }
        }
    }

    // Sort shortlist by initial weighted SSE, keep top 4
    for (int i = 0; i < n_cand; ++i) {
        for (int j = i + 1; j < n_cand; ++j) {
            if (cand_score[j] < cand_score[i]) {
                uint16_t td = cand_dh[i]; cand_dh[i] = cand_dh[j]; cand_dh[j] = td;
                float ts = cand_score[i]; cand_score[i] = cand_score[j]; cand_score[j] = ts;
            }
        }
    }
    if (n_cand == 0) {
        const uint16_t fallback_dh = hd_fp32_to_fp16_pos(amax / 7.0f);
        if (fallback_dh == 0u) {
            out_dh = 0u;
            for (int j = 0; j < 64; ++j) { out_q[j] = 0; out_wh[j] = 0.0f; }
            return;
        }
        cand_dh[0] = fallback_dh;
        n_cand = 1;
    }

    const int n_eval = (intra_gptq && U_sub != nullptr) ? ((n_cand < 4) ? n_cand : 4) : n_cand;

    double best_err = 1e300;
    uint16_t best_dh = cand_dh[0];

    for (int k = 0; k < n_eval; ++k) {
        const double err = run_s4_for_dh(y0, U_sub, D_sub, allow_neg8, intra_gptq, cand_dh[k], false, nullptr, nullptr);
        if (err < best_err) {
            best_err = err;
            best_dh = cand_dh[k];
        }
    }

    run_s4_for_dh(y0, U_sub, D_sub, allow_neg8, intra_gptq, best_dh, true, out_q, out_wh);

    // One post-LDLQ LS refinement pass on chosen scale (re-generating codes strictly against stored dh)
    if (intra_gptq && U_sub != nullptr) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 64; ++i) {
            const float wt = (D_sub != nullptr) ? fmaxf(D_sub[i], 0.0f) : 1.0f;
            num += (double) wt * (double) y0[i] * (double) out_q[i];
            den += (double) wt * (double) out_q[i] * (double) out_q[i];
        }
        if (den > 0.0 && num > 0.0) {
            const uint16_t dh_ref = hd_fp32_to_fp16_pos((float) (num / den));
            if (dh_ref != 0u && dh_ref != best_dh) {
                const double err = run_s4_for_dh(y0, U_sub, D_sub, allow_neg8, intra_gptq, dh_ref, false, nullptr, nullptr);
                if (err < best_err) {
                    best_dh = dh_ref;
                    run_s4_for_dh(y0, U_sub, D_sub, allow_neg8, intra_gptq, dh_ref, true, out_q, out_wh);
                }
            }
        }
    }

    out_dh = best_dh;
}

// Intra-64 NVFP4 encoder (4 sequential 16-weight sub-blocks inside the 64-col Schur complement).
static __host__ __device__ void encode_nvfp4_blk64_core(
        const float * __restrict__ y0,
        const float * __restrict__ U_sub,
        const float * __restrict__ D_sub,
        const int8_t * __restrict__ kv,
        bool intra_gptq,
        uint8_t * __restrict__ out_d4,
        uint8_t * __restrict__ out_qs32,
        float   * __restrict__ out_wh) {
    float y_cur[64];
    for (int i = 0; i < 64; ++i) y_cur[i] = y0[i];

    for (int s = 0; s < 4; ++s) {
        const int off = s * 16;
        float amax = 0.0f;
        bool bad = false;
        for (int j = 0; j < 16; ++j) {
            const float v = y_cur[off + j];
            if (!isfinite(v)) { bad = true; break; }
            const float a = fabsf(v);
            if (a > amax) amax = a;
        }
        if (bad || !(amax > 0.0f)) {
            out_d4[s] = 0u;
            for (int j = 0; j < 8; ++j) out_qs32[s * 8 + j] = 0u;
            for (int j = 0; j < 16; ++j) out_wh[off + j] = 0.0f;
            continue;
        }

        static constexpr float NV_CLIPS[4] = { 1.00f, 0.95f, 0.90f, 0.85f };
        uint8_t cands[8];
        int n_cand = 0;

        const uint8_t ue_base = fp32_to_ue4m3_hd(amax / 6.0f);
        push_ue_cand(cands, n_cand, ue_base);
        if (ue_base > 0u && ue_base < 0x7Eu) push_ue_cand(cands, n_cand, (uint8_t) (ue_base + 1u));
        for (int ci = 1; ci < 4; ++ci) {
            push_ue_cand(cands, n_cand, fp32_to_ue4m3_hd((amax * NV_CLIPS[ci]) / 6.0f));
        }

        // Add one weighted least-squares UE4M3 candidate from base grid
        if (ue_base > 0u) {
            const float d0 = ue4m3_to_fp32_hd(ue_base);
            double num = 0.0, den = 0.0;
            for (int j = 0; j < 16; ++j) {
                const float wt = (D_sub != nullptr) ? fmaxf(D_sub[off + j], 0.0f) : 1.0f;
                const uint8_t idx = best_index_mxfp4_hd(y_cur[off + j], d0, kv);
                const float qv = (float) kv[idx];
                num += (double) wt * (double) y_cur[off + j] * (double) qv;
                den += (double) wt * (double) qv * (double) qv;
            }
            if (den > 0.0 && num > 0.0) {
                // ue4m3_to_fp32 returns 0.5 * E4M3_val -> E4M3_val = 2.0 * d_ls
                push_ue_cand(cands, n_cand, fp32_to_ue4m3_hd((float) (2.0 * (num / den))));
            }
        }

        if (n_cand == 0) {
            out_d4[s] = 0u;
            for (int j = 0; j < 8; ++j) out_qs32[s * 8 + j] = 0u;
            for (int j = 0; j < 16; ++j) out_wh[off + j] = 0.0f;
            continue;
        }

        double best_err = 1e300;
        uint8_t best_ue = cands[0];

        for (int k = 0; k < n_cand; ++k) {
            const uint8_t ue = cands[k];
            const float d = ue4m3_to_fp32_hd(ue);
            if (!(d > 0.0f)) continue;
            float y_sub[16];
            for (int j = 0; j < 16; ++j) y_sub[j] = y_cur[off + j];

            double err = 0.0;
            for (int j = 0; j < 16; ++j) {
                const float wt = (D_sub != nullptr) ? fmaxf(D_sub[off + j], 0.0f) : 1.0f;
                const uint8_t idx = best_index_mxfp4_hd(y_sub[j], d, kv);
                const float wh = (float) kv[idx] * d;
                const double diff = (double) y_sub[j] - (double) wh;
                err += (double) wt * diff * diff;
                if (intra_gptq && U_sub != nullptr && j + 1 < 16) {
                    const float e_orig = y0[off + j] - wh;
                    const float * urow = U_sub + (off + j) * 64 + off;
                    for (int j2 = j + 1; j2 < 16; ++j2) {
                        y_sub[j2] += e_orig * urow[j2];
                    }
                }
            }
            if (err < best_err) {
                best_err = err;
                best_ue = ue;
            }
        }

        // Emit winning candidate directly (no per-thread idx_tmp/best_idx/wh_tmp/best_sub_wh arrays!)
        out_d4[s] = best_ue;
        const float d_win = ue4m3_to_fp32_hd(best_ue);
        float y_sub[16];
        for (int j = 0; j < 16; ++j) y_sub[j] = y_cur[off + j];
        uint8_t best_idx[16];
        for (int j = 0; j < 16; ++j) {
            const uint8_t idx = (d_win > 0.0f) ? best_index_mxfp4_hd(y_sub[j], d_win, kv) : 0u;
            const float wh = (float) kv[idx] * d_win;
            best_idx[j] = idx;
            out_wh[off + j] = wh;
            if (intra_gptq && U_sub != nullptr && j + 1 < 16) {
                const float e_orig = y0[off + j] - wh;
                const float * urow = U_sub + (off + j) * 64 + off;
                for (int j2 = j + 1; j2 < 16; ++j2) {
                    y_sub[j2] += e_orig * urow[j2];
                }
            }
        }
        for (int j = 0; j < 8; ++j) {
            out_qs32[s * 8 + j] = (uint8_t) ((best_idx[j] & 0x0Fu) | ((best_idx[j + 8] & 0x0Fu) << 4));
        }
        // Propagate sub-block s residuals into remaining sub-blocks (s+1 .. 3) inside this 64-col block!
        if (intra_gptq && U_sub != nullptr && s + 1 < 4) {
            for (int j = 0; j < 16; ++j) {
                const float e_orig = y0[off + j] - out_wh[off + j];
                const float * urow = U_sub + (off + j) * 64;
                for (int c2 = (s + 1) * 16; c2 < 64; ++c2) {
                    y_cur[c2] += e_orig * urow[c2];
                }
            }
        }
    }
}

// Device kernels for batched [M, 64] block encode + error extraction and fast slab packing
__global__ void k_s4g64_encode_blk64(
        const float * __restrict__ W_orig,
        const float * __restrict__ Y,
        const float * __restrict__ U_sub64,
        const float * __restrict__ D_sub64,
        int64_t M,
        int64_t K,
        int64_t bk,
        bool allow_neg8,
        bool intra_gptq,
        uint16_t * __restrict__ dh_out,
        int8_t   * __restrict__ q_out,
        float    * __restrict__ err_out) {
    __shared__ float s_U[64 * 64];
    __shared__ float s_D[64];

    const int tid = (int) threadIdx.x;
    if (U_sub64 != nullptr) {
        const float * U_src = U_sub64 + (size_t) bk * 64u * 64u;
        for (int i = tid; i < 64 * 64; i += blockDim.x) {
            s_U[i] = U_src[i];
        }
    }
    if (D_sub64 != nullptr) {
        const float * D_src = D_sub64 + (size_t) bk * 64u;
        if (tid < 64) s_D[tid] = D_src[tid];
    }
    __syncthreads();

    const int64_t r = (int64_t) blockIdx.x * blockDim.x + tid;
    if (r >= M) return;

    const int64_t col0 = bk * 64;
    const float * yr = Y + (size_t) r * (size_t) K + (size_t) col0;
    const float * wr = W_orig + (size_t) r * (size_t) K + (size_t) col0;

    float y0[64];
    for (int i = 0; i < 64; ++i) y0[i] = yr[i];

    uint16_t dh = 0u;
    int8_t q[64];
    float wh[64];
    encode_s4g64_blk64_core(
        y0,
        (U_sub64 != nullptr && intra_gptq) ? s_U : nullptr,
        (D_sub64 != nullptr) ? s_D : nullptr,
        allow_neg8,
        intra_gptq,
        dh, q, wh);

    dh_out[(size_t) bk * (size_t) M + (size_t) r] = dh;
    int8_t * qdst = q_out + ((size_t) bk * (size_t) M + (size_t) r) * 64u;
    float  * edst = err_out + (size_t) r * 64u;
    for (int i = 0; i < 64; ++i) {
        qdst[i] = q[i];
        edst[i] = wr[i] - wh[i];
    }
}

__global__ void k_s4g64_pack_slabs(
        const uint16_t * __restrict__ dh_all,
        const int8_t   * __restrict__ q_all,
        uint8_t        * __restrict__ dst_slabs,
        int64_t M,
        int64_t K) {
    const int64_t nu   = K / 64;
    const int64_t bk   = (int64_t) blockIdx.x;
    const int64_t slab = (int64_t) blockIdx.y;
    const int     tid  = (int) threadIdx.x; // 0..127 -> 4 planes x 32 lanes

    uint8_t * unit = dst_slabs + ((size_t) slab * (size_t) nu + (size_t) bk) * S4G64_UNIT_BYTES;
    if (tid < 16) {
        reinterpret_cast<uint16_t *>(unit)[tid] = dh_all[(size_t) bk * (size_t) M + (size_t) (slab * 16 + tid)];
    }

    const int plane = tid >> 5;
    const int lane  = tid & 31;
    const int r_hi  = plane & 1;
    const int h     = plane >> 1;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int r     = (r_hi << 3) | g;

    const int8_t * q_row = q_all + ((size_t) bk * (size_t) M + (size_t) (slab * 16 + r)) * 64u;
    uint32_t word = 0u;
    for (int nib = 0; nib < 8; ++nib) {
        const int kp = (h << 5) | (t << 3) | nib;
        const int k_log = (kp & 32) | ((kp & 1) << 4) | ((kp & 31) >> 1);
        const uint32_t u4 = (uint32_t) q_row[k_log] & 0xFu;
        word |= (u4 << (4 * nib));
    }
    reinterpret_cast<uint32_t *>(unit + S4G64_SCALE_BYTES)[tid] = word;
}

__global__ void k_nvfp4_encode_blk64(
        const float * __restrict__ W_orig,
        const float * __restrict__ Y,
        const float * __restrict__ U_sub64,
        const float * __restrict__ D_sub64,
        int64_t M,
        int64_t K,
        int64_t bk,
        bool intra_gptq,
        uint8_t * __restrict__ dst_blocks,
        float   * __restrict__ err_out) {
    __shared__ float s_U[64 * 64];
    __shared__ float s_D[64];

    const int tid = (int) threadIdx.x;
    if (U_sub64 != nullptr) {
        const float * U_src = U_sub64 + (size_t) bk * 64u * 64u;
        for (int i = tid; i < 64 * 64; i += blockDim.x) {
            s_U[i] = U_src[i];
        }
    }
    if (D_sub64 != nullptr) {
        const float * D_src = D_sub64 + (size_t) bk * 64u;
        if (tid < 64) s_D[tid] = D_src[tid];
    }
    __syncthreads();

    const int64_t r = (int64_t) blockIdx.x * blockDim.x + tid;
    if (r >= M) return;

    const int64_t nb = K / 64;
    const int64_t col0 = bk * 64;
    const float * yr = Y + (size_t) r * (size_t) K + (size_t) col0;
    const float * wr = W_orig + (size_t) r * (size_t) K + (size_t) col0;

    float y0[64];
    for (int i = 0; i < 64; ++i) y0[i] = yr[i];

    BlockNvfp4Raw * blk = reinterpret_cast<BlockNvfp4Raw *>(dst_blocks) + (size_t) r * (size_t) nb + (size_t) bk;
    float wh[64];
    encode_nvfp4_blk64_core(
        y0,
        (U_sub64 != nullptr && intra_gptq) ? s_U : nullptr,
        (D_sub64 != nullptr) ? s_D : nullptr,
        C_KVALUES_MXFP4,
        intra_gptq,
        blk->d, blk->qs, wh);

    float * edst = err_out + (size_t) r * 64u;
    for (int i = 0; i < 64; ++i) {
        edst[i] = wr[i] - wh[i];
    }
}

// Fast GPU RTN & Hessian preconditioning kernels + persistent arena
__global__ void k_s4g64_prep_nvfp4(
        const float * __restrict__ src,
        float *       __restrict__ dst1,
        float *       __restrict__ dst2,
        int64_t                    total,
        float                      inv_ts) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float v = src[idx] * inv_ts;
        dst1[idx] = v;
        if (dst2) dst2[idx] = v;
    }
}

__global__ void k_s4g64_prep_rot64(
        const float * __restrict__ src,
        float *       __restrict__ dst1,
        float *       __restrict__ dst2,
        int64_t                    K,
        float                      inv_ts) {
    __shared__ float sw[64];
    const int64_t bk = (int64_t) blockIdx.x * 64;
    const int64_t r  = (int64_t) blockIdx.y;
    const int     t  = (int) threadIdx.x;

    float v = src[(size_t) r * (size_t) K + (size_t) (bk + t)] * inv_ts;
    if ((S4G64_DEFAULT_D64 >> t) & 1ULL) v = -v;
    sw[t] = v;
    __syncthreads();

    #pragma unroll
    for (int m = 1; m < 64; m <<= 1) {
        const float p  = sw[t ^ m];
        const float nv = (t & m) ? (p - v) : (v + p);
        __syncthreads();
        v = nv;
        sw[t] = v;
        __syncthreads();
    }
    const float out_v = v * 0.125f;
    dst1[(size_t) r * (size_t) K + (size_t) (bk + t)] = out_v;
    if (dst2) dst2[(size_t) r * (size_t) K + (size_t) (bk + t)] = out_v;
}

__global__ void k_s4g64_encode_rtn_all(
        const float * __restrict__ W_orig,
        int64_t                    M,
        int64_t                    K,
        bool                       allow_neg8,
        uint16_t *    __restrict__ dh_out,
        int8_t *      __restrict__ q_out) {
    const int64_t bk = (int64_t) blockIdx.y;
    const int64_t r  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;

    const float * yr = W_orig + (size_t) r * (size_t) K + (size_t) bk * 64u;
    float y0[64];
    for (int i = 0; i < 64; ++i) y0[i] = yr[i];

    uint16_t dh = 0u;
    int8_t q[64];
    float wh[64];
    encode_s4g64_blk64_core(y0, nullptr, nullptr, allow_neg8, false, dh, q, wh);

    dh_out[(size_t) bk * (size_t) M + (size_t) r] = dh;
    int8_t * qdst = q_out + ((size_t) bk * (size_t) M + (size_t) r) * 64u;
    for (int i = 0; i < 64; ++i) qdst[i] = q[i];
}

__global__ void k_nvfp4_encode_rtn_all(
        const float * __restrict__ W_orig,
        int64_t                    M,
        int64_t                    K,
        uint8_t *     __restrict__ dst_blocks) {
    const int64_t bk = (int64_t) blockIdx.y;
    const int64_t r  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;

    const int64_t nb = K / 64;
    const float * yr = W_orig + (size_t) r * (size_t) K + (size_t) bk * 64u;
    BlockNvfp4Raw * blk = reinterpret_cast<BlockNvfp4Raw *>(dst_blocks) + (size_t) r * (size_t) nb + (size_t) bk;

    for (int s = 0; s < 4; ++s) {
        const float * xb = yr + s * 16;
        float amax16 = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float a = fabsf(xb[j]);
            if (a > amax16) amax16 = a;
        }
        const uint8_t ue = fp32_to_ue4m3_hd(amax16 / 6.0f);
        blk->d[s] = ue;
        const float d = ue4m3_to_fp32_hd(ue);
        for (int j = 0; j < 8; ++j) {
            const uint8_t i0 = best_index_mxfp4_hd(xb[j], d, C_KVALUES_MXFP4);
            const uint8_t i1 = best_index_mxfp4_hd(xb[j + 8], d, C_KVALUES_MXFP4);
            blk->qs[s * 8 + j] = (uint8_t) (i0 | (i1 << 4));
        }
    }
}

__global__ void k_symm_hess_f64(double * __restrict__ A, int64_t K, int * __restrict__ d_bad) {
    if (blockIdx.x < blockIdx.y) return;
    const int64_t i0 = (int64_t) blockIdx.y * 32;
    const int64_t j0 = (int64_t) blockIdx.x * 32;
    const int64_t j  = j0 + threadIdx.x;
    if (j >= K) return;
    for (int ry = threadIdx.y; ry < 32; ry += 8) {
        const int64_t i = i0 + ry;
        if (i < K && (i0 != j0 || j >= i)) {
            const double s = 0.5 * (A[(size_t) i * (size_t) K + (size_t) j] +
                                    A[(size_t) j * (size_t) K + (size_t) i]);
            if (!isfinite(s)) atomicExch(d_bad, 1);
            A[(size_t) i * (size_t) K + (size_t) j] = s;
            A[(size_t) j * (size_t) K + (size_t) i] = s;
        }
    }
}

__global__ void k_rot64_hess_rows_f64(double * __restrict__ A, int64_t K) {
    __shared__ double sw[64];
    const int64_t b   = (int64_t) blockIdx.x * 64;
    const int64_t row = (int64_t) blockIdx.y;
    const int     t   = (int) threadIdx.x;

    double v = A[(size_t) row * (size_t) K + (size_t) (b + t)];
    if ((S4G64_DEFAULT_D64 >> t) & 1ULL) v = -v;
    sw[t] = v;
    __syncthreads();

    #pragma unroll
    for (int m = 1; m < 64; m <<= 1) {
        const double p  = sw[t ^ m];
        const double nv = (t & m) ? (p - v) : (v + p);
        __syncthreads();
        v = nv;
        sw[t] = v;
        __syncthreads();
    }
    A[(size_t) row * (size_t) K + (size_t) (b + t)] = v * 0.125;
}

__global__ void k_rot64_hess_cols_f64(double * __restrict__ A, int64_t K) {
    __shared__ double tile[64][65];
    const int64_t j0 = (int64_t) blockIdx.x * 64;
    const int64_t b0 = (int64_t) blockIdx.y * 64;
    const int     tx = (int) threadIdx.x;
    const int     ty = (int) threadIdx.y;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = s * 8 + ty;
        double v = A[(size_t) (b0 + r) * (size_t) K + (size_t) (j0 + tx)];
        if ((S4G64_DEFAULT_D64 >> r) & 1ULL) v = -v;
        tile[r][tx] = v;
    }
    __syncthreads();

    #pragma unroll
    for (int m = 1; m < 64; m <<= 1) {
        double tmp[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = s * 8 + ty;
            const double a = tile[r][tx];
            const double b = tile[r ^ m][tx];
            tmp[s] = (r & m) ? (b - a) : (a + b);
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            tile[s * 8 + ty][tx] = tmp[s];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = s * 8 + ty;
        A[(size_t) (b0 + r) * (size_t) K + (size_t) (j0 + tx)] = tile[r][tx] * 0.125;
    }
}

__global__ void k_add_hess_damp_f64(double * __restrict__ A, int64_t K, double damp, double lambda) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) {
        double d_i = A[(size_t) i * (size_t) K + (size_t) i];
        if (d_i < 0.0) d_i = 0.0;
        const double rel = 0.01 * damp * d_i;
        A[(size_t) i * (size_t) K + (size_t) i] += (lambda > rel) ? lambda : rel;
    }
}

struct S4qBuf {
    void * ptr = nullptr;
    size_t cap = 0;

    template <typename T>
    T * ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
                ptr = nullptr; cap = 0; return nullptr;
            }
            cap = bytes;
        }
        return reinterpret_cast<T *>(ptr);
    }

    void free_buf() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    }
};

struct S4qArena {
    cublasHandle_t cublas = nullptr;
    S4qBuf d_H0, d_A, d_G_panel, d_UB, d_G_out, d_G_f32, d_bad;
    S4qBuf d_Wraw, d_Worig, d_Y, d_U, d_Usub, d_Dsub, d_err, d_dst, d_dh, d_q;
    S4qBuf d_hdiag, d_v_sums, d_v_cnts;

    uint64_t cached_plan_id = 0;
    bool     cached_is_nvfp4 = false;
    int64_t  cached_K = 0;

    cublasHandle_t get_cublas() {
        if (!cublas) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                cublas = nullptr;
            }
        }
        return cublas;
    }

    void release() {
        d_H0.free_buf(); d_A.free_buf(); d_G_panel.free_buf(); d_UB.free_buf();
        d_G_out.free_buf(); d_G_f32.free_buf(); d_bad.free_buf();
        d_Wraw.free_buf(); d_Worig.free_buf(); d_Y.free_buf(); d_U.free_buf();
        d_Usub.free_buf(); d_Dsub.free_buf(); d_err.free_buf(); d_dst.free_buf();
        d_dh.free_buf(); d_q.free_buf();
        d_hdiag.free_buf(); d_v_sums.free_buf(); d_v_cnts.free_buf();
        cached_plan_id = 0;
        cached_is_nvfp4 = false;
        cached_K = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
    }
};

static S4qArena g_s4q_arena;
static std::atomic<uint64_t> g_next_plan_id{ 1 };

__global__ void k_transpose_panel_f64_to_f32(
        const double * __restrict__ src_colmajor,
        float *        __restrict__ dst_rowmajor,
        int64_t k0,
        int     P) {
    __shared__ float tile[32][33];
    const int64_t i0 = (int64_t) blockIdx.x * 32;
    const int     c0 = (int) blockIdx.y * 32;
    const int     tx = (int) threadIdx.x;
    const int     ty = (int) threadIdx.y;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int     ry = s * 8 + ty;
        const int     c  = c0 + ry;
        const int64_t i  = i0 + tx;
        tile[ry][tx] = (c < P && i < k0) ? (float) src_colmajor[(size_t) c * (size_t) k0 + (size_t) i] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int     rx = s * 8 + ty;
        const int64_t i  = i0 + rx;
        const int     c  = c0 + tx;
        if (i < k0 && c < P) {
            dst_rowmajor[(size_t) i * (size_t) P + (size_t) c] = tile[tx][rx];
        }
    }
}

__device__ __forceinline__ void warp_reduce_verify_2w(
        double dot, double nref, double nrec, double err2, double werr, double wref,
        unsigned long long sub, unsigned long long nan, unsigned long long neg8,
        double * d_sums, unsigned long long * d_cnts) {
    for (int off = 16; off > 0; off >>= 1) {
        dot  += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        nref += __shfl_down_sync(0xFFFFFFFFu, nref, off);
        nrec += __shfl_down_sync(0xFFFFFFFFu, nrec, off);
        err2 += __shfl_down_sync(0xFFFFFFFFu, err2, off);
        werr += __shfl_down_sync(0xFFFFFFFFu, werr, off);
        wref += __shfl_down_sync(0xFFFFFFFFu, wref, off);
        sub  += __shfl_down_sync(0xFFFFFFFFu, sub, off);
        nan  += __shfl_down_sync(0xFFFFFFFFu, nan, off);
        neg8 += __shfl_down_sync(0xFFFFFFFFu, neg8, off);
    }
    __shared__ double sm_s[2][6];
    __shared__ unsigned long long sm_c[2][3];
    const int wid  = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    if (lane == 0) {
        sm_s[wid][0] = dot;  sm_s[wid][1] = nref; sm_s[wid][2] = nrec;
        sm_s[wid][3] = err2; sm_s[wid][4] = werr; sm_s[wid][5] = wref;
        sm_c[wid][0] = sub;  sm_c[wid][1] = nan;  sm_c[wid][2] = neg8;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 0; k < 6; ++k) {
            const double v = sm_s[0][k] + sm_s[1][k];
            if (v != 0.0) atomicAdd(&d_sums[k], v);
        }
        for (int k = 0; k < 3; ++k) {
            const unsigned long long c = sm_c[0][k] + sm_c[1][k];
            if (c != 0ULL) atomicAdd(&d_cnts[k], c);
        }
    }
}

__global__ void k_nvfp4_verify_f32(
        const float *   __restrict__ W_ref,
        const uint8_t * __restrict__ q_bytes,
        const double *  __restrict__ d_hdiag,
        int64_t M,
        int64_t K,
        float tensor_scale,
        double * d_sums,
        unsigned long long * d_cnts) {
    const int64_t nu = K / 64;
    const int64_t total_units = M * nu;
    const int64_t uid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    double dot = 0.0, nref = 0.0, nrec = 0.0, err2 = 0.0, werr = 0.0, wref = 0.0;
    unsigned long long sub = 0ULL, nan = 0ULL;

    if (uid < total_units) {
        const int64_t r  = uid / nu;
        const int64_t bk = uid % nu;
        const BlockNvfp4Raw * blk = reinterpret_cast<const BlockNvfp4Raw *>(q_bytes) + uid;
        const float * wr_base = W_ref + (size_t) r * (size_t) K + (size_t) bk * 64u;
        const double * hd_base = d_hdiag ? (d_hdiag + (size_t) bk * 64u) : nullptr;
        for (int s = 0; s < 4; ++s) {
            const uint8_t ue = blk->d[s];
            if (ue > 0u && ue < 8u) ++sub;
            const float d = ue4m3_to_fp32_hd(ue) * tensor_scale;
            if (!isfinite(d)) ++nan;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = blk->qs[s * 8 + j];
                const float v0 = (float) C_KVALUES_MXFP4[b & 0x0Fu] * d;
                const float v1 = (float) C_KVALUES_MXFP4[b >> 4] * d;
                const int c0 = s * 16 + j;
                const int c1 = c0 + 8;
                const double db0 = (double) v0, db1 = (double) v1;
                const double da0 = (double) wr_base[c0], da1 = (double) wr_base[c1];
                if (!isfinite(db0)) ++nan;
                if (!isfinite(db1)) ++nan;
                dot  += da0 * db0 + da1 * db1;
                nref += da0 * da0 + da1 * da1;
                nrec += db0 * db0 + db1 * db1;
                const double d0 = da0 - db0, d1 = da1 - db1;
                err2 += d0 * d0 + d1 * d1;
                if (hd_base) {
                    const double h0 = hd_base[c0], h1 = hd_base[c1];
                    werr += h0 * d0 * d0 + h1 * d1 * d1;
                    wref += h0 * da0 * da0 + h1 * da1 * da1;
                }
            }
        }
    }
    warp_reduce_verify_2w(dot, nref, nrec, err2, werr, wref, sub, nan, 0ULL, d_sums, d_cnts);
}

__global__ void k_s4g64_verify_f32(
        const float *   __restrict__ W_ref,
        const uint8_t * __restrict__ q_bytes,
        const double *  __restrict__ d_hdiag,
        int64_t M,
        int64_t K,
        float tensor_scale,
        double * d_sums,
        unsigned long long * d_cnts) {
    __shared__ float s_ds[16];
    __shared__ float s_y[16][65];
    __shared__ float s_fw[64];

    const int64_t nu   = K / 64;
    const int64_t bk   = (int64_t) blockIdx.x;
    const int64_t slab = (int64_t) blockIdx.y;
    const int     t    = (int) threadIdx.x;
    const uint8_t * unit = q_bytes + ((size_t) slab * (size_t) nu + (size_t) bk) * S4G64_UNIT_BYTES;

    unsigned long long sub = 0ULL, nan = 0ULL, neg8 = 0ULL;
    if (t < 16) {
        const uint16_t h = reinterpret_cast<const uint16_t *>(unit)[t];
        if ((h & 0x7FFFu) != 0u && ((h >> 10) & 0x1Fu) == 0u) ++sub;
        if ((h & 0x7FFFu) >= 0x7C00u) ++nan;
        s_ds[t] = __half2float(__ushort_as_half(h));
    }
    __syncthreads();

    const uint32_t * qwords = reinterpret_cast<const uint32_t *>(unit + S4G64_SCALE_BYTES);
    for (int pass = 0; pass < 2; ++pass) {
        const int w_idx = t + pass * 64;
        const int plane = w_idx >> 5;
        const int lane  = w_idx & 31;
        const int r_hi  = plane & 1;
        const int h     = plane >> 1;
        const int g     = lane >> 2;
        const int tt    = lane & 3;
        const int r     = (r_hi << 3) | g;
        const float ds  = s_ds[r];
        const uint32_t word = qwords[w_idx];
        #pragma unroll
        for (int nib = 0; nib < 8; ++nib) {
            const int q = ((int32_t) (word << (28 - 4 * nib))) >> 28;
            if (q == -8) ++neg8;
            const int kp = (h << 5) | (tt << 3) | nib;
            const int k_log = (kp & 32) | ((kp & 1) << 4) | ((kp & 31) >> 1);
            s_y[r][k_log] = (float) q * ds;
        }
    }
    __syncthreads();

    const bool d_flip = ((S4G64_DEFAULT_D64 >> t) & 1ULL) != 0ULL;
    const int64_t col = bk * 64 + t;
    const double hw = d_hdiag ? d_hdiag[col] : 0.0;
    const int64_t r_base = slab * 16;
    const float post_scale = 0.125f * tensor_scale;

    double dot = 0.0, nref = 0.0, nrec = 0.0, err2 = 0.0, werr = 0.0, wref = 0.0;
    for (int r = 0; r < 16; ++r) {
        float v = s_y[r][t];
        s_fw[t] = v;
        __syncthreads();
        #pragma unroll
        for (int m = 1; m < 64; m <<= 1) {
            const float p  = s_fw[t ^ m];
            const float nv = (t & m) ? (p - v) : (v + p);
            __syncthreads();
            v = nv;
            s_fw[t] = v;
            __syncthreads();
        }
        float w_rec = v * post_scale;
        if (d_flip) w_rec = -w_rec;
        const float a = W_ref[(size_t) (r_base + r) * (size_t) K + (size_t) col];
        const double da = (double) a;
        const double db = (double) w_rec;
        if (!isfinite(db)) ++nan;
        dot  += da * db;
        nref += da * da;
        nrec += db * db;
        const double diff = da - db;
        err2 += diff * diff;
        if (d_hdiag) {
            werr += hw * diff * diff;
            wref += hw * da * da;
        }
    }
    warp_reduce_verify_2w(dot, nref, nrec, err2, werr, wref, sub, nan, neg8, d_sums, d_cnts);
}

// -----------------------------------------------------------------------------
// Host FP64 Reverse-Cholesky (64x64 block Schur + intra-64 exact LDLQ factor)
// -----------------------------------------------------------------------------
static bool cholesky_solve_P_f64_host(int P, const double * S, double * B, int64_t m) {
    std::vector<double> L((size_t) P * (size_t) P, 0.0);
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = S[(size_t) i * (size_t) P + (size_t) j];
            for (int k = 0; k < j; ++k) sum -= L[(size_t) i * (size_t) P + (size_t) k] * L[(size_t) j * (size_t) P + (size_t) k];
            if (i == j) {
                if (!std::isfinite(sum) || !(sum > 0.0)) return false;
                L[(size_t) i * (size_t) P + (size_t) j] = std::sqrt(sum);
            } else {
                L[(size_t) i * (size_t) P + (size_t) j] = sum / L[(size_t) j * (size_t) P + (size_t) j];
            }
        }
    }
    std::vector<double> inv_diag((size_t) P);
    for (int i = 0; i < P; ++i) inv_diag[(size_t) i] = 1.0 / L[(size_t) i * (size_t) P + (size_t) i];

    constexpr int64_t CB = 64;
    const int64_t n_cb = (m + CB - 1) / CB;
    #pragma omp parallel for schedule(static) if (m >= 256)
    for (int64_t bi_cb = 0; bi_cb < n_cb; ++bi_cb) {
        const int64_t c0 = bi_cb * CB;
        const int64_t c1 = std::min<int64_t>(m, c0 + CB);
        for (int i = 0; i < P; ++i) {
            double * __restrict__ bi = B + (size_t) i * (size_t) m;
            for (int k = 0; k < i; ++k) {
                const double lik = L[(size_t) i * (size_t) P + (size_t) k];
                const double * __restrict__ bk = B + (size_t) k * (size_t) m;
                for (int64_t c = c0; c < c1; ++c) bi[c] -= lik * bk[c];
            }
            const double inv = inv_diag[(size_t) i];
            for (int64_t c = c0; c < c1; ++c) bi[c] *= inv;
        }
        for (int i = P - 1; i >= 0; --i) {
            double * __restrict__ bi = B + (size_t) i * (size_t) m;
            for (int k = i + 1; k < P; ++k) {
                const double lki = L[(size_t) k * (size_t) P + (size_t) i];
                const double * __restrict__ bk = B + (size_t) k * (size_t) m;
                for (int64_t c = c0; c < c1; ++c) bi[c] -= lki * bk[c];
            }
            const double inv = inv_diag[(size_t) i];
            for (int64_t c = c0; c < c1; ++c) bi[c] *= inv;
        }
    }
    return true;
}

static bool cholesky_solve_64_f64_host(const double * S, double * B, int64_t m) {
    return cholesky_solve_P_f64_host(64, S, B, m);
}

// Factor 64x64 symmetric SPD Sk = U_sub * diag(D_sub) * U_sub^T (upper unit-triangular U_sub)
static bool factor_intra_64_f64(const double * Sk, double lambda_fb, float * U_sub_out, float * D_sub_out) {
    double W[64 * 64];
    for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 64; ++c) {
            W[r * 64 + c] = 0.5 * (Sk[r * 64 + c] + Sk[c * 64 + r]);
        }
    }
    std::memset(U_sub_out, 0, 64u * 64u * sizeof(float));
    for (int i = 0; i < 64; ++i) U_sub_out[i * 64 + i] = 1.0f;

    for (int j = 63; j >= 0; --j) {
        double d = W[j * 64 + j];
        if (!std::isfinite(d) || d <= 0.0) {
            d = lambda_fb;
        }
        if (!std::isfinite(d) || d <= 0.0) return false;
        D_sub_out[j] = (float) d;
        const double inv_d = 1.0 / d;
        double u_col[64];
        for (int r = 0; r < j; ++r) {
            const double u = W[r * 64 + j] * inv_d;
            u_col[r] = u;
            U_sub_out[r * 64 + j] = (float) u;
        }
        for (int r = 0; r < j; ++r) {
            for (int c = 0; c < j; ++c) {
                W[r * 64 + c] -= u_col[r] * W[j * 64 + c];
            }
        }
    }
    return true;
}

static bool factor_panel_64_blocks_f64(
        int P,
        const double * Sp,
        double lambda,
        float * U_sub64_out,
        float * D_sub64_out,
        double * U_B_out) {
    std::vector<double> Wp(Sp, Sp + (size_t) P * (size_t) P);
    std::memset(U_B_out, 0, (size_t) P * (size_t) P * sizeof(double));
    for (int i = 0; i < P; ++i) U_B_out[(size_t) i * (size_t) P + (size_t) i] = 1.0;

    std::vector<double> Sk(64u * 64u);
    std::vector<double> RHS_sub(64u * (size_t) P);
    const int n_sub = P / 64;
    for (int sub = n_sub - 1; sub >= 0; --sub) {
        const int s0 = sub * 64;
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 64; ++c) {
                Sk[(size_t) r * 64u + (size_t) c] =
                    0.5 * (Wp[(size_t) (s0 + r) * (size_t) P + (size_t) (s0 + c)] +
                           Wp[(size_t) (s0 + c) * (size_t) P + (size_t) (s0 + r)]);
            }
        }
        if (!factor_intra_64_f64(
                Sk.data(), lambda,
                U_sub64_out + (size_t) sub * 64u * 64u,
                D_sub64_out + (size_t) sub * 64u)) {
            return false;
        }
        if (s0 == 0) break;
        for (int r = 0; r < 64; ++r) {
            std::memcpy(RHS_sub.data() + (size_t) r * (size_t) s0,
                        Wp.data() + (size_t) (s0 + r) * (size_t) P,
                        (size_t) s0 * sizeof(double));
        }
        if (!cholesky_solve_P_f64_host(64, Sk.data(), RHS_sub.data(), s0)) return false;
        for (int i = 0; i < s0; ++i) {
            for (int r = 0; r < 64; ++r) {
                U_B_out[(size_t) i * (size_t) P + (size_t) (s0 + r)] = RHS_sub[(size_t) r * (size_t) s0 + (size_t) i];
            }
        }
        for (int i = 0; i < s0; ++i) {
            for (int j = 0; j < s0; ++j) {
                double dot = 0.0;
                for (int r = 0; r < 64; ++r) {
                    dot += Wp[(size_t) i * (size_t) P + (size_t) (s0 + r)] * RHS_sub[(size_t) r * (size_t) s0 + (size_t) j];
                }
                Wp[(size_t) i * (size_t) P + (size_t) j] -= dot;
            }
        }
    }
    return true;
}

static bool build_hess_plan_single_damp_gpu(
        double * d_H0,
        int64_t K,
        bool is_nvfp4,
        double damp,
        double mean_diag,
        double h_diag_ratio,
        s4g64_hess_plan & plan_out) {
    if (!std::isfinite(mean_diag) || mean_diag <= 0.0) return false;
    const double lambda = std::max(1e-12, damp * mean_diag);

    const int64_t n_units = K / 64;
    plan_out = s4g64_hess_plan{};
    plan_out.K = K;
    plan_out.is_nvfp4 = is_nvfp4;
    plan_out.damp_used = damp;
    plan_out.h_diag_max_over_med = h_diag_ratio;
    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.U_sub64.resize((size_t) n_units * 64u * 64u);
    plan_out.D_sub64.resize((size_t) n_units * 64u);

    constexpr int64_t PANEL = 256;
    cublasHandle_t cublas = g_s4q_arena.get_cublas();
    double * d_A = g_s4q_arena.d_A.ensure<double>((size_t) K * (size_t) K * sizeof(double));
    double * d_G_panel = g_s4q_arena.d_G_panel.ensure<double>((size_t) K * (size_t) PANEL * sizeof(double));
    double * d_UB = g_s4q_arena.d_UB.ensure<double>((size_t) PANEL * (size_t) PANEL * sizeof(double));
    double * d_G_out = g_s4q_arena.d_G_out.ensure<double>((size_t) K * (size_t) PANEL * sizeof(double));
    float *  d_G_f32 = g_s4q_arena.d_G_f32.ensure<float>((size_t) K * (size_t) PANEL * sizeof(float));
    if (!cublas || !d_A || !d_G_panel || !d_UB || !d_G_out || !d_G_f32) return false;

    if (cudaMemcpy(d_A, d_H0, (size_t) K * (size_t) K * sizeof(double), cudaMemcpyDeviceToDevice) != cudaSuccess) {
        return false;
    }
    k_add_hess_damp_f64<<<(unsigned) ((K + 255) / 256), 256>>>(d_A, K, damp, lambda);

    std::vector<double> Sp((size_t) PANEL * (size_t) PANEL);
    std::vector<double> U_B((size_t) PANEL * (size_t) PANEL);
    std::vector<double> U_B_eff((size_t) PANEL * (size_t) PANEL);
    std::vector<double> RHS((size_t) PANEL * (size_t) K);
    std::vector<double> strip((size_t) PANEL * (size_t) K);
    std::vector<float>  panel_f32((size_t) K * (size_t) PANEL);

    int64_t k_end = K;
    while (k_end > 0) {
        const int64_t k0 = std::max<int64_t>(0, k_end - PANEL);
        const int P = (int) (k_end - k0);
        const int64_t bk0 = k0 / 64;

        if (cudaMemcpy2D(strip.data(), (size_t) k_end * sizeof(double),
                         d_A + (size_t) k0 * (size_t) K, (size_t) K * sizeof(double),
                         (size_t) k_end * sizeof(double), (size_t) P, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        for (int r = 0; r < P; ++r) {
            for (int c = 0; c < P; ++c) {
                Sp[(size_t) r * (size_t) P + (size_t) c] =
                    0.5 * (strip[(size_t) r * (size_t) k_end + (size_t) (k0 + c)] +
                           strip[(size_t) c * (size_t) k_end + (size_t) (k0 + r)]);
            }
        }
        if (!factor_panel_64_blocks_f64(
                P, Sp.data(), lambda,
                plan_out.U_sub64.data() + (size_t) bk0 * 64u * 64u,
                plan_out.D_sub64.data() + (size_t) bk0 * 64u,
                U_B.data())) {
            return false;
        }
        for (int r = 0; r < P; ++r) {
            for (int c = r; c < P; ++c) {
                plan_out.U_rot[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] = (float) U_B[(size_t) r * (size_t) P + (size_t) c];
            }
        }
        if (k0 == 0) break;

        for (int r = 0; r < P; ++r) {
            std::memcpy(RHS.data() + (size_t) r * (size_t) k0,
                        strip.data() + (size_t) r * (size_t) k_end,
                        (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_P_f64_host(P, Sp.data(), RHS.data(), k0)) {
            return false;
        }
        // Build col-major U_B_eff [P, P] so G * U_B_eff matches RHS + sum_{r<r_lim} RHS * U_B on GPU via cublasDgemm
        std::fill(U_B_eff.begin(), U_B_eff.begin() + (size_t) P * (size_t) P, 0.0);
        for (int c = 0; c < P; ++c) {
            const int r_lim = (c / 64) * 64;
            for (int r = 0; r < r_lim; ++r) {
                U_B_eff[(size_t) c * (size_t) P + (size_t) r] = U_B[(size_t) r * (size_t) P + (size_t) c];
            }
            U_B_eff[(size_t) c * (size_t) P + (size_t) c] = 1.0;
        }
        if (cudaMemcpy(d_G_panel, RHS.data(), (size_t) P * (size_t) k0 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_UB, U_B_eff.data(), (size_t) P * (size_t) P * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        const double alpha = -1.0, beta = 1.0;
        const double one_d = 1.0, zero_d = 0.0;
        if (cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                (int) k0, (int) k0, P,
                &alpha,
                d_A + (size_t) k0 * (size_t) K, (int) K,
                d_G_panel, (int) k0,
                &beta,
                d_A, (int) K) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                (int) k0, P, P,
                &one_d,
                d_G_panel, (int) k0,
                d_UB, P,
                &zero_d,
                d_G_out, (int) k0) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        k_transpose_panel_f64_to_f32<<<dim3((unsigned) ((k0 + 31) / 32), (unsigned) ((P + 31) / 32)), dim3(32, 8)>>>(
            d_G_out, d_G_f32, k0, P);
        if (cudaMemcpy(panel_f32.data(), d_G_f32, (size_t) k0 * (size_t) P * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        #pragma omp parallel for schedule(static) if (k0 >= 512)
        for (int64_t i = 0; i < k0; ++i) {
            std::memcpy(plan_out.U_rot.data() + (size_t) i * (size_t) K + (size_t) k0,
                        panel_f32.data() + (size_t) i * (size_t) P,
                        (size_t) P * sizeof(float));
        }
        k_end = k0;
    }
    return true;
}

static bool build_hess_plan_single_damp(
        const double * H_base,
        int64_t K,
        bool is_nvfp4,
        double damp,
        double h_diag_ratio,
        s4g64_hess_plan & plan_out) {
    std::vector<double> A(H_base, H_base + (size_t) K * (size_t) K);

    double mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) mean_diag += std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
    mean_diag /= (double) K;
    if (!std::isfinite(mean_diag) || mean_diag <= 0.0) return false;

    const double lambda = std::max(1e-12, damp * mean_diag);
    for (int64_t i = 0; i < K; ++i) {
        const double d_i = std::max(0.0, A[(size_t) i * (size_t) K + (size_t) i]);
        A[(size_t) i * (size_t) K + (size_t) i] += std::max(lambda, 0.01 * damp * d_i);
    }

    const int64_t n_units = K / 64;
    plan_out = s4g64_hess_plan{};
    plan_out.K = K;
    plan_out.is_nvfp4 = is_nvfp4;
    plan_out.damp_used = damp;
    plan_out.h_diag_max_over_med = h_diag_ratio;
    plan_out.U_rot.assign((size_t) K * (size_t) K, 0.0f);
    for (int64_t i = 0; i < K; ++i) plan_out.U_rot[(size_t) i * (size_t) K + (size_t) i] = 1.0f;
    plan_out.U_sub64.resize((size_t) n_units * 64u * 64u);
    plan_out.D_sub64.resize((size_t) n_units * 64u);

    std::vector<double> Sk(64u * 64u);
    std::vector<double> RHS(64u * (size_t) K);

    // Pure CPU FP64 path (used when cpu_only=true or K < 512)
    for (int64_t bk = n_units - 1; bk >= 0; --bk) {
        const int64_t k0 = bk * 64;
        for (int r = 0; r < 64; ++r) {
            for (int c = 0; c < 64; ++c) {
                Sk[(size_t) r * 64u + (size_t) c] =
                    0.5 * (A[(size_t) (k0 + r) * (size_t) K + (size_t) (k0 + c)] +
                           A[(size_t) (k0 + c) * (size_t) K + (size_t) (k0 + r)]);
            }
        }
        if (!factor_intra_64_f64(
                Sk.data(), lambda,
                plan_out.U_sub64.data() + (size_t) bk * 64u * 64u,
                plan_out.D_sub64.data() + (size_t) bk * 64u)) {
            return false;
        }
        if (k0 == 0) break;

        for (int r = 0; r < 64; ++r) {
            std::memcpy(RHS.data() + (size_t) r * (size_t) k0,
                        A.data() + (size_t) (k0 + r) * (size_t) K,
                        (size_t) k0 * sizeof(double));
        }
        if (!cholesky_solve_64_f64_host(Sk.data(), RHS.data(), k0)) return false;
        for (int64_t i = 0; i < k0; ++i) {
            for (int r = 0; r < 64; ++r) {
                plan_out.U_rot[(size_t) i * (size_t) K + (size_t) (k0 + r)] = (float) RHS[(size_t) r * (size_t) k0 + (size_t) i];
            }
        }
        for (int64_t i = 0; i < k0; ++i) {
            for (int64_t j = 0; j < k0; ++j) {
                double dot = 0.0;
                for (int r = 0; r < 64; ++r) {
                    dot += A[(size_t) i * (size_t) K + (size_t) (k0 + r)] * RHS[(size_t) r * (size_t) k0 + (size_t) j];
                }
                A[(size_t) i * (size_t) K + (size_t) j] -= dot;
            }
        }
    }
    return true;
}

} // namespace

void s4g64_release_cuda_cache(void) {
    g_s4q_arena.release();
}

bool s4g64_build_hess_plan(
        const double * H_orig,
        int64_t K,
        bool is_nvfp4,
        double damp_init,
        bool cpu_only,
        s4g64_hess_plan & plan_out) {
    if (!H_orig || K <= 0 || (K % 64) != 0) return false;

    std::vector<double> pos;
    pos.reserve((size_t) K);
    double mx = 0.0, mean_diag = 0.0;
    for (int64_t i = 0; i < K; ++i) {
        const double d = H_orig[(size_t) i * (size_t) K + (size_t) i];
        if (!std::isfinite(d)) return false;
        if (d > 0.0) {
            pos.push_back(d);
            mean_diag += d;
            if (d > mx) mx = d;
        }
    }
    mean_diag /= (double) K;
    if (!std::isfinite(mean_diag) || mean_diag <= 0.0) return false;

    double h_diag_ratio = 1.0;
    if (!pos.empty()) {
        std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
        const double med = pos[pos.size() / 2];
        if (med > 1e-30) h_diag_ratio = mx / med;
    }

    const double ladder[5] = {
        std::max(1e-4, damp_init),
        0.025,
        0.05,
        0.10,
        0.25,
    };

    if (!cpu_only && K >= 512) {
        double * d_H0 = g_s4q_arena.d_H0.ensure<double>((size_t) K * (size_t) K * sizeof(double));
        int * d_bad   = g_s4q_arena.d_bad.ensure<int>(sizeof(int));
        if (d_H0 && d_bad &&
            cudaMemset(d_bad, 0, sizeof(int)) == cudaSuccess &&
            cudaMemcpy(d_H0, H_orig, (size_t) K * (size_t) K * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess) {
            k_symm_hess_f64<<<dim3((unsigned) ((K + 31) / 32), (unsigned) ((K + 31) / 32)), dim3(32, 8)>>>(d_H0, K, d_bad);
            int h_bad = 0;
            if (cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess || h_bad != 0) {
                return false;
            }
            if (!is_nvfp4) {
                k_rot64_hess_rows_f64<<<dim3((unsigned) (K / 64), (unsigned) K), 64>>>(d_H0, K);
                k_rot64_hess_cols_f64<<<dim3((unsigned) (K / 64), (unsigned) (K / 64)), dim3(64, 8)>>>(d_H0, K);
            }
            if (cudaGetLastError() == cudaSuccess) {
                for (int li = 0; li < 5; ++li) {
                    if (li > 0 && ladder[li] <= ladder[li - 1] + 1e-9) continue;
                    if (build_hess_plan_single_damp_gpu(d_H0, K, is_nvfp4, ladder[li], mean_diag, h_diag_ratio, plan_out)) {
                        plan_out.plan_id = g_next_plan_id.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    }
                }
                return false;
            }
        }
    }

    // Pure CPU fallback: allocate symmetric rotated matrix A cleanly
    std::vector<double> A((size_t) K * (size_t) K);
    std::atomic<bool> has_nonfinite{ false };
    #pragma omp parallel for schedule(static) if (K >= 512)
    for (int64_t i0 = 0; i0 < K; i0 += 32) {
        const int64_t i1 = std::min(K, i0 + 32);
        for (int64_t j0 = i0; j0 < K; j0 += 32) {
            const int64_t j1 = std::min(K, j0 + 32);
            for (int64_t i = i0; i < i1; ++i) {
                for (int64_t j = (i0 == j0 ? i : j0); j < j1; ++j) {
                    const double hij = 0.5 * (H_orig[(size_t) i * (size_t) K + (size_t) j] +
                                              H_orig[(size_t) j * (size_t) K + (size_t) i]);
                    if (!std::isfinite(hij)) has_nonfinite.store(true, std::memory_order_relaxed);
                    A[(size_t) i * (size_t) K + (size_t) j] = hij;
                    A[(size_t) j * (size_t) K + (size_t) i] = hij;
                }
            }
        }
    }
    if (has_nonfinite.load(std::memory_order_relaxed)) return false;

    if (!is_nvfp4) {
        const uint64_t d64 = S4G64_DEFAULT_D64;
        #pragma omp parallel for schedule(static) if (K >= 512)
        for (int64_t i = 0; i < K; ++i) {
            double * row = A.data() + (size_t) i * (size_t) K;
            for (int64_t b = 0; b < K; b += 64) {
                for (int j = 0; j < 64; ++j) {
                    if ((d64 >> j) & 1ULL) row[b + j] = -row[b + j];
                }
                s4g64_fwht64_f64_inplace(row + b);
                for (int j = 0; j < 64; ++j) row[b + j] *= 0.125;
            }
        }
        #pragma omp parallel for schedule(static) if (K >= 512)
        for (int64_t b = 0; b < K; b += 64) {
            double tile[64][64];
            for (int64_t j0 = 0; j0 < K; j0 += 64) {
                const int jlim = (int) std::min<int64_t>(64, K - j0);
                for (int i = 0; i < 64; ++i) {
                    const double * src_r = A.data() + (size_t) (b + i) * (size_t) K + (size_t) j0;
                    const double sgn = ((d64 >> i) & 1ULL) ? -1.0 : 1.0;
                    for (int jc = 0; jc < jlim; ++jc) tile[jc][i] = sgn * src_r[jc];
                }
                for (int jc = 0; jc < jlim; ++jc) s4g64_fwht64_f64_inplace(tile[jc]);
                for (int i = 0; i < 64; ++i) {
                    double * dst_r = A.data() + (size_t) (b + i) * (size_t) K + (size_t) j0;
                    for (int jc = 0; jc < jlim; ++jc) dst_r[jc] = tile[jc][i] * 0.125;
                }
            }
        }
    }

    for (int li = 0; li < 5; ++li) {
        if (li > 0 && ladder[li] <= ladder[li - 1] + 1e-9) continue;
        if (build_hess_plan_single_damp(A.data(), K, is_nvfp4, ladder[li], h_diag_ratio, plan_out)) {
            plan_out.plan_id = g_next_plan_id.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

bool s4g64_encode_matrix(
        const float * W_f32,
        int64_t M,
        int64_t K,
        const s4g64_hess_plan * plan_opt,
        const double * H_orig_opt,
        const s4g64_quant_opts & opts,
        uint8_t * dst_bytes,
        size_t dst_nbytes,
        s4g64_quant_stats * stats_out) {
    if (!W_f32 || !dst_bytes || M <= 0 || K <= 0 || (K % 64) != 0) return false;
    if (!opts.use_nvfp4 && (M % 16) != 0) return false;

    const int64_t nu = K / 64;
    const size_t expected_bytes = opts.use_nvfp4
        ? (size_t) M * (size_t) nu * sizeof(BlockNvfp4Raw)
        : (size_t) (M / 16) * (size_t) nu * S4G64_UNIT_BYTES;
    if (dst_nbytes != expected_bytes) return false;

    float tensor_scale = 1.0f;
    if (opts.use_nvfp4) {
        if (opts.tensor_scale_override > 0.0f) {
            tensor_scale = opts.tensor_scale_override;
        } else {
            float amax = 0.0f;
            const size_t total = (size_t) M * (size_t) K;
            for (size_t i = 0; i < total; ++i) {
                const float v = std::fabs(W_f32[i]);
                if (std::isfinite(v) && v > amax) amax = v;
            }
            // Keep UE4M3 scales around [0.0156 .. 160] clear of subnormals and E4M3 exp=15 saturation jump
            tensor_scale = (amax > 0.0f) ? std::max(amax / (6.0f * 160.0f), 1e-30f) : 1.0f;
        }
    } else if (opts.tensor_scale_override > 0.0f) {
        tensor_scale = opts.tensor_scale_override;
    }

    const float inv_ts = (tensor_scale != 1.0f) ? (1.0f / tensor_scale) : 1.0f;
    const bool do_gptq = opts.enable_gptq && (plan_opt != nullptr) && (plan_opt->K == K) && (plan_opt->is_nvfp4 == opts.use_nvfp4);

    // Pure CPU path only when cpu_only OR very small matrix
    if (opts.cpu_only || M * K < 65536LL) {
        std::vector<float> W_work((size_t) M * (size_t) K);
        if (opts.use_nvfp4) {
            const size_t total = (size_t) M * (size_t) K;
            if (tensor_scale == 1.0f) {
                std::memcpy(W_work.data(), W_f32, total * sizeof(float));
            } else {
                #pragma omp parallel for schedule(static) if (total >= 262144)
                for (int64_t i = 0; i < (int64_t) total; ++i) W_work[(size_t) i] = W_f32[(size_t) i] * inv_ts;
            }
        } else {
            #pragma omp parallel for schedule(static) if (M * K >= 262144)
            for (int64_t r = 0; r < M; ++r) {
                const float * src = W_f32 + (size_t) r * (size_t) K;
                float * dst = W_work.data() + (size_t) r * (size_t) K;
                for (int64_t bk = 0; bk < nu; ++bk) {
                    if (tensor_scale == 1.0f) {
                        s4g64_rotate64_f32(src + (size_t) bk * 64u, S4G64_DEFAULT_D64, dst + (size_t) bk * 64u);
                    } else {
                        float tmp[64];
                        for (int i = 0; i < 64; ++i) tmp[i] = src[(size_t) bk * 64u + (size_t) i] * inv_ts;
                        s4g64_rotate64_f32(tmp, S4G64_DEFAULT_D64, dst + (size_t) bk * 64u);
                    }
                }
            }
        }

        std::vector<float> Y = W_work;
        std::vector<uint16_t> dh_all;
        std::vector<int8_t>   q_all;
        if (!opts.use_nvfp4) {
            dh_all.resize((size_t) nu * (size_t) M, 0u);
            q_all.resize((size_t) nu * (size_t) M * 64u, 0);
        }
        std::vector<float> err_blk((size_t) M * 64u, 0.0f);

        for (int64_t bk = 0; bk < nu; ++bk) {
            const int64_t col0 = bk * 64;
            const float * U_sub = do_gptq ? (plan_opt->U_sub64.data() + (size_t) bk * 64u * 64u) : nullptr;
            const float * D_sub = do_gptq ? (plan_opt->D_sub64.data() + (size_t) bk * 64u) : nullptr;

            for (int64_t r = 0; r < M; ++r) {
                const float * yr = Y.data() + (size_t) r * (size_t) K + (size_t) col0;
                const float * wr = W_work.data() + (size_t) r * (size_t) K + (size_t) col0;
                float wh[64];
                if (opts.use_nvfp4) {
                    BlockNvfp4Raw * blk = reinterpret_cast<BlockNvfp4Raw *>(dst_bytes) + (size_t) r * (size_t) nu + (size_t) bk;
                    if (!do_gptq) {
                        for (int s = 0; s < 4; ++s) {
                            const float * xb = yr + s * 16;
                            float amax16 = 0.0f;
                            for (int j = 0; j < 16; ++j) amax16 = std::max(amax16, std::fabs(xb[j]));
                            const uint8_t ue = fp32_to_ue4m3_hd(amax16 / 6.0f);
                            blk->d[s] = ue;
                            const float d = ue4m3_to_fp32_hd(ue);
                            for (int j = 0; j < 8; ++j) {
                                const uint8_t i0 = best_index_mxfp4_hd(xb[j], d, H_KVALUES_MXFP4);
                                const uint8_t i1 = best_index_mxfp4_hd(xb[j + 8], d, H_KVALUES_MXFP4);
                                blk->qs[s * 8 + j] = (uint8_t) (i0 | (i1 << 4));
                                wh[s * 16 + j] = (float) H_KVALUES_MXFP4[i0] * d;
                                wh[s * 16 + j + 8] = (float) H_KVALUES_MXFP4[i1] * d;
                            }
                        }
                    } else {
                        encode_nvfp4_blk64_core(yr, U_sub, D_sub, H_KVALUES_MXFP4, opts.intra_gptq, blk->d, blk->qs, wh);
                    }
                } else {
                    uint16_t dh = 0u;
                    int8_t * qdst = q_all.data() + ((size_t) bk * (size_t) M + (size_t) r) * 64u;
                    if (!do_gptq) {
                        s4g64_quantize_group64(yr, opts.allow_neg8, &dh, qdst);
                        const float ds = (dh & 0x7FFFu) ? s4g64_fp16_to_fp32(dh) : 0.0f;
                        for (int i = 0; i < 64; ++i) wh[i] = (float) qdst[i] * ds;
                    } else {
                        encode_s4g64_blk64_core(yr, U_sub, D_sub, opts.allow_neg8, opts.intra_gptq, dh, qdst, wh);
                    }
                    dh_all[(size_t) bk * (size_t) M + (size_t) r] = dh;
                }
                if (do_gptq && col0 + 64 < K) {
                    float * ed = err_blk.data() + (size_t) r * 64u;
                    for (int i = 0; i < 64; ++i) ed[i] = wr[i] - wh[i];
                }
            }

            if (do_gptq && col0 + 64 < K) {
                const int64_t col_next = col0 + 64;
                const int64_t rem = K - col_next;
                for (int64_t r = 0; r < M; ++r) {
                    const float * ed = err_blk.data() + (size_t) r * 64u;
                    float * yrem = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
                    for (int b = 0; b < 64; ++b) {
                        const float e = ed[b];
                        if (e == 0.0f) continue;
                        const float * ub = plan_opt->U_rot.data() + (size_t) (col0 + b) * (size_t) K + (size_t) col_next;
                        for (int64_t c = 0; c < rem; ++c) yrem[c] += e * ub[c];
                    }
                }
            }
        }

        if (!opts.use_nvfp4) {
            const int64_t n_slabs = M / 16;
            for (int64_t slab = 0; slab < n_slabs; ++slab) {
                for (int64_t bk = 0; bk < nu; ++bk) {
                    uint16_t dh16[16];
                    int8_t   ql[16][64];
                    for (int r = 0; r < 16; ++r) {
                        dh16[r] = dh_all[(size_t) bk * (size_t) M + (size_t) (slab * 16 + r)];
                        std::memcpy(ql[r], q_all.data() + ((size_t) bk * (size_t) M + (size_t) (slab * 16 + r)) * 64u, 64u);
                    }
                    s4g64_pack_unit(dh16, ql, dst_bytes + ((size_t) slab * (size_t) nu + (size_t) bk) * S4G64_UNIT_BYTES);
                }
            }
        }

        return s4g64_verify_dequant_cpu(
            W_f32, dst_bytes, M, K, opts.use_nvfp4, tensor_scale, H_orig_opt,
            stats_out);
    }

    // GPU-Accelerated path (handles BOTH RTN in ~1-2ms AND GPTQ with persistent arena + cuBLAS!)
    const size_t w_bytes = (size_t) M * (size_t) K * sizeof(float);
    float *   d_Wraw  = g_s4q_arena.d_Wraw.ensure<float>(w_bytes);
    float *   d_Worig = g_s4q_arena.d_Worig.ensure<float>(w_bytes);
    uint8_t * d_dst   = g_s4q_arena.d_dst.ensure<uint8_t>(expected_bytes);
    if (!d_Wraw || !d_Worig || !d_dst) return false;

    float *    d_Y    = nullptr;
    float *    d_U    = nullptr;
    float *    d_Usub = nullptr;
    float *    d_Dsub = nullptr;
    float *    d_err  = nullptr;
    uint16_t * d_dh   = nullptr;
    int8_t *   d_q    = nullptr;
    cublasHandle_t cublas = nullptr;

    if (!opts.use_nvfp4) {
        d_dh = g_s4q_arena.d_dh.ensure<uint16_t>((size_t) nu * (size_t) M * sizeof(uint16_t));
        d_q  = g_s4q_arena.d_q.ensure<int8_t>((size_t) nu * (size_t) M * 64u * sizeof(int8_t));
        if (!d_dh || !d_q) return false;
    }

    if (do_gptq) {
        const size_t u_bytes    = (size_t) K * (size_t) K * sizeof(float);
        const size_t usub_bytes = plan_opt->U_sub64.size() * sizeof(float);
        const size_t dsub_bytes = plan_opt->D_sub64.size() * sizeof(float);
        const bool   prev_ok    = (g_s4q_arena.cached_plan_id != 0 &&
                                   g_s4q_arena.cached_plan_id == plan_opt->plan_id &&
                                   g_s4q_arena.cached_is_nvfp4 == opts.use_nvfp4 &&
                                   g_s4q_arena.cached_K == K &&
                                   u_bytes <= g_s4q_arena.d_U.cap &&
                                   usub_bytes <= g_s4q_arena.d_Usub.cap &&
                                   dsub_bytes <= g_s4q_arena.d_Dsub.cap);
        if (!prev_ok) g_s4q_arena.cached_plan_id = 0;

        cublas = g_s4q_arena.get_cublas();
        d_Y    = g_s4q_arena.d_Y.ensure<float>(w_bytes);
        d_U    = g_s4q_arena.d_U.ensure<float>(u_bytes);
        d_Usub = g_s4q_arena.d_Usub.ensure<float>(usub_bytes);
        d_Dsub = g_s4q_arena.d_Dsub.ensure<float>(dsub_bytes);
        d_err  = g_s4q_arena.d_err.ensure<float>((size_t) M * 64u * sizeof(float));
        if (!cublas || !d_Y || !d_U || !d_Usub || !d_Dsub || !d_err) return false;
    }

    if (cudaMemcpy(d_Wraw, W_f32, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;

    if (opts.use_nvfp4) {
        const int64_t total = M * K;
        if (tensor_scale == 1.0f && !do_gptq) {
            if (cudaMemcpy(d_Worig, d_Wraw, w_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
        } else {
            k_s4g64_prep_nvfp4<<<(unsigned) ((total + 255) / 256), 256>>>(d_Wraw, d_Worig, do_gptq ? d_Y : nullptr, total, inv_ts);
        }
    } else {
        k_s4g64_prep_rot64<<<dim3((unsigned) nu, (unsigned) M), 64>>>(d_Wraw, d_Worig, do_gptq ? d_Y : nullptr, K, inv_ts);
    }

    const int blocks_m = (int) ((M + 127) / 128);
    if (!do_gptq) {
        if (opts.use_nvfp4) {
            k_nvfp4_encode_rtn_all<<<dim3((unsigned) blocks_m, (unsigned) nu), 128>>>(d_Worig, M, K, d_dst);
        } else {
            k_s4g64_encode_rtn_all<<<dim3((unsigned) blocks_m, (unsigned) nu), 128>>>(d_Worig, M, K, opts.allow_neg8, d_dh, d_q);
        }
    } else {
        const size_t u_bytes    = (size_t) K * (size_t) K * sizeof(float);
        const size_t usub_bytes = plan_opt->U_sub64.size() * sizeof(float);
        const size_t dsub_bytes = plan_opt->D_sub64.size() * sizeof(float);
        const bool hit_gpu_plan = (g_s4q_arena.cached_plan_id != 0 &&
                                   g_s4q_arena.cached_plan_id == plan_opt->plan_id &&
                                   g_s4q_arena.cached_is_nvfp4 == opts.use_nvfp4 &&
                                   g_s4q_arena.cached_K == K);
        if (!hit_gpu_plan) {
            if (cudaMemcpy(d_U,    plan_opt->U_rot.data(), u_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_Usub, plan_opt->U_sub64.data(), usub_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_Dsub, plan_opt->D_sub64.data(), dsub_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                g_s4q_arena.cached_plan_id = 0;
                return false;
            }
            g_s4q_arena.cached_plan_id  = plan_opt->plan_id;
            g_s4q_arena.cached_is_nvfp4 = opts.use_nvfp4;
            g_s4q_arena.cached_K        = K;
        }
        const float one = 1.0f;
        const int blocks_m64 = (int) ((M + 63) / 64);
        for (int64_t bk = 0; bk < nu; ++bk) {
            if (opts.use_nvfp4) {
                k_nvfp4_encode_blk64<<<blocks_m64, 64>>>(
                    d_Worig, d_Y, d_Usub, d_Dsub, M, K, bk, opts.intra_gptq, d_dst, d_err);
            } else {
                k_s4g64_encode_blk64<<<blocks_m64, 64>>>(
                    d_Worig, d_Y, d_Usub, d_Dsub, M, K, bk, opts.allow_neg8, opts.intra_gptq, d_dh, d_q, d_err);
            }
            const int64_t col0 = bk * 64;
            const int64_t col_next = col0 + 64;
            if (col_next < K) {
                const int rem = (int) (K - col_next);
                if (cublasSgemm(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        rem, (int) M, 64,
                        &one,
                        d_U + (size_t) col0 * (size_t) K + (size_t) col_next, (int) K,
                        d_err, 64,
                        &one,
                        d_Y + (size_t) col_next, (int) K) != CUBLAS_STATUS_SUCCESS) {
                    return false;
                }
            }
        }
    }

    if (!opts.use_nvfp4) {
        k_s4g64_pack_slabs<<<dim3((unsigned) nu, (unsigned) (M / 16)), 128>>>(d_dh, d_q, d_dst, M, K);
    }

    double * d_v_sums = g_s4q_arena.d_v_sums.ensure<double>(6u * sizeof(double));
    unsigned long long * d_v_cnts = g_s4q_arena.d_v_cnts.ensure<unsigned long long>(3u * sizeof(unsigned long long));
    double * d_hdiag = nullptr;
    if (!d_v_sums || !d_v_cnts) return false;
    if (cudaMemset(d_v_sums, 0, 6u * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_v_cnts, 0, 3u * sizeof(unsigned long long)) != cudaSuccess) {
        return false;
    }
    if (H_orig_opt != nullptr) {
        d_hdiag = g_s4q_arena.d_hdiag.ensure<double>((size_t) K * sizeof(double));
        if (!d_hdiag) return false;
        std::vector<double> hdiag((size_t) K, 0.0);
        for (int64_t c = 0; c < K; ++c) hdiag[(size_t) c] = std::max(0.0, H_orig_opt[(size_t) c * (size_t) K + (size_t) c]);
        if (cudaMemcpy(d_hdiag, hdiag.data(), (size_t) K * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    if (opts.use_nvfp4) {
        const int64_t total_units = M * nu;
        k_nvfp4_verify_f32<<<(unsigned) ((total_units + 63) / 64), 64>>>(
            d_Wraw, d_dst, d_hdiag, M, K, tensor_scale, d_v_sums, d_v_cnts);
    } else {
        k_s4g64_verify_f32<<<dim3((unsigned) nu, (unsigned) (M / 16)), 64>>>(
            d_Wraw, d_dst, d_hdiag, M, K, tensor_scale, d_v_sums, d_v_cnts);
    }

    double h_sums[6] = {};
    unsigned long long h_cnts[3] = {};
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(dst_bytes, d_dst, expected_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_sums, d_v_sums, 6u * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_cnts, d_v_cnts, 3u * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }

    const int64_t nan_count = (int64_t) h_cnts[1];
    const double dot  = h_sums[0], n_ref = h_sums[1], n_rec = h_sums[2], err2 = h_sums[3], w_err = h_sums[4], w_ref = h_sums[5];
    if (stats_out) {
        stats_out->tensor_scale = tensor_scale;
        stats_out->n_subnormals = (int64_t) h_cnts[0];
        stats_out->nan_count    = nan_count;
        stats_out->n_neg8_used  = (int64_t) h_cnts[2];
        stats_out->rel_w_rmse   = (n_ref > 0.0) ? std::sqrt(err2 / n_ref) : 0.0;
        stats_out->cos_sim      = (n_ref > 0.0 && n_rec > 0.0) ? (dot / std::sqrt(n_ref * n_rec)) : 1.0;
        stats_out->weighted_rel_err = (w_ref > 0.0) ? std::sqrt(w_err / w_ref) : stats_out->rel_w_rmse;
        stats_out->ok           = (nan_count == 0 && stats_out->cos_sim > 0.90);
        if (plan_opt) {
            stats_out->damp_used = plan_opt->damp_used;
            stats_out->h_diag_max_over_med = plan_opt->h_diag_max_over_med;
        }
    }
    return nan_count == 0;
}

bool s4g64_verify_dequant_cpu(
        const float * W_ref,
        const uint8_t * q_bytes,
        int64_t M,
        int64_t K,
        bool is_nvfp4,
        float tensor_scale,
        const double * H_orig_opt,
        s4g64_quant_stats * stats_out) {
    if (!W_ref || !q_bytes || M <= 0 || K <= 0 || (K % 64) != 0) return false;
    if (!is_nvfp4 && (M % 16) != 0) return false;

    const int64_t nu = K / 64;
    std::vector<float> W_rec((size_t) M * (size_t) K, 0.0f);
    int64_t n_subnormals = 0;
    int64_t nan_count = 0;
    int64_t n_neg8 = 0;

    if (is_nvfp4) {
        #pragma omp parallel for schedule(static) reduction(+:n_subnormals,nan_count) if (M * K >= 262144)
        for (int64_t r = 0; r < M; ++r) {
            float * dst_r = W_rec.data() + (size_t) r * (size_t) K;
            for (int64_t bk = 0; bk < nu; ++bk) {
                const BlockNvfp4Raw * blk = reinterpret_cast<const BlockNvfp4Raw *>(q_bytes) + (size_t) r * (size_t) nu + (size_t) bk;
                for (int s = 0; s < 4; ++s) {
                    const uint8_t ue = blk->d[s];
                    if (ue > 0u && ue < 8u) ++n_subnormals;
                    const float d = ue4m3_to_fp32_hd(ue) * tensor_scale;
                    if (!std::isfinite(d)) ++nan_count;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t b = blk->qs[s * 8 + j];
                        const float v0 = (float) H_KVALUES_MXFP4[b & 0x0Fu] * d;
                        const float v1 = (float) H_KVALUES_MXFP4[b >> 4] * d;
                        dst_r[(size_t) bk * 64u + (size_t) s * 16u + (size_t) j]      = v0;
                        dst_r[(size_t) bk * 64u + (size_t) s * 16u + (size_t) j + 8u] = v1;
                    }
                }
            }
        }
    } else {
        const int64_t n_slabs = M / 16;
        std::atomic<bool> fail_dequant{ false };
        #pragma omp parallel for schedule(static) reduction(+:n_subnormals,nan_count,n_neg8) if (M * K >= 262144)
        for (int64_t slab = 0; slab < n_slabs; ++slab) {
            if (!s4g64_dequantize_slab_f32_ex(
                    q_bytes + (size_t) slab * (size_t) nu * S4G64_UNIT_BYTES,
                    K,
                    W_rec.data() + (size_t) slab * 16u * (size_t) K,
                    0ULL, 0, tensor_scale)) {
                fail_dequant.store(true, std::memory_order_relaxed);
                continue;
            }
            for (int64_t bk = 0; bk < nu; ++bk) {
                const uint8_t * unit = q_bytes + ((size_t) slab * (size_t) nu + (size_t) bk) * S4G64_UNIT_BYTES;
                uint16_t dh16[16];
                int8_t   ql[16][64];
                s4g64_unpack_unit(unit, dh16, ql);
                for (int r = 0; r < 16; ++r) {
                    const uint16_t h = dh16[r];
                    if ((h & 0x7FFFu) != 0u && ((h >> 10) & 0x1Fu) == 0u) ++n_subnormals;
                    if ((h & 0x7FFFu) >= 0x7C00u) ++nan_count;
                    for (int k = 0; k < 64; ++k) if (ql[r][k] == -8) ++n_neg8;
                }
            }
        }
        if (fail_dequant.load(std::memory_order_relaxed)) return false;
    }

    double dot = 0.0, n_ref = 0.0, n_rec = 0.0, err2 = 0.0;
    const int64_t total = M * K;
    #pragma omp parallel for schedule(static) reduction(+:dot,n_ref,n_rec,err2,nan_count) if (total >= 262144)
    for (int64_t i = 0; i < total; ++i) {
        const double a = (double) W_ref[(size_t) i];
        const double b = (double) W_rec[(size_t) i];
        if (!std::isfinite(b)) ++nan_count;
        dot += a * b;
        n_ref += a * a;
        n_rec += b * b;
        const double d = a - b;
        err2 += d * d;
    }

    double w_err = 0.0, w_ref = 0.0;
    if (H_orig_opt != nullptr) {
        std::vector<double> hdiag((size_t) K, 0.0);
        for (int64_t c = 0; c < K; ++c) hdiag[(size_t) c] = std::max(0.0, H_orig_opt[(size_t) c * (size_t) K + (size_t) c]);
        #pragma omp parallel for schedule(static) reduction(+:w_err,w_ref) if (total >= 262144)
        for (int64_t r = 0; r < M; ++r) {
            const float * wr = W_ref + (size_t) r * (size_t) K;
            const float * qr = W_rec.data() + (size_t) r * (size_t) K;
            for (int64_t c = 0; c < K; ++c) {
                const double d = (double) wr[c] - (double) qr[c];
                w_err += hdiag[(size_t) c] * d * d;
                w_ref += hdiag[(size_t) c] * (double) wr[c] * (double) wr[c];
            }
        }
    }

    if (stats_out) {
        stats_out->tensor_scale = tensor_scale;
        stats_out->n_subnormals = n_subnormals;
        stats_out->nan_count    = nan_count;
        stats_out->n_neg8_used  = n_neg8;
        stats_out->rel_w_rmse   = (n_ref > 0.0) ? std::sqrt(err2 / n_ref) : 0.0;
        stats_out->cos_sim      = (n_ref > 0.0 && n_rec > 0.0) ? (dot / std::sqrt(n_ref * n_rec)) : 1.0;
        stats_out->weighted_rel_err = (w_ref > 0.0) ? std::sqrt(w_err / w_ref) : stats_out->rel_w_rmse;
        stats_out->ok           = (nan_count == 0 && stats_out->cos_sim > 0.90);
    }
    return nan_count == 0;
}
